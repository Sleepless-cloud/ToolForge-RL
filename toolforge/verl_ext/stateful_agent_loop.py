"""Environment-agnostic veRL 0.8 ToolAgentLoop for any registered StatefulEnv plugin.

Users only need to implement a 4-method StatefulEnv subclass (`reset`, `step`,
`verify`, `close`) decorated with `@register_env("my_env")` and pass
`extra_info={"env_name": "my_env", "env_config_json": "..."}` in their dataset.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Optional
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, ToolListWrap, register
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

import toolforge.envs  # noqa: F401  # ensure built-in StatefulEnv plugins register
from toolforge.envs.base import DEFAULT_ENV_MANAGER, EnvSessionManager

logger = logging.getLogger(__name__)


class GenericEnvTool(BaseTool):
    """Generic veRL BaseTool delegating execution to EnvSessionManager via asyncio.to_thread."""

    def __init__(
        self,
        config: dict[str, Any],
        tool_schema: OpenAIFunctionToolSchema,
        env_manager: Optional[EnvSessionManager] = None,
    ) -> None:
        super().__init__(config, tool_schema)
        self.env_manager: EnvSessionManager = env_manager or DEFAULT_ENV_MANAGER

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        return (instance_id or str(uuid4())), ToolResponse()

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs,
    ) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        if agent_data is None or "env_session_id" not in getattr(agent_data, "extra_fields", {}):
            return ToolResponse(text="StatefulEnv internal error: missing env_session_id."), 0.0, {"ok": False}
        session_id = agent_data.extra_fields["env_session_id"]
        res = await asyncio.to_thread(self.env_manager.step, session_id, self.name, parameters)
        return (
            ToolResponse(text=res.output),
            float(res.turn_reward),
            {"ok": res.ok, "error_type": res.error_type, "done": res.done},
        )


def build_verl_tools_for_env(
    env_schemas: list[dict[str, Any]],
    env_manager: EnvSessionManager,
) -> tuple[dict[str, GenericEnvTool], list[dict[str, Any]]]:
    """Dynamically construct veRL GenericEnvTool instances from OpenAI function schemas."""
    tools: dict[str, GenericEnvTool] = {}
    for schema_dict in env_schemas:
        fn = schema_dict.get("function", schema_dict)
        name = fn["name"]
        tool_schema = OpenAIFunctionToolSchema.model_validate(schema_dict)
        tools[name] = GenericEnvTool(config={"type": "native"}, tool_schema=tool_schema, env_manager=env_manager)
    return tools, list(env_schemas)


@register("stateful_env_agent")
class StatefulEnvAgentLoop(ToolAgentLoop):
    """Generic veRL ToolAgentLoop supporting any registered StatefulEnv plugin."""

    def __init__(
        self,
        *args,
        tools: Optional[ToolListWrap] = None,
        mask_tool_tokens: Optional[bool] = None,
        env_manager: Optional[EnvSessionManager] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, tools=tools, **kwargs)
        if mask_tool_tokens is None:
            env_val = os.getenv("TOOLFORGE_MASK_TOOL_TOKENS", "1").strip().lower()
            self.mask_tool_tokens = env_val not in {"0", "false", "no"}
        else:
            self.mask_tool_tokens = bool(mask_tool_tokens)
        self.env_manager = env_manager or DEFAULT_ENV_MANAGER

    async def _call_tool(
        self, tool_call: FunctionCall, tools_kwargs: dict[str, Any], agent_data: AgentData
    ) -> tuple[ToolResponse, float, dict]:
        session_id = agent_data.extra_fields.get("env_session_id")
        active_tools = getattr(agent_data, "_active_tools", self.tools)
        if session_id:
            env = self.env_manager.get(session_id)
            if tool_call.name not in active_tools:
                env.record_invalid_tool_call(tool_call.name)
            else:
                try:
                    parsed = json.loads(tool_call.arguments)
                    if not isinstance(parsed, dict):
                        raise TypeError("arguments must be a JSON object")
                except (json.JSONDecodeError, TypeError):
                    env.record_invalid_tool_call(tool_call.name)
        return await super()._call_tool(tool_call, tools_kwargs, agent_data)

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        prev_len = len(agent_data.response_mask)
        next_state = await super()._handle_processing_tools_state(agent_data)
        if not self.mask_tool_tokens and len(agent_data.response_mask) > prev_len:
            agent_data.response_mask[prev_len:] = [1] * (len(agent_data.response_mask) - prev_len)
        return next_state

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        self.loop = asyncio.get_running_loop()
        messages = list(kwargs["raw_prompt"])
        multi_modal_data = await self.process_multi_modal_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")
        audios = multi_modal_data.get("audios")
        mm_processor_kwargs = self._get_mm_processor_kwargs(audios)

        request_id = uuid4().hex
        tools_kwargs = kwargs.get("tools_kwargs", {})
        extra_info = kwargs.get("extra_info", {}) or {}

        env_name = extra_info.get("env_name", "sqlite_workspace")
        if "env_config_json" in extra_info:
            task_config = json.loads(extra_info["env_config_json"])
        elif "task_spec_json" in extra_info:
            task_config = {"task_spec_json": extra_info["task_spec_json"]}
        else:
            raise ValueError("Missing extra_info['env_config_json'] (or 'task_spec_json') for stateful_env_agent.")

        env = self.env_manager.create(request_id, env_name, task_config)
        active_tools, active_schemas = build_verl_tools_for_env(env.tool_schemas(), self.env_manager)

        agent_data = AgentData(
            messages=messages,
            image_data=images,
            video_data=videos,
            audio_data=audios,
            mm_processor_kwargs=mm_processor_kwargs,
            metrics={},
            request_id=request_id,
            tools_kwargs=tools_kwargs,
        )
        agent_data._active_tools = active_tools
        agent_data._active_tool_schemas = active_schemas
        agent_data.extra_fields["env_session_id"] = request_id

        verification_dict: dict[str, Any] = {}
        try:
            state = AgentState.PENDING
            while state != AgentState.TERMINATED:
                if state == AgentState.PENDING:
                    state = await self._handle_pending_state(agent_data, sampling_params)
                elif state == AgentState.GENERATING:
                    state = await self._handle_generating_state(agent_data, sampling_params)
                elif state == AgentState.PROCESSING_TOOLS:
                    state = await self._handle_processing_tools_state(agent_data)
                else:
                    logger.error(f"Invalid state: {state}")
                    state = AgentState.TERMINATED

            env.telemetry.turns_used = agent_data.assistant_turns
            last_text = await self.loop.run_in_executor(
                None,
                lambda: self.tokenizer.decode(agent_data.response_ids, skip_special_tokens=True),
            )
            if ("<tool_call>" in last_text or "</tool_call>" in last_text) and not agent_data.tool_calls:
                env.telemetry.invalid_tool_calls += 1
            if (
                bool(agent_data.tool_calls)
                or (
                    self.max_assistant_turns
                    and agent_data.assistant_turns >= self.max_assistant_turns
                    and "<tool_call>" in last_text
                )
                or len(agent_data.response_mask) >= self.response_length
            ):
                env.telemetry.exhausted_turns = True

            verif = self.env_manager.close_and_verify(request_id, last_text)
            verification_dict = verif.model_dump()
        finally:
            self.env_manager.cleanup_only(request_id)

        response_ids = agent_data.prompt_ids[-len(agent_data.response_mask) :]
        prompt_ids = agent_data.prompt_ids[: len(agent_data.prompt_ids) - len(agent_data.response_mask)]
        out_mm = {}
        if agent_data.image_data is not None:
            out_mm["images"] = agent_data.image_data
        if agent_data.video_data is not None:
            out_mm["videos"] = agent_data.video_data
        if agent_data.audio_data is not None:
            out_mm["audios"] = agent_data.audio_data

        agent_data.extra_fields.pop("env_session_id", None)
        agent_data.extra_fields["env_verification"] = verification_dict
        agent_data.extra_fields["sandbox_verification"] = verification_dict
        agent_data.extra_fields["env_name"] = env_name
        agent_data.extra_fields["turn_scores"] = agent_data.turn_scores
        agent_data.extra_fields["tool_rewards"] = agent_data.tool_rewards

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=agent_data.response_mask[: self.response_length],
            multi_modal_data=out_mm,
            mm_processor_kwargs=agent_data.mm_processor_kwargs,
            response_logprobs=agent_data.response_logprobs[: self.response_length]
            if agent_data.response_logprobs
            else None,
            num_turns=agent_data.user_turns + agent_data.assistant_turns + 1,
            metrics=agent_data.metrics,
            routed_experts=(
                agent_data.routed_experts[: len(prompt_ids) + self.response_length]
                if agent_data.routed_experts is not None
                else None
            ),
            extra_fields=agent_data.extra_fields,
        )
