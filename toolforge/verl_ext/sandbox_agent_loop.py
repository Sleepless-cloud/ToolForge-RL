"""Custom veRL ToolAgentLoop managing per-trajectory stateful sandboxes."""

from __future__ import annotations

import json
import logging
import asyncio
import os
from typing import Any, Optional
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, ToolListWrap, register
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.tools.schemas import ToolResponse

from toolforge.sandbox.schemas import TaskSpec
from toolforge.verl_ext.sandbox_tools import _SandboxBaseTool
from toolforge.verl_ext.session_manager import DEFAULT_SESSION_MANAGER, SandboxSessionManager

logger = logging.getLogger(__name__)


@register("sandbox_tool_agent")
class SandboxToolAgentLoop(ToolAgentLoop):
    """ToolAgentLoop subclass with stateful per-trajectory sandboxes and deterministic verification."""

    def __init__(
        self,
        *args,
        tools: Optional[ToolListWrap] = None,
        mask_tool_tokens: Optional[bool] = None,
        session_manager: Optional[SandboxSessionManager] = None,
        **kwargs,
    ):
        super().__init__(*args, tools=tools, **kwargs)
        if mask_tool_tokens is None:
            env_val = os.getenv("TOOLFORGE_MASK_TOOL_TOKENS", "1").strip().lower()
            self.mask_tool_tokens = env_val not in {"0", "false", "no"}
        else:
            self.mask_tool_tokens = bool(mask_tool_tokens)

        self.session_manager = session_manager or DEFAULT_SESSION_MANAGER
        for tool in self.tools.values():
            if isinstance(tool, _SandboxBaseTool):
                tool.session_manager = self.session_manager

    async def _call_tool(
        self, tool_call: FunctionCall, tools_kwargs: dict[str, Any], agent_data: AgentData
    ) -> tuple[ToolResponse, float, dict]:
        """Record unknown tools or malformed JSON arguments into sandbox telemetry."""
        session_id = agent_data.extra_fields.get("sandbox_session_id")
        active_tools = getattr(agent_data, "_active_tools", self.tools)

        if session_id:
            session = self.session_manager.get(session_id)
            if tool_call.name not in active_tools:
                session.telemetry.tool_calls_count += 1
                session.telemetry.invalid_tool_calls += 1
                session.telemetry.tool_errors_count += 1
                session.telemetry.had_tool_error = True
                session.telemetry.tool_names_called.append(tool_call.name)
            else:
                try:
                    parsed = json.loads(tool_call.arguments)
                    if not isinstance(parsed, dict):
                        raise TypeError("arguments must be a JSON object")
                except (json.JSONDecodeError, TypeError):
                    session.telemetry.tool_calls_count += 1
                    session.telemetry.invalid_tool_calls += 1
                    session.telemetry.tool_errors_count += 1
                    session.telemetry.had_tool_error = True
                    session.telemetry.tool_names_called.append(tool_call.name)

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

        task_spec_json = extra_info.get("task_spec_json")
        if not task_spec_json:
            raise ValueError("Missing extra_info[\x27task_spec_json\x27] required by sandbox_tool_agent.")
        task_spec = TaskSpec.model_validate_json(task_spec_json)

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
        agent_data._active_tools = self.tools
        agent_data._active_tool_schemas = self.tool_schemas

        session = self.session_manager.create(request_id, task_spec)
        agent_data.extra_fields["sandbox_session_id"] = request_id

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

            session.telemetry.turns_used = agent_data.assistant_turns
            last_text = await self.loop.run_in_executor(
                None,
                lambda: self.tokenizer.decode(agent_data.response_ids, skip_special_tokens=True),
            )
            if ("<tool_call>" in last_text or "</tool_call>" in last_text) and not agent_data.tool_calls:
                session.telemetry.invalid_tool_calls += 1
            if bool(agent_data.tool_calls) or (
                self.max_assistant_turns and agent_data.assistant_turns >= self.max_assistant_turns and "<tool_call>" in last_text
            ) or len(agent_data.response_mask) >= self.response_length:
                session.telemetry.exhausted_turns = True

            verif = self.session_manager.close_and_verify(request_id, last_text)
            verification_dict = verif.model_dump()
        finally:
            self.session_manager.cleanup_only(request_id)

        response_ids = agent_data.prompt_ids[-len(agent_data.response_mask) :]
        prompt_ids = agent_data.prompt_ids[: len(agent_data.prompt_ids) - len(agent_data.response_mask)]
        out_mm = {}
        if agent_data.image_data is not None:
            out_mm["images"] = agent_data.image_data
        if agent_data.video_data is not None:
            out_mm["videos"] = agent_data.video_data
        if agent_data.audio_data is not None:
            out_mm["audios"] = agent_data.audio_data

        agent_data.extra_fields.pop("sandbox_session_id", None)
        agent_data.extra_fields["sandbox_verification"] = verification_dict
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
