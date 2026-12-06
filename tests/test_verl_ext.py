import asyncio
import json
import os
import pickle
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from omegaconf import OmegaConf

from verl.experimental.agent_loop.agent_loop import DictConfigWrap, ToolListWrap
from verl.tools.tool_registry import load_all_tools
from verl.workers.rollout.replica import TokenOutput

from toolforge.sandbox.schemas import DBAssertion, TaskSpec
from toolforge.verl_ext.reward_fn import compute_score
from toolforge.verl_ext.sandbox_agent_loop import SandboxToolAgentLoop
from toolforge.verl_ext.session_manager import SandboxSessionManager


def _make_verl_task() -> TaskSpec:
    return TaskSpec(
        task_id="verl_t1",
        family="F2",
        split="train",
        prompt="Update count to 42 in items table.",
        seed_sql="CREATE TABLE items (id INTEGER PRIMARY KEY, cnt INTEGER); INSERT INTO items VALUES (1, 0);",
        db_assertions=[DBAssertion(name="cnt_42", sql="SELECT cnt FROM items WHERE id=1", expected=42, critical=True)],
        expected_answer=42,
        answer_type="numeric",
        optimal_turns=2,
        max_turns=4,
    )


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) + 100 for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(max(32, i - 100)) for i in ids if i >= 132)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: Any = None,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        **kwargs,
    ) -> list[int]:
        text = json.dumps(messages, ensure_ascii=False)
        ids = self.encode(text)
        return ids if tokenize else text


class _FakeServerManager:
    def __init__(self, tokenizer: _FakeTokenizer, responses: list[str], fail_on_call: int | None = None):
        self.tokenizer = tokenizer
        self.responses = responses
        self.idx = 0
        self.fail_on_call = fail_on_call

    async def generate(self, request_id: str, **kwargs) -> TokenOutput:
        self.idx += 1
        if self.fail_on_call is not None and self.idx == self.fail_on_call:
            raise RuntimeError("Simulated vLLM server crash")
        text = self.responses[min(self.idx - 1, len(self.responses) - 1)]
        ids = self.tokenizer.encode(text)
        return TokenOutput(token_ids=ids, log_probs=[0.0] * len(ids))


def _make_loop(tmp_path, responses: list[str], mask_tool_tokens: bool = True, fail_on_call: int | None = None):
    tok = _FakeTokenizer()
    tools = load_all_tools("configs/tools.yaml", None)
    cfg = OmegaConf.create({
        "data": {"apply_chat_template_kwargs": {}},
        "actor_rollout_ref": {
            "rollout": {
                "prompt_length": 2048,
                "response_length": 4096,
                "multi_turn": {
                    "max_user_turns": 6,
                    "max_assistant_turns": 6,
                    "max_parallel_calls": 1,
                    "max_tool_response_length": 2048,
                    "tool_response_truncate_side": "middle",
                    "format": "hermes",
                },
            }
        },
    })
    mgr = SandboxSessionManager(base_tmp_dir=str(tmp_path))
    loop = SandboxToolAgentLoop(
        trainer_config=DictConfigWrap(cfg),
        server_manager=_FakeServerManager(tok, responses, fail_on_call=fail_on_call),
        tokenizer=tok,
        processor=None,
        dataset_cls=None,
        data_config=DictConfigWrap(cfg.data),
        tools=ToolListWrap(tools),
        mask_tool_tokens=mask_tool_tokens,
        session_manager=mgr,
    )
    return loop, mgr, tok


def test_stateful_tools_share_db_across_turns(tmp_path):
    spec = _make_verl_task()
    mgr = SandboxSessionManager(base_tmp_dir=str(tmp_path))
    tools = {t.name: t for t in load_all_tools("configs/tools.yaml", None)}
    for t in tools.values():
        t.session_manager = mgr
    agent_data = SimpleNamespace(extra_fields={"sandbox_session_id": "req_shared"})
    mgr.create("req_shared", spec)

    async def _run():
        inst1, _ = await tools["sql_execute"].create()
        r1, _, _ = await tools["sql_execute"].execute(inst1, {"sql": "UPDATE items SET cnt = 42 WHERE id = 1"}, agent_data=agent_data)
        await tools["sql_execute"].release(inst1)
        assert "Rows affected: 1" in r1.text

        inst2, _ = await tools["sql_query"].create()
        r2, _, _ = await tools["sql_query"].execute(inst2, {"sql": "SELECT cnt FROM items WHERE id = 1"}, agent_data=agent_data)
        await tools["sql_query"].release(inst2)
        assert "42" in r2.text

    asyncio.run(_run())
    mgr.cleanup_only("req_shared")
    assert mgr.active_count() == 0


def test_finally_cleans_up_sandbox_even_on_exception(tmp_path):
    spec = _make_verl_task()
    loop, mgr, _ = _make_loop(tmp_path, responses=["unused"], fail_on_call=1)
    with pytest.raises(RuntimeError, match="Simulated vLLM server crash"):
        asyncio.run(loop.run(
            sampling_params={},
            raw_prompt=[{"role": "user", "content": spec.prompt}],
            extra_info={"task_spec_json": spec.model_dump_json()},
        ))
    assert mgr.active_count() == 0
    assert list(tmp_path.iterdir()) == []


def test_agent_loop_output_extra_fields_is_pickleable_and_scored(tmp_path):
    spec = _make_verl_task()
    turn1 = "<tool_call>\n{\"name\": \"sql_execute\", \"arguments\": {\"sql\": \"UPDATE items SET cnt = 42 WHERE id = 1\"}}\n</tool_call>"
    turn2 = "ANSWER: 42"
    loop, mgr, tok = _make_loop(tmp_path, responses=[turn1, turn2], mask_tool_tokens=True)

    output = asyncio.run(loop.run(
        sampling_params={},
        raw_prompt=[{"role": "user", "content": spec.prompt}],
        extra_info={"task_spec_json": spec.model_dump_json()},
    ))
    assert mgr.active_count() == 0
    assert list(tmp_path.iterdir()) == []

    blob = pickle.dumps(output.extra_fields)
    restored = pickle.loads(blob)
    assert "sandbox_verification" in restored

    res = compute_score(
        data_source="toolforge_sandbox",
        solution_str=tok.decode(output.response_ids),
        ground_truth="42",
        extra_info=restored,
    )
    assert res["task_passed"] == 1.0
    assert res["score"] == pytest.approx(1.1)


def test_mask_tool_tokens_toggle_for_ablation1(tmp_path):
    spec = _make_verl_task()
    turn1 = "<tool_call>\n{\"name\": \"sql_execute\", \"arguments\": {\"sql\": \"UPDATE items SET cnt = 42 WHERE id = 1\"}}\n</tool_call>"
    turn2 = "ANSWER: 42"

    loop_masked, _, _ = _make_loop(tmp_path / "m1", responses=[turn1, turn2], mask_tool_tokens=True)
    out_masked = asyncio.run(loop_masked.run(
        sampling_params={},
        raw_prompt=[{"role": "user", "content": spec.prompt}],
        extra_info={"task_spec_json": spec.model_dump_json()},
    ))
    assert 0 in out_masked.response_mask

    loop_unmasked, _, _ = _make_loop(tmp_path / "m2", responses=[turn1, turn2], mask_tool_tokens=False)
    out_unmasked = asyncio.run(loop_unmasked.run(
        sampling_params={},
        raw_prompt=[{"role": "user", "content": spec.prompt}],
        extra_info={"task_spec_json": spec.model_dump_json()},
    ))
    assert 0 not in out_unmasked.response_mask
    assert all(m == 1 for m in out_unmasked.response_mask)
