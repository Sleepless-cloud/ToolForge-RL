"""Batched single-A800 vLLM multi-turn evaluator on ToolForge deterministic sandboxes."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

from toolforge.rewards.reward import compute_reward
from toolforge.sandbox.schemas import TaskSpec, VerificationResult
from toolforge.sandbox.session import SandboxSession
from toolforge.sandbox.tools import execute_tool
from toolforge.sandbox.verifier import verify_session
from toolforge.tasks.generators import GENERIC_SYSTEM_PROMPT, SANDBOX_TOOL_SCHEMAS
from toolforge.utils.gpu_guard import ensure_single_gpu_env

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def apply_chat_template_safe(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: Any = None,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
) -> str:
    """Call tokenizer.apply_chat_template forwarding enable_thinking when supported."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def parse_hermes_tool_calls(text: str) -> tuple[list[tuple[str, Any]], int]:
    """Parse Hermes <tool_call> blocks into [(name, args), ...] and malformed count."""
    if "<tool_call>" not in text and "</tool_call>" not in text:
        return [], 0
    matches = _TOOL_CALL_RE.findall(text)
    if not matches:
        return [], 1
    calls: list[tuple[str, Any]] = []
    malformed = 0
    for raw in matches:
        try:
            obj = json.loads(raw.strip())
            if not isinstance(obj, dict) or "name" not in obj:
                malformed += 1
                continue
            calls.append((str(obj["name"]), obj.get("arguments", {})))
        except Exception:
            malformed += 1
    return calls, malformed


def _load_specs(dataset_path: str) -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                specs.append(TaskSpec.model_validate_json(line))
    return specs


def evaluate_sandbox(
    model_path: Optional[str],
    dataset_path: str,
    out_path: str,
    max_turns: int = 10,
    max_tokens: int = 1536,
    enable_thinking: bool = False,
    temperature: float = 0.0,
    gpu_memory_utilization: float = 0.50,
    generate_batch_fn: Optional[Callable[[list[str]], list[str]]] = None,
) -> dict[str, Any]:
    """Run multi-turn evaluation on all TaskSpecs in dataset_path and save metrics."""
    specs = _load_specs(dataset_path)
    tokenizer = None

    if generate_batch_fn is None:
        assert model_path, "model_path is required when generate_batch_fn is None"
        ensure_single_gpu_env()
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        llm = LLM(
            model=model_path,
            tensor_parallel_size=1,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=8192,
            trust_remote_code=True,
        )
        sampling = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            stop=["</tool_call>"],
            include_stop_str_in_output=True,
        )

        def _vllm_batch(prompts: list[str]) -> list[str]:
            outs = llm.generate(prompts, sampling)
            return [o.outputs[0].text for o in outs]

        generate_batch_fn = _vllm_batch

    sessions = [SandboxSession(spec) for spec in specs]
    histories: list[list[dict[str, Any]]] = [
        [
            {"role": "system", "content": GENERIC_SYSTEM_PROMPT},
            {"role": "user", "content": spec.prompt},
        ]
        for spec in specs
    ]
    active = list(range(len(specs)))
    final_answers = [""] * len(specs)
    results: list[Optional[VerificationResult]] = [None] * len(specs)

    try:
        for turn in range(1, max_turns + 1):
            if not active:
                break
            prompts: list[str] = []
            for idx in active:
                if tokenizer is not None:
                    prompts.append(
                        apply_chat_template_safe(
                            tokenizer,
                            histories[idx],
                            tools=SANDBOX_TOOL_SCHEMAS,
                            add_generation_prompt=True,
                            enable_thinking=enable_thinking,
                        )
                    )
                else:
                    prompts.append(json.dumps(histories[idx], ensure_ascii=False))

            outputs = generate_batch_fn(prompts)
            next_active: list[int] = []

            for idx, reply in zip(active, outputs, strict=True):
                sess = sessions[idx]
                sess.telemetry.turns_used = turn
                histories[idx].append({"role": "assistant", "content": reply})
                calls, malformed = parse_hermes_tool_calls(reply)
                if malformed:
                    sess.telemetry.invalid_tool_calls += malformed
                    sess.telemetry.tool_errors_count += malformed
                    sess.telemetry.had_tool_error = True

                if not calls:
                    final_answers[idx] = reply
                    continue

                if turn == max_turns:
                    sess.telemetry.exhausted_turns = True
                    final_answers[idx] = reply
                    continue

                for tool_name, tool_args in calls:
                    res = execute_tool(sess, tool_name, tool_args)
                    histories[idx].append({"role": "tool", "name": tool_name, "content": res.output})
                next_active.append(idx)

            active = next_active

        for idx in active:
            sessions[idx].telemetry.exhausted_turns = True

        records = []
        by_family: dict[str, list[VerificationResult]] = defaultdict(list)
        for idx, spec in enumerate(specs):
            verif = verify_session(sessions[idx], spec, final_answers[idx])
            results[idx] = verif
            by_family[spec.family].append(verif)
            rb = compute_reward(verif, mode="composite")
            records.append({
                "verification": verif.model_dump(),
                "reward": rb.model_dump(),
                "final_answer": final_answers[idx],
            })
    finally:
        for sess in sessions:
            sess.cleanup()

    total = len(specs)
    passed = sum(1 for r in results if r and r.task_passed)
    err_trajs = [r for r in results if r and r.had_tool_error]
    rec_trajs = [r for r in results if r and r.recovered_from_error]
    fmt_errs = sum(1 for r in results if r and (r.invalid_tool_calls > 0 or r.exhausted_turns))
    avg_turns = (sum(r.turns_used for r in results if r) / total) if total else 0.0

    summary = {
        "model_path": model_path,
        "dataset_path": dataset_path,
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "format_error_rate": round(fmt_errs / total, 4) if total else 0.0,
        "avg_turns": round(avg_turns, 3),
        "error_trajectories": len(err_trajs),
        "recovered_trajectories": len(rec_trajs),
        "error_recovery_rate": round(len(rec_trajs) / len(err_trajs), 4) if err_trajs else None,
        "by_family": {
            fam: {
                "total": len(items),
                "passed": sum(1 for x in items if x.task_passed),
                "pass_rate": round(sum(1 for x in items if x.task_passed) / len(items), 4),
            }
            for fam, items in sorted(by_family.items())
        },
        "records": records,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--max-tokens", type=int, default=1536)
    args = p.parse_args()
    res = evaluate_sandbox(args.model, args.dataset, args.out, max_turns=args.max_turns, max_tokens=args.max_tokens)
    print(json.dumps({k: v for k, v in res.items() if k != "records"}, indent=2))
