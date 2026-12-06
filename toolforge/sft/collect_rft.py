"""Collect verified multi-turn RFT trajectories using a local teacher model on 1x A800."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from toolforge.eval.sandbox_eval import apply_chat_template_safe, parse_hermes_tool_calls
from toolforge.sandbox.schemas import TaskSpec
from toolforge.sandbox.session import SandboxSession
from toolforge.sandbox.tools import execute_tool
from toolforge.sandbox.verifier import verify_session
from toolforge.tasks.generators import GENERIC_SYSTEM_PROMPT, SANDBOX_TOOL_SCHEMAS
from toolforge.utils.gpu_guard import ensure_single_gpu_env

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_XML_FUNC_RE = re.compile(r"<function=([a-zA-Z0-9_]+)>\s*(.*?)\s*</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([a-zA-Z0-9_]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def _coerce_param(name: str, raw_val: str) -> Any:
    val = raw_val.strip("\r\n")
    if name in {"start_line", "end_line"}:
        try:
            return int(val.strip())
        except ValueError:
            return val
    return val


def parse_teacher_tool_calls(text: str) -> tuple[list[tuple[str, dict[str, Any]]], int]:
    """Parse either Hermes JSON or Qwen3.5 XML <tool_call> blocks."""
    if "<tool_call>" not in text and "</tool_call>" not in text:
        return [], 0
    if "<function=" not in text:
        calls, malformed = parse_hermes_tool_calls(text)
        norm_calls = [(n, a if isinstance(a, dict) else {}) for n, a in calls]
        return norm_calls, malformed

    blocks = _TOOL_CALL_BLOCK_RE.findall(text)
    if not blocks:
        return [], 1

    calls: list[tuple[str, dict[str, Any]]] = []
    malformed = 0
    for block in blocks:
        funcs = _XML_FUNC_RE.findall(block)
        if not funcs:
            malformed += 1
            continue
        for fname, body in funcs:
            args: dict[str, Any] = {}
            for pname, pval in _XML_PARAM_RE.findall(body):
                args[pname] = _coerce_param(pname, pval)
            calls.append((fname.strip(), args))
    return calls, malformed


def canonicalize_assistant_reply(
    text: str,
    calls: list[tuple[str, dict[str, Any]]],
) -> str:
    """Convert any XML tool_call blocks to Qwen3-4B Hermes JSON while preserving <think>."""
    if not calls:
        return text
    prefix = _TOOL_CALL_BLOCK_RE.sub("", text).strip()
    hermes_blocks = [
        "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"
        for name, args in calls
    ]
    joined = "\n".join(hermes_blocks)
    return f"{prefix}\n{joined}" if prefix else joined


_TEACHER_EFFICIENCY_HINT = (
    "\nEfficiency note: Inspect all table schemas in one query via "
    "SELECT name, sql FROM sqlite_master WHERE type='table', "
    "use batch SQL WHERE updates instead of per-row updates, "
    "in run_python either pass queried numbers directly or open 'sandbox.db', "
    "and output your final answer immediately after required state changes "
    "without redundant verification queries."
)


def _build_teacher_system_prompt() -> str:
    """Return GENERIC_SYSTEM_PROMPT plus efficiency note used only for RFT teacher sampling."""
    return GENERIC_SYSTEM_PROMPT + _TEACHER_EFFICIENCY_HINT


def _load_specs(path: str) -> list[TaskSpec]:
    with open(path, "r", encoding="utf-8") as f:
        return [TaskSpec.model_validate_json(line) for line in f if line.strip()]


def _init_teacher_llm(teacher_path: str, fallback_path: str):
    from transformers import AutoTokenizer
    from vllm import LLM

    candidates = [
        (teacher_path, None),
        (fallback_path, None),
        (fallback_path, "fp8"),
    ]
    last_err: Exception | None = None
    for path, quant in candidates:
        if not path or not os.path.isdir(path):
            continue
        try:
            print(f"[collect_rft] Loading teacher {path} (quant={quant}) ...", flush=True)
            tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
            kwargs: dict[str, Any] = {
                "model": path,
                "tensor_parallel_size": 1,
                "gpu_memory_utilization": 0.50,
                "max_model_len": 8192,
                "trust_remote_code": True,
                "dtype": "bfloat16",
            }
            if quant:
                kwargs["quantization"] = quant
            llm = LLM(**kwargs)
            return llm, tok, path
        except Exception as exc:
            last_err = exc
            print(f"[collect_rft] Failed loading {path} (quant={quant}): {exc}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise RuntimeError(f"All teacher candidates failed: {last_err}")


def _flush_accepted(out_p: Path, accepted: list[dict[str, Any]]) -> None:
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        for row in accepted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def collect_rft_trajectories(
    dataset_path: str,
    out_path: str,
    teacher_path: str = os.environ.get("TOOLFORGE_TEACHER_MODEL", "Qwen/Qwen3.5-9B"),
    fallback_path: str = os.environ.get("TOOLFORGE_FALLBACK_MODEL", "Qwen/Qwen3.5-27B"),
    samples_per_prompt: int = 4,
    max_turns: int = 10,
    max_per_task: int = 1,
    target_total: int = 650,
) -> dict[str, Any]:
    ensure_single_gpu_env()
    from vllm import SamplingParams

    specs = _load_specs(dataset_path)
    llm, tokenizer, used_teacher = _init_teacher_llm(teacher_path, fallback_path)
    sampling = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        max_tokens=1536,
        stop=["</tool_call>"],
        include_stop_str_in_output=True,
    )

    accepted: list[dict[str, Any]] = []
    accepted_per_task: dict[str, int] = defaultdict(int)
    by_family: dict[str, int] = defaultdict(int)
    out_p = Path(out_path)
    remaining_indices = list(range(len(specs)))

    for attempt in range(samples_per_prompt):
        if not remaining_indices or len(accepted) >= target_total:
            break
        print(f"[collect_rft] Attempt {attempt + 1}/{samples_per_prompt}, remaining={len(remaining_indices)}, accepted={len(accepted)}", flush=True)

        sessions = [SandboxSession(specs[i]) for i in remaining_indices]
        teacher_sys = _build_teacher_system_prompt()
        histories = [
            [
                {"role": "system", "content": teacher_sys},
                {"role": "user", "content": specs[i].prompt},
            ]
            for i in remaining_indices
        ]
        canonical_histories = [
            [
                {"role": "system", "content": GENERIC_SYSTEM_PROMPT},
                {"role": "user", "content": specs[i].prompt},
            ]
            for i in remaining_indices
        ]
        active = list(range(len(remaining_indices)))
        final_answers = [""] * len(remaining_indices)

        try:
            for turn in range(1, max_turns + 1):
                if not active:
                    break
                prompts = [
                    apply_chat_template_safe(
                        tokenizer,
                        histories[k],
                        tools=SANDBOX_TOOL_SCHEMAS,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    for k in active
                ]
                outs = llm.generate(prompts, sampling)
                next_active: list[int] = []
                for k, out in zip(active, outs, strict=True):
                    reply = out.outputs[0].text
                    sess = sessions[k]
                    sess.telemetry.turns_used = turn
                    calls, malformed = parse_teacher_tool_calls(reply)
                    if malformed:
                        sess.telemetry.invalid_tool_calls += malformed
                        sess.telemetry.tool_errors_count += malformed
                        sess.telemetry.had_tool_error = True

                    histories[k].append({"role": "assistant", "content": reply})
                    canonical_reply = canonicalize_assistant_reply(reply, calls)
                    canonical_histories[k].append({"role": "assistant", "content": canonical_reply})

                    if not calls:
                        final_answers[k] = reply
                        continue
                    if turn == max_turns:
                        sess.telemetry.exhausted_turns = True
                        final_answers[k] = reply
                        continue
                    for name, args in calls:
                        res = execute_tool(sess, name, args)
                        tool_msg = {"role": "tool", "name": name, "content": res.output}
                        histories[k].append(tool_msg)
                        canonical_histories[k].append(tool_msg)
                    next_active.append(k)
                active = next_active

            next_remaining: list[int] = []
            for k, orig_idx in enumerate(remaining_indices):
                spec = specs[orig_idx]
                verif = verify_session(sessions[k], spec, final_answers[k])
                has_think = any("<think>" in m.get("content", "") or "</think>" in m.get("content", "") for m in canonical_histories[k] if m.get("role") == "assistant")
                if verif.task_passed and verif.invalid_tool_calls == 0 and not verif.exhausted_turns and not has_think:
                    if accepted_per_task[spec.task_id] < max_per_task and len(accepted) < target_total:
                        accepted_per_task[spec.task_id] += 1
                        by_family[spec.family] += 1
                        accepted.append({
                            "task_id": spec.task_id,
                            "family": spec.family,
                            "messages": canonical_histories[k],
                            "turns_used": verif.turns_used,
                            "recovered_from_error": verif.recovered_from_error,
                        })
                else:
                    next_remaining.append(orig_idx)
            remaining_indices = next_remaining
            _flush_accepted(out_p, accepted)
        finally:
            for sess in sessions:
                sess.cleanup()

    summary = {
        "teacher_used": used_teacher,
        "total_tasks": len(specs),
        "accepted_count": len(accepted),
        "by_family": dict(sorted(by_family.items())),
        "recovered_count": sum(1 for r in accepted if r["recovered_from_error"]),
        "out_path": str(out_p),
    }
    print("[collect_rft] Summary:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="data/train.jsonl")
    p.add_argument("--out", default="data/rft_trajectories.jsonl")
    p.add_argument("--teacher", default=os.environ.get("TOOLFORGE_TEACHER_MODEL", "Qwen/Qwen3.5-9B"))
    p.add_argument("--fallback", default=os.environ.get("TOOLFORGE_FALLBACK_MODEL", "Qwen/Qwen3.5-27B"))
    p.add_argument("--samples-per-prompt", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--target-total", type=int, default=650)
    args = p.parse_args()
    collect_rft_trajectories(
        dataset_path=args.dataset,
        out_path=args.out,
        teacher_path=args.teacher,
        fallback_path=args.fallback,
        samples_per_prompt=args.samples_per_prompt,
        max_turns=args.max_turns,
        target_total=args.target_total,
    )
