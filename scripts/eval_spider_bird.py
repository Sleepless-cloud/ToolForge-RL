#!/usr/bin/env python3
"""Evaluate any OpenAI-compatible / vLLM / Ollama model on real Spider or BIRD SQLite benchmarks.

Runs multi-turn tool-use rollouts inside isolated Copy-on-Write RealDataAnalysisEnv sandboxes
and scores Execution Accuracy (EX), Error Recovery Rate, Avg Turns, and Format Error Rate.

Examples:
    # Local Ollama quick evaluation (20 stratified tasks across all 20 Spider dev DBs)
    PYTHONPATH=. python3 scripts/eval_spider_bird.py \
        --run-name ollama_qwen3_0.6b_spider20 \
        --questions data/spider/dev.json \
        --db-root data/spider/database \
        --model qwen3:0.6b \
        --limit 20

    # Single-GPU A800 vLLM evaluation on your ToolForge checkpoints (full 1034 Spider dev)
    # First: vllm serve checkpoints/grpo_main/global_step_80/actor_merged --port 8000 --enable-auto-tool-choice --tool-call-parser hermes
    PYTHONPATH=. python3 scripts/eval_spider_bird.py \
        --run-name grpo_main_spider_dev \
        --questions data/spider/dev.json \
        --db-root data/spider/database \
        --base-url http://localhost:8000/v1 \
        --model checkpoints/grpo_main/global_step_80/actor_merged \
        --limit 0
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from ask_workspace import _THINK_RE, _chat_completion, _extract_tool_calls
from toolforge.envs.real_workspace import RealDataAnalysisEnv
from toolforge.tasks.real_world_loader import REAL_WORKSPACE_SYSTEM_PROMPT, load_spider_bird_tasks


def _select_stratified(tasks: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Round-robin across db_ids so a small subset covers every real database evenly."""
    if limit <= 0 or limit >= len(tasks):
        return list(tasks)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in tasks:
        buckets[str(t.get("db_id", "unknown"))].append(t)

    selected: list[dict[str, Any]] = []
    db_keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < limit:
        added_any = False
        for k in db_keys:
            if idx < len(buckets[k]):
                selected.append(buckets[k][idx])
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def _ollama_chat_no_think(
    ollama_host: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float = 0.0,
    timeout: int = 180,
) -> dict[str, Any]:
    """Call Ollama native /api/chat with think=false and adapt to OpenAI message shape."""
    url = ollama_host.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "stream": False,
        "think": False,
        "options": {"temperature": temperature},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code} at {url}: {body[:400]}") from exc
    return {"choices": [{"message": data.get("message", {})}]}


def evaluate_one_task(
    task: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_turns: int,
    temperature: float,
    ollama_no_think: bool,
    disable_thinking: bool = False,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    t0 = time.monotonic()
    env = RealDataAnalysisEnv()
    env.reset(task)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": REAL_WORKSPACE_SYSTEM_PROMPT},
        {"role": "user", "content": task["prompt"]},
    ]
    # Expose only the read-only analysis tools relevant to Spider/BIRD
    allowed_names = {"list_workspace_files", "sql_query", "run_python"}
    tools = [s for s in env.tool_schemas() if s["function"]["name"] in allowed_names]
    extra_payload = {"chat_template_kwargs": {"enable_thinking": False}} if disable_thinking else None

    final_answer = ""
    api_error: str | None = None
    trace: list[dict[str, Any]] = []

    try:
        for turn in range(1, max_turns + 1):
            env.telemetry.turns_used = turn
            try:
                if ollama_no_think:
                    host = base_url.rstrip("/")
                    if host.endswith("/v1"):
                        host = host[:-3]
                    resp = _ollama_chat_no_think(host, model, messages, tools, temperature=temperature)
                else:
                    resp = _chat_completion(
                        base_url,
                        api_key,
                        model,
                        messages,
                        tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        extra_payload=extra_payload,
                    )
            except Exception as exc:
                api_error = str(exc)
                break

            msg = resp["choices"][0]["message"]
            tool_calls = _extract_tool_calls(msg)
            content = _THINK_RE.sub("", msg.get("content") or "").strip()

            if not tool_calls:
                final_answer = content
                messages.append({"role": "assistant", "content": final_answer})
                break

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if msg.get("tool_calls"):
                assistant_msg["tool_calls"] = msg["tool_calls"]
            messages.append(assistant_msg)

            for call_id, name, args in tool_calls:
                res = env.step(name, args)
                trace.append(
                    {
                        "turn": turn,
                        "tool": name,
                        "args": args,
                        "ok": res.ok,
                        "error_type": res.error_type,
                        "output_preview": res.output[:200],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": res.output,
                    }
                )
        else:
            env.telemetry.exhausted_turns = True

        verif = env.verify(final_answer)
        elapsed = round(time.monotonic() - t0, 2)
        return {
            "task_id": task["task_id"],
            "db_id": task.get("db_id", "unknown"),
            "question": task["prompt"].splitlines()[0],
            "gold_sql": task.get("gold_sql", ""),
            "task_passed": verif.task_passed,
            "had_tool_error": verif.had_tool_error,
            "recovered_from_error": verif.recovered_from_error,
            "turns_used": verif.turns_used,
            "tool_calls_count": verif.tool_calls_count,
            "tool_errors_count": verif.tool_errors_count,
            "invalid_tool_calls": verif.invalid_tool_calls,
            "exhausted_turns": verif.exhausted_turns,
            "failed_checks": verif.failed_checks,
            "final_answer": final_answer[:300],
            "api_error": api_error,
            "elapsed_sec": elapsed,
            "trace": trace,
        }
    finally:
        env.close()


def aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"total": 0}
    passed = sum(1 for r in records if r["task_passed"])
    errored = [r for r in records if r["had_tool_error"]]
    recovered = sum(1 for r in errored if r["recovered_from_error"])
    format_err = sum(1 for r in records if r["invalid_tool_calls"] > 0)

    by_db: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    for r in records:
        by_db[r["db_id"]]["total"] += 1
        if r["task_passed"]:
            by_db[r["db_id"]]["passed"] += 1

    return {
        "total": n,
        "passed": passed,
        "execution_accuracy": round(passed / n, 4),
        "tasks_with_tool_error": len(errored),
        "error_recovery_rate": round(recovered / len(errored), 4) if errored else None,
        "format_error_rate": round(format_err / n, 4),
        "avg_turns": round(sum(r["turns_used"] for r in records) / n, 2),
        "avg_tool_calls": round(sum(r["tool_calls_count"] for r in records) / n, 2),
        "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in records) / n, 2),
        "by_db": {
            k: {"passed": v["passed"], "total": v["total"], "ex": round(v["passed"] / v["total"], 4)}
            for k, v in sorted(by_db.items())
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate model on real Spider / BIRD SQLite benchmarks")
    parser.add_argument("--run-name", required=True, help="Output identifier for traces & summary files.")
    parser.add_argument("--questions", default="data/spider/dev.json", help="Spider or BIRD questions JSON.")
    parser.add_argument("--db-root", default="data/spider/database", help="Root folder containing <db_id>/<db_id>.sqlite.")
    parser.add_argument("--split", default="spider_dev")
    parser.add_argument("--limit", type=int, default=20, help="Number of tasks (0 = full dataset).")
    parser.add_argument("--base-url", default=os.environ.get("TOOLFORGE_API_BASE", "http://localhost:11434/v1"))
    parser.add_argument("--api-key", default=os.environ.get("TOOLFORGE_API_KEY", "ollama"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent evaluation workers (e.g. 16 for vLLM).")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send chat_template_kwargs={'enable_thinking': False} (for Qwen3 on vLLM).",
    )
    parser.add_argument(
        "--ollama-no-think",
        action="store_true",
        help="Use Ollama /api/chat with think=false (much faster for local Qwen3 models).",
    )
    parser.add_argument("--out-dir", default="results/spider_eval")
    args = parser.parse_args()

    all_tasks = load_spider_bird_tasks(args.questions, args.db_root, split=args.split)
    tasks = _select_stratified(all_tasks, args.limit)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_path = out_dir / f"{args.run_name}_traces.jsonl"
    summary_path = out_dir / f"{args.run_name}_summary.json"

    print(
        f"[eval_spider_bird] run={args.run_name} model={args.model} tasks={len(tasks)}/{len(all_tasks)} "
        f"(DBs={len({t['db_id'] for t in tasks})}, workers={args.workers})",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    lock = threading.Lock()

    def _run_one(t: dict[str, Any]) -> dict[str, Any]:
        return evaluate_one_task(
            t,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            max_turns=args.max_turns,
            temperature=args.temperature,
            ollama_no_think=args.ollama_no_think,
            disable_thinking=args.disable_thinking,
            max_tokens=args.max_tokens,
        )

    with open(traces_path, "w", encoding="utf-8") as fout:
        if args.workers <= 1:
            iterator = (_run_one(t) for t in tasks)
            for i, rec in enumerate(iterator, start=1):
                records.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                status = "PASS" if rec["task_passed"] else "FAIL"
                rec_tag = " [RECOVERED]" if rec["recovered_from_error"] else ""
                passed_so_far = sum(1 for r in records if r["task_passed"])
                print(
                    f"  [{i:03d}/{len(tasks):03d}] {status}{rec_tag} db={rec['db_id']} "
                    f"turns={rec['turns_used']} calls={rec['tool_calls_count']} "
                    f"t={rec['elapsed_sec']}s | running EX={passed_so_far}/{i} ({100.0*passed_so_far/i:.1f}%)",
                    flush=True,
                )
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_run_one, t) for t in tasks]
                for i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                    rec = fut.result()
                    with lock:
                        records.append(rec)
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        passed_so_far = sum(1 for r in records if r["task_passed"])
                    status = "PASS" if rec["task_passed"] else "FAIL"
                    rec_tag = " [RECOVERED]" if rec["recovered_from_error"] else ""
                    if i <= 10 or i % 20 == 0 or i == len(tasks):
                        print(
                            f"  [{i:03d}/{len(tasks):03d}] {status}{rec_tag} db={rec['db_id']} "
                            f"turns={rec['turns_used']} calls={rec['tool_calls_count']} "
                            f"t={rec['elapsed_sec']}s | running EX={passed_so_far}/{i} ({100.0*passed_so_far/i:.1f}%)",
                            flush=True,
                        )

    summary = {
        "run_name": args.run_name,
        "model": args.model,
        "base_url": args.base_url,
        "questions": args.questions,
        "split": args.split,
        "metrics": aggregate_metrics(records),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[eval_spider_bird] Summary saved to {summary_path}", flush=True)
    print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
