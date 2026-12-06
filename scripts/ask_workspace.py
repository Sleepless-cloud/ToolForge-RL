#!/usr/bin/env python3
"""Local Copy-on-Write Data & Workspace Assistant CLI.

Point it at ANY real local SQLite database, CSV, JSON, Markdown, or log folder.
Runs multi-turn tool use against an isolated Copy-on-Write sandbox (your original
files are never modified), powered by local Ollama or any OpenAI-compatible API.

Examples:
    # Analyze any local SQLite database offline with Ollama
    PYTHONPATH=. python3 scripts/ask_workspace.py \
        --source ./my_data.sqlite3 \
        --model qwen3-vl:8b \
        --read-only-db \
        --ask "Inspect all tables and summarize row counts."

    # Interactive session on a folder of CSVs and logs, exporting generated reports
    PYTHONPATH=. python3 scripts/ask_workspace.py \
        --source ./my_data_dir \
        --export-dir ./reports \
        --model qwen3-vl:8b
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from typing import Any, Optional

from toolforge.envs.real_workspace import RealDataAnalysisEnv
from toolforge.tasks.real_world_loader import REAL_WORKSPACE_SYSTEM_PROMPT, build_local_workspace_config

_HERMES_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = 0,
    timeout: int = 180,
    extra_payload: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "stream": False,
    }
    if max_tokens > 0:
        payload["max_tokens"] = max_tokens
    if extra_payload:
        payload.update(extra_payload)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM API HTTP {exc.code} at {url}: {body[:400]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach LLM endpoint {url}: {exc.reason}. "
            "If using Ollama, ensure `ollama serve` is running."
        ) from exc


def _extract_tool_calls(msg: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """Extract tool calls from either standard OpenAI `tool_calls` or inline Hermes `<tool_call>` tags."""
    calls: list[tuple[str, str, dict[str, Any]]] = []
    raw_calls = msg.get("tool_calls") or []
    for idx, tc in enumerate(raw_calls):
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        calls.append((tc.get("id") or f"call_{idx}", name, args))

    if calls:
        return calls

    content = msg.get("content") or ""
    for idx, m in enumerate(_HERMES_TOOL_RE.finditer(content)):
        try:
            obj = json.loads(m.group(1))
            name = str(obj.get("name", ""))
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if name and isinstance(args, dict):
                calls.append((f"hermes_{idx}", name, args))
        except (json.JSONDecodeError, TypeError):
            continue
    return calls


def run_turn_loop(
    env: RealDataAnalysisEnv,
    messages: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_turns: int = 8,
    max_tokens: int = 0,
    verbose: bool = True,
) -> str:
    tools = env.tool_schemas()
    final_answer = ""

    for turn in range(1, max_turns + 1):
        resp = _chat_completion(base_url, api_key, model, messages, tools, max_tokens=max_tokens)
        msg = resp["choices"][0]["message"]
        tool_calls = _extract_tool_calls(msg)
        content = _THINK_RE.sub("", msg.get("content") or "").strip()

        if not tool_calls:
            final_answer = content
            messages.append({"role": "assistant", "content": final_answer})
            break

        # Append assistant message preserving tool_calls for OpenAI-compatible servers
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if msg.get("tool_calls"):
            assistant_msg["tool_calls"] = msg["tool_calls"]
        messages.append(assistant_msg)

        for call_id, name, args in tool_calls:
            if verbose:
                args_preview = json.dumps(args, ensure_ascii=False)
                if len(args_preview) > 140:
                    args_preview = args_preview[:137] + "..."
                print(f"  [Turn {turn}] -> {name}({args_preview})", flush=True)

            res = env.step(name, args)
            if verbose:
                status = "OK" if res.ok else f"ERR:{res.error_type}"
                first_line = res.output.splitlines()[0] if res.output else ""
                if len(first_line) > 120:
                    first_line = first_line[:117] + "..."
                print(f"           <- [{status}] {first_line}", flush=True)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": res.output,
                }
            )
    else:
        final_answer = "(Reached max_turns limit without a final answer.)"

    return final_answer


def main() -> int:
    parser = argparse.ArgumentParser(description="ToolForge Local Copy-on-Write Workspace Assistant")
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="Local file or directory to mount Copy-on-Write (repeatable).",
    )
    parser.add_argument("--ask", default="", help="Single question/task to run non-interactively.")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("TOOLFORGE_API_BASE", "http://localhost:11434/v1"),
        help="OpenAI-compatible base URL (default: local Ollama http://localhost:11434/v1).",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("TOOLFORGE_API_KEY", "ollama"),
        help="API key (default: 'ollama' for local Ollama).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("TOOLFORGE_MODEL", "qwen3-vl:8b"),
        help="Model name (e.g. qwen3-vl:8b, toolforge-4b, deepseek-chat).",
    )
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=0, help="Optional max_tokens cap per turn (0 = server default).")
    parser.add_argument("--read-only-db", action="store_true", help="Disable sql_execute even on the CoW copy.")
    parser.add_argument(
        "--export-dir",
        default="",
        help="Optional directory to export any new files created via write_file.",
    )
    args = parser.parse_args()

    cfg = build_local_workspace_config(
        source_paths=args.source,
        prompt=args.ask or "interactive",
        read_only_db=args.read_only_db,
    )
    env = RealDataAnalysisEnv()
    env.reset(cfg)
    try:
        print(f"[ToolForge] Mounted CoW workspace at: {env.work_dir}")
        print(f"[ToolForge] Model: {args.model} @ {args.base_url} (originals untouched)")
        messages: list[dict[str, Any]] = [{"role": "system", "content": REAL_WORKSPACE_SYSTEM_PROMPT}]

        if args.ask:
            messages.append({"role": "user", "content": args.ask})
            answer = run_turn_loop(
                env,
                messages,
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
            )
            print("\n=== Assistant Answer ===")
            print(answer)
        else:
            print("Type a question (or 'exit' to quit):\n")
            while True:
                try:
                    q = input("You> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not q or q.lower() in {"exit", "quit"}:
                    break
                messages.append({"role": "user", "content": q})
                answer = run_turn_loop(
                    env,
                    messages,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    model=args.model,
                    max_turns=args.max_turns,
                )
                print(f"\nAssistant> {answer}\n")

        if args.export_dir:
            exported = env.export_created_files(args.export_dir)
            if exported:
                print(f"\n[ToolForge] Exported {len(exported)} generated file(s):")
                for p in exported:
                    print(f"  - {p}")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
