"""Zero-dependency Stdio MCP Server: Local Copy-on-Write Data Worker for Coding Agents.

Lets frontier Coding Agents (Antigravity, Codex, Claude Code, DeepSeek Harness, Cursor)
offload noisy multi-turn SQLite/CSV/log exploration to a local small model (Ollama or
a ToolForge-RL 4B vLLM endpoint) inside an isolated Copy-on-Write sandbox — saving
expensive frontier quota while guaranteeing original files are never modified.

Run:
    PYTHONPATH=. python3 -m toolforge.mcp_server
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from toolforge.envs.real_workspace import RealDataAnalysisEnv
from toolforge.tasks.real_world_loader import REAL_WORKSPACE_SYSTEM_PROMPT, build_local_workspace_config

SERVER_NAME = "toolforge-data-worker"
SERVER_VERSION = "0.2.0"
PROTOCOL_VERSION = "2024-11-05"

_HERMES_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "delegate_data_analysis",
        "description": (
            "Offload multi-turn analysis of local SQLite databases, CSVs (auto-loaded into SQLite), "
            "JSON, Markdown, or log files to a local small-model worker (Ollama / local ToolForge-RL 4B) "
            "inside a Copy-on-Write isolated sandbox. Saves frontier Coding Agent quota by returning only "
            "the concise verified answer and execution trace; original files are never modified."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Absolute or relative paths to local files or folders (.sqlite/.db/.csv/.json/.md/.log).",
                },
                "question": {
                    "type": "string",
                    "description": "Concrete analysis task or question for the local worker to solve.",
                },
                "read_only_db": {
                    "type": "boolean",
                    "default": True,
                    "description": "Disable sql_execute even on the Copy-on-Write copy (default true).",
                },
                "max_turns": {
                    "type": "integer",
                    "default": 8,
                    "description": "Maximum tool-use turns for the local worker (default 8).",
                },
                "export_dir": {
                    "type": "string",
                    "default": "",
                    "description": "Optional directory to export any new report files written by the worker.",
                },
                "model": {
                    "type": "string",
                    "default": "",
                    "description": "Optional model override (defaults to TOOLFORGE_MODEL env or qwen3-vl:8b).",
                },
                "base_url": {
                    "type": "string",
                    "default": "",
                    "description": "Optional OpenAI-compatible base URL override (defaults to TOOLFORGE_API_BASE or Ollama).",
                },
            },
            "required": ["source_paths", "question"],
        },
    },
    {
        "name": "cow_inspect_workspace",
        "description": (
            "Deterministically inspect local SQLite databases, CSVs (auto-loaded into SQLite), JSON, or logs "
            "inside an isolated Copy-on-Write sandbox (zero LLM tokens). Returns file inventory, SQLite DDL "
            "schemas, row counts, and up to 3 sample rows per table in one compact response."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Local file or directory paths to inspect read-only via CoW copy.",
                },
                "sample_rows": {
                    "type": "integer",
                    "default": 3,
                    "description": "Sample rows per SQLite table (0-5, default 3).",
                },
            },
            "required": ["source_paths"],
        },
    },
    {
        "name": "cow_sql_query",
        "description": (
            "Run a deterministic read-only SQL query against a Copy-on-Write copy of any local SQLite "
            "database or CSV file/folder (CSVs are auto-loaded into SQLite tables by filename stem). "
            "Zero LLM cost and original files are never touched."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Local SQLite DB or CSV file/folder paths.",
                },
                "sql": {
                    "type": "string",
                    "description": "Single read-only SELECT / WITH / PRAGMA SQLite query.",
                },
                "db_name": {
                    "type": "string",
                    "default": "",
                    "description": "Optional database filename inside workspace (omit to use default DB).",
                },
            },
            "required": ["source_paths", "sql"],
        },
    },
]


def _chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float = 0.0,
    timeout: int = 180,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "stream": False,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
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
        raise RuntimeError(f"Worker LLM HTTP {exc.code} at {url}: {body[:300]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach local worker LLM at {url}: {exc.reason}. "
            "Start Ollama (`ollama serve`) or your ToolForge vLLM endpoint, or set TOOLFORGE_API_BASE."
        ) from exc


def _extract_tool_calls(msg: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    calls: list[tuple[str, str, dict[str, Any]]] = []
    for idx, tc in enumerate(msg.get("tool_calls") or []):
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
        if name:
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


def _handle_cow_inspect(args: dict[str, Any]) -> dict[str, Any]:
    source_paths = args.get("source_paths") or []
    sample_rows = max(0, min(5, int(args.get("sample_rows", 3))))
    cfg = build_local_workspace_config(source_paths=source_paths, prompt="inspect", read_only_db=True)
    env = RealDataAnalysisEnv()
    env.reset(cfg)
    try:
        files_res = env.step("list_workspace_files", {})
        assert env.work_dir is not None
        db_paths = sorted(
            p for p in Path(env.work_dir).rglob("*") if p.is_file() and p.suffix.lower() in {".sqlite", ".sqlite3", ".db"}
        )
        databases: list[dict[str, Any]] = []
        for dbp in db_paths:
            rel = os.path.relpath(str(dbp), env.work_dir)
            conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
            try:
                tables_raw = conn.execute(
                    "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
                tables_info = []
                for tname, ddl in tables_raw:
                    cnt = conn.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]
                    samples = []
                    if sample_rows > 0:
                        cur = conn.execute(f'SELECT * FROM "{tname}" LIMIT {sample_rows}')
                        cols = [d[0] for d in cur.description] if cur.description else []
                        samples = [dict(zip(cols, row)) for row in cur.fetchall()]
                    tables_info.append({"table": tname, "rows": cnt, "ddl": ddl, "sample_rows": samples})
                databases.append({"db_name": rel, "tables": tables_info})
            finally:
                conn.close()

        return {
            "files": files_res.output,
            "databases": databases,
            "cow_isolated": True,
        }
    finally:
        env.close()


def _handle_cow_sql_query(args: dict[str, Any]) -> dict[str, Any]:
    source_paths = args.get("source_paths") or []
    sql = str(args.get("sql", ""))
    db_name = str(args.get("db_name", "")).strip() or None
    cfg = build_local_workspace_config(source_paths=source_paths, prompt="sql_query", read_only_db=True)
    env = RealDataAnalysisEnv()
    env.reset(cfg)
    try:
        step_args: dict[str, Any] = {"sql": sql}
        if db_name:
            step_args["db_name"] = db_name
        res = env.step("sql_query", step_args)
        return {
            "ok": res.ok,
            "error_type": res.error_type,
            "output": res.output,
            "cow_isolated": True,
        }
    finally:
        env.close()


def _handle_delegate_data_analysis(args: dict[str, Any]) -> dict[str, Any]:
    source_paths = args.get("source_paths") or []
    question = str(args.get("question", "")).strip()
    read_only_db = bool(args.get("read_only_db", True))
    max_turns = max(1, min(16, int(args.get("max_turns", 8))))
    export_dir = str(args.get("export_dir", "")).strip()

    base_url = str(args.get("base_url", "")).strip() or os.environ.get(
        "TOOLFORGE_API_BASE", "http://localhost:11434/v1"
    )
    api_key = os.environ.get("TOOLFORGE_API_KEY", "ollama")
    model = str(args.get("model", "")).strip() or os.environ.get("TOOLFORGE_MODEL", "qwen3-vl:8b")
    disable_thinking = os.environ.get("TOOLFORGE_DISABLE_THINKING", "0").lower() in {"1", "true", "yes"}

    cfg = build_local_workspace_config(source_paths=source_paths, prompt=question, read_only_db=read_only_db)
    env = RealDataAnalysisEnv()
    env.reset(cfg)
    try:
        tools = env.tool_schemas()
        if read_only_db:
            tools = [t for t in tools if t["function"]["name"] != "sql_execute"]

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": REAL_WORKSPACE_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        trace_summary: list[dict[str, Any]] = []
        final_answer = ""

        for turn in range(1, max_turns + 1):
            env.telemetry.turns_used = turn
            resp = _chat_completion(
                base_url,
                api_key,
                model,
                messages,
                tools,
                temperature=0.0,
                disable_thinking=disable_thinking,
            )
            msg = resp["choices"][0]["message"]
            tool_calls = _extract_tool_calls(msg)
            content = _THINK_RE.sub("", msg.get("content") or "").strip()

            if not tool_calls:
                final_answer = content
                break

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if msg.get("tool_calls"):
                assistant_msg["tool_calls"] = msg["tool_calls"]
            messages.append(assistant_msg)

            for call_id, name, targs in tool_calls:
                res = env.step(name, targs)
                trace_summary.append(
                    {
                        "turn": turn,
                        "tool": name,
                        "ok": res.ok,
                        "error_type": res.error_type,
                        "output_preview": res.output[:180],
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
            final_answer = "(Local worker reached max_turns without a final summary; see trace_summary.)"

        exported = env.export_created_files(export_dir) if export_dir else []
        return {
            "answer": final_answer,
            "worker_model": model,
            "worker_endpoint": base_url,
            "turns_used": env.telemetry.turns_used,
            "tool_calls_count": env.telemetry.tool_calls_count,
            "tool_errors_count": env.telemetry.tool_errors_count,
            "exported_files": exported,
            "cow_isolated": True,
            "trace_summary": trace_summary,
        }
    finally:
        env.close()


def handle_jsonrpc_message(msg: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Process one JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or (msg_id is None and str(method).startswith("notifications/")):
        return None

    def _ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def _err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        client_proto = params.get("protocolVersion") or PROTOCOL_VERSION
        return _ok(
            {
                "protocolVersion": client_proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            }
        )

    if method == "ping":
        return _ok({})

    if method == "tools/list":
        return _ok({"tools": MCP_TOOLS})

    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        try:
            if tool_name == "cow_inspect_workspace":
                result_obj = _handle_cow_inspect(arguments)
            elif tool_name == "cow_sql_query":
                result_obj = _handle_cow_sql_query(arguments)
            elif tool_name == "delegate_data_analysis":
                result_obj = _handle_delegate_data_analysis(arguments)
            else:
                return _err(-32602, f"Unknown tool: {tool_name!r}")
            return _ok(
                {
                    "content": [{"type": "text", "text": json.dumps(result_obj, ensure_ascii=False, indent=2)}],
                    "isError": False,
                }
            )
        except Exception as exc:
            return _ok(
                {
                    "content": [{"type": "text", "text": f"ToolForge MCP error: {exc}"}],
                    "isError": True,
                }
            )

    return _err(-32601, f"Method not found: {method!r}")


def _read_message(stream: Any) -> Optional[tuple[dict[str, Any], bool]]:
    """Read either a newline-delimited JSON-RPC line or Content-Length framed message."""
    while True:
        raw = stream.readline()
        if not raw:
            return None
        line = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, bytes) else raw.strip()
        if not line:
            continue
        if line.lower().startswith("content-length:"):
            length = int(line.split(":", 1)[1].strip())
            # Drain remaining headers until blank line
            while True:
                hdr = stream.readline()
                if not hdr:
                    return None
                if (hdr.decode("utf-8", errors="replace") if isinstance(hdr, bytes) else hdr).strip() == "":
                    break
            body = stream.read(length)
            text = body.decode("utf-8") if isinstance(body, bytes) else body
            return json.loads(text), True
        return json.loads(line), False


def _write_message(stream: Any, payload: dict[str, Any], use_content_length: bool) -> None:
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if use_content_length:
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def main() -> int:
    in_stream = sys.stdin.buffer
    out_stream = sys.stdout.buffer
    while True:
        try:
            item = _read_message(in_stream)
        except json.JSONDecodeError as exc:
            _write_message(
                out_stream,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                False,
            )
            continue
        if item is None:
            break
        msg, use_cl = item
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            _write_message(out_stream, resp, use_cl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
