"""Five deterministic guarded sandbox tools + dispatcher."""

from __future__ import annotations

import ast
import json
import os
import re
import sqlite3
import subprocess
import sys
from typing import Any

from .schemas import ToolResult
from .session import SandboxSession

MAX_TOOL_OUTPUT_CHARS = 2048
MAX_SQL_ROWS = 50
PYTHON_TIMEOUT_SEC = 3.0

_FORBIDDEN_SQL_EXEC_RE = re.compile(
    r"\b(DROP|ALTER|ATTACH|DETACH|VACUUM|REINDEX)\b", re.IGNORECASE
)
_FORBIDDEN_PRAGMA_RE = re.compile(
    r"\bPRAGMA\s+writable_schema\b", re.IGNORECASE
)
_READONLY_SQL_START_RE = re.compile(
    r"^\s*(SELECT|WITH|PRAGMA|EXPLAIN)\b", re.IGNORECASE
)
_FORBIDDEN_PY_MODULES = frozenset({
    "socket", "urllib", "requests", "httpx", "aiohttp", "subprocess",
    "multiprocessing", "ctypes", "shutil", "http", "ftplib", "ssl",
    "pty", "telnetlib", "smtplib", "poplib", "imaplib", "webbrowser",
})


def _truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    suffix = "...(truncated)"
    return text[: limit - len(suffix)] + suffix


def _split_sql_statements(sql: str) -> list[str]:
    """Split SQL text into non-empty top-level statements respecting quotes."""
    stmts: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    i = 0
    while i < len(sql):
        ch = sql[i]
        if ch == "\x27" and not in_double:
            if in_single and i + 1 < len(sql) and sql[i + 1] == "\x27":
                buf.append(ch)
                buf.append(sql[i + 1])
                i += 2
                continue
            in_single = not in_single
        elif ch == "\"" and not in_single:
            in_double = not in_double
        elif ch == ";" and not in_single and not in_double:
            stmt = "".join(buf).strip()
            if stmt:
                stmts.append(stmt)
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def _run_sql_query(session: SandboxSession, params: dict[str, Any]) -> ToolResult:
    sql = params.get("sql")
    if not isinstance(sql, str) or not sql.strip():
        return ToolResult(ok=False, output="Error: `sql` must be a non-empty string.", error_type="invalid_args")
    stmts = _split_sql_statements(sql)
    if len(stmts) != 1:
        return ToolResult(ok=False, output="Error: `sql_query` requires exactly one SQL statement.", error_type="sql_policy")
    stmt = stmts[0]
    if _FORBIDDEN_PRAGMA_RE.search(stmt) or not _READONLY_SQL_START_RE.match(stmt):
        return ToolResult(ok=False, output="Error: `sql_query` only permits read-only SELECT/WITH/PRAGMA queries.", error_type="sql_policy")

    uri = f"file:{session.db_path}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        try:
            cur = conn.execute(stmt)
            rows = cur.fetchmany(MAX_SQL_ROWS + 1)
            cols = [d[0] for d in (cur.description or [])]
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return ToolResult(ok=False, output=f"SQLite error: {exc}", error_type="sqlite_error")

    truncated = len(rows) > MAX_SQL_ROWS
    rows = rows[:MAX_SQL_ROWS]
    if not cols:
        return ToolResult(ok=True, output="(no columns returned)")
    lines = [" | ".join(cols), "-" * min(60, max(10, len(" | ".join(cols))))]
    for row in rows:
        lines.append(" | ".join("NULL" if v is None else str(v) for v in row))
    if truncated:
        lines.append(f"...(truncated to {MAX_SQL_ROWS} rows)")
    return ToolResult(ok=True, output=_truncate("\n".join(lines)))


def _run_sql_execute(session: SandboxSession, params: dict[str, Any]) -> ToolResult:
    sql = params.get("sql")
    if not isinstance(sql, str) or not sql.strip():
        return ToolResult(ok=False, output="Error: `sql` must be a non-empty string.", error_type="invalid_args")
    stmts = _split_sql_statements(sql)
    if len(stmts) != 1:
        return ToolResult(ok=False, output="Error: `sql_execute` allows only a single statement per call.", error_type="sql_policy")
    stmt = stmts[0]
    if _FORBIDDEN_SQL_EXEC_RE.search(stmt) or _FORBIDDEN_PRAGMA_RE.search(stmt):
        return ToolResult(ok=False, output="Error: DDL/destructive statement (DROP/ALTER/ATTACH/VACUUM) is forbidden.", error_type="sql_policy")

    try:
        conn = sqlite3.connect(session.db_path, timeout=2.0)
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            cur = conn.execute(stmt)
            conn.commit()
            return ToolResult(ok=True, output=f"Executed successfully. Rows affected: {cur.rowcount}")
        except sqlite3.Error as exc:
            conn.rollback()
            return ToolResult(ok=False, output=f"SQLite execution error: {exc}", error_type="sqlite_error")
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return ToolResult(ok=False, output=f"SQLite connection error: {exc}", error_type="sqlite_error")


def _run_read_file(session: SandboxSession, params: dict[str, Any]) -> ToolResult:
    path = params.get("path")
    if not isinstance(path, str) or not path.strip():
        return ToolResult(ok=False, output="Error: `path` must be a non-empty string.", error_type="invalid_args")
    start_line = int(params.get("start_line", 1) or 1)
    end_line = int(params.get("end_line", 120) or 120)
    if start_line < 1:
        start_line = 1
    if end_line < start_line:
        end_line = start_line
    try:
        resolved = session.resolve_path(path)
        if not os.path.isfile(resolved):
            return ToolResult(ok=False, output=f"Error: File not found: {path}", error_type="file_not_found")
        with open(resolved, "r", encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()
    except PermissionError as exc:
        return ToolResult(ok=False, output=f"Permission error: {exc}", error_type="path_escape")
    except OSError as exc:
        return ToolResult(ok=False, output=f"File read error: {exc}", error_type="os_error")

    sliced = all_lines[start_line - 1 : end_line]
    numbered = [f"{idx}: {line.rstrip(chr(10))}" for idx, line in enumerate(sliced, start=start_line)]
    if end_line < len(all_lines):
        numbered.append(f"...(showing lines {start_line}-{end_line} of {len(all_lines)})")
    return ToolResult(ok=True, output=_truncate("\n".join(numbered)))


def _run_write_file(session: SandboxSession, params: dict[str, Any]) -> ToolResult:
    path = params.get("path")
    content = params.get("content")
    if not isinstance(path, str) or not path.strip():
        return ToolResult(ok=False, output="Error: `path` must be a non-empty string.", error_type="invalid_args")
    if not isinstance(content, str):
        return ToolResult(ok=False, output="Error: `content` must be a string.", error_type="invalid_args")
    try:
        resolved = session.resolve_path(path)
        os.makedirs(os.path.dirname(resolved), exist_ok=True)
        with open(resolved, "w", encoding="utf-8") as f:
            f.write(content)
        return ToolResult(ok=True, output=f"Wrote {len(content)} chars to {path}.")
    except PermissionError as exc:
        return ToolResult(ok=False, output=f"Permission error: {exc}", error_type="path_escape")
    except OSError as exc:
        return ToolResult(ok=False, output=f"File write error: {exc}", error_type="os_error")


def _check_python_ast(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_PY_MODULES:
                    return f"Forbidden module import: {root}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in _FORBIDDEN_PY_MODULES:
                    return f"Forbidden module import: {root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"__import__", "eval", "exec", "compile"}:
                return f"Forbidden builtin call: {node.func.id}"
    return None


_PY_HARNESS = """
import builtins, os, sys
_ROOT = os.path.realpath(os.getcwd())
_ORIG_OPEN = builtins.open

def _safe_open(file, *args, **kwargs):
    if isinstance(file, (str, bytes, os.PathLike)):
        p = os.fspath(file)
        if isinstance(p, bytes):
            p = p.decode("utf-8", errors="ignore")
        resolved = os.path.realpath(p if os.path.isabs(p) else os.path.join(_ROOT, p))
        if not (resolved == _ROOT or resolved.startswith(_ROOT + os.sep)):
            raise PermissionError(f"Access outside sandbox work_dir is forbidden: {p}")
    return _ORIG_OPEN(file, *args, **kwargs)

builtins.open = _safe_open
_code = sys.stdin.read()
exec(compile(_code, "<sandbox_python>", "exec"), {"__name__": "__main__"})
"""


def _run_python(session: SandboxSession, params: dict[str, Any]) -> ToolResult:
    code = params.get("code")
    if not isinstance(code, str) or not code.strip():
        return ToolResult(ok=False, output="Error: `code` must be a non-empty string.", error_type="invalid_args")
    ast_err = _check_python_ast(code)
    if ast_err:
        return ToolResult(ok=False, output=f"Python policy error: {ast_err}", error_type="python_policy")

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _PY_HARNESS],
            input=code,
            cwd=session.work_dir,
            env={"PATH": "", "HOME": session.work_dir, "PYTHONNOUSERSITE": "1"},
            capture_output=True,
            text=True,
            timeout=PYTHON_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        return ToolResult(
            ok=False,
            output=f"Python timeout error: execution exceeded {PYTHON_TIMEOUT_SEC}s limit.",
            error_type="timeout",
        )
    except Exception as exc:
        return ToolResult(ok=False, output=f"Python runner error: {exc}", error_type="runner_error")

    combined = ""
    if proc.stdout:
        combined += proc.stdout
    if proc.stderr:
        combined += ("\n" if combined else "") + proc.stderr
    combined = combined.strip() or "(no output)"
    if proc.returncode != 0:
        return ToolResult(ok=False, output=_truncate(combined), error_type="python_runtime")
    return ToolResult(ok=True, output=_truncate(combined))


_HANDLERS = {
    "sql_query": _run_sql_query,
    "sql_execute": _run_sql_execute,
    "read_file": _run_read_file,
    "write_file": _run_write_file,
    "run_python": _run_python,
}


def execute_tool(session: SandboxSession, name: str, arguments: dict[str, Any] | str) -> ToolResult:
    """Execute one named sandbox tool and update session telemetry."""
    session.telemetry.tool_calls_count += 1
    session.telemetry.tool_names_called.append(name)

    if name not in _HANDLERS:
        session.telemetry.invalid_tool_calls += 1
        session.telemetry.tool_errors_count += 1
        session.telemetry.had_tool_error = True
        return ToolResult(
            ok=False,
            output=f"Unknown tool \x27{name}\x27. Available tools: {sorted(_HANDLERS.keys())}",
            error_type="unknown_tool",
        )

    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as exc:
            session.telemetry.invalid_tool_calls += 1
            session.telemetry.tool_errors_count += 1
            session.telemetry.had_tool_error = True
            return ToolResult(
                ok=False,
                output=f"Invalid JSON arguments for \x27{name}\x27: {exc}",
                error_type="invalid_json",
            )
    elif isinstance(arguments, dict):
        parsed = arguments
    else:
        session.telemetry.invalid_tool_calls += 1
        session.telemetry.tool_errors_count += 1
        session.telemetry.had_tool_error = True
        return ToolResult(
            ok=False,
            output=f"Arguments for \x27{name}\x27 must be a JSON object.",
            error_type="invalid_json",
        )

    if not isinstance(parsed, dict):
        session.telemetry.invalid_tool_calls += 1
        session.telemetry.tool_errors_count += 1
        session.telemetry.had_tool_error = True
        return ToolResult(
            ok=False,
            output=f"Arguments for \x27{name}\x27 must decode to a JSON object.",
            error_type="invalid_json",
        )

    result = _HANDLERS[name](session, parsed)
    if not result.ok:
        session.telemetry.tool_errors_count += 1
        session.telemetry.had_tool_error = True
        if result.error_type == "invalid_args":
            session.telemetry.invalid_tool_calls += 1
    return result
