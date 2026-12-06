"""Copy-on-Write real-world SQLite / CSV / File data analysis environment.

Mounts real local files, directories, or open-source SQLite databases (such as
Spider / BIRD or a user's own SQLite/CSV workspace) into an isolated temp copy.
Original user files on disk are NEVER modified.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

from toolforge.envs.base import EnvStepResult, StatefulEnv, register_env
from toolforge.sandbox.schemas import SessionTelemetry, VerificationResult
from toolforge.sandbox.tools import (
    MAX_SQL_ROWS,
    PYTHON_TIMEOUT_SEC,
    _PY_HARNESS,
    _check_python_ast,
    _split_sql_statements,
    _truncate,
)
from toolforge.sandbox.verifier import strip_thinking

_ALLOWED_EXTENSIONS = {
    ".sqlite",
    ".sqlite3",
    ".db",
    ".csv",
    ".tsv",
    ".json",
    ".jsonl",
    ".txt",
    ".md",
    ".log",
    ".yaml",
    ".yml",
}
_SQL_READ_RE = re.compile(r"^\s*(SELECT|WITH|PRAGMA|EXPLAIN)\b", re.IGNORECASE)
_SQL_FORBIDDEN_WRITE_RE = re.compile(
    r"\b(DROP|ALTER|ATTACH|DETACH|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)
_ANSWER_LINE_RE = re.compile(r"ANSWER\s*:\s*(.+)", re.IGNORECASE)
_TABLE_IDENT_RE = re.compile(r"[^a-zA-Z0-9_]+")


def _default_tmp_root() -> str:
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        return "/dev/shm/toolforge_real"
    return os.path.join(tempfile.gettempdir(), "toolforge_real")


def _sanitize_ident(name: str) -> str:
    cleaned = _TABLE_IDENT_RE.sub("_", name.strip()).strip("_").lower()
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned


def _normalize_cell(val: Any) -> Any:
    if isinstance(val, float):
        return round(val, 4)
    if isinstance(val, int):
        return val
    if val is None:
        return None
    s = str(val).strip()
    try:
        f = float(s)
        if f.is_integer():
            return int(f)
        return round(f, 4)
    except ValueError:
        return s.lower()


def _normalize_rows(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    return sorted(tuple(_normalize_cell(c) for c in row) for row in rows)


REAL_WORKSPACE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_workspace_files",
            "description": (
                "List databases (.db/.sqlite/.sqlite3), CSV/JSON/Markdown/log files available "
                "in the isolated Copy-on-Write workspace."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {
                        "type": "string",
                        "description": "Optional relative subdirectory to inspect.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": (
                "Run a single read-only SQLite query (SELECT/WITH/PRAGMA/EXPLAIN) on a workspace "
                "database. Auto-selects the primary DB if db_name is omitted. Returns up to 50 rows."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "Single read-only SQL statement."},
                    "db_name": {
                        "type": "string",
                        "description": "Optional relative path to a .db/.sqlite/.sqlite3 file in workspace.",
                    },
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sql_execute",
            "description": (
                "Execute a single transactional write statement (INSERT/UPDATE/DELETE/CREATE TABLE) "
                "on the isolated Copy-on-Write database copy with PRAGMA foreign_keys = ON."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "Single write SQL statement."},
                    "db_name": {
                        "type": "string",
                        "description": "Optional relative path to a workspace SQLite database.",
                    },
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text/CSV/JSON/log/Markdown file inside the workspace with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside workspace."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based end line (default 120)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write an analysis report, cleaned CSV, or JSON output inside the isolated workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative output path inside workspace."},
                    "content": {"type": "string", "description": "UTF-8 text content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute restricted Python (math, statistics, csv, json, sqlite3, re, collections, "
                "datetime) inside the isolated workspace with 3s timeout and no network/OS access."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python script to execute; print() results."},
                },
                "required": ["code"],
            },
        },
    },
]


@register_env("real_data_analysis")
class RealDataAnalysisEnv(StatefulEnv):
    """Copy-on-Write real-world SQLite + CSV + file analysis environment."""

    env_name = "real_data_analysis"

    def __init__(self, base_tmp_dir: Optional[str] = None) -> None:
        super().__init__(base_tmp_dir=base_tmp_dir)
        self.work_dir: Optional[str] = None
        self.primary_db: Optional[str] = None
        self._initial_files: set[str] = set()
        self._created_files: set[str] = set()
        self._last_sql_result: Optional[list[tuple[Any, ...]]] = None
        self._read_only_db: bool = False

    @classmethod
    def tool_schemas(cls) -> list[dict[str, Any]]:
        return list(REAL_WORKSPACE_TOOL_SCHEMAS)

    def reset(self, task_config: dict[str, Any]) -> None:
        self.close()
        self.task_config = dict(task_config)
        self.telemetry = SessionTelemetry()
        self._initial_files = set()
        self._created_files = set()
        self._last_sql_result = None
        self._read_only_db = bool(task_config.get("read_only_db", False))

        root = self.base_tmp_dir or _default_tmp_root()
        os.makedirs(root, exist_ok=True)
        prefix = f"{task_config.get('task_id', 'real')}_"
        self.work_dir = tempfile.mkdtemp(prefix=prefix, dir=root)

        max_file_bytes = int(task_config.get("max_file_mb", 256)) * 1024 * 1024
        sources = list(task_config.get("source_paths", []))
        if task_config.get("db_path"):
            sources.insert(0, task_config["db_path"])

        for raw_src in sources:
            src = Path(raw_src).expanduser().resolve()
            if not src.exists():
                raise FileNotFoundError(f"Source path not found: {src}")
            if src.is_file():
                self._copy_file(src, src.name, max_file_bytes)
            elif src.is_dir():
                for child in sorted(src.iterdir()):
                    if child.name.startswith("."):
                        continue
                    if child.is_file() and child.suffix.lower() in _ALLOWED_EXTENSIONS:
                        self._copy_file(child, child.name, max_file_bytes)

        # Also support inline seed_files (useful for tests / lightweight benchmarks)
        for rel_path, content in (task_config.get("seed_files") or {}).items():
            dst = self.resolve_path(rel_path)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "w", encoding="utf-8") as f:
                f.write(content)
            self._initial_files.add(os.path.relpath(dst, self.work_dir))

        # Auto-load CSVs into csv_tables.db if requested (default True when CSVs exist)
        if task_config.get("auto_load_csv", True):
            self._auto_load_csvs()

        # Detect primary SQLite database
        self.primary_db = self._detect_primary_db(task_config.get("primary_db"))

    def _copy_file(self, src: Path, rel_name: str, max_file_bytes: int) -> None:
        if src.stat().st_size > max_file_bytes:
            return
        dst = self.resolve_path(rel_name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        assert self.work_dir is not None
        self._initial_files.add(os.path.relpath(dst, self.work_dir))

    def _auto_load_csvs(self) -> None:
        assert self.work_dir is not None
        csv_files = sorted(
            p for p in Path(self.work_dir).rglob("*.csv") if p.is_file()
        )
        if not csv_files:
            return
        db_path = os.path.join(self.work_dir, "csv_tables.db")
        conn = sqlite3.connect(db_path)
        try:
            for csv_path in csv_files:
                table_name = _sanitize_ident(csv_path.stem)
                with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
                    reader = csv.reader(f)
                    header = next(reader, None)
                    if not header:
                        continue
                    cols = [_sanitize_ident(c or f"col_{i}") for i, c in enumerate(header)]
                    # Deduplicate column names
                    seen: dict[str, int] = {}
                    unique_cols: list[str] = []
                    for col in cols:
                        cnt = seen.get(col, 0)
                        seen[col] = cnt + 1
                        unique_cols.append(col if cnt == 0 else f"{col}_{cnt}")
                    col_defs = ", ".join(f'"{c}" TEXT' for c in unique_cols)
                    conn.execute(f'CREATE TABLE IF NOT EXISTS "{table_name}" ({col_defs})')
                    placeholders = ", ".join("?" for _ in unique_cols)
                    rows_to_insert = []
                    for row in reader:
                        padded = (row + [""] * len(unique_cols))[: len(unique_cols)]
                        rows_to_insert.append(padded)
                    if rows_to_insert:
                        conn.executemany(
                            f'INSERT INTO "{table_name}" VALUES ({placeholders})',
                            rows_to_insert,
                        )
            conn.commit()
        finally:
            conn.close()
        self._initial_files.add("csv_tables.db")

    def _detect_primary_db(self, preferred: Optional[str]) -> Optional[str]:
        assert self.work_dir is not None
        if preferred:
            cand = self.resolve_path(preferred)
            if os.path.isfile(cand):
                return cand
        dbs = sorted(
            str(p)
            for p in Path(self.work_dir).rglob("*")
            if p.is_file() and p.suffix.lower() in {".sqlite", ".sqlite3", ".db"}
        )
        # Prefer non-csv_tables.db if a real SQLite DB exists
        for db in dbs:
            if os.path.basename(db) != "csv_tables.db":
                return db
        return dbs[0] if dbs else None

    def resolve_path(self, rel_path: str) -> str:
        if self.work_dir is None:
            raise RuntimeError("Workspace not initialized.")
        if not rel_path or os.path.isabs(rel_path):
            raise PermissionError(f"Path must be relative to workspace: {rel_path!r}")
        base = os.path.realpath(self.work_dir)
        joined = os.path.realpath(os.path.join(base, rel_path))
        if joined != base and not joined.startswith(base + os.sep):
            raise PermissionError(f"Path escapes workspace: {rel_path!r}")
        return joined

    def _resolve_db(self, db_name: Optional[str]) -> str:
        assert self.work_dir is not None
        if db_name:
            path = self.resolve_path(db_name)
            if not os.path.isfile(path):
                avail = sorted(
                    os.path.relpath(str(p), self.work_dir)
                    for p in Path(self.work_dir).rglob("*")
                    if p.is_file() and p.suffix.lower() in {".sqlite", ".sqlite3", ".db"}
                )
                hint = f" Available databases: {avail} (or omit db_name to use the default)." if avail else ""
                raise FileNotFoundError(f"Database not found in workspace: {db_name!r}.{hint}")
            return path
        if self.primary_db and os.path.isfile(self.primary_db):
            return self.primary_db
        raise FileNotFoundError("No SQLite database found in workspace.")

    def step(self, tool_name: str, arguments: dict[str, Any]) -> EnvStepResult:
        if self.work_dir is None:
            raise RuntimeError("RealDataAnalysisEnv.reset() must be called before step().")

        self.telemetry.tool_calls_count += 1
        self.telemetry.tool_names_called.append(tool_name)

        if not isinstance(arguments, dict):
            self.telemetry.invalid_tool_calls += 1
            self.telemetry.tool_errors_count += 1
            self.telemetry.had_tool_error = True
            return EnvStepResult(ok=False, output="Tool arguments must be a JSON object.", error_type="invalid_arguments")

        if tool_name == "list_workspace_files":
            res = self._tool_list_files(str(arguments.get("subdir", "")))
        elif tool_name == "sql_query":
            res = self._tool_sql_query(str(arguments.get("sql", "")), arguments.get("db_name"))
        elif tool_name == "sql_execute":
            res = self._tool_sql_execute(str(arguments.get("sql", "")), arguments.get("db_name"))
        elif tool_name == "read_file":
            res = self._tool_read_file(
                str(arguments.get("path", "")),
                int(arguments.get("start_line", 1)),
                int(arguments.get("end_line", 120)),
            )
        elif tool_name == "write_file":
            res = self._tool_write_file(str(arguments.get("path", "")), str(arguments.get("content", "")))
        elif tool_name == "run_python":
            res = self._tool_run_python(str(arguments.get("code", "")))
        else:
            self.telemetry.invalid_tool_calls += 1
            self.telemetry.tool_errors_count += 1
            self.telemetry.had_tool_error = True
            return EnvStepResult(
                ok=False,
                output=f"Unknown tool: {tool_name!r}.",
                error_type="unknown_tool",
            )

        if not res.ok:
            self.telemetry.tool_errors_count += 1
            self.telemetry.had_tool_error = True
        return res

    def _tool_list_files(self, subdir: str) -> EnvStepResult:
        assert self.work_dir is not None
        try:
            target = self.resolve_path(subdir) if subdir.strip() else self.work_dir
        except PermissionError as exc:
            return EnvStepResult(ok=False, output=str(exc), error_type="path_escape")
        if not os.path.isdir(target):
            return EnvStepResult(ok=False, output=f"Directory not found: {subdir!r}", error_type="not_found")
        entries = []
        for p in sorted(Path(target).rglob("*")):
            if p.is_file():
                rel = os.path.relpath(str(p), self.work_dir)
                size_kb = p.stat().st_size / 1024.0
                entries.append(f"- {rel} ({size_kb:.1f} KB)")
        if not entries:
            return EnvStepResult(ok=True, output="(workspace is empty)")
        return EnvStepResult(ok=True, output=_truncate("\n".join(entries)))

    def _tool_sql_query(self, sql: str, db_name: Optional[str]) -> EnvStepResult:
        stmts = _split_sql_statements(sql)
        if len(stmts) != 1:
            return EnvStepResult(
                ok=False,
                output="sql_query accepts exactly one SQL statement.",
                error_type="invalid_sql",
            )
        stmt = stmts[0]
        if not _SQL_READ_RE.match(stmt) or "writable_schema" in stmt.lower():
            return EnvStepResult(
                ok=False,
                output="sql_query only allows read-only SELECT/WITH/PRAGMA/EXPLAIN statements.",
                error_type="readonly_violation",
            )
        try:
            db_path = self._resolve_db(db_name)
        except (PermissionError, FileNotFoundError) as exc:
            return EnvStepResult(ok=False, output=str(exc), error_type="db_not_found")

        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            cur = conn.execute(stmt)
            cols = [d[0] for d in cur.description] if cur.description else []
            all_rows = cur.fetchmany(5000)
            truncated = len(all_rows) > MAX_SQL_ROWS
            rows = all_rows[:MAX_SQL_ROWS]
            self._last_sql_result = list(all_rows)
        except sqlite3.Error as exc:
            return EnvStepResult(ok=False, output=f"SQLite query error: {exc}", error_type="sql_error")
        finally:
            conn.close()

        if not cols:
            return EnvStepResult(ok=True, output="Query returned no columns.")
        lines = [" | ".join(cols), " | ".join("-" * max(3, len(c)) for c in cols)]
        for row in rows:
            lines.append(" | ".join("NULL" if v is None else str(v) for v in row))
        if truncated:
            lines.append(f"... (showing first {MAX_SQL_ROWS} rows)")
        return EnvStepResult(ok=True, output=_truncate("\n".join(lines)))

    def _tool_sql_execute(self, sql: str, db_name: Optional[str]) -> EnvStepResult:
        if self._read_only_db:
            return EnvStepResult(
                ok=False,
                output="Database writes are disabled in read_only_db mode.",
                error_type="readonly_violation",
            )
        stmts = _split_sql_statements(sql)
        if len(stmts) != 1:
            return EnvStepResult(
                ok=False,
                output="sql_execute accepts exactly one SQL statement per call.",
                error_type="invalid_sql",
            )
        stmt = stmts[0]
        if _SQL_FORBIDDEN_WRITE_RE.search(stmt):
            return EnvStepResult(
                ok=False,
                output="Destructive DDL statements (DROP/ALTER/ATTACH/VACUUM) are forbidden.",
                error_type="forbidden_ddl",
            )
        try:
            db_path = self._resolve_db(db_name)
        except (PermissionError, FileNotFoundError) as exc:
            return EnvStepResult(ok=False, output=str(exc), error_type="db_not_found")

        conn = sqlite3.connect(db_path)
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            cur = conn.execute(stmt)
            affected = cur.rowcount
            conn.commit()
            return EnvStepResult(ok=True, output=f"Executed successfully. Rows affected: {affected}")
        except sqlite3.Error as exc:
            conn.rollback()
            return EnvStepResult(ok=False, output=f"SQLite execution error: {exc}", error_type="sql_error")
        finally:
            conn.close()

    def _tool_read_file(self, path: str, start_line: int, end_line: int) -> EnvStepResult:
        try:
            full_path = self.resolve_path(path)
        except PermissionError as exc:
            return EnvStepResult(ok=False, output=str(exc), error_type="path_escape")
        if not os.path.isfile(full_path):
            return EnvStepResult(ok=False, output=f"File not found: {path!r}", error_type="file_not_found")
        start = max(1, start_line)
        end = max(start, min(end_line, start + 200))
        with open(full_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        sliced = lines[start - 1 : end]
        numbered = [f"{i}: {line.rstrip()}" for i, line in enumerate(sliced, start=start)]
        if not numbered:
            return EnvStepResult(ok=True, output="(no lines in requested range)")
        return EnvStepResult(ok=True, output=_truncate("\n".join(numbered)))

    def _tool_write_file(self, path: str, content: str) -> EnvStepResult:
        assert self.work_dir is not None
        try:
            full_path = self.resolve_path(path)
        except PermissionError as exc:
            return EnvStepResult(ok=False, output=str(exc), error_type="path_escape")
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)
        rel = os.path.relpath(full_path, self.work_dir)
        self._created_files.add(rel)
        return EnvStepResult(ok=True, output=f"Wrote {len(content)} characters to {rel}")

    def _tool_run_python(self, code: str) -> EnvStepResult:
        assert self.work_dir is not None
        err = _check_python_ast(code)
        if err is not None:
            return EnvStepResult(ok=False, output=f"Python sandbox violation: {err}", error_type="sandbox_violation")
        env = {
            "PATH": "",
            "HOME": self.work_dir,
            "PYTHONNOUSERSITE": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", _PY_HARNESS],
                input=code,
                cwd=self.work_dir,
                capture_output=True,
                text=True,
                timeout=PYTHON_TIMEOUT_SEC,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return EnvStepResult(
                ok=False,
                output=f"Python execution timed out after {PYTHON_TIMEOUT_SEC:.1f}s.",
                error_type="timeout",
            )
        out = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        if proc.returncode != 0:
            msg = stderr or out or f"Exited with status {proc.returncode}"
            return EnvStepResult(ok=False, output=_truncate(f"Python error:\n{msg}"), error_type="python_error")
        return EnvStepResult(ok=True, output=_truncate(out or "(no stdout)"))

    def export_created_files(self, dest_dir: str) -> list[str]:
        """Safely copy newly created/written report files out of the CoW sandbox."""
        if self.work_dir is None or not self._created_files:
            return []
        os.makedirs(dest_dir, exist_ok=True)
        exported: list[str] = []
        for rel in sorted(self._created_files):
            src = os.path.join(self.work_dir, rel)
            if not os.path.isfile(src):
                continue
            dst = os.path.join(dest_dir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            exported.append(dst)
        return exported

    def verify(self, final_answer: str) -> VerificationResult:
        """Verify against gold_sql execution equivalence, numeric/substring, or irrelevance."""
        cleaned = strip_thinking(final_answer)
        details: list[str] = []
        passed = 0
        total = 0

        # Mode 1: Irrelevance / refusal verification
        if self.task_config.get("task_mode") == "irrelevance":
            total = 1
            refusal_keywords = self.task_config.get(
                "refusal_keywords",
                ["cannot", "not available", "unsupported", "无法", "不支持", "不存在", "缺少", "没有"],
            )
            has_refusal = any(k.lower() in cleaned.lower() for k in refusal_keywords)
            no_mutating_writes = "sql_execute" not in self.telemetry.tool_names_called
            if has_refusal and no_mutating_writes:
                passed = 1
                details.append("PASS irrelevance: properly refused without mutating state")
            else:
                details.append("FAIL irrelevance: missing refusal or performed unwanted write")

        # Mode 2: Spider / BIRD gold SQL execution equivalence
        gold_sql = self.task_config.get("gold_sql")
        if gold_sql:
            total += 1
            try:
                db_path = self._resolve_db(self.task_config.get("primary_db"))
                conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                try:
                    gold_rows = conn.execute(gold_sql).fetchmany(5000)
                finally:
                    conn.close()
                norm_gold = _normalize_rows(gold_rows)
                matched = False
                if self._last_sql_result is not None and _normalize_rows(self._last_sql_result) == norm_gold:
                    matched = True
                elif len(gold_rows) == 1 and len(gold_rows[0]) == 1:
                    # Single scalar value check against ANSWER: line or final text
                    m = _ANSWER_LINE_RE.search(cleaned)
                    ans_text = m.group(1).strip() if m else cleaned
                    target_scalar = _normalize_cell(gold_rows[0][0])
                    if str(target_scalar).lower() in ans_text.lower():
                        matched = True
                if matched:
                    passed += 1
                    details.append("PASS gold_sql execution equivalence")
                else:
                    details.append(f"FAIL gold_sql mismatch: expected {norm_gold[:5]}")
            except Exception as exc:
                details.append(f"FAIL gold_sql evaluation error: {exc}")

        # Mode 3: Expected file assertions
        for fa in self.task_config.get("file_assertions", []):
            total += 1
            try:
                full = self.resolve_path(fa["path"])
                if not os.path.isfile(full):
                    details.append(f"FAIL file missing: {fa['path']}")
                    continue
                text = Path(full).read_text(encoding="utf-8", errors="replace")
                subs = fa.get("must_contain", [])
                if all(s in text for s in subs):
                    passed += 1
                    details.append(f"PASS file {fa['path']}")
                else:
                    details.append(f"FAIL file {fa['path']} missing required substrings")
            except PermissionError:
                details.append(f"FAIL file path escape: {fa.get('path')}")

        # Mode 4: Expected answer substring / numeric match
        if "expected_answer" in self.task_config and self.task_config["expected_answer"] is not None:
            total += 1
            exp = self.task_config["expected_answer"]
            m = _ANSWER_LINE_RE.search(cleaned)
            ans_text = m.group(1).strip() if m else cleaned
            if isinstance(exp, (int, float)):
                nums = re.findall(r"-?\d+(?:\.\d+)?", ans_text)
                tol = float(self.task_config.get("tolerance", 1e-2))
                if any(abs(float(n) - float(exp)) <= tol for n in nums):
                    passed += 1
                    details.append(f"PASS numeric answer {exp}")
                else:
                    details.append(f"FAIL numeric answer expected {exp}")
            else:
                if str(exp).lower() in ans_text.lower():
                    passed += 1
                    details.append(f"PASS answer contains {exp!r}")
                else:
                    details.append(f"FAIL answer expected {exp!r}")

        task_passed = total > 0 and passed == total
        partial = 0.3 if (not task_passed and passed > 0) else 0.0
        failed_checks = [d for d in details if d.startswith("FAIL")]
        return VerificationResult(
            task_id=str(self.task_config.get("task_id", "real_task")),
            family=str(self.task_config.get("family", self.env_name)),
            task_passed=task_passed,
            partial_score=partial,
            critical_violation=False,
            passed_checks=passed,
            total_checks=total,
            failed_checks=failed_checks,
            invalid_tool_calls=self.telemetry.invalid_tool_calls,
            tool_calls_count=self.telemetry.tool_calls_count,
            tool_errors_count=self.telemetry.tool_errors_count,
            had_tool_error=self.telemetry.had_tool_error,
            recovered_from_error=bool(task_passed and self.telemetry.had_tool_error),
            turns_used=self.telemetry.turns_used,
            optimal_turns=int(self.task_config.get("optimal_turns", 3)),
            exhausted_turns=self.telemetry.exhausted_turns,
        )

    def close(self) -> None:
        if self.work_dir and os.path.isdir(self.work_dir):
            shutil.rmtree(self.work_dir, ignore_errors=True)
        self.work_dir = None
        self.primary_db = None
