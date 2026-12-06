"""Deterministic programmatic verifier for sandbox DB, files, and final answer."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from typing import Any

from .schemas import DBAssertion, FileAssertion, TaskSpec, VerificationResult
from .session import SandboxSession

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def _compare_values(actual: Any, expected: Any, tolerance: float) -> bool:
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if actual is None:
            return False
        try:
            return abs(float(actual) - float(expected)) <= tolerance
        except (TypeError, ValueError):
            return False
    return actual == expected


def _check_db_assertion(db_path: str, assertion: DBAssertion) -> bool:
    uri = f"file:{db_path}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        try:
            rows = conn.execute(assertion.sql).fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return False

    if isinstance(assertion.expected, list):
        flat = [r[0] if len(r) == 1 else list(r) for r in rows]
        return flat == assertion.expected

    if not rows:
        return assertion.expected is None
    val = rows[0][0] if len(rows[0]) == 1 else list(rows[0])
    return _compare_values(val, assertion.expected, assertion.tolerance)


def _check_file_assertion(session: SandboxSession, fa: FileAssertion) -> bool:
    try:
        resolved = session.resolve_path(fa.path)
    except PermissionError:
        return False

    exists = os.path.isfile(resolved)
    if fa.must_exist and not exists:
        return False
    if not exists:
        return not fa.must_exist

    with open(resolved, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    for needle in fa.contains:
        if needle not in content:
            return False

    if fa.json_equals is not None:
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return False
        if not isinstance(parsed, dict):
            return False
        for k, v in fa.json_equals.items():
            if k not in parsed or parsed[k] != v:
                return False

    return True


def _check_answer(task_spec: TaskSpec, final_answer: str) -> bool:
    cleaned = strip_thinking(final_answer)
    if not cleaned:
        return False

    if task_spec.answer_type == "numeric":
        try:
            expected_num = float(task_spec.expected_answer)
        except (TypeError, ValueError):
            return False
        nums = _NUM_RE.findall(cleaned.replace(",", ""))
        if not nums:
            return False
        # Check last number in cleaned answer (handles prose around final result)
        try:
            last_num = float(nums[-1])
        except ValueError:
            return False
        return abs(last_num - expected_num) <= task_spec.answer_tolerance

    if task_spec.answer_type == "exact":
        exp = str(task_spec.expected_answer).strip()
        # Support explicit "ANSWER: <val>" or standalone match
        m = re.search(r"ANSWER\s*:\s*(.+)", cleaned, re.IGNORECASE)
        candidate = m.group(1).strip() if m else cleaned
        candidate_norm = candidate.strip(" \t\r\n.`*")
        return candidate_norm.lower() == exp.lower() or exp.lower() in candidate_norm.lower().splitlines()[-1]

    if task_spec.answer_type == "json_set":
        expected_set = {str(x).strip().lower() for x in (task_spec.expected_answer or [])}
        m = re.search(r"\[[^\]]*\]", cleaned, re.DOTALL)
        if m:
            try:
                arr = json.loads(m.group(0))
                if isinstance(arr, list):
                    return {str(x).strip().lower() for x in arr} == expected_set
            except json.JSONDecodeError:
                pass
        # Fallback: comma-separated on final line
        tail = cleaned.splitlines()[-1]
        tail = re.sub(r"^ANSWER\s*:\s*", "", tail, flags=re.IGNORECASE)
        tokens = {t.strip(" \t.`*\"\x27").lower() for t in tail.split(",") if t.strip()}
        return tokens == expected_set

    return True


def verify_session(
    session: SandboxSession,
    task_spec: TaskSpec,
    final_answer: str,
) -> VerificationResult:
    """Run all deterministic DB, file, and answer assertions against a sandbox session."""
    passed_checks = 0
    total_checks = 0
    failed_checks: list[str] = []
    critical_violation = False
    state_passed = 0

    for db_chk in task_spec.db_assertions:
        total_checks += 1
        if _check_db_assertion(session.db_path, db_chk):
            passed_checks += 1
            state_passed += 1
        else:
            failed_checks.append(f"db:{db_chk.name}")
            if db_chk.critical:
                critical_violation = True

    for f_chk in task_spec.file_assertions:
        total_checks += 1
        if _check_file_assertion(session, f_chk):
            passed_checks += 1
            state_passed += 1
        else:
            failed_checks.append(f"file:{f_chk.name}")
            if f_chk.critical:
                critical_violation = True

    if task_spec.answer_type != "none":
        total_checks += 1
        if _check_answer(task_spec, final_answer):
            passed_checks += 1
        else:
            failed_checks.append("answer")

    task_passed = total_checks > 0 and passed_checks == total_checks
    state_total = len(task_spec.db_assertions) + len(task_spec.file_assertions)
    partial_score = 0.0
    if not task_passed and not critical_violation and state_total > 0 and state_passed > 0:
        partial_score = 0.3

    tel = session.telemetry
    return VerificationResult(
        task_id=task_spec.task_id,
        family=task_spec.family,
        task_passed=task_passed,
        partial_score=partial_score,
        critical_violation=critical_violation,
        passed_checks=passed_checks,
        total_checks=total_checks,
        failed_checks=failed_checks,
        invalid_tool_calls=tel.invalid_tool_calls,
        tool_calls_count=tel.tool_calls_count,
        tool_errors_count=tel.tool_errors_count,
        had_tool_error=tel.had_tool_error,
        recovered_from_error=bool(tel.had_tool_error and task_passed),
        turns_used=tel.turns_used,
        optimal_turns=task_spec.optimal_turns,
        exhausted_turns=tel.exhausted_turns,
    )
