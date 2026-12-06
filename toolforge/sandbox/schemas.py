"""Pydantic schemas for tasks, sandbox execution, verification, and rewards."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class DBAssertion(BaseModel):
    """A deterministic SQL check against sandbox.db."""

    name: str
    sql: str
    expected: Any
    critical: bool = True
    tolerance: float = 1e-4


class FileAssertion(BaseModel):
    """A deterministic check against a file inside sandbox work_dir."""

    name: str
    path: str
    must_exist: bool = True
    contains: list[str] = Field(default_factory=list)
    json_equals: dict[str, Any] | None = None
    critical: bool = True


class OracleCall(BaseModel):
    """A single oracle tool invocation used for dataset validation."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class TaskSpec(BaseModel):
    """Complete self-contained specification of a multi-turn sandbox task."""

    task_id: str
    family: Literal["F1", "F2", "F3", "F4", "F5"]
    split: Literal["train", "val", "test_id", "test_ood", "smoke"]
    prompt: str
    seed_sql: str
    seed_files: dict[str, str] = Field(default_factory=dict)
    db_assertions: list[DBAssertion] = Field(default_factory=list)
    file_assertions: list[FileAssertion] = Field(default_factory=list)
    expected_answer: Any = None
    answer_type: Literal["none", "exact", "numeric", "json_set"] = "none"
    answer_tolerance: float = 1e-3
    optimal_turns: int = 3
    max_turns: int = 6
    domain_tag: str = ""
    oracle_calls: list[OracleCall] = Field(default_factory=list)
    oracle_answer: str = ""


class ToolResult(BaseModel):
    """Result returned from executing a sandbox tool."""

    ok: bool
    output: str
    error_type: Optional[str] = None


class SessionTelemetry(BaseModel):
    """Execution telemetry accumulated across one trajectory."""

    tool_calls_count: int = 0
    tool_errors_count: int = 0
    invalid_tool_calls: int = 0
    had_tool_error: bool = False
    turns_used: int = 0
    exhausted_turns: bool = False
    tool_names_called: list[str] = Field(default_factory=list)


class VerificationResult(BaseModel):
    """Deterministic post-trajectory verification record (pure JSON-serializable)."""

    task_id: str
    family: str
    task_passed: bool
    partial_score: float = 0.0
    critical_violation: bool = False
    passed_checks: int = 0
    total_checks: int = 0
    failed_checks: list[str] = Field(default_factory=list)
    invalid_tool_calls: int = 0
    tool_calls_count: int = 0
    tool_errors_count: int = 0
    had_tool_error: bool = False
    recovered_from_error: bool = False
    turns_used: int = 0
    optimal_turns: int = 3
    exhausted_turns: bool = False


class RewardBreakdown(BaseModel):
    """Reward decomposition for logging and Reward Hacking analysis."""

    r_total: float
    r_task: float
    r_format: float
    p_step: float
    mode: Literal["composite", "outcome_only", "ungated_format_control"]
