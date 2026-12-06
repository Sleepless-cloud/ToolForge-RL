"""3-mode deterministic reward engine (composite, outcome_only, ungated_format_control)."""

from __future__ import annotations

from typing import Literal

from toolforge.sandbox.schemas import RewardBreakdown, VerificationResult

RewardMode = Literal["composite", "outcome_only", "ungated_format_control"]


def compute_reward(
    verif: VerificationResult,
    mode: RewardMode = "composite",
) -> RewardBreakdown:
    """Compute scalar reward and component breakdown from VerificationResult."""
    if mode == "outcome_only":
        r_task = 1.0 if verif.task_passed else 0.0
        return RewardBreakdown(
            r_total=r_task,
            r_task=r_task,
            r_format=0.0,
            p_step=0.0,
            mode=mode,
        )

    r_task = 1.0 if verif.task_passed else float(verif.partial_score)
    has_format_failure = verif.invalid_tool_calls > 0 or verif.exhausted_turns

    if mode == "composite":
        if has_format_failure:
            r_format = -0.2
        elif r_task > 0.0:
            r_format = 0.1
        else:
            r_format = 0.0
    elif mode == "ungated_format_control":
        r_format = -0.2 if has_format_failure else 0.1
    else:
        raise ValueError(f"Unsupported reward mode: {mode!r}")

    p_step = 0.0
    if verif.task_passed:
        excess = max(0, verif.turns_used - verif.optimal_turns)
        p_step = min(0.10, round(0.02 * excess, 6))

    r_total = round(r_task + r_format - p_step, 6)
    return RewardBreakdown(
        r_total=r_total,
        r_task=r_task,
        r_format=r_format,
        p_step=p_step,
        mode=mode,
    )
