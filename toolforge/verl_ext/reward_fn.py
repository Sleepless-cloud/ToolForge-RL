"""veRL custom_reward_function entry point reading sandbox_verification."""

from __future__ import annotations

import os
from typing import Any

from toolforge.rewards.reward import RewardMode, compute_reward
from toolforge.sandbox.schemas import VerificationResult


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    **kwargs,
) -> dict[str, Any]:
    """Compute scalar score + breakdown metrics for veRL reward_loop."""
    del data_source, solution_str, ground_truth
    info = extra_info or {}
    verif_raw = info.get("env_verification") or info.get("sandbox_verification")
    if not verif_raw:
        return {
            "score": -0.2,
            "r_task": 0.0,
            "r_format": -0.2,
            "p_step": 0.0,
            "task_passed": 0.0,
            "recovered_from_error": 0.0,
            "turns_used": 0.0,
            "invalid_tool_calls": 1.0,
        }

    verif = VerificationResult.model_validate(verif_raw)
    mode: RewardMode = kwargs.get("reward_mode") or os.getenv("TOOLFORGE_REWARD_MODE", "composite")  # type: ignore[assignment]
    rb = compute_reward(verif, mode=mode)
    return {
        "score": float(rb.r_total),
        "r_task": float(rb.r_task),
        "r_format": float(rb.r_format),
        "p_step": float(rb.p_step),
        "task_passed": 1.0 if verif.task_passed else 0.0,
        "recovered_from_error": 1.0 if verif.recovered_from_error else 0.0,
        "turns_used": float(verif.turns_used),
        "invalid_tool_calls": float(verif.invalid_tool_calls),
    }
