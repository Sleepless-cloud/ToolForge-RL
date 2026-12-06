"""Export generated TaskSpecs into JSONL and veRL Parquet datasets."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from toolforge.sandbox.schemas import TaskSpec
from toolforge.tasks.generators import GENERIC_SYSTEM_PROMPT, generate_splits


def task_to_verl_row(spec: TaskSpec) -> dict[str, Any]:
    """Convert one TaskSpec into veRL multi-turn agent_loop parquet row format."""
    return {
        "data_source": "toolforge_sandbox",
        "agent_name": "sandbox_tool_agent",
        "prompt": [
            {"role": "system", "content": GENERIC_SYSTEM_PROMPT},
            {"role": "user", "content": spec.prompt},
        ],
        "ability": f"toolforge_{spec.family}",
        "reward_model": {
            "style": "rule",
            "ground_truth": str(spec.expected_answer if spec.expected_answer is not None else ""),
        },
        "extra_info": {
            "task_id": spec.task_id,
            "family": spec.family,
            "split": spec.split,
            "need_tools_kwargs": True,
            "task_spec_json": spec.model_dump_json(),
        },
    }


def export_jsonl(specs: list[TaskSpec], out_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for spec in specs:
            f.write(spec.model_dump_json() + "\n")


def export_verl_parquet(specs: list[TaskSpec], out_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    rows = [task_to_verl_row(s) for s in specs]
    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)


def build_all(out_dir: str = "data", seed: int = 42) -> None:
    splits = generate_splits(seed=seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, specs in splits.items():
        export_jsonl(specs, str(out / f"{name}.jsonl"))
        export_verl_parquet(specs, str(out / f"{name}.parquet"))
        print(f"Exported {name}: {len(specs)} tasks")

    # 16-prompt balanced smoke subset from train
    smoke_specs = splits["train"][:16]
    export_jsonl(smoke_specs, str(out / "smoke_16.jsonl"))
    export_verl_parquet(smoke_specs, str(out / "smoke_16.parquet"))
    print("Exported smoke_16: 16 tasks")


if __name__ == "__main__":
    build_all()
