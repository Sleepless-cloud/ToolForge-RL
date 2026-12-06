"""Simple loaders for real external SQLite benchmarks (Spider / BIRD) and local workspaces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional


REAL_WORKSPACE_SYSTEM_PROMPT = (
    "You are a practical local data and workspace assistant operating inside an isolated Copy-on-Write sandbox. "
    "Always inspect available files and database schemas before writing SQL or Python. "
    "If a tool call returns an error (such as SQL syntax, missing column, or constraint error), "
    "read the error carefully, fix the issue, and retry. "
    "Never fabricate numbers or rows—base every conclusion strictly on tool outputs. "
    "If the requested data or capability does not exist, clearly state that instead of guessing."
)


def load_spider_bird_tasks(
    questions_json: str,
    db_root: str,
    split: str = "dev",
    limit: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Convert official Spider or BIRD JSON + SQLite databases into real_data_analysis task configs."""
    with open(questions_json, "r", encoding="utf-8") as f:
        raw_items = json.load(f)

    root = Path(db_root).expanduser().resolve()
    tasks: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        if limit is not None and len(tasks) >= limit:
            break
        db_id = item["db_id"]
        question = item["question"].strip()
        gold_sql = (item.get("SQL") or item.get("query") or "").strip()
        evidence = (item.get("evidence") or "").strip()

        candidates = [
            root / db_id / f"{db_id}.sqlite",
            root / db_id / f"{db_id}.sqlite3",
            root / db_id / f"{db_id}.db",
            root / f"{db_id}.sqlite",
        ]
        db_path = next((str(p) for p in candidates if p.is_file()), None)
        if db_path is None or not gold_sql:
            continue

        prompt = question
        if evidence:
            prompt += f"\nDomain note: {evidence}"
        prompt += "\nInspect the database schema first, run SQL to verify, and end with 'ANSWER: <result>'."

        tasks.append(
            {
                "task_id": f"{split}_{db_id}_{idx:04d}",
                "db_id": db_id,
                "env_name": "real_data_analysis",
                "split": split,
                "prompt": prompt,
                "db_path": db_path,
                "read_only_db": True,
                "gold_sql": gold_sql,
                "optimal_turns": 3,
                "max_turns": 8,
            }
        )
    return tasks


def build_local_workspace_config(
    source_paths: list[str],
    prompt: str,
    read_only_db: bool = False,
    task_id: str = "local_workspace",
) -> dict[str, Any]:
    """Build a Copy-on-Write real_data_analysis config for any real local files, DBs, or folders."""
    return {
        "task_id": task_id,
        "env_name": "real_data_analysis",
        "prompt": prompt,
        "source_paths": list(source_paths),
        "read_only_db": read_only_db,
        "auto_load_csv": True,
        "optimal_turns": 4,
        "max_turns": 12,
    }
