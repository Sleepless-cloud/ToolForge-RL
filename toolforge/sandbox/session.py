"""Per-trajectory isolated workspace and SQLite database session."""

from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

from .schemas import SessionTelemetry, TaskSpec


def _default_base_tmp_dir() -> str:
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        root = shm / "toolforge"
    else:
        root = Path(tempfile.gettempdir()) / "toolforge"
    root.mkdir(parents=True, exist_ok=True)
    return str(root)


class SandboxSession:
    """Isolated per-trajectory workspace holding sandbox.db, seed files, and telemetry."""

    def __init__(self, task_spec: TaskSpec, base_tmp_dir: str | None = None) -> None:
        self.task_spec = task_spec
        root = base_tmp_dir or _default_base_tmp_dir()
        Path(root).mkdir(parents=True, exist_ok=True)
        self.work_dir = tempfile.mkdtemp(prefix=f"{task_spec.task_id}_", dir=root)
        self.db_path = os.path.join(self.work_dir, "sandbox.db")
        self.telemetry = SessionTelemetry()
        self._cleaned = False
        self._init_workspace()

    def _init_workspace(self) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            if self.task_spec.seed_sql.strip():
                conn.executescript(self.task_spec.seed_sql)
            conn.commit()
        finally:
            conn.close()

        base_real = os.path.realpath(self.work_dir)
        for rel_path, content in self.task_spec.seed_files.items():
            target = os.path.realpath(os.path.join(self.work_dir, rel_path))
            if not (target == base_real or target.startswith(base_real + os.sep)):
                raise ValueError(f"Seed file escapes sandbox: {rel_path}")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)

    def resolve_path(self, rel_path: str) -> str:
        """Resolve a user-supplied relative path safely inside work_dir."""
        if not rel_path or os.path.isabs(rel_path):
            raise PermissionError(f"Path must be relative inside workspace: {rel_path!r}")
        raw_joined = os.path.join(self.work_dir, rel_path)
        base_real = os.path.realpath(self.work_dir)
        resolved = os.path.realpath(raw_joined)
        if not (resolved == base_real or resolved.startswith(base_real + os.sep)):
            raise PermissionError(f"Path escapes sandbox workspace: {rel_path!r}")
        return resolved

    def cleanup(self) -> None:
        """Delete temporary workspace cleanly (idempotent)."""
        if not self._cleaned:
            shutil.rmtree(self.work_dir, ignore_errors=True)
            self._cleaned = True
