"""Process-local per-trajectory SandboxSession registry (never serialized across Ray)."""

from __future__ import annotations

import threading
from typing import Optional

from toolforge.sandbox.schemas import TaskSpec, VerificationResult
from toolforge.sandbox.session import SandboxSession
from toolforge.sandbox.verifier import verify_session


class SandboxSessionManager:
    """Thread-safe registry mapping trajectory request_id -> SandboxSession."""

    def __init__(self, base_tmp_dir: Optional[str] = None) -> None:
        self._base_tmp_dir = base_tmp_dir
        self._lock = threading.Lock()
        self._sessions: dict[str, SandboxSession] = {}

    def create(self, session_id: str, task_spec: TaskSpec) -> SandboxSession:
        session = SandboxSession(task_spec, base_tmp_dir=self._base_tmp_dir)
        with self._lock:
            self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> SandboxSession:
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"SandboxSession not found for session_id={session_id!r}")
            return self._sessions[session_id]

    def close_and_verify(self, session_id: str, final_answer: str) -> VerificationResult:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            raise KeyError(f"SandboxSession already closed or missing: {session_id!r}")
        try:
            return verify_session(session, session.task_spec, final_answer)
        finally:
            session.cleanup()

    def cleanup_only(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is not None:
            session.cleanup()

    def active_count(self) -> int:
        with self._lock:
            return len(self._sessions)


DEFAULT_SESSION_MANAGER = SandboxSessionManager()
