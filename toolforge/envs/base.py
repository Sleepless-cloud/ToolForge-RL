"""Pluggable StatefulEnv protocol and thread-safe process-local session manager."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, Type

from pydantic import BaseModel, Field

from toolforge.sandbox.schemas import SessionTelemetry, VerificationResult


class EnvStepResult(BaseModel):
    """Result of executing a single tool call against a StatefulEnv."""

    ok: bool
    output: str
    error_type: Optional[str] = None
    turn_reward: float = 0.0
    done: bool = False


class StatefulEnv(ABC):
    """Minimal 4-method interface for plugging any stateful environment into veRL GRPO.

    Subclasses implement:
      - tool_schemas(): OpenAI function-calling tool definitions for this env
      - reset(task_config): initialize isolated per-trajectory state
      - step(tool_name, arguments): execute one tool call against persistent state
      - verify(final_answer): deterministically grade the final state + answer
      - close(): release all temp dirs / handles (called inside finally)
    """

    env_name: str = "base"

    def __init__(self, base_tmp_dir: Optional[str] = None) -> None:
        self.base_tmp_dir = base_tmp_dir
        self.telemetry = SessionTelemetry()
        self.task_config: dict[str, Any] = {}

    @classmethod
    @abstractmethod
    def tool_schemas(cls) -> list[dict[str, Any]]:
        """Return OpenAI function-calling schemas exposed by this environment."""

    @abstractmethod
    def reset(self, task_config: dict[str, Any]) -> None:
        """Initialize isolated per-trajectory state for task_config."""

    @abstractmethod
    def step(self, tool_name: str, arguments: dict[str, Any]) -> EnvStepResult:
        """Execute one tool call, updating persistent state and telemetry."""

    @abstractmethod
    def verify(self, final_answer: str) -> VerificationResult:
        """Deterministically verify final environment state and final answer."""

    @abstractmethod
    def close(self) -> None:
        """Clean up temporary files, sockets, or database connections."""

    def record_invalid_tool_call(self, tool_name: str) -> None:
        """Record an unknown tool name or malformed JSON call in telemetry."""
        self.telemetry.tool_calls_count += 1
        self.telemetry.invalid_tool_calls += 1
        self.telemetry.tool_errors_count += 1
        self.telemetry.had_tool_error = True
        self.telemetry.tool_names_called.append(tool_name)


_ENV_REGISTRY: dict[str, Type[StatefulEnv]] = {}


def register_env(name: str) -> Callable[[Type[StatefulEnv]], Type[StatefulEnv]]:
    """Register a StatefulEnv subclass under a unique environment name."""

    def decorator(cls: Type[StatefulEnv]) -> Type[StatefulEnv]:
        cls.env_name = name
        _ENV_REGISTRY[name] = cls
        return cls

    return decorator


def get_env_cls(name: str) -> Type[StatefulEnv]:
    """Look up a registered StatefulEnv class by name."""
    if name not in _ENV_REGISTRY:
        available = ", ".join(sorted(_ENV_REGISTRY)) or "(none)"
        raise KeyError(f"Unknown StatefulEnv {name!r}. Registered: {available}")
    return _ENV_REGISTRY[name]


def create_env(name: str, base_tmp_dir: Optional[str] = None) -> StatefulEnv:
    """Instantiate a registered StatefulEnv by name."""
    return get_env_cls(name)(base_tmp_dir=base_tmp_dir)


def list_envs() -> list[str]:
    """List all registered StatefulEnv names."""
    return sorted(_ENV_REGISTRY)


class EnvSessionManager:
    """Process-local, thread-safe registry mapping request_id -> StatefulEnv.

    Live environment objects (SQLite handles, temp dirs, subprocesses) stay
    strictly process-local and are NEVER serialized across Ray workers.
    """

    def __init__(self, base_tmp_dir: Optional[str] = None) -> None:
        self._base_tmp_dir = base_tmp_dir
        self._lock = threading.Lock()
        self._envs: dict[str, StatefulEnv] = {}

    def create(
        self,
        session_id: str,
        env_name: str,
        task_config: dict[str, Any],
    ) -> StatefulEnv:
        env = create_env(env_name, base_tmp_dir=self._base_tmp_dir)
        try:
            env.reset(task_config)
        except Exception:
            env.close()
            raise
        with self._lock:
            self._envs[session_id] = env
        return env

    def get(self, session_id: str) -> StatefulEnv:
        with self._lock:
            if session_id not in self._envs:
                raise KeyError(f"StatefulEnv not found for session_id={session_id!r}")
            return self._envs[session_id]

    def step(self, session_id: str, tool_name: str, arguments: dict[str, Any]) -> EnvStepResult:
        env = self.get(session_id)
        return env.step(tool_name, arguments)

    def close_and_verify(self, session_id: str, final_answer: str) -> VerificationResult:
        with self._lock:
            env = self._envs.pop(session_id, None)
        if env is None:
            raise KeyError(f"StatefulEnv already closed or missing: {session_id!r}")
        try:
            return env.verify(final_answer)
        finally:
            env.close()

    def cleanup_only(self, session_id: str) -> None:
        with self._lock:
            env = self._envs.pop(session_id, None)
        if env is not None:
            env.close()

    def active_count(self) -> int:
        with self._lock:
            return len(self._envs)


DEFAULT_ENV_MANAGER = EnvSessionManager()
