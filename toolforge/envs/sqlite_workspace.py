"""Adapter wrapping the original SQLite/File/Python sandbox as a StatefulEnv plugin."""

from __future__ import annotations

from typing import Any, Optional

from toolforge.envs.base import EnvStepResult, StatefulEnv, register_env
from toolforge.sandbox.schemas import TaskSpec, VerificationResult
from toolforge.sandbox.session import SandboxSession
from toolforge.sandbox.tools import execute_tool
from toolforge.sandbox.verifier import verify_session
from toolforge.tasks.generators import SANDBOX_TOOL_SCHEMAS


@register_env("sqlite_workspace")
class SqliteWorkspaceEnv(StatefulEnv):
    """Original 5-tool deterministic SQLite + Filesystem + Python sandbox."""

    env_name = "sqlite_workspace"

    def __init__(self, base_tmp_dir: Optional[str] = None) -> None:
        super().__init__(base_tmp_dir=base_tmp_dir)
        self._session: Optional[SandboxSession] = None

    @classmethod
    def tool_schemas(cls) -> list[dict[str, Any]]:
        return list(SANDBOX_TOOL_SCHEMAS)

    def reset(self, task_config: dict[str, Any]) -> None:
        self.close()
        self.task_config = dict(task_config)
        if "task_spec_json" in task_config:
            spec = TaskSpec.model_validate_json(task_config["task_spec_json"])
        elif "task_spec" in task_config:
            spec = TaskSpec.model_validate(task_config["task_spec"])
        else:
            spec = TaskSpec.model_validate(task_config)
        self._session = SandboxSession(spec, base_tmp_dir=self.base_tmp_dir)
        self.telemetry = self._session.telemetry

    def step(self, tool_name: str, arguments: dict[str, Any]) -> EnvStepResult:
        if self._session is None:
            raise RuntimeError("SqliteWorkspaceEnv.reset() must be called before step().")
        res = execute_tool(self._session, tool_name, arguments)
        return EnvStepResult(ok=res.ok, output=res.output, error_type=res.error_type)

    def verify(self, final_answer: str) -> VerificationResult:
        if self._session is None:
            raise RuntimeError("SqliteWorkspaceEnv.reset() must be called before verify().")
        return verify_session(self._session, self._session.task_spec, final_answer)

    def close(self) -> None:
        if self._session is not None:
            self._session.cleanup()
            self._session = None
