"""veRL BaseTool wrappers delegating to the per-trajectory SandboxSession."""

from __future__ import annotations

import asyncio
from typing import Any, Optional
from uuid import uuid4

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from toolforge.sandbox.tools import execute_tool
from toolforge.verl_ext.session_manager import DEFAULT_SESSION_MANAGER, SandboxSessionManager


class _SandboxBaseTool(BaseTool):
    """Shared BaseTool implementation reading sandbox_session_id from agent_data."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self.session_manager: SandboxSessionManager = DEFAULT_SESSION_MANAGER

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        return (instance_id or str(uuid4())), ToolResponse()

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs,
    ) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        if agent_data is None or "sandbox_session_id" not in getattr(agent_data, "extra_fields", {}):
            return ToolResponse(text="Sandbox internal error: missing sandbox_session_id."), 0.0, {"ok": False}
        session_id = agent_data.extra_fields["sandbox_session_id"]
        session = self.session_manager.get(session_id)
        res = await asyncio.to_thread(execute_tool, session, self.name, parameters)
        return ToolResponse(text=res.output), 0.0, {"ok": res.ok, "error_type": res.error_type}


class SqlQueryTool(_SandboxBaseTool):
    """Read-only SQLite query tool."""


class SqlExecuteTool(_SandboxBaseTool):
    """Transactional SQLite write tool."""


class ReadFileTool(_SandboxBaseTool):
    """Sandboxed workspace file reader."""


class WriteFileTool(_SandboxBaseTool):
    """Sandboxed workspace file writer."""


class RunPythonTool(_SandboxBaseTool):
    """Restricted pure-Python subprocess runner."""
