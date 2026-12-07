# Using ToolForge-RL as a Quota-Saving Local Data Worker for Coding Agents

Every time a frontier Coding Agent (**Antigravity**, **Codex**, **DeepSeek Harness**, **Claude Code**, **Cursor**) explores a local `.sqlite3`, `.csv`, or log directory, it typically burns 5–10 expensive frontier turns dumping raw rows into context and retrying ad-hoc scripts.

`toolforge.mcp_server` turns **ToolForge-RL** into a **zero-dependency Stdio MCP server** exposing 3 tools:
- `cow_inspect_workspace` *(0 LLM tokens)*: One-call Copy-on-Write inspection returning file list, SQLite DDL, row counts, and sample rows (CSVs auto-loaded into SQLite).
- `cow_sql_query` *(0 LLM tokens)*: Deterministic read-only Copy-on-Write SQL query on any local `.sqlite` or `.csv`.
- `delegate_data_analysis` *(0 frontier tokens)*: Offloads multi-turn SQL/Python exploration and self-correction to your local **Ollama** or **ToolForge-RL 4B vLLM** worker inside a Copy-on-Write sandbox, returning only the concise final answer and trace. Original files are **never modified**.

---

## 1. Antigravity Setup

Add to `~/.gemini/config/mcp_config.json` (replace `/ABS/PATH/TO/ToolForge-RL` with your local clone path):

```json
{
  "mcpServers": {
    "toolforge-data-worker": {
      "command": "python3",
      "args": ["-m", "toolforge.mcp_server"],
      "env": {
        "PYTHONPATH": "/ABS/PATH/TO/ToolForge-RL",
        "TOOLFORGE_API_BASE": "http://localhost:11434/v1",
        "TOOLFORGE_MODEL": "qwen3-vl:8b",
        "TOOLFORGE_API_KEY": "ollama"
      }
    }
  }
}
```

Optional: copy the Skill so Antigravity knows *when* to delegate automatically:
```bash
mkdir -p ~/.agents/skills/toolforge-data-worker
cp integrations/coding-agents/SKILL.md ~/.agents/skills/toolforge-data-worker/SKILL.md
```

---

## 2. OpenAI Codex CLI Setup

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.toolforge_data_worker]
command = "python3"
args = ["-m", "toolforge.mcp_server"]

[mcp_servers.toolforge_data_worker.env]
PYTHONPATH = "/ABS/PATH/TO/ToolForge-RL"
TOOLFORGE_API_BASE = "http://localhost:11434/v1"
TOOLFORGE_MODEL = "qwen3-vl:8b"
TOOLFORGE_API_KEY = "ollama"
```

*(If you also install the Skill in `~/.agents/skills/toolforge-data-worker/SKILL.md`, Codex discovers it automatically.)*

---

## 3. DeepSeek Harness / Claude Code / Cursor Setup

Add the standard MCP stdio entry to your agent's MCP config (`mcp_servers` / `.mcp.json` / `~/.claude.json`):

```json
{
  "mcpServers": {
    "toolforge-data-worker": {
      "command": "python3",
      "args": ["-m", "toolforge.mcp_server"],
      "env": {
        "PYTHONPATH": "/ABS/PATH/TO/ToolForge-RL",
        "TOOLFORGE_API_BASE": "http://localhost:11434/v1",
        "TOOLFORGE_MODEL": "qwen3-vl:8b",
        "TOOLFORGE_API_KEY": "ollama"
      }
    }
  }
}
```

---

## 4. Pointing at Your Trained `ToolForge-RL grpo_main` 4B Model (Best Accuracy)

If you serve your RL-trained `Qwen3-4B` checkpoint via `vLLM` (locally or over an SSH tunnel to your A800):

```bash
# On GPU host (or tunnel port 18123 -> localhost:18123 via ssh -L 18123:127.0.0.1:18123 ...)
vllm serve checkpoints/grpo_main_hf --port 18123 --enable-auto-tool-choice --tool-call-parser hermes
```

Then set these env vars in your MCP config above:
- `TOOLFORGE_API_BASE`: `"http://127.0.0.1:18123/v1"`
- `TOOLFORGE_MODEL`: `"checkpoints/grpo_main_hf"`
- `TOOLFORGE_DISABLE_THINKING`: `"1"`
