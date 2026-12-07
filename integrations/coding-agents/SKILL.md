---
name: toolforge-data-worker
description: >-
  Offload local SQLite, CSV, JSON, and log data exploration to ToolForge-RL's
  Copy-on-Write MCP worker (powered by a free local Ollama or 4B ToolForge-RL
  vLLM model) to save frontier Coding Agent quota and prevent accidental edits
  to user data files.
---

# ToolForge Local Data Worker (Quota-Saving Delegation Skill)

## When to Use This Skill

Use the `toolforge-data-worker` MCP tools instead of burning multiple frontier turns writing ad-hoc bash/Python scripts whenever the user asks to:
- Inspect schemas, row counts, or sample rows of local `.sqlite` / `.sqlite3` / `.db` databases or `.csv` files.
- Run exploratory multi-step SQL / Python analysis across local data folders, experiment logs, or CSVs.
- Generate summary reports from local data while guaranteeing **zero modification** to original files (Copy-on-Write isolation).

## Recommended Tool Routing (Lowest Cost First)

1. **Quick Schema & Sample Peek (0 LLM tokens)**: Call `cow_inspect_workspace(source_paths=[...])` first. It returns file inventory, SQLite DDL (`sqlite_master`), row counts, and 3 sample rows per table in one compact call.
2. **One-Shot Read-Only SQL (0 LLM tokens)**: If you already know the exact SQL needed (including querying `.csv` files auto-loaded as SQLite tables by filename stem), call `cow_sql_query(source_paths=[...], sql="SELECT ...")`.
3. **Multi-Turn Data Exploration (Offload to Local 4B/8B Model — 0 Frontier Quota)**: When the task requires iterative schema discovery, multi-step aggregations, Python calculations, or error recovery, call `delegate_data_analysis(source_paths=[...], question="...", read_only_db=True)`. The local worker handles all intermediate tool loops inside a Copy-on-Write sandbox and returns only the verified answer and concise trace.

## When NOT to Use

- Do **not** use for editing source code, running git commands, or running project test suites—handle those directly with your native Coding Agent tools.
- If `delegate_data_analysis` reports that the local Ollama/vLLM worker is offline, fall back cleanly to `cow_inspect_workspace` + `cow_sql_query` (which require zero LLM) or inform the user.
