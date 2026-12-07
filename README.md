# ToolForge-RL

A **simple, practical, pluggable** multi-turn stateful tool-use framework for both **local real-world data analysis** (Copy-on-Write sandbox + local Ollama/OpenAI CLI) and **single-GPU (`<= 1x A800-80GB`) `veRL 0.8` Agentic GRPO**.

ToolForge-RL v2 keeps the pipeline intentionally minimal around three clean engineering primitives:
1. **4-Method Pluggable `StatefulEnv` SDK (`reset / step / verify / close`)** + generic `veRL 0.8` adapter (`stateful_env_agent`) — swap in any stateful environment without touching trainer or rollout code.
2. **Copy-on-Write Real-World Workspace (`real_data_analysis`)** — mounts real local SQLite databases, CSVs (auto-loaded into SQLite), JSON, Markdown, and logs into an isolated copy (preferring `/dev/shm`), guaranteeing original files are never mutated; natively loads Spider / BIRD real SQLite benchmarks with execution-equivalence verification.
3. **Zero-GPU Local Workspace Assistant & Coding-Agent MCP Worker (`scripts/ask_workspace.py`, `toolforge/mcp_server.py`)** — use directly on your own local DBs/CSVs/logs, or plug into **Antigravity / Codex / DeepSeek Harness / Claude Code** via Stdio MCP to offload multi-turn data exploration to a local small model and save frontier Coding Agent quota.

---

## Try It Locally Right Now (Real Files, Zero GPU)

Analyze **any real local SQLite DB, CSV, JSON, or log folder** safely in a Copy-on-Write sandbox (your original files are never modified):

```bash
# Point at a real local SQLite database or folder of CSVs using local Ollama
PYTHONPATH=. python3 scripts/ask_workspace.py \
    --source /path/to/your/database.sqlite3 \
    --model qwen3-vl:8b \
    --read-only-db \
    --export-dir ./reports \
    --ask "Inspect all tables, count rows, and write a concise summary to report.md."

# Or start an interactive multi-turn session
PYTHONPATH=. python3 scripts/ask_workspace.py --source ./my_data_dir --model qwen3-vl:8b
```

You can also replay the original deterministic sandbox demo without any LLM or API key:

```bash
PYTHONPATH=. python3 scripts/demo_sandbox.py
```

### Use as a Quota-Saving MCP Data Worker in Coding Agents (Antigravity / Codex / DeepSeek Harness)

Offload noisy multi-turn SQLite/CSV/log exploration from expensive frontier Coding Agents to your free local Ollama or RL-trained 4B `ToolForge-RL` model via standard Stdio MCP (`python3 -m toolforge.mcp_server`):

- `cow_inspect_workspace` *(0 LLM tokens)*: returns file list, SQLite DDL, row counts, and sample rows in 1 call (CSVs auto-loaded into SQLite).
- `cow_sql_query` *(0 LLM tokens)*: read-only Copy-on-Write SQL query on any local `.sqlite` or `.csv`.
- `delegate_data_analysis` *(0 frontier quota)*: delegates multi-turn SQL/Python exploration & self-correction to your local small-model worker and returns only the concise verified answer + trace.

See [integrations/coding-agents/README.md](integrations/coding-agents/README.md) for 30-second copy-paste setup configs for **Antigravity**, **Codex**, and **DeepSeek Harness / Claude Code**, plus [integrations/coding-agents/SKILL.md](integrations/coding-agents/SKILL.md).

---

## Highlights

- **Minimal 4-Method Pluggable Environment SDK (`toolforge/envs/`)**:
  - Implement `StatefulEnv` (`tool_schemas`, `reset`, `step`, `verify`, `close`) and decorate with `@register_env("my_env")`.
  - Built-in environments:
    - `real_data_analysis`: Copy-on-Write local workspace (`list_workspace_files`, `sql_query`, `sql_execute`, `read_file`, `write_file`, `run_python`), CSV auto-loading, Spider/BIRD `gold_sql` verification, and irrelevance-refusal verification.
    - `sqlite_workspace`: Original 5-tool deterministic benchmark sandbox (100% backward-compatible).
- **Generic Stateful `veRL 0.8` Agent Loop (`stateful_env_agent`)**:
  - `toolforge/verl_ext/stateful_agent_loop.py` + `configs/stateful_agent_loop.yaml` bridge any registered `StatefulEnv` into `veRL 0.8` multi-turn GRPO rollouts with thread-safe `EnvSessionManager`, `asyncio.to_thread` execution, guaranteed `finally` cleanup, and configurable tool-observation token masking (`TOOLFORGE_MASK_TOOL_TOKENS`).
- **Dynamic Per-Row Tool Schemas in SFT**:
  - `toolforge/sft/train_sft.py` reads per-example `tools` (including empty `tools: []` for no-tool/irrelevance examples), enabling mixed-schema SFT to mitigate general tool-use forgetting (e.g., BFCL) without extra pipeline stages.
- **Real Benchmark Support (`toolforge/tasks/real_world_loader.py`)**:
  - Directly loads external Spider / BIRD JSON + real SQLite databases into `real_data_analysis` tasks with `read_only_db=True` and deterministic execution-equivalence checks.
- **Single-GPU Resource Guard**: All training, RFT collection, and evaluation scripts enforce single-GPU execution (`<= 1x A800-80GB`).

---

## Experimental Results & Star-Topology Ablations

All experiments run on `Qwen/Qwen3-4B` on a single 80GB A800 GPU.

| Run | ID Pass@1 | OOD Pass@1 | ID Format Err | ID Avg Turns | ID Err Recovery | OOD Err Recovery | BFCL 4-Cat Avg | BFCL Multi-Turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stage0_base` | 43.0% | 1.0% | 32.0% | 7.66 | 16.2% | 1.2% | 78.58% | 39.50% |
| `stage1_rft_sft` | 42.0% | 27.0% | 24.0% | 6.61 | 0.0% | 20.5% | 74.14% | 38.00% |
| `grpo_main` | **100.0%** | 67.0% | **0.0%** | 4.98 | **100.0%** | 58.8% | 74.38% | 36.00% |
| `ablation_base_to_grpo` | 58.0% | 1.0% | 0.0% | 4.45 | 0.0% | 1.0% | - | - |
| `ablation_outcome_only` | 99.0% | 70.0% | 1.0% | 5.57 | N/A | 56.0% | - | - |
| `ablation_ungated_format_ctrl` | 97.0% | **75.0%** | 0.0% | 4.60 | 100.0% | **66.0%** | - | - |
| `ablation_unmasked_tool` | 96.0% | 49.0% | 0.0% | 4.95 | 100.0% | 8.5% | - | - |

![Ablation Dashboard](docs/assets/ablation_dashboard.png)

### Key Observations

1. **RFT Cold Start + Multi-Turn GRPO (`grpo_main`)**: Lifts in-distribution Pass@1 from `43.0%` (`stage0_base`) to `100.0%` (`grpo_main`), boosts OOD Pass@1 from `1.0%` to `67.0%`, eliminates format errors (`32.0%` -> `0.0%`), reduces average interaction turns (`7.66` -> `4.98`), and achieves `100.0%` ID / `58.8%` OOD error recovery.
2. **Necessity of RFT Warmup (`ablation_base_to_grpo`)**: Skipping Stage 1 SFT limits ID Pass@1 to `58.0%` and collapses on OOD (`1.0%`), confirming that RFT cold start is critical for multi-step schema generalization.
3. **Importance of Tool-Observation Loss Masking (`ablation_unmasked_tool`)**: Removing the tool-observation mask (`response_mask = 1` on tool outputs) drops OOD Pass@1 (`67.0%` -> `49.0%`) and severely degrades OOD error recovery (`58.8%` -> `8.5%`).
4. **External Generalization (BFCL)**: Evaluating on Berkeley Function Calling Leaderboard (`simple`, `multiple`, `irrelevance`, `parallel` + `multi_turn_base`) shows that domain RL preserves general function-calling accuracy (`74.38%` 4-Cat Avg vs. `78.58%` base).

See [docs/results_summary.md](docs/results_summary.md) for the full report and [docs/architecture_design.md](docs/architecture_design.md) for the design spec.

### External Public Benchmark: Official Spider 1.0 Dev (All 7 Runs, 1,034 Tasks / 20 Unseen Real DBs)

Evaluated via `scripts/run_spider_eval_vllm.sh` across **all 1,034 official Spider 1.0 Dev questions (20 unseen real-world SQLite databases, zero overlap with training tasks)** in a schema-free interactive setting (models must inspect `sqlite_master` and query databases via tools inside isolated Copy-on-Write sandboxes, `max_turns=8`, `enable_thinking=False`):

![Official Spider 1.0 Dev 7-Run Ablation & Failure Taxonomy](docs/assets/spider_eval_dashboard.png)

| Run (`Qwen3-4B`) | Spider 1.0 Dev EX (1,034) | SQL Valid Rate | Schema Inspect Rate | Turn Exhaustion (8t) | Avg Turns |
| --- | ---: | ---: | ---: | ---: | ---: |
| `stage0_base` | 20.02% (207/1034) | 49.9% | 77.3% | 31.7% | 6.53 |
| `stage1_rft_sft` | 21.95% (227/1034) | 67.0% | 50.0% | 17.1% | 5.76 |
| **`grpo_main`** | **51.74% (535/1034)** | 79.7% | 92.9% | 10.2% | 5.93 |
| `ablation_base_to_grpo` | 22.82% (236/1034) | 42.0% | 50.4% | 7.9% | 5.77 |
| `ablation_outcome_only` | 38.01% (393/1034) | 64.0% | 84.4% | 39.4% | 6.69 |
| `ablation_ungated_format_ctrl` | 49.13% (508/1034) | **82.4%** | 84.8% | **9.8%** | **5.58** |
| `ablation_unmasked_tool` | 45.16% (467/1034) | 69.4% | **94.2%** | 23.4% | 6.33 |

#### Key Findings & Failure Taxonomy (Real External Data)

1. **`grpo_main` ranks #1 across all 7 runs (`51.74%`, `+31.72 pp` / `2.58x` over base)**: Every single design choice validated on synthetic OOD becomes *even clearer* on 1,034 unseen real SQLite tasks across 20 real domains (all 20/20 DBs improve over base):
   - **Skipping RFT warmup (`ablation_base_to_grpo`)**: collapses to `22.82%` (`-28.92 pp`).
   - **Removing efficiency/format shaping (`ablation_outcome_only`)**: drops `-13.73 pp` (`38.01%`) and spikes turn-budget exhaustion to **`39.4%`** (nearly 4x worse than `grpo_main`'s `10.2%`).
   - **Removing tool-observation loss masking (`ablation_unmasked_tool`)**: drops `-6.58 pp` (`45.16%`), lowers SQL validity (`79.7% -> 69.4%`), and more than doubles turn exhaustion (`10.2% -> 23.4%`).
   - **Removing outcome gating (`ablation_ungated_format_ctrl`)**: optimizes shorter turns (`5.58`) at the cost of skipping schema inspection (`84.8%` vs `92.9%`) and drops `-2.61 pp` (`49.13%`).
2. **Remaining Failure Taxonomy of `grpo_main` (499 failed / 1,034)**: Generated via `scripts/analyze_spider_results.py` — `Aggregation / Set / Order Logic` (`47.3%`, 236), `Turn Budget Exhausted` (`18.6%`, 93), `Filter / Value / Case Mismatch` (`15.4%`, 77 — e.g. not sampling distinct column values before `WHERE`), `Missing Table JOIN` (`8.0%`, 40), `Column / Projection Mismatch` (`3.8%`, 19), `No SQL / Skipped Schema` (`6.8%`, 34).

---

## Quickstart

### 1. Installation

```bash
pip install -e .
```

For full training and evaluation, install `verl` (`0.8.x`), `vllm`, `transformers`, `peft`, and optionally `bfcl-eval` in a separate venv (`.bfcl_venv` by default, override via `BFCL_VENV`).

### 2. Model Configuration

Scripts read local model paths from environment variables (defaulting to Hugging Face repo IDs):

```bash
export CUDA_VISIBLE_DEVICES=0
export TOOLFORGE_BASE_MODEL="/path/to/Qwen3-4B"        # or use scripts/download_qwen3_4b.py
export TOOLFORGE_TEACHER_MODEL="/path/to/Qwen3.5-9B"
export TOOLFORGE_FALLBACK_MODEL="/path/to/Qwen3.5-27B"
```

### 3. Build Dataset

```bash
python -m toolforge.tasks.build_dataset
```

This generates `data/{train,val,test_id,test_ood,smoke_16}.{jsonl,parquet}`.

### 4. Three-Stage Pipeline (Single GPU)

```bash
# Stage 1: Collect verified RFT trajectories + Assistant-only LoRA SFT
./scripts/run_rft_sft.sh

# Stage 2 Smoke Test: Verify multi-turn sandbox_tool_agent rollout & reward
./scripts/run_grpo_smoke.sh checkpoints/qwen3_4b_rft_sft_merged

# Stage 2 Full Multi-Turn GRPO
./scripts/run_grpo.sh grpo_main checkpoints/qwen3_4b_rft_sft_merged

# Evaluation (ID, OOD, Error Recovery, BFCL)
./scripts/run_eval.sh grpo_main checkpoints/grpo_main/global_step_80/actor_merged
```

### 5. Run Tests

```bash
pytest -v
```

---

## Repository Structure

```text
ToolForge-RL/
├── configs/                  # veRL agent_loop.yaml, stateful_agent_loop.yaml & tools.yaml
├── docs/                     # Architecture design doc, results summary, and plots
├── scripts/                  # Local CoW assistant CLI (ask_workspace.py), sandbox demo, single-GPU train/eval scripts
├── tests/                    # Unit & integration tests (sandbox, CoW real env, verifier, reward, SFT, GPU guard)
└── toolforge/
    ├── envs/                 # Pluggable 4-method StatefulEnv SDK (base, sqlite_workspace, real_workspace)
    ├── eval/                 # Sandbox evaluator, BFCL runner, metrics & plotting
    ├── sandbox/              # Isolated workspace, SQL/file/Python tools, deterministic verifier
    ├── sft/                  # RFT trajectory collector, dynamic-schema assistant-masked LoRA SFT
    ├── tasks/                # Procedural generators, Spider/BIRD real SQLite loader & local workspace config
    ├── utils/                # Single-GPU enforcement helpers
    └── verl_ext/             # Generic stateful_env_agent & legacy sandbox_tool_agent loops, reward fn
```

---

## License

Released under the [MIT License](LICENSE).
