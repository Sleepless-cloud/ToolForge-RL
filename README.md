# ToolForge-RL

End-to-end multi-turn tool-use Agentic Reinforcement Learning framework built on a **deterministic stateful sandbox** and **single-GPU (`<= 1x A800-80GB`) `veRL 0.8 + vLLM` GRPO** (`Qwen3-4B`).

ToolForge-RL bridges cold-start Rejection Sampling Fine-Tuning (RFT-SFT) and stateful multi-turn GRPO with verifiable program-state rewards, strict ID/OOD separation, and controlled star-topology ablations analyzing tool-observation loss masking, reward shaping, cold-start initialization, and error recovery.

---

## Demo (Zero-GPU Live Sandbox)

![Multi-Turn Error-Recovery Trajectory Demo](docs/assets/trajectory_demo.png)

Try the deterministic stateful sandbox locally **without any GPU or API keys**:

```bash
# Replay a live OOD foreign-key error-recovery trajectory + deterministic verification
PYTHONPATH=. python3 scripts/demo_sandbox.py

# Interactive playground: execute SQL / file / Python tools directly against any split
PYTHONPATH=. python3 scripts/demo_sandbox.py --mode interactive --split test_ood --index 0
```

---

## Highlights

- **Deterministic Stateful Sandbox**: Isolated per-trajectory workspace (preferring `/dev/shm` for fast setup) with SQLite DB, local files, and restricted Python subprocess execution exposing 5 tools:
  - `sql_query` (read-only `?mode=ro` SQLite queries)
  - `sql_execute` (transactional SQL writes preserving authentic FK/CHECK error messages for self-correction)
  - `read_file` / `write_file` (path-traversal guarded workspace I/O)
  - `run_python` (sandboxed 3s-timeout subprocess)
- **5 Multi-Turn Task Families & Strict ID/OOD Split**: Programmatically synthesized multi-step tasks across schema exploration, ticket-driven transactional repair, cross-source reconciliation, Python-assisted DB backfill, and OOD edge cases (`train`, `val`, `test_id`, `test_ood`, plus `smoke_16`), verified by deterministic DB/file/answer assertions.
- **Stateful `veRL 0.8` Agent Loop (`sandbox_tool_agent`)**: Extends `ToolAgentLoop` to persist a single sandbox session across multi-turn rollouts, mask tool-observation tokens (`response_mask = 0`), and score trajectories via an outcome-gated composite reward (`toolforge/verl_ext/reward_fn.py`).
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
├── configs/                  # veRL agent_loop.yaml & tools.yaml configurations
├── docs/                     # Architecture design doc, results summary, and plots
├── scripts/                  # Single-GPU training, RFT/SFT, smoke test, and eval scripts
├── tests/                    # Unit & integration tests (sandbox, verifier, reward, GPU guard)
└── toolforge/
    ├── eval/                 # Sandbox evaluator, BFCL runner, metrics & plotting
    ├── sandbox/              # Isolated workspace, SQL/file/Python tools, deterministic verifier
    ├── sft/                  # RFT trajectory collector, assistant-masked LoRA SFT, merger
    ├── tasks/                # Procedural multi-turn task generators & dataset builder
    ├── utils/                # Single-GPU enforcement helpers
    └── verl_ext/             # Stateful sandbox_tool_agent loop, veRL tool wrapper, reward fn
```

---

## License

Released under the [MIT License](LICENSE).
