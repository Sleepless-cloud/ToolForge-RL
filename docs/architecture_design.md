# ToolForge-RL Architecture & Design

## 1. Overview

**ToolForge-RL** is an end-to-end multi-turn tool-use Agentic RL training and evaluation framework designed to run on a **single 80GB NVIDIA A800 GPU**. It connects a deterministic stateful sandbox, programmatically generated ID/OOD benchmarks, cold-start Rejection Sampling Fine-Tuning (RFT-SFT), and stateful multi-turn GRPO on top of `veRL 0.8 + vLLM`.

Core design goals:
1. **Deterministic Stateful Sandbox**: Isolate per-trajectory SQLite databases, workspace files, and restricted Python subprocesses across 5 tools (`sql_query`, `sql_execute`, `read_file`, `write_file`, `run_python`), scored strictly via programmatic DB, file, and answer assertions.
2. **Entity- & Schema-Disjoint Task Splits**: Synthesize multi-turn tasks across 5 task families (F1–F5) with strict separation between `train` (700), `val` (100), `test_id` (100), and `test_ood` (100), plus external BFCL evaluation (`simple`, `multiple`, `irrelevance`, `parallel`, and `multi_turn_base`).
3. **Single-GPU Three-Stage Pipeline**:
   - **Stage 0 (Base)**: Zero-shot baseline evaluation of `Qwen3-4B`.
   - **Stage 1 (RFT-SFT)**: Local teacher trajectory sampling (`Qwen3.5-9B` / `Qwen3.5-27B`) filtered strictly by `score == 1.0` and zero invalid tool calls, followed by assistant-only masked LoRA SFT.
   - **Stage 2 (Multi-Turn GRPO)**: Custom stateful `veRL 0.8` agent loop (`sandbox_tool_agent`) with tool-observation loss masking (`response_mask = 0`) and an outcome-gated composite reward.
4. **Controlled Star-Topology Ablations**: Isolate the effects of tool-observation loss masking (`mask=0` vs. `mask=1`), reward shaping (composite vs. outcome-only vs. ungated format control), and RFT cold-start initialization (`Base -> GRPO` vs. `RFT-SFT -> GRPO`), alongside error recovery rate and turn efficiency metrics.

---

## 2. Deterministic Stateful Sandbox (`toolforge/sandbox/`)

Each trajectory initializes an isolated workspace directory (preferring `/dev/shm` for fast I/O, falling back to the system temp directory) containing `sandbox.db` and seed files:

1. `sql_query(sql: str)`: Read-only SQLite execution (`?mode=ro`) for `SELECT` / `PRAGMA` queries, capped at 50 rows.
2. `sql_execute(sql: str)`: Transactional single-statement DML (`INSERT` / `UPDATE` / `DELETE`), returning affected row counts or authentic SQLite `FOREIGN KEY` / `CHECK` errors to enable multi-turn error recovery.
3. `read_file(path: str, start_line: int = 1, end_line: int = 120)`: Relative-path read with path-traversal and symlink guards.
4. `write_file(path: str, content: str)`: Relative-path write inside the isolated workspace.
5. `run_python(code: str)`: AST-checked restricted Python subprocess (`timeout=3s`, network/dangerous modules disabled, stdout/stderr truncated to 2048 chars).

---

## 3. Task Families & Disjoint Benchmark (`toolforge/tasks/`)

All tasks require 2–6 turns of environment inspection and state updates before returning a final answer:

| Family | Focus | Verification |
| --- | --- | --- |
| **F1** | Unknown schema discovery & multi-table SQL analytics | Exact / numeric match with tolerance |
| **F2** | Ticket-driven transactional DB repair & constraint recovery | Critical DB state assertions |
| **F3** | Cross-source reconciliation (config/logs vs. SQLite) | DB state + output file assertions |
| **F4** | SQL extraction -> Python computation -> DB backfill | DB state + numeric precision check |
| **F5** | Dirty NULL/negative filtering & OOD edge-case traps | Combined DB, file, and answer assertions |

`train`, `val`, and `test_id` share family templates with disjoint seeds/entities, while `test_ood` uses completely unseen table schemas, file layouts, and domain vocabularies.

---

## 4. Stateful `veRL 0.8` Agent Loop (`toolforge/verl_ext/`)

Default `veRL` `ToolAgentLoop._call_tool()` creates and releases tool instances on every call. `ToolForge-RL` extends `ToolAgentLoop` via `@register("sandbox_tool_agent")` without modifying upstream `veRL` source:

1. **In-Process Session Registry (`SandboxSessionManager`)**: Tracks per-trajectory `SandboxSession` instances keyed by `request_id`.
2. **Serializable Telemetry**: Stores only pure JSON-serializable verification metrics (`task_passed`, `partial_score`, `invalid_tool_calls`, `tool_errors_count`, `recovered_from_error`, `turns_used`, `optimal_turns`) in `AgentLoopOutput.extra_fields` for safe Ray serialization.
3. **Guaranteed Cleanup**: Evaluates `verify_session()` and removes the temporary workspace inside `finally` to prevent handle or disk leaks.
4. **Observation Loss Masking**: Assistant tokens (`<think>`, `<tool_call>`, final answer) receive `response_mask = 1`, while tool observation tokens receive `response_mask = 0` (`max_tool_response_length=2048`).

---

## 5. Outcome-Gated Composite Reward (`toolforge/rewards/reward.py`)

To prevent format reward hacking on failed trajectories, format bonuses are gated on task progress:

$$R_{\text{total}} = R_{\text{task}} + R_{\text{format}} - P_{\text{step}}$$

- **Task Score ($R_{\text{task}} \in [0, 1]$)**: `1.0` if all deterministic assertions pass; partial credit (`0.3`) only when state assertions partially pass with zero critical constraint violations.
- **Gated Format Score ($R_{\text{format}} \in \{-0.2, 0.0, +0.1\}$)**: `-0.2` on unknown tool names, malformed JSON arguments, or turn exhaustion; `+0.1` only when format is clean **and** $R_{\text{task}} > 0$; `0.0` otherwise.
- **Mild Step Penalty ($P_{\text{step}}$)**: Applied only when `task_passed=True`, equal to $\min(0.10,\; 0.02 \times \max(0, \text{turns\_used} - \text{optimal\_turns}))$.

---

## 6. Single-GPU Training Configuration

- **Hardware Target**: Single 80GB A800 GPU enforced via `toolforge/utils/gpu_guard.py`.
- **Stage 1 (RFT-SFT)**: Assistant-only masked LoRA SFT (`r=32, alpha=64`) over verified `score == 1.0` trajectories, merged via `peft` prior to Stage 2.
- **Stage 2 (Multi-Turn GRPO)**: `trainer.n_gpus_per_node=1`, `rollout.name=vllm` (`tensor_model_parallel_size=1`, `gpu_memory_utilization=0.45`, `rollout.n=8`), `train_batch_size=32`, `ppo_mini_batch_size=16`, `use_dynamic_bsz=True`, `actor_rollout_ref.ref.fsdp_config.param_offload=True`, `kl_loss_coef=0.001`.
