#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 5 ]; then
  echo "Usage: $0 <run_name> <init_model_path> <mask_tool_tokens:0|1> <reward_mode> <total_steps>" >&2
  exit 1
fi

RUN_NAME="$1"
INIT_MODEL="$2"
MASK_TOOLS="$3"
REWARD_MODE="$4"
TOTAL_STEPS="$5"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  GPU_ID=$(python -m toolforge.utils.gpu_guard --min-free-mb 78000)
  export CUDA_VISIBLE_DEVICES="${GPU_ID}"
fi

export TOOLFORGE_MASK_TOOL_TOKENS="${MASK_TOOLS}"
export TOOLFORGE_REWARD_MODE="${REWARD_MODE}"

echo "[grpo] Run=${RUN_NAME} GPU=${CUDA_VISIBLE_DEVICES} Model=${INIT_MODEL} Mask=${MASK_TOOLS} Reward=${REWARD_MODE} Steps=${TOTAL_STEPS}"

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="$REPO_ROOT/data/train.parquet" \
  data.val_files="$REPO_ROOT/data/val.parquet" \
  data.return_raw_chat=True \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  data.train_batch_size=32 \
  data.max_prompt_length=2048 \
  data.max_response_length=4096 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  actor_rollout_ref.model.path="${INIT_MODEL}" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.38 \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192 \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.format=hermes \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=10 \
  actor_rollout_ref.rollout.multi_turn.max_user_turns=10 \
  actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
  actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$REPO_ROOT/configs/tools.yaml" \
  actor_rollout_ref.rollout.agent.default_agent_loop=sandbox_tool_agent \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$REPO_ROOT/configs/agent_loop.yaml" \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192 \
  reward.custom_reward_function.path="$REPO_ROOT/toolforge/verl_ext/reward_fn.py" \
  reward.custom_reward_function.name=compute_score \
  trainer.critic_warmup=0 \
  trainer.logger=["console"] \
  trainer.project_name=toolforge_rl \
  trainer.experiment_name="${RUN_NAME}" \
  trainer.default_local_dir="$REPO_ROOT/checkpoints/${RUN_NAME}" \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.save_freq=10 \
  trainer.test_freq=10 \
  trainer.total_training_steps="${TOTAL_STEPS}"
