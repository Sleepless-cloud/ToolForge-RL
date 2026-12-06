"""Assistant-only masked LoRA SFT trainer for Qwen3-4B."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from toolforge.eval.sandbox_eval import apply_chat_template_safe
from toolforge.tasks.generators import SANDBOX_TOOL_SCHEMAS
from toolforge.utils.gpu_guard import ensure_single_gpu_env

_ASSISTANT_SPAN_RE = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.DOTALL)


def build_sft_masked_example(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int = 6144,
) -> dict[str, list[int]]:
    """Render full chat with tools and mask all non-assistant tokens with -100."""
    rendered: str = apply_chat_template_safe(
        tokenizer,
        messages,
        tools=tools if tools else None,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    enc = tokenizer(
        rendered,
        return_offsets_mapping=True,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )
    input_ids: list[int] = list(enc["input_ids"])
    attention_mask: list[int] = list(enc["attention_mask"])
    offsets: list[tuple[int, int]] = list(enc["offset_mapping"])

    assistant_spans = [(m.start(1), m.end(1)) for m in _ASSISTANT_SPAN_RE.finditer(rendered)]
    labels = [-100] * len(input_ids)
    for idx, (tok_start, tok_end) in enumerate(offsets):
        if tok_end <= tok_start:
            continue
        for sp_start, sp_end in assistant_spans:
            if tok_start >= sp_start and tok_end <= sp_end:
                labels[idx] = input_ids[idx]
                break

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class _TrajectorySFTDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int = 6144) -> None:
        self.examples = [
            build_sft_masked_example(
                r["messages"],
                r["tools"] if "tools" in r else SANDBOX_TOOL_SCHEMAS,
                tokenizer,
                max_length=max_length,
            )
            for r in rows
        ]
        # Keep only examples with at least 1 unmasked label token
        self.examples = [ex for ex in self.examples if any(lbl != -100 for lbl in ex["labels"])]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.examples[idx]


def _make_collator(pad_token_id: int):
    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return _collate


def train_rft_sft(
    base_model: str,
    trajectories_path: str,
    out_dir: str,
    epochs: int = 2,
    lr: float = 2e-5,
    batch_size: int = 2,
    grad_accum: int = 8,
    max_length: int = 6144,
    lora_r: int = 32,
    lora_alpha: int = 64,
) -> str:
    ensure_single_gpu_env()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    with open(trajectories_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise RuntimeError(f"No trajectories found in {trajectories_path}")

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dataset = _TrajectorySFTDataset(rows, tokenizer, max_length=max_length)
    print(f"[train_sft] Prepared {len(dataset)} masked trajectories from {len(rows)} records", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    tmp_adapter_dir = str(Path(out_dir).parent / f"{Path(out_dir).name}_adapter")
    train_args = TrainingArguments(
        output_dir=tmp_adapter_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        data_collator=_make_collator(tokenizer.pad_token_id),
    )
    trainer.train()

    merged = model.merge_and_unload()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    print(f"[train_sft] Saved merged Stage 1 SFT model to {out_dir}", flush=True)
    return out_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default=os.environ.get("TOOLFORGE_BASE_MODEL", "Qwen/Qwen3-4B"))
    p.add_argument("--trajectories", default="data/rft_trajectories.jsonl")
    p.add_argument("--out", default="checkpoints/qwen3_4b_rft_sft")
    p.add_argument("--epochs", type=int, default=2)
    args = p.parse_args()
    train_rft_sft(args.base_model, args.trajectories, args.out, epochs=args.epochs)
