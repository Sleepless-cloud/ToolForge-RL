"""Dual-layer BFCL evaluation runner (AST single-turn + multi_turn_base) via isolated .bfcl_venv."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

from toolforge.utils.gpu_guard import ensure_single_gpu_env

DEFAULT_BFCL_CATEGORIES = ["simple_python", "multiple", "irrelevance", "multi_turn_base"]
BFCL_MODEL_KEY = "Qwen/Qwen3-4B-Instruct-2507-FC"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def parse_bfcl_score_csvs(score_dir: str) -> dict[str, Any]:
    """Parse BFCL score CSVs (data_overall.csv / data_non_live.csv / data_multi_turn.csv)."""
    root = Path(score_dir)
    parsed: dict[str, Any] = {}
    for csv_name in ["data_overall.csv", "data_non_live.csv", "data_multi_turn.csv"]:
        p = root / csv_name
        if not p.is_file():
            continue
        with open(p, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        parsed[csv_name] = rows
    return parsed


def _wait_for_vllm(base_url: str, proc: subprocess.Popen, timeout_sec: float = 180.0) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/models", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(2.0)
    raise TimeoutError(f"vllm serve did not become ready within {timeout_sec}s")


def evaluate_bfcl(
    model_path: str,
    out_path: str,
    categories: Optional[list[str]] = None,
    bfcl_venv: str = os.environ.get("BFCL_VENV", ".bfcl_venv"),
    num_threads: int = 48,
    gpu_memory_utilization: float = 0.50,
) -> dict[str, Any]:
    """Spin up single-GPU vllm serve, run bfcl generate & evaluate, and save JSON summary."""
    gpu_idx = ensure_single_gpu_env()
    cats = categories or DEFAULT_BFCL_CATEGORIES
    cat_arg = ",".join(cats)
    port = _find_free_port()

    out_file = Path(out_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    bfcl_root = out_file.parent / "bfcl_raw"
    bfcl_root.mkdir(parents=True, exist_ok=True)

    env_vllm = os.environ.copy()
    env_vllm["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    vllm_bin = os.environ.get("VLLM_BIN") or shutil.which("vllm") or "vllm"
    vllm_log_path = bfcl_root / "vllm_serve.log"
    vllm_log = open(vllm_log_path, "w", encoding="utf-8")

    proc = subprocess.Popen(
        [
            vllm_bin,
            "serve",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            "1",
            "--gpu-memory-utilization",
            str(gpu_memory_utilization),
            "--max-model-len",
            "16384",
            "--trust-remote-code",
        ],
        env=env_vllm,
        stdout=vllm_log,
        stderr=subprocess.STDOUT,
    )

    try:
        _wait_for_vllm(f"http://127.0.0.1:{port}/v1", proc, timeout_sec=180.0)
        bfcl_bin = str(Path(bfcl_venv) / "bin" / "bfcl")
        env_bfcl = os.environ.copy()
        env_bfcl["BFCL_PROJECT_ROOT"] = str(bfcl_root)
        env_bfcl["LOCAL_SERVER_ENDPOINT"] = "127.0.0.1"
        env_bfcl["LOCAL_SERVER_PORT"] = str(port)
        env_bfcl["OPENAI_API_KEY"] = "EMPTY"

        subprocess.run(
            [
                bfcl_bin,
                "generate",
                "--model",
                BFCL_MODEL_KEY,
                "--test-category",
                cat_arg,
                "--skip-server-setup",
                "--local-model-path",
                str(model_path),
                "--temperature",
                "0.001",
                "--num-threads",
                str(num_threads),
            ],
            env=env_bfcl,
            check=True,
        )
        subprocess.run(
            [
                bfcl_bin,
                "evaluate",
                "--model",
                BFCL_MODEL_KEY,
                "--test-category",
                cat_arg,
            ],
            env=env_bfcl,
            check=True,
        )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        vllm_log.close()

    scores = parse_bfcl_score_csvs(str(bfcl_root / "score"))
    summary = {
        "model_path": str(model_path),
        "bfcl_model_key": BFCL_MODEL_KEY,
        "categories": cats,
        "scores": scores,
        "raw_root": str(bfcl_root),
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--categories", default=",".join(DEFAULT_BFCL_CATEGORIES))
    args = p.parse_args()
    cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    res = evaluate_bfcl(args.model, args.out, categories=cats)
    print(json.dumps(res, indent=2, ensure_ascii=False))
