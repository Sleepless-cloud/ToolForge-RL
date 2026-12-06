"""Single-GPU enforcement and idle GPU discovery utilities."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, MutableMapping


def assert_single_gpu(env: Mapping[str, str] | None = None) -> int:
    """Validate that CUDA_VISIBLE_DEVICES specifies exactly one non-negative GPU index."""
    target_env = os.environ if env is None else env
    raw = target_env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must be set to a single GPU index (<= 1x A800 constraint)."
        )
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 1:
        raise RuntimeError(
            f"Expected exactly 1 GPU in CUDA_VISIBLE_DEVICES, got {parts!r}."
        )
    try:
        gpu_idx = int(parts[0])
    except ValueError as exc:
        raise RuntimeError(f"Invalid GPU index in CUDA_VISIBLE_DEVICES: {parts[0]!r}") from exc
    if gpu_idx < 0:
        raise RuntimeError(f"GPU index must be >= 0, got {gpu_idx}.")
    return gpu_idx


def _query_gpu_free_mb() -> list[tuple[int, int]]:
    """Return [(gpu_index, free_memory_mib), ...] from nvidia-smi."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    gpus: list[tuple[int, int]] = []
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        idx_str, free_str = [x.strip() for x in line.split(",", 1)]
        gpus.append((int(idx_str), int(free_str)))
    return gpus


def select_free_gpu(min_free_mb: int = 70000) -> int:
    """Select the single GPU with maximum free memory meeting min_free_mb."""
    gpus = _query_gpu_free_mb()
    if not gpus:
        raise RuntimeError("No GPUs reported by nvidia-smi.")
    best_idx, best_free = max(gpus, key=lambda item: item[1])
    if best_free < min_free_mb:
        raise RuntimeError(
            f"No idle GPU with >= {min_free_mb} MiB free (best: GPU {best_idx} with {best_free} MiB)."
        )
    return best_idx


def ensure_single_gpu_env(
    min_free_mb: int = 70000,
    env: MutableMapping[str, str] | None = None,
) -> int:
    """Verify single-GPU env or auto-assign an idle GPU into CUDA_VISIBLE_DEVICES."""
    target_env: MutableMapping[str, str] = os.environ if env is None else env
    raw = target_env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        return assert_single_gpu(target_env)
    gpu_idx = select_free_gpu(min_free_mb=min_free_mb)
    target_env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    return gpu_idx


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Select an idle GPU meeting min free VRAM.")
    parser.add_argument("--min-free-mb", type=int, default=50000)
    args = parser.parse_args()
    print(select_free_gpu(min_free_mb=args.min_free_mb))
