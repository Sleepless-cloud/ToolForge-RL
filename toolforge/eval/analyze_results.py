"""Aggregate stage/ablation metrics into Markdown tables and matplotlib curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _parse_pct(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper() == "N/A":
        return None
    try:
        return float(s[:-1] if s.endswith("%") else s)
    except ValueError:
        return None


def _extract_bfcl_scores(bfcl_json: dict[str, Any]) -> tuple[str, str]:
    scores = bfcl_json.get("scores", {})
    overall = "-"
    multi_turn = "-"

    overall_row = (scores.get("data_overall.csv") or [{}])[0]
    non_live_row = (scores.get("data_non_live.csv") or [{}])[0]
    mt_row = (scores.get("data_multi_turn.csv") or [{}])[0]

    mt_raw = mt_row.get("Base") or mt_row.get("Multi Turn Base") or overall_row.get("Multi Turn Base") or mt_row.get("Overall Acc")
    if mt_raw and str(mt_raw).upper() != "N/A":
        multi_turn = str(mt_raw)

    cat_vals = [
        _parse_pct(non_live_row.get("Python Simple AST")),
        _parse_pct(non_live_row.get("Multiple AST")),
        _parse_pct(non_live_row.get("Irrelevance Detection")),
        _parse_pct(multi_turn if multi_turn != "-" else None),
    ]
    valid_vals = [v for v in cat_vals if v is not None]
    if len(valid_vals) == 4:
        overall = f"{sum(valid_vals) / 4.0:.2f}%"
    elif overall_row:
        overall = str(overall_row.get("Overall Acc") or overall_row.get("Non-Live Overall Acc") or "-")

    return overall, multi_turn


def build_summary_markdown(results_dir: str) -> str:
    root = Path(results_dir)
    run_dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "sandbox_test_id.json").is_file())

    lines = [
        "# ToolForge-RL Evaluation & Ablation Summary",
        "",
        "| Run | ID Pass@1 | OOD Pass@1 | ID Format Err | ID Avg Turns | ID Err Recovery | OOD Err Recovery | BFCL 4-Cat Avg | BFCL Multi-Turn |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rdir in run_dirs:
        id_m = json.loads((rdir / "sandbox_test_id.json").read_text(encoding="utf-8"))
        ood_path = rdir / "sandbox_test_ood.json"
        ood_m = json.loads(ood_path.read_text(encoding="utf-8")) if ood_path.is_file() else {}
        bfcl_path = rdir / "bfcl_metrics.json"
        bfcl_m = json.loads(bfcl_path.read_text(encoding="utf-8")) if bfcl_path.is_file() else {}
        bfcl_all, bfcl_mt = _extract_bfcl_scores(bfcl_m)

        id_rec = f"{id_m['error_recovery_rate']*100:.1f}%" if id_m.get("error_recovery_rate") is not None else "N/A"
        ood_rec = f"{ood_m['error_recovery_rate']*100:.1f}%" if ood_m.get("error_recovery_rate") is not None else "N/A"
        lines.append(
            f"| {rdir.name} | {id_m['pass_rate']*100:.1f}% | "
            f"{ood_m.get('pass_rate', 0.0)*100:.1f}% | "
            f"{id_m['format_error_rate']*100:.1f}% | "
            f"{id_m['avg_turns']:.2f} | {id_rec} | {ood_rec} | {bfcl_all} | {bfcl_mt} |"
        )
    return "\n".join(lines) + "\n"


def plot_summary(results_dir: str, plots_dir: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(results_dir)
    run_dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "sandbox_test_id.json").is_file())
    if not run_dirs:
        return []

    names, id_pass, ood_pass = [], [], []
    for rdir in run_dirs:
        id_m = json.loads((rdir / "sandbox_test_id.json").read_text(encoding="utf-8"))
        ood_p = rdir / "sandbox_test_ood.json"
        ood_m = json.loads(ood_p.read_text(encoding="utf-8")) if ood_p.is_file() else {}
        names.append(rdir.name)
        id_pass.append(id_m['pass_rate'] * 100.0)
        ood_pass.append(ood_m.get("pass_rate", 0.0) * 100.0)

    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = list(range(len(names)))
    w = 0.35
    ax.bar([i - w / 2 for i in x], id_pass, width=w, label="Test ID Pass@1 (%)")
    ax.bar([i + w / 2 for i in x], ood_pass, width=w, label="Test OOD Pass@1 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Pass@1 (%)")
    ax.set_title("ToolForge-RL Stage & Ablation Comparison")
    ax.legend()
    plt.tight_layout()
    out_png = out_dir / "pass_comparison.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return [str(out_png)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out-md", default="results/summary_report.md")
    p.add_argument("--plots-dir", default="results/plots")
    args = p.parse_args()
    md = build_summary_markdown(args.results_dir)
    Path(args.out_md).write_text(md, encoding="utf-8")
    plots = plot_summary(args.results_dir, args.plots_dir)
    print(md)
    print("Plots:", plots)
