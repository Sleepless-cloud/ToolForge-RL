#!/usr/bin/env python3
"""Analyze official Spider 1.0 Dev 7-run results, build Bad Case Error Taxonomy, and plot dashboard."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

RUN_ORDER = [
    ("stage0_base_spider_dev", "Base (Qwen3-4B)"),
    ("stage1_rft_sft_spider_dev", "Stage1 RFT-SFT"),
    ("grpo_main_spider_dev", "GRPO Main"),
    ("ablation_base_to_grpo_spider_dev", "Abl: Base->GRPO"),
    ("ablation_outcome_only_spider_dev", "Abl: Outcome-Only"),
    ("ablation_ungated_format_ctrl_spider_dev", "Abl: Ungated-Fmt"),
    ("ablation_unmasked_tool_spider_dev", "Abl: Unmasked-Tool"),
]


def classify_failure(rec: dict[str, Any]) -> str:
    """Categorize a failed Spider multi-turn rollout into an interpretable engineering error class."""
    trace = rec.get("trace") or []
    if rec.get("exhausted_turns"):
        return "Turn Budget Exhausted (8 turns)"
    sql_calls = [s for s in trace if s.get("tool") == "sql_query"]
    if not sql_calls:
        return "No SQL Executed"
    schema_inspected = any(
        "sqlite_master" in str(s.get("args", "")).lower() or "pragma" in str(s.get("args", "")).lower()
        for s in sql_calls
    )
    if not schema_inspected:
        return "Skipped Schema Inspection"
    if not sql_calls[-1].get("ok"):
        return "Unresolved SQL Error"

    # Last SQL executed cleanly, yet output did not match gold_sql result set
    gold = (rec.get("gold_sql") or "").lower()
    last_sql = str(sql_calls[-1].get("args", {}).get("sql", "")).lower()
    if "join" in gold and "join" not in last_sql:
        return "Missing Table JOIN"
    if any(k in gold for k in ("group by", "having", "order by", "distinct", "intersect", "except", "union")):
        return "Aggregation / Set / Order Logic"
    if "where" in gold:
        return "Filter / Value / Case Mismatch"
    return "Column / Projection Mismatch"


def summarize_traces(traces_path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(rows)
    passed = sum(1 for r in rows if r["task_passed"])
    exh = sum(1 for r in rows if r.get("exhausted_turns"))
    schema_cnt = sum(
        1
        for r in rows
        if any(
            "sqlite_master" in str(s.get("args", "")).lower() or "pragma" in str(s.get("args", "")).lower()
            for s in r.get("trace", [])
        )
    )
    sql_calls = [s for r in rows for s in r.get("trace", []) if s.get("tool") == "sql_query"]
    sql_ok = sum(1 for s in sql_calls if s.get("ok"))
    sql_errors = sum(1 for s in sql_calls if not s.get("ok"))

    fail_cats = Counter(classify_failure(r) for r in rows if not r["task_passed"])
    return {
        "total": n,
        "passed": passed,
        "ex": round(passed / max(1, n), 4),
        "sql_valid_rate": round(sql_ok / max(1, len(sql_calls)), 4),
        "sql_errors": sql_errors,
        "schema_inspect_rate": round(schema_cnt / max(1, n), 4),
        "exhausted_rate": round(exh / max(1, n), 4),
        "avg_turns": round(sum(r.get("turns_used", 0) for r in rows) / max(1, n), 2),
        "failure_taxonomy": dict(fail_cats.most_common()),
    }


def plot_dashboard(stats: list[tuple[str, str, dict[str, Any]]], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [lbl for _, lbl, _ in stats]
    exs = [s["ex"] * 100.0 for _, _, s in stats]
    sql_ok = [s["sql_valid_rate"] * 100.0 for _, _, s in stats]
    exh = [s["exhausted_rate"] * 100.0 for _, _, s in stats]

    grpo_entry = next((s for key, _, s in stats if key == "grpo_main_spider_dev"), stats[-1][2])
    tax = grpo_entry["failure_taxonomy"]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#CBD5E1"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # Left: 7-run Spider 1.0 Dev EX & SQL Valid Rate
    y = np.arange(len(labels))
    bar_colors = []
    for key, _, _ in stats:
        if key == "grpo_main_spider_dev":
            bar_colors.append("#0F766E")
        elif key.startswith("stage"):
            bar_colors.append("#1B365D")
        else:
            bar_colors.append("#64748B")

    bars = ax1.barh(y, exs, height=0.58, color=bar_colors, alpha=0.92, label="Execution Accuracy (EX %)")
    ax1.scatter(sql_ok, y, color="#D97706", s=55, zorder=5, label="SQL Valid Rate (%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Percentage (%)")
    ax1.set_title("Official Spider 1.0 Dev (1,034 Tasks, 20 Unseen Real DBs)", fontweight="bold", color="#1B365D")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, val, ex_r in zip(bars, exs, exh):
        ax1.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9, fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9)

    # Right: GRPO Main remaining failure taxonomy
    tax_items = list(tax.items())
    tax_labels = [k for k, _ in tax_items]
    tax_vals = [v for _, v in tax_items]
    total_fail = max(1, sum(tax_vals))
    y2 = np.arange(len(tax_labels))
    bars2 = ax2.barh(y2, tax_vals, height=0.56, color="#B45309", alpha=0.82)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(tax_labels, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Failed Tasks (out of 1,034)")
    ax2.set_title("GRPO Main Remaining Failure Taxonomy", fontweight="bold", color="#1B365D")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.set_xlim(0, max(tax_vals) * 1.28 if tax_vals else 10)
    for bar, val in zip(bars2, tax_vals):
        ax2.text(
            val + max(tax_vals) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val} ({100.0 * val / total_fail:.1f}%)",
            va="center",
            fontsize=8.5,
        )

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Spider 1.0 Dev traces and plot dashboard")
    parser.add_argument("--eval-dir", default="results/spider_eval")
    parser.add_argument("--out-json", default="results/spider_eval/spider_analysis_summary.json")
    parser.add_argument("--out-png", default="docs/assets/spider_eval_dashboard.png")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    stats: list[tuple[str, str, dict[str, Any]]] = []
    for key, label in RUN_ORDER:
        tp = eval_dir / f"{key}_traces.jsonl"
        if tp.is_file():
            stats.append((key, label, summarize_traces(tp)))

    if not stats and Path(args.out_json).is_file():
        cached = json.loads(Path(args.out_json).read_text(encoding="utf-8"))
        for key, label in RUN_ORDER:
            if key in cached:
                stats.append((key, label, cached[key]))

    if not stats:
        raise RuntimeError(f"No *_traces.jsonl or cached {args.out_json} found under {eval_dir}")

    out_payload = {key: s for key, _, s in stats}
    Path(args.out_json).write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_dashboard(stats, Path(args.out_png))

    print("| Run | Spider 1.0 Dev EX | SQL Valid | Schema Inspect | Exhausted (8t) | Avg Turns |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for key, label, s in stats:
        print(
            f"| `{key}` | {s['ex']*100:.2f}% ({s['passed']}/{s['total']}) | "
            f"{s['sql_valid_rate']*100:.1f}% | {s['schema_inspect_rate']*100:.1f}% | "
            f"{s['exhausted_rate']*100:.1f}% | {s['avg_turns']:.2f} |"
        )
    print(f"\nSaved summary JSON -> {args.out_json}")
    print(f"Saved dashboard PNG -> {args.out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
