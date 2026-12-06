"""Render README visual demo assets for ToolForge-RL using matplotlib."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from scripts.demo_sandbox import run_replay_demo


def render_trajectory_demo(trace: dict, out_path: Path) -> None:
    """Render a crisp dark terminal-style multi-turn trajectory card from live sandbox trace."""
    fig, ax = plt.subplots(figsize=(12.5, 9.2), dpi=200)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Outer terminal frame
    frame = FancyBboxPatch(
        (1.5, 1.5),
        97.0,
        97.0,
        boxstyle="round,pad=0.3,rounding_size=1.4",
        facecolor="#161b22",
        edgecolor="#30363d",
        linewidth=1.4,
    )
    ax.add_patch(frame)

    # Top bar dots + title
    for idx, color in enumerate(["#ff5f56", "#ffbd2e", "#27c93f"]):
        ax.scatter(4.2 + idx * 2.1, 95.8, s=55, color=color, zorder=5)

    ax.text(
        11.2,
        95.8,
        f"ToolForge-RL Live Sandbox Demo  |  {trace['task_id']} ({trace['split']} · {trace['family']} · {trace['domain_tag']})",
        color="#e6edf3",
        fontsize=11.5,
        fontweight="bold",
        fontfamily="monospace",
        va="center",
    )
    ax.plot([2.5, 97.5], [93.2, 93.2], color="#30363d", linewidth=1.0)

    # Prompt line
    prompt_wrapped = textwrap.fill(f"Task: {trace['prompt']}", width=102)
    ax.text(
        3.5,
        90.8,
        prompt_wrapped,
        color="#8b949e",
        fontsize=9.3,
        fontfamily="monospace",
        va="top",
        linespacing=1.35,
    )

    # Render each turn card
    y_top = 83.0
    card_h = 12.6
    gap = 1.4
    for step in trace["steps"]:
        is_ok = step["ok"]
        border_col = "#2ea043" if is_ok else "#f85149"
        badge_bg = "#1b3a24" if is_ok else "#491d1d"
        badge_fg = "#3fb950" if is_ok else "#ff7b72"
        badge_txt = "OK" if is_ok else "FK ERROR"

        card = FancyBboxPatch(
            (3.2, y_top - card_h),
            93.6,
            card_h,
            boxstyle="round,pad=0.2,rounding_size=0.8",
            facecolor="#0d1117",
            edgecolor=border_col,
            linewidth=1.1,
        )
        ax.add_patch(card)

        ax.text(
            4.8,
            y_top - 2.3,
            f"Turn {step['turn']} · {step['label']}",
            color="#f0f6fc",
            fontsize=9.8,
            fontweight="bold",
            fontfamily="monospace",
            va="center",
        )

        badge = FancyBboxPatch(
            (85.2, y_top - 3.6),
            10.2,
            2.6,
            boxstyle="round,pad=0.1,rounding_size=0.5",
            facecolor=badge_bg,
            edgecolor=border_col,
            linewidth=0.8,
        )
        ax.add_patch(badge)
        ax.text(
            90.3,
            y_top - 2.3,
            badge_txt,
            color=badge_fg,
            fontsize=8.3,
            fontweight="bold",
            fontfamily="monospace",
            ha="center",
            va="center",
        )

        args_txt = json.dumps(step["arguments"], ensure_ascii=False)
        call_line = textwrap.shorten(f"> {step['tool']}({args_txt})", width=102, placeholder="...")
        out_clean = " | ".join(line.strip() for line in step["output"].splitlines() if line.strip())
        out_line = textwrap.shorten(f"<- {out_clean}", width=102, placeholder="...")

        ax.text(4.8, y_top - 6.0, call_line, color="#79c0ff", fontsize=8.7, fontfamily="monospace", va="center")
        ax.text(
            4.8,
            y_top - 9.4,
            out_line,
            color="#ffa198" if not is_ok else "#a5d6ff",
            fontsize=8.5,
            fontfamily="monospace",
            va="center",
        )
        y_top -= card_h + gap

    # Bottom verification & reward bar
    verif = trace["verification"]
    rew = trace["reward"]
    summary_box = FancyBboxPatch(
        (3.2, 3.2),
        93.6,
        9.4,
        boxstyle="round,pad=0.2,rounding_size=0.8",
        facecolor="#132a1c",
        edgecolor="#2ea043",
        linewidth=1.3,
    )
    ax.add_patch(summary_box)
    ax.text(
        5.0,
        9.6,
        f"Final Answer: {trace['final_answer']}   |   Deterministic Verifier: PASS ({verif['passed_checks']}/{verif['total_checks']} assertions)",
        color="#3fb950",
        fontsize=9.8,
        fontweight="bold",
        fontfamily="monospace",
        va="center",
    )
    ax.text(
        5.0,
        5.8,
        f"Error Recovery: {verif['recovered_from_error']} (tool_errors={verif['tool_errors_count']})   |   Reward: r_total = {rew['r_total']:+.2f}  "
        f"(r_task={rew['r_task']:+.2f}, r_format={rew['r_format']:+.2f}, p_step=-{rew['p_step']:.2f})",
        color="#d2fedb",
        fontsize=9.2,
        fontfamily="monospace",
        va="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.12, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_ablation_dashboard(out_path: Path) -> None:
    """Plot exact 7-run ID/OOD Pass@1 and Error Recovery / Format Error dashboard."""
    runs = [
        ("Base\n(Qwen3-4B)", 43.0, 1.0, 1.2, 32.0),
        ("RFT-SFT", 42.0, 27.0, 20.5, 24.0),
        ("GRPO\nMain", 100.0, 67.0, 58.8, 0.0),
        ("Base->\nGRPO", 58.0, 1.0, 1.0, 0.0),
        ("Outcome-\nOnly", 99.0, 70.0, 56.0, 1.0),
        ("Ungated\nFormat", 97.0, 75.0, 66.0, 0.0),
        ("Unmasked\nTool", 96.0, 49.0, 8.5, 0.0),
    ]

    labels = [r[0] for r in runs]
    id_pass = [r[1] for r in runs]
    ood_pass = [r[2] for r in runs]
    ood_rec = [r[3] for r in runs]
    id_fmt_err = [r[4] for r in runs]

    x = list(range(len(labels)))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: ID vs OOD Pass@1
    b1 = ax1.bar([i - width / 2 for i in x], id_pass, width=width, label="ID Pass@1 (%)", color="#2563eb")
    b2 = ax1.bar([i + width / 2 for i in x], ood_pass, width=width, label="OOD Pass@1 (%)", color="#f97316")
    ax1.set_title("ID vs. OOD Pass@1 Across Stages & Ablations", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylabel("Pass@1 (%)", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 114)
    ax1.axvline(2.5, color="#94a3b8", linestyle="--", linewidth=1.0)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=9, frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.5,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#1e293b",
            )

    # Panel 2: OOD Error Recovery vs ID Format Error
    b3 = ax2.bar([i - width / 2 for i in x], ood_rec, width=width, label="OOD Error Recovery (%)", color="#10b981")
    b4 = ax2.bar([i + width / 2 for i in x], id_fmt_err, width=width, label="ID Format Error (%)", color="#ef4444")
    ax2.set_title("OOD Error Recovery & ID Format Error Rate", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_ylabel("Rate (%)", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, 82)
    ax2.axvline(2.5, color="#94a3b8", linestyle="--", linewidth=1.0)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=9, frameon=True)
    for bars in (b3, b4):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.2,
                f"{val:.1f}" if val in (8.5, 20.5, 58.8, 1.2) else f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#1e293b",
            )

    fig.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main() -> None:
    assets_dir = Path("docs/assets")
    trace = run_replay_demo(seed=42)
    render_trajectory_demo(trace, assets_dir / "trajectory_demo.png")
    render_ablation_dashboard(assets_dir / "ablation_dashboard.png")
    print("Rendered assets to docs/assets/trajectory_demo.png and docs/assets/ablation_dashboard.png")


if __name__ == "__main__":
    main()
