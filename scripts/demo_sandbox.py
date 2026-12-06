"""Zero-GPU interactive & replay CLI demo for ToolForge-RL's stateful sandbox."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from toolforge.rewards.reward import compute_reward
from toolforge.sandbox.schemas import TaskSpec
from toolforge.sandbox.session import SandboxSession
from toolforge.sandbox.tools import execute_tool
from toolforge.sandbox.verifier import verify_session
from toolforge.tasks.generators import generate_splits


def _pick_ood_f2_task(seed: int = 42) -> TaskSpec:
    splits = generate_splits(seed=seed)
    for spec in splits["test_ood"]:
        if spec.family == "F2":
            return spec
    raise RuntimeError("No F2 task found in test_ood split")


def run_replay_demo(seed: int = 42, json_out: str | None = None) -> dict[str, Any]:
    """Run a live multi-turn OOD F2 episode demonstrating FK error recovery."""
    spec = _pick_ood_f2_task(seed=seed)
    if len(spec.oracle_calls) < 4:
        raise RuntimeError(f"Expected >= 4 oracle calls for {spec.task_id}")

    # Turn 1: read directive; Turn 2: inspect tables; Turn 3: trigger real FK error;
    # Turn 4-5: self-correct by creating berth first, then retrying vessel update.
    planned_turns = [
        ("Inspect directive", spec.oracle_calls[0].name, spec.oracle_calls[0].arguments),
        ("Inspect SQLite schema", spec.oracle_calls[1].name, spec.oracle_calls[1].arguments),
        (
            "Attempt vessel update before creating berth (triggers FK constraint)",
            spec.oracle_calls[3].name,
            spec.oracle_calls[3].arguments,
        ),
        (
            "Self-correct: create missing berth first",
            spec.oracle_calls[2].name,
            spec.oracle_calls[2].arguments,
        ),
        (
            "Retry vessel manifest update",
            spec.oracle_calls[3].name,
            spec.oracle_calls[3].arguments,
        ),
    ]

    print(f"=== ToolForge-RL Live Sandbox Demo ({spec.task_id} | {spec.split} | {spec.family}) ===")
    print(f"Prompt: {spec.prompt}\n")

    trace_steps: list[dict[str, Any]] = []
    session = SandboxSession(spec)
    try:
        for turn_idx, (label, tool_name, arguments) in enumerate(planned_turns, start=1):
            session.telemetry.turns_used = turn_idx
            res = execute_tool(session, tool_name, arguments)
            status = "OK" if res.ok else f"ERROR ({res.error_type or 'tool_error'})"
            print(f"[Turn {turn_idx}] {label}")
            print(f"  Call   : {tool_name}({json.dumps(arguments, ensure_ascii=False)})")
            print(f"  Status : {status}")
            for line in res.output.splitlines():
                print(f"  Output : {line}")
            print()
            trace_steps.append(
                {
                    "turn": turn_idx,
                    "label": label,
                    "tool": tool_name,
                    "arguments": arguments,
                    "ok": res.ok,
                    "error_type": res.error_type,
                    "output": res.output,
                }
            )

        final_answer = spec.oracle_answer
        verif = verify_session(session, spec, final_answer)
        reward = compute_reward(verif, mode="composite")
    finally:
        session.cleanup()

    print(f"Final Answer : {final_answer}")
    print(
        "Verification : "
        f"task_passed={verif.task_passed} ({verif.passed_checks}/{verif.total_checks} checks), "
        f"had_tool_error={verif.had_tool_error}, "
        f"recovered_from_error={verif.recovered_from_error}, "
        f"turns={verif.turns_used}/{verif.optimal_turns}"
    )
    print(
        "Reward       : "
        f"r_total={reward.r_total:+.2f} "
        f"(r_task={reward.r_task:+.2f}, r_format={reward.r_format:+.2f}, p_step=-{reward.p_step:.2f})"
    )

    payload = {
        "task_id": spec.task_id,
        "split": spec.split,
        "family": spec.family,
        "domain_tag": spec.domain_tag,
        "prompt": spec.prompt,
        "steps": trace_steps,
        "final_answer": final_answer,
        "verification": verif.model_dump(),
        "reward": reward.model_dump(),
    }
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def run_interactive_demo(split: str = "test_ood", index: int = 0, seed: int = 42) -> None:
    """Interactive REPL letting the user drive tools directly inside a live SandboxSession."""
    splits = generate_splits(seed=seed)
    tasks = splits[split]
    if not (0 <= index < len(tasks)):
        raise IndexError(f"Index {index} out of range for split {split!r} (0..{len(tasks)-1})")
    spec = tasks[index]

    print(f"=== Interactive Sandbox ({spec.task_id} | {spec.split} | {spec.family} | max_turns={spec.max_turns}) ===")
    print(f"Prompt: {spec.prompt}")
    print("Commands:")
    print('  sql_query <SQL> | sql_execute <SQL> | read_file <path> | write_file <path> <content> | run_python <code>')
    print("  final <answer>  (submit answer and run deterministic verifier)")
    print("  quit            (exit without scoring)\n")

    session = SandboxSession(spec)
    try:
        while session.telemetry.turns_used < spec.max_turns:
            raw = input(f"[Turn {session.telemetry.turns_used + 1}/{spec.max_turns}]> ").strip()
            if not raw:
                continue
            if raw in {"quit", "exit"}:
                print("Exited without verification.")
                return
            if raw.startswith("final "):
                answer = raw[len("final "):].strip()
                verif = verify_session(session, spec, answer)
                reward = compute_reward(verif, mode="composite")
                print(json.dumps({"verification": verif.model_dump(), "reward": reward.model_dump()}, indent=2))
                return

            parts = raw.split(" ", 1)
            cmd = parts[0]
            rest = parts[1].strip() if len(parts) > 1 else ""
            if cmd in {"sql_query", "sql_execute"}:
                args = {"sql": rest}
            elif cmd == "read_file":
                args = {"path": rest}
            elif cmd == "write_file":
                sub = rest.split(" ", 1)
                if len(sub) < 2:
                    print("Usage: write_file <rel_path> <content>")
                    continue
                args = {"path": sub[0], "content": sub[1]}
            elif cmd == "run_python":
                args = {"code": rest}
            else:
                print(f"Unknown command: {cmd!r}")
                continue

            session.telemetry.turns_used += 1
            res = execute_tool(session, cmd, args)
            print(f"[{'OK' if res.ok else res.error_type}] {res.output}\n")

        session.telemetry.exhausted_turns = True
        verif = verify_session(session, spec, "")
        reward = compute_reward(verif, mode="composite")
        print("Max turns reached:")
        print(json.dumps({"verification": verif.model_dump(), "reward": reward.model_dump()}, indent=2))
    finally:
        session.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="ToolForge-RL zero-GPU sandbox demo")
    parser.add_argument("--mode", choices=["replay", "interactive"], default="replay")
    parser.add_argument("--split", choices=["train", "val", "test_id", "test_ood"], default="test_ood")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", default=None, help="Optional JSON output path in replay mode")
    args = parser.parse_args()

    if args.mode == "replay":
        run_replay_demo(seed=args.seed, json_out=args.json_out)
    else:
        run_interactive_demo(split=args.split, index=args.index, seed=args.seed)


if __name__ == "__main__":
    main()
