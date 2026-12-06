import re
import pandas as pd
from toolforge.sandbox.session import SandboxSession
from toolforge.sandbox.tools import execute_tool
from toolforge.sandbox.verifier import verify_session
from toolforge.tasks.generators import GENERIC_SYSTEM_PROMPT, SANDBOX_TOOL_SCHEMAS, generate_splits
from toolforge.tasks.build_dataset import export_verl_parquet


def _extract_tables(seed_sql: str) -> set[str]:
    return {m.lower() for m in re.findall(r"CREATE\s+TABLE\s+([a-zA-Z0-9_]+)", seed_sql, re.IGNORECASE)}


def test_splits_have_target_sizes_and_zero_leakage():
    splits = generate_splits(seed=42)
    assert len(splits["train"]) == 700
    assert len(splits["val"]) == 100
    assert len(splits["test_id"]) == 100
    assert len(splits["test_ood"]) == 100

    all_ids = [t.task_id for s in splits.values() for t in s]
    assert len(all_ids) == len(set(all_ids))

    train_tables = set().union(*(_extract_tables(t.seed_sql) for t in splits["train"]))
    ood_tables = set().union(*(_extract_tables(t.seed_sql) for t in splits["test_ood"]))
    assert train_tables.isdisjoint(ood_tables), f"OOD table leakage: {train_tables & ood_tables}"


def test_all_oracles_pass_and_empty_runs_fail():
    splits = generate_splits(seed=42)
    check_specs = (
        splits["train"][:40]
        + splits["val"]
        + splits["test_id"]
        + splits["test_ood"]
    )
    for spec in check_specs:
        # 1. Empty no-tool run must fail
        s_empty = SandboxSession(spec)
        try:
            verif_empty = verify_session(s_empty, spec, "")
            assert verif_empty.task_passed is False, f"{spec.task_id} passed with empty run!"
        finally:
            s_empty.cleanup()

        # 2. Oracle run must pass 100%
        s_oracle = SandboxSession(spec)
        try:
            for call in spec.oracle_calls:
                res = execute_tool(s_oracle, call.name, call.arguments)
                assert res.ok is True, f"Oracle tool failed for {spec.task_id}: {call.name} -> {res.output}"
            s_oracle.telemetry.turns_used = len(spec.oracle_calls)
            verif = verify_session(s_oracle, spec, spec.oracle_answer)
            assert verif.task_passed is True, f"Oracle failed for {spec.task_id}: {verif.failed_checks}"
        finally:
            s_oracle.cleanup()


def test_parquet_export_schema_matches_verl_contract(tmp_path):
    splits = generate_splits(seed=42, counts={"train": 8, "val": 4, "test_id": 4, "test_ood": 4})
    out_pq = tmp_path / "train.parquet"
    export_verl_parquet(splits["train"], str(out_pq))
    df = pd.read_parquet(out_pq)
    assert len(df) == 8
    row = df.iloc[0].to_dict()
    assert row["data_source"] == "toolforge_sandbox"
    assert row["agent_name"] == "sandbox_tool_agent"
    assert isinstance(row["prompt"], (list, tuple)) or hasattr(row["prompt"], "__len__")
    assert row["prompt"][0]["role"] == "system"
    assert row["prompt"][1]["role"] == "user"
    assert "task_spec_json" in row["extra_info"]
    assert "sql_query" not in GENERIC_SYSTEM_PROMPT
    assert "sql_execute" not in GENERIC_SYSTEM_PROMPT
    assert len(SANDBOX_TOOL_SCHEMAS) == 5
