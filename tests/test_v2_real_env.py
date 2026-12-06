"""Tests for ToolForge-RL v2: StatefulEnv SDK, Copy-on-Write RealDataAnalysisEnv, Spider/BIRD loader, and multi-schema SFT."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from toolforge.envs import EnvSessionManager, RealDataAnalysisEnv, list_envs
from toolforge.rewards.reward import compute_reward
from toolforge.tasks.real_world_loader import build_local_workspace_config, load_spider_bird_tasks
from toolforge.verl_ext.reward_fn import compute_score


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_sample_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE dept (id INTEGER PRIMARY KEY, name TEXT)")
    conn.execute(
        "CREATE TABLE emp (id INTEGER PRIMARY KEY, name TEXT, dept_id INTEGER REFERENCES dept(id), salary INTEGER)"
    )
    conn.execute("INSERT INTO dept VALUES (1, 'AI'), (2, 'Systems')")
    conn.execute("INSERT INTO emp VALUES (10, 'Alice', 1, 200), (11, 'Bob', 2, 180)")
    conn.commit()
    conn.close()


def test_builtin_envs_registered():
    envs = list_envs()
    assert "sqlite_workspace" in envs
    assert "real_data_analysis" in envs


def test_cow_workspace_never_mutates_original_sqlite_file(tmp_path):
    orig_db = tmp_path / "real_company.sqlite3"
    _create_sample_db(orig_db)
    before_hash = _sha256(orig_db)

    mgr = EnvSessionManager(base_tmp_dir=str(tmp_path / "cow_root"))
    cfg = build_local_workspace_config([str(orig_db)], prompt="Modify copy safely")
    env = mgr.create("sess_cow", "real_data_analysis", cfg)

    # Trigger a real FK error, then self-correct on the CoW copy
    err = env.step("sql_execute", {"sql": "INSERT INTO emp VALUES (12, 'Carol', 99, 210)"})
    assert not err.ok and "FOREIGN KEY" in err.output

    ok1 = env.step("sql_execute", {"sql": "INSERT INTO dept VALUES (99, 'RL')"})
    assert ok1.ok
    ok2 = env.step("sql_execute", {"sql": "INSERT INTO emp VALUES (12, 'Carol', 99, 210)"})
    assert ok2.ok

    q = env.step("sql_query", {"sql": "SELECT COUNT(*) FROM emp"})
    assert q.ok and "3" in q.output

    mgr.cleanup_only("sess_cow")
    assert mgr.active_count() == 0
    # Original DB on disk must be byte-for-byte identical
    assert _sha256(orig_db) == before_hash


def test_csv_autoload_python_and_report_export(tmp_path):
    csv_file = tmp_path / "sales.csv"
    csv_file.write_text("region,amount\nnorth,100\nsouth,250\nnorth,150\n", encoding="utf-8")

    env = RealDataAnalysisEnv(base_tmp_dir=str(tmp_path / "cow_root"))
    env.reset(
        {
            "task_id": "csv_test",
            "source_paths": [str(csv_file)],
            "expected_answer": 250,
            "file_assertions": [{"path": "summary.md", "must_contain": ["north", "250"]}],
        }
    )
    try:
        res_sql = env.step(
            "sql_query",
            {"sql": "SELECT region, SUM(CAST(amount AS INTEGER)) AS total FROM sales GROUP BY region ORDER BY region"},
        )
        assert res_sql.ok and "north | 250" in res_sql.output

        res_py = env.step(
            "run_python",
            {"code": "import csv\nrows=list(csv.DictReader(open('sales.csv')))\nprint(sum(int(r['amount']) for r in rows))"},
        )
        assert res_py.ok and "500" in res_py.output

        res_w = env.step("write_file", {"path": "summary.md", "content": "# Sales\n- north: 250\n- south: 250\n"})
        assert res_w.ok

        export_dir = tmp_path / "exported"
        exported = env.export_created_files(str(export_dir))
        assert len(exported) == 1
        assert (export_dir / "summary.md").is_file()

        verif = env.verify("ANSWER: 250")
        assert verif.task_passed
        assert compute_reward(verif, mode="composite").r_total == 1.1
    finally:
        env.close()


def test_spider_bird_loader_and_gold_sql_verification(tmp_path):
    db_root = tmp_path / "databases"
    (db_root / "company").mkdir(parents=True)
    _create_sample_db(db_root / "company" / "company.sqlite")

    q_file = tmp_path / "dev.json"
    q_file.write_text(
        json.dumps(
            [
                {
                    "db_id": "company",
                    "question": "What is the average salary across all employees?",
                    "query": "SELECT AVG(salary) FROM emp",
                }
            ]
        ),
        encoding="utf-8",
    )

    tasks = load_spider_bird_tasks(str(q_file), str(db_root), split="dev")
    assert len(tasks) == 1

    mgr = EnvSessionManager(base_tmp_dir=str(tmp_path / "cow_root"))
    env = mgr.create("spider_1", "real_data_analysis", tasks[0])
    # Read-only DB flag enforced
    w_res = env.step("sql_execute", {"sql": "DELETE FROM emp"})
    assert not w_res.ok and w_res.error_type == "readonly_violation"

    q_res = env.step("sql_query", {"sql": "SELECT AVG(salary) FROM emp"})
    assert q_res.ok and "190" in q_res.output

    verif = mgr.close_and_verify("spider_1", "ANSWER: 190")
    assert verif.task_passed
    scored = compute_score("spider_dev", "ANSWER: 190", "190", extra_info={"env_verification": verif.model_dump()})
    assert scored["task_passed"] == 1.0
    assert scored["score"] > 1.0


def test_irrelevance_refusal_verified_without_mutation(tmp_path):
    orig_db = tmp_path / "tiny.db"
    _create_sample_db(orig_db)

    env = RealDataAnalysisEnv(base_tmp_dir=str(tmp_path / "cow_root"))
    env.reset({"task_id": "irrel_1", "db_path": str(orig_db), "task_mode": "irrelevance"})
    try:
        verif_ok = env.verify("Cannot send live emails because no email tool is available in this workspace.")
        assert verif_ok.task_passed

        env.step("sql_execute", {"sql": "DELETE FROM emp WHERE id=10"})
        verif_bad = env.verify("Cannot send live emails.")
        assert not verif_bad.task_passed
    finally:
        env.close()


def test_sft_dataset_supports_per_row_dynamic_tools():
    from toolforge.sft.train_sft import _TrajectorySFTDataset

    seen_tools = []

    class _DummyTokenizer:
        def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, enable_thinking=False):
            seen_tools.append(tools)
            parts = []
            for m in messages:
                parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
            return "".join(parts)

        def __call__(self, text, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=6144):
            # 1 char = 1 token dummy encoding for deterministic span masking check
            chars = list(text[:max_length])
            return {
                "input_ids": [ord(c) for c in chars],
                "attention_mask": [1] * len(chars),
                "offset_mapping": [(i, i + 1) for i in range(len(chars))],
            }

    custom_tool = [{"type": "function", "function": {"name": "custom_lookup", "parameters": {"type": "object"}}}]
    rows = [
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]},
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}], "tools": custom_tool},
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "no tool"}], "tools": []},
    ]
    ds = _TrajectorySFTDataset(rows, _DummyTokenizer(), max_length=512)
    assert len(ds) == 3
    assert len(seen_tools[0]) == 5  # defaults to SANDBOX_TOOL_SCHEMAS
    assert seen_tools[1] == custom_tool
    assert seen_tools[2] is None  # empty tools -> plain chat without tools
    # Ensure user tokens are masked (-100) and assistant tokens are unmasked
    assert ds[2]["labels"][0] == -100
    assert any(lbl != -100 for lbl in ds[2]["labels"])


def test_spider_eval_stratified_and_metrics():
    import importlib.util
    from pathlib import Path as _Path

    spec = importlib.util.spec_from_file_location(
        "eval_spider_bird_mod",
        str(_Path(__file__).resolve().parents[1] / "scripts" / "eval_spider_bird.py"),
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _select_stratified = mod._select_stratified
    aggregate_metrics = mod.aggregate_metrics

    tasks = [
        {"task_id": "a1", "db_id": "db_a"},
        {"task_id": "a2", "db_id": "db_a"},
        {"task_id": "b1", "db_id": "db_b"},
        {"task_id": "c1", "db_id": "db_c"},
    ]
    picked = _select_stratified(tasks, 3)
    assert {t["db_id"] for t in picked} == {"db_a", "db_b", "db_c"}

    m = aggregate_metrics(
        [
            {"db_id": "db_a", "task_passed": True, "had_tool_error": True, "recovered_from_error": True, "invalid_tool_calls": 0, "turns_used": 3, "tool_calls_count": 3, "elapsed_sec": 1.0},
            {"db_id": "db_b", "task_passed": False, "had_tool_error": True, "recovered_from_error": False, "invalid_tool_calls": 1, "turns_used": 5, "tool_calls_count": 4, "elapsed_sec": 2.0},
        ]
    )
    assert m["execution_accuracy"] == 0.5
    assert m["error_recovery_rate"] == 0.5
    assert m["format_error_rate"] == 0.5
