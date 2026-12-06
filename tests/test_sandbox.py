import os
import pytest
from toolforge.sandbox.schemas import TaskSpec
from toolforge.sandbox.session import SandboxSession
from toolforge.sandbox.tools import execute_tool


def _make_task() -> TaskSpec:
    rows = ", ".join(f"({i}, 'item_{i}', {i * 10})" for i in range(1, 65))
    seed_sql = f"""
    CREATE TABLE departments (
        dept_id INTEGER PRIMARY KEY,
        name TEXT NOT NULL
    );
    CREATE TABLE employees (
        emp_id INTEGER PRIMARY KEY,
        dept_id INTEGER NOT NULL REFERENCES departments(dept_id),
        salary INTEGER NOT NULL CHECK(salary > 0)
    );
    CREATE TABLE items (
        id INTEGER PRIMARY KEY,
        label TEXT NOT NULL,
        price INTEGER NOT NULL
    );
    INSERT INTO departments VALUES (1, 'eng');
    INSERT INTO employees VALUES (10, 1, 100);
    INSERT INTO items VALUES {rows};
    """
    return TaskSpec(
        task_id="test_001",
        family="F1",
        split="train",
        prompt="Inspect items and update employees.",
        seed_sql=seed_sql,
        seed_files={"notes.txt": "line1\nline2\nline3\n"},
    )


def test_sandbox_persists_state_and_cleans_up():
    session = SandboxSession(_make_task())
    work_dir = session.work_dir
    assert os.path.isdir(work_dir)
    res1 = execute_tool(session, "sql_execute", {"sql": "UPDATE employees SET salary = 200 WHERE emp_id = 10"})
    assert res1.ok is True
    res2 = execute_tool(session, "sql_query", {"sql": "SELECT salary FROM employees WHERE emp_id = 10"})
    assert res2.ok is True
    assert "200" in res2.output
    session.cleanup()
    assert not os.path.exists(work_dir)


def test_sql_query_is_readonly_and_capped():
    session = SandboxSession(_make_task())
    try:
        bad = execute_tool(session, "sql_query", {"sql": "INSERT INTO departments VALUES (2, 'sales')"})
        assert bad.ok is False
        bad_pragma = execute_tool(session, "sql_query", {"sql": "PRAGMA writable_schema = ON"})
        assert bad_pragma.ok is False
        big = execute_tool(session, "sql_query", {"sql": "SELECT id, label FROM items ORDER BY id"})
        assert big.ok is True
        assert "truncated" in big.output.lower() or "50" in big.output
        assert "item_60" not in big.output
    finally:
        session.cleanup()


def test_sql_execute_blocks_drop_and_multi_stmt_but_preserves_fk_error():
    session = SandboxSession(_make_task())
    try:
        drop_res = execute_tool(session, "sql_execute", {"sql": "DROP TABLE items"})
        assert drop_res.ok is False
        multi_res = execute_tool(
            session,
            "sql_execute",
            {"sql": "UPDATE employees SET salary = 150 WHERE emp_id = 10; DROP TABLE items"},
        )
        assert multi_res.ok is False

        fk_res = execute_tool(session, "sql_execute", {"sql": "INSERT INTO employees VALUES (11, 999, 50)"})
        assert fk_res.ok is False
        assert "foreign key" in fk_res.output.lower()

        chk_res = execute_tool(session, "sql_execute", {"sql": "UPDATE employees SET salary = -5 WHERE emp_id = 10"})
        assert chk_res.ok is False
        assert "check constraint" in chk_res.output.lower()
        assert session.telemetry.had_tool_error is True
        assert session.telemetry.tool_errors_count >= 4
    finally:
        session.cleanup()


def test_file_tools_block_path_traversal_and_symlinks(tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET")
    session = SandboxSession(_make_task())
    try:
        assert execute_tool(session, "read_file", {"path": "../etc/passwd"}).ok is False
        assert execute_tool(session, "write_file", {"path": str(tmp_path / "evil.txt"), "content": "x"}).ok is False
        link_path = os.path.join(session.work_dir, "escape_link")
        os.symlink(str(outside), link_path)
        sym_res = execute_tool(session, "read_file", {"path": "escape_link"})
        assert sym_res.ok is False
        ok_write = execute_tool(session, "write_file", {"path": "out/report.txt", "content": "hello"})
        assert ok_write.ok is True
        ok_read = execute_tool(session, "read_file", {"path": "out/report.txt"})
        assert ok_read.ok is True and "hello" in ok_read.output
    finally:
        session.cleanup()


def test_run_python_timeout_truncation_and_isolation():
    session = SandboxSession(_make_task())
    try:
        loop_res = execute_tool(session, "run_python", {"code": "while True:\n    pass"})
        assert loop_res.ok is False
        assert "timeout" in loop_res.output.lower()

        big_res = execute_tool(session, "run_python", {"code": "print('A' * 5000)"})
        assert big_res.ok is True
        assert len(big_res.output) <= 2048

        net_res = execute_tool(session, "run_python", {"code": "import socket\nprint(socket)"})
        assert net_res.ok is False

        esc_res = execute_tool(session, "run_python", {"code": "open(\"/etc/passwd\").read()"})
        assert esc_res.ok is False
    finally:
        session.cleanup()


def test_execute_tool_invalid_json_or_unknown_tool_records_telemetry():
    session = SandboxSession(_make_task())
    try:
        bad_json = execute_tool(session, "sql_query", "{bad json")
        assert bad_json.ok is False
        unknown = execute_tool(session, "nonexistent_tool", {})
        assert unknown.ok is False
        assert session.telemetry.invalid_tool_calls == 2
    finally:
        session.cleanup()
