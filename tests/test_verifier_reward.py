import pytest
from toolforge.sandbox.schemas import DBAssertion, FileAssertion, TaskSpec, VerificationResult
from toolforge.sandbox.session import SandboxSession
from toolforge.sandbox.tools import execute_tool
from toolforge.sandbox.verifier import verify_session
from toolforge.rewards.reward import compute_reward


def _make_verify_task() -> TaskSpec:
    return TaskSpec(
        task_id="v_001",
        family="F2",
        split="train",
        prompt="Fix order 2 total and write report.json.",
        seed_sql="""
        CREATE TABLE orders (id INTEGER PRIMARY KEY, qty INTEGER CHECK(qty > 0), total REAL);
        INSERT INTO orders VALUES (1, 2, 20.0), (2, 3, 0.0);
        """,
        db_assertions=[
            DBAssertion(name="order2_total", sql="SELECT total FROM orders WHERE id = 2", expected=30.0, critical=True),
            DBAssertion(name="positive_qty_inv", sql="SELECT COUNT(*) FROM orders WHERE qty <= 0", expected=0, critical=True),
        ],
        file_assertions=[
            FileAssertion(name="report_json", path="report.json", must_exist=True, json_equals={"fixed_id": 2}, critical=False),
        ],
        expected_answer="30.0",
        answer_type="numeric",
        answer_tolerance=1e-2,
        optimal_turns=3,
        max_turns=6,
    )


def test_verifier_checks_db_file_and_numeric_answer():
    session = SandboxSession(_make_verify_task())
    try:
        # Induce a recoverable SQL error first
        bad = execute_tool(session, "sql_execute", {"sql": "UPDATE orders SET qty = -1 WHERE id = 2"})
        assert bad.ok is False
        assert execute_tool(session, "sql_execute", {"sql": "UPDATE orders SET total = 30.0 WHERE id = 2"}).ok is True
        assert execute_tool(session, "write_file", {"path": "report.json", "content": "{\"fixed_id\": 2}"}).ok is True
        session.telemetry.turns_used = 4
        res = verify_session(session, session.task_spec, "The updated total is **30.00**.")
        assert res.task_passed is True
        assert res.recovered_from_error is True
        assert res.passed_checks == res.total_checks
    finally:
        session.cleanup()


def test_verifier_partial_credit_only_without_constraint_violation():
    session = SandboxSession(_make_verify_task())
    try:
        # DB checks pass (critical), file missing (non-critical), wrong answer
        assert execute_tool(session, "sql_execute", {"sql": "UPDATE orders SET total = 30.0 WHERE id = 2"}).ok is True
        res = verify_session(session, session.task_spec, "999")
        assert res.task_passed is False
        assert res.critical_violation is False
        assert res.partial_score == pytest.approx(0.3)

        # Now violate critical check (order2_total != 30)
        assert execute_tool(session, "sql_execute", {"sql": "UPDATE orders SET total = 5.0 WHERE id = 2"}).ok is True
        res_bad = verify_session(session, session.task_spec, "999")
        assert res_bad.task_passed is False
        assert res_bad.critical_violation is True
        assert res_bad.partial_score == 0.0
    finally:
        session.cleanup()


def test_composite_reward_blocks_format_farming():
    verif = VerificationResult(
        task_id="x",
        family="F1",
        task_passed=False,
        partial_score=0.0,
        invalid_tool_calls=0,
        tool_calls_count=2,
        turns_used=3,
        optimal_turns=3,
    )
    rb = compute_reward(verif, mode="composite")
    assert rb.r_task == 0.0
    assert rb.r_format == 0.0
    assert rb.p_step == 0.0
    assert rb.r_total == 0.0


def test_composite_reward_penalizes_malformed_and_excess_turns():
    bad_fmt = VerificationResult(
        task_id="x",
        family="F1",
        task_passed=False,
        invalid_tool_calls=1,
        turns_used=3,
        optimal_turns=3,
    )
    rb_bad = compute_reward(bad_fmt, mode="composite")
    assert rb_bad.r_format == pytest.approx(-0.2)
    assert rb_bad.r_total == pytest.approx(-0.2)

    exhausted = VerificationResult(
        task_id="x",
        family="F1",
        task_passed=False,
        invalid_tool_calls=0,
        exhausted_turns=True,
        turns_used=6,
        optimal_turns=3,
    )
    assert compute_reward(exhausted, mode="composite").r_format == pytest.approx(-0.2)

    passed_slow = VerificationResult(
        task_id="x",
        family="F1",
        task_passed=True,
        invalid_tool_calls=0,
        turns_used=6,
        optimal_turns=3,
    )
    rb_slow = compute_reward(passed_slow, mode="composite")
    assert rb_slow.r_task == pytest.approx(1.0)
    assert rb_slow.r_format == pytest.approx(0.1)
    assert rb_slow.p_step == pytest.approx(0.06)
    assert rb_slow.r_total == pytest.approx(1.04)


def test_outcome_only_and_ungated_format_control_modes():
    failed_valid = VerificationResult(
        task_id="x",
        family="F1",
        task_passed=False,
        partial_score=0.3,
        invalid_tool_calls=0,
        turns_used=2,
        optimal_turns=2,
    )
    rb_out = compute_reward(failed_valid, mode="outcome_only")
    assert rb_out.r_total == 0.0
    rb_ctrl = compute_reward(failed_valid, mode="ungated_format_control")
    assert rb_ctrl.r_format == pytest.approx(0.1)
    assert rb_ctrl.r_total > 0.0
