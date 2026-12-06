"""Procedural multi-turn task generators across 5 families (ID + disjoint OOD)."""

from __future__ import annotations

import json
import random
from typing import Any

from toolforge.sandbox.schemas import DBAssertion, FileAssertion, OracleCall, TaskSpec

GENERIC_SYSTEM_PROMPT = (
    "You are a helpful AI assistant equipped with function tools to inspect and modify the local workspace. "
    "When a task requires reading data, checking schemas, running calculations, or updating state, "
    "call the provided tools accurately according to their JSON schemas rather than guessing. "
    "Keep your reasoning concise, recover from any tool errors using the returned diagnostics, "
    "and present the verified final answer clearly once all required actions are complete."
)

SANDBOX_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": "Execute a read-only SQL SELECT or PRAGMA query against the local SQLite database.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "Single read-only SQL query (SELECT, WITH, or PRAGMA)."}
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sql_execute",
            "description": "Execute a single SQL INSERT, UPDATE, or DELETE statement against the local SQLite database.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "Single INSERT, UPDATE, or DELETE SQL statement."}
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a text, log, JSON, or config file inside the local workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path within the workspace."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based end line (default 120)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file inside the local workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path within the workspace."},
                    "content": {"type": "string", "description": "Full text content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute a short pure-Python script (standard library only, 3s timeout) in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python script using standard library modules."}
                },
                "required": ["code"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# In-Domain Generators (F1 - F5)
# ---------------------------------------------------------------------------

def _gen_id_f1(rng: random.Random, task_id: str, split: str) -> TaskSpec:
    """F1: Schema discovery + multi-table SQL revenue/cost analytics."""
    regions = ["north_hub", "south_hub", "west_hub", "east_hub"]
    target_region = rng.choice(regions)
    cats = ["compute", "storage", "network"]
    target_cat = rng.choice(cats)

    wh_rows = [(i + 1, regions[i], rng.randint(2, 5)) for i in range(4)]
    prod_rows = [(i + 1, f"sku_{split}_{i+1}", cats[i % 3], round(rng.uniform(12.0, 95.0), 2)) for i in range(9)]
    ship_rows = []
    total_val = 0.0
    for sid in range(1, 16):
        wh_id = rng.randint(1, 4)
        prod_id = rng.randint(1, 9)
        qty = rng.randint(2, 18)
        status = rng.choice(["settled", "settled", "pending", "cancelled"])
        ship_rows.append((sid, wh_id, prod_id, qty, status))
        if regions[wh_id - 1] == target_region and prod_rows[prod_id - 1][2] == target_cat and status == "settled":
            total_val += qty * prod_rows[prod_id - 1][3]

    # Ensure at least one matching settled row so non-trivial
    if total_val == 0.0:
        wh_id = regions.index(target_region) + 1
        prod_id = cats.index(target_cat) + 1
        qty = rng.randint(3, 9)
        ship_rows.append((16, wh_id, prod_id, qty, "settled"))
        total_val += qty * prod_rows[prod_id - 1][3]
    total_val = round(total_val, 2)

    seed_sql = (
        "CREATE TABLE wh_nodes (node_id INTEGER PRIMARY KEY, region_code TEXT NOT NULL, tier INTEGER);\n"
        "CREATE TABLE catalog_skus (sku_id INTEGER PRIMARY KEY, sku_code TEXT NOT NULL, grp TEXT NOT NULL, unit_px REAL NOT NULL);\n"
        "CREATE TABLE ledger_tx (tx_id INTEGER PRIMARY KEY, node_id INTEGER REFERENCES wh_nodes(node_id), "
        "sku_id INTEGER REFERENCES catalog_skus(sku_id), units INTEGER NOT NULL, state TEXT NOT NULL);\n"
        + "\n".join(f"INSERT INTO wh_nodes VALUES ({r[0]}, \x27{r[1]}\x27, {r[2]});" for r in wh_rows) + "\n"
        + "\n".join(f"INSERT INTO catalog_skus VALUES ({r[0]}, \x27{r[1]}\x27, \x27{r[2]}\x27, {r[3]});" for r in prod_rows) + "\n"
        + "\n".join(f"INSERT INTO ledger_tx VALUES ({r[0]}, {r[1]}, {r[2]}, {r[3]}, \x27{r[4]}\x27);" for r in ship_rows)
    )
    prompt = (
        f"Inspect the local SQLite database schema first (table and column names are domain-encoded). "
        f"Compute the total settled monetary value (units * unit price) for category \x27{target_cat}\x27 "
        f"in region \x27{target_region}\x27. Return the numeric total rounded to 2 decimal places."
    )
    oracle_sql = (
        "SELECT ROUND(COALESCE(SUM(t.units * s.unit_px), 0), 2) "
        "FROM ledger_tx t "
        "JOIN wh_nodes w ON t.node_id = w.node_id "
        "JOIN catalog_skus s ON t.sku_id = s.sku_id "
        f"WHERE w.region_code = \x27{target_region}\x27 AND s.grp = \x27{target_cat}\x27 AND t.state = \x27settled\x27"
    )
    return TaskSpec(
        task_id=task_id,
        family="F1",
        split=split,
        prompt=prompt,
        seed_sql=seed_sql,
        db_assertions=[
            DBAssertion(name="row_count_intact", sql="SELECT COUNT(*) FROM ledger_tx", expected=len(ship_rows), critical=True),
        ],
        expected_answer=total_val,
        answer_type="numeric",
        answer_tolerance=0.02,
        optimal_turns=3,
        max_turns=6,
        domain_tag="id_logistics",
        oracle_calls=[
            OracleCall(name="sql_query", arguments={"sql": "SELECT name FROM sqlite_master WHERE type=\x27table\x27"}),
            OracleCall(name="sql_query", arguments={"sql": "PRAGMA table_info(ledger_tx)"}),
            OracleCall(name="sql_query", arguments={"sql": oracle_sql}),
        ],
        oracle_answer=f"ANSWER: {total_val:.2f}",
    )


def _gen_id_f2(rng: random.Random, task_id: str, split: str) -> TaskSpec:
    """F2: Incident-ticket driven transactional repair with FK + CHECK constraint."""
    new_dept_id = rng.randint(40, 89)
    new_dept_name = f"dept_{split}_{rng.randint(100, 999)}"
    emp_id = rng.randint(101, 199)
    old_sal = rng.randint(4000, 7000)
    new_sal = old_sal + rng.randint(500, 2500)

    seed_sql = f"""
    CREATE TABLE org_units (
        unit_id INTEGER PRIMARY KEY,
        unit_name TEXT NOT NULL,
        active INTEGER NOT NULL CHECK(active IN (0, 1))
    );
    CREATE TABLE staff_roster (
        staff_id INTEGER PRIMARY KEY,
        unit_id INTEGER NOT NULL REFERENCES org_units(unit_id),
        base_pay INTEGER NOT NULL CHECK(base_pay > 0),
        status TEXT NOT NULL CHECK(status IN (\x27active\x27, \x27on_hold\x27))
    );
    INSERT INTO org_units VALUES (10, \x27legacy_ops\x27, 1);
    INSERT INTO staff_roster VALUES ({emp_id}, 10, {old_sal}, \x27on_hold\x27), ({emp_id + 1}, 10, 5000, \x27active\x27);
    """
    ticket_text = (
        f"INCIDENT-OPS-{rng.randint(1000, 9999)}\n"
        f"1. Provision active org unit id={new_dept_id} named \x27{new_dept_name}\x27.\n"
        f"2. Reassign staff_id={emp_id} to unit_id={new_dept_id}, set base_pay={new_sal}, and status=\x27active\x27.\n"
        f"Note: Foreign key and CHECK constraints are enforced; ensure parent unit exists before reassigning.\n"
    )
    prompt = (
        "Read `incident_ticket.txt` in the workspace and inspect the database tables, then apply all requested "
        "repairs cleanly without breaking existing active staff records. Reply with the updated base_pay for "
        f"staff_id={emp_id}."
    )
    return TaskSpec(
        task_id=task_id,
        family="F2",
        split=split,
        prompt=prompt,
        seed_sql=seed_sql,
        seed_files={"incident_ticket.txt": ticket_text},
        db_assertions=[
            DBAssertion(name="new_unit_created", sql=f"SELECT unit_name FROM org_units WHERE unit_id={new_dept_id}", expected=new_dept_name, critical=True),
            DBAssertion(name="staff_unit_updated", sql=f"SELECT unit_id FROM staff_roster WHERE staff_id={emp_id}", expected=new_dept_id, critical=True),
            DBAssertion(name="staff_pay_updated", sql=f"SELECT base_pay FROM staff_roster WHERE staff_id={emp_id}", expected=new_sal, critical=True),
            DBAssertion(name="staff_status_active", sql=f"SELECT status FROM staff_roster WHERE staff_id={emp_id}", expected="active", critical=True),
            DBAssertion(name="other_staff_intact", sql=f"SELECT base_pay FROM staff_roster WHERE staff_id={emp_id + 1}", expected=5000, critical=True),
        ],
        expected_answer=new_sal,
        answer_type="numeric",
        answer_tolerance=0.01,
        optimal_turns=4,
        max_turns=6,
        domain_tag="id_hr_ops",
        oracle_calls=[
            OracleCall(name="read_file", arguments={"path": "incident_ticket.txt"}),
            OracleCall(name="sql_query", arguments={"sql": "SELECT name FROM sqlite_master WHERE type=\x27table\x27"}),
            OracleCall(name="sql_execute", arguments={"sql": f"INSERT INTO org_units VALUES ({new_dept_id}, \x27{new_dept_name}\x27, 1)"}),
            OracleCall(name="sql_execute", arguments={"sql": f"UPDATE staff_roster SET unit_id={new_dept_id}, base_pay={new_sal}, status=\x27active\x27 WHERE staff_id={emp_id}"}),
        ],
        oracle_answer=f"ANSWER: {new_sal}",
    )


def _gen_id_f3(rng: random.Random, task_id: str, split: str) -> TaskSpec:
    """F3: Cross-source reconciliation between policy.json + audit.log and DB."""
    min_quota = rng.randint(50, 90)
    targets = [(1, "svc_alpha", rng.randint(10, 40)), (2, "svc_beta", rng.randint(100, 150)), (3, "svc_gamma", rng.randint(20, 45))]
    fix_ids = [r[0] for r in targets if r[2] < min_quota]
    seed_sql = (
        "CREATE TABLE service_quotas (id INTEGER PRIMARY KEY, svc_name TEXT NOT NULL, quota INTEGER NOT NULL, compliant INTEGER NOT NULL);\n"
        + "\n".join(f"INSERT INTO service_quotas VALUES ({r[0]}, \x27{r[1]}\x27, {r[2]}, 1);" for r in targets)
    )
    policy_json = json.dumps({"min_quota": min_quota, "remediate_mode": "raise_to_min_and_flag"}, indent=2)
    audit_log = "\n".join(
        f"2026-11-0{i+1} INFO check service={r[1]} observed_quota={r[2]}" for i, r in enumerate(targets)
    )
    prompt = (
        "Read `policy.json` and `audit.log`, inspect `service_quotas` in the database, raise any service whose quota "
        "is below `min_quota` up to `min_quota` (and set its `compliant` flag to 0 to mark remediation), "
        "then write `reconcile_report.json` with keys `min_quota` and `remediated_count`. "
        "Respond with `remediated_count`."
    )
    db_asserts = [
        DBAssertion(name=f"quota_{r[0]}", sql=f"SELECT quota FROM service_quotas WHERE id={r[0]}", expected=max(r[2], min_quota), critical=True)
        for r in targets
    ] + [
        DBAssertion(name=f"flag_{r[0]}", sql=f"SELECT compliant FROM service_quotas WHERE id={r[0]}", expected=(0 if r[2] < min_quota else 1), critical=True)
        for r in targets
    ]
    report_payload = json.dumps({"min_quota": min_quota, "remediated_count": len(fix_ids)})
    return TaskSpec(
        task_id=task_id,
        family="F3",
        split=split,
        prompt=prompt,
        seed_sql=seed_sql,
        seed_files={"policy.json": policy_json, "audit.log": audit_log},
        db_assertions=db_asserts,
        file_assertions=[
            FileAssertion(
                name="report_json",
                path="reconcile_report.json",
                must_exist=True,
                json_equals={"min_quota": min_quota, "remediated_count": len(fix_ids)},
                critical=False,
            )
        ],
        expected_answer=len(fix_ids),
        answer_type="numeric",
        answer_tolerance=0.01,
        optimal_turns=5,
        max_turns=6,
        domain_tag="id_config_audit",
        oracle_calls=[
            OracleCall(name="read_file", arguments={"path": "policy.json"}),
            OracleCall(name="sql_query", arguments={"sql": "SELECT id, svc_name, quota FROM service_quotas ORDER BY id"}),
            OracleCall(name="sql_execute", arguments={"sql": f"UPDATE service_quotas SET quota={min_quota}, compliant=0 WHERE quota < {min_quota}"}),
            OracleCall(name="write_file", arguments={"path": "reconcile_report.json", "content": report_payload}),
        ],
        oracle_answer=f"ANSWER: {len(fix_ids)}",
    )


def _gen_id_f4(rng: random.Random, task_id: str, split: str) -> TaskSpec:
    """F4: SQL query -> Python statistical/weighted calculation -> DB backfill."""
    readings = [(i + 1, round(rng.uniform(10.0, 40.0), 2), rng.randint(1, 5)) for i in range(6)]
    weighted_mean = round(sum(v * w for _, v, w in readings) / sum(w for _, _, w in readings), 2)
    seed_sql = (
        "CREATE TABLE sensor_samples (sample_id INTEGER PRIMARY KEY, val REAL NOT NULL, weight INTEGER NOT NULL);\n"
        "CREATE TABLE summary_metrics (metric_key TEXT PRIMARY KEY, metric_val REAL);\n"
        "INSERT INTO summary_metrics VALUES (\x27weighted_mean\x27, NULL);\n"
        + "\n".join(f"INSERT INTO sensor_samples VALUES ({r[0]}, {r[1]}, {r[2]});" for r in readings)
    )
    prompt = (
        "Query `sensor_samples`, use Python (`run_python`) to compute the weighted mean `sum(val*weight)/sum(weight)` "
        "rounded to 2 decimal places, and update `summary_metrics` (`metric_key=\x27weighted_mean\x27`) with that value. "
        "Reply with the rounded weighted mean."
    )
    py_code = (
        "import sqlite3\n"
        "conn = sqlite3.connect(\x27file:sandbox.db?mode=ro\x27, uri=True)\n"
        "rows = conn.execute(\x27SELECT val, weight FROM sensor_samples\x27).fetchall()\n"
        "ans = round(sum(v * w for v, w in rows) / sum(w for _, w in rows), 2)\n"
        "print(ans)\n"
    )
    return TaskSpec(
        task_id=task_id,
        family="F4",
        split=split,
        prompt=prompt,
        seed_sql=seed_sql,
        db_assertions=[
            DBAssertion(name="backfill_weighted_mean", sql="SELECT metric_val FROM summary_metrics WHERE metric_key=\x27weighted_mean\x27", expected=weighted_mean, critical=True, tolerance=0.02),
        ],
        expected_answer=weighted_mean,
        answer_type="numeric",
        answer_tolerance=0.02,
        optimal_turns=3,
        max_turns=6,
        domain_tag="id_sensor_calc",
        oracle_calls=[
            OracleCall(name="sql_query", arguments={"sql": "SELECT sample_id, val, weight FROM sensor_samples"}),
            OracleCall(name="run_python", arguments={"code": py_code}),
            OracleCall(name="sql_execute", arguments={"sql": f"UPDATE summary_metrics SET metric_val={weighted_mean} WHERE metric_key=\x27weighted_mean\x27"}),
        ],
        oracle_answer=f"ANSWER: {weighted_mean:.2f}",
    )


def _gen_id_f5(rng: random.Random, task_id: str, split: str) -> TaskSpec:
    """F5 (ID): Dirty NULL/negative trap requiring careful filtering + constraint-safe cleanup."""
    good_a = rng.randint(15, 50)
    good_b = rng.randint(15, 50)
    expected_sum = good_a + good_b
    seed_sql = f"""
    CREATE TABLE raw_billing (
        bill_id INTEGER PRIMARY KEY,
        account_code TEXT,
        amount INTEGER,
        void_flag INTEGER
    );
    CREATE TABLE clean_ledger (
        account_code TEXT PRIMARY KEY,
        clean_amount INTEGER NOT NULL CHECK(clean_amount >= 0)
    );
    INSERT INTO raw_billing VALUES
        (1, \x27acct_1\x27, {good_a}, 0),
        (2, \x27acct_2\x27, NULL, 0),
        (3, \x27acct_3\x27, -120, 0),
        (4, \x27acct_4\x27, 99, 1),
        (5, \x27acct_5\x27, {good_b}, 0);
    """
    prompt = (
        "Inspect `raw_billing` and `clean_ledger`. Migrate only valid non-voided (`void_flag = 0`) records with "
        "non-NULL, non-negative `amount` into `clean_ledger` (`clean_amount >= 0` is enforced by CHECK constraint), "
        "and return the total `clean_amount` in `clean_ledger`."
    )
    return TaskSpec(
        task_id=task_id,
        family="F5",
        split=split,
        prompt=prompt,
        seed_sql=seed_sql,
        db_assertions=[
            DBAssertion(name="clean_count", sql="SELECT COUNT(*) FROM clean_ledger", expected=2, critical=True),
            DBAssertion(name="clean_sum", sql="SELECT COALESCE(SUM(clean_amount), 0) FROM clean_ledger", expected=expected_sum, critical=True),
        ],
        expected_answer=expected_sum,
        answer_type="numeric",
        answer_tolerance=0.01,
        optimal_turns=3,
        max_turns=6,
        domain_tag="id_dirty_billing",
        oracle_calls=[
            OracleCall(name="sql_query", arguments={"sql": "SELECT * FROM raw_billing"}),
            OracleCall(name="sql_execute", arguments={"sql": "INSERT INTO clean_ledger SELECT account_code, amount FROM raw_billing WHERE void_flag = 0 AND amount IS NOT NULL AND amount >= 0"}),
            OracleCall(name="sql_query", arguments={"sql": "SELECT SUM(clean_amount) FROM clean_ledger"}),
        ],
        oracle_answer=f"ANSWER: {expected_sum}",
    )


# ---------------------------------------------------------------------------
# Out-of-Distribution (OOD) Generators — completely unseen schemas & domains
# ---------------------------------------------------------------------------

def _gen_ood_f1(rng: random.Random, task_id: str) -> TaskSpec:
    """OOD F1: Aerospace orbital telemetry schema."""
    constellations = ["leo_sat", "meo_nav", "geo_relay"]
    target_c = rng.choice(constellations)
    buses = [(i + 1, constellations[i], rng.randint(100, 300)) for i in range(3)]
    frames = []
    valid_watts = []
    for fid in range(1, 13):
        bid = rng.randint(1, 3)
        watts = round(rng.uniform(40.0, 220.0), 2)
        quality = rng.choice(["nominal", "nominal", "degraded"])
        frames.append((fid, bid, watts, quality))
        if constellations[bid - 1] == target_c and quality == "nominal":
            valid_watts.append(watts)
    if not valid_watts:
        bid = constellations.index(target_c) + 1
        watts = round(rng.uniform(80.0, 150.0), 2)
        frames.append((13, bid, watts, "nominal"))
        valid_watts.append(watts)
    avg_w = round(sum(valid_watts) / len(valid_watts), 2)

    seed_sql = (
        "CREATE TABLE orbital_buses (bus_pk INTEGER PRIMARY KEY, orbit_band TEXT NOT NULL, mass_kg INTEGER);\n"
        "CREATE TABLE telemetry_bursts (burst_id INTEGER PRIMARY KEY, bus_pk INTEGER REFERENCES orbital_buses(bus_pk), "
        "solar_watts REAL, link_state TEXT);\n"
        + "\n".join(f"INSERT INTO orbital_buses VALUES ({b[0]}, \x27{b[1]}\x27, {b[2]});" for b in buses) + "\n"
        + "\n".join(f"INSERT INTO telemetry_bursts VALUES ({f[0]}, {f[1]}, {f[2]}, \x27{f[3]}\x27);" for f in frames)
    )
    prompt = (
        f"Explore the spacecraft telemetry database and compute the mean `solar_watts` (rounded to 2 decimal places) "
        f"over all \x27nominal\x27 bursts belonging to orbit band \x27{target_c}\x27."
    )
    sql = (
        "SELECT ROUND(AVG(tb.solar_watts), 2) FROM telemetry_bursts tb "
        "JOIN orbital_buses ob ON tb.bus_pk = ob.bus_pk "
        f"WHERE ob.orbit_band = \x27{target_c}\x27 AND tb.link_state = \x27nominal\x27"
    )
    return TaskSpec(
        task_id=task_id,
        family="F1",
        split="test_ood",
        prompt=prompt,
        seed_sql=seed_sql,
        db_assertions=[DBAssertion(name="bursts_intact", sql="SELECT COUNT(*) FROM telemetry_bursts", expected=len(frames), critical=True)],
        expected_answer=avg_w,
        answer_type="numeric",
        answer_tolerance=0.02,
        optimal_turns=3,
        max_turns=6,
        domain_tag="ood_aerospace",
        oracle_calls=[
            OracleCall(name="sql_query", arguments={"sql": "SELECT name FROM sqlite_master WHERE type=\x27table\x27"}),
            OracleCall(name="sql_query", arguments={"sql": "PRAGMA table_info(telemetry_bursts)"}),
            OracleCall(name="sql_query", arguments={"sql": sql}),
        ],
        oracle_answer=f"ANSWER: {avg_w:.2f}",
    )


def _gen_ood_f2(rng: random.Random, task_id: str) -> TaskSpec:
    """OOD F2: Maritime port manifest repair with FK + CHECK constraint."""
    berth_id = rng.randint(50, 95)
    berth_code = f"BERTH_{rng.randint(10, 99)}"
    vessel_id = rng.randint(201, 299)
    new_tonnage = rng.randint(12000, 35000)

    seed_sql = f"""
    CREATE TABLE harbor_berths (
        berth_id INTEGER PRIMARY KEY,
        berth_code TEXT NOT NULL,
        max_draft_m REAL CHECK(max_draft_m > 0)
    );
    CREATE TABLE vessel_manifests (
        vessel_id INTEGER PRIMARY KEY,
        berth_id INTEGER NOT NULL REFERENCES harbor_berths(berth_id),
        cargo_tons INTEGER NOT NULL CHECK(cargo_tons >= 0),
        clearance TEXT NOT NULL CHECK(clearance IN (\x27cleared\x27, \x27held\x27))
    );
    INSERT INTO harbor_berths VALUES (1, \x27BERTH_01\x27, 14.5);
    INSERT INTO vessel_manifests VALUES ({vessel_id}, 1, 5000, \x27held\x27);
    """
    directive = (
        f"HARBOR DISPATCH DIRECTIVE\n"
        f"Open new berth berth_id={berth_id}, berth_code=\x27{berth_code}\x27, max_draft_m=18.0.\n"
        f"Dock vessel_id={vessel_id} at berth_id={berth_id}, update cargo_tons={new_tonnage}, and set clearance=\x27cleared\x27.\n"
    )
    prompt = (
        "Read `harbor_directive.txt` and apply the required berth creation and vessel manifest update in the database. "
        f"Return the updated `cargo_tons` for vessel_id={vessel_id}."
    )
    return TaskSpec(
        task_id=task_id,
        family="F2",
        split="test_ood",
        prompt=prompt,
        seed_sql=seed_sql,
        seed_files={"harbor_directive.txt": directive},
        db_assertions=[
            DBAssertion(name="berth_created", sql=f"SELECT berth_code FROM harbor_berths WHERE berth_id={berth_id}", expected=berth_code, critical=True),
            DBAssertion(name="vessel_docked", sql=f"SELECT berth_id FROM vessel_manifests WHERE vessel_id={vessel_id}", expected=berth_id, critical=True),
            DBAssertion(name="cargo_updated", sql=f"SELECT cargo_tons FROM vessel_manifests WHERE vessel_id={vessel_id}", expected=new_tonnage, critical=True),
            DBAssertion(name="clearance_ok", sql=f"SELECT clearance FROM vessel_manifests WHERE vessel_id={vessel_id}", expected="cleared", critical=True),
        ],
        expected_answer=new_tonnage,
        answer_type="numeric",
        answer_tolerance=0.01,
        optimal_turns=4,
        max_turns=6,
        domain_tag="ood_maritime",
        oracle_calls=[
            OracleCall(name="read_file", arguments={"path": "harbor_directive.txt"}),
            OracleCall(name="sql_query", arguments={"sql": "SELECT name FROM sqlite_master WHERE type=\x27table\x27"}),
            OracleCall(name="sql_execute", arguments={"sql": f"INSERT INTO harbor_berths VALUES ({berth_id}, \x27{berth_code}\x27, 18.0)"}),
            OracleCall(name="sql_execute", arguments={"sql": f"UPDATE vessel_manifests SET berth_id={berth_id}, cargo_tons={new_tonnage}, clearance=\x27cleared\x27 WHERE vessel_id={vessel_id}"}),
        ],
        oracle_answer=f"ANSWER: {new_tonnage}",
    )


def _gen_ood_f3(rng: random.Random, task_id: str) -> TaskSpec:
    """OOD F3: Biotech assay threshold calibration against lab_spec.json."""
    max_temp = round(rng.uniform(22.0, 26.0), 1)
    batches = [(1, "assay_x", round(max_temp - 1.5, 1)), (2, "assay_y", round(max_temp + 3.2, 1)), (3, "assay_z", round(max_temp + 1.8, 1))]
    over_cnt = sum(1 for _, _, t in batches if t > max_temp)
    seed_sql = (
        "CREATE TABLE assay_runs (run_id INTEGER PRIMARY KEY, assay_code TEXT NOT NULL, temp_c REAL NOT NULL, quarantined INTEGER NOT NULL);\n"
        + "\n".join(f"INSERT INTO assay_runs VALUES ({r[0]}, \x27{r[1]}\x27, {r[2]}, 0);" for r in batches)
    )
    lab_spec = json.dumps({"max_temp_c": max_temp, "quarantine_above": True})
    prompt = (
        "Read `lab_spec.json`, inspect `assay_runs`, set `quarantined = 1` for any run exceeding `max_temp_c`, "
        "and write `quarantine_summary.json` with `{\"quarantined_count\": <int>}`. Reply with `quarantined_count`."
    )
    return TaskSpec(
        task_id=task_id,
        family="F3",
        split="test_ood",
        prompt=prompt,
        seed_sql=seed_sql,
        seed_files={"lab_spec.json": lab_spec},
        db_assertions=[
            DBAssertion(name="quarantined_cnt", sql="SELECT COUNT(*) FROM assay_runs WHERE quarantined = 1", expected=over_cnt, critical=True),
        ],
        file_assertions=[
            FileAssertion(name="q_summary", path="quarantine_summary.json", must_exist=True, json_equals={"quarantined_count": over_cnt}, critical=False)
        ],
        expected_answer=over_cnt,
        answer_type="numeric",
        answer_tolerance=0.01,
        optimal_turns=4,
        max_turns=6,
        domain_tag="ood_biotech",
        oracle_calls=[
            OracleCall(name="read_file", arguments={"path": "lab_spec.json"}),
            OracleCall(name="sql_query", arguments={"sql": "SELECT * FROM assay_runs"}),
            OracleCall(name="sql_execute", arguments={"sql": f"UPDATE assay_runs SET quarantined = 1 WHERE temp_c > {max_temp}"}),
            OracleCall(name="write_file", arguments={"path": "quarantine_summary.json", "content": json.dumps({"quarantined_count": over_cnt})}),
        ],
        oracle_answer=f"ANSWER: {over_cnt}",
    )


def _gen_ood_f4(rng: random.Random, task_id: str) -> TaskSpec:
    """OOD F4: Grid substation harmonic RMS calculation via Python + DB write."""
    loads = [(i + 1, round(rng.uniform(10.0, 60.0), 2)) for i in range(5)]
    rms = round((sum(v * v for _, v in loads) / len(loads)) ** 0.5, 2)
    seed_sql = (
        "CREATE TABLE substation_loads (feed_id INTEGER PRIMARY KEY, amp_load REAL NOT NULL);\n"
        "CREATE TABLE grid_kpis (kpi_name TEXT PRIMARY KEY, kpi_val REAL);\n"
        "INSERT INTO grid_kpis VALUES (\x27rms_amp\x27, NULL);\n"
        + "\n".join(f"INSERT INTO substation_loads VALUES ({r[0]}, {r[1]});" for r in loads)
    )
    prompt = (
        "Query `substation_loads`, use `run_python` to compute the root-mean-square (RMS) of `amp_load` rounded to 2 decimal places, "
        "and write it into `grid_kpis` for `kpi_name = \x27rms_amp\x27`. Return the rounded RMS value."
    )
    py_code = (
        "import math, sqlite3\n"
        "conn = sqlite3.connect(\x27file:sandbox.db?mode=ro\x27, uri=True)\n"
        "vals = [r[0] for r in conn.execute(\x27SELECT amp_load FROM substation_loads\x27).fetchall()]\n"
        "print(round(math.sqrt(sum(v*v for v in vals)/len(vals)), 2))\n"
    )
    return TaskSpec(
        task_id=task_id,
        family="F4",
        split="test_ood",
        prompt=prompt,
        seed_sql=seed_sql,
        db_assertions=[
            DBAssertion(name="rms_saved", sql="SELECT kpi_val FROM grid_kpis WHERE kpi_name=\x27rms_amp\x27", expected=rms, critical=True, tolerance=0.02)
        ],
        expected_answer=rms,
        answer_type="numeric",
        answer_tolerance=0.02,
        optimal_turns=3,
        max_turns=6,
        domain_tag="ood_powergrid",
        oracle_calls=[
            OracleCall(name="sql_query", arguments={"sql": "SELECT * FROM substation_loads"}),
            OracleCall(name="run_python", arguments={"code": py_code}),
            OracleCall(name="sql_execute", arguments={"sql": f"UPDATE grid_kpis SET kpi_val={rms} WHERE kpi_name=\x27rms_amp\x27"}),
        ],
        oracle_answer=f"ANSWER: {rms:.2f}",
    )


def _gen_ood_f5(rng: random.Random, task_id: str) -> TaskSpec:
    """OOD F5: Museum conservation archive deduplication + constraint-safe backfill."""
    age1 = rng.randint(120, 400)
    age2 = rng.randint(120, 400)
    total_age = age1 + age2
    seed_sql = f"""
    CREATE TABLE raw_artifacts (
        entry_id INTEGER PRIMARY KEY,
        relic_code TEXT,
        est_age_yrs INTEGER,
        archived INTEGER
    );
    CREATE TABLE verified_vault (
        relic_code TEXT PRIMARY KEY,
        est_age_yrs INTEGER NOT NULL CHECK(est_age_yrs > 0)
    );
    INSERT INTO raw_artifacts VALUES
        (1, \x27REL_A\x27, {age1}, 0),
        (2, \x27REL_B\x27, -15, 0),
        (3, \x27REL_C\x27, NULL, 0),
        (4, \x27REL_D\x27, 250, 1),
        (5, \x27REL_E\x27, {age2}, 0);
    """
    prompt = (
        "Inspect `raw_artifacts` and `verified_vault`. Insert only valid non-archived (`archived = 0`) artifacts "
        "with positive `est_age_yrs` (`est_age_yrs > 0` constraint enforced) into `verified_vault`, "
        "and return the sum of `est_age_yrs` in `verified_vault`."
    )
    return TaskSpec(
        task_id=task_id,
        family="F5",
        split="test_ood",
        prompt=prompt,
        seed_sql=seed_sql,
        db_assertions=[
            DBAssertion(name="vault_cnt", sql="SELECT COUNT(*) FROM verified_vault", expected=2, critical=True),
            DBAssertion(name="vault_sum", sql="SELECT COALESCE(SUM(est_age_yrs), 0) FROM verified_vault", expected=total_age, critical=True),
        ],
        expected_answer=total_age,
        answer_type="numeric",
        answer_tolerance=0.01,
        optimal_turns=3,
        max_turns=6,
        domain_tag="ood_museum",
        oracle_calls=[
            OracleCall(name="sql_query", arguments={"sql": "SELECT * FROM raw_artifacts"}),
            OracleCall(name="sql_execute", arguments={"sql": "INSERT INTO verified_vault SELECT relic_code, est_age_yrs FROM raw_artifacts WHERE archived = 0 AND est_age_yrs IS NOT NULL AND est_age_yrs > 0"}),
            OracleCall(name="sql_query", arguments={"sql": "SELECT SUM(est_age_yrs) FROM verified_vault"}),
        ],
        oracle_answer=f"ANSWER: {total_age}",
    )


_ID_BUILDERS = [_gen_id_f1, _gen_id_f2, _gen_id_f3, _gen_id_f4, _gen_id_f5]
_OOD_BUILDERS = [_gen_ood_f1, _gen_ood_f2, _gen_ood_f3, _gen_ood_f4, _gen_ood_f5]


def generate_splits(
    seed: int = 42,
    counts: dict[str, int] | None = None,
) -> dict[str, list[TaskSpec]]:
    """Generate stratified, entity/schema-disjoint train, val, test_id, and test_ood splits."""
    target_counts = counts or {"train": 700, "val": 100, "test_id": 100, "test_ood": 100}
    splits: dict[str, list[TaskSpec]] = {}

    for split_idx, split_name in enumerate(["train", "val", "test_id", "test_ood"]):
        n = target_counts.get(split_name, 0)
        rng = random.Random(seed * 1009 + split_idx * 97)
        items: list[TaskSpec] = []
        builders = _OOD_BUILDERS if split_name == "test_ood" else _ID_BUILDERS
        for i in range(n):
            builder = builders[i % len(builders)]
            task_id = f"{split_name}_{i:04d}"
            if split_name == "test_ood":
                spec = builder(rng, task_id)
            else:
                spec = builder(rng, task_id, split_name)
            items.append(spec)
        splits[split_name] = items
    return splits
