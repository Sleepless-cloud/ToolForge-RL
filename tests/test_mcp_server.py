"""Tests for ToolForge-RL Stdio MCP Local Data Worker server."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest import mock

from toolforge import mcp_server


def _make_db(path: Path) -> None:
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, category TEXT, price INTEGER)")
    conn.execute("INSERT INTO items VALUES (1, 'gpu', 100), (2, 'gpu', 200), (3, 'cpu', 50)")
    conn.commit()
    conn.close()


def test_mcp_initialize_and_tools_list():
    init_resp = mcp_server.handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
    )
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "toolforge-data-worker"

    # Notification returns None
    assert mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    list_resp = mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert names == {"delegate_data_analysis", "cow_inspect_workspace", "cow_sql_query"}


def test_mcp_cow_inspect_and_sql_query_keep_original_untouched(tmp_path):
    db_path = tmp_path / "shop.sqlite3"
    _make_db(db_path)
    csv_path = tmp_path / "orders.csv"
    csv_path.write_text("region,qty\neast,4\nwest,6\n", encoding="utf-8")
    before_hash = hashlib.sha256(db_path.read_bytes()).hexdigest()

    insp = mcp_server.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "cow_inspect_workspace", "arguments": {"source_paths": [str(db_path), str(csv_path)]}},
        }
    )
    assert insp is not None and not insp["result"]["isError"]
    payload = json.loads(insp["result"]["content"][0]["text"])
    assert payload["cow_isolated"] is True
    db_names = {d["db_name"] for d in payload["databases"]}
    assert "shop.sqlite3" in db_names and "csv_tables.db" in db_names

    q = mcp_server.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "cow_sql_query",
                "arguments": {"source_paths": [str(db_path)], "sql": "SELECT SUM(price) FROM items WHERE category='gpu'"},
            },
        }
    )
    assert q is not None and not q["result"]["isError"]
    q_payload = json.loads(q["result"]["content"][0]["text"])
    assert q_payload["ok"] is True and "300" in q_payload["output"]
    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before_hash


def test_mcp_delegate_data_analysis_multi_turn_with_mocked_worker(tmp_path):
    db_path = tmp_path / "shop.sqlite3"
    _make_db(db_path)

    fake_responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "sql_query", "arguments": '{"sql": "SELECT SUM(price) FROM items"}'},
                            }
                        ],
                    }
                }
            ]
        },
        {"choices": [{"message": {"role": "assistant", "content": "Total price across all 3 items is 350."}}]},
    ]

    with mock.patch.object(mcp_server, "_chat_completion", side_effect=fake_responses):
        resp = mcp_server.handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "delegate_data_analysis",
                    "arguments": {"source_paths": [str(db_path)], "question": "What is the total price?"},
                },
            }
        )
    assert resp is not None and not resp["result"]["isError"]
    out = json.loads(resp["result"]["content"][0]["text"])
    assert "350" in out["answer"]
    assert out["turns_used"] == 2
    assert out["tool_calls_count"] == 1
    assert out["cow_isolated"] is True


def test_mcp_stdio_subprocess_roundtrip(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text("k,v\na,10\nb,25\n", encoding="utf-8")

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "cow_sql_query",
                "arguments": {"source_paths": [str(csv_path)], "sql": "SELECT SUM(CAST(v AS INTEGER)) FROM metrics"},
            },
        },
    ]
    stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "toolforge.mcp_server"],
        input=stdin_payload,
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parents[1]),
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["id"] == 1
    result_obj = json.loads(lines[1]["result"]["content"][0]["text"])
    assert result_obj["ok"] is True and "35" in result_obj["output"]
