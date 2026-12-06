import json
from toolforge.eval.sandbox_eval import evaluate_sandbox, parse_hermes_tool_calls
from toolforge.tasks.build_dataset import export_jsonl
from toolforge.tasks.generators import generate_splits


def test_parse_hermes_tool_calls_extracts_calls():
    text = "<think>check tables</think>\n<tool_call>\n{\"name\": \"sql_query\", \"arguments\": {\"sql\": \"SELECT 1\"}}\n</tool_call>"
    calls, malformed = parse_hermes_tool_calls(text)
    assert malformed == 0
    assert len(calls) == 1
    assert calls[0][0] == "sql_query"

    bad = "<tool_call>{not valid json}</tool_call>"
    calls2, malformed2 = parse_hermes_tool_calls(bad)
    assert calls2 == []
    assert malformed2 == 1


def test_evaluate_sandbox_aggregates_metrics(tmp_path):
    splits = generate_splits(seed=42, counts={"train": 0, "val": 0, "test_id": 2, "test_ood": 0})
    ds_path = tmp_path / "test_id.jsonl"
    export_jsonl(splits["test_id"], str(ds_path))

    spec0 = splits["test_id"][0]
    turn_idx = {"i": 0}

    def fake_generate_batch(prompts):
        outs = []
        i = turn_idx["i"]
        turn_idx["i"] += 1
        for b_idx, _ in enumerate(prompts):
            if b_idx == 0 and i < len(spec0.oracle_calls):
                c = spec0.oracle_calls[i]
                payload = json.dumps({"name": c.name, "arguments": c.arguments})
                outs.append(f"<tool_call>{payload}</tool_call>")
            elif b_idx == 0:
                outs.append(spec0.oracle_answer)
            else:
                outs.append("ANSWER: -99999")
        return outs

    out_json = tmp_path / "metrics.json"
    summary = evaluate_sandbox(
        model_path=None,
        dataset_path=str(ds_path),
        out_path=str(out_json),
        generate_batch_fn=fake_generate_batch,
    )
    assert summary["total"] == 2
    assert summary["passed"] == 1
    assert summary["pass_rate"] == 0.5
    assert "by_family" in summary
    assert out_json.exists()


def test_parse_bfcl_score_csvs(tmp_path):
    from toolforge.eval.bfcl_eval_runner import parse_bfcl_score_csvs
    (tmp_path / "data_overall.csv").write_text("Rank,Model,Overall Acc\n1,Qwen3,62.5%\n")
    (tmp_path / "data_multi_turn.csv").write_text("Model,Multi Turn Base\nQwen3,35.0%\n")
    parsed = parse_bfcl_score_csvs(str(tmp_path))
    assert parsed["data_overall.csv"][0]["Overall Acc"] == "62.5%"
    assert parsed["data_multi_turn.csv"][0]["Multi Turn Base"] == "35.0%"


def test_build_sft_masked_example_masks_non_assistant_tokens():
    from toolforge.sft.train_sft import build_sft_masked_example

    class FakeOffsetTokenizer:
        def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
            parts = []
            for m in messages:
                role = m["role"]
                parts.append(f"<|im_start|>{role}\n{m['content']}<|im_end|>\n")
            return "".join(parts)

        def __call__(self, text, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=6144):
            # 1 char = 1 token for deterministic boundary testing
            ids = [ord(c) for c in text[:max_length]]
            offsets = [(i, i + 1) for i in range(len(ids))]
            return {"input_ids": ids, "attention_mask": [1] * len(ids), "offset_mapping": offsets}

    tok = FakeOffsetTokenizer()
    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USR"},
        {"role": "assistant", "content": "CALL1"},
        {"role": "tool", "name": "sql_query", "content": "OBS1"},
        {"role": "assistant", "content": "ANS1"},
    ]
    ex = build_sft_masked_example(msgs, [], tok)
    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["attention_mask"])

    rendered = tok.apply_chat_template(msgs)
    unmasked = "".join(chr(t) for t, lbl in zip(ex["input_ids"], ex["labels"]) if lbl != -100)
    assert "SYS" not in unmasked
    assert "USR" not in unmasked
    assert "OBS1" not in unmasked
    assert "CALL1" in unmasked
    assert "ANS1" in unmasked
    assert rendered.count("<|im_start|>assistant") == 2


def test_build_summary_markdown(tmp_path):
    from toolforge.eval.analyze_results import build_summary_markdown
    r = tmp_path / "stage0_base"
    r.mkdir()
    (r / "sandbox_test_id.json").write_text(json.dumps({
        "pass_rate": 0.4,
        "format_error_rate": 0.1,
        "avg_turns": 3.5,
        "error_recovery_rate": 0.25,
    }))
    (r / "sandbox_test_ood.json").write_text(json.dumps({
        "pass_rate": 0.2,
        "error_recovery_rate": None,
    }))
    md = build_summary_markdown(str(tmp_path))
    assert "stage0_base" in md
    assert "40.0%" in md
    assert "20.0%" in md


def test_parse_and_canonicalize_qwen35_xml_to_hermes():
    from toolforge.sft.collect_rft import canonicalize_assistant_reply, parse_teacher_tool_calls

    xml_reply = (
        "<think>Check schema first.</think>\n"
        "<tool_call>\n"
        "<function=sql_execute>\n"
        "<parameter=sql>\n"
        "UPDATE items SET cnt = 42 WHERE id = 1\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    calls, malformed = parse_teacher_tool_calls(xml_reply)
    assert malformed == 0
    assert calls == [("sql_execute", {"sql": "UPDATE items SET cnt = 42 WHERE id = 1"})]

    hermes = canonicalize_assistant_reply(xml_reply, calls)
    assert "<think>Check schema first.</think>" in hermes
    assert "<function=" not in hermes
    assert "\"name\": \"sql_execute\"" in hermes
    assert "\"sql\": \"UPDATE items SET cnt = 42 WHERE id = 1\"" in hermes


def test_build_sft_masked_example_forwards_enable_thinking_false():
    from toolforge.sft.train_sft import build_sft_masked_example

    seen_kwargs = []

    class TrackingTokenizer:
        def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
            seen_kwargs.append(kwargs)
            parts = []
            for m in messages:
                parts.append(f"<|im_start|>{m["role"]}\n{m["content"]}<|im_end|>\n")
            return "".join(parts)

        def __call__(self, text, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=6144):
            ids = [ord(c) for c in text[:max_length]]
            offsets = [(i, i + 1) for i in range(len(ids))]
            return {"input_ids": ids, "attention_mask": [1] * len(ids), "offset_mapping": offsets}

    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USR"},
        {"role": "assistant", "content": "ANS"},
    ]
    build_sft_masked_example(msgs, [], TrackingTokenizer())
    assert seen_kwargs and seen_kwargs[0].get("enable_thinking") is False


def test_extract_bfcl_scores_averages_evaluated_categories():
    from toolforge.eval.analyze_results import _extract_bfcl_scores

    bfcl_json = {
        "categories": ["simple_python", "multiple", "irrelevance", "multi_turn_base"],
        "scores": {
            "data_overall.csv": [{"Overall Acc": "10.23%", "Multi Turn Base": "39.50%"}],
            "data_non_live.csv": [{
                "Python Simple AST": "97.50%",
                "Multiple AST": "96.50%",
                "Irrelevance Detection": "80.83%",
            }],
            "data_multi_turn.csv": [{"Base": "39.50%", "Multi Turn Overall Acc": "9.88%"}],
        },
    }
    avg, mt = _extract_bfcl_scores(bfcl_json)
    assert mt == "39.50%"
    assert avg == "78.58%"


def test_teacher_system_prompt_keeps_canonical_prompt_neutral():
    from toolforge.sft.collect_rft import _build_teacher_system_prompt
    from toolforge.tasks.generators import GENERIC_SYSTEM_PROMPT

    teacher_sys = _build_teacher_system_prompt()
    assert teacher_sys.startswith(GENERIC_SYSTEM_PROMPT)
    assert "sqlite_master" in teacher_sys
    assert GENERIC_SYSTEM_PROMPT != teacher_sys
