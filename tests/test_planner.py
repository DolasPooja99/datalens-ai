"""Tests for planner.py — _extract_json and related helpers."""

import pytest
import json

from planner import _extract_json


# ── _extract_json: array mode ─────────────────────────────────────────────────

def test_extract_json_plain_array():
    text = '[{"step": 1, "tool": "query_db"}]'
    result = _extract_json(text, kind="array")
    assert result == [{"step": 1, "tool": "query_db"}]


def test_extract_json_with_prose_before():
    text = 'Here is the plan:\n[{"step": 1, "tool": "profile_data"}]'
    result = _extract_json(text, kind="array")
    assert result[0]["tool"] == "profile_data"


def test_extract_json_with_markdown_fences():
    text = "```json\n[{\"step\": 1, \"tool\": \"run_ml\"}]\n```"
    result = _extract_json(text, kind="array")
    assert result[0]["tool"] == "run_ml"


def test_extract_json_with_backtick_fences():
    text = "```\n[{\"step\": 2, \"tool\": \"clean_data\"}]\n```"
    result = _extract_json(text, kind="array")
    assert result[0]["step"] == 2


def test_extract_json_multi_step_array():
    data = [
        {"step": 1, "tool": "profile_data", "args": {"table": "orders"}, "reason": "x"},
        {"step": 2, "tool": "run_ml", "args": {"table": "orders"}, "reason": "y"},
    ]
    text = json.dumps(data)
    result = _extract_json(text, kind="array")
    assert len(result) == 2
    assert result[1]["tool"] == "run_ml"


def test_extract_json_array_no_array_raises():
    with pytest.raises(ValueError, match="No JSON array"):
        _extract_json("There is no JSON here at all.", kind="array")


def test_extract_json_array_bad_json_raises():
    with pytest.raises((ValueError, json.JSONDecodeError)):
        _extract_json("[{broken json", kind="array")


# ── _extract_json: object mode ────────────────────────────────────────────────

def test_extract_json_plain_object():
    text = '{"action": "continue", "reason": "all good"}'
    result = _extract_json(text, kind="object")
    assert result["action"] == "continue"


def test_extract_json_object_with_prose():
    text = "Reflection complete.\n{\"action\": \"skip\", \"reason\": \"step unnecessary\"}"
    result = _extract_json(text, kind="object")
    assert result["action"] == "skip"


def test_extract_json_object_with_markdown_fences():
    text = "```json\n{\"action\": \"retry\", \"reason\": \"wrong col\"}\n```"
    result = _extract_json(text, kind="object")
    assert result["action"] == "retry"


def test_extract_json_object_no_object_raises():
    with pytest.raises(ValueError, match="No JSON object"):
        _extract_json("No object here.", kind="object")


def test_extract_json_object_complex():
    data = {
        "action": "replan",
        "reason": "target is continuous",
        "retry_args": None,
        "updated_remaining": [{"step": 3, "tool": "export_report"}],
    }
    text = json.dumps(data)
    result = _extract_json(text, kind="object")
    assert result["action"] == "replan"
    assert len(result["updated_remaining"]) == 1


# ── Edge cases ────────────────────────────────────────────────────────────────

def test_extract_json_strips_whitespace():
    text = "   \n  [1, 2, 3]  \n  "
    result = _extract_json(text, kind="array")
    assert result == [1, 2, 3]


def test_extract_json_nested_objects_in_array():
    text = '[{"step": 1, "args": {"table": "orders", "nested": {"key": "val"}}}]'
    result = _extract_json(text, kind="array")
    assert result[0]["args"]["nested"]["key"] == "val"


def test_extract_json_text_after_array_ignored():
    # Function finds first '[' and last ']', so trailing text outside brackets is ignored
    text = 'preamble [1, 2, 3] end'
    result = _extract_json(text, kind="array")
    assert result == [1, 2, 3]
