"""Tests for skills/base.py, skills/registry.py, and all skill classes."""

import pytest

from skills.base import Skill
from skills.registry import SkillRegistry
from skills import registry as global_registry
from skills.query_skill import QuerySkill
from skills.chart_skill import ChartSkill
from skills.report_skill import ReportSkill
from skills.profile_skill import ProfileSkill
from skills.clean_skill import CleanSkill
from skills.outlier_skill import OutlierSkill
from skills.feature_skill import FeatureSkill
from skills.ml_skill import MLSkill


# ── Skill base class ──────────────────────────────────────────────────────────

def test_skill_to_claude_tool():
    s = QuerySkill()
    tool = s.to_claude_tool()
    assert tool["name"] == "query_db"
    assert "description" in tool
    assert "input_schema" in tool
    assert tool["input_schema"]["type"] == "object"


def test_skill_execute_raises_on_base():
    s = Skill()
    with pytest.raises(NotImplementedError):
        s.execute({}, "irrelevant")


def test_skill_has_required_attrs():
    for cls in [QuerySkill, ChartSkill, ReportSkill, ProfileSkill,
                CleanSkill, OutlierSkill, FeatureSkill, MLSkill]:
        inst = cls()
        assert inst.name, f"{cls.__name__} must set name"
        assert inst.description, f"{cls.__name__} must set description"
        assert isinstance(inst.input_schema, dict)


# ── SkillRegistry ─────────────────────────────────────────────────────────────

def test_registry_register_and_get():
    reg = SkillRegistry()
    reg.register(QuerySkill())
    assert reg.get("query_db") is not None


def test_registry_names():
    reg = SkillRegistry()
    reg.register(QuerySkill())
    reg.register(ProfileSkill())
    assert "query_db" in reg.names()
    assert "profile_data" in reg.names()


def test_registry_all():
    reg = SkillRegistry()
    reg.register(QuerySkill())
    reg.register(MLSkill())
    assert len(reg.all()) == 2


def test_registry_to_claude_tools():
    reg = SkillRegistry()
    reg.register(QuerySkill())
    reg.register(ChartSkill())
    tools = reg.to_claude_tools()
    assert len(tools) == 2
    names = [t["name"] for t in tools]
    assert "query_db" in names
    assert "create_chart" in names


def test_registry_to_claude_tools_format():
    reg = SkillRegistry()
    reg.register(MLSkill())
    tool = reg.to_claude_tools()[0]
    assert "name" in tool
    assert "description" in tool
    assert "input_schema" in tool


def test_registry_dispatch_unknown():
    reg = SkillRegistry()
    result = reg.dispatch("does_not_exist", {}, "anything")
    assert "error" in result
    assert "Unknown skill" in result["error"]


def test_registry_register_nameless_raises():
    reg = SkillRegistry()

    class NoName(Skill):
        name = ""

    with pytest.raises(ValueError):
        reg.register(NoName())


def test_registry_overwrite():
    reg = SkillRegistry()
    reg.register(QuerySkill())
    reg.register(QuerySkill())  # re-register same name should overwrite
    assert len(reg.all()) == 1


# ── Global registry (from skills/__init__.py) ─────────────────────────────────

def test_global_registry_has_all_skills():
    expected = {
        "query_db", "create_chart", "export_report",
        "profile_data", "clean_data", "detect_outliers",
        "select_features", "run_ml",
    }
    assert expected == set(global_registry.names())


def test_global_registry_tool_count():
    assert len(global_registry.all()) == 8


# ── Skill dispatch integration (uses the test DB) ────────────────────────────

def test_query_skill_dispatch(db_path):
    result = global_registry.dispatch(
        "query_db",
        {"sql": "SELECT COUNT(*) AS n FROM orders"},
        db_path,
    )
    assert result["success"] is True
    assert result["rows"][0]["n"] == 14


def test_profile_skill_dispatch(db_path):
    result = global_registry.dispatch(
        "profile_data",
        {"table": "orders"},
        db_path,
    )
    assert result.get("success") is True or "profiles" in result


def test_detect_outliers_skill_dispatch(db_path):
    result = global_registry.dispatch(
        "detect_outliers",
        {"table": "orders", "method": "iqr"},
        db_path,
    )
    assert "outlier_count" in result or result.get("success") is not False


def test_clean_data_skill_dispatch(db_path):
    result = global_registry.dispatch(
        "clean_data",
        {"table": "orders", "fill_numeric": "mean", "fill_categorical": "mode", "drop_duplicates": True},
        db_path,
    )
    assert result.get("success") is True


def test_select_features_skill_dispatch(db_path):
    result = global_registry.dispatch(
        "select_features",
        {"table": "orders", "target_col": "revenue"},
        db_path,
    )
    assert "recommended" in result or result.get("success") is not False


def test_run_ml_skill_dispatch(db_path):
    result = global_registry.dispatch(
        "run_ml",
        {
            "table": "orders",
            "target_col": "revenue",
            "feature_cols": ["quantity", "unit_price", "discount"],
            "model_type": "linear_regression",
        },
        db_path,
    )
    assert result.get("success") is True


def test_create_chart_skill_dispatch(db_path):
    rows = [{"category": "Electronics", "total": 100}, {"category": "Food", "total": 50}]
    result = global_registry.dispatch(
        "create_chart",
        {"rows": rows, "chart_type": "bar", "x_col": "category", "y_col": "total", "title": "Test"},
        db_path,
    )
    assert result.get("success") is True
    assert "fig_json" in result


def test_export_report_skill_dispatch(db_path):
    rows = [{"order_id": "ORD001", "revenue": 599.98}]
    result = global_registry.dispatch(
        "export_report",
        {
            "title": "Test Report",
            "question": "What is total revenue?",
            "summary": "Revenue is 599.98.",
            "sql": "SELECT order_id, revenue FROM orders LIMIT 1",
            "rows": rows,
        },
        db_path,
    )
    assert result.get("success") is True
    assert result.get("path") is not None


def test_dispatch_exception_returns_error_dict(db_path):
    result = global_registry.dispatch(
        "run_ml",
        {"table": "orders", "target_col": "order_id",
         "feature_cols": ["quantity"], "model_type": "linear_regression"},
        db_path,
    )
    # Should return error dict, not raise
    assert "error" in result or result.get("success") is False
