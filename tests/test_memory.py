"""Tests for memory.py"""

import pytest
import json
import tempfile
import os
from pathlib import Path
from unittest.mock import patch


def make_memory(tmp_path):
    """Return a Memory instance pointing at a temp file."""
    mem_file = tmp_path / "memory.json"
    import memory as mem_module
    with patch.object(mem_module, "MEMORY_PATH", mem_file):
        from importlib import reload
        import memory
        reload(memory)
        m = memory.Memory()
        m._path = mem_file  # ensure instance uses the temp path
        m._data = m._load()
    return m, mem_file


@pytest.fixture
def mem(tmp_path):
    mem_file = tmp_path / "memory.json"
    # Patch the module-level path and create a fresh Memory instance
    import importlib
    import memory as mem_module
    original_path = mem_module.MEMORY_PATH
    mem_module.MEMORY_PATH = mem_file
    m = mem_module.Memory()
    yield m
    mem_module.MEMORY_PATH = original_path


# ── Initialization ────────────────────────────────────────────────────────────

def test_memory_starts_empty(mem):
    assert mem._data["model_results"] == []
    assert mem._data["analyses"] == []
    assert mem._data["preferences"] == {}


def test_memory_loads_existing_file(tmp_path):
    import memory as mem_module
    mem_file = tmp_path / "memory.json"
    existing = {
        "model_results": [{"ts": "2024-01-01", "table": "t", "target": "y",
                           "model_type": "lr", "metrics": {}, "features": [], "db": "x"}],
        "analyses": [],
        "preferences": {"theme": "dark"},
    }
    mem_file.write_text(json.dumps(existing))
    original = mem_module.MEMORY_PATH
    mem_module.MEMORY_PATH = mem_file
    m = mem_module.Memory()
    mem_module.MEMORY_PATH = original
    assert len(m._data["model_results"]) == 1
    assert m._data["preferences"]["theme"] == "dark"


def test_memory_handles_corrupt_file(tmp_path):
    import memory as mem_module
    mem_file = tmp_path / "memory.json"
    mem_file.write_text("this is not json {{{{")
    original = mem_module.MEMORY_PATH
    mem_module.MEMORY_PATH = mem_file
    m = mem_module.Memory()
    mem_module.MEMORY_PATH = original
    assert m._data["model_results"] == []


# ── save_model_result ─────────────────────────────────────────────────────────

def test_save_model_result_basic(mem):
    mem.save_model_result(
        db_path="/data/test.db",
        table="orders",
        target="revenue",
        model_type="linear_regression",
        metrics={"r2": 0.85, "rmse": 12.3},
        features=["quantity", "unit_price"],
    )
    results = mem._data["model_results"]
    assert len(results) == 1
    assert results[0]["table"] == "orders"
    assert results[0]["target"] == "revenue"
    assert results[0]["metrics"]["r2"] == 0.85


def test_save_model_result_persisted_to_file(mem, tmp_path):
    mem.save_model_result(
        db_path="/data/test.db",
        table="sales",
        target="amount",
        model_type="random_forest_regressor",
        metrics={"r2": 0.9},
        features=["x"],
    )
    data = json.loads(mem._path.read_text())
    assert len(data["model_results"]) == 1
    assert data["model_results"][0]["table"] == "sales"


def test_save_model_result_capped_at_50(mem):
    for i in range(60):
        mem.save_model_result(
            db_path="/db.db",
            table=f"t{i}",
            target="y",
            model_type="linear_regression",
            metrics={},
            features=[],
        )
    assert len(mem._data["model_results"]) == 50


def test_save_model_result_uses_db_stem(mem):
    mem.save_model_result(
        db_path="/path/to/mydata.db",
        table="t", target="y",
        model_type="lr", metrics={}, features=[],
    )
    assert mem._data["model_results"][0]["db"] == "mydata"


# ── save_analysis ─────────────────────────────────────────────────────────────

def test_save_analysis_basic(mem):
    mem.save_analysis("What is revenue by category?", "Electronics leads.", "/db.db")
    analyses = mem._data["analyses"]
    assert len(analyses) == 1
    assert analyses[0]["goal"] == "What is revenue by category?"
    assert "Electronics" in analyses[0]["summary"]


def test_save_analysis_truncates_summary(mem):
    long_summary = "x" * 500
    mem.save_analysis("goal", long_summary, "/db.db")
    assert len(mem._data["analyses"][0]["summary"]) <= 300


def test_save_analysis_capped_at_20(mem):
    for i in range(25):
        mem.save_analysis(f"goal {i}", f"summary {i}", "/db.db")
    assert len(mem._data["analyses"]) == 20


# ── set_preference ────────────────────────────────────────────────────────────

def test_set_preference(mem):
    mem.set_preference("chart_type", "bar")
    assert mem._data["preferences"]["chart_type"] == "bar"


def test_set_preference_overwrite(mem):
    mem.set_preference("theme", "light")
    mem.set_preference("theme", "dark")
    assert mem._data["preferences"]["theme"] == "dark"


# ── get_model_history ─────────────────────────────────────────────────────────

def test_get_model_history_all(mem):
    mem.save_model_result("/db.db", "orders", "revenue", "lr", {"r2": 0.8}, [])
    mem.save_model_result("/db.db", "orders", "quantity", "lr", {"r2": 0.5}, [])
    history = mem.get_model_history()
    assert len(history) == 2


def test_get_model_history_filter_table(mem):
    mem.save_model_result("/db.db", "orders", "revenue", "lr", {}, [])
    mem.save_model_result("/db.db", "sales", "amount", "lr", {}, [])
    history = mem.get_model_history(table="orders")
    assert all(r["table"] == "orders" for r in history)
    assert len(history) == 1


def test_get_model_history_filter_target(mem):
    mem.save_model_result("/db.db", "t", "revenue", "lr", {}, [])
    mem.save_model_result("/db.db", "t", "quantity", "lr", {}, [])
    history = mem.get_model_history(target="revenue")
    assert len(history) == 1
    assert history[0]["target"] == "revenue"


def test_get_model_history_returns_last_10(mem):
    for i in range(15):
        mem.save_model_result("/db.db", "t", "y", "lr", {}, [])
    history = mem.get_model_history()
    assert len(history) == 10


# ── get_analyses ──────────────────────────────────────────────────────────────

def test_get_analyses_returns_last_5(mem):
    for i in range(8):
        mem.save_analysis(f"goal {i}", f"summary {i}", "/db.db")
    analyses = mem.get_analyses()
    assert len(analyses) == 5


# ── build_context_string ──────────────────────────────────────────────────────

def test_build_context_string_empty(mem):
    ctx = mem.build_context_string()
    assert "No prior history" in ctx


def test_build_context_string_with_model(mem):
    mem.save_model_result(
        "/db.db", "orders", "revenue",
        "linear_regression", {"r2": 0.85, "rmse": 10.0}, ["qty"],
    )
    ctx = mem.build_context_string()
    assert "orders" in ctx
    assert "revenue" in ctx
    assert "linear_regression" in ctx
    assert "r2" in ctx


def test_build_context_string_with_analysis(mem):
    mem.save_analysis("Revenue trend", "Revenue grew 20% YoY.", "/db.db")
    ctx = mem.build_context_string()
    assert "Revenue trend" in ctx
    assert "Revenue grew" in ctx
