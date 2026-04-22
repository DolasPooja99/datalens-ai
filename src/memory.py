"""
memory.py — Persistent memory store for DataLens AI.

Saves across sessions:
  - model_results   : past ML runs with metrics
  - analyses        : past autonomous analysis summaries
  - preferences     : user behaviour patterns

Stored as a single JSON file at data/memory.json.
"""

import json
from pathlib import Path
from datetime import datetime

MEMORY_PATH = Path(__file__).parent.parent / "data" / "memory.json"


class Memory:
    def __init__(self):
        self._path = MEMORY_PATH
        self._data = self._load()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load(self) -> dict:
        if self._path.exists():
            try:
                return json.loads(self._path.read_text())
            except Exception:
                pass
        return {"model_results": [], "analyses": [], "preferences": {}}

    def _save(self):
        self._path.write_text(json.dumps(self._data, indent=2, default=str))

    # ── Writers ───────────────────────────────────────────────────────────────

    def save_model_result(self, db_path: str, table: str, target: str,
                          model_type: str, metrics: dict, features: list):
        self._data["model_results"].append({
            "ts": datetime.now().isoformat(),
            "db": Path(db_path).stem,
            "table": table,
            "target": target,
            "model_type": model_type,
            "metrics": metrics,
            "features": features,
        })
        self._data["model_results"] = self._data["model_results"][-50:]
        self._save()

    def save_analysis(self, goal: str, summary: str, db_path: str):
        self._data["analyses"].append({
            "ts": datetime.now().isoformat(),
            "db": Path(db_path).stem,
            "goal": goal,
            "summary": summary[:300],
        })
        self._data["analyses"] = self._data["analyses"][-20:]
        self._save()

    def set_preference(self, key: str, value):
        self._data["preferences"][key] = value
        self._save()

    # ── Readers ───────────────────────────────────────────────────────────────

    def get_model_history(self, table: str = None, target: str = None) -> list:
        results = self._data["model_results"]
        if table:
            results = [r for r in results if r.get("table") == table]
        if target:
            results = [r for r in results if r.get("target") == target]
        return results[-10:]

    def get_analyses(self) -> list:
        return self._data["analyses"][-5:]

    def build_context_string(self) -> str:
        """Return a concise memory summary to inject into the system prompt."""
        parts = []

        model_results = self._data["model_results"][-5:]
        if model_results:
            parts.append("PAST MODEL RESULTS (most recent first):")
            for r in reversed(model_results):
                m = r["metrics"]
                metric_str = ", ".join(
                    f"{k}={v:.4f}" for k, v in m.items() if isinstance(v, (int, float))
                )
                parts.append(
                    f"  [{r['ts'][:10]}] {r['table']}.{r['target']} "
                    f"via {r['model_type']} → {metric_str}"
                )

        analyses = self._data["analyses"][-3:]
        if analyses:
            parts.append("PAST ANALYSES:")
            for a in reversed(analyses):
                parts.append(f"  [{a['ts'][:10]}] \"{a['goal']}\": {a['summary'][:120]}")

        return "\n".join(parts) if parts else "No prior history for this session."
