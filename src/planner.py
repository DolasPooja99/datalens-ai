"""
planner.py — Plan generation and step-level reflection for the autonomous agent.

Two functions:
  generate_plan(goal, schema, memory_ctx, client, model)
    → asks Claude to decompose a goal into an ordered list of tool steps (JSON)

  reflect(step_result, step, remaining, goal, client, model)
    → after each step, asks Claude: continue / retry / skip / replan?
"""

import json
import re


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_json(text: str, kind: str = "array"):
    """Pull the first JSON array or object out of a Claude response."""
    text = text.strip()
    # Strip markdown fences
    text = re.sub(r"```(?:json)?", "", text).strip()
    if kind == "array":
        start, end = text.find("["), text.rfind("]") + 1
    else:
        start, end = text.find("{"), text.rfind("}") + 1
    if start >= 0 and end > start:
        return json.loads(text[start:end])
    raise ValueError(f"No JSON {kind} found in:\n{text[:300]}")


# ── Plan generation ───────────────────────────────────────────────────────────

_PLAN_SYSTEM = (
    "You are a precise data-analysis planner. "
    "Output ONLY valid JSON — no prose, no markdown fences."
)

_PLAN_PROMPT = """
GOAL: {goal}

DATABASE SCHEMA:
{schema}

MEMORY (past results you can reference):
{memory_ctx}

AVAILABLE TOOLS:
- profile_data(table)
- clean_data(table, fill_numeric["mean"|"median"|"zero"|"drop"], fill_categorical["mode"|"unknown"|"drop"], drop_duplicates[bool])
- detect_outliers(table, columns[list|null], method["iqr"|"zscore"|"both"])
- select_features(table, target_col, top_n[int])
- run_ml(table, target_col, feature_cols[list|null=auto-filled from select_features], model_type["linear_regression"|"random_forest_regressor"|"logistic_regression"|"random_forest_classifier"], test_size[float])
- query_db(sql)
- create_chart(rows[null=auto-filled from last query_db], chart_type, x_col, y_col, title, color_col[optional])
- export_report(title, question, summary, sql, rows[null=auto-filled from last query_db])

RULES:
- Use exact table/column names from the schema.
- If the goal involves ML, include select_features before run_ml and set feature_cols to null.
- If the goal involves charts, plan query_db before create_chart and set rows to null.
- Generate 4–8 steps maximum.
- Include export_report only if the goal explicitly mentions a report or export.

Output a JSON array where each element is:
{{
  "step": <int>,
  "tool": "<tool_name>",
  "args": {{ <tool arguments — use null for auto-filled fields> }},
  "reason": "<one sentence why>"
}}
""".strip()


def generate_plan(goal: str, schema: str, memory_ctx: str, client, model: str) -> list:
    prompt = _PLAN_PROMPT.format(goal=goal, schema=schema, memory_ctx=memory_ctx)
    response = client.messages.create(
        model=model,
        max_tokens=2000,
        system=_PLAN_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    return _extract_json(response.content[0].text, kind="array")


# ── Reflection ────────────────────────────────────────────────────────────────

_REFLECT_SYSTEM = (
    "You are a precise reflection agent for a data-analysis pipeline. "
    "Output ONLY valid JSON — no prose, no markdown fences."
)

_REFLECT_PROMPT = """
GOAL: {goal}

JUST-COMPLETED STEP:
{step_json}

STEP RESULT (truncated):
{result_json}

REMAINING PLANNED STEPS:
{remaining_json}

Decide what to do next. Output a JSON object:
{{
  "action": "continue" | "retry" | "skip" | "replan",
  "reason": "<one sentence>",
  "retry_args": {{ <modified args only if action=retry> }},
  "updated_remaining": [ <full updated remaining steps if action=replan, else null> ]
}}

DECISION RULES:
- "continue"  → step succeeded or failure is non-critical; proceed as planned.
- "retry"     → step failed with a fixable error (e.g. wrong column name in SQL); provide corrected retry_args. Only allowed once per step.
- "skip"      → step is now unnecessary (e.g. clean_data planned but no nulls found).
- "replan"    → a significant finding changes what steps are needed (e.g. select_features revealed the target is unsuitable).
- If the next step is run_ml and feature_cols is null, AND select_features just returned recommended features, set action="replan" and fill feature_cols in updated_remaining.
""".strip()


def reflect(
    step_result: dict,
    step: dict,
    remaining: list,
    goal: str,
    client,
    model: str,
) -> dict:
    prompt = _REFLECT_PROMPT.format(
        goal=goal,
        step_json=json.dumps(step, indent=2),
        result_json=json.dumps(step_result, default=str)[:1500],
        remaining_json=json.dumps(remaining, indent=2),
    )
    try:
        response = client.messages.create(
            model=model,
            max_tokens=1000,
            system=_REFLECT_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        return _extract_json(response.content[0].text, kind="object")
    except Exception:
        return {"action": "continue", "reason": "Reflection parse failed — continuing."}
