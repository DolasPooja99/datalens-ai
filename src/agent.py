"""
agent.py — DataLens AI agent.

Claude + tool-use loop backed by the SkillRegistry.
Skills are discovered from src/skills/__init__.py — add a new skill there
and it is automatically available here with zero changes to this file.
"""

import json
import os
import time
import anthropic
from dotenv import load_dotenv

from tools.query_db import get_schema
from skills import registry

load_dotenv()

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
MODEL = "claude-sonnet-4-6"


# ── System prompt ─────────────────────────────────────────────────────────────

def _build_system_prompt(db_path: str) -> str:
    schema = get_schema(db_path)
    skill_names = ", ".join(registry.names())
    return f"""You are DataLens AI, an intelligent data analytics agent with full data science capabilities.

DATABASE SCHEMA:
{schema}

You have {len(registry.all())} tools: {skill_names}

Use them in this logical order depending on the task:

EXPLORATION & REPORTING:
  query_db       → run SQL to fetch data
  create_chart   → visualise query results
  export_report  → generate a PDF

DATA QUALITY:
  profile_data    → statistical overview (nulls, distributions, correlations)
  clean_data      → impute nulls, remove duplicates, coerce types
  detect_outliers → find anomalies via IQR or Z-score

MACHINE LEARNING:
  select_features → rank features by importance for a target
  run_ml          → train regression or classification models

RULES:
- Use exact table/column names from the schema above.
- Wrap names in double-quotes if they contain spaces.
- For ML: call select_features before run_ml unless features are explicitly specified.
- For date grouping use DATE_TRUNC('month', col) or strftime('%Y-%m', col).
- Never invent data. Only report what tools return.
- Keep answers concise: lead with the key insight, then supporting numbers.

FORMATTING RULES (strictly enforced):
- Never use emojis anywhere in your response.
- Never use the $ symbol for any reason — not for currency, not for LaTeX. Write "USD 1,292" or just "1,292" instead.
- Never use LaTeX or math notation (no \\(...\\), \\[...\\], ^ for superscripts, _ for subscripts).
- Use plain Markdown only: headers (##), bold (**text**), bullet lists, and tables.
- Tables must use standard Markdown pipe syntax with plain text in every cell.
- Do not add sign-off phrases, rhetorical questions, or offers to do more at the end.
"""


# ── Main agent loop ───────────────────────────────────────────────────────────

def run_agent(user_question: str, db_path: str, on_tool_call=None) -> dict:
    """
    Run the reactive agent on a user question.

    Returns:
        {"answer": str, "tool_calls": list, "charts": list, "report_path": str|None}
    """
    messages = [{"role": "user", "content": user_question}]
    tool_calls_log = []
    charts = []
    report_path = None
    system_prompt = _build_system_prompt(db_path)

    while True:
        for attempt in range(3):
            try:
                response = client.messages.create(
                    model=MODEL,
                    max_tokens=4096,
                    system=system_prompt,
                    tools=registry.to_claude_tools(),
                    messages=messages,
                )
                break
            except anthropic.RateLimitError:
                if attempt == 2:
                    raise
                time.sleep(10 * (attempt + 1))

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            answer = " ".join(
                block.text for block in response.content if hasattr(block, "text")
            ).strip()
            break

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue

                result = registry.dispatch(block.name, block.input, db_path)

                if block.name == "create_chart" and result.get("fig_json"):
                    charts.append(result["fig_json"])
                if block.name == "export_report" and result.get("path"):
                    report_path = result["path"]

                tool_calls_log.append({
                    "name": block.name,
                    "input": block.input,
                    "result": result,
                })

                if on_tool_call:
                    on_tool_call(block.name, block.input, result)

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result, default=str),
                })

            messages.append({"role": "user", "content": tool_results})
        else:
            answer = "Agent stopped unexpectedly."
            break

    return {
        "answer": answer,
        "tool_calls": tool_calls_log,
        "charts": charts,
        "report_path": report_path,
    }


# ── Autonomous agent: Plan → Execute → Reflect ────────────────────────────────

def run_autonomous(goal: str, db_path: str, memory=None, on_update=None) -> dict:
    """
    Autonomous Plan-Execute-Reflect loop.

    1. Generates a step-by-step plan using Claude.
    2. Executes each step via the skill registry.
    3. After each step reflects: continue / retry / skip / replan.
    4. Saves results and summary to persistent memory.

    on_update(event, data) callback events:
      "plan"       → data = list of plan steps
      "step_start" → data = step dict
      "step_done"  → data = {"step": ..., "result": ...}
      "step_retry" → data = modified step dict
      "reflection" → data = reflection dict
      "synthesis"  → data = summary string
      "done"       → data = final output dict
    """
    from planner import generate_plan, reflect as do_reflect
    from memory import Memory

    if memory is None:
        memory = Memory()

    schema = get_schema(db_path)
    memory_ctx = memory.build_context_string()

    charts = []
    report_path = None
    executed = []
    retry_counts = {}

    # ── 1. Generate plan ──────────────────────────────────────────────────────
    plan = generate_plan(goal, schema, memory_ctx, client, MODEL)
    if on_update:
        on_update("plan", plan)

    remaining = list(plan)

    # ── 2. Execute with reflect loop ──────────────────────────────────────────
    while remaining:
        step = remaining.pop(0)
        tool = step["tool"]
        args = {k: v for k, v in (step.get("args") or {}).items() if v is not None}

        # Auto-fill feature_cols from the last select_features result
        if tool == "run_ml" and not args.get("feature_cols"):
            for prev in reversed(executed):
                if prev["tool"] == "select_features" and prev["result"].get("recommended"):
                    args["feature_cols"] = prev["result"]["recommended"]
                    break

        # Auto-fill rows from the last query_db result
        if tool in ("create_chart", "export_report") and not args.get("rows"):
            for prev in reversed(executed):
                if prev["tool"] == "query_db" and prev["result"].get("rows"):
                    args["rows"] = prev["result"]["rows"]
                    if tool == "export_report" and not args.get("sql"):
                        args["sql"] = prev["result"].get("sql", "")
                    break

        if on_update:
            on_update("step_start", {**step, "args": args})

        result = registry.dispatch(tool, args, db_path)

        if on_update:
            on_update("step_done", {"step": step, "result": result})

        if tool == "create_chart" and result.get("fig_json"):
            charts.append(result["fig_json"])
        if tool == "export_report" and result.get("path"):
            report_path = result["path"]

        if tool == "run_ml" and result.get("success"):
            memory.save_model_result(
                db_path=db_path,
                table=args.get("table", ""),
                target=args.get("target_col", ""),
                model_type=args.get("model_type", ""),
                metrics=result.get("metrics", {}),
                features=result.get("features_used", []),
            )

        executed.append({
            "step": step["step"], "tool": tool,
            "args": args, "result": result,
        })

        # ── 3. Reflect ────────────────────────────────────────────────────────
        if remaining:
            reflection = do_reflect(result, step, remaining, goal, client, MODEL)
            if on_update:
                on_update("reflection", reflection)

            action = reflection.get("action", "continue")

            if action == "retry" and retry_counts.get(step["step"], 0) < 1:
                retry_counts[step["step"]] = 1
                retry_step = {**step, "args": reflection.get("retry_args", args)}
                remaining.insert(0, retry_step)
                if on_update:
                    on_update("step_retry", retry_step)

            elif action == "replan" and reflection.get("updated_remaining"):
                remaining = reflection["updated_remaining"]

            # "skip" and "continue" need no action — remaining is already correct

    # ── 4. Synthesise final answer ────────────────────────────────────────────
    results_summary = json.dumps(
        [{"tool": e["tool"], "result": e["result"]} for e in executed],
        default=str,
    )[:4000]

    synthesis = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        system="You are a senior data analyst writing a concise executive summary.",
        messages=[{"role": "user", "content": (
            f"Goal: {goal}\n\nAll steps completed. Results:\n{results_summary}\n\n"
            "Write a 3-5 sentence executive summary: key findings, model performance if any, "
            "and one actionable recommendation."
        )}],
    )
    summary = synthesis.content[0].text.strip()

    if on_update:
        on_update("synthesis", summary)

    memory.save_analysis(goal, summary, db_path)

    output = {
        "plan": plan, "executed": executed,
        "summary": summary, "charts": charts, "report_path": report_path,
    }

    if on_update:
        on_update("done", output)

    return output
