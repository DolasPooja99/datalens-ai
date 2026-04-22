"""
app.py — DataLens AI
Pure Streamlit native components. Sidebar navigation.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import plotly.io as pio
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from pathlib import Path

from agent import run_agent, run_autonomous
from memory import Memory
from tools.query_db import (
    get_schema, list_tables, get_columns, get_column_info,
    create_db_from_csv, save_uploaded_db, DEMO_DB_PATH,
)
from tools.profile_data import profile_table
from tools.clean_data import clean_table
from tools.detect_outliers import detect_outliers
from tools.feature_select import select_features
from tools.run_ml import train_model, ALL_MODEL_TYPES


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataLens AI",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def md(text: str):
    """Render markdown, escaping $ to avoid LaTeX rendering."""
    st.markdown(text.replace("$", r"\$"))


def plotly_defaults(fig, height: int = 300):
    fig.update_layout(
        template="plotly_white",
        margin=dict(t=28, b=8, l=8, r=8),
        height=height,
    )
    return fig


# ── Session state ─────────────────────────────────────────────────────────────
for k, v in {
    "db_path":  DEMO_DB_PATH,
    "db_label": "E-commerce Demo",
    "messages": [],
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("DataLens AI")
    st.caption("Autonomous analytics agent")

    st.divider()

    nav = st.radio(
        "Navigate",
        ["Chat", "Data Profile", "ML Studio", "Autonomous"],
        label_visibility="collapsed",
    )

    st.divider()

    # Active database
    st.caption("ACTIVE DATABASE")
    st.success(st.session_state.db_label, icon=None)

    if st.button("Use demo database", use_container_width=True):
        if st.session_state.db_path != DEMO_DB_PATH:
            for k in list(st.session_state.keys()):
                if k.startswith("schema_cache_"):
                    del st.session_state[k]
            for k in ("upload_key", "profile_cache", "profile_cache_key", "ml_fs_result"):
                st.session_state.pop(k, None)
            st.session_state.update({
                "db_path":  DEMO_DB_PATH,
                "db_label": "E-commerce Demo",
                "messages": [],
            })
            st.rerun()

    uploaded = st.file_uploader(
        "Upload CSV or DuckDB",
        type=["csv", "db", "duckdb"],
        help="CSV files are auto-imported. DuckDB .db files load directly.",
        label_visibility="collapsed",
    )
    if uploaded is not None:
        fk = f"{uploaded.name}_{uploaded.size}"
        if st.session_state.get("upload_key") != fk:
            with st.spinner("Importing…"):
                stem = Path(uploaded.name).stem
                ext  = Path(uploaded.name).suffix.lower()
                db_p = (create_db_from_csv(uploaded.read(), stem)
                        if ext == ".csv" else save_uploaded_db(uploaded.read(), uploaded.name))
            for k in list(st.session_state.keys()):
                if k.startswith("schema_cache_"):
                    del st.session_state[k]
            for k in ("profile_cache", "profile_cache_key", "ml_fs_result"):
                st.session_state.pop(k, None)
            st.session_state.update({
                "db_path":   db_p,
                "db_label":  uploaded.name,
                "upload_key": fk,
                "messages":  [],
            })
            st.rerun()

    with st.expander("Browse schema"):
        _schema_key = f"schema_cache_{st.session_state.db_path}"
        if _schema_key not in st.session_state:
            st.session_state[_schema_key] = get_schema(st.session_state.db_path)
        st.code(st.session_state[_schema_key], language="text")

    st.divider()

    with st.expander("Connect to remote database"):
        db_type = st.selectbox(
            "Database type",
            ["PostgreSQL", "MySQL", "Snowflake", "BigQuery", "MS SQL Server"],
            key="remote_db_type",
        )
        use_url = st.toggle("Use connection string directly", key="remote_use_url")

        _built_url = ""

        if use_url:
            _placeholders = {
                "PostgreSQL":    "postgresql://user:password@host:5432/dbname",
                "MySQL":         "mysql+pymysql://user:password@host:3306/dbname",
                "Snowflake":     "snowflake://user:password@account/database/schema?warehouse=wh",
                "BigQuery":      "bigquery://project-id/dataset-id",
                "MS SQL Server": "mssql+pyodbc://user:password@host:1433/dbname?driver=ODBC+Driver+17+for+SQL+Server",
            }
            if db_type == "Snowflake":
                st.caption("account = orgname-accountname, e.g. xy12345.us-east-1")
            elif db_type == "BigQuery":
                st.caption("Requires: gcloud auth application-default login")
            _built_url = st.text_input(
                "Connection string",
                placeholder=_placeholders[db_type],
                type="password",
                key="remote_conn_str",
            )
        else:
            if db_type in ("PostgreSQL", "MySQL", "MS SQL Server"):
                _default_port = {"PostgreSQL": 5432, "MySQL": 3306, "MS SQL Server": 1433}
                _h = st.text_input("Host", key="r_host", placeholder="db.example.com")
                _p = st.number_input("Port", value=_default_port[db_type], key="r_port")
                _d = st.text_input("Database", key="r_db")
                _u = st.text_input("Username", key="r_user")
                _pw = st.text_input("Password", type="password", key="r_pass")
                if db_type == "PostgreSQL":
                    _built_url = f"postgresql://{_u}:{_pw}@{_h}:{int(_p)}/{_d}"
                elif db_type == "MySQL":
                    _built_url = f"mysql+pymysql://{_u}:{_pw}@{_h}:{int(_p)}/{_d}"
                else:
                    _built_url = (
                        f"mssql+pyodbc://{_u}:{_pw}@{_h}:{int(_p)}/{_d}"
                        "?driver=ODBC+Driver+17+for+SQL+Server"
                    )
            elif db_type == "Snowflake":
                st.caption("account = orgname-accountname, e.g. xy12345.us-east-1")
                _sf_user  = st.text_input("Username", key="r_sf_user")
                _sf_pass  = st.text_input("Password", type="password", key="r_sf_pass")
                _sf_acct  = st.text_input("Account", key="r_sf_acct", placeholder="xy12345.us-east-1")
                _sf_db    = st.text_input("Database", key="r_sf_db")
                _sf_schema = st.text_input("Schema", key="r_sf_schema", value="PUBLIC")
                _sf_wh    = st.text_input("Warehouse", key="r_sf_wh")
                _built_url = (
                    f"snowflake://{_sf_user}:{_sf_pass}@{_sf_acct}"
                    f"/{_sf_db}/{_sf_schema}?warehouse={_sf_wh}"
                )
            else:  # BigQuery
                st.caption("Requires: gcloud auth application-default login")
                _bq_proj    = st.text_input("Project ID", key="r_bq_proj")
                _bq_dataset = st.text_input("Dataset", key="r_bq_ds")
                _built_url  = f"bigquery://{_bq_proj}/{_bq_dataset}"

        if st.button("Test & Connect", key="remote_connect", use_container_width=True):
            url = _built_url.strip() if use_url else _built_url
            if not url or url.endswith("//") or (not use_url and not url.replace("://", "")):
                st.error("Fill in all connection fields first.")
            else:
                with st.spinner("Connecting…"):
                    try:
                        import time as _time
                        from tools.connector import get_connector as _gc
                        _c = _gc(url)
                        tbls = _c.list_tables()
                        _c.close()
                        label = url.split("@")[-1][:40] if "@" in url else url[:40]
                        db_name = url.rstrip("/").split("/")[-1].split("?")[0]
                        for k in list(st.session_state.keys()):
                            if k.startswith("schema_cache_"):
                                del st.session_state[k]
                        for k in ("upload_key", "profile_cache", "profile_cache_key", "ml_fs_result"):
                            st.session_state.pop(k, None)
                        st.session_state.update({
                            "db_path":  url,
                            "db_label": f"{db_type}: {label}",
                            "messages": [],
                        })
                        st.success(f"Connected to DB: {db_name} — {len(tbls)} table(s) found.")
                        _time.sleep(10)
                        st.rerun()
                    except Exception as ex:
                        st.error(f"Connection failed: {ex}")

    st.divider()

    if st.button("Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Tool call expander (shared) ───────────────────────────────────────────────

def show_tool_calls(tool_log: list):
    if not tool_log:
        return
    with st.expander(f"Tools used ({len(tool_log)})", expanded=False):
        for tc in tool_log:
            st.markdown(f"**`{tc['name']}`**")
            if tc["name"] == "query_db":
                st.code(tc["input"].get("sql", ""), language="sql")
            if tc["result"].get("error"):
                st.error(tc["result"]["error"])


# =============================================================================
# PAGE: CHAT
# =============================================================================
if nav == "Chat":

    st.header("Chat with your data")
    st.caption("Ask anything in plain English — no SQL required.")

    # Empty state
    if not st.session_state.messages:
        st.info(
            "**Get started** — try asking:\n"
            "- *What are the top 5 categories by revenue?*\n"
            "- *Show me a bar chart of monthly sales*\n"
            "- *Are there any outliers in unit_price?*\n"
            "- *Profile the orders table*"
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            md(msg["content"])
            for fj in msg.get("charts", []):
                st.plotly_chart(pio.from_json(fj), use_container_width=True)
            show_tool_calls(msg.get("tool_calls", []))

    question = st.chat_input("Ask a question about your data…")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            status  = st.empty()
            answer_slot = st.empty()
            tool_log = []

            def _on_tool(name, inp, result):
                status.info(f"Running **{name}**…")
                tool_log.append({"name": name, "input": inp, "result": result})

            try:
                with st.spinner("Thinking…"):
                    out = run_agent(question, db_path=st.session_state.db_path,
                                    on_tool_call=_on_tool)
            except Exception as e:
                status.empty()
                msg = str(e)
                if "rate_limit" in msg or "429" in msg:
                    answer_slot.error(
                        "Rate limit reached. The API allows 30,000 input tokens per minute. "
                        "Wait a moment and try again, or shorten your question."
                    )
                else:
                    answer_slot.error(f"Something went wrong: {msg}")
                st.session_state.messages.append({
                    "role": "assistant", "content": "", "charts": [], "tool_calls": tool_log,
                })
                st.stop()

            status.empty()
            answer_slot.markdown(out["answer"].replace("$", r"\$"))

            for fj in out["charts"]:
                st.plotly_chart(pio.from_json(fj), use_container_width=True)

            if out["report_path"]:
                with open(out["report_path"], "rb") as f:
                    st.download_button("Download PDF report", data=f,
                                       file_name=os.path.basename(out["report_path"]),
                                       mime="application/pdf")

            show_tool_calls(tool_log)

        st.session_state.messages.append({
            "role": "assistant",
            "content": out["answer"],
            "charts": out["charts"],
            "tool_calls": tool_log,
        })


# =============================================================================
# PAGE: DATA PROFILE
# =============================================================================
elif nav == "Data Profile":

    st.header("Data Profile")
    st.caption("Explore statistics, distributions, and data quality at a glance.")

    tables = list_tables(st.session_state.db_path)
    if not tables:
        st.warning("No tables found. Upload a CSV or connect a database to get started.")
        st.stop()

    col_sel, col_btn = st.columns([4, 1])
    with col_sel:
        sel_tbl = st.selectbox("Select table", tables, key="profile_table_select",
                               label_visibility="collapsed")
    with col_btn:
        st.write("")
        run_profile = st.button("Profile", use_container_width=True, type="primary")

    cache_key = f"{st.session_state.db_path}::{sel_tbl}"
    should_run = run_profile or (
        st.session_state.get("profile_cache_key") == cache_key
        and "profile_cache" in st.session_state
    )

    if not should_run:
        st.stop()

    if run_profile or "profile_cache" not in st.session_state:
        with st.spinner(f"Profiling **{sel_tbl}**…"):
            prof = profile_table(sel_tbl, st.session_state.db_path)
        st.session_state.profile_cache     = prof
        st.session_state.profile_cache_key = cache_key
    else:
        prof = st.session_state.profile_cache

    if not prof.get("success"):
        st.error(f"Profiling failed: {prof.get('error', 'Unknown error')}")
        st.stop()

    # ── Overview metrics ──────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows",       f"{prof['row_count']:,}")
    m2.metric("Columns",    prof["column_count"])
    m3.metric("Duplicates", f"{prof['duplicate_rows']:,}",
              delta="needs cleaning" if prof["duplicate_rows"] else None,
              delta_color="inverse")
    m4.metric("Null cells", f"{prof['total_null_cells']:,}",
              delta="has gaps" if prof["total_null_cells"] else None,
              delta_color="inverse")

    st.divider()

    # ── Column stats table ────────────────────────────────────────────────────
    st.subheader("Column statistics")
    rows_df = []
    for col, s in prof["columns"].items():
        row = {"Column": col, "Type": s["dtype"],
               "Null %": f"{s['null_pct']}%", "Distinct": s["distinct_count"]}
        if "mean" in s:
            row.update({"Min": round(s["min"], 2), "Max": round(s["max"], 2),
                        "Mean": round(s["mean"], 2), "Std": round(s["std"], 2),
                        "Skew": round(s["skew"], 2)})
        else:
            top = s.get("top_values", {})
            row["Top values"] = ", ".join(f"{k} ({v})" for k, v in list(top.items())[:3])
        rows_df.append(row)

    st.dataframe(pd.DataFrame(rows_df), use_container_width=True,
                 hide_index=True, height=260)

    st.divider()

    # ── Missing values chart ──────────────────────────────────────────────────
    null_data = {c: s["null_pct"] for c, s in prof["columns"].items() if s["null_pct"] > 0}
    if null_data:
        st.subheader("Missing values (%)")
        fig_null = px.bar(
            x=list(null_data.keys()), y=list(null_data.values()),
            labels={"x": "Column", "y": "Missing %"},
            color=list(null_data.values()),
            color_continuous_scale="Oranges",
        )
        fig_null.update_layout(showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(plotly_defaults(fig_null, 260), use_container_width=True)
    else:
        st.success("No missing values — this table is complete.")

    # ── Correlations (full width) ─────────────────────────────────────────────
    if prof["correlations"]:
        st.subheader("Correlations")
        corr = prof["correlations"]
        keys = list(corr.keys())
        z    = [[corr[r].get(c, 0) for c in keys] for r in keys]
        n = len(keys)
        cell_size = max(50, min(70, 700 // n))
        fig_c = go.Figure(go.Heatmap(
            z=z, x=keys, y=keys,
            colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
            text=[[f"{v:.2f}" for v in row] for row in z],
            texttemplate="%{text}",
            textfont={"size": 11},
        ))
        fig_c.update_layout(
            template="plotly_white",
            height=n * cell_size + 180,
            margin=dict(t=20, b=140, l=140, r=20),
            xaxis=dict(tickangle=-45, tickfont=dict(size=12)),
            yaxis=dict(tickfont=dict(size=12)),
        )
        st.plotly_chart(fig_c, use_container_width=True, config={"displayModeBar": False})

    st.divider()

    # ── Clean + Outlier side by side ──────────────────────────────────────────
    clean_col, out_col = st.columns(2)

    with clean_col:
        st.subheader("Clean table")
        fill_num = st.selectbox("Fill missing numbers",
                                ["mean", "median", "zero", "drop"],
                                key="fill_num",
                                help="Strategy for numeric columns with null values")
        fill_cat = st.selectbox("Fill missing text",
                                ["mode", "unknown", "drop"],
                                key="fill_cat")
        dedup = st.checkbox("Remove duplicate rows", value=True, key="dedup")

        if prof["duplicate_rows"] == 0 and prof["total_null_cells"] == 0:
            st.info("No issues detected — this table is already clean.")

        if st.button("Clean table", use_container_width=True, key="clean_btn"):
            with st.spinner("Cleaning…"):
                res = clean_table(sel_tbl, st.session_state.db_path,
                                  fill_num, fill_cat, dedup)
            if res["success"]:
                st.success(f"Saved as **{res['output_table']}**")
                for ch in res["changes"]:
                    st.markdown(f"- {ch}")
                st.session_state.pop("profile_cache", None)
            else:
                st.error(res.get("error"))

    with out_col:
        st.subheader("Detect outliers")
        method = st.selectbox(
            "Method", ["iqr", "zscore", "both"], key="outlier_method",
            format_func=lambda x: {
                "iqr":    "IQR (interquartile fences)",
                "zscore": "Z-score (std deviations from mean)",
                "both":   "Both methods",
            }[x],
        )
        num_cols = [c for c, s in prof["columns"].items() if "mean" in s]
        sel_out  = st.multiselect("Columns to check (blank = all numeric)",
                                  num_cols, key="outlier_cols")

        if st.button("Detect outliers", use_container_width=True, key="outlier_btn"):
            with st.spinner("Scanning for outliers…"):
                ores = detect_outliers(sel_tbl, st.session_state.db_path,
                                       columns=sel_out or None, method=method)
            if ores["success"]:
                n = ores["total_outlier_rows"]
                if n > 0:
                    st.warning(f"Found **{n}** outlier rows ({ores['outlier_row_pct']}% of data)")
                else:
                    st.success("No outliers found.")
                for col, cr in ores["column_results"].items():
                    with st.expander(f"{col} — {cr['total_outliers']} outlier(s)"):
                        st.json(cr)
                if ores.get("outliers_saved_to"):
                    st.info(f"Outlier rows saved to **{ores['outliers_saved_to']}**")
            else:
                st.error(ores.get("error"))


# =============================================================================
# PAGE: ML STUDIO
# =============================================================================
elif nav == "ML Studio":

    st.header("ML Studio")
    st.caption("Train regression or classification models directly on your data.")

    tables_ml = list_tables(st.session_state.db_path)
    if not tables_ml:
        st.warning("No tables found. Upload a CSV or connect a database first.")
        st.stop()

    # Step 1
    st.subheader("Step 1 — Choose what to predict")
    s1a, s1b = st.columns(2)
    ml_table  = s1a.selectbox("Table", tables_ml, key="ml_table")
    all_cols  = get_columns(ml_table, st.session_state.db_path)
    ml_target = s1b.selectbox("Column to predict", all_cols, key="ml_target",
                               help="The model will learn to predict this column's value")

    # Step 2
    st.subheader("Step 2 — Select input features")
    fa, fb = st.columns([1, 3])
    with fa:
        run_fs = st.button("Auto-suggest features", use_container_width=True,
                           help="Ranks columns by importance for the target")
    with fb:
        if run_fs:
            with st.spinner("Ranking features…"):
                fsr = select_features(ml_table, ml_target, st.session_state.db_path)
            if fsr["success"]:
                st.session_state["ml_suggested_features"] = fsr["recommended"]
                st.session_state["ml_fs_result"]          = fsr
                st.session_state["ml_fs_table"]           = ml_table
            else:
                st.error(fsr.get("error"))

    if ("ml_fs_result" in st.session_state
            and st.session_state.get("ml_fs_table") == ml_table):
        fi_df = pd.DataFrame(st.session_state["ml_fs_result"]["top_features"])
        if not fi_df.empty:
            fig_fi = px.bar(
                fi_df, x="mutual_info_score", y="feature", orientation="h",
                labels={"mutual_info_score": "Importance score", "feature": ""},
                color="mutual_info_score",
                color_continuous_scale="Blues",
                title="Feature importance (mutual information)",
            )
            fig_fi.update_layout(yaxis={"autorange": "reversed"},
                                 showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(plotly_defaults(fig_fi, 220), use_container_width=True)

    feat_opts   = [c for c in all_cols if c != ml_target]
    def_feats   = [f for f in st.session_state.get("ml_suggested_features", feat_opts[:5])
                   if f in feat_opts]
    ml_features = st.multiselect("Feature columns", feat_opts, default=def_feats,
                                 key="ml_features",
                                 help="Columns the model will use as inputs")

    # Step 3
    st.subheader("Step 3 — Choose a model")
    MODEL_DESC = {
        "linear_regression":         "Linear Regression — fast, interpretable; best for numeric targets with linear patterns",
        "random_forest_regressor":   "Random Forest Regressor — handles non-linear patterns; more powerful for numeric targets",
        "logistic_regression":       "Logistic Regression — fast baseline classifier; good for binary or multi-class targets",
        "random_forest_classifier":  "Random Forest Classifier — handles complex boundaries; works well out of the box",
    }
    ml_model = st.radio(
        "Model type", ALL_MODEL_TYPES,
        format_func=lambda x: MODEL_DESC[x],
        key="ml_model_type",
    )

    test_sz = st.slider(
        "Test split", min_value=0.1, max_value=0.4, value=0.2, step=0.05,
        key="ml_test_size",
        help="Fraction of rows withheld from training to measure real-world accuracy",
        format="%.0f%%",
    )

    # Live compatibility check
    col_info    = get_column_info(ml_table, st.session_state.db_path)
    tgt_info    = col_info.get(ml_target, {})
    tgt_numeric = tgt_info.get("is_numeric", False)
    tgt_distinct= tgt_info.get("distinct_count", 0)
    is_regr     = ml_model in ("linear_regression", "random_forest_regressor")
    compat_err  = None

    if is_regr and not tgt_numeric:
        alts = [c for c, i in col_info.items() if i.get("is_numeric") and c != ml_target]
        sugg = ", ".join(f"**{c}**" for c in alts[:3])
        compat_err = (
            f"**{ml_target}** contains text — regression predicts numbers, not categories.\n\n"
            + (f"Try a numeric column instead: {sugg}.\n\n" if sugg else "")
            + "Or switch to Logistic Regression or Random Forest Classifier."
        )
    elif not is_regr and tgt_numeric and tgt_distinct > 20:
        alts = [c for c, i in col_info.items() if not i.get("is_numeric") and c != ml_target]
        sugg = ", ".join(f"**{c}**" for c in alts[:3])
        compat_err = (
            f"**{ml_target}** has {tgt_distinct} unique numeric values — looks continuous, not categorical.\n\n"
            + (f"Try a categorical column: {sugg}.\n\n" if sugg else "")
            + "Or switch to a Regressor."
        )
    elif not is_regr and tgt_distinct <= 1:
        compat_err = (
            f"**{ml_target}** has {tgt_distinct} unique value(s). "
            "A classifier needs at least 2 distinct classes."
        )

    if compat_err:
        st.error(compat_err)
    elif is_regr and tgt_numeric:
        st.success(f"**{ml_target}** is numeric — ready for regression.")
    elif not is_regr and 2 <= tgt_distinct <= 20:
        st.success(f"**{ml_target}** has {tgt_distinct} classes — ready for classification.")

    # Step 4
    st.subheader("Step 4 — Train")
    if st.button("Train model", use_container_width=True, type="primary", key="train_btn"):
        if compat_err:
            st.error("Fix the compatibility issue above before training.")
        elif not ml_features:
            st.error("Select at least one feature column.")
        else:
            with st.spinner("Training model…"):
                ml_res = train_model(
                    table=ml_table, target_col=ml_target, feature_cols=ml_features,
                    model_type=ml_model, db_path=st.session_state.db_path, test_size=test_sz,
                )

            if not ml_res["success"]:
                st.error(f"Training failed: {ml_res.get('error', 'Unknown error')}")
            else:
                st.success("Model trained successfully.")
                st.divider()

                st.subheader("Performance on held-out test data")
                metrics = ml_res["metrics"]
                float_m = [(k, v) for k, v in metrics.items() if isinstance(v, float)]
                if float_m:
                    mc = st.columns(len(float_m))
                    for i, (k, v) in enumerate(float_m):
                        mc[i].metric(k.replace("_", " ").title(), f"{v:.4f}")

                sc1, sc2 = st.columns(2)
                sc1.metric("Training rows", ml_res["train_samples"])
                sc2.metric("Test rows",     ml_res["test_samples"])

                if "per_class" in metrics:
                    st.subheader("Per-class breakdown")
                    st.dataframe(pd.DataFrame(metrics["per_class"]).T,
                                 use_container_width=True)

                fi = ml_res.get("feature_importances", [])
                if fi:
                    st.subheader("Feature importances")
                    fi_df = pd.DataFrame(fi)
                    sc = "importance" if "importance" in fi_df.columns else "coefficient"
                    fig_imp = px.bar(
                        fi_df, x=sc, y="feature", orientation="h",
                        labels={sc: "Score", "feature": ""},
                        color=sc, color_continuous_scale="Blues",
                    )
                    fig_imp.update_layout(yaxis={"autorange": "reversed"},
                                          showlegend=False, coloraxis_showscale=False)
                    st.plotly_chart(plotly_defaults(fig_imp, max(200, len(fi) * 34)),
                                    use_container_width=True)

                st.caption(f"Saved: data/models/{ml_res['model_saved_as']}.joblib")


# =============================================================================
# PAGE: AUTONOMOUS
# =============================================================================
elif nav == "Autonomous":

    st.header("Autonomous Analysis")
    st.caption(
        "Describe a goal in plain English. The agent plans the steps, "
        "executes each one, reflects on results, and delivers an executive summary."
    )

    EXAMPLES = [
        "",
        "Do a full exploratory analysis — profile, find outliers, highlight key patterns",
        "Find the best model to predict revenue and explain which features drive it",
        "Check data quality, clean if needed, then analyse performance by category",
        "Identify outliers, remove them, then train a classifier to predict order status",
    ]

    sel_ex = st.selectbox(
        "Quick-start example",
        EXAMPLES,
        key="auto_example",
        format_func=lambda x: "Choose an example..." if x == "" else x,
        help="Select a pre-written goal or type your own below",
    )
    goal = st.text_area(
        "Your goal",
        value=sel_ex,
        height=88,
        placeholder="e.g. Profile the data, find outliers, then train the best model to predict revenue",
        key="auto_goal",
    )

    with st.expander("Agent memory (past analyses)"):
        mem = Memory()
        ctx = mem.build_context_string()
        if "No prior" in ctx:
            st.caption("No history yet. Memory builds as you run analyses.")
        else:
            st.code(ctx, language="text")
        if st.button("Clear memory", key="clear_mem"):
            mp = Path(__file__).parent.parent / "data" / "memory.json"
            if mp.exists():
                mp.unlink()
            st.success("Memory cleared.")
            st.rerun()

    st.divider()

    if st.button("Run autonomous analysis", type="primary",
                 use_container_width=True, key="auto_run"):
        if not goal.strip():
            st.error("Please enter a goal first.")
            st.stop()

        plan_slot   = st.empty()
        status_slot = st.empty()
        steps_feed  = st.container()

        def _update(event, data):
            if event == "plan":
                with plan_slot.container():
                    st.subheader("Execution plan")
                    for s in data:
                        st.markdown(f"**{s['step']}.** `{s['tool']}` — {s.get('reason', '')}")

            elif event == "step_start":
                status_slot.info(f"Running step {data['step']}: `{data['tool']}`…")

            elif event == "step_done":
                step   = data["step"]
                result = data["result"]
                tool   = step["tool"]
                ok     = result.get("success", True)
                label  = "done" if ok else "failed"
                with steps_feed.expander(
                    f"Step {step['step']} · `{tool}` · {label}", expanded=False
                ):
                    if result.get("error"):
                        st.error(result["error"])
                    elif tool == "profile_data":
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Rows",       f"{result.get('row_count', 0):,}")
                        c2.metric("Columns",    result.get("column_count", 0))
                        c3.metric("Duplicates", result.get("duplicate_rows", 0))
                        c4.metric("Null cells", result.get("total_null_cells", 0))
                    elif tool == "clean_data":
                        for ch in result.get("changes", []):
                            st.markdown(f"- {ch}")
                    elif tool == "detect_outliers":
                        n = result.get("total_outlier_rows", 0)
                        if n:
                            st.warning(f"{n} outlier rows ({result.get('outlier_row_pct', 0):.1f}%)")
                        else:
                            st.success("No outliers found.")
                    elif tool == "select_features":
                        for f in result.get("top_features", [])[:5]:
                            st.markdown(f"- `{f['feature']}` — score {f['mutual_info_score']:.4f}")
                    elif tool == "run_ml":
                        fl = [(k, v) for k, v in result.get("metrics", {}).items()
                              if isinstance(v, float)]
                        if fl:
                            mc = st.columns(len(fl))
                            for i, (k, v) in enumerate(fl):
                                mc[i].metric(k.replace("_", " ").title(), f"{v:.4f}")
                    elif tool == "query_db":
                        st.caption(f"Returned {result.get('row_count', 0)} rows")
                    else:
                        st.json({k: v for k, v in result.items()
                                 if k not in ("fig_json", "rows") and not isinstance(v, list)})

            elif event == "step_retry":
                status_slot.warning(f"Retrying step {data.get('step', '?')} with adjusted parameters…")

            elif event == "reflection":
                action = data.get("action", "continue")
                reason = data.get("reason", "")
                status_slot.info(f"**{action}** — {reason}")

            elif event == "synthesis":
                status_slot.empty()

        mem_inst = Memory()
        with st.spinner("Running autonomous analysis…"):
            out = run_autonomous(
                goal=goal.strip(),
                db_path=st.session_state.db_path,
                memory=mem_inst,
                on_update=_update,
            )

        status_slot.empty()
        st.divider()

        st.subheader("Executive summary")
        md(out.get("summary", "No summary generated."))

        for fj in out.get("charts", []):
            st.plotly_chart(pio.from_json(fj), use_container_width=True)

        if out.get("report_path"):
            with open(out["report_path"], "rb") as f:
                st.download_button("Download PDF report", data=f,
                                   file_name=os.path.basename(out["report_path"]),
                                   mime="application/pdf")
