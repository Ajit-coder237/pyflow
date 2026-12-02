from __future__ import annotations

import csv
import random
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))

st.set_page_config(
    page_title="PyFlow — An inspectable Python data engine",
    page_icon="P",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {
  --paper:#f5f5f1; --white:#fff; --ink:#17222e; --muted:#64717c;
  --line:#dfe3df; --blue:#2458d3; --blue-dark:#183e9d; --mint:#bde9d8;
  --navy:#111d2a; --soft:#edf1f7; --orange:#c56a36;
}
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
.stApp { background:var(--paper); }
.block-container { max-width:1160px; padding:1.2rem 2.2rem 4rem; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility:hidden; height:0; }
h1,h2,h3 { font-family:'Manrope',sans-serif; color:var(--ink); letter-spacing:-.045em; }
h1 { font-size:clamp(2.5rem,5vw,4.5rem)!important; line-height:1.02!important; font-weight:800!important; }
h2 { font-size:2rem!important; font-weight:750!important; margin-top:.4rem!important; }
h3 { font-size:1.08rem!important; font-weight:750!important; letter-spacing:-.025em; }
p,li { color:#42505d; line-height:1.65; }
a { color:var(--blue)!important; text-decoration:none; }
a:hover { text-decoration:underline; }
hr { border-color:var(--line)!important; margin:1.5rem 0!important; }
[data-testid="stRadio"] > label { display:none; }
div[role="radiogroup"] { gap:.35rem; }
div[role="radiogroup"] label {
  background:transparent; border:1px solid transparent; border-radius:5px;
  padding:.42rem .78rem; color:#465361; font-size:.86rem; font-weight:600;
}
div[role="radiogroup"] label:has(input:checked) {
  background:#e6ebf6; border-color:#cbd6ed; color:#1e49aa;
}
div[role="radiogroup"] label p { color:inherit!important; }
.stButton > button {
  background:var(--blue); color:white; border:1px solid var(--blue);
  border-radius:5px; padding:.62rem 1.15rem; font-weight:700;
  min-height:2.7rem; transition:background .15s ease;
}
.stButton > button:hover { background:var(--blue-dark); border-color:var(--blue-dark); color:white; }
.stButton > button:focus { box-shadow:0 0 0 2px var(--paper),0 0 0 4px var(--blue); }
[data-testid="stSelectbox"], [data-testid="stSlider"], [data-testid="stSelectSlider"] { padding-top:.15rem; }
[data-testid="stMetric"] {
  background:var(--white); border:1px solid var(--line); border-radius:6px;
  padding:1rem 1.05rem; box-shadow:none;
}
[data-testid="stMetricLabel"] { color:var(--muted); font-size:.76rem; font-weight:700; text-transform:uppercase; letter-spacing:.07em; }
[data-testid="stMetricValue"] { color:var(--ink); font-family:'Manrope'; font-weight:800; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--line); border-radius:6px; overflow:hidden; }
[data-testid="stCode"] { border:1px solid var(--line); border-radius:6px; }
.stAlert { border-radius:5px; }
.kicker { font:500 .7rem 'DM Mono',monospace; text-transform:uppercase; letter-spacing:.13em; color:var(--blue); }
.masthead { display:flex; align-items:center; justify-content:space-between; padding:.3rem 0 .9rem; border-bottom:1px solid var(--line); margin-bottom:1.15rem; }
.brand { display:flex; align-items:center; gap:.65rem; font:800 1.1rem 'Manrope'; letter-spacing:-.05em; color:var(--ink); }
.brandmark { width:27px; height:27px; display:grid; place-items:center; background:var(--blue); color:white; border-radius:4px; font:700 .9rem 'DM Mono'; }
.mast-meta { color:#7a858d; font: .68rem 'DM Mono'; letter-spacing:.06em; text-transform:uppercase; }
.hero { background:var(--navy); color:white; border-radius:7px; padding:3.3rem 3.1rem; position:relative; overflow:hidden; }
.hero:after { content:""; position:absolute; width:340px; height:340px; border:1px solid #344354; border-radius:50%; right:-100px; top:-145px; box-shadow:0 0 0 38px rgba(255,255,255,.018),0 0 0 78px rgba(255,255,255,.018); }
.hero .kicker { color:var(--mint); }
.hero h1 { color:white!important; max-width:720px; margin:.9rem 0 1rem; }
.hero p { color:#c4ced7; font-size:1.05rem; max-width:680px; }
.hero .hero-foot { margin-top:2rem; color:#91a0ae; font: .68rem 'DM Mono'; letter-spacing:.08em; text-transform:uppercase; }
.hero-aside { border-left:1px solid #3b4855; padding-left:1.3rem; margin-top:1rem; }
.hero-aside strong { display:block; font:700 2rem 'Manrope'; color:#fff; letter-spacing:-.05em; }
.hero-aside span { display:block; color:#aab7c3; font-size:.78rem; margin:.1rem 0 1.2rem; }
.section-head { display:flex; justify-content:space-between; align-items:end; gap:1rem; border-bottom:1px solid var(--line); padding-bottom:.7rem; margin:2.6rem 0 1.2rem; }
.section-head small { font: .68rem 'DM Mono'; color:#8a949b; letter-spacing:.08em; }
.section-head h2 { margin:0!important; }
.statline { display:grid; grid-template-columns:repeat(4,1fr); background:white; border:1px solid var(--line); border-radius:6px; margin:1.1rem 0 2rem; }
.stat { padding:1.1rem 1.25rem; border-right:1px solid var(--line); }
.stat:last-child { border:0; }
.stat b { display:block; color:var(--blue); font:800 1.65rem 'Manrope'; letter-spacing:-.06em; }
.stat span { display:block; color:#687580; font-size:.75rem; margin-top:.15rem; }
.rule { height:1px; background:var(--line); margin:1rem 0; }
.feature { background:white; border:1px solid var(--line); border-radius:6px; padding:1.25rem; min-height:150px; }
.feature .num { color:var(--blue); font: .7rem 'DM Mono'; }
.feature h3 { margin:.7rem 0 .35rem; }
.feature p { font-size:.88rem; margin:0; }
.flow { display:flex; align-items:stretch; gap:.4rem; flex-wrap:wrap; margin:1rem 0; }
.flow-node { background:white; border:1px solid var(--line); border-radius:5px; padding:.8rem .9rem; flex:1 1 130px; min-width:110px; }
.flow-node b { display:block; font:700 .83rem 'Manrope'; color:var(--ink); }
.flow-node small { display:block; font-size:.72rem; color:#78838b; margin-top:.2rem; }
.flow-arrow { display:flex; align-items:center; color:var(--blue); font-size:1.1rem; padding:0 .1rem; }
.dark-band { background:#e9edf2; border-left:3px solid var(--blue); padding:1rem 1.2rem; border-radius:0 5px 5px 0; }
.dark-band p { margin:0; font-size:.9rem; }
.code-label { font: .67rem 'DM Mono'; text-transform:uppercase; color:#7b8791; letter-spacing:.1em; }
.pill { display:inline-block; padding:.24rem .5rem; border:1px solid #d4dce8; border-radius:3px; color:#3157a4; font: .66rem 'DM Mono'; margin:.15rem .2rem .15rem 0; }
.footer { border-top:1px solid var(--line); padding-top:1rem; margin-top:3rem; display:flex; justify-content:space-between; color:#87919a; font:.68rem 'DM Mono'; }
@media(max-width:750px) {
 .block-container { padding-left:1rem; padding-right:1rem; }
 .hero { padding:2rem 1.4rem; }
 .statline { grid-template-columns:repeat(2,1fr); }
 .stat:nth-child(2) { border-right:0; }
 .stat:nth-child(-n+2) { border-bottom:1px solid var(--line); }
}

/* Contrast corrections: keep navigation and light-surface text readable. */
div[role="radiogroup"] label,
div[role="radiogroup"] label p,
div[role="radiogroup"] label span,
[data-testid="stRadio"] div[role="radiogroup"] label *,
[data-testid="stRadio"] div[role="radiogroup"] label p {
  color: #344253 !important;
  opacity: 1 !important;
}
div[role="radiogroup"] label:has(input:checked),
div[role="radiogroup"] label:has(input:checked) *,
[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) * {
  color: #173f9e !important;
}
div[role="radiogroup"] label:has(input:checked) {
  background: #e5ecfa !important;
  border-color: #b9cbed !important;
}
div[role="radiogroup"] label:hover,
div[role="radiogroup"] label:hover * {
  color: #173f9e !important;
}
.hero-aside {
  border-left-color: #9aa8b8;
}
.hero-aside .kicker {
  color: #2458d3 !important;
}
.hero-aside strong {
  color: #17222e !important;
}
.hero-aside span {
  color: #64717c !important;
}
.section-head small,
.mast-meta,
.code-label,
.footer {
  color: #65717c !important;
}
.stat span,
.feature p,
p, li {
  color: #42505d;
}

/* Strong heading contrast on the light application surfaces. */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6,
.stApp [data-testid="stMarkdownContainer"] h1,
.stApp [data-testid="stMarkdownContainer"] h2,
.stApp [data-testid="stMarkdownContainer"] h3,
.stApp [data-testid="stHeadingWithActionElements"] h1,
.stApp [data-testid="stHeadingWithActionElements"] h2,
.stApp [data-testid="stHeadingWithActionElements"] h3 {
  color: #17222e !important;
  opacity: 1 !important;
}
/* The overview hero is intentionally dark and keeps its white headline. */
.stApp .hero h1 {
  color: #ffffff !important;
}

</style>
""",
    unsafe_allow_html=True,
)


def section(kicker: str, title: str, number: str | None = None):
    right = f"<small>{number}</small>" if number else ""
    st.markdown(
        f'<div class="section-head"><div><div class="kicker">{kicker}</div><h2>{title}</h2></div>{right}</div>',
        unsafe_allow_html=True,
    )


def feature(num: str, title: str, body: str):
    st.markdown(
        f'<div class="feature"><div class="num">{num}</div><h3>{title}</h3><p>{body}</p></div>',
        unsafe_allow_html=True,
    )


def run_demo(n: int, workers: int, fraction: float):
    from pyflow import DataFrame, Executor, PyFlowConfig

    rng = random.Random(41)
    regions = ["North", "South", "East", "West"]
    with tempfile.TemporaryDirectory(prefix="pyflow_showcase_") as tmp:
        path = Path(tmp) / "orders.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["order_id", "user_id", "region", "amount"])
            writer.writeheader()
            for i in range(n):
                writer.writerow(
                    {
                        "order_id": i + 1,
                        "user_id": rng.randint(1, max(20, n // 8)),
                        "region": regions[rng.randrange(4)],
                        "amount": round(rng.uniform(10, 1200), 2),
                    }
                )

        config = PyFlowConfig(
            n_workers=workers,
            use_processes=False,
            chunk_size=2048,
            memory_budget_bytes=256 << 20,
            adaptive=True,
            preflight_enabled=True,
            preflight_sample_fraction=fraction,
            preflight_block_on_uncertain=True,
            preflight_require_sizing=True,
        )
        frame = DataFrame.read_csv(str(path), config=config)
        query = (
            frame.filter(frame["amount"] > 50)
            .groupby("region")
            .agg(order_count=("*", "count"), revenue=("amount", "sum"))
            .sort("revenue", ascending=False)
            .limit(4)
        )
        started = time.perf_counter()
        with Executor(config=config) as engine:
            preflight = engine.preflight(query._plan)
            plan = engine.explain(query._plan)
            rows = query.collect(engine)  # eval() reuses the report and enforces the gate
            stats = list(engine.stats)
        elapsed = time.perf_counter() - started
        return rows, preflight, plan, stats, elapsed


st.markdown(
    """
<div class="masthead">
  <div class="brand"><span class="brandmark">P</span> pyflow</div>
  <div class="mast-meta">Python data engine&nbsp;&nbsp; / &nbsp;&nbsp;Engineering preview</div>
</div>
""",
    unsafe_allow_html=True,
)

pages = [
    "Overview",
    "Live demo",
    "Data workbench",
    "PyFlow MLlib",
    "Architecture",
    "Benchmarks",
    "Preflight",
    "Codebase",
]
page = st.radio("Sections", pages, horizontal=True, label_visibility="collapsed")
st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

if page == "Overview":
    left, right = st.columns([5, 1.7], gap="large")
    with left:
        st.markdown(
            """
<div class="hero">
  <div class="kicker">An inspectable data engine, written in Python</div>
  <h1>Make the execution<br>engine visible.</h1>
  <p>PyFlow is a lazy DataFrame engine built to explore the mechanics behind modern data systems:
  query planning, shuffle, skew handling, memory budgets and fault recovery.</p>
  <div class="hero-foot">Lazy plans &nbsp;·&nbsp; Adaptive execution &nbsp;·&nbsp; Measured trade-offs</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
<div class="hero-aside">
  <div class="kicker">Project focus</div>
  <strong>01</strong><span>Understand the plan</span>
  <strong>02</strong><span>Adapt the execution</span>
  <strong>03</strong><span>Measure the result</span>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown(
        """
<div class="statline">
 <div class="stat"><b>3.47×</b><span>4-worker group-by speedup</span></div>
 <div class="stat"><b>4.41×</b><span>4-worker skew-join speedup</span></div>
 <div class="stat"><b>52%</b><span>lower peak RSS at 16 MB budget</span></div>
 <div class="stat"><b>3.14×</b><span>Top-N vs full external sort</span></div>
</div>
""",
        unsafe_allow_html=True,
    )

    section("The idea", "A small engine. Real systems problems.", "PYFLOW / 0.3")
    cols = st.columns(3, gap="medium")
    with cols[0]:
        feature(
            "01 / PLAN",
            "Describe the work",
            "A lazy DataFrame API builds a logical plan that can be inspected and rewritten before execution.",
        )
    with cols[1]:
        feature(
            "02 / EXECUTE",
            "Move data deliberately",
            "Streaming narrow operations, hash exchange, adaptive reduce partitions and disk-backed spill.",
        )
    with cols[2]:
        feature(
            "03 / CONTROL",
            "Recover and observe",
            "Thread, process and TCP workers with bounded retries, stage statistics and preflight inspection.",
        )

    section("Positioning", "What PyFlow is — and is not")
    st.markdown(
        """
<div class="dark-band"><p><b>PyFlow is an engineering and research project</b> for implementing and measuring execution-engine mechanisms in a compact, inspectable Python codebase. It is not claimed to outperform mature vectorised engines. The current published comparison shows where PyFlow saves memory, where Python object overhead costs more, and where adaptive execution helps.</p></div>
""",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="footer"><span>PYFLOW · ENGINEERING SHOWCASE</span><span>Open-source project · Python</span></div>',
        unsafe_allow_html=True,
    )

elif page == "Live demo":
    st.markdown('<div class="kicker">Interactive experiment / 01</div>', unsafe_allow_html=True)
    st.title("Run a query.")
    st.write(
        "Generate a reproducible orders dataset, inspect its preflight report, then execute a lazy query with PyFlow. The timing below is measured on this machine, not a published benchmark."
    )
    section("Workload controls", "Choose the experiment")
    a, b, c = st.columns([1.2, 1, 1])
    with a:
        row_count = st.select_slider(
            "Input rows", options=[1000, 5000, 10000, 25000, 50000], value=10000
        )
    with b:
        workers = st.selectbox("Thread workers", [1, 2, 4], index=0)
    with c:
        sample = st.selectbox(
            "Preflight sample", [0.01, 0.02, 0.05, 0.1], index=2, format_func=lambda x: f"{x:.0%}"
        )
    st.markdown(
        '<div class="code-label">Query pipeline</div><div class="flow">'
        '<div class="flow-node"><b>Read CSV</b><small>Generated orders</small></div><div class="flow-arrow">→</div>'
        '<div class="flow-node"><b>Filter</b><small>amount &gt; 50</small></div><div class="flow-arrow">→</div>'
        '<div class="flow-node"><b>Group by</b><small>region</small></div><div class="flow-arrow">→</div>'
        '<div class="flow-node"><b>Aggregate</b><small>count + revenue</small></div><div class="flow-arrow">→</div>'
        '<div class="flow-node"><b>Top 4</b><small>sort by revenue</small></div></div>',
        unsafe_allow_html=True,
    )
    if st.button("Run PyFlow query", type="primary", use_container_width=False):
        with st.spinner("Generating input, running preflight and executing the plan…"):
            try:
                st.session_state["pyflow_demo_result"] = run_demo(row_count, workers, sample)
                st.session_state["pyflow_demo_meta"] = (row_count, workers, sample)
                st.session_state.pop("pyflow_demo_error", None)
            except Exception as exc:
                st.session_state["pyflow_demo_error"] = f"{type(exc).__name__}: {exc}"
                if getattr(exc, "report", None) is not None:
                    st.session_state["pyflow_demo_blocked_report"] = exc.report
    if st.session_state.get("pyflow_demo_error"):
        st.error(st.session_state["pyflow_demo_error"])
    demo_blocked_report = st.session_state.get("pyflow_demo_blocked_report")
    if demo_blocked_report is not None:
        st.code(demo_blocked_report.summary(), language="text")
        if demo_blocked_report.ai_insights:
            st.write(demo_blocked_report.ai_insights)
        elif st.button("Ask AI Auditor to explain this block", key="audit_demo_block"):
            try:
                from pyflow.ai_auditor import run_ai_audit

                with st.spinner("Running the optional local AI auditor..."):
                    demo_blocked_report.ai_insights = run_ai_audit(demo_blocked_report)
                st.session_state["pyflow_demo_blocked_report"] = demo_blocked_report
                st.rerun()
            except Exception as exc:
                st.warning(f"AI audit unavailable: {type(exc).__name__}: {exc}")
    if "pyflow_demo_result" in st.session_state:
        rows, report, plan, stats, elapsed = st.session_state["pyflow_demo_result"]
        used_rows, used_workers, used_sample = st.session_state["pyflow_demo_meta"]
        section("Execution result", "What the engine returned")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Input rows", f"{used_rows:,}")
        m2.metric("Output groups", str(len(rows)))
        m3.metric("Workers", str(used_workers))
        m4.metric("Observed time", f"{elapsed:.3f} s")
        st.markdown("#### Query output")
        st.dataframe(rows, use_container_width=True, hide_index=True)
        tab_plan, tab_preflight, tab_stats = st.tabs(
            ["Optimized plan", "Preflight report", "Stage statistics"]
        )
        with tab_plan:
            st.caption("Plan produced by PyFlow's explain interface.")
            st.code(str(plan), language="text")
        with tab_preflight:
            st.caption(f"Preflight summary ({used_sample:.0%} sample)")
            st.code(report.summary(), language="text")
            if report.ai_insights:
                st.markdown("#### AI auditor findings")
                st.write(report.ai_insights)
            elif st.button("Run optional local AI audit", key="run_demo_ai_audit"):
                try:
                    from pyflow.ai_auditor import run_ai_audit

                    with st.spinner("Loading the optional local AI auditor..."):
                        report.ai_insights = run_ai_audit(report)
                    st.session_state["pyflow_demo_result"] = (
                        rows, report, plan, stats, elapsed
                    )
                    st.rerun()
                except Exception as exc:
                    st.warning(
                        f"AI audit is unavailable in this environment: {type(exc).__name__}: {exc}"
                    )
        with tab_stats:
            if stats:
                st.dataframe(stats, use_container_width=True, hide_index=True)
            else:
                st.info("This query did not emit stage-stat records.")
        st.caption(
            "The timer covers query execution after preflight. Re-run under the same settings for a repeat observation; results vary with machine load."
        )


elif page == "Data workbench":
    st.markdown('<div class="kicker">Bring your own data / 02</div>', unsafe_allow_html=True)
    st.title("Validate. Process. Inspect.")
    st.write(
        "Upload a small CSV, inspect its quality, then execute a real group-by aggregation with PyFlow. Uploads are processed temporarily and are not retained."
    )
    from workbench import MAX_UPLOAD_BYTES, MAX_ROWS, execute_csv_pipeline, validate_csv_bytes

    uploaded = st.file_uploader(
        "Choose a CSV file", type=["csv"], help="UTF-8 CSV; maximum 5 MiB and 50,000 data rows."
    )
    if uploaded is not None:
        try:
            payload = uploaded.getvalue()
            validation = validate_csv_bytes(payload)
            st.session_state["pyflow_upload_bytes"] = payload
            st.session_state["pyflow_upload_name"] = uploaded.name
            st.session_state["pyflow_upload_validation"] = validation
            st.success(
                f"Validated {validation['row_count']:,} rows | {validation['column_count']} columns."
            )
        except (ValueError, UnicodeError) as exc:
            st.session_state.pop("pyflow_upload_bytes", None)
            st.session_state.pop("pyflow_upload_validation", None)
            st.error(str(exc))

    validation = st.session_state.get("pyflow_upload_validation")
    payload = st.session_state.get("pyflow_upload_bytes")
    if validation and payload:
        section("01 / Data quality", "What is inside this file")
        a, b, c, d = st.columns(4)
        a.metric("Rows", f"{validation['row_count']:,}")
        b.metric("Columns", validation["column_count"])
        c.metric("Missing cells", f"{validation['missing_cells']:,}")
        d.metric("Duplicate rows", f"{validation['duplicate_rows']:,}")
        st.dataframe(validation["schema"], use_container_width=True, hide_index=True)
        if validation["warnings"]:
            for warning in validation["warnings"]:
                st.warning(warning)
        else:
            st.success("No missing values or duplicate rows detected by the validation pass.")
        with st.expander("Preview uploaded data", expanded=False):
            st.dataframe(validation["preview"], use_container_width=True, hide_index=True)

        numeric_columns = [
            item["column"]
            for item in validation["schema"]
            if item["inferred_type"] in ("int", "float")
        ]
        all_columns = validation["columns"]
        if not numeric_columns:
            st.error(
                "No numeric column was detected. The validation report is available, but this aggregation requires a numeric column."
            )
        elif len(all_columns) < 2:
            st.error("At least two columns are required: one grouping key and one numeric value.")
        else:
            section("02 / PyFlow pipeline", "Configure the actual execution")
            left, right, third = st.columns(3)
            group_options = [c for c in all_columns if c not in numeric_columns] or all_columns
            with left:
                group_column = st.selectbox("Group by", group_options, key="upload_group")
            with right:
                value_column = st.selectbox(
                    "Aggregate numeric column", numeric_columns, key="upload_value"
                )
            with third:
                workers = st.selectbox("Thread workers", [1, 2, 4], index=0, key="upload_workers")
            if group_column == value_column:
                st.warning("Select different grouping and numeric columns.")
            run = st.button(
                "Execute with PyFlow", type="primary", disabled=(group_column == value_column)
            )
            if run:
                st.session_state.pop("pyflow_upload_blocked_report", None)
                try:
                    with st.spinner("Running preflight before submitting the PyFlow query..."):
                        result = execute_csv_pipeline(
                            payload,
                            group_column=group_column,
                            value_column=value_column,
                            workers=workers,
                        )
                    st.session_state["pyflow_upload_result"] = result
                    st.session_state["pyflow_upload_result_key"] = (
                        st.session_state.get("pyflow_upload_name"),
                        group_column,
                        value_column,
                        workers,
                    )
                except Exception as exc:
                    st.session_state.pop("pyflow_upload_result", None)
                    if getattr(exc, "report", None) is not None:
                        st.session_state["pyflow_upload_blocked_report"] = exc.report
                    st.error(f"{type(exc).__name__}: {exc}")

        blocked_report = st.session_state.get("pyflow_upload_blocked_report")
        if blocked_report is not None:
            st.warning("PyFlow did not submit the full job because preflight found a blocking issue.")
            st.code(blocked_report.summary(), language="text")
            if blocked_report.ai_insights:
                st.write(blocked_report.ai_insights)
            elif st.button("Ask AI Auditor to explain this block", key="audit_upload_block"):
                try:
                    from pyflow.ai_auditor import run_ai_audit

                    with st.spinner("Running the optional local AI auditor..."):
                        blocked_report.ai_insights = run_ai_audit(blocked_report)
                    st.session_state["pyflow_upload_blocked_report"] = blocked_report
                    st.rerun()
                except Exception as exc:
                    st.warning(f"AI audit unavailable: {type(exc).__name__}: {exc}")

        result = st.session_state.get("pyflow_upload_result")
        if result and st.session_state.get("pyflow_upload_result_key", (None,))[
            0
        ] == st.session_state.get("pyflow_upload_name"):
            section("03 / Execution evidence", "Results returned by the PyFlow engine")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Input rows", f"{result['input_rows']:,}")
            m2.metric("Output groups", f"{len(result['rows']):,}")
            m3.metric("Observed time", f"{result['elapsed_seconds']:.3f} s")
            m4.metric("Python heap peak", f"{result['python_peak_bytes'] / (1024 * 1024):.1f} MiB")
            st.caption(
                f"Engine: {result['engine']} | {result['execution_mode']} | {result['workers']} worker(s) | chunk size {result['chunk_size']:,}. Heap peak is tracemalloc, not process RSS."
            )
            st.markdown("#### Aggregated output")
            st.dataframe(result["rows"], use_container_width=True, hide_index=True)
            t1, t2, t3 = st.tabs(["Optimized plan", "Preflight", "Stage statistics"])
            with t1:
                st.code(str(result["optimized_plan"]), language="text")
            with t2:
                st.code(str(result["preflight"]), language="text")
                audit_report = result.get("preflight_report")
                if audit_report is not None and audit_report.ai_insights:
                    st.markdown("#### AI auditor findings")
                    st.write(audit_report.ai_insights)
                elif audit_report is not None and st.button(
                    "Run optional local AI audit", key="run_upload_ai_audit"
                ):
                    try:
                        from pyflow.ai_auditor import run_ai_audit

                        with st.spinner("Loading the optional local AI auditor..."):
                            audit_report.ai_insights = run_ai_audit(audit_report)
                        result["preflight_report"] = audit_report
                        st.session_state["pyflow_upload_result"] = result
                        st.rerun()
                    except Exception as exc:
                        st.warning(
                            f"AI audit is unavailable in this environment: {type(exc).__name__}: {exc}"
                        )
            with t3:
                if result["stage_stats"]:
                    st.dataframe(result["stage_stats"], use_container_width=True, hide_index=True)
                else:
                    st.info("No stage-stat records were emitted for this query.")
            st.caption(
                "The validation pass uses Python's standard CSV parser. Filtering, grouping, aggregation, sorting and collection are executed by PyFlow. Timing is a single live observation, not a comparative benchmark."
            )
        st.caption(
            f"Safety limits: {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB upload | {MAX_ROWS:,} rows | temporary local processing only."
        )

elif page == "PyFlow MLlib":
    st.markdown('<div class="kicker">Distributed machine learning / 03</div>', unsafe_allow_html=True)
    st.title("Train a Random Forest.")
    st.write(
        "PyFlow MLlib 0.1 trains independent CART trees as tasks on PyFlow's own scheduler, "
        "then combines them into a Random Forest classifier."
    )
    from ml_workbench import run_random_forest_demo

    section("Training controls", "Configure the experiment")
    a, b, c, d = st.columns(4)
    with a:
        ml_rows = st.selectbox("Dataset rows", [200, 500, 1000], index=1, key="ml_rows")
    with b:
        ml_workers = st.selectbox("PyFlow workers", [1, 2, 4], index=1, key="ml_workers")
    with c:
        ml_trees = st.selectbox("Decision trees", [8, 16, 32, 48], index=1, key="ml_trees")
    with d:
        ml_depth = st.selectbox("Maximum tree depth", [3, 5, 6, 8, 10], index=2, key="ml_depth")

    st.markdown(
        '<div class="dark-band"><p><b>Execution model:</b> PyFlow scans and collects the bounded training dataset, '
        'then dispatches one independent tree-training task per estimator to its existing worker scheduler. '
        'This first release demonstrates tree-level parallelism; partitioned out-of-core model training is a later milestone.</p></div>',
        unsafe_allow_html=True,
    )
    if st.button("Train Random Forest with PyFlow", type="primary", key="train_pyflow_rf"):
        st.session_state.pop("pyflow_rf_blocked_report", None)
        try:
            with st.spinner("Running preflight, distributing tree-training tasks and evaluating the model..."):
                st.session_state["pyflow_rf_result"] = run_random_forest_demo(
                    rows=ml_rows,
                    workers=ml_workers,
                    n_estimators=ml_trees,
                    max_depth=ml_depth,
                )
            st.session_state.pop("pyflow_rf_error", None)
        except Exception as exc:
            st.session_state["pyflow_rf_error"] = f"{type(exc).__name__}: {exc}"
            if getattr(exc, "report", None) is not None:
                st.session_state["pyflow_rf_blocked_report"] = exc.report
            st.session_state.pop("pyflow_rf_result", None)

    if st.session_state.get("pyflow_rf_error"):
        st.error(st.session_state["pyflow_rf_error"])
    rf_blocked_report = st.session_state.get("pyflow_rf_blocked_report")
    if rf_blocked_report is not None:
        st.code(rf_blocked_report.summary(), language="text")
        if rf_blocked_report.ai_insights:
            st.write(rf_blocked_report.ai_insights)
        elif st.button("Ask AI Auditor to explain this block", key="audit_rf_block"):
            try:
                from pyflow.ai_auditor import run_ai_audit

                with st.spinner("Running the optional local AI auditor..."):
                    rf_blocked_report.ai_insights = run_ai_audit(rf_blocked_report)
                st.session_state["pyflow_rf_blocked_report"] = rf_blocked_report
                st.rerun()
            except Exception as exc:
                st.warning(f"AI audit unavailable: {type(exc).__name__}: {exc}")
    result = st.session_state.get("pyflow_rf_result")
    if result:
        section("Model results", "Measured output from this run")
        metrics = result["metrics"]
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        b.metric("Precision (macro)", f"{metrics['precision_macro']:.1%}")
        c.metric("Recall (macro)", f"{metrics['recall_macro']:.1%}")
        d.metric("F1 (macro)", f"{metrics['f1_macro']:.1%}")
        summary = result["training_summary"]
        a, b, c, d = st.columns(4)
        a.metric("Trees trained", summary["trees"])
        b.metric("Training tasks", summary["training_tasks"])
        c.metric("Scheduler workers", summary["workers"])
        d.metric("Training + prediction", f"{result['elapsed_seconds']:.3f} s")
        st.caption(
            f"{summary['training_rows']:,} training rows | {summary['test_rows']:,} held-out rows | "
            f"{result['rows']:,} total records | {result['engine']} | {result['execution_mode']}."
        )
        tab_metrics, tab_importance, tab_predictions, tab_preflight = st.tabs(
            ["Evaluation", "Feature importance", "Predictions", "Preflight"]
        )
        with tab_metrics:
            st.write("Confusion matrix (actual rows | predicted columns)")
            labels = metrics["labels"]
            st.dataframe(
                pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels),
                use_container_width=True,
            )
            st.json(
                {
                    "accuracy": metrics["accuracy"],
                    "precision_macro": metrics["precision_macro"],
                    "recall_macro": metrics["recall_macro"],
                    "f1_macro": metrics["f1_macro"],
                    "support": metrics["support"],
                }
            )
        with tab_importance:
            importance = pd.DataFrame(
                [
                    {"Feature": name, "Importance": value}
                    for name, value in result["feature_importances"].items()
                ]
            ).sort_values("Importance", ascending=False)
            st.bar_chart(importance, x="Feature", y="Importance")
            st.dataframe(importance, use_container_width=True, hide_index=True)
        with tab_predictions:
            st.dataframe(result["predictions"], use_container_width=True, hide_index=True)
        with tab_preflight:
            report = result["preflight_report"]
            st.code(report.summary(), language="text")
            if report.ai_insights:
                st.markdown("#### AI auditor findings")
                st.write(report.ai_insights)
            elif st.button("Run optional local AI audit", key="run_rf_ai_audit"):
                try:
                    from pyflow.ai_auditor import run_ai_audit

                    with st.spinner("Loading the optional local AI auditor..."):
                        report.ai_insights = run_ai_audit(report)
                    st.session_state["pyflow_rf_result"] = result
                    st.rerun()
                except Exception as exc:
                    st.warning(
                        f"AI audit is unavailable in this environment: {type(exc).__name__}: {exc}"
                    )

elif page == "Architecture":
    st.markdown('<div class="kicker">System design / 02</div>', unsafe_allow_html=True)
    st.title("From a Python expression to distributed work.")
    st.write(
        "The public API describes a computation. The planner rewrites it. The scheduler executes stages and the engine adapts to observed partition sizes."
    )
    section("Execution lifecycle", "The path through PyFlow")
    st.markdown(
        """
<div class="flow">
 <div class="flow-node"><b>DataFrame API</b><small>Lazy transformations</small></div><div class="flow-arrow">→</div>
 <div class="flow-node"><b>Logical plan</b><small>PlanNode DAG</small></div><div class="flow-arrow">→</div>
 <div class="flow-node"><b>Optimizer</b><small>Rule-based rewrites</small></div><div class="flow-arrow">→</div>
 <div class="flow-node"><b>Stage planner</b><small>Narrow / wide boundary</small></div><div class="flow-arrow">→</div>
 <div class="flow-node"><b>Scheduler</b><small>Threads / processes / TCP</small></div>
</div>
<div class="flow">
 <div class="flow-node"><b>Scan</b><small>CSV byte ranges</small></div><div class="flow-arrow">→</div>
 <div class="flow-node"><b>Map</b><small>Streaming task pipeline</small></div><div class="flow-arrow">→</div>
 <div class="flow-node"><b>Shuffle</b><small>Hash partition exchange</small></div><div class="flow-arrow">→</div>
 <div class="flow-node"><b>Adaptive reduce</b><small>Coalesce / split / spill</small></div><div class="flow-arrow">→</div>
 <div class="flow-node"><b>Result</b><small>Collect / write</small></div>
</div>
""",
        unsafe_allow_html=True,
    )
    section("Execution model", "Two kinds of work")
    a, b = st.columns(2)
    with a:
        feature(
            "NARROW / PIPELINED",
            "Keep it moving",
            "Filters, projections and row-wise transformations can be fused into streaming tasks. The engine avoids materialising every intermediate result.",
        )
    with b:
        feature(
            "WIDE / SHUFFLE",
            "Exchange by key",
            "Group-by, joins and repartitioning require data exchange. Map tasks write buckets; reduce tasks consume the corresponding partitions.",
        )
    section("Adaptation", "Decisions informed by runtime evidence")
    a, b, c = st.columns(3)
    with a:
        feature(
            "01",
            "Coalesce",
            "Combine small adjacent shuffle buckets to avoid scheduling large numbers of tiny reduce tasks.",
        )
    with b:
        feature(
            "02",
            "Split skew",
            "Break oversized join-side blocks and replicate the counterpart where the join strategy permits.",
        )
    with c:
        feature(
            "03",
            "Spill",
            "Move partition state to disk and process bounded sub-buckets when in-memory working sets exceed the configured target.",
        )
    st.markdown(
        '<div class="dark-band"><p><b>Recovery path:</b> bounded task retries, process-pool rebuild after worker loss, and TCP worker re-queueing. The current remote-worker validation is loopback-based; it is not a claim of production-hardened networking.</p></div>',
        unsafe_allow_html=True,
    )

elif page == "Benchmarks":
    st.markdown('<div class="kicker">Experimental results / 03</div>', unsafe_allow_html=True)
    st.title("Measure the mechanisms.")
    st.write(
        "Published results from the repository's benchmark notes. Each experiment is tied to its own machine and workload; numbers from different suites should not be combined."
    )
    section(
        "Scaling study",
        "Multi-core process execution",
        "8-CPU WINDOWS · PYTHON 3.13.5 · 300K ROWS · ONE RUN",
    )
    l, r = st.columns(2)
    with l:
        st.markdown("#### High-cardinality group-by")
        st.bar_chart(
            pd.DataFrame(
                {
                    "Workers": ["1 worker", "2 workers", "4 workers", "8 workers"],
                    "Wall time (s)": [70.41, 38.29, 20.27, 21.16],
                }
            ),
            x="Workers",
            y="Wall time (s)",
            y_label="Seconds",
        )
        st.caption("70.41 s → 20.27 s at 4 workers · 3.47× speedup")
    with r:
        st.markdown("#### Skewed join")
        st.bar_chart(
            pd.DataFrame(
                {
                    "Workers": ["1 worker", "2 workers", "4 workers", "8 workers"],
                    "Wall time (s)": [18.04, 4.52, 4.09, 4.31],
                }
            ),
            x="Workers",
            y="Wall time (s)",
            y_label="Seconds",
        )
        st.caption("18.04 s → 4.09 s at 4 workers · 4.41× speedup")
    st.markdown(
        "The 8-worker results flatten: process serialisation, IPC and contention offset additional parallelism."
    )
    section("Mechanism-level evidence", "Before and after")
    st.dataframe(
        [
            {
                "Experiment": "Adaptive coalescing · tiny group-by",
                "Baseline": "200 tasks · 42 ms",
                "Adaptive": "1 task · 4 ms",
            },
            {
                "Experiment": "Skew join · longest reduce task CPU",
                "Baseline": "Static: 0.23 s",
                "Adaptive": "0.11 s",
            },
            {
                "Experiment": "Memory budget · peak RSS",
                "Baseline": "Unbounded: 250 MB",
                "Adaptive": "16 MB target: 120 MB",
            },
            {
                "Experiment": "Column pruning · runtime",
                "Baseline": "Off: 2.54 s",
                "Adaptive": "On: 1.47 s",
            },
            {
                "Experiment": "Top-N fusion · sort + limit 20",
                "Baseline": "Full sort: 5.49 s",
                "Adaptive": "Top-N: 1.75 s",
            },
        ],
        use_container_width=True,
        hide_index=True,
    )
    section(
        "Baseline comparison",
        "PyFlow, pandas and DuckDB",
        "1-VCPU LINUX VM · 4 GB RAM · PYTHON 3.12.3 · 1M ROWS × 9 COLUMNS",
    )
    st.dataframe(
        [
            {
                "Workload": "Scan + count",
                "PyFlow": "0.91 s / 54 MB",
                "pandas": "0.99 s / 250 MB",
                "DuckDB": "0.20 s / 130 MB",
            },
            {
                "Workload": "Filter + count",
                "PyFlow": "1.12 s / 55 MB",
                "pandas": "0.84 s / 250 MB",
                "DuckDB": "0.18 s / 131 MB",
            },
            {
                "Workload": "Group-by mean",
                "PyFlow": "1.46 s / 63 MB",
                "pandas": "1.02 s / 250 MB",
                "DuckDB": "0.29 s / 134 MB",
            },
            {
                "Workload": "1M distinct group-by",
                "PyFlow": "6.91 s / 447 MB",
                "pandas": "1.59 s / 246 MB",
                "DuckDB": "0.29 s / 164 MB",
            },
            {
                "Workload": "Join + group-by",
                "PyFlow": "2.90 s / 167 MB",
                "pandas": "1.11 s / 250 MB",
                "DuckDB": "0.26 s / 136 MB",
            },
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.markdown(
        '<div class="dark-band"><p><b>Interpretation:</b> PyFlow uses less memory on streaming scans because it does not load the whole file. High-cardinality Python aggregation has substantial object overhead. The project is about implementing and measuring execution mechanisms, not claiming a blanket speed advantage. Spark was not benchmarked.</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "[Read the full benchmark notes ↗](https://github.com/Ajit-coder237/pyflow/blob/main/docs/RESULTS.md)"
    )

elif page == "Preflight":
    st.markdown('<div class="kicker">Workload inspection / 04</div>', unsafe_allow_html=True)
    st.title("Inspect risk before execution.")
    st.write(
        "Preflight analyses the planned workload and samples input to provide an early view of resource requirements and potential execution hazards."
    )
    section("Preflight pipeline", "What happens before the full run")
    st.markdown(
        """
<div class="flow">
 <div class="flow-node"><b>Logical plan</b><small>Read operators and dependencies</small></div><div class="flow-arrow">→</div>
 <div class="flow-node"><b>Stage analysis</b><small>Find execution barriers</small></div><div class="flow-arrow">→</div>
 <div class="flow-node"><b>Schema / UDF checks</b><small>Inspect inputs and callables</small></div><div class="flow-arrow">→</div>
 <div class="flow-node"><b>Bounded sample</b><small>Estimate representative rows</small></div><div class="flow-arrow">→</div>
 <div class="flow-node"><b>Report</b><small>Risk and sizing guidance</small></div>
</div>
""",
        unsafe_allow_html=True,
    )
    a, b = st.columns(2)
    with a:
        feature(
            "STATIC",
            "Plan-aware checks",
            "Inspect operators, execution barriers, schema issues and user-defined functions without running the full workload.",
        )
    with b:
        feature(
            "SAMPLED",
            "Estimate from input",
            "Use a bounded, deterministic sample to estimate workload characteristics and surface a sizing verdict.",
        )
    st.markdown(
        '<div class="dark-band"><p><b>Execution gate:</b> when enabled, PyFlow performs static plan and schema checks, runs a bounded deterministic sample, and blocks full execution for known invalid inputs or resource estimates that exceed the configured budget. The optional AI auditor explains the evidence; it does not decide whether execution is allowed.</p></div>',
        unsafe_allow_html=True,
    )
elif page == "Codebase":
    st.markdown('<div class="kicker">Inside the repository / 05</div>', unsafe_allow_html=True)
    st.title("A modular codebase.")
    st.write(
        "The engine is divided by responsibility: public API, logical planning, optimisation, execution, scheduling, data movement and workload inspection."
    )
    modules = [
        (
            "dataframe.py",
            "Public API",
            "Constructors, lazy transformations, collect, explain and preflight entry points.",
        ),
        ("plan.py", "Logical model", "PlanNode types and relationships between operators."),
        (
            "optimizer.py",
            "Plan rewrites",
            "Predicate pushdown, projection folding and Top-N fusion.",
        ),
        (
            "executor.py",
            "Execution coordinator",
            "DAG evaluation, stage planning, adaptive shuffle and execution statistics.",
        ),
        (
            "tasks.py / chunk.py",
            "Task and data model",
            "Picklable task functions, chunks and partition structures.",
        ),
        (
            "scheduler.py",
            "Local scheduling",
            "Thread and process pools, task dispatch and retry behaviour.",
        ),
        (
            "distributed.py",
            "Remote scheduling",
            "TCP workers, framed messages and worker re-queueing.",
        ),
        (
            "config.py",
            "Runtime settings",
            "Worker count, chunk size, adaptive execution and memory budget.",
        ),
        (
            "preflight.py",
            "Workload inspection",
            "Static plan analysis, UDF inspection and sampled sizing.",
        ),
        ("io.py", "Input layer", "CSV byte-range reading, parsing and schema inference."),
        (
            "ai_auditor.py",
            "Optional AI review",
            "An optional explanation layer; it does not make execution decisions.",
        ),
    ]
    for start in range(0, len(modules), 2):
        left, right = st.columns(2, gap="medium")
        for col, item in zip((left, right), modules[start : start + 2]):
            name, role, description = item
            with col:
                st.markdown(
                    f'<div class="feature" style="min-height:122px;margin-bottom:.7rem">'
                    f'<div class="num">{role.upper()}</div><h3 style="font-family:DM Mono;font-size:.88rem">{name}</h3>'
                    f"<p>{description}</p></div>",
                    unsafe_allow_html=True,
                )
    section("API sketch", "A query stays lazy until collection")
    st.code(
        """from pyflow import DataFrame, Executor, PyFlowConfig

config = PyFlowConfig(
    n_workers=4,
    use_processes=True,
    adaptive=True,
    memory_budget_bytes=128 << 20,
)

orders = DataFrame.read_csv("orders.csv")
query = (
    orders.filter(orders["amount"] > 0)
          .groupby("region")
          .agg(total=("amount", "sum"))
          .sort("total", ascending=False)
          .limit(10)
)

with Executor(config=config) as engine:
    print(engine.explain(query._plan))
    result = query.collect(engine)
""",
        language="python",
    )
    st.markdown(
        "[GitHub repository ↗](https://github.com/Ajit-coder237/pyflow) &nbsp;·&nbsp; "
        "[Architecture notes ↗](https://github.com/Ajit-coder237/pyflow/blob/main/docs/ARCHITECTURE.md) &nbsp;·&nbsp; "
        "[Validation notes ↗](https://github.com/Ajit-coder237/pyflow/blob/main/docs/VALIDATION.md)"
    )

st.markdown(
    '<div class="footer"><span>PYFLOW · PYTHON DATA ENGINE</span><span>Engineering showcase · Preview build</span></div>',
    unsafe_allow_html=True,
)
