"""Fraud Ring Detection - Streamlit app (retrospective, window-based risk review)."""
from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend import input_validation as iv
from backend import ml_inference as mli
from backend import pipeline as pl
from backend.config import PROJECT_ROOT, load_config, model_path
from backend.viz import group_network_html

CFG = load_config()
THRESHOLD = float(CFG["threshold"])
SAMPLE_PATH = PROJECT_ROOT / "sample_data" / "sample_transactions.csv"

NAVY, BLUE_D, BLUE_M, BLUE_L = "#0A2647", "#144272", "#205295", "#2C74B3"
RED, AMBER, GREY = "#D64545", "#E8A33D", "#8DA2BE"

st.set_page_config(page_title="Fraud Ring Detection", page_icon=":material/shield:", layout="wide")

st.markdown(
    f"""
    <style>
      h1, h2, h3 {{ color: {NAVY}; letter-spacing: -0.01em; }}
      [data-testid="stMetric"] {{ border-left: 4px solid {BLUE_M}; }}
      [data-testid="stMetricLabel"] p {{ color: {BLUE_D}; font-weight: 600; }}
      .frd-banner {{ background:#FFF6E5; border-left:4px solid {AMBER}; padding:.6rem .9rem;
                    border-radius:6px; color:{NAVY}; font-size:.9rem; margin:.25rem 0 1rem 0; }}
      .frd-sub {{ color:{BLUE_D}; margin-top:-.6rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- helpers
def disclaimer():
    st.markdown(
        '<div class="frd-banner"><b>Review signals, not verdicts.</b> Scores prioritise accounts '
        "and groups for human review. They are not calibrated probabilities and are not proof of "
        "fraud. Candidate Groups are Louvain communities, not confirmed fraud rings.</div>",
        unsafe_allow_html=True,
    )


def get_result() -> pl.AnalysisResult | None:
    return st.session_state.get("result")


def need_result() -> pl.AnalysisResult | None:
    res = get_result()
    if res is None:
        st.info("No analysis yet. Upload a transactions CSV and press **Run Analysis**.")
        st.page_link(upload_page, label="Go to Upload & Run", icon=":material/upload:")
    return res


def result_caption(res):
    s = res.summary
    st.caption(f"Results for **{s['input_file']}** - {s['transactions_analyzed']:,} transactions - "
               f"{s['n_windows']} window(s) - run {st.session_state.get('run_at', '')}")


@st.cache_resource(show_spinner=False)
def get_model():
    url = None
    try:
        url = st.secrets.get("MODEL_URL")
    except Exception:
        url = None
    return mli.load_model(CFG, url_override=url)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def fmt_score(x):
    return f"{x:.4f}"


# --------------------------------------------------------------------------- pages
def page_upload():
    st.title("Upload & Run")
    st.markdown('<p class="frd-sub">Upload a transactions CSV (IBM AML HI-Small layout). '
                "Features, graphs and communities are computed from the file - nothing to enter by hand.</p>",
                unsafe_allow_html=True)
    disclaimer()

    max_mb = CFG["limits"]["max_file_mb"]
    up = st.file_uploader("Transactions CSV", type=["csv"],
                          help=f"Limit {max_mb} MB and {CFG['limits']['max_rows']:,} rows in this deployment.")
    use_sample = False
    if SAMPLE_PATH.exists():
        use_sample = st.toggle("Use the bundled synthetic sample instead (20k random transactions, demo only)",
                               value=False)

    src, name, size = None, None, 0
    if use_sample:
        src, name, size = SAMPLE_PATH, SAMPLE_PATH.name, SAMPLE_PATH.stat().st_size
    elif up is not None:
        src, name, size = up, up.name, up.size

    # Model availability (cheap check, no loading).
    mp = model_path(CFG)
    if mp.exists():
        st.caption(f":material/check_circle: Model file found - {CFG['model']['name']}, threshold {THRESHOLD:.4f}")
    else:
        st.caption(":material/download: Model file not on disk yet - it will be downloaded on the first run "
                   "(needs MODEL_URL).")

    if src is None:
        st.stop()

    sig = (name, size)
    if st.session_state.get("input_sig") != sig:
        st.session_state["input_sig"] = sig
        st.session_state.pop("result", None)   # never show results for a different file

    errors = []
    if size > max_mb * 1024 * 1024:
        errors.append(f"The file is {size / 1e6:.0f} MB; the limit is {max_mb} MB.")
    preview, report = None, None
    if not errors:
        try:
            preview = iv.read_csv_bytes(src, nrows=2000)
            report = iv.check_columns(preview)
            errors += report.errors
        except iv.ValidationError as exc:
            errors += exc.messages

    c1, c2, c3 = st.columns(3)
    c1.metric("File", name)
    c2.metric("Size", f"{size / 1e6:.1f} MB")
    if preview is not None:
        c3.metric("Columns", len(preview.columns))

    if report is not None:
        with st.expander("Column check", expanded=bool(errors)):
            rows = [{"Required field": k, "Found in file": report.column_map.get(k, "MISSING"),
                     "OK": k in report.column_map} for k in iv.REQUIRED]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        with st.expander("Preview (first 10 rows)"):
            st.dataframe(preview.head(10), hide_index=True, width="stretch")

    for e in errors:
        st.error(e)

    if st.button("Run Analysis", type="primary", disabled=bool(errors)):
        bar = st.progress(0.0, text="Starting")
        try:
            bar.progress(0.01, text="Loading the model (first run may download it)")
            with st.spinner("Loading model..."):
                model, info = get_model()
            raw = iv.read_csv_bytes(src)
            res = pl.run_analysis(raw, model, info, CFG, file_name=name,
                                  progress=lambda f, m: bar.progress(f, text=m))
            del raw
            st.session_state["result"] = res
            st.session_state["run_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            st.session_state.pop("selected_group", None)
            bar.empty()
            s = res.summary
            st.success(f"Done: {s['account_windows_above_threshold']:,} account-windows at/above the "
                       f"threshold, {s['n_candidate_groups_min_members']:,} candidate groups with "
                       f"{s['min_members_default']}+ members.")
            for w in res.warnings:
                st.warning(w)
            st.page_link(overview_page, label="Open the Overview", icon=":material/dashboard:")
        except iv.ValidationError as exc:
            bar.empty()
            for m in exc.messages:
                st.error(m)
        except mli.ModelError as exc:
            bar.empty()
            st.error(str(exc))
        except MemoryError:
            bar.empty()
            st.error("The server ran out of memory. Try a smaller file or a shorter time range.")
        except Exception as exc:  # unexpected: show the type, keep details out of the UI
            bar.empty()
            st.error(f"Analysis failed ({type(exc).__name__}). Check the file format and try again; "
                     "see the app logs for details.")
            raise


def page_overview():
    st.title("Dashboard Overview")
    res = need_result()
    if res is None:
        return
    result_caption(res)
    disclaimer()
    s = res.summary

    c = st.columns(4)
    c[0].metric("Transactions analysed", f"{s['transactions_analyzed']:,}", border=True)
    c[1].metric("Accounts", f"{s['n_accounts']:,}", border=True)
    c[2].metric("Flagged account-windows", f"{s['account_windows_above_threshold']:,}", border=True,
                help=f"risk_score >= {THRESHOLD:.4f}, the validation-selected model threshold.")
    c[3].metric("Candidate communities",
                f"{s['n_candidate_groups_min_members']:,}", border=True,
                help=f"Communities with {s['min_members_default']}+ members. All communities: {s['n_candidate_groups_all']:,}")

    c = st.columns(4)
    c[0].metric("Windows", s["n_windows"], border=True)
    c[1].metric("Account-window rows", f"{s['n_account_windows']:,}", border=True)
    c[2].metric("Distinct accounts flagged", f"{s['accounts_above_threshold']:,}", border=True)
    c[3].metric("Groups with a flagged member", f"{s['groups_with_high_risk_member']:,}", border=True)

    st.subheader("Risk score distribution")
    scores = res.accounts["risk_score"]
    fig = go.Figure(go.Histogram(x=scores, nbinsx=60, marker_color=BLUE_M, name="account-windows"))
    fig.add_vline(x=THRESHOLD, line_color=RED, line_dash="dash",
                  annotation_text=f"threshold {THRESHOLD:.3f}", annotation_font_color=RED)
    fig.update_yaxes(type="log", title="Account-windows (log scale)")
    fig.update_xaxes(title="Risk score (ranking score, not a probability)")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      paper_bgcolor="rgba(0,0,0,0)", bargap=0.04, showlegend=False)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Analysis windows")
    w = res.windows.copy()
    w["start"] = w["start"].dt.strftime("%Y-%m-%d %H:%M")
    w["end"] = w["end"].dt.strftime("%Y-%m-%d %H:%M")
    w["hours"] = w["hours"].round(1)
    st.dataframe(w, hide_index=True, width="stretch")
    for msg in res.warnings:
        st.warning(msg)


def page_accounts():
    st.title("Account Risk Analysis")
    res = need_result()
    if res is None:
        return
    result_caption(res)
    disclaimer()
    a = res.accounts

    c1, c2, c3, c4 = st.columns([2, 2, 2, 3])
    wins = sorted(a["window"].unique())
    sel_w = c1.multiselect("Window", wins, default=wins)
    only_flag = c2.toggle("Only at/above threshold", value=True)
    min_score = c3.number_input("Min risk score", 0.0, 1.0, 0.0, 0.01, format="%.3f")
    q = c4.text_input("Search account / bank / group", placeholder="e.g. 80A1B2C3D or window_0:C12")

    f = a[a["window"].isin(sel_w) & (a["risk_score"] >= min_score)]
    if only_flag:
        f = f[f["above_threshold"]]
    if q.strip():
        qq = q.strip().lower()
        m = (f["account"].str.lower().str.contains(qq, regex=False)
             | f["node"].str.lower().str.contains(qq, regex=False)
             | f["group_id"].astype(str).str.lower().str.contains(qq, regex=False))
        f = f[m]

    st.write(f"**{len(f):,}** account-window rows match (sorted by risk score, highest first).")
    cap = 2000
    view = f.head(cap).copy()
    view.insert(0, "rank", range(1, len(view) + 1))
    view["review_flag"] = view["above_threshold"].map({True: "At/above threshold", False: "Below threshold"})
    show = view[["rank", "account", "bank_id", "window", "risk_score", "review_flag", "group_id",
                 "community_size", "in_degree", "out_degree"]]
    st.dataframe(
        show, hide_index=True, width="stretch", height=480,
        column_config={
            "risk_score": st.column_config.ProgressColumn(
                "Risk score", format="%.4f", min_value=0.0, max_value=float(max(a["risk_score"].max(), 1e-9))),
            "bank_id": "Bank", "account": "Account", "community_size": "Community size",
            "group_id": "Candidate group", "review_flag": "Review flag",
        },
    )
    if len(f) > cap:
        st.caption(f"Showing the first {cap:,} rows. Use the filters or download the filtered table.")
    dl_cap = 100_000
    st.download_button(
        f"Download filtered table (CSV, up to {dl_cap:,} rows)",
        data=lambda: to_csv_bytes(f.head(dl_cap)), file_name="account_risk_filtered.csv",
        mime="text/csv", on_click="ignore", icon=":material/download:")


def page_groups():
    st.title("Candidate Community Analysis")
    res = need_result()
    if res is None:
        return
    result_caption(res)
    disclaimer()
    g = res.groups

    c1, c2, c3, c4 = st.columns([2, 2, 2, 3])
    wins = sorted(g["window"].unique())
    sel_w = c1.multiselect("Window", wins, default=wins)
    min_m = c2.number_input("Min members", 2, 10_000, int(CFG["min_members_default"]))
    only_flag = c3.toggle("Only groups with a flagged member", value=False)
    q = c4.text_input("Search group id", placeholder="e.g. window_0:C12")

    f = g[g["window"].isin(sel_w) & (g["member_count"] >= min_m)]
    if only_flag:
        f = f[f["high_risk_members"] > 0]
    if q.strip():
        f = f[f["group_id"].str.lower().str.contains(q.strip().lower(), regex=False)]

    st.write(f"**{len(f):,}** candidate groups. Ranked by mean risk, then max risk, then flagged ratio "
             "(same rule as the research Risk Assessment). Select a row to see its members.")
    cap = 1000
    view = f.head(cap)[["review_rank", "group_id", "window", "member_count", "mean_risk_score",
                        "max_risk_score", "high_risk_members", "high_risk_ratio", "community_density",
                        "review_priority"]].reset_index(drop=True)
    ev = st.dataframe(
        view, hide_index=True, width="stretch", height=420, on_select="rerun", selection_mode="single-row",
        key="group_table",
        column_config={
            "review_rank": "Review rank", "group_id": "Candidate group", "member_count": "Members",
            "mean_risk_score": st.column_config.NumberColumn("Mean risk", format="%.4f"),
            "max_risk_score": st.column_config.NumberColumn("Max risk", format="%.4f"),
            "high_risk_members": "Flagged members",
            "high_risk_ratio": st.column_config.ProgressColumn("Flagged ratio", format="%.2f",
                                                               min_value=0.0, max_value=1.0),
            "community_density": st.column_config.NumberColumn("Density", format="%.3f"),
            "review_priority": st.column_config.TextColumn("Review priority", width="medium"),
        },
    )
    if len(f) > cap:
        st.caption(f"Showing the first {cap:,} groups. Narrow the filters to see others.")

    sel = ev.selection.rows if ev is not None else []
    if sel:
        st.session_state["selected_group"] = view.iloc[sel[0]]["group_id"]
    gid = st.session_state.get("selected_group")

    if gid:
        mem = res.members[res.members["group_id"] == gid]
        row = res.groups[res.groups["group_id"] == gid].iloc[0]
        st.subheader(f"Members of {gid}")
        st.caption(f"{int(row['member_count'])} members - mean risk {row['mean_risk_score']:.4f} - "
                   f"{int(row['high_risk_members'])} at/above threshold - {row['review_priority']}")
        st.dataframe(
            mem[["account", "bank_id", "risk_score", "in_degree", "out_degree", "total_degree"]],
            hide_index=True, width="stretch", height=300,
            column_config={"risk_score": st.column_config.ProgressColumn(
                "Risk score", format="%.4f", min_value=0.0, max_value=float(max(mem["risk_score"].max(), 1e-9)))})
        st.page_link(network_page, label="View this group's network", icon=":material/hub:")

    st.download_button("Download candidate group summary (CSV)", data=lambda: to_csv_bytes(f),
                       file_name="candidate_groups_filtered.csv", mime="text/csv", on_click="ignore",
                       icon=":material/download:")


def page_network():
    st.title("Network Visualization")
    res = need_result()
    if res is None:
        return
    result_caption(res)
    disclaimer()
    g = res.groups
    pool = g[g["member_count"] >= 2].head(300)
    options = list(pool["group_id"])
    cur = st.session_state.get("selected_group")
    if cur and cur not in options and cur in set(g["group_id"]):
        options = [cur] + options
    if not options:
        st.info("No candidate groups with 2+ members.")
        return
    idx = options.index(cur) if cur in options else 0
    rank = g.set_index("group_id")

    def label(x):
        r = rank.loc[x]
        return f"#{int(r['review_rank'])}  {x}  ({int(r['member_count'])} members, mean {r['mean_risk_score']:.3f})"

    gid = st.selectbox("Candidate group (top 300 by review rank; pick one on the previous page to jump here)",
                       options, index=idx, format_func=label)
    st.session_state["selected_group"] = gid

    mem = res.members[res.members["group_id"] == gid]
    html_str, info = group_network_html(mem, res.edges, gid, THRESHOLD, CFG["network_max_nodes"])
    c = st.columns(3)
    c[0].metric("Members", f"{info['members_total']:,}", border=True)
    c[1].metric("Drawn nodes", f"{info['members_shown']:,}", border=True)
    c[2].metric("Transfer links drawn", f"{info['edges_shown']:,}", border=True)
    if info["truncated"]:
        st.warning(f"Large group: only the {info['members_shown']} highest-scoring members are drawn. "
                   "The whole graph is never plotted at once.")
    st.caption("Red = at/above the model threshold; blue shades = lower scores; node size grows with score; "
               "arrows go from sender to receiver, thicker = more transactions. Drag nodes, scroll to zoom, "
               "hover for details. Only links *inside* the group are shown.")
    st.iframe(html_str, height=640)


def page_method():
    st.title("Model & Method Notes")
    disclaimer()
    rm = CFG["reference_metrics_test_core_0"]
    st.subheader("What the system does")
    st.markdown(
        """
- Reads a transactions CSV and computes, **per time window**, behavioural features for every active
  account and a transaction graph (node = bank id + account id, edge weight = number of transactions,
  self-loops removed).
- Runs **Louvain** community detection on each window's undirected weighted graph
  (resolution 1, seed 42) and derives 7 graph/community features.
- Scores each **account-window** with the saved **Graph-Enhanced Random Forest** pipeline (15 behavioural
  + 7 graph features, 300 trees). The model is **not retrained** and no extra imputation is added.
- Aggregates scores by community into **Candidate Groups** and ranks them for review by mean risk, then
  max risk, then flagged ratio.
        """
    )
    st.subheader("Model and threshold")
    st.markdown(
        f"""
- Model: **{CFG['model']['name']}** (scikit-learn {CFG['model']['trained_with_sklearn']}).
- Threshold: **{THRESHOLD:.7f}**. {CFG['threshold_note']} It is used only to flag account-windows
  for review; it is not a fraud verdict.
- Windows: a file of 24-72 h is analysed as one window; a longer file is split into equal windows of
  about {CFG['windows']['target_window_hours']} h (training windows were 44.5-55.8 h).
        """
    )
    st.subheader("Recorded evaluation (test window `test_core_0`, known labels)")
    st.table(pd.DataFrame({
        "Metric": ["Account-window rows", "Positive cases", "PR-AUC (average precision)", "Precision",
                   "Recall", "F1", "Precision@100", "Mean best community-overlap F1"],
        "Value": [f"{rm['account_window_rows']:,}", f"{rm['positive_cases']:,}", f"{rm['pr_auc']:.4f}",
                  f"{rm['precision']:.4f}", f"{rm['recall']:.4f}", f"{rm['f1']:.4f}",
                  f"{rm['precision_at_100']:.2f} (70 of the top 100)", f"{rm['mean_best_community_overlap_f1']:.4f}"],
    }).set_index("Metric"))
    st.caption("These are results recorded on the research test window. They are **not** a guarantee for any "
               "new file, and the app never computes precision/recall on uploaded data because it has no labels.")
    st.subheader("Limitations - please read")
    st.markdown(
        """
- **Synthetic data.** The project is built on IBM AML *HI-Small*, a synthetic dataset.
- **Retrospective.** Graph features summarise a whole window, so this is window-based review, not real-time
  transaction alerting, and not a validated predictor of future laundering.
- **Scores are not probabilities.** Calibration was not verified; read them as a ranking.
- **A community is not a ring.** Louvain communities are candidates. Community size or density alone do not
  indicate fraud, and community ids are only meaningful inside one window. Recorded community-overlap with
  known rings was low (mean best F1 0.047), even though every known-ring member received a community.
- **Unknown accounts.** The model uses the size of an account's legal entity (`entity_n_accounts`). Accounts not in
  the saved map (from other data) are treated as entity size 1.
- **Late period.** Features for transactions after 2022-09-11 were never part of the training data.
- **Windows for new files** are derived from the file's own time span, which differs from the fixed research
  windows, so scores are not directly comparable with the recorded evaluation.
        """
    )
    with st.expander("Model input features (22)"):
        st.write("Behavioural:", ", ".join(CFG["behavioural_features"]))
        st.write("Graph/community:", ", ".join(CFG["graph_features"]))
        st.write("Never used as predictors: label, laundering_type, ring_id, ring_family, in_ring, is_late, "
                 "n_laund, node ids, window, split, community_id.")


def page_downloads():
    st.title("Download Results")
    res = need_result()
    if res is None:
        return
    result_caption(res)
    disclaimer()
    st.caption("Files are generated when you click, so large results do not slow the page down.")
    ic = ":material/download:"
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Account risk scores**")
        st.caption(f"{len(res.accounts):,} account-window rows with score and threshold flag.")
        st.download_button("account_risk_scores.csv", data=lambda: to_csv_bytes(res.accounts),
                           file_name="account_risk_scores.csv", mime="text/csv", on_click="ignore", icon=ic)
        st.markdown("**Member-to-community details**")
        st.caption(f"{len(res.members):,} rows linking every account-window to its candidate group.")
        st.download_button("candidate_group_members.csv",
                           data=lambda: to_csv_bytes(res.members.drop(columns=["group_rank"])),
                           file_name="candidate_group_members.csv", mime="text/csv", on_click="ignore", icon=ic)
    with c2:
        st.markdown("**Candidate community summary**")
        st.caption(f"{len(res.groups):,} candidate groups with group-level indicators and review rank.")
        st.download_button("candidate_group_summary.csv", data=lambda: to_csv_bytes(res.groups),
                           file_name="candidate_group_summary.csv", mime="text/csv", on_click="ignore", icon=ic)
        st.markdown("**Run summary**")
        st.caption("Counts, windows, threshold, model, timings, warnings and the disclaimer.")
        st.download_button("run_summary.json", data=lambda: json.dumps(res.summary, indent=2).encode(),
                           file_name="run_summary.json", mime="application/json", on_click="ignore", icon=ic)


# --------------------------------------------------------------------------- navigation
upload_page = st.Page(page_upload, title="Upload & Run", icon=":material/upload:", url_path="upload", default=True)
overview_page = st.Page(page_overview, title="Dashboard Overview", icon=":material/dashboard:", url_path="overview")
accounts_page = st.Page(page_accounts, title="Account Risk Analysis", icon=":material/table_chart:", url_path="accounts")
groups_page = st.Page(page_groups, title="Candidate Communities", icon=":material/groups:", url_path="communities")
network_page = st.Page(page_network, title="Network Visualization", icon=":material/hub:", url_path="network")
method_page = st.Page(page_method, title="Model & Method Notes", icon=":material/info:", url_path="method")
downloads_page = st.Page(page_downloads, title="Download Results", icon=":material/download:", url_path="downloads")

with st.sidebar:
    st.markdown("### Fraud Ring Detection")
    st.caption("Retrospective, window-based risk review of transaction networks.")

nav = st.navigation([upload_page, overview_page, accounts_page, groups_page, network_page,
                     downloads_page, method_page])
nav.run()
