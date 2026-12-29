"""CredGate page 2: Monitoring."""
import sqlite3

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score

import ui
from drift import DB_PATH, PSI_THRESHOLD, SHARE_THRESHOLD, check_drift, load_logged

ui.setup("Monitoring", "monitor")
ui.sidebar_status()
ui.header("Monitoring", "Compares incoming loan applications with the 2012-13 reference data.",
          "monitor")


def available_batches() -> list[str]:
    con = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query("SELECT DISTINCT batch FROM outcomes", con)
        return df["batch"].tolist()
    except Exception:
        return []
    finally:
        con.close()


options = [b for b in ["healthy", "drifted", "shock"] if b in available_batches()]
options.append("Latest 300 predictions (any source)")
choice = st.selectbox("Traffic to check", options)

if choice.startswith("Latest"):
    current = load_logged(last=300)
else:
    current = load_logged(batch=choice)

if current.empty:
    st.warning("No logged predictions yet. Run replay_traffic.py or use the predictor page.",
               icon=ui.ic("warn"))
    st.stop()

res = check_drift(current)
table = res["table"]

# ---- headline numbers ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows checked", res["n_rows"])
c2.metric("Drifted features", f"{res['n_drifted']} / {len(table)}")
c3.metric("Average predicted risk", f"{current['score'].mean():.1%}")
c4.metric("Model version(s)", ", ".join(sorted(current["model_version"].astype(str).unique())))

if res["drift_detected"]:
    st.error(f"DRIFT DETECTED: {res['share']:.0%} of features have shifted "
             f"(alert level is {SHARE_THRESHOLD:.0%}). Retraining is recommended.",
             icon=ui.ic("error"))
else:
    st.success(f"No significant drift: {res['share']:.0%} of features have shifted "
               f"(alert level is {SHARE_THRESHOLD:.0%}).", icon=ui.ic("ok"))

# ---- per-feature drift ----
left, right = st.columns([1, 1])
with left:
    st.subheader(f"{ui.ic('monitor')} Drift by feature (PSI)")
    ymax = max(0.3, float(table["psi"].max()) * 1.1)
    bars = alt.Chart(table).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("feature:N", sort="-y", title=None,
                axis=alt.Axis(labelAngle=-45, labelOverlap=False)),
        y=alt.Y("psi:Q", scale=alt.Scale(domain=[0, ymax]), title="PSI"),
        color=alt.condition(alt.datum.drifted, alt.value("#9B2C1F"), alt.value("#6B3F22")),
        tooltip=["feature", "type", "psi"],
    ).properties(height=340)
    alert_line = alt.Chart(pd.DataFrame({"y": [PSI_THRESHOLD]})).mark_rule(
        strokeDash=[6, 4], strokeWidth=2, color="#9B2C1F").encode(y="y:Q")
    chart = (bars + alert_line).configure_axis(
        labelColor="#1E1612", titleColor="#1E1612", gridColor="#D3BC9F")
    st.altair_chart(chart)
    st.caption(f"The dashed line is the alert level: a feature counts as drifted at PSI >= "
               f"{PSI_THRESHOLD}. Below 0.1 is stable, 0.1 to 0.2 is a small shift.")
with right:
    st.subheader(f"{ui.ic('list')} Details")

    def highlight(row):
        style = "background-color: #EFC4B8; color: #4A120C" if row["drifted"] else ""
        return [style for _ in row]

    st.dataframe(table.style.apply(highlight, axis=1).format({"psi": "{:.3f}"}),
                 hide_index=True)

# ---- delayed labels: predicted vs actual per batch ----
st.subheader(f"{ui.ic('compare')} Predicted vs actual (delayed labels)")
st.caption("Real loan outcomes arrive months later. Once they do, we can check whether the model "
           "was right. In the 'shock' batch only the inputs were shifted, not the real outcomes, "
           "so predicted and actual risk differ by design.")
con = sqlite3.connect(DB_PATH)
try:
    lab = pd.read_sql_query(
        "SELECT o.batch, p.score, o.actual_default FROM predictions p "
        "JOIN outcomes o ON o.prediction_id = p.id", con)
except Exception:
    lab = pd.DataFrame()
finally:
    con.close()

if lab.empty:
    st.info("No outcomes recorded yet.", icon=ui.ic("info"))
else:
    rows = []
    for batch, g in lab.groupby("batch"):
        auc = (roc_auc_score(g["actual_default"], g["score"])
               if 0 < g["actual_default"].sum() < len(g) else float("nan"))
        rows.append({"batch": batch, "loans": len(g),
                     "avg predicted risk": round(g["score"].mean(), 3),
                     "actual default rate": round(g["actual_default"].mean(), 3),
                     "AUC": round(auc, 3)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("AUC on a few hundred loans is noisy (about plus or minus 0.03).")

ui.next_step("pages/4_Automated_cycle.py", "run the automated cycle", "cycle")