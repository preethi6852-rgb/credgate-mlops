"""CredGate website, page 2: Monitoring."""
import sqlite3

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score

from drift import DB_PATH, PSI_THRESHOLD, SHARE_THRESHOLD, check_drift, load_logged

st.set_page_config(page_title="Monitoring - CredGate", page_icon="📈", layout="wide")
st.title("📈 Monitoring")
st.caption("Compares incoming loan applications with the data the champion model was trained on (2012-13).")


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
    st.warning("No logged predictions yet. Run replay_traffic.py or use the predictor page.")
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
             f"(alert level is {SHARE_THRESHOLD:.0%}). Retraining is recommended.")
else:
    st.success(f"No significant drift: {res['share']:.0%} of features have shifted "
               f"(alert level is {SHARE_THRESHOLD:.0%}).")

# ---- per-feature drift ----
left, right = st.columns([1, 1])
with left:
    st.subheader("Drift by feature (PSI)")
    ymax = max(0.3, float(table["psi"].max()) * 1.1)
    bars = alt.Chart(table).mark_bar().encode(
        x=alt.X("feature:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-45, labelOverlap=False)),
        y=alt.Y("psi:Q", scale=alt.Scale(domain=[0, ymax]), title="PSI"),
        color=alt.condition(alt.datum.drifted, alt.value("#e5534b"), alt.value("#4c9be8")),
        tooltip=["feature", "type", "psi"],
    ).properties(height=340)
    alert_line = alt.Chart(pd.DataFrame({"y": [PSI_THRESHOLD]})).mark_rule(
        strokeDash=[6, 4], color="orange").encode(y="y:Q")
    st.altair_chart(bars + alert_line)
    st.caption(f"A feature counts as drifted at PSI >= {PSI_THRESHOLD}. "
               "Below 0.1 is stable, 0.1 to 0.2 is a small shift.")
with right:
    st.subheader("Details")

    def highlight(row):
        return ["background-color: #5c1f1f" if row["drifted"] else "" for _ in row]

    st.dataframe(table.style.apply(highlight, axis=1).format({"psi": "{:.3f}"}),
                 hide_index=True)

# ---- delayed labels: predicted vs actual per batch ----
st.subheader("Predicted vs actual (delayed labels)")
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
    st.info("No outcomes recorded yet.")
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