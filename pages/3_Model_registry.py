"""CredGate website, page 4: Model registry."""
import json
import sqlite3
import subprocess
import sys
from datetime import date, datetime

import pandas as pd
import streamlit as st

import registry as reg

st.set_page_config(page_title="Model registry - CredGate", page_icon="🗂️", layout="wide")
st.title("🗂️ Model registry")
st.caption("Retrain, compare, promote and roll back. A new model only goes live if it beats the "
           "champion on loans neither model has seen.")

if "msg" in st.session_state:
    level, text = st.session_state.pop("msg")
    getattr(st, level)(text)


def describe(alias: str) -> dict | None:
    v = reg.version_of(alias)
    if v is None:
        return None
    info = {"version": v, "detail": ""}
    try:
        mv = reg.client.get_model_version(reg.MODEL_NAME, v)
        run = reg.client.get_run(mv.run_id)
        p, m = run.data.params, run.data.metrics
        info["detail"] = (f"Trained on loans {p.get('train_start', '?')} to {p.get('train_end', '?')}"
                          f" | validation PR-AUC {m.get('val_pr_auc', float('nan')):.3f}")
    except Exception:
        pass
    return info


# ---- current state ----
cols = st.columns(3)
for col, (label, alias) in zip(cols, [("Champion (live)", "champion"),
                                       ("Challenger (candidate)", "challenger"),
                                       ("Previous champion (rollback target)", "previous_champion")]):
    d = describe(alias)
    col.metric(label, f"v{d['version']}" if d else "none")
    if d and d["detail"]:
        col.caption(d["detail"])

challenger_exists = reg.version_of("challenger") is not None
previous_exists = reg.version_of("previous_champion") is not None

# ---- 1. train a challenger ----
st.divider()
st.subheader("1. Get a challenger")
left, right = st.columns(2)
with left:
    end = st.date_input("Train on loans issued up to", value=date(2015, 6, 30),
                        min_value=date(2013, 12, 31), max_value=date(2015, 6, 30),
                        help="Capped at 30 Jun 2015 so the model never trains on the holdout "
                             "(Jul to Dec 2015) used for the comparison.")
    if st.button("Train a new challenger", type="primary"):
        with st.spinner("Training on fresh data. This takes a few minutes..."):
            proc = subprocess.run([sys.executable, "train.py", "--start", "2012-01-01",
                                   "--end", end.isoformat(), "--alias", "challenger"],
                                  capture_output=True, text=True)
        if proc.returncode != 0:
            st.error("Training failed.")
            st.code((proc.stderr or proc.stdout)[-1500:])
        else:
            line = next((x for x in proc.stdout.splitlines() if x.startswith("Registered")), "Done.")
            st.session_state["msg"] = ("success", line)
            st.session_state.pop("cmp", None)
            st.rerun()
with right:
    st.write("Already trained one? Use the newest registered version as the challenger "
             "without retraining.")
    if st.button("Use newest version as challenger"):
        reg.stage(None)
        st.session_state.pop("cmp", None)
        st.session_state["msg"] = ("success", "Newest version is now the challenger.")
        st.rerun()

# ---- 2. compare and apply the gate ----
st.divider()
st.subheader("2. Compare on unseen loans and apply the gate")
margin_pct = st.slider("Required PR-AUC improvement (%)", 0.0, 10.0, 2.0, 0.5)
margin = margin_pct / 100

if not challenger_exists:
    st.info("No challenger yet. Train one or select one above.")
else:
    if st.button("Compare champion vs challenger"):
        with st.spinner("Scoring both models on 160k+ loans from Jul to Dec 2015..."):
            try:
                st.session_state["cmp"] = reg.compare()
            except SystemExit as e:
                st.error(str(e))

    cmp = st.session_state.get("cmp")
    if cmp and (cmp["challenger_version"] != reg.version_of("challenger")
                or cmp["champion_version"] != reg.version_of("champion")):
        st.session_state.pop("cmp", None)
        cmp = None

    if cmp:
        table = pd.DataFrame(
            {"AUC": [cmp["champion"]["auc"], cmp["challenger"]["auc"]],
             "PR-AUC": [cmp["champion"]["pr_auc"], cmp["challenger"]["pr_auc"]],
             "Brier (lower is better)": [cmp["champion"]["brier"], cmp["challenger"]["brier"]]},
            index=[f"champion v{cmp['champion_version']}", f"challenger v{cmp['challenger_version']}"])
        st.dataframe(table.style.format({"AUC": "{:.3f}", "PR-AUC": "{:.3f}",
                                         "Brier (lower is better)": "{:.4f}"}))
        m1, m2, m3 = st.columns(3)
        m1.metric("PR-AUC change", f"{cmp['pr_auc_gain']:+.1%}")
        m2.metric("Required", f"{margin:.1%}")
        m3.metric("Holdout loans", f"{cmp['holdout_rows']:,}")
        passes = cmp["pr_auc_gain"] >= margin
        if passes:
            st.success("The challenger passes the gate.")
        else:
            st.warning("The challenger does not improve enough. The champion should stay.")
        if st.button("Apply the gate (promote only if it passes)"):
            if passes:
                reg.promote({"margin": margin, **cmp})
                st.session_state["msg"] = ("success", f"Promoted: champion is now v{cmp['challenger_version']}.")
            else:
                reg.log_event("rejected", cmp["champion_version"], cmp["challenger_version"],
                              {"margin": margin, **cmp})
                st.session_state["msg"] = ("warning", "Challenger rejected. The champion stays live.")
            st.session_state.pop("cmp", None)
            st.rerun()

# ---- 3. rollback ----
st.divider()
st.subheader("3. Safety net")
if st.button("Roll back to the previous champion", disabled=not previous_exists):
    reg.rollback()
    st.session_state["msg"] = ("success", "Rolled back. The previous champion is live again.")
    st.session_state.pop("cmp", None)
    st.rerun()
if not previous_exists:
    st.caption("Nothing to roll back to yet. A promotion creates a rollback target.")

# ---- history ----
st.divider()
st.subheader("History")
con = sqlite3.connect(reg.DB_PATH)
try:
    ev = pd.read_sql_query("SELECT ts, event, from_version, to_version, details FROM events "
                           "ORDER BY id DESC LIMIT 20", con)
except Exception:
    ev = pd.DataFrame()
finally:
    con.close()

if ev.empty:
    st.caption("No events yet.")
else:
    ev["time"] = ev["ts"].map(lambda t: datetime.fromtimestamp(t).strftime("%d %b %Y, %H:%M:%S"))

    def note(details: str) -> str:
        try:
            d = json.loads(details)
            gain, margin = d.get("pr_auc_gain"), d.get("margin")
            if gain is None:
                return ""
            text = f"PR-AUC change {gain:+.1%}"
            return text + (f" (required {margin:+.1%})" if margin is not None else "")
        except Exception:
            return ""

    ev["note"] = ev["details"].map(note)
    st.dataframe(ev[["time", "event", "from_version", "to_version", "note"]], hide_index=True)