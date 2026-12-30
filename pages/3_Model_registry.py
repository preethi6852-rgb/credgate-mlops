"""CredGate page 4: Model registry."""
import json
import sqlite3
import subprocess
import sys
from datetime import date, datetime

import pandas as pd
import streamlit as st

import registry as reg
import ui
from approval import approval_panel

ui.setup("Model registry", "registry")
ui.sidebar_status()
ui.header("Model registry", "Retrain, compare, promote and roll back. A new model only goes live "
          "if it beats the champion on loans neither model has seen.", "registry")

if "msg" in st.session_state:
    level, text = st.session_state.pop("msg")
    getattr(st, level)(text, icon=ui.ic("ok" if level == "success" else "warn"))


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
cards = [("Champion (live)", "champion", "champion"),
         ("Challenger (candidate)", "challenger", "challenger"),
         ("Previous champion (rollback target)", "previous_champion", "previous")]
for col, (label, alias, icon_name) in zip(st.columns(3), cards):
    d = describe(alias)
    with col.container(border=True):
        st.markdown(f"**{ui.ic(icon_name)} {label}**")
        st.markdown(f"## {'v' + d['version'] if d else 'none'}")
        if d and d["detail"]:
            st.caption(d["detail"])
        elif not d:
            st.caption("Not set.")

challenger_exists = reg.version_of("challenger") is not None
previous_exists = reg.version_of("previous_champion") is not None

# ---- 1. train a challenger ----
st.divider()
st.subheader(f"{ui.ic('train')} 1. Get a challenger")
left, right = st.columns(2)
with left.container(border=True):
    end = st.date_input("Train on loans issued up to", value=date(2015, 6, 30),
                        min_value=date(2013, 12, 31), max_value=date(2015, 6, 30),
                        help="Capped at 30 Jun 2015 so the model never trains on the holdout "
                             "(Jul to Dec 2015) used for the comparison.")
    if st.button("Train a new challenger", type="primary", **ui.kw("train")):
        with st.spinner("Training on fresh data. This takes a few minutes..."):
            proc = subprocess.run([sys.executable, "train.py", "--start", "2012-01-01",
                                   "--end", end.isoformat(), "--alias", "challenger"],
                                  capture_output=True, text=True)
        if proc.returncode != 0:
            st.error("Training failed.", icon=ui.ic("error"))
            st.code((proc.stderr or proc.stdout)[-1500:])
        else:
            line = next((x for x in proc.stdout.splitlines() if x.startswith("Registered")), "Done.")
            st.session_state["msg"] = ("success", line)
            st.session_state.pop("cmp", None)
            st.rerun()
with right.container(border=True):
    st.write("Already trained one? Use the newest registered version as the challenger "
             "without retraining.")
    if st.button("Use newest version as challenger", **ui.kw("challenger")):
        reg.stage(None)
        st.session_state.pop("cmp", None)
        st.session_state["msg"] = ("success", "Newest version is now the challenger.")
        st.rerun()

PANEL_CSS = """
<style>
.st-key-gate_panel, .st-key-safety_panel {
  background: #FFFCF6; border: 2px solid #7A4B2A !important; border-radius: 16px;
  box-shadow: 0 4px 12px rgba(43,27,18,.18);
}
.st-key-safety_panel button:enabled { background: #7A4B2A; border: 2px solid #4A2F1E; }
.st-key-safety_panel button:enabled, .st-key-safety_panel button:enabled p { color: #FFFFFF; }
.st-key-gate_panel button { border: 2px solid #7A4B2A; }
</style>
"""
st.markdown(PANEL_CSS, unsafe_allow_html=True)

# ---- 2. compare and apply the gate ----
st.divider()
with st.container(border=True, key="gate_panel"):
    st.subheader(f"{ui.ic('gate')} 2. Compare on unseen loans and apply the gate")
    margin_pct = st.slider("Required PR-AUC improvement (%)", 0.0, 10.0, 2.0, 0.5)
    margin = margin_pct / 100

    if not challenger_exists:
        st.info("No challenger yet. Train one or select one above.", icon=ui.ic("info"))
    else:
        if st.button("Compare champion vs challenger", **ui.kw("compare")):
            with st.spinner("Scoring both models on 160k+ loans from Jul to Dec 2015..."):
                try:
                    st.session_state["cmp"] = reg.compare()
                except SystemExit as e:
                    st.error(str(e), icon=ui.ic("error"))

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
            if cmp["pr_auc_gain"] >= margin:
                st.success("Recommended for promotion. A person must approve it.", icon=ui.ic("ok"))
                approval_panel(cmp, margin, "registry", "registry")
            else:
                st.warning("The challenger does not improve enough. The champion should stay.",
                           icon=ui.ic("warn"))
                if st.button("Record the rejection", **ui.kw("gate")):
                    reg.log_event("rejected", cmp["champion_version"], cmp["challenger_version"],
                                  {"margin": margin, **cmp})
                    st.session_state["msg"] = ("warning", "Challenger rejected. The champion stays live.")
                    st.session_state.pop("cmp", None)
                    st.rerun()

# ---- 3. rollback ----
st.divider()
with st.container(border=True, key="safety_panel"):
    st.subheader(f"{ui.ic('undo')} 3. Safety net")
    if st.button("Roll back to the previous champion", disabled=not previous_exists, **ui.kw("undo")):
        reg.rollback()
        st.session_state["msg"] = ("success", "Rolled back. The previous champion is live again.")
        st.session_state.pop("cmp", None)
        st.rerun()
    if not previous_exists:
        st.caption("Nothing to roll back to yet. A promotion creates a rollback target.")

# ---- history ----
st.divider()
st.subheader(f"{ui.ic('previous')} History")
con = sqlite3.connect(reg.DB_PATH)
try:
    ev = pd.read_sql_query("SELECT ts, event, from_version, to_version, details FROM events "
                           "ORDER BY id DESC LIMIT 20", con)
except Exception:
    ev = pd.DataFrame()
finally:
    con.close()

HISTORY_CSS = """
<style>
.cg-history-wrap { overflow-x: auto; }
table.cg-history { width: 100%; border-collapse: collapse; background: #FCF8F0; color: #1E1612; }
table.cg-history th {
  background: #4A2F1E; color: #FFFFFF; text-align: left; padding: 10px 14px;
  border: 1px solid #4A2F1E;
}
table.cg-history td { padding: 9px 14px; border: 1px solid #B89A7C; color: #1E1612; }
table.cg-history tr:nth-child(even) td { background: #F1E5D2; }
</style>
"""


def version_text(value) -> str:
    if pd.isna(value) or str(value) in ("", "None"):
        return "-"
    return f"v{str(value).removesuffix('.0')}"


if ev.empty:
    st.caption("No events yet.")
else:
    ev["Time"] = ev["ts"].map(lambda t: datetime.fromtimestamp(t).strftime("%d %b %Y, %H:%M:%S"))

    def note(details: str) -> str:
        try:
            d = json.loads(details)
            gain, margin = d.get("pr_auc_gain"), d.get("margin")
            if gain is None:
                return "-"
            text = f"PR-AUC change {gain:+.1%}"
            text += f" (required {margin:+.1%})" if margin is not None else ""
            if d.get("approver"):
                reason = " ".join(str(d.get("reason", "")).split())
                text += f" | {d['approver']}: {reason}"
            return text
        except Exception:
            return "-"

    ev["Event"] = ev["event"].str.replace("_", " ").str.capitalize()
    ev["From"] = ev["from_version"].map(version_text)
    ev["To"] = ev["to_version"].map(version_text)
    ev["Note"] = ev["details"].map(note)
    html_table = ev[["Time", "Event", "From", "To", "Note"]].to_html(
        index=False, border=0, classes="cg-history")
    st.markdown(HISTORY_CSS + f'<div class="cg-history-wrap">{html_table}</div>',
                unsafe_allow_html=True)

ui.next_step("Loan_predictor.py", "score a loan with the live model", "brand")