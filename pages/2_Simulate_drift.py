"""CredGate page 3: Simulate drift."""
import sqlite3
import subprocess
import sys

import streamlit as st

import ui
from drift import DB_PATH, check_drift, load_logged

ui.setup("Simulate drift", "simulate")
ui.sidebar_status()
ui.header("Simulate drift", "Send a batch of real loans through the live API, then see whether "
          "the monitor notices that the borrowers have changed.", "simulate")

DESCRIPTIONS = {
    "healthy": "Late-2013 loans. They look like the data the model was trained on.",
    "drifted": "Real 2015 loans. Borrowers have changed a little since training.",
    "shock": "Late-2013 loans with a simulated downturn: lower incomes, higher debt ratios, "
             "bigger loans and heavier credit-card use.",
}

with st.container(border=True):
    st.markdown(f"**{ui.ic('send')} Choose the traffic to send**")
    batch = st.radio("Which traffic do you want to send?", list(DESCRIPTIONS),
                     format_func=lambda b: f"{b}: {DESCRIPTIONS[b]}")
    n = st.slider("Number of loans", 100, 1000, 500, 100)
    send = st.button("Send traffic", type="primary", **ui.kw("send"))

if send:
    with st.spinner(f"Sending {n} '{batch}' loans through the API..."):
        proc = subprocess.run([sys.executable, "replay_traffic.py", "--batch", batch, "--n", str(n)],
                              capture_output=True, text=True)
    if proc.returncode != 0:
        st.error("The traffic replay failed. Is the API running (uvicorn app:app --port 8000)?",
                 icon=ui.ic("error"))
        st.code((proc.stderr or proc.stdout)[-1500:])
    else:
        summary = proc.stdout.split("Batch", 1)[-1]
        st.code("Batch" + summary)
        current = load_logged(batch=batch).tail(n)
        res = check_drift(current)
        with st.container(border=True):
            c1, c2 = st.columns(2)
            c1.metric("Rows checked", res["n_rows"])
            c2.metric("Drifted features", f"{res['n_drifted']} / {len(res['table'])}")
            if res["drift_detected"]:
                top = ", ".join(res["table"][res["table"].drifted]["feature"].tolist())
                st.error(f"DRIFT DETECTED in: {top}. Retraining is recommended.", icon=ui.ic("error"))
                st.page_link("pages/3_Model_registry.py", label="Go to the Model registry to retrain",
                             icon=ui.ic("registry"))
            else:
                st.success("No significant drift. No action needed.", icon=ui.ic("ok"))
            st.page_link("pages/1_Monitoring.py", label="Open the Monitoring page for details",
                         icon=ui.ic("monitor"))

with st.expander(f"{ui.ic('reset')} Reset demo data"):
    st.caption("Clears all logged predictions and outcomes so you can start a demo from a clean slate. "
               "The model registry history is kept.")
    sure = st.checkbox("I understand this deletes the logged traffic")
    if st.button("Clear logged traffic", disabled=not sure, **ui.kw("reset")):
        con = sqlite3.connect(DB_PATH)
        try:
            con.execute("DELETE FROM predictions")
            con.execute("DELETE FROM outcomes")
            con.execute("DELETE FROM sqlite_sequence WHERE name = 'predictions'")
            con.commit()
            st.success("Logged traffic cleared.", icon=ui.ic("ok"))
        except Exception as e:
            st.error(f"Could not clear the data: {e}", icon=ui.ic("error"))
        finally:
            con.close()

ui.next_step("pages/1_Monitoring.py", "open the Monitoring page", "monitor")