"""CredGate website, page 3: Simulate drift."""
import sqlite3
import subprocess
import sys

import streamlit as st

from drift import DB_PATH, check_drift, load_logged

st.set_page_config(page_title="Simulate drift - CredGate", page_icon="🧪", layout="wide")
st.title("🧪 Simulate drift")
st.caption("Send a batch of real loans through the live API, then see whether the monitor "
           "notices that the borrowers have changed.")

DESCRIPTIONS = {
    "healthy": "Late-2013 loans. They look like the data the model was trained on.",
    "drifted": "Real 2015 loans. Borrowers have changed a little since training.",
    "shock": "Late-2013 loans with a simulated downturn: lower incomes, higher debt ratios, "
             "bigger loans and heavier credit-card use.",
}
batch = st.radio("Which traffic do you want to send?", list(DESCRIPTIONS),
                 format_func=lambda b: f"{b}: {DESCRIPTIONS[b]}")
n = st.slider("Number of loans", 100, 1000, 500, 100)

if st.button("Send traffic", type="primary"):
    with st.spinner(f"Sending {n} '{batch}' loans through the API..."):
        proc = subprocess.run([sys.executable, "replay_traffic.py", "--batch", batch, "--n", str(n)],
                              capture_output=True, text=True)
    if proc.returncode != 0:
        st.error("The traffic replay failed. Is the API running (uvicorn app:app --port 8000)?")
        st.code((proc.stderr or proc.stdout)[-1500:])
    else:
        summary = proc.stdout.split("Batch", 1)[-1]
        st.code("Batch" + summary)
        current = load_logged(batch=batch).tail(n)
        res = check_drift(current)
        c1, c2 = st.columns(2)
        c1.metric("Rows checked", res["n_rows"])
        c2.metric("Drifted features", f"{res['n_drifted']} / {len(res['table'])}")
        if res["drift_detected"]:
            top = ", ".join(res["table"][res["table"].drifted]["feature"].tolist())
            st.error(f"DRIFT DETECTED in: {top}. Retraining is recommended.")
            st.page_link("pages/3_Model_registry.py", label="Go to the Model registry to retrain", icon="🗂️")
        else:
            st.success("No significant drift. No action needed.")
        st.page_link("pages/1_Monitoring.py", label="Open the Monitoring page for details", icon="📈")

with st.expander("Reset demo data"):
    st.caption("Clears all logged predictions and outcomes so you can start a demo from a clean slate. "
               "The model registry history is kept.")
    sure = st.checkbox("I understand this deletes the logged traffic")
    if st.button("Clear logged traffic", disabled=not sure):
        con = sqlite3.connect(DB_PATH)
        try:
            con.execute("DELETE FROM predictions")
            con.execute("DELETE FROM outcomes")
            con.execute("DELETE FROM sqlite_sequence WHERE name = 'predictions'")
            con.commit()
            st.success("Logged traffic cleared.")
        except Exception as e:
            st.error(f"Could not clear the data: {e}")
        finally:
            con.close()
