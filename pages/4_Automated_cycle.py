"""CredGate website, page 5: Automated cycle."""
import streamlit as st

from cycle import run_cycle

st.set_page_config(page_title="Automated cycle - CredGate", page_icon="🤖", layout="wide")
st.title("🤖 Automated cycle")
st.caption("One click runs the whole loop: check the latest traffic for drift, get a challenger, "
           "compare it with the champion on unseen loans, and promote it only if it passes the gate.")

left, right = st.columns(2)
last_n = left.slider("Look at the latest N predictions", 100, 1000, 500, 100)
margin_pct = right.slider("Required PR-AUC improvement (%)", 0.0, 10.0, 2.0, 0.5)
train_if_needed = st.checkbox("Train a new challenger if no newer model exists (takes a few minutes)")

if st.button("Run automated cycle", type="primary"):
    with st.spinner("Running the cycle..."):
        result = run_cycle(last_n=last_n, margin=margin_pct / 100, train_if_needed=train_if_needed)

    icons = {"ok": "✅", "stop": "⏹️", "error": "❌"}
    for s in result["steps"]:
        st.markdown(f"{icons.get(s['status'], '•')} **{s['step']}:** {s['detail']}")

    outcome = result["outcome"]
    if outcome == "promoted":
        st.success("A better model was found and promoted. Score a loan on the predictor page "
                   "to see the new version serving.")
    elif outcome == "rejected":
        st.warning("The challenger did not clear the gate. The champion stays live.")
    elif outcome in ("no_drift", "no_traffic", "no_challenger"):
        st.info("The cycle stopped without changing the model.")
    else:
        st.error("The cycle hit an error. See the step above.")
