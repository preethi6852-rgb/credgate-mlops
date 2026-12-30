"""CredGate page 5: Automated cycle."""
import streamlit as st

import ui
from approval import approval_panel
from cycle import run_cycle

ui.setup("Automated cycle", "cycle")
ui.sidebar_status()
ui.header("Automated cycle", "One click checks the latest traffic for drift, gets a challenger and "
          "compares it with the champion on unseen loans. If it passes the gate, a person decides "
          "whether to promote it.", "cycle")

if "msg" in st.session_state:
    level, text = st.session_state.pop("msg")
    getattr(st, level)(text, icon=ui.ic("ok" if level == "success" else "warn"))

# how it works, at a glance
steps_info = [("monitor", "1. Check drift", "Compare the latest traffic with the training data."),
              ("challenger", "2. Get a challenger", "Use a newer model, or train one."),
              ("compare", "3. Compare", "Score both models on loans neither has seen."),
              ("gate", "4. Gate and approval", "Recommend a clear winner, then a person approves.")]
for col, (icon_name, title, text) in zip(st.columns(4), steps_info):
    with col.container(border=True):
        st.markdown(f"**{ui.ic(icon_name)} {title}**")
        st.caption(text)

with st.container(border=True):
    left, right = st.columns(2)
    last_n = left.slider("Look at the latest N predictions", 100, 1000, 500, 100)
    margin_pct = right.slider("Required PR-AUC improvement (%)", 0.0, 10.0, 2.0, 0.5)
    train_if_needed = st.checkbox("Train a new challenger if no newer model exists (takes a few minutes)")
    run = st.button("Run automated cycle", type="primary", **ui.kw("run"))

if run:
    with st.spinner("Running the cycle..."):
        st.session_state["cycle_result"] = run_cycle(
            last_n=last_n, margin=margin_pct / 100, train_if_needed=train_if_needed,
            require_approval=True)

result = st.session_state.get("cycle_result")
if result:
    st.subheader(f"{ui.ic('list')} What the cycle did")
    for s in result["steps"]:
        if s["status"] == "ok":
            show, icon = st.success, ui.ic("ok")
        elif s["status"] == "error":
            show, icon = st.error, ui.ic("error")
        else:
            show, icon = st.info, ui.ic("stop")
        show(f"**{s['step']}:** {s['detail']}", icon=icon)

    outcome = result["outcome"]
    if outcome == "recommended":
        with st.container(border=True):
            approval_panel(result["comparison"], result["margin"], "automated cycle", "cycle")
    elif outcome == "decided":
        level, text = result["final"]
        getattr(st, level)(f"**Cycle complete.** {text}",
                           icon=ui.ic("champion" if level == "success" else "warn"))
    elif outcome == "rejected":
        st.warning("The challenger did not clear the gate. The champion stays live.", icon=ui.ic("warn"))
    elif outcome in ("no_drift", "no_traffic", "no_challenger"):
        st.info("The cycle stopped without changing the model.", icon=ui.ic("info"))
    else:
        st.error("The cycle hit an error. See the step above.", icon=ui.ic("error"))

ui.next_step("Loan_predictor.py", "score the same loan and see which model version is live", "brand")