"""Human approval step: a person confirms or declines a promotion the gate has recommended."""
import streamlit as st

import registry as reg
import ui


def _finish(level: str, text: str) -> None:
    """Remember the message, reset the form for next time, and redraw the page."""
    st.session_state["approval_n"] = st.session_state.get("approval_n", 0) + 1
    st.session_state.pop("cmp", None)
    result = st.session_state.get("cycle_result")
    if result and result.get("outcome") == "recommended":
        # Keep the cycle's steps on screen and show the decision where the form was.
        result["outcome"], result["final"] = "decided", (level, text)
    else:
        st.session_state["msg"] = (level, text)
        st.session_state.pop("cycle_result", None)
    st.rerun()


def approval_panel(cmp: dict, margin: float, trigger: str, key: str) -> None:
    """Show the approval form for a recommended promotion."""
    if (cmp["champion_version"] != reg.version_of("champion")
            or cmp["challenger_version"] != reg.version_of("challenger")):
        st.warning("The registry has changed since this recommendation was made. "
                   "Run the comparison again.", icon=ui.ic("warn"))
        return

    n = st.session_state.get("approval_n", 0)
    st.markdown(f"**{ui.ic('person')} Approval required**")
    st.caption("In a regulated lender a person signs off before a credit model changes. "
               "Your name and reason are saved in the History.")
    with st.form(f"{key}_approval_{n}"):
        approver = st.text_input("Approver name")
        reason = st.text_area("Reason for the decision", height=90)
        c1, c2 = st.columns(2)
        approve = c1.form_submit_button("Approve and promote", type="primary", **ui.kw("approve"))
        decline = c2.form_submit_button("Decline", **ui.kw("decline"))

    if approve or decline:
        who, why = approver.strip(), reason.strip()
        if not who or not why:
            st.error("Enter your name and a reason before deciding.", icon=ui.ic("error"))
            return
        details = {"margin": margin, "trigger": trigger, "approver": who, "reason": why, **cmp}
        if approve:
            reg.promote(details)
            _finish("success", f"Promoted by {who}: champion is now v{cmp['challenger_version']}.")
        else:
            reg.log_event("declined", cmp["champion_version"], cmp["challenger_version"], details)
            _finish("warning", f"Declined by {who}. The champion stays live.")