"""CredGate page 1: loan default risk predictor.

Run (with the API already running in another terminal):
    streamlit run Loan_predictor.py
"""
import requests
import streamlit as st

import ui

API_URL = ui.API_URL
REFERENCE_RATE = 0.14  # about 14% of loans in the 2012-15 training data defaulted

PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "other",
            "major_purchase", "small_business", "car", "medical", "moving",
            "vacation", "house", "wedding", "renewable_energy", "educational"]
STATES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO "
          "MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC").split()

LABELS = {
    "loan_amnt": "Loan amount", "emp_length": "Employment length", "annual_inc": "Annual income",
    "dti": "Debt-to-income ratio", "delinq_2yrs": "Recent delinquencies", "fico": "FICO score",
    "open_acc": "Open accounts", "pub_rec": "Public records", "revol_bal": "Revolving balance",
    "revol_util": "Revolving utilization", "total_acc": "Total accounts",
    "home_ownership": "Home ownership", "verification_status": "Income verification",
    "purpose": "Loan purpose", "addr_state": "State",
}


def fmt(v):
    if isinstance(v, (int, float)) and float(v).is_integer():
        return f"{v:,.0f}"
    return str(v)


ui.setup("Loan predictor", "brand")
ui.sidebar_status()
ui.header("CredGate — Credit Risk Monitor",
          "Score a loan application with the live champion model. "
          "Every prediction is logged so the system can watch for drift.", "brand")

with st.form("loan_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"**{ui.ic('loan')} Loan and applicant**")
        loan_amnt = st.number_input("Loan amount ($)", 1000, 40000, 10000, step=500)
        purpose = st.selectbox("Loan purpose", PURPOSES)
        annual_inc = st.number_input("Annual income ($)", 10000, 500000, 60000, step=1000)
        emp_length = st.slider("Employment length (years)", 0, 10, 5)
        home_ownership = st.selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])
    with col2:
        st.markdown(f"**{ui.ic('credit')} Credit profile**")
        fico = st.slider("FICO score", 660, 850, 690)
        dti = st.number_input("Debt-to-income ratio (%)", 0.0, 60.0, 15.0, step=0.5)
        revol_util = st.number_input("Revolving utilization (%)", 0.0, 150.0, 45.0, step=1.0)
        revol_bal = st.number_input("Revolving balance ($)", 0, 500000, 12000, step=500)
        total_acc = st.number_input("Total credit accounts", 0, 100, 20)
    with col3:
        st.markdown(f"**{ui.ic('list')} History and checks**")
        delinq_2yrs = st.number_input("Delinquencies in last 2 years", 0, 20, 0)
        open_acc = st.number_input("Open credit accounts", 0, 60, 8)
        pub_rec = st.number_input("Public records", 0, 20, 0)
        verification_status = st.selectbox("Income verification",
                                           ["Verified", "Source Verified", "Not Verified"])
        addr_state = st.selectbox("State", STATES, index=STATES.index("CA"))
    submitted = st.form_submit_button("Get risk score", type="primary",
                                      use_container_width=True, **ui.kw("analytics"))

if submitted:
    payload = {
        "loan_amnt": loan_amnt, "emp_length": emp_length, "annual_inc": annual_inc,
        "dti": dti, "delinq_2yrs": delinq_2yrs, "fico": fico, "open_acc": open_acc,
        "pub_rec": pub_rec, "revol_bal": revol_bal, "revol_util": revol_util,
        "total_acc": total_acc, "home_ownership": home_ownership,
        "verification_status": verification_status, "purpose": purpose,
        "addr_state": addr_state,
    }
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        resp.raise_for_status()
        result = resp.json()
    except Exception as e:
        st.error(f"Could not get a prediction. Is the API running? ({e})", icon=ui.ic("error"))
    else:
        risk = result["default_risk"]
        ratio = risk / REFERENCE_RATE
        if ratio < 0.6:
            band, text, icon = st.success, "Lower than the portfolio average", ui.ic("down")
        elif ratio <= 1.5:
            band, text, icon = st.info, "Around the portfolio average", ui.ic("info")
        else:
            band, text, icon = st.warning, "Higher than the portfolio average", ui.ic("up")

        with st.container(border=True):
            r1, r2, r3 = st.columns([1, 1, 1.6])
            r1.metric("Estimated default risk", f"{risk:.1%}")
            r2.metric("Scored by model version", result["model_version"])
            with r3:
                band(f"{text}. About 14% of loans in the 2012-15 training data defaulted.", icon=icon)
            st.progress(min(risk, 1.0))

        reasons = result.get("reasons") or {}
        raises = [r for r in reasons.get("raises_risk", []) if r["influence"] >= 0.01]
        lowers = [r for r in reasons.get("lowers_risk", []) if r["influence"] >= 0.01]
        if raises or lowers:
            st.subheader(f"{ui.ic('analytics')} Why this score?")
            col_up, col_down = st.columns(2)
            with col_up.container(border=True):
                st.markdown(f"**{ui.ic('up')} What raised the risk**")
                for r in raises:
                    st.markdown(f"- {LABELS.get(r['feature'], r['feature'])} = **{fmt(r['value'])}** "
                                f"(influence {r['influence']:.0%})")
                if not raises:
                    st.caption("Nothing notable.")
            with col_down.container(border=True):
                st.markdown(f"**{ui.ic('down')} What lowered the risk**")
                for r in lowers:
                    st.markdown(f"- {LABELS.get(r['feature'], r['feature'])} = **{fmt(r['value'])}** "
                                f"(influence {r['influence']:.0%})")
                if not lowers:
                    st.caption("Nothing notable.")
            st.caption("Influence is each factor's share of the total push on this score. "
                       "It explains what the model does, not what causes default.")

ui.next_step("pages/2_Simulate_drift.py", "simulate drift and watch the monitor", "simulate")