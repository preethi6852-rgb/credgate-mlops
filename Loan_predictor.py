"""CredGate website, page 1: Loan predictor.

Run (with the API already running in another terminal):
    streamlit run streamlit_app.py
Later pages go in a folder called  pages/  and appear in the sidebar automatically.
"""
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "other",
            "major_purchase", "small_business", "car", "medical", "moving",
            "vacation", "house", "wedding", "renewable_energy", "educational"]
STATES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO "
          "MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC").split()

st.set_page_config(page_title="CredGate", page_icon="🛡️", layout="centered")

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


# ---- sidebar: live status of the serving API ----
with st.sidebar:
    st.header("System status")
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        st.success("API online")
        st.metric("Champion model version", health["champion_version"])
    except Exception:
        st.error("API offline")
        st.caption("Start it with:  uvicorn app:app --port 8000")

# ---- main page ----
st.title("CredGate — Credit Risk Monitor")
st.subheader("Loan default risk predictor")
st.caption("Enter a loan application. The current champion model returns a default-risk score. "
           "Every prediction is logged so the system can watch for drift.")

with st.form("loan_form"):
    left, right = st.columns(2)
    with left:
        loan_amnt = st.number_input("Loan amount ($)", 1000, 40000, 10000, step=500)
        annual_inc = st.number_input("Annual income ($)", 10000, 500000, 60000, step=1000)
        emp_length = st.slider("Employment length (years)", 0, 10, 5)
        dti = st.number_input("Debt-to-income ratio (%)", 0.0, 60.0, 15.0, step=0.5)
        fico = st.slider("FICO score", 660, 850, 690)
        delinq_2yrs = st.number_input("Delinquencies in last 2 years", 0, 20, 0)
        home_ownership = st.selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])
    with right:
        open_acc = st.number_input("Open credit accounts", 0, 60, 8)
        total_acc = st.number_input("Total credit accounts", 0, 100, 20)
        pub_rec = st.number_input("Public records", 0, 20, 0)
        revol_bal = st.number_input("Revolving balance ($)", 0, 500000, 12000, step=500)
        revol_util = st.number_input("Revolving utilization (%)", 0.0, 150.0, 45.0, step=1.0)
        verification_status = st.selectbox("Income verification",
                                           ["Verified", "Source Verified", "Not Verified"])
        purpose = st.selectbox("Loan purpose", PURPOSES)
        addr_state = st.selectbox("State", STATES, index=STATES.index("CA"))
    submitted = st.form_submit_button("Get risk score", use_container_width=True)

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
        st.error(f"Could not get a prediction. Is the API running? ({e})")
    else:
        risk = result["default_risk"]
        c1, c2 = st.columns(2)
        c1.metric("Estimated default risk", f"{risk:.1%}")
        c2.metric("Scored by model version", result["model_version"])
        st.progress(min(risk, 1.0))
        st.caption("For reference, about 14% of loans in the 2012-15 training data defaulted.")

        reasons = result.get("reasons") or {}
        raises, lowers = reasons.get("raises_risk", []), reasons.get("lowers_risk", [])
        raises = [r for r in raises if r["influence"] >= 0.01]
        lowers = [r for r in lowers if r["influence"] >= 0.01]
        if raises or lowers:
            st.subheader("Why this score?")
            col_up, col_down = st.columns(2)
            col_up.markdown("**What raised the risk**")
            for r in raises:
                col_up.write(f"- {LABELS.get(r['feature'], r['feature'])} = {fmt(r['value'])} "
                             f"(influence {r['influence']:.0%})")
            if not raises:
                col_up.write("- nothing notable")
            col_down.markdown("**What lowered the risk**")
            for r in lowers:
                col_down.write(f"- {LABELS.get(r['feature'], r['feature'])} = {fmt(r['value'])} "
                               f"(influence {r['influence']:.0%})")
            if not lowers:
                col_down.write("- nothing notable")
            st.caption("Influence is each factor's share of the total push on this score. "
                       "It explains what the model does, not what causes default.")