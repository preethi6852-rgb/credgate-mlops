"""CredGate public demo: live predictor plus saved results. Read-only, no login, stores nothing itself."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import xgboost as xgb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from features import CAT_COLS, build_features  # noqa: E402  (same function the local app uses)

REPO_URL = "https://github.com/preethi6852-rgb/credgate-mlops"
REFERENCE_RATE = 0.14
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


@st.cache_resource
def load_model():
    info = json.loads((HERE / "model_info.json").read_text(encoding="utf-8"))
    booster = xgb.Booster()
    booster.load_model(str(HERE / "model.json"))
    return booster, info


def score(booster, X) -> float:
    best = booster.attr("best_iteration")
    rounds = (0, int(best) + 1) if best is not None else (0, 0)
    return float(booster.predict(xgb.DMatrix(X), iteration_range=rounds)[0])


def explain(booster, X, inputs, top=3):
    contribs = booster.predict(xgb.DMatrix(X), pred_contribs=True)[0][:-1]
    grouped = {}
    for name, c in zip(X.columns, contribs):
        base = next((col for col in CAT_COLS if name.startswith(col + "_")), name)
        grouped[base] = grouped.get(base, 0.0) + float(c)
    total = sum(abs(v) for v in grouped.values()) or 1.0
    ranked = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)

    def lines(sign):
        picked = [(f, c) for f, c in ranked if c * sign > 0][:top]
        out = []
        for f, c in picked:
            share, v = abs(c) / total, inputs[f]
            if share >= 0.01:
                value = v if isinstance(v, str) else f"{v:,.0f}" if float(v).is_integer() else v
                out.append(f"- {LABELS[f]} = **{value}** (influence {share:.0%})")
        return "\n".join(out) or "Nothing notable."

    return lines(1), lines(-1)


st.set_page_config(page_title="CredGate | Credit risk demo", page_icon="🛡️", layout="wide")
logo = ROOT / "assets" / "logo.svg"
if logo.exists():
    st.logo(str(logo), size="large")

with st.sidebar:
    st.markdown("### About this demo")
    st.write("Public, read-only version of CredGate. The predictor is live; the other tabs show "
             "saved results from the full project.")
    st.link_button("Full project on GitHub", REPO_URL)

booster, info = load_model()
st.title("CredGate — Credit Risk Predictor")
st.caption("A student demo on historical Lending Club data. Not a real lending decision.")

tab_predict, tab_monitor, tab_approve, tab_history = st.tabs(
    ["Predictor", "Monitoring", "Approval", "History"])

with tab_predict:
    with st.form("loan_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            loan_amnt = st.number_input("Loan amount ($)", 1000, 40000, 10000, step=500)
            purpose = st.selectbox("Loan purpose", PURPOSES)
            annual_inc = st.number_input("Annual income ($)", 10000, 500000, 60000, step=1000)
            emp_length = st.slider("Employment length (years)", 0, 10, 5)
            home_ownership = st.selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])
        with col2:
            fico = st.slider("FICO score", 660, 850, 690)
            dti = st.number_input("Debt-to-income ratio (%)", 0.0, 60.0, 15.0, step=0.5)
            revol_util = st.number_input("Revolving utilization (%)", 0.0, 150.0, 45.0, step=1.0)
            revol_bal = st.number_input("Revolving balance ($)", 0, 500000, 12000, step=500)
            total_acc = st.number_input("Total credit accounts", 0, 100, 20)
        with col3:
            delinq_2yrs = st.number_input("Delinquencies in last 2 years", 0, 20, 0)
            open_acc = st.number_input("Open credit accounts", 0, 60, 8)
            pub_rec = st.number_input("Public records", 0, 20, 0)
            verification_status = st.selectbox("Income verification",
                                               ["Verified", "Source Verified", "Not Verified"])
            addr_state = st.selectbox("State", STATES, index=STATES.index("CA"))
        submitted = st.form_submit_button("Get risk score", type="primary", use_container_width=True)

    if submitted:
        inputs = {
            "loan_amnt": loan_amnt, "emp_length": emp_length, "annual_inc": annual_inc,
            "dti": dti, "delinq_2yrs": delinq_2yrs, "fico": fico, "open_acc": open_acc,
            "pub_rec": pub_rec, "revol_bal": revol_bal, "revol_util": revol_util,
            "total_acc": total_acc, "home_ownership": home_ownership,
            "verification_status": verification_status, "purpose": purpose,
            "addr_state": addr_state,
        }
        X = build_features(pd.DataFrame([inputs]), columns=info["columns"])
        risk = score(booster, X)
        ratio = risk / REFERENCE_RATE
        band = "Lower than" if ratio < 0.6 else "Around" if ratio <= 1.5 else "Higher than"

        with st.container(border=True):
            a, b = st.columns(2)
            a.metric("Estimated default risk", f"{risk:.1%}")
            b.metric("Model version", info["version"])
            st.progress(min(risk, 1.0))
            st.caption(f"{band} the portfolio average. About 14% of loans in the 2012-15 data defaulted.")

        raised, lowered = explain(booster, X, inputs)
        st.subheader("Why this score?")
        up, down = st.columns(2)
        with up.container(border=True):
            st.markdown("**What raised the risk**")
            st.markdown(raised)
        with down.container(border=True):
            st.markdown("**What lowered the risk**")
            st.markdown(lowered)
        st.caption("This explains what the model does, not what causes default.")


def saved(filename, caption):
    st.info("Saved results from the full project. This page is view-only.")
    path = ROOT / "docs" / "images" / filename
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.caption("Screenshot not available.")


with tab_monitor:
    st.subheader("Drift monitoring")
    st.markdown("Replayed traffic, 500 loans each. A feature is flagged at PSI 0.2 or more, and drift "
                "is declared when at least 20% of features are flagged.\n\n"
                "| Traffic | Features flagged | Decision |\n|---|---|---|\n"
                "| Healthy (late 2013) | 0 of 15 | No drift |\n"
                "| Real 2015 loans | 1 of 15 | No retrain needed |\n"
                "| Simulated downturn | 4 of 15 | Retrain recommended |")
    saved("monitoring_shock.png", "Monitoring after a simulated downturn")

with tab_approve:
    st.subheader("Gate and human approval")
    st.markdown("On 162,236 unseen loans, challenger v3 improved PR-AUC by 6.4% over champion v1 "
                "(0.229 to 0.244), above the 2% requirement. A person must then enter a name and "
                "reason to approve or decline.")
    saved("model_registry.png", "Model registry: comparison and approval")
    saved("automated_cycle.png", "Automated cycle")

with tab_history:
    st.subheader("Audit trail")
    st.markdown("Promotions, rollbacks and approval reasons are recorded.")
    saved("history.png", "History in the full project")