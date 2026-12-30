"""Shared look and feel for CredGate: brown, cream and espresso, with Material icons.

Every page calls ui.setup(...) first, then ui.sidebar_status(), then ui.header(...).
"""
import os

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"
_HERE = os.path.dirname(os.path.abspath(__file__))

try:
    _VERSION = tuple(int(p) for p in st.__version__.split(".")[:2])
except Exception:
    _VERSION = (0, 0)
MATERIAL = _VERSION >= (1, 37)  # Material icons need Streamlit 1.37 or newer

# name -> (Material icon, emoji fallback for older Streamlit versions)
_ICONS = {
    "brand": ("verified_user", "🛡️"),
    "monitor": ("monitoring", "📈"),
    "simulate": ("science", "🧪"),
    "registry": ("inventory_2", "🗂️"),
    "cycle": ("autorenew", "🔁"),
    "up": ("trending_up", "🔺"),
    "down": ("trending_down", "🔻"),
    "ok": ("check_circle", "✅"),
    "stop": ("stop_circle", "⏹️"),
    "error": ("error", "❌"),
    "warn": ("warning", "⚠️"),
    "info": ("info", "ℹ️"),
    "champion": ("emoji_events", "🏆"),
    "challenger": ("model_training", "🧪"),
    "previous": ("history", "🕘"),
    "undo": ("undo", "↩️"),
    "train": ("model_training", "⚙️"),
    "compare": ("compare_arrows", "⚖️"),
    "gate": ("rule", "🚦"),
    "send": ("send", "📤"),
    "run": ("play_arrow", "▶️"),
    "reset": ("delete_sweep", "🧹"),
    "analytics": ("analytics", "📊"),
    "loan": ("account_balance", "🏦"),
    "credit": ("credit_score", "💳"),
    "list": ("fact_check", "📋"),
    "person": ("person", "👤"),
    "approve": ("check_circle", "✅"),
    "decline": ("cancel", "✖️"),
}


def ic(name: str) -> str:
    """Icon text for markdown, titles, labels and alert icons."""
    material, emoji = _ICONS[name]
    return f":material/{material}:" if MATERIAL else emoji


def kw(name: str) -> dict:
    """Keyword arguments that add an icon to a button, only when Streamlit supports it."""
    return {"icon": ic(name)} if MATERIAL else {}


CSS = """
<style>
:root {
  --espresso:#2B1B12; --brown:#7A4B2A; --caramel:#A8703F; --sand:#E6D9C8;
  --cream:#F4EBDD; --paper:#FBF8F3; --ink:#1E1612;
}
.block-container { padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1200px; }
footer { visibility: hidden; }
.stAppDeployButton, [data-testid="stAppDeployButton"] { display: none; }

h1 { color: var(--espresso); font-weight: 750; letter-spacing: -0.02em; }
h2, h3 { color: var(--espresso); font-weight: 650; letter-spacing: -0.01em; }
hr { border-color: var(--sand); }
[data-testid="stCaptionContainer"] { color: #6B5545; }

/* cards */
[data-testid="stMetric"] {
  background: #FCF8F0; border: 1px solid var(--sand); border-radius: 14px;
  padding: 14px 18px; box-shadow: 0 1px 3px rgba(43,27,18,.06);
}
[data-testid="stMetricLabel"] { color: var(--brown); }
[data-testid="stForm"] {
  background: #FCF8F0; border: 1px solid var(--sand); border-radius: 16px; padding: 1.2rem 1.4rem;
}
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px; }
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stExpander"] { border-radius: 12px; }
[data-testid="stDataFrame"] { border: 1px solid var(--sand); border-radius: 12px; overflow: hidden; }
.stButton > button, [data-testid="stFormSubmitButton"] > button { border-radius: 10px; font-weight: 600; }

/* sidebar */
[data-testid="stSidebar"] { background: var(--espresso); }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] summary, [data-testid="stSidebar"] li { color: var(--cream); }
[data-testid="stSidebarNav"] a, [data-testid="stSidebarNavLink"], [data-testid="stSidebarNavLink"] span { color: var(--cream); }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: rgba(244,235,221,.14); }
[data-testid="stSidebar"] [data-testid="stExpander"] { border-color: rgba(244,235,221,.25); }
.cg-pill { display: inline-block; padding: 4px 14px; border-radius: 999px; font-weight: 600; font-size: .85rem; }
.cg-pill.ok { background: #2F7D4F; color: #FFFFFF; }
.cg-pill.bad { background: #A63D2F; color: #FFFFFF; }
.cg-side-card {
  margin-top: .8rem; padding: 12px 16px; border-radius: 12px;
  background: rgba(244,235,221,.08); border: 1px solid rgba(244,235,221,.18);
}
.cg-side-label { color: #D9BFA3; font-size: .8rem; }
.cg-side-value { color: #F4EBDD; font-size: 1.8rem; font-weight: 700; line-height: 1.2; }

/* clearer sidebar tabs */
[data-testid="stSidebarNavLink"] {
  border: 1px solid rgba(244,235,221,.35); border-radius: 10px;
  padding: 8px 12px; margin-bottom: 8px;
}
[data-testid="stSidebarNavLink"]:hover { background: rgba(217,166,107,.25); }
[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: #A8703F !important; border-color: #D9A66B;
}
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: #FFFFFF; font-weight: 700; }

/* clearer boxes in the main area */
[data-testid="stMetric"], [data-testid="stForm"], [data-testid="stDataFrame"] {
  border: 1.5px solid #B89A7C; box-shadow: 0 3px 10px rgba(43,27,18,.12);
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div { border: 1.5px solid #7A4B2A; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
  color: #4A382B; opacity: 1;
}
/* stronger green, blue, red and amber message boxes */
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { background: #C6EBCF; border-left: 7px solid #1B7A38; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) p, [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) span { color: #0B4A1F; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) { background: #CFE0FA; border-left: 7px solid #1F5FBF; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) p, [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) span { color: #0E356F; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) { background: #F7C9C2; border-left: 7px solid #B3261E; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) p, [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) span { color: #6E120D; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { background: #FBE3A6; border-left: 7px solid #B7791F; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) p, [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) span { color: #5C3A05; }
</style>
"""


def setup(page_title: str, icon: str) -> None:
    """Must be the first Streamlit call on every page."""
    st.set_page_config(page_title=f"{page_title} | CredGate", page_icon=ic(icon), layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    logo = os.path.join(_HERE, "assets", "logo.svg")
    if os.path.exists(logo):
        try:
            st.logo(logo, size="large")
        except Exception:
            try:
                st.logo(logo)
            except Exception:
                pass


def header(title: str, subtitle: str, icon: str) -> None:
    st.title(f"{ic(icon)} {title}")
    st.caption(subtitle)


def sidebar_status() -> None:
    """API status, live model version and a demo cue card in the sidebar."""
    with st.sidebar:
        st.markdown(f"### {ic('monitor')} System status")
        try:
            health = requests.get(f"{API_URL}/health", timeout=3).json()
            version = health["champion_version"]
            st.markdown('<span class="cg-pill ok">&#9679; API online</span>', unsafe_allow_html=True)
            st.markdown(
                '<div class="cg-side-card"><div class="cg-side-label">Champion model</div>'
                f'<div class="cg-side-value">v{version}</div></div>',
                unsafe_allow_html=True,
            )
        except Exception:
            st.markdown('<span class="cg-pill bad">&#9679; API offline</span>', unsafe_allow_html=True)
            st.caption("Start it with: uvicorn app:app --port 8000")
        with st.expander("Demo path"):
            st.markdown(
                "1. Loan predictor\n"
                "2. Simulate drift (healthy, then shock)\n"
                "3. Monitoring\n"
                "4. Automated cycle\n"
                "5. Loan predictor again\n"
                "6. Model registry history"
            )


def next_step(path: str, label: str, icon: str) -> None:
    """A link at the bottom of a page that points to the next page in the demo."""
    st.divider()
    st.page_link(path, label=f"Next step: {label}", icon=ic(icon))