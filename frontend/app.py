"""CircuitSight — Streamlit Dashboard Entrypoint (Pure Python UI)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.api_client import ApiError, get_health  # noqa: E402
from frontend.views import dashboard, inspect_pcb, model_info, products  # noqa: E402

st.set_page_config(
    page_title="CircuitSight — PCB Defect Inspection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle polished styling
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
      .cs-brand {
        font-size: 1.35rem; font-weight: 700; letter-spacing: -0.02em;
        margin-bottom: 0.15rem;
      }
      .cs-sub { font-size: 0.82rem; color: #64748b; margin-bottom: 1rem; }
      .cs-pill-ok {
        display: inline-block; padding: 0.2rem 0.6rem; border-radius: 999px;
        background: #dcfce7; color: #166534; font-size: 0.78rem; font-weight: 600;
      }
      .cs-pill-err {
        display: inline-block; padding: 0.2rem 0.6rem; border-radius: 999px;
        background: #fee2e2; color: #991b1b; font-size: 0.78rem; font-weight: 600;
      }
      div[data-testid="stMetric"] {
        background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
        padding: 0.8rem 1rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<div class="cs-brand">🔬 CircuitSight</div>', unsafe_allow_html=True)
    st.markdown('<div class="cs-sub">Reference-Aware PCB Inspection</div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "Dashboard & History",
            "Products & References",
            "Inspect PCB",
            "Model Info",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    try:
        health = get_health()
        model_tag = health.get("active_model", "none")
        device_tag = health.get("device", "cpu")
        if health.get("model_loaded"):
            st.markdown('<span class="cs-pill-ok">● API & Model Ready</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="cs-pill-err">● Model Not Loaded</span>', unsafe_allow_html=True)
        st.caption(f"Model: `{model_tag}` ({device_tag})")
    except ApiError as exc:
        st.markdown('<span class="cs-pill-err">● API Offline</span>', unsafe_allow_html=True)
        st.caption(str(exc))

    st.divider()
    st.caption(
        "Decision-support portfolio tool only. Does **not** certify PCBs as safe or manufacturing-ready."
    )

if page == "Dashboard & History":
    dashboard.render()
elif page == "Products & References":
    products.render()
elif page == "Inspect PCB":
    inspect_pcb.render()
elif page == "Model Info":
    model_info.render()
