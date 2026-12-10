"""
ReelSense — application entry point.

The router registers every page with a clean title, icon and URL slug so the
sidebar navigation looks and behaves like a real product rather than the
default Streamlit file list.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="ReelSense — Discover what you'll love",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("pages/0_Home.py", title="Home", icon="🏠", url_path="home", default=True),
    st.Page("pages/1_Discover.py", title="Discover", icon="🍿", url_path="discover"),
    st.Page("pages/2_Personalize.py", title="Personalize", icon="🎛️", url_path="personalize"),
    st.Page(
        "pages/3_Recommendations.py",
        title="Recommendations",
        icon="🎬",
        url_path="recommendations",
    ),
    st.Page("pages/4_AI_Insights.py", title="AI Insights", icon="🧠", url_path="insights"),
    st.Page(
        "pages/5_How_It_Works.py",
        title="How It Works",
        icon="📚",
        url_path="how-it-works",
    ),
    st.Page("pages/6_About.py", title="About", icon="ℹ️", url_path="about"),
]

st.navigation(pages, position="sidebar").run()
