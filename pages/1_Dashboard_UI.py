"""
pages/1_Dashboard_UI.py

Embeds the standalone site_sentinel_mobile.html design inside the existing
Streamlit app as a second page. Streamlit auto-detects anything in a
`pages/` folder next to app.py and adds it to the sidebar navigation.

Place site_sentinel_mobile.html in the SAME folder as app.py (one level
up from this pages/ folder) for the path below to work.
"""

import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path

st.set_page_config(page_title="Site Sentinel AI — Dashboard UI", layout="centered")

html_path = Path(__file__).parent.parent / "site_sentinel_mobile.html"

if not html_path.exists():
    st.error(
        f"Couldn't find {html_path.name}. Make sure it's saved in the same "
        f"folder as app.py (not inside the pages/ folder)."
    )
else:
    html_content = html_path.read_text(encoding="utf-8")
    # height should roughly match the design's natural scroll length;
    # scrolling=True lets the user scroll within the embedded frame
    components.html(html_content, height=1400, scrolling=True)