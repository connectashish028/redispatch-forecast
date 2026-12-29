"""app.py starts on the committed data. Streamlit Cloud redeploys on every push."""
from __future__ import annotations

from streamlit.testing.v1 import AppTest


def test_dashboard_starts(root):
    at = AppTest.from_file(str(root / 'app.py'), default_timeout=120).run()

    assert not at.exception
    assert not at.error                 # app.py shows st.error and stops when data are missing
    assert at.get('plotly_chart')       # the page got as far as its charts
