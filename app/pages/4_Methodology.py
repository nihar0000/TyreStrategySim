"""Methodology: renders docs/methodology.md and lists the design decisions (ADRs)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from _shared import REPO_ROOT, footer  # noqa: E402

st.set_page_config(page_title="Methodology", page_icon="🏁", layout="wide")

docs = REPO_ROOT / "docs"
methodology = docs / "methodology.md"
if methodology.exists():
    st.markdown(methodology.read_text(encoding="utf-8"))
else:
    st.error("docs/methodology.md is missing from this deployment.")

adrs = sorted((docs / "adr").glob("[0-9][0-9][0-9][0-9]-*.md"))
if adrs:
    st.header("Design decisions (ADRs)")
    for path in adrs:
        text = path.read_text(encoding="utf-8")
        title = next(
            (line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("#")),
            path.stem,
        )
        with st.expander(title):
            st.markdown(text)
else:
    st.warning("docs/adr/ is missing from this deployment, so the design decisions can't be shown.")
footer()
