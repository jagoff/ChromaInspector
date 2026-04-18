from __future__ import annotations

import pandas as pd
import streamlit as st

from ..chroma_client import list_collections
from ..config import AppConfig


def render(cfg: AppConfig) -> None:
    st.subheader("Collections")
    try:
        rows = list_collections(cfg)
    except Exception as e:
        st.error(f"Failed to open ChromaDB: {e}")
        return
    if not rows:
        st.info("No collections found.")
        return

    df = pd.DataFrame([
        {
            "name": r["name"],
            "count": r["count"],
            "metadata": ", ".join(f"{k}={v}" for k, v in (r["metadata"] or {}).items()) or "—",
        }
        for r in rows
    ])
    df = df.sort_values("count", ascending=False).reset_index(drop=True)
    st.dataframe(df, width="stretch", hide_index=True)

    configured = {v.collection for v in cfg.views}
    missing = configured - {r["name"] for r in rows}
    if missing:
        st.warning(f"Views point at missing collections: {sorted(missing)}")

    if cfg.features.export_csv:
        st.download_button(
            "Export CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="collections.csv",
            mime="text/csv",
        )
