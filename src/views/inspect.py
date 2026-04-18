from __future__ import annotations

import json

import streamlit as st

from ..chroma_client import get_collection
from ..config import AppConfig, ViewConfig


def render(cfg: AppConfig, view: ViewConfig) -> None:
    st.subheader(f"Inspect · {view.name}")
    col = get_collection(cfg, view.collection)

    doc_id = st.text_input("Document ID", key=f"inspect_id_{view.name}")
    if not doc_id:
        st.caption("Paste a document ID to see its full document, metadata, and embedding.")
        return

    try:
        result = col.get(ids=[doc_id], limit=1)
    except Exception as e:
        st.error(f"Lookup failed: {e}")
        return

    ids = result.get("ids") or []
    if not ids:
        st.warning(f"No document with id `{doc_id}` in `{view.collection}`.")
        return

    meta = (result.get("metadatas") or [{}])[0] or {}
    doc = (result.get("documents") or [None])[0]

    st.markdown("**Metadata**")
    st.json(meta)

    st.markdown("**Document**")
    st.text_area("document", value=doc or "", height=240, label_visibility="collapsed")

    st.caption(
        "Read-only mode (direct SQLite). Embeddings and delete are not available here — "
        "use the obsidian-rag CLI to mutate the index."
    )
