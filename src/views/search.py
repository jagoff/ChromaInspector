from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from ..chroma_client import get_collection, metadata_keys
from ..config import AppConfig, ViewConfig


def _records_to_df(result: dict, display_fields: list[str]) -> pd.DataFrame:
    ids = result.get("ids") or []
    docs = result.get("documents") or [None] * len(ids)
    metas = result.get("metadatas") or [{}] * len(ids)
    rows = []
    for i, _id in enumerate(ids):
        meta = metas[i] or {}
        row = {"id": _id}
        if display_fields:
            for f in display_fields:
                row[f] = meta.get(f)
        else:
            row.update(meta)
        doc = docs[i]
        row["document"] = (doc[:200] + "…") if doc and len(doc) > 200 else doc
        rows.append(row)
    return pd.DataFrame(rows)


def render(cfg: AppConfig, view: ViewConfig) -> None:
    st.subheader(f"Filter · {view.name}")
    st.caption(
        "Metadata-only filtering (read-only SQLite). For semantic search use `rag query` "
        "or the obsidian-rag web UI — those have the right embedder wired up."
    )

    saved_for_view = [q for q in cfg.saved_queries if q.view == view.name]
    if saved_for_view:
        cols = st.columns(len(saved_for_view))
        for i, q in enumerate(saved_for_view):
            if cols[i].button(q.name, key=f"saved_{view.name}_{q.name}"):
                st.session_state[f"search_where_{view.name}"] = (
                    json.dumps(q.where, indent=2) if q.where else ""
                )

    keys = metadata_keys(cfg, view.collection)
    if keys:
        st.caption(f"Metadata keys (sampled): {', '.join(keys)}")
    st.caption(
        "Supported ops in `where`: plain equality, `$eq`, `$ne`, `$in`, `$contains` (substring)."
    )
    where_raw = st.text_area(
        "where (JSON)",
        key=f"search_where_{view.name}",
        height=120,
        placeholder='{"folder": "00-Inbox"}',
    )

    limit_default = view.default_query_limit or cfg.ui.default_query_limit
    limit = st.slider(
        "Results", 1, cfg.ui.max_query_limit, limit_default, key=f"search_limit_{view.name}"
    )

    if not st.button("Run", key=f"search_run_{view.name}"):
        return

    where = None
    if where_raw.strip():
        try:
            where = json.loads(where_raw)
        except json.JSONDecodeError as e:
            st.error(f"Invalid where JSON: {e}")
            return

    if not where:
        st.warning("Provide a where filter.")
        return

    col = get_collection(cfg, view.collection)
    try:
        result = col.get(where=where, limit=limit)
    except Exception as e:
        st.error(f"Filter failed: {e}")
        return

    df = _records_to_df(result, view.display_fields)
    if df.empty:
        st.info("No results.")
        return
    st.dataframe(df, width="stretch", hide_index=True)

    if cfg.features.export_csv:
        st.download_button(
            "Export CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name=f"{view.collection}-filter.csv",
            mime="text/csv",
            key=f"search_csv_{view.name}",
        )
