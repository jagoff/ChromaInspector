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
    st.subheader(f"Browse · {view.name}")
    col = get_collection(cfg, view.collection)
    total = col.count()
    st.caption(f"{total} documents in `{view.collection}`")

    if total == 0:
        st.info("Empty collection.")
        return

    limit_default = view.default_query_limit or cfg.ui.default_query_limit
    limit = st.slider("Limit", 1, cfg.ui.max_query_limit, limit_default)

    keys = metadata_keys(cfg, view.collection)
    with st.expander("Metadata filter (where)", expanded=False):
        st.caption("JSON `where` clause. Leave empty for no filter.")
        if keys:
            st.caption(f"Available keys: {', '.join(keys)}")
        where_raw = st.text_area("where", value="", height=100, key=f"browse_where_{view.name}")

    where = None
    if where_raw.strip():
        try:
            where = json.loads(where_raw)
        except json.JSONDecodeError as e:
            st.error(f"Invalid JSON: {e}")
            return

    kwargs = {"limit": limit, "include": ["documents", "metadatas"]}
    if where:
        kwargs["where"] = where
    try:
        result = col.get(**kwargs)
    except Exception as e:
        st.error(f"Query failed: {e}")
        return

    df = _records_to_df(result, view.display_fields)
    st.dataframe(df, width="stretch", hide_index=True)

    if cfg.features.export_csv and not df.empty:
        st.download_button(
            "Export CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name=f"{view.collection}.csv",
            mime="text/csv",
            key=f"browse_csv_{view.name}",
        )
