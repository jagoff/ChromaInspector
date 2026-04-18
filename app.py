from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.chroma_client import snapshot_location  # noqa: E402
from src.config import load_config  # noqa: E402
from src.views import browse, collections, dashboard, inspect, search  # noqa: E402


def main() -> None:
    try:
        cfg = load_config(ROOT / "config.yaml")
    except Exception as e:
        st.error(f"Failed to load config.yaml: {e}")
        st.stop()

    st.set_page_config(page_title=cfg.ui.page_title, layout="wide")
    st.title(cfg.ui.page_title)

    with st.sidebar:
        st.markdown("### Connection")
        if cfg.chroma.mode == "persistent":
            st.caption(f"persistent · `{cfg.chroma.resolved_path()}`")
            st.caption("read-only SQLite (safe with live writers)")
        else:
            scheme = "https" if cfg.chroma.ssl else "http"
            st.caption(f"http · {scheme}://{cfg.chroma.host}:{cfg.chroma.port}")
        st.caption(f"theme hint: {cfg.ui.theme_hint}")

        st.markdown("### Views")
        view_names = [v.name for v in cfg.views]
        options = ["Dashboard", "Collections overview"] + view_names
        choice = st.radio("Navigate", options, label_visibility="collapsed")

        if choice not in ("Dashboard", "Collections overview"):
            st.markdown("### Mode")
            mode = st.radio(
                "Mode", ["Browse", "Filter", "Inspect"], label_visibility="collapsed"
            )
        else:
            mode = None

        st.markdown("### Flags")
        st.caption(f"delete: {cfg.features.allow_delete}")
        st.caption(f"add: {cfg.features.allow_add}")
        st.caption(f"export_csv: {cfg.features.export_csv}")
        st.caption(f"show_embeddings: {cfg.features.show_embeddings}")

    if choice == "Dashboard":
        dashboard.render(cfg)
        return

    if choice == "Collections overview":
        collections.render(cfg)
        return

    view = cfg.view_by_name(choice)
    if view is None:
        st.error(f"Unknown view: {choice}")
        return

    if mode == "Browse":
        browse.render(cfg, view)
    elif mode == "Filter":
        search.render(cfg, view)
    elif mode == "Inspect":
        inspect.render(cfg, view)


if __name__ == "__main__":
    main()
