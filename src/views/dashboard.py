from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from ..chroma_client import (
    db_size_bytes,
    metadata_key_histogram,
    segment_counts,
    string_value_histogram,
)
from ..config import AppConfig
from ..metrics import (
    chat_timings,
    percentile,
    recent_evals,
    recent_feedback,
    recent_queries,
    recent_resource_samples,
)


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def render(cfg: AppConfig) -> None:
    st.subheader("Dashboard")
    try:
        counts = segment_counts(cfg)
    except Exception as e:
        st.error(f"Failed to read stats: {e}")
        return

    # Only surface production collections (count > 0). Empty ones are leftover
    # scaffolding from obsidian-rag startup and shouldn't pollute the dashboard.
    empty = [r for r in counts if r["n"] == 0]
    counts = [r for r in counts if r["n"] > 0]

    if empty:
        st.warning(
            "Empty collections detected (auto-recreated by `rag index`): "
            + ", ".join(r["name"] for r in empty)
            + " — delete via `chromadb.PersistentClient(...).delete_collection(name)`."
        )

    total_collections = len(counts)
    total_embeddings = sum(r["n"] for r in counts)
    dims = sorted({r["dim"] for r in counts if r["dim"]})
    size = db_size_bytes(cfg)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Collections", total_collections)
    c2.metric("Embeddings", f"{total_embeddings:,}")
    c3.metric("Dimensions", ", ".join(str(d) for d in dims) or "—")
    c4.metric("DB size", _human_size(size))

    st.markdown("### Embeddings per collection")
    df = pd.DataFrame(counts).rename(
        columns={"name": "collection", "n": "count", "dim": "dimension"}
    )[["collection", "count", "dimension"]]

    if df.empty:
        st.info("No collections.")
        return

    def _short(name: str) -> str:
        # strip `obsidian_` prefix and any trailing `_<8hex>` vault hash
        n = name.removeprefix("obsidian_")
        parts = n.rsplit("_", 1)
        if len(parts) == 2 and len(parts[1]) == 8 and all(c in "0123456789abcdef" for c in parts[1]):
            n = f"{parts[0]} · {parts[1]}"
        return n

    df["label"] = df["collection"].map(_short)
    chart_df = df.set_index("label")["count"]
    st.bar_chart(chart_df, horizontal=True, height=max(120, 40 * len(chart_df)))

    st.dataframe(
        df[["collection", "count", "dimension"]],
        width="stretch",
        hide_index=True,
    )

    configured_cols = [v.collection for v in cfg.views]
    existing = {r["name"] for r in counts}
    missing = [c for c in configured_cols if c not in existing]
    if missing:
        st.warning(f"Views point at missing collections: {missing}")

    st.markdown("### Collection deep-dive")
    selectable = [r["name"] for r in counts if r["n"] > 0]
    if not selectable:
        return
    selected = st.selectbox("Collection", selectable)

    colA, colB = st.columns(2)
    with colA:
        st.caption("Metadata key coverage")
        keys = metadata_key_histogram(cfg, selected)
        if keys:
            kdf = pd.DataFrame(keys)
            total = sum(r["n"] for r in counts if r["name"] == selected) or 1
            kdf["coverage %"] = (kdf["n"] / total * 100).round(1)
            st.dataframe(kdf, width="stretch", hide_index=True)
        else:
            st.info("No metadata.")

    with colB:
        st.caption("Top values by key")
        if keys:
            default_key = next(
                (k["key"] for k in keys if k["key"] in ("folder", "tags", "source")),
                keys[0]["key"],
            )
            chosen_key = st.selectbox(
                "Key", [k["key"] for k in keys], index=[k["key"] for k in keys].index(default_key)
            )
            vals = string_value_histogram(cfg, selected, chosen_key)
            if vals:
                vdf = pd.DataFrame(vals)
                st.dataframe(vdf, width="stretch", hide_index=True)
            else:
                st.info("No string values for this key.")

    _render_performance_section()
    _render_eval_section()
    _render_feedback_section()
    _render_queries_section()
    _render_resources_section()


def _ms(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v / 1000:.2f}s" if v >= 1000 else f"{v:.0f}ms"


@st.fragment(run_every=3)
def _render_performance_section() -> None:
    st.markdown("### Chat performance")
    timings = chat_timings(limit=200)
    if not timings:
        st.caption("No [chat-timing] entries in web.log yet.")
        return

    totals = [t["total"] for t in timings if "total" in t]
    ttfts = [t["ttft"] for t in timings if "ttft" in t]
    retrieves = [t["retrieve"] for t in timings if "retrieve" in t]
    prefills = [t["llm_prefill"] for t in timings if "llm_prefill" in t]
    decodes = [t["llm_decode"] for t in timings if "llm_decode" in t]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Requests", len(timings))
    c2.metric("p50 total", _ms(percentile(totals, 50)))
    c3.metric("p95 total", _ms(percentile(totals, 95)))
    c4.metric("p99 total", _ms(percentile(totals, 99)))

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("p50 ttft", _ms(percentile(ttfts, 50)))
    c6.metric("p50 retrieve", _ms(percentile(retrieves, 50)))
    c7.metric("p50 prefill", _ms(percentile(prefills, 50)))
    c8.metric("p50 decode", _ms(percentile(decodes, 50)))

    # Tokens/sec (throughput) — tokens produced divided by decode seconds
    tok_rates = [
        (t["tokens"] / (t["llm_decode"] / 1000))
        for t in timings
        if t.get("tokens") and t.get("llm_decode")
    ]
    c9, c10, c11, c12 = st.columns(4)
    c9.metric(
        "p50 tok/s",
        f"{percentile(tok_rates, 50):.1f}" if tok_rates else "—",
    )
    c10.metric(
        "p95 tok/s",
        f"{percentile(tok_rates, 95):.1f}" if tok_rates else "—",
    )
    confs = [t["confidence"] for t in timings if "confidence" in t]
    c11.metric(
        "avg confidence",
        f"{(sum(confs) / len(confs)):.2f}" if confs else "—",
    )
    tokens_all = [t["tokens"] for t in timings if t.get("tokens")]
    c12.metric(
        "avg tokens",
        f"{(sum(tokens_all) / len(tokens_all)):.0f}" if tokens_all else "—",
    )

    # Latency over time (request index = x-axis since lines have no ts)
    rows: list[dict[str, float]] = []
    for i, t in enumerate(timings, start=1):
        rows.append({
            "req": i,
            "retrieve": t.get("retrieve", 0) or 0,
            "prefill": t.get("llm_prefill", 0) or 0,
            "decode": t.get("llm_decode", 0) or 0,
            "total": t.get("total", 0) or 0,
            "ttft": t.get("ttft", 0) or 0,
            "confidence": t.get("confidence") or 0.0,
        })
    tdf = pd.DataFrame(rows).set_index("req")

    st.caption("Total latency (ms) — last requests, oldest → newest")
    st.line_chart(tdf[["total", "ttft"]], height=220)

    st.caption("Breakdown per request (ms): retrieve vs prefill vs decode")
    # use last 40 so stacked bars stay readable
    st.bar_chart(tdf.tail(40)[["retrieve", "prefill", "decode"]], height=260, stack=True)

    # Model distribution
    models = [t.get("model", "—") for t in timings]
    if any(m != "—" for m in models):
        model_counts = pd.Series(models).value_counts()
        st.caption("Model usage")
        st.bar_chart(model_counts, height=160, horizontal=True)

    # Slowest requests — useful for spotting pathological outliers
    with st.expander("Slowest 10 requests", expanded=False):
        slow = sorted(timings, key=lambda x: x.get("total", 0) or 0, reverse=True)[:10]
        sdf = pd.DataFrame([
            {
                "total": t.get("total"),
                "ttft": t.get("ttft"),
                "retrieve": t.get("retrieve"),
                "prefill": t.get("llm_prefill"),
                "decode": t.get("llm_decode"),
                "tokens": t.get("tokens"),
                "ctx_chars": t.get("ctx_chars"),
                "confidence": t.get("confidence"),
                "model": t.get("model"),
            }
            for t in slow
        ])
        st.dataframe(sdf, width="stretch", hide_index=True)

    st.caption(f"🟢 auto-refresh · last tick {datetime.now():%H:%M:%S}")


@st.fragment(run_every=5)
def _render_queries_section() -> None:
    st.markdown("### Query quality")
    queries = recent_queries(limit=500)
    if not queries:
        st.caption("No queries.jsonl entries.")
        return

    scores = [q.get("top_score") for q in queries if isinstance(q.get("top_score"), (int, float))]
    low = sum(1 for s in scores if s < 0.1)
    high = sum(1 for s in scores if s >= 0.3)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Queries", len(queries))
    c2.metric("Avg top_score", f"{(sum(scores) / len(scores)):.3f}" if scores else "—")
    c3.metric("Weak (<0.10)", low)
    c4.metric("Strong (≥0.30)", high)

    if scores:
        # Histogram of top_score distribution
        buckets = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.01]
        labels = ["<0.05", "0.05-0.10", "0.10-0.15", "0.15-0.20", "0.20-0.30", "0.30-0.50", "≥0.50"]
        counts = [0] * (len(buckets) - 1)
        for s in scores:
            for i in range(len(buckets) - 1):
                if buckets[i] <= s < buckets[i + 1]:
                    counts[i] += 1
                    break
        st.caption("top_score distribution")
        st.bar_chart(pd.Series(counts, index=labels), height=200)

    # Most-queried commands
    cmds = pd.Series([q.get("cmd", "—") for q in queries]).value_counts()
    if len(cmds) > 1:
        st.caption("Query commands")
        st.bar_chart(cmds, height=160, horizontal=True)

    # Hot notes — top paths across recent retrievals
    all_paths: list[str] = []
    for q in queries:
        all_paths.extend(q.get("paths") or [])
    if all_paths:
        hot = pd.Series(all_paths).value_counts().head(15)
        st.caption("Hot notes — most-retrieved paths")
        st.bar_chart(hot, height=max(180, 28 * len(hot)), horizontal=True)

    # Query gaps — weak queries that may indicate vault blind spots
    gaps = [q for q in queries if isinstance(q.get("top_score"), (int, float)) and q["top_score"] < 0.1]
    if gaps:
        with st.expander(f"Query gaps · {len(gaps)} weak queries (top_score<0.10)"):
            gdf = pd.DataFrame([
                {
                    "ts": q.get("ts"),
                    "q": (q.get("q") or "")[:100],
                    "top_score": q.get("top_score"),
                    "top_path": (q.get("paths") or [None])[0],
                }
                for q in reversed(gaps[-30:])
            ])
            st.dataframe(gdf, width="stretch", hide_index=True)

    with st.expander("Recent queries", expanded=False):
        qdf = pd.DataFrame([
            {
                "ts": q.get("ts"),
                "cmd": q.get("cmd"),
                "q": (q.get("q") or "")[:80],
                "top_score": q.get("top_score"),
                "session": (q.get("session") or "")[:12],
            }
            for q in reversed(queries[-25:])
        ])
        st.dataframe(qdf, width="stretch", hide_index=True)

    st.caption(f"🟢 auto-refresh · last tick {datetime.now():%H:%M:%S}")


@st.fragment(run_every=30)
def _render_eval_section() -> None:
    st.markdown("### Retrieval quality (eval)")
    evals = recent_evals(limit=100)
    if not evals:
        st.caption("No eval.jsonl entries. Run `rag eval` to populate.")
        return

    latest = evals[-1]
    s = latest.get("singles") or {}
    c = latest.get("chains") or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("hit@5 singles", f"{s.get('hit5', 0):.3f}")
    c2.metric("MRR singles", f"{s.get('mrr', 0):.3f}")
    c3.metric("hit@5 chains", f"{c.get('hit5', 0):.3f}")
    c4.metric("chain success", f"{c.get('chain_success', 0):.3f}")

    rows = []
    for e in evals:
        s = e.get("singles") or {}
        c = e.get("chains") or {}
        rows.append({
            "ts": e.get("ts"),
            "hit@5 singles": s.get("hit5"),
            "MRR singles": s.get("mrr"),
            "hit@5 chains": c.get("hit5"),
            "chain_success": c.get("chain_success"),
        })
    edf = pd.DataFrame(rows).set_index("ts")
    st.caption("Eval trend — hit@5 and MRR over time")
    st.line_chart(edf[["hit@5 singles", "MRR singles", "hit@5 chains"]], height=240)

    st.caption(f"🟢 auto-refresh · last tick {datetime.now():%H:%M:%S}")


@st.fragment(run_every=10)
def _render_feedback_section() -> None:
    st.markdown("### User feedback")
    fb = recent_feedback(limit=500)
    if not fb:
        st.caption("No feedback.jsonl entries.")
        return

    up = sum(1 for f in fb if f.get("rating", 0) > 0)
    down = sum(1 for f in fb if f.get("rating", 0) < 0)
    total = up + down
    ratio = (up / total * 100) if total else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total ratings", total)
    c2.metric("👍", up)
    c3.metric("👎", down)
    c4.metric("👍 ratio", f"{ratio:.0f}%")

    # Top reasons for 👎
    reasons = [
        (f.get("reason") or "").strip()
        for f in fb
        if f.get("rating", 0) < 0 and (f.get("reason") or "").strip()
    ]
    if reasons:
        rcounts = pd.Series(reasons).value_counts().head(10)
        st.caption("Top 👎 reasons")
        st.bar_chart(rcounts, height=max(160, 28 * len(rcounts)), horizontal=True)

    with st.expander(f"Recent 👎 ({down})", expanded=False):
        negs = [f for f in fb if f.get("rating", 0) < 0]
        ndf = pd.DataFrame([
            {
                "ts": f.get("ts"),
                "q": (f.get("q") or "")[:80],
                "reason": (f.get("reason") or "")[:80],
                "top_path": (f.get("paths") or [None])[0],
            }
            for f in reversed(negs[-25:])
        ])
        st.dataframe(ndf, width="stretch", hide_index=True)

    st.caption(f"🟢 auto-refresh · last tick {datetime.now():%H:%M:%S}")


@st.fragment(run_every=5)
def _render_resources_section() -> None:
    st.markdown("### System resources")
    mem_samples = recent_resource_samples("memory", limit=120)
    cpu_samples = recent_resource_samples("cpu", limit=120)

    if not mem_samples and not cpu_samples:
        st.caption("No rag_cpu.jsonl / rag_memory.jsonl samples yet.")
        return

    if mem_samples:
        mrows = []
        for s in mem_samples:
            row = {"ts": s.get("ts")}
            row.update(s.get("by_category") or {})
            mrows.append(row)
        mdf = pd.DataFrame(mrows).set_index("ts")
        st.caption("Memory (MB) by category — ollama is the big one")
        st.area_chart(mdf.fillna(0), height=240)

    if cpu_samples:
        crows = []
        for s in cpu_samples:
            row = {"ts": s.get("ts")}
            row.update(s.get("by_category") or {})
            crows.append(row)
        cdf = pd.DataFrame(crows).set_index("ts")
        st.caption("CPU % by category")
        st.area_chart(cdf.fillna(0), height=200)

    if mem_samples:
        latest = mem_samples[-1]
        top = latest.get("top") or []
        if top:
            st.caption(f"Top memory consumers · {latest.get('ts')}")
            tdf = pd.DataFrame(top)[["name", "cat", "mb"]]
            st.dataframe(tdf, width="stretch", hide_index=True)

    st.caption(f"🟢 auto-refresh · last tick {datetime.now():%H:%M:%S}")
