from __future__ import annotations

import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import AppConfig, ChromaConfig

DOC_KEY = "chroma:document"


def _connect(cfg: ChromaConfig) -> sqlite3.Connection:
    if cfg.mode != "persistent":
        raise NotImplementedError(
            "SQLite-direct mode requires chroma.mode=persistent. "
            "For an HTTP Chroma server, switch the client back to chromadb.HttpClient."
        )
    db = cfg.resolved_path() / "chroma.sqlite3"
    if not db.is_file():
        raise FileNotFoundError(f"chroma.sqlite3 not found under {cfg.resolved_path()}")
    # mode=ro + immutable=1 makes SQLite ignore the WAL entirely — safe to open
    # while another process is writing, at the cost of reading a slightly-stale view.
    uri = f"file:{db}?mode=ro&immutable=1"
    # check_same_thread=False is safe here: Streamlit reruns on a worker pool,
    # and this connection is read-only (immutable=1), so cross-thread reads
    # don't need a lock.
    con = sqlite3.connect(uri, uri=True, timeout=5.0, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


class SQLiteCollection:
    def __init__(self, con: sqlite3.Connection, collection_id: str, name: str, dim: int | None):
        self.con = con
        self.id = collection_id
        self.name = name
        self.dimension = dim
        self._metadata_segment: str | None = None

    def _meta_segment(self) -> str:
        if self._metadata_segment is None:
            row = self.con.execute(
                "select id from segments where collection=? and scope='METADATA'",
                (self.id,),
            ).fetchone()
            if not row:
                raise RuntimeError(f"No METADATA segment for collection {self.name}")
            self._metadata_segment = row["id"]
        return self._metadata_segment

    def count(self) -> int:
        row = self.con.execute(
            "select count(*) as n from embeddings where segment_id=?", (self._meta_segment(),)
        ).fetchone()
        return int(row["n"])

    def _fetch_rows(self, limit: int, offset: int = 0, ids: list[str] | None = None) -> list[sqlite3.Row]:
        seg = self._meta_segment()
        if ids:
            placeholders = ",".join("?" * len(ids))
            q = (
                f"select id, embedding_id from embeddings "
                f"where segment_id=? and embedding_id in ({placeholders}) "
                f"order by seq_id limit ?"
            )
            return self.con.execute(q, (seg, *ids, limit)).fetchall()
        q = (
            "select id, embedding_id from embeddings where segment_id=? "
            "order by seq_id limit ? offset ?"
        )
        return self.con.execute(q, (seg, limit, offset)).fetchall()

    def _metadata_for(self, row_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not row_ids:
            return {}
        placeholders = ",".join("?" * len(row_ids))
        q = (
            f"select id, key, string_value, int_value, float_value, bool_value "
            f"from embedding_metadata where id in ({placeholders})"
        )
        out: dict[int, dict[str, Any]] = {rid: {} for rid in row_ids}
        for r in self.con.execute(q, row_ids).fetchall():
            if r["string_value"] is not None:
                val: Any = r["string_value"]
            elif r["int_value"] is not None:
                val = r["int_value"]
            elif r["float_value"] is not None:
                val = r["float_value"]
            elif r["bool_value"] is not None:
                val = bool(r["bool_value"])
            else:
                val = None
            out[r["id"]][r["key"]] = val
        return out

    @staticmethod
    def _matches_where(meta: dict[str, Any], where: dict[str, Any] | None) -> bool:
        if not where:
            return True
        for key, expected in where.items():
            if isinstance(expected, dict):
                # minimal operator support: $eq, $ne, $in, $contains (substring)
                for op, opval in expected.items():
                    actual = meta.get(key)
                    if op == "$eq" and actual != opval:
                        return False
                    if op == "$ne" and actual == opval:
                        return False
                    if op == "$in" and actual not in opval:
                        return False
                    if op == "$contains":
                        if not isinstance(actual, str) or opval not in actual:
                            return False
            else:
                if meta.get(key) != expected:
                    return False
        return True

    def get(
        self,
        ids: list[str] | None = None,
        where: dict[str, Any] | None = None,
        limit: int = 100,
        offset: int = 0,
        **_: Any,  # swallow include= etc; we always return docs+metadatas
    ) -> dict[str, Any]:
        # Over-fetch a bit when a where clause is applied, because filtering is
        # done in Python. For very large collections + narrow filters this would
        # miss; good enough for an admin GUI, honest about the trade-off.
        fetch_limit = limit if not where else min(limit * 20, 5000)
        rows = self._fetch_rows(fetch_limit, offset, ids)
        row_ids = [r["id"] for r in rows]
        metas = self._metadata_for(row_ids)

        out_ids: list[str] = []
        out_docs: list[str | None] = []
        out_metas: list[dict[str, Any]] = []
        for r in rows:
            m = metas.get(r["id"], {})
            doc = m.pop(DOC_KEY, None)
            if not self._matches_where(m, where):
                continue
            out_ids.append(r["embedding_id"])
            out_docs.append(doc)
            out_metas.append(m)
            if len(out_ids) >= limit:
                break
        return {"ids": out_ids, "documents": out_docs, "metadatas": out_metas}

    def peek(self, n: int = 10) -> dict[str, Any]:
        return self.get(limit=n)


class SQLiteClient:
    def __init__(self, con: sqlite3.Connection):
        self.con = con

    def list_collections(self) -> list[SQLiteCollection]:
        rows = self.con.execute("select id, name, dimension from collections order by name").fetchall()
        return [SQLiteCollection(self.con, r["id"], r["name"], r["dimension"]) for r in rows]

    def get_collection(self, name: str) -> SQLiteCollection:
        for col in self.list_collections():
            if col.name == name:
                return col
        raise KeyError(f"Collection not found: {name}")


_CLIENT: SQLiteClient | None = None


def get_client(cfg: AppConfig) -> SQLiteClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = SQLiteClient(_connect(cfg.chroma))
    return _CLIENT


def list_collections(cfg: AppConfig) -> list[dict[str, Any]]:
    client = get_client(cfg)
    rows = []
    for col in client.list_collections():
        # collection_metadata table is keyed by collection id
        md_rows = col.con.execute(
            "select key, str_value, int_value, float_value, bool_value from collection_metadata where collection_id=?",
            (col.id,),
        ).fetchall()
        md: dict[str, Any] = {}
        for r in md_rows:
            v = r["str_value"] or r["int_value"] or r["float_value"]
            if v is None and r["bool_value"] is not None:
                v = bool(r["bool_value"])
            md[r["key"]] = v
        rows.append({
            "name": col.name,
            "count": col.count(),
            "metadata": md,
            "dimension": col.dimension,
        })
    return rows


def get_collection(cfg: AppConfig, name: str) -> SQLiteCollection:
    return get_client(cfg).get_collection(name)


def metadata_keys(cfg: AppConfig, collection_name: str, sample_size: int = 50) -> list[str]:
    col = get_collection(cfg, collection_name)
    seg = col._meta_segment()
    # Pull the N most recent rows' metadata keys — cheap key discovery.
    q = (
        "select distinct m.key from embedding_metadata m "
        "join (select id from embeddings where segment_id=? order by seq_id desc limit ?) e "
        "on m.id = e.id"
    )
    rows = col.con.execute(q, (seg, sample_size)).fetchall()
    keys = sorted({r["key"] for r in rows if r["key"] != DOC_KEY})
    return keys


def snapshot_location() -> Path | None:
    # No longer used — kept for app.py compatibility.
    return None


def db_size_bytes(cfg: AppConfig) -> int:
    db = cfg.chroma.resolved_path() / "chroma.sqlite3"
    return db.stat().st_size if db.is_file() else 0


def segment_counts(cfg: AppConfig) -> list[dict[str, Any]]:
    """Per-collection row counts done in SQL (no Python-side scans)."""
    client = get_client(cfg)
    q = (
        "select c.id as cid, c.name as name, c.dimension as dim, "
        "       count(e.id) as n "
        "from collections c "
        "join segments s on s.collection = c.id and s.scope='METADATA' "
        "left join embeddings e on e.segment_id = s.id "
        "group by c.id, c.name, c.dimension "
        "order by n desc"
    )
    return [dict(r) for r in client.con.execute(q).fetchall()]


def metadata_key_histogram(cfg: AppConfig, collection_name: str, top: int = 15) -> list[dict[str, Any]]:
    """How often each metadata key appears in a collection."""
    col = get_collection(cfg, collection_name)
    seg = col._meta_segment()
    q = (
        "select m.key as key, count(*) as n "
        "from embedding_metadata m "
        "join embeddings e on e.id = m.id "
        "where e.segment_id = ? and m.key != ? "
        "group by m.key "
        "order by n desc "
        "limit ?"
    )
    return [dict(r) for r in col.con.execute(q, (seg, DOC_KEY, top)).fetchall()]


def string_value_histogram(
    cfg: AppConfig, collection_name: str, key: str, top: int = 10
) -> list[dict[str, Any]]:
    """Top string values for a given metadata key in a collection."""
    col = get_collection(cfg, collection_name)
    seg = col._meta_segment()
    q = (
        "select m.string_value as value, count(*) as n "
        "from embedding_metadata m "
        "join embeddings e on e.id = m.id "
        "where e.segment_id = ? and m.key = ? and m.string_value is not null "
        "group by m.string_value "
        "order by n desc "
        "limit ?"
    )
    return [dict(r) for r in col.con.execute(q, (seg, key, top)).fetchall()]
