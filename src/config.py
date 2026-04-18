from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class ChromaConfig(BaseModel):
    mode: Literal["persistent", "http"] = "persistent"
    path: str = "~/.local/share/obsidian-rag/chroma"
    # snapshot=true copies the DB to a tmp dir at startup. Required when another
    # process (e.g. `rag chat`, `rag watch`) is holding the live DB, because
    # Chroma's PersistentClient is single-process-only and concurrent opens segfault.
    snapshot: bool = False
    host: str = "localhost"
    port: int = 8000
    ssl: bool = False
    tenant: str = "default_tenant"
    database: str = "default_database"

    def resolved_path(self) -> Path:
        return Path(self.path).expanduser().resolve()


class FeatureFlags(BaseModel):
    allow_delete: bool = False
    allow_add: bool = False
    export_csv: bool = True
    show_embeddings: bool = False


class UIConfig(BaseModel):
    page_title: str = "Chroma GUI"
    default_query_limit: int = 20
    max_query_limit: int = 200
    theme_hint: str = "light"


class ViewConfig(BaseModel):
    name: str
    collection: str
    display_fields: list[str] = Field(default_factory=list)
    default_query_limit: int | None = None


class SavedQuery(BaseModel):
    name: str
    view: str
    text: str | None = None
    where: dict[str, Any] | None = None


class AppConfig(BaseModel):
    chroma: ChromaConfig = Field(default_factory=ChromaConfig)
    features: FeatureFlags = Field(default_factory=FeatureFlags)
    ui: UIConfig = Field(default_factory=UIConfig)
    views: list[ViewConfig] = Field(default_factory=list)
    saved_queries: list[SavedQuery] = Field(default_factory=list)

    @field_validator("saved_queries")
    @classmethod
    def _queries_reference_known_views(cls, v: list[SavedQuery], info):
        views = info.data.get("views") or []
        known = {view.name for view in views}
        for q in v:
            if q.view not in known:
                raise ValueError(
                    f"saved_query '{q.name}' references unknown view '{q.view}'. "
                    f"Known views: {sorted(known)}"
                )
        return v

    def view_by_name(self, name: str) -> ViewConfig | None:
        return next((v for v in self.views if v.name == name), None)


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return AppConfig(**raw)
