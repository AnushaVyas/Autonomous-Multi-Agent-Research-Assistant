"""Wires settings -> concrete services -> compiled graph."""

from __future__ import annotations

from app.cache import build_cache
from app.config import Settings
from app.graph import Deps, build_graph
from app.knowledge_base import KnowledgeBase, get_embed_model
from app.llm import build_llm
from app.tools import ToolBox
from app.web_search import WebSearch


def build_deps(settings: Settings) -> Deps:
    embed_model = get_embed_model(settings.embed_model)
    kb = KnowledgeBase(settings, embed_model)
    return Deps(
        settings=settings,
        llm=build_llm(settings),
        toolbox=ToolBox(kb, WebSearch(settings)),
        cache=build_cache(settings),
        embed_model=embed_model,
    )


def build_app_graph(settings: Settings):
    deps = build_deps(settings)
    return deps, build_graph(deps)
