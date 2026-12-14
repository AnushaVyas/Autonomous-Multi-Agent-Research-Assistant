"""LangGraph orchestration of the multi-agent research workflow.

    START -> cache_lookup --hit--> END
                 | miss
                 v
              planner --Send x N--> researcher (parallel) --> reviewer --+--> synthesizer -> cache_store -> END
                                         ^                               |
                                         +----- Send x M (follow-ups) ---+

Progress is pushed to callers through LangGraph's custom stream (`get_stream_writer`), which
the API turns into Server-Sent Events.
"""

from __future__ import annotations

import asyncio
import logging
import operator
import re
import time
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app import agents
from app.cache import SemanticCache
from app.config import Settings
from app.knowledge_base import embed_query
from app.llm import LLM
from app.tools import ToolBox

log = logging.getLogger(__name__)


@dataclass
class Deps:
    settings: Settings
    llm: LLM
    toolbox: ToolBox
    cache: SemanticCache | None
    embed_model: Any


class ResearchState(TypedDict, total=False):
    query: str
    started_at: float
    query_embedding: list[float] | None
    cache_hit: bool
    cache_similarity: float
    plan_reasoning: str
    sub_questions: list[dict]
    pending: list[dict]
    findings: Annotated[list[dict], operator.add]
    round: int
    answer: str
    sources: list[dict]


class WorkerState(TypedDict):
    query: str
    sub_question: dict
    started_at: float


def _elapsed_ms(state: dict) -> int:
    return int((time.perf_counter() - state.get("started_at", time.perf_counter())) * 1000)


def build_graph(deps: Deps):
    settings = deps.settings
    background: set[asyncio.Task] = set()

    async def cache_lookup(state: ResearchState) -> dict:
        if deps.cache is None:
            return {"cache_hit": False, "query_embedding": None}
        emit = get_stream_writer()
        embedding = await embed_query(deps.embed_model, state["query"])
        try:
            hit = await deps.cache.lookup(embedding)
        except Exception:
            log.exception("Semantic cache lookup failed; continuing without cache")
            hit = None
        if not hit:
            return {"cache_hit": False, "query_embedding": embedding}
        emit({"type": "cache_hit", "similarity": round(hit["similarity"], 4), "cached_query": hit["query"]})
        emit({"type": "sources", "sources": hit["sources"]})
        emit({"type": "token", "text": hit["answer"]})
        return {
            "cache_hit": True,
            "cache_similarity": hit["similarity"],
            "answer": hit["answer"],
            "sources": hit["sources"],
            "query_embedding": embedding,
        }

    async def planner(state: ResearchState) -> dict:
        emit = get_stream_writer()
        emit({"type": "status", "stage": "planning", "elapsed_ms": _elapsed_ms(state)})
        available = []
        if deps.toolbox.web.available:
            available.append("web search (Tavily)")
        if deps.toolbox.kb.available:
            available.append("knowledge base (indexed corpus)")
        result = await agents.plan(deps.llm, settings, state["query"], available)
        pending = [{**sq, "index": i + 1} for i, sq in enumerate(result["sub_questions"])]
        emit({"type": "plan", "reasoning": result["reasoning"], "sub_questions": pending, "elapsed_ms": _elapsed_ms(state)})
        return {
            "plan_reasoning": result["reasoning"],
            "sub_questions": pending,
            "pending": pending,
            "round": 1,
        }

    def fan_out(state: ResearchState):
        if not state.get("pending"):
            return "synthesizer"
        return [
            Send("researcher", {"query": state["query"], "sub_question": sq, "started_at": state["started_at"]})
            for sq in state["pending"]
        ]

    async def researcher(state: WorkerState) -> dict:
        emit = get_stream_writer()
        sq = state["sub_question"]
        emit({"type": "agent_start", "index": sq["index"], "question": sq["question"]})
        finding = await agents.research(
            deps.llm, settings, deps.toolbox,
            query=state["query"], sub_question=sq, index=sq["index"], emit=emit,
        )
        emit({
            "type": "agent_done",
            "index": sq["index"],
            "summary": finding["summary"],
            "source_count": len(finding["sources"]),
            "elapsed_ms": _elapsed_ms(state),
        })
        return {"findings": [finding]}

    async def reviewer(state: ResearchState) -> dict:
        if state.get("round", 1) >= settings.max_research_rounds:
            return {"pending": []}
        emit = get_stream_writer()
        emit({"type": "status", "stage": "reviewing", "elapsed_ms": _elapsed_ms(state)})
        verdict = await agents.review(deps.llm, settings, state["query"], state.get("findings", []))
        if verdict["sufficient"] or not verdict["follow_up_questions"]:
            return {"pending": []}
        start = len(state.get("sub_questions", [])) + 1
        follow_ups = [
            {"question": q, "source": "both", "index": start + i}
            for i, q in enumerate(verdict["follow_up_questions"][: settings.max_subquestions])
        ]
        emit({"type": "plan", "reasoning": "Follow-up research requested by reviewer.", "sub_questions": follow_ups, "elapsed_ms": _elapsed_ms(state)})
        return {
            "pending": follow_ups,
            "sub_questions": state.get("sub_questions", []) + follow_ups,
            "round": state.get("round", 1) + 1,
        }

    async def synthesizer(state: ResearchState) -> dict:
        emit = get_stream_writer()
        findings = state.get("findings", [])
        all_sources = [s for f in sorted(findings, key=lambda f: f["index"]) for s in f["sources"]]
        emit({"type": "status", "stage": "synthesizing", "elapsed_ms": _elapsed_ms(state)})
        chunks: list[str] = []
        async for text in agents.synthesize(deps.llm, settings, state["query"], findings):
            chunks.append(text)
            emit({"type": "token", "text": text})
        answer = "".join(chunks)
        cited = set(re.findall(r"\[(\d+\.\d+)\]", answer))
        sources = [s for s in all_sources if s["id"] in cited] or all_sources
        emit({"type": "sources", "sources": sources})
        return {"answer": answer, "sources": sources}

    async def cache_store(state: ResearchState) -> dict:
        if deps.cache is None or not state.get("answer") or state.get("query_embedding") is None:
            return {}

        async def _store():
            try:
                await deps.cache.store(state["query"], state["query_embedding"], state["answer"], state["sources"])
            except Exception:
                log.exception("Semantic cache store failed")

        # Off the critical path: the client already has the full answer.
        task = asyncio.create_task(_store())
        background.add(task)
        task.add_done_callback(background.discard)
        return {}

    g = StateGraph(ResearchState)
    g.add_node("cache_lookup", cache_lookup)
    g.add_node("planner", planner)
    g.add_node("researcher", researcher)
    g.add_node("reviewer", reviewer)
    g.add_node("synthesizer", synthesizer)
    g.add_node("cache_store", cache_store)

    g.add_edge(START, "cache_lookup")
    g.add_conditional_edges("cache_lookup", lambda s: END if s.get("cache_hit") else "planner", ["planner", END])
    g.add_conditional_edges("planner", fan_out, ["researcher", "synthesizer"])
    g.add_edge("researcher", "reviewer")
    g.add_conditional_edges("reviewer", fan_out, ["researcher", "synthesizer"])
    g.add_edge("synthesizer", "cache_store")
    g.add_edge("cache_store", END)
    return g.compile()


def initial_state(query: str) -> ResearchState:
    return {"query": query.strip(), "started_at": time.perf_counter()}
