"""FastAPI service: streaming (SSE) and blocking research endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.config import get_settings
from app.deps import build_app_graph
from app.graph import initial_state
from app.knowledge_base import embed_query

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("research-assistant")


class _IgnoreProactorConnectionReset(logging.Filter):
    """Windows' Proactor event loop logs a harmless ConnectionResetError (WinError 10054)
    when a client closes a finished keep-alive connection; the request itself succeeded."""

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        return not (isinstance(exc, ConnectionResetError) and "_call_connection_lost" in record.getMessage())


logging.getLogger("asyncio").addFilter(_IgnoreProactorConnectionReset())

STATIC_DIR = Path(__file__).parent / "static"


class Metrics:
    def __init__(self, window: int = 1000):
        self.requests = 0
        self.errors = 0
        self.cache_hits = 0
        self.in_flight = 0
        self.latency_ms: deque[float] = deque(maxlen=window)
        self.ttft_ms: deque[float] = deque(maxlen=window)

    def record(self, latency_ms: float, ttft_ms: float | None, cache_hit: bool) -> None:
        self.latency_ms.append(latency_ms)
        if ttft_ms is not None:
            self.ttft_ms.append(ttft_ms)
        self.cache_hits += int(cache_hit)

    @staticmethod
    def _pct(values, p: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        return round(ordered[min(len(ordered) - 1, int(p * len(ordered)))], 1)

    def snapshot(self) -> dict:
        return {
            "requests": self.requests,
            "errors": self.errors,
            "in_flight": self.in_flight,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": round(self.cache_hits / self.requests, 3) if self.requests else 0.0,
            "latency_ms": {"p50": self._pct(self.latency_ms, 0.5), "p95": self._pct(self.latency_ms, 0.95)},
            "ttft_ms": {"p50": self._pct(self.ttft_ms, 0.5), "p95": self._pct(self.ttft_ms, 0.95)},
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    deps, graph = build_app_graph(settings)
    await embed_query(deps.embed_model, "warm up")  # load ONNX weights before first request
    app.state.settings = settings
    app.state.deps = deps
    app.state.graph = graph
    app.state.semaphore = asyncio.Semaphore(settings.max_concurrent_runs)
    app.state.metrics = Metrics()
    log.info(
        "Ready: llm=%s web_search=%s kb=%s(%s) cache=%s",
        "mock" if settings.mock_llm else settings.synthesizer_model,
        deps.toolbox.web.available,
        deps.toolbox.kb.available,
        deps.toolbox.kb.backend,
        type(deps.cache).__name__ if deps.cache else "off",
    )
    yield
    close = getattr(deps.llm, "aclose", None)
    if close:
        await close()


app = FastAPI(title="Autonomous Multi-Agent Research Assistant", version="1.0.0", lifespan=lifespan)


class ResearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)


def _validate(query: str) -> str:
    query = query.strip()
    if not 3 <= len(query) <= 2000:
        raise HTTPException(422, "query must be 3-2000 characters")
    return query


async def _event_stream(request: Request, query: str):
    state = request.app.state
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    final: dict = {}
    state.metrics.requests += 1
    async with state.semaphore:
        state.metrics.in_flight += 1
        try:
            yield {"event": "start", "data": json.dumps({"query": query})}
            async for mode, chunk in state.graph.astream(initial_state(query), stream_mode=["custom", "values"]):
                if mode == "values":
                    final = chunk
                    continue
                if chunk["type"] == "token" and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000
                yield {"event": chunk["type"], "data": json.dumps(chunk, ensure_ascii=False)}
            latency_ms = (time.perf_counter() - t0) * 1000
            state.metrics.record(latency_ms, ttft_ms, bool(final.get("cache_hit")))
            yield {
                "event": "done",
                "data": json.dumps({
                    "latency_ms": round(latency_ms, 1),
                    "ttft_ms": round(ttft_ms, 1) if ttft_ms else None,
                    "cache_hit": bool(final.get("cache_hit")),
                    "sub_questions": len(final.get("sub_questions", [])),
                    "sources": len(final.get("sources", [])),
                }),
            }
        except asyncio.CancelledError:  # client disconnected
            raise
        except Exception as exc:
            state.metrics.errors += 1
            log.exception("Research run failed")
            yield {"event": "error", "data": json.dumps({"error": f"{type(exc).__name__}: {exc}"})}
        finally:
            state.metrics.in_flight -= 1


@app.get("/api/research/stream")
async def research_stream_get(request: Request, q: str = Query(..., description="Research query")):
    """SSE stream (EventSource-friendly)."""
    return EventSourceResponse(_event_stream(request, _validate(q)), ping=15)


@app.post("/api/research/stream")
async def research_stream_post(request: Request, body: ResearchRequest):
    return EventSourceResponse(_event_stream(request, _validate(body.query)), ping=15)


@app.post("/api/research")
async def research(request: Request, body: ResearchRequest):
    """Blocking variant: runs the full graph and returns the final result."""
    state = request.app.state
    query = _validate(body.query)
    t0 = time.perf_counter()
    state.metrics.requests += 1
    async with state.semaphore:
        state.metrics.in_flight += 1
        try:
            result = await state.graph.ainvoke(initial_state(query))
        except Exception as exc:
            state.metrics.errors += 1
            log.exception("Research run failed")
            raise HTTPException(502, f"{type(exc).__name__}: {exc}") from exc
        finally:
            state.metrics.in_flight -= 1
    latency_ms = (time.perf_counter() - t0) * 1000
    state.metrics.record(latency_ms, None, bool(result.get("cache_hit")))
    return {
        "query": query,
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "sub_questions": result.get("sub_questions", []),
        "findings": [
            {k: f[k] for k in ("index", "question", "summary", "tool_calls")} for f in result.get("findings", [])
        ],
        "cache_hit": bool(result.get("cache_hit")),
        "latency_ms": round(latency_ms, 1),
    }


@app.get("/api/health")
async def health(request: Request):
    deps = request.app.state.deps
    s = request.app.state.settings
    return {
        "status": "ok",
        "llm": "mock" if s.mock_llm else {"planner": s.planner_model, "researcher": s.researcher_model, "synthesizer": s.synthesizer_model},
        "web_search": deps.toolbox.web.available,
        "knowledge_base": {
            "available": deps.toolbox.kb.available,
            "backend": deps.toolbox.kb.backend,
            "documents": await asyncio.to_thread(deps.toolbox.kb.document_count),
        },
        "semantic_cache": type(deps.cache).__name__ if deps.cache else None,
    }


@app.get("/api/metrics")
async def metrics(request: Request):
    return request.app.state.metrics.snapshot()


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")
