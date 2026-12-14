import asyncio
import json

import httpx
import pytest

from app.graph import build_graph
from app.main import Metrics, app
from tests.conftest import make_deps


@pytest.fixture
async def client():
    deps = make_deps()
    app.state.settings = deps.settings
    app.state.deps = deps
    app.state.graph = build_graph(deps)
    app.state.semaphore = asyncio.Semaphore(deps.settings.max_concurrent_runs)
    app.state.metrics = Metrics()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events, name = [], None
    for line in body.splitlines():
        if line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            events.append((name, json.loads(line[5:].strip())))
    return events


async def test_sse_stream(client):
    r = await client.get("/api/research/stream", params={"q": "What is retrieval augmented generation?"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    names = [e for e, _ in events]
    assert names[0] == "start" and names[-1] == "done"
    assert "plan" in names and "tool_call" in names and "token" in names and "sources" in names
    done = events[-1][1]
    assert done["cache_hit"] is False and done["ttft_ms"] > 0 and done["sub_questions"] == 2
    answer = "".join(d["text"] for e, d in events if e == "token")
    assert "[1.1]" in answer


async def test_post_stream_and_cache_hit(client):
    q = {"query": "Explain mixture of experts models"}
    first = parse_sse((await client.post("/api/research/stream", json=q)).text)
    assert first[-1][1]["cache_hit"] is False
    await asyncio.sleep(0.05)
    second = parse_sse((await client.post("/api/research/stream", json=q)).text)
    assert second[-1][1]["cache_hit"] is True
    assert any(e == "cache_hit" for e, _ in second)


async def test_blocking_endpoint(client):
    r = await client.post("/api/research", json={"query": "Compare LoRA and full fine-tuning"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] and body["sources"] and len(body["findings"]) == 2


async def test_validation(client):
    assert (await client.post("/api/research", json={"query": "x"})).status_code == 422
    assert (await client.get("/api/research/stream", params={"q": "  "})).status_code == 422


async def test_concurrent_streams_and_metrics(client):
    queries = [f"Research topic number {i} about neural retrieval" for i in range(25)]
    responses = await asyncio.gather(*(client.get("/api/research/stream", params={"q": q}) for q in queries))
    assert all(parse_sse(r.text)[-1][0] == "done" for r in responses)

    m = (await client.get("/api/metrics")).json()
    assert m["requests"] == 25 and m["errors"] == 0 and m["in_flight"] == 0
    assert m["latency_ms"]["p95"] is not None


async def test_health(client):
    h = (await client.get("/api/health")).json()
    assert h["status"] == "ok"
    assert h["knowledge_base"]["documents"] == 5000
