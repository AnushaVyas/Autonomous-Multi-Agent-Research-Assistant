"""WebSearch through the real tavily-python client against a simulated Tavily API."""

import json

import httpx

from app.config import Settings
from app.tools import SourceRegistry, ToolBox
from app.web_search import WebSearch
from tests.conftest import FakeSearch

TAVILY_RESPONSE = {
    "query": "rag hallucination",
    "answer": None,
    "images": [],
    "results": [
        {"title": "RAG survey", "url": "https://example.org/rag", "content": "RAG grounds generation.", "score": 0.91, "raw_content": None},
        {"title": "Hallucination study", "url": "https://example.org/hall", "content": "x" * 5000, "score": 0.77, "raw_content": None},
    ],
    "response_time": 0.8,
}


def _web(handler) -> WebSearch:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://api.tavily.com")
    return WebSearch(Settings(_env_file=None, tavily_api_key="tvly-test", tavily_max_results=5), http_client=client)


async def test_search_request_and_parsing():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=TAVILY_RESPONSE)

    results = await _web(handler).search("rag hallucination")

    req = seen[0]
    body = json.loads(req.content)
    assert req.url.path == "/search"
    assert "tvly-test" in req.headers["authorization"]
    assert body["query"] == "rag hallucination" and body["max_results"] == 5 and body["search_depth"] == "basic"
    assert [r["url"] for r in results] == ["https://example.org/rag", "https://example.org/hall"]
    assert results[0] == {"title": "RAG survey", "url": "https://example.org/rag", "content": "RAG grounds generation.", "score": 0.91, "type": "web"}
    assert len(results[1]["content"]) == 1200  # truncated before it reaches the model


async def test_tavily_failure_becomes_tool_error_for_the_agent():
    web = _web(lambda request: httpx.Response(401, json={"detail": {"error": "Unauthorized: missing or invalid API key."}}))
    content, is_error = await ToolBox(FakeSearch("knowledge_base"), web).execute(
        "web_search", {"query": "anything"}, SourceRegistry(prefix=1)
    )
    assert is_error
    assert "error" in json.loads(content)
