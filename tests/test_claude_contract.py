"""Runs the full graph through the real Anthropic SDK against a simulated Messages API.

No API key or network is needed: an httpx2 MockTransport plays the server. This checks what
unit tests with FakeLLM cannot - the exact requests we send (beta header, fallbacks, structured
output, strict tools, effort, thinking-block round-trip, tool_result pairing) and that the SDK
parses our simulated non-streaming and SSE responses into the shapes the agents consume.
"""

import json

import anthropic
import httpx2
import pytest

from app.config import Settings
from app.graph import build_graph, initial_state
from app.llm import FALLBACK_BETA, ClaudeLLM, LLMRefusalError
from tests.conftest import make_deps

QUERY = "How does retrieval-augmented generation reduce hallucination?"


def _message(content, stop_reason="end_turn"):
    return {
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }


def _sse(text: str, stop_reason: str = "end_turn") -> str:
    events = [
        ("message_start", {"type": "message_start", "message": {**_message([], None), "usage": {"input_tokens": 10, "output_tokens": 1}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
    ]
    for word in text.split(" "):
        events.append(("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": word + " "}}))
    events += [
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": 20}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


class FakeMessagesAPI:
    def __init__(self, refuse: bool = False):
        self.requests: list[tuple[httpx2.Headers, dict]] = []
        self.refuse = refuse

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append((request.headers, body))
        if self.refuse:
            return httpx2.Response(200, json={**_message([], "refusal"), "stop_details": {"type": "refusal", "category": "cyber", "explanation": "x"}})

        if body.get("stream"):
            text = "RAG grounds answers in retrieved evidence [1.1] and cites sources [2.1]."
            return httpx2.Response(200, text=_sse(text), headers={"content-type": "text/event-stream"})

        fmt = (body.get("output_config") or {}).get("format")
        if fmt:
            plan = {"reasoning": "two angles", "sub_questions": [
                {"question": "What is RAG?", "source": "knowledge_base"},
                {"question": "Recent evidence on RAG hallucination", "source": "web"},
            ]}
            return httpx2.Response(200, json=_message([{"type": "text", "text": json.dumps(plan)}]))

        last = body["messages"][-1]
        answered = isinstance(last["content"], list) and any(b.get("type") == "tool_result" for b in last["content"])
        if body.get("tools") and not answered:
            # Thinking block + two parallel tool calls, as Opus returns them.
            return httpx2.Response(200, json=_message([
                {"type": "thinking", "thinking": "", "signature": "sig_opaque_123"},
                {"type": "tool_use", "id": "toolu_a", "name": "web_search", "input": {"query": "rag hallucination"}},
                {"type": "tool_use", "id": "toolu_b", "name": "knowledge_base_search", "input": {"query": "retrieval augmented generation"}},
            ], "tool_use"))
        return httpx2.Response(200, json=_message([{"type": "text", "text": "- RAG reduces hallucination [1.1]"}]))


def _claude(api: FakeMessagesAPI) -> ClaudeLLM:
    client = anthropic.AsyncAnthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(api)),
    )
    return ClaudeLLM(Settings(_env_file=None), client=client)


async def test_full_graph_through_real_sdk():
    api = FakeMessagesAPI()
    deps = make_deps(llm=_claude(api), cache=False)
    result = await build_graph(deps).ainvoke(initial_state(QUERY))

    assert result["answer"].startswith("RAG grounds answers")
    assert {s["id"] for s in result["sources"]} == {"1.1", "2.1"}

    # planner + 2 x (tool turn + answer turn) + streamed synthesis
    assert len(api.requests) == 6
    for headers, body in api.requests:
        assert FALLBACK_BETA in headers["anthropic-beta"]
        assert body["fallbacks"] == "default"
        assert body["model"] == "claude-opus-5-5"
        assert "thinking" not in body  # Opus 5.5: thinking is always on; never send disabled/budget
        assert body["output_config"]["effort"] in {"low", "medium"}
        assert "tool_choice" not in body or body["tool_choice"]["type"] in {"auto", "none"}

    plan_body = api.requests[0][1]
    assert plan_body["output_config"]["format"]["type"] == "json_schema"

    tool_turns = [b for _, b in api.requests if b.get("tools") and len(b["messages"]) == 1]
    assert len(tool_turns) == 2
    assert all(t["strict"] is True for t in tool_turns[0]["tools"])

    followups = [b for _, b in api.requests if len(b.get("messages", [])) == 3]
    assert len(followups) == 2
    for body in followups:
        assistant, results = body["messages"][1], body["messages"][2]
        # The assistant turn is echoed back unchanged, thinking signature included.
        assert assistant["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig_opaque_123"}
        # Both parallel tool results come back in ONE user message, paired by id.
        assert [r["tool_use_id"] for r in results["content"]] == ["toolu_a", "toolu_b"]
        assert all(r["type"] == "tool_result" for r in results["content"])

    synth = api.requests[-1][1]
    assert synth["stream"] is True and "[1.1]" in synth["messages"][0]["content"]


async def test_streaming_events_reach_the_graph_stream():
    deps = make_deps(llm=_claude(FakeMessagesAPI()), cache=False)
    tokens = []
    async for mode, chunk in build_graph(deps).astream(initial_state(QUERY), stream_mode=["custom", "values"]):
        if mode == "custom" and chunk["type"] == "token":
            tokens.append(chunk["text"])
    assert len(tokens) > 5  # incremental, not one blob
    assert "".join(tokens).strip().endswith("[2.1].")


async def test_refusal_is_raised_not_swallowed():
    llm = _claude(FakeMessagesAPI(refuse=True))
    with pytest.raises(LLMRefusalError, match="cyber"):
        await llm.create(model="claude-opus-5-5", max_tokens=100, messages=[{"role": "user", "content": "hi"}])
