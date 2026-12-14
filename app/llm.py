"""LLM access layer.

`ClaudeLLM` wraps the official Anthropic async SDK. `FakeLLM` is a scripted stand-in with
the same surface so the whole pipeline (graph, tools, SSE, load test) can run offline.

Both expose:
    await llm.create(**messages_params)      -> Message (content blocks + stop_reason)
    async for text in llm.stream_text(**params) -> incremental text
"""

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace
from typing import Any, AsyncIterator, Protocol

import anthropic

from app.config import Settings

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMRefusalError(RuntimeError):
    """Claude (and any fallback model) declined the request."""


class LLM(Protocol):
    async def create(self, **params: Any) -> Any: ...

    def stream_text(self, **params: Any) -> AsyncIterator[str]: ...


class ClaudeLLM:
    def __init__(self, settings: Settings, client: anthropic.AsyncAnthropic | None = None):
        # api_key=None lets the SDK resolve ANTHROPIC_API_KEY / auth token / `ant` profile.
        self.client = client or anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key, max_retries=3, timeout=120.0
        )
        self.extra: dict[str, Any] = (
            {"betas": [FALLBACK_BETA], "fallbacks": "default"} if settings.enable_fallbacks else {}
        )

    async def create(self, **params: Any) -> Any:
        message = await self.client.beta.messages.create(**params, **self.extra)
        _raise_on_refusal(message)
        return message

    async def stream_text(self, **params: Any) -> AsyncIterator[str]:
        async with self.client.beta.messages.stream(**params, **self.extra) as stream:
            async for text in stream.text_stream:
                yield text
            final = await stream.get_final_message()
        _raise_on_refusal(final)

    async def aclose(self) -> None:
        await self.client.close()


def _raise_on_refusal(message: Any) -> None:
    if message.stop_reason == "refusal":
        details = getattr(message, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        raise LLMRefusalError(f"Request declined by the model (category={category})")


def text_of(message: Any) -> str:
    """Concatenate the visible text blocks of a message."""
    return "".join(b.text for b in message.content if b.type == "text").strip()


# ---------------------------------------------------------------------------
# Offline fake
# ---------------------------------------------------------------------------

_SOURCE_ID = re.compile(r'"id":\s*"(\d+\.\d+)"')


class FakeLLM:
    """Deterministic scripted model that mimics Claude's tool-use protocol.

    - Structured-output calls (planner / reviewer) return schema-shaped JSON.
    - Tool-enabled calls first request every offered tool, then summarise the results.
    - Streaming calls emit an answer built from the findings in the prompt.
    """

    def __init__(self, latency: float = 0.05):
        self.latency = latency
        self.calls: list[dict[str, Any]] = []

    async def create(self, **params: Any) -> Any:
        self.calls.append(params)
        await asyncio.sleep(self.latency)
        fmt = (params.get("output_config") or {}).get("format")
        if fmt:
            return _msg([_text(json.dumps(self._structured(fmt["schema"], params)))])

        tools = params.get("tools") or []
        last = params["messages"][-1]
        has_results = isinstance(last["content"], list) and any(
            isinstance(c, dict) and c.get("type") == "tool_result" for c in last["content"]
        )
        if tools and not has_results and (params.get("tool_choice") or {}).get("type") != "none":
            question = _first_line(params["messages"][0]["content"])
            blocks = [
                SimpleNamespace(type="tool_use", id=f"toolu_fake_{i}", name=t["name"], input={"query": question})
                for i, t in enumerate(tools)
            ]
            return _msg(blocks, stop_reason="tool_use")

        ids = _SOURCE_ID.findall(json.dumps(params["messages"], default=str))
        cites = " ".join(f"[{i}]" for i in ids[:3]) or ""
        return _msg([_text(f"Key findings gathered from the available sources. {cites}".strip())])

    async def stream_text(self, **params: Any) -> AsyncIterator[str]:
        self.calls.append(params)
        prompt = params["messages"][-1]["content"]
        ids = re.findall(r"\[(\d+\.\d+)\]", prompt)
        answer = (
            "## Summary\n\nThis answer synthesises the research findings from parallel agents. "
            + (" ".join(f"[{i}]" for i in dict.fromkeys(ids[:4])) if ids else "")
            + "\n\n## Details\n\nEach sub-question was investigated independently and the evidence was merged."
        )
        words = re.findall(r"\S+\s*", answer)
        for word in words:
            await asyncio.sleep(self.latency / len(words))  # whole stream takes ~latency
            yield word

    @staticmethod
    def _structured(schema: dict, params: dict) -> dict:
        props = schema.get("properties", {})
        if "sub_questions" in props:
            query = _first_line(params["messages"][-1]["content"]).removeprefix("Research query: ")
            return {
                "reasoning": "Split into a direct question and a background question.",
                "sub_questions": [
                    {"question": query, "source": "both"},
                    {"question": f"Background and context: {query}", "source": "knowledge_base"},
                ],
            }
        if "sufficient" in props:
            return {"sufficient": True, "follow_up_questions": []}
        return {}

    async def aclose(self) -> None:
        return None


def _first_line(content: Any) -> str:
    text = content if isinstance(content, str) else json.dumps(content, default=str)
    return text.strip().splitlines()[0]


def _text(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def _msg(content: list, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(content=content, stop_reason=stop_reason)


def build_llm(settings: Settings) -> LLM:
    return FakeLLM(latency=settings.mock_llm_latency) if settings.mock_llm else ClaudeLLM(settings)
