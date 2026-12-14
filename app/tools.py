"""Function-calling tools exposed to the research agents."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from app.knowledge_base import KnowledgeBase
from app.web_search import WebSearch

log = logging.getLogger(__name__)

_QUERY_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string", "description": "A focused search query."}},
    "required": ["query"],
    "additionalProperties": False,
}

WEB_SEARCH_TOOL = {
    "name": "web_search",
    "description": (
        "Search the live web (Tavily) for current information, news, recent releases, or facts "
        "not likely to be in the internal corpus. Returns titles, URLs and content snippets."
    ),
    "strict": True,
    "input_schema": _QUERY_SCHEMA,
}

KB_SEARCH_TOOL = {
    "name": "knowledge_base_search",
    "description": (
        "Semantic search over the indexed internal document corpus (research papers and documents). "
        "Use for established concepts, methods and prior work. Returns the most relevant passages."
    ),
    "strict": True,
    "input_schema": _QUERY_SCHEMA,
}


@dataclass
class SourceRegistry:
    """Assigns citation ids like "2.3" (sub-question 2, source 3) to every retrieved item."""

    prefix: int
    sources: list[dict] = field(default_factory=list)

    def add(self, item: dict) -> dict:
        for existing in self.sources:
            if item["url"] and existing["url"] == item["url"]:
                return existing
        sid = f"{self.prefix}.{len(self.sources) + 1}"
        entry = {"id": sid, **item}
        self.sources.append(entry)
        return entry


class ToolBox:
    def __init__(self, kb: KnowledgeBase, web: WebSearch):
        self.kb = kb
        self.web = web

    def definitions(self, preference: str = "both") -> list[dict]:
        """Tools offered to a researcher. `preference` comes from the planner's routing hint;
        we always offer every *available* tool and let the agent decide, ordering the hint first."""
        tools = []
        if self.web.available:
            tools.append(WEB_SEARCH_TOOL)
        if self.kb.available:
            tools.append(KB_SEARCH_TOOL)
        if preference == "knowledge_base":
            tools.sort(key=lambda t: t["name"] != "knowledge_base_search")
        return tools

    async def execute(self, name: str, tool_input: Any, registry: SourceRegistry) -> tuple[str, bool]:
        """Run one tool call. Returns (content for tool_result, is_error)."""
        query = tool_input.get("query") if isinstance(tool_input, dict) else None
        if not isinstance(query, str) or not query.strip():
            return json.dumps({"error": "INVALID_INPUT: 'query' must be a non-empty string"}), True
        try:
            if name == "web_search":
                items = await self.web.search(query)
            elif name == "knowledge_base_search":
                items = await self.kb.search(query)
            else:
                return json.dumps({"error": f"Unknown tool {name}"}), True
        except Exception as exc:  # tool failures go back to the model, not up the stack
            log.exception("Tool %s failed", name)
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), True

        results = [registry.add(item) for item in items]
        if not results:
            return json.dumps({"results": [], "note": "No results found."}), False
        payload = [
            {"id": r["id"], "title": r["title"], "url": r["url"], "content": r["content"]}
            for r in results
        ]
        return json.dumps({"results": payload}, ensure_ascii=False), False
