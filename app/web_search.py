"""Tavily web search."""

from __future__ import annotations

import httpx
from tavily import AsyncTavilyClient

from app.config import Settings


class WebSearch:
    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None):
        self.max_results = settings.tavily_max_results
        self.client = (
            AsyncTavilyClient(api_key=settings.tavily_api_key, client=http_client)
            if settings.use_tavily
            else None
        )

    @property
    def available(self) -> bool:
        return self.client is not None

    async def search(self, query: str) -> list[dict]:
        if self.client is None:
            return []
        response = await self.client.search(
            query=query, max_results=self.max_results, search_depth="basic"
        )
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": (r.get("content") or "")[:1200],
                "score": round(float(r.get("score") or 0.0), 4),
                "type": "web",
            }
            for r in response.get("results", [])
        ]
