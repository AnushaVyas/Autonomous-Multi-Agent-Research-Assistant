import asyncio
import hashlib

import numpy as np
import pytest

from app.cache import LocalSemanticCache
from app.config import Settings
from app.graph import Deps, build_graph
from app.llm import FakeLLM
from app.tools import ToolBox


class FakeEmbed:
    """Deterministic bag-of-words hash embedding (no model download in unit tests)."""

    dim = 64

    def get_query_embedding(self, text: str) -> list[float]:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in text.lower().split():
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()


class FakeSearch:
    """Stands in for both the knowledge base and Tavily; tracks peak concurrency."""

    def __init__(self, kind: str, delay: float = 0.1, fail: bool = False):
        self.kind = kind
        self.delay = delay
        self.fail = fail
        self.available = True
        self.backend = "fake"
        self.calls: list[str] = []
        self.active = 0
        self.peak = 0

    async def search(self, query: str, top_k=None) -> list[dict]:
        self.calls.append(query)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(self.delay)
            if self.fail:
                raise ConnectionError(f"{self.kind} backend unavailable")
            return [
                {
                    "title": f"{self.kind} result {i} for {query[:30]}",
                    "url": f"https://{self.kind}.example/{abs(hash(query)) % 10_000}/{i}",
                    "content": f"Evidence {i} about {query}",
                    "score": 0.9 - i * 0.1,
                    "type": self.kind,
                }
                for i in range(2)
            ]
        finally:
            self.active -= 1

    def document_count(self) -> int:
        return 5000


def make_deps(*, llm=None, kb=None, web=None, cache=True, **overrides) -> Deps:
    settings = Settings(mock_llm=True, cache_enabled=cache, _env_file=None, **overrides)
    return Deps(
        settings=settings,
        llm=llm or FakeLLM(latency=0.01),
        toolbox=ToolBox(kb or FakeSearch("knowledge_base"), web or FakeSearch("web")),
        cache=LocalSemanticCache(settings) if cache else None,
        embed_model=FakeEmbed(),
    )


@pytest.fixture
def deps():
    return make_deps()


@pytest.fixture
def graph(deps):
    return build_graph(deps)
