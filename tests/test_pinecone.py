"""Pinecone-backed semantic cache and knowledge base.

Unit tests use a fake index that returns the pinecone SDK's own response classes, so they always
run. The live tests target Pinecone Local (docker emulator) and are skipped when it isn't running:

    docker run -d --name pinecone-local -e PORT=5080 -e PINECONE_HOST=localhost \
        -p 5080-5090:5080-5090 ghcr.io/pinecone-io/pinecone-local:latest
"""

import time
import uuid

import httpx
import numpy as np
import pytest
from pinecone import QueryResponse, ScoredVector

from app.cache import PineconeSemanticCache
from app.config import Settings
from tests.conftest import FakeEmbed

PINECONE_LOCAL = "http://localhost:5080"


class FakePineconeIndex:
    """In-memory stand-in implementing the subset of pinecone.Index the cache uses."""

    def __init__(self):
        self.namespaces: dict[str, dict[str, tuple[list[float], dict]]] = {}

    def upsert(self, vectors, namespace):
        ns = self.namespaces.setdefault(namespace, {})
        for v in vectors:
            ns[v["id"]] = (v["values"], v["metadata"])

    def query(self, vector, top_k, namespace, include_metadata):
        q = np.asarray(vector)
        scored = sorted(
            (
                ScoredVector(id=i, score=float(np.dot(q, v) / (np.linalg.norm(q) * np.linalg.norm(v))), metadata=m)
                for i, (v, m) in self.namespaces.get(namespace, {}).items()
            ),
            key=lambda s: -s.score,
        )
        return QueryResponse(matches=scored[:top_k], namespace=namespace)


def _cache(index, **kw) -> PineconeSemanticCache:
    return PineconeSemanticCache(Settings(_env_file=None, cache_similarity_threshold=0.9, **kw), index)


async def test_pinecone_cache_hit_miss_and_namespace():
    index, emb = FakePineconeIndex(), FakeEmbed()
    cache = _cache(index)
    sources = [{"id": "1.1", "title": "VAE", "url": "https://x", "type": "knowledge_base", "content": "x" * 5000}]
    await cache.store("what is a vae", emb.get_query_embedding("what is a vae"), "answer [1.1]", sources)

    assert list(index.namespaces) == ["semantic-cache"]  # kept apart from the docs namespace
    hit = await cache.lookup(emb.get_query_embedding("What is a VAE"))
    assert hit["answer"] == "answer [1.1]" and hit["similarity"] > 0.99
    # content is dropped from cached sources to stay under Pinecone's 40KB metadata limit
    assert hit["sources"] == [{"id": "1.1", "title": "VAE", "url": "https://x", "type": "knowledge_base"}]
    assert await cache.lookup(emb.get_query_embedding("unrelated cooking question about pasta")) is None


async def test_pinecone_cache_ttl_and_metadata_limits():
    index, emb = FakePineconeIndex(), FakeEmbed()
    cache = _cache(index, cache_ttl_seconds=60)
    many_sources = [{"id": f"1.{i}", "title": "t" * 200, "url": "u" * 200, "type": "web"} for i in range(200)]
    await cache.store("q", emb.get_query_embedding("q"), "a" * 100_000, many_sources)

    (values, meta), = index.namespaces["semantic-cache"].values()
    assert len(meta["answer"]) == 30_000
    assert len(meta["sources"]) <= 8000
    assert await cache.lookup(emb.get_query_embedding("q"))  # still fresh

    meta["created_at"] = time.time() - 120
    assert await cache.lookup(emb.get_query_embedding("q")) is None  # expired


async def test_same_query_overwrites_instead_of_duplicating():
    index, emb = FakePineconeIndex(), FakeEmbed()
    cache = _cache(index)
    for answer in ("old", "new"):
        await cache.store("Same Question ", emb.get_query_embedding("same question"), answer, [])
    assert len(index.namespaces["semantic-cache"]) == 1
    assert (await cache.lookup(emb.get_query_embedding("same question")))["answer"] == "new"


# ---------------------------------------------------------------------------
# Live: Pinecone Local
# ---------------------------------------------------------------------------

def _pinecone_local_up() -> bool:
    try:
        return httpx.get(f"{PINECONE_LOCAL}/indexes", timeout=1).status_code == 200
    except httpx.HTTPError:
        return False


live = pytest.mark.skipif(not _pinecone_local_up(), reason="Pinecone Local not running on :5080")


@pytest.fixture
def live_settings():
    name = f"test-{uuid.uuid4().hex[:8]}"
    settings = Settings(_env_file=None, pinecone_api_key="pclocal", pinecone_host=PINECONE_LOCAL,
                        pinecone_index=name, embed_dim=FakeEmbed.dim)
    yield settings
    from pinecone import Pinecone

    Pinecone(api_key="pclocal", host=PINECONE_LOCAL).delete_index(name)


@live
async def test_live_pinecone_cache(live_settings):
    from app.cache import build_cache

    cache, emb = build_cache(live_settings), FakeEmbed()
    assert isinstance(cache, PineconeSemanticCache)
    await cache.store("how do transformers work", emb.get_query_embedding("how do transformers work"), "ans", [])
    for _ in range(20):  # the emulator indexes asynchronously
        hit = await cache.lookup(emb.get_query_embedding("How do transformers work"))
        if hit:
            break
        time.sleep(0.1)
    assert hit and hit["answer"] == "ans"


@live
async def test_live_pinecone_knowledge_base(live_settings):
    from llama_index.core.schema import TextNode

    from app.knowledge_base import KnowledgeBase, get_embed_model, pinecone_vector_store

    settings = live_settings.model_copy(update={"embed_dim": 384})
    embed = get_embed_model(settings.embed_model)
    titles = [
        "Semi-supervised node classification with graph convolutional networks",
        "Auto-encoding variational Bayes",
        "Regret analysis of stochastic multi-armed bandit problems",
    ]
    nodes = [
        TextNode(text=t, metadata={"title": t, "url": f"https://doc/{i}"}, embedding=embed.get_text_embedding(t))
        for i, t in enumerate(titles)
    ]
    pinecone_vector_store(settings).add(nodes)

    kb = KnowledgeBase(settings, embed)
    assert kb.backend == "pinecone"
    for _ in range(20):  # the emulator indexes asynchronously
        results = await kb.search("exploration vs exploitation in bandits", top_k=2)
        if results:
            break
        time.sleep(0.1)
    assert results[0]["title"] == titles[2]
    assert results[0]["url"] == "https://doc/2" and results[0]["type"] == "knowledge_base"
    assert kb.document_count() == 3
