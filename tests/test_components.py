import time

from app.cache import LocalSemanticCache
from app.config import Settings
from app.tools import SourceRegistry, ToolBox
from tests.conftest import FakeEmbed, FakeSearch


def settings(**kw):
    return Settings(_env_file=None, **kw)


async def test_local_cache_threshold_and_ttl():
    emb = FakeEmbed()
    cache = LocalSemanticCache(settings(cache_similarity_threshold=0.9, cache_ttl_seconds=60))
    await cache.store("what is rag", emb.get_query_embedding("what is rag"), "answer", [])

    hit = await cache.lookup(emb.get_query_embedding("What is RAG"))
    assert hit and hit["answer"] == "answer" and hit["similarity"] > 0.99
    assert await cache.lookup(emb.get_query_embedding("completely unrelated question about cooking")) is None

    cache._entries[0]["created_at"] = time.time() - 120  # expire it
    assert await cache.lookup(emb.get_query_embedding("what is rag")) is None


def test_source_registry_ids_and_dedupe():
    reg = SourceRegistry(prefix=3)
    a = reg.add({"title": "A", "url": "https://a", "content": "", "type": "web"})
    b = reg.add({"title": "B", "url": "https://b", "content": "", "type": "web"})
    again = reg.add({"title": "A dup", "url": "https://a", "content": "", "type": "web"})
    assert (a["id"], b["id"], again["id"]) == ("3.1", "3.2", "3.1")
    assert len(reg.sources) == 2


async def test_toolbox_validates_input_and_unknown_tools():
    tb = ToolBox(FakeSearch("knowledge_base"), FakeSearch("web"))
    reg = SourceRegistry(prefix=1)
    content, is_error = await tb.execute("knowledge_base_search", {"query": ""}, reg)
    assert is_error and "INVALID_INPUT" in content
    content, is_error = await tb.execute("delete_everything", {"query": "x"}, reg)
    assert is_error
    content, is_error = await tb.execute("web_search", {"query": "llm agents"}, reg)
    assert not is_error and '"id": "1.1"' in content


def test_tool_definitions_respect_availability():
    kb, web = FakeSearch("knowledge_base"), FakeSearch("web")
    web.available = False
    names = [t["name"] for t in ToolBox(kb, web).definitions()]
    assert names == ["knowledge_base_search"]
