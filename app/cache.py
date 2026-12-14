"""Semantic answer cache.

A query whose embedding is within `cache_similarity_threshold` (cosine) of a previously
answered query returns the stored answer immediately, skipping the agent pipeline.
Backed by a dedicated Pinecone namespace, or an in-process matrix when Pinecone is off.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from abc import ABC, abstractmethod

import numpy as np

from app.config import Settings

# Pinecone caps metadata at 40KB per vector; leave headroom for the other fields.
_MAX_ANSWER_CHARS = 30_000


class SemanticCache(ABC):
    def __init__(self, settings: Settings):
        self.threshold = settings.cache_similarity_threshold
        self.ttl = settings.cache_ttl_seconds

    @abstractmethod
    async def lookup(self, embedding: list[float]) -> dict | None: ...

    @abstractmethod
    async def store(self, query: str, embedding: list[float], answer: str, sources: list[dict]) -> None: ...

    def _fresh(self, created_at: float) -> bool:
        return time.time() - created_at <= self.ttl


class LocalSemanticCache(SemanticCache):
    def __init__(self, settings: Settings, max_entries: int = 5000):
        super().__init__(settings)
        self.max_entries = max_entries
        self._vectors: list[np.ndarray] = []
        self._entries: list[dict] = []
        self._lock = threading.Lock()

    async def lookup(self, embedding: list[float]) -> dict | None:
        with self._lock:
            if not self._vectors:
                return None
            matrix = np.vstack(self._vectors)
            entries = list(self._entries)
        q = _normalize(np.asarray(embedding, dtype=np.float32))
        scores = matrix @ q
        best = int(np.argmax(scores))
        entry = entries[best]
        if scores[best] >= self.threshold and self._fresh(entry["created_at"]):
            return {**entry, "similarity": float(scores[best])}
        return None

    async def store(self, query, embedding, answer, sources) -> None:
        with self._lock:
            self._vectors.append(_normalize(np.asarray(embedding, dtype=np.float32)))
            self._entries.append(
                {"query": query, "answer": answer, "sources": sources, "created_at": time.time()}
            )
            if len(self._vectors) > self.max_entries:
                self._vectors.pop(0)
                self._entries.pop(0)


class PineconeSemanticCache(SemanticCache):
    def __init__(self, settings: Settings, index):
        super().__init__(settings)
        self.index = index
        self.namespace = settings.cache_namespace

    async def lookup(self, embedding: list[float]) -> dict | None:
        res = await asyncio.to_thread(
            self.index.query,
            vector=embedding,
            top_k=1,
            namespace=self.namespace,
            include_metadata=True,
        )
        matches = res.matches or []
        if not matches:
            return None
        m = matches[0]
        meta = m.metadata or {}
        if m.score < self.threshold or not self._fresh(float(meta.get("created_at", 0))):
            return None
        return {
            "query": meta.get("query", ""),
            "answer": meta.get("answer", ""),
            "sources": json.loads(meta.get("sources", "[]")),
            "created_at": float(meta.get("created_at", 0)),
            "similarity": float(m.score),
        }

    async def store(self, query, embedding, answer, sources) -> None:
        trimmed = [{k: s.get(k) for k in ("id", "title", "url", "type")} for s in sources]
        while trimmed and len(json.dumps(trimmed)) > 8000:
            trimmed.pop()
        sources_json = json.dumps(trimmed)
        vector_id = hashlib.sha256(query.strip().lower().encode()).hexdigest()[:32]
        await asyncio.to_thread(
            self.index.upsert,
            vectors=[
                {
                    "id": vector_id,
                    "values": embedding,
                    "metadata": {
                        "query": query[:1000],
                        "answer": answer[:_MAX_ANSWER_CHARS],
                        "sources": sources_json,
                        "created_at": time.time(),
                    },
                }
            ],
            namespace=self.namespace,
        )


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n else v


def build_cache(settings: Settings) -> SemanticCache | None:
    if not settings.cache_enabled:
        return None
    if settings.use_pinecone:
        from app.knowledge_base import get_pinecone_index

        return PineconeSemanticCache(settings, get_pinecone_index(settings, create=True))
    return LocalSemanticCache(settings)
