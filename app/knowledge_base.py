"""RAG knowledge base: LlamaIndex over Pinecone (or a persisted local index as fallback)."""

from __future__ import annotations

import asyncio
import logging
from functools import lru_cache

import numpy as np

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import QueryBundle
from llama_index.embeddings.fastembed import FastEmbedEmbedding

from app.config import Settings

log = logging.getLogger(__name__)


@lru_cache
def get_embed_model(model_name: str) -> FastEmbedEmbedding:
    """One shared ONNX embedding model per process (used by RAG and the semantic cache)."""
    return FastEmbedEmbedding(model_name=model_name)


async def embed_query(embed_model: FastEmbedEmbedding, text: str) -> list[float]:
    return await asyncio.to_thread(embed_model.get_query_embedding, text)


_pinecone_indexes: dict[tuple, object] = {}


def get_pinecone_index(settings: Settings, create: bool = False):
    """Pinecone index handle (one per process). Set PINECONE_HOST to target Pinecone Local."""
    key = (settings.pinecone_api_key, settings.pinecone_host, settings.pinecone_index)
    if key in _pinecone_indexes:
        return _pinecone_indexes[key]

    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=settings.pinecone_api_key, host=settings.pinecone_host)
    if create and not pc.has_index(settings.pinecone_index):
        log.info("Creating Pinecone index %s (dim=%d)", settings.pinecone_index, settings.embed_dim)
        pc.create_index(
            name=settings.pinecone_index,
            dimension=settings.embed_dim,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )
    if settings.pinecone_host:
        # Pinecone Local serves plain HTTP but reports index hosts as https://.
        host = pc.describe_index(settings.pinecone_index).host
        if settings.pinecone_host.startswith("http://"):
            host = host.replace("https://", "http://")
        index = pc.Index(host=host)
    else:
        index = pc.Index(settings.pinecone_index)
    _pinecone_indexes[key] = index
    return index


def pinecone_vector_store(settings: Settings):
    from llama_index.vector_stores.pinecone import PineconeVectorStore

    return PineconeVectorStore(
        pinecone_index=get_pinecone_index(settings, create=True),
        namespace=settings.docs_namespace,
    )


class KnowledgeBase:
    def __init__(self, settings: Settings, embed_model: FastEmbedEmbedding):
        self.settings = settings
        self.embed_model = embed_model
        self.backend = "pinecone" if settings.use_pinecone else "local"
        self.index = self._load_index()
        self._retriever = (
            self.index.as_retriever(similarity_top_k=settings.kb_top_k) if self.index else None
        )
        self._matrix = _MatrixSearcher(self.index) if self.index and self.backend == "local" else None

    def _load_index(self) -> VectorStoreIndex | None:
        if self.settings.use_pinecone:
            return VectorStoreIndex.from_vector_store(
                pinecone_vector_store(self.settings), embed_model=self.embed_model
            )
        index_dir = self.settings.local_index_dir
        if not (index_dir / "docstore.json").exists():
            log.warning("No local index at %s - run scripts/ingest.py. KB search disabled.", index_dir)
            return None
        storage = StorageContext.from_defaults(persist_dir=str(index_dir))
        return load_index_from_storage(storage, embed_model=self.embed_model)

    @property
    def available(self) -> bool:
        return self._retriever is not None

    def document_count(self) -> int:
        if self.index is None:
            return 0
        if self.backend == "pinecone":
            # Pinecone only knows vectors (chunks); abstracts are ~1 chunk each.
            stats = get_pinecone_index(self.settings).describe_index_stats()
            ns = stats.namespaces.get(self.settings.docs_namespace)
            return ns.vector_count if ns else 0
        return len({node.ref_doc_id for node in self.index.docstore.docs.values()})

    async def search(self, query: str, top_k: int | None = None) -> list[dict]:
        if self._retriever is None:
            return []
        k = top_k or self.settings.kb_top_k
        # Embedding + retrieval are CPU / blocking-IO bound; keep them off the event loop.
        embedding = await embed_query(self.embed_model, query)
        if self._matrix is not None:
            hits = self._matrix.search(embedding, k)
        else:
            retriever = self._retriever if k == self.settings.kb_top_k else self.index.as_retriever(similarity_top_k=k)
            nodes = await asyncio.to_thread(
                retriever.retrieve, QueryBundle(query_str=query, embedding=embedding)
            )
            hits = [(n.node, n.score) for n in nodes]
        return [
            {
                "title": node.metadata.get("title", "Untitled"),
                "url": node.metadata.get("url", ""),
                "content": node.get_content()[:1200],
                "score": round(float(score or 0.0), 4),
                "type": "knowledge_base",
            }
            for node, score in hits
        ]


class _MatrixSearcher:
    """Exact cosine search over the local index as one matrix-vector product.

    LlamaIndex's SimpleVectorStore rebuilds its arrays on every query (~150 ms for 5k
    vectors, GIL-bound), which serialises concurrent requests. Precomputing the
    normalised matrix once makes a query ~1 ms. Pinecone does the equivalent server-side.
    """

    def __init__(self, index: VectorStoreIndex):
        embeddings = index.vector_store.data.embedding_dict
        self.ids = list(embeddings)
        matrix = np.asarray([embeddings[i] for i in self.ids], dtype=np.float32)
        matrix /= np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12, None)
        self.matrix = matrix
        self.docstore = index.docstore

    def search(self, embedding: list[float], k: int) -> list[tuple]:
        q = np.asarray(embedding, dtype=np.float32)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        scores = self.matrix @ q
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.docstore.get_node(self.ids[i]), float(scores[i])) for i in top]
