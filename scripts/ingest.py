"""Index documents into the knowledge base (Pinecone if PINECONE_API_KEY is set, else local).

    python scripts/ingest.py                       # data/corpus.jsonl
    python scripts/ingest.py --jsonl my.jsonl      # {"title","text","url",...} per line
    python scripts/ingest.py --dir ./my_docs       # PDFs, .md, .txt, .docx ... via SimpleDirectoryReader
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llama_index.core import Document, StorageContext, VectorStoreIndex  # noqa: E402
from llama_index.core.node_parser import SentenceSplitter  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.knowledge_base import get_embed_model, pinecone_vector_store  # noqa: E402


def load_jsonl(path: Path, limit: int | None) -> list[Document]:
    docs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            title = d.get("title", "")
            docs.append(Document(
                text=f"{title}\n\n{d['text']}" if title else d["text"],
                doc_id=d.get("id") or d.get("url") or None,
                metadata={
                    "title": title,
                    "url": d.get("url", ""),
                    "published": d.get("published", ""),
                    "authors": ", ".join(d.get("authors", []))[:300],
                },
                excluded_embed_metadata_keys=["url", "published", "authors"],
                excluded_llm_metadata_keys=["url"],
            ))
            if limit and len(docs) >= limit:
                break
    return docs


def load_dir(path: Path, limit: int | None) -> list[Document]:
    from llama_index.core import SimpleDirectoryReader

    docs = SimpleDirectoryReader(str(path), recursive=True).load_data()
    for d in docs:
        name = d.metadata.get("file_name", "document")
        d.metadata.setdefault("title", name)
        d.metadata.setdefault("url", "")
    return docs[:limit] if limit else docs


def migrate_local_to_pinecone(settings) -> None:
    if not settings.use_pinecone:
        sys.exit("--from-local needs PINECONE_API_KEY (and PINECONE_HOST for Pinecone Local).")
    from llama_index.core import load_index_from_storage

    t0 = time.perf_counter()
    storage = StorageContext.from_defaults(persist_dir=str(settings.local_index_dir))
    local = load_index_from_storage(storage, embed_model=get_embed_model(settings.embed_model))
    embeddings = local.vector_store.data.embedding_dict
    nodes = list(local.docstore.docs.values())
    for node in nodes:
        node.embedding = embeddings[node.node_id]
    store = pinecone_vector_store(settings)
    for i in range(0, len(nodes), 500):
        store.add(nodes[i:i + 500])
        print(f"upserted {min(i + 500, len(nodes))}/{len(nodes)} chunks", flush=True)
    print(f"Copied {len(nodes)} chunks into Pinecone '{settings.pinecone_index}/{settings.docs_namespace}' "
          f"in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--jsonl", type=Path, default=ROOT / "data" / "corpus.jsonl")
    src.add_argument("--dir", type=Path)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=64, help="embedding batch size (higher = more RAM)")
    ap.add_argument("--from-local", action="store_true",
                    help="copy the existing local index (with its embeddings) into Pinecone - no re-embedding")
    args = ap.parse_args()

    settings = get_settings()
    if args.from_local:
        migrate_local_to_pinecone(settings)
        return
    docs = load_dir(args.dir, args.limit) if args.dir else load_jsonl(args.jsonl, args.limit)
    if not docs:
        sys.exit("No documents found.")
    print(f"Loaded {len(docs)} documents")

    embed_model = get_embed_model(settings.embed_model)
    embed_model.embed_batch_size = args.batch_size
    splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=64)

    t0 = time.perf_counter()
    if settings.use_pinecone:
        print(f"Target: Pinecone index '{settings.pinecone_index}' namespace '{settings.docs_namespace}'")
        storage = StorageContext.from_defaults(vector_store=pinecone_vector_store(settings))
        VectorStoreIndex.from_documents(
            docs, storage_context=storage, embed_model=embed_model,
            transformations=[splitter], show_progress=True, insert_batch_size=1024,
        )
    else:
        out = settings.local_index_dir
        print(f"Target: local index at {out}")
        index = VectorStoreIndex.from_documents(
            docs, embed_model=embed_model, transformations=[splitter], show_progress=True,
        )
        out.mkdir(parents=True, exist_ok=True)
        index.storage_context.persist(persist_dir=str(out))
    print(f"Indexed {len(docs)} documents in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
