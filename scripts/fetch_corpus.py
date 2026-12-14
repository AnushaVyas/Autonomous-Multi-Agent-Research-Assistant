"""Download a demo corpus of ML / AI arXiv abstracts as JSONL.

    python scripts/fetch_corpus.py --count 5000                 # Hugging Face mirror (fast, default)
    python scripts/fetch_corpus.py --count 5000 --source arxiv  # live arXiv API (richer metadata, slow)

Sources:
  hf    - CShorten/ML-ArXiv-Papers via the Hugging Face datasets-server rows API (CDN-backed).
  arxiv - the public arXiv API (https://info.arxiv.org/help/api/), paged politely; often slow.

Output is appended page by page, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator
from urllib.parse import quote_plus

import httpx

ROOT = Path(__file__).resolve().parent.parent

ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_NS = {"a": "http://www.w3.org/2005/Atom"}
ARXIV_QUERY = "cat:cs.CL OR cat:cs.AI OR cat:cs.IR OR cat:cs.LG OR cat:cs.MA"

HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_DATASET = "CShorten/ML-ArXiv-Papers"


def _clean(text: str) -> str:
    return " ".join((text or "").split())


def parse_arxiv(feed: str) -> list[dict]:
    root = ET.fromstring(feed)
    docs = []
    for e in root.findall("a:entry", ARXIV_NS):
        arxiv_id = _clean(e.findtext("a:id", "", ARXIV_NS))
        if not arxiv_id:
            continue
        docs.append({
            "id": arxiv_id.rsplit("/", 1)[-1],
            "title": _clean(e.findtext("a:title", "", ARXIV_NS)),
            "text": _clean(e.findtext("a:summary", "", ARXIV_NS)),
            "url": arxiv_id.replace("http://", "https://"),
            "published": _clean(e.findtext("a:published", "", ARXIV_NS))[:10],
            "authors": [_clean(a.findtext("a:name", "", ARXIV_NS)) for a in e.findall("a:author", ARXIV_NS)][:8],
        })
    return docs


def arxiv_pages(start: int, page_size: int) -> Iterator[tuple[dict, callable]]:
    while True:
        params = {"search_query": ARXIV_QUERY, "start": start, "max_results": page_size,
                  "sortBy": "submittedDate", "sortOrder": "descending"}
        yield params, lambda r: parse_arxiv(r.text)
        start += page_size


def parse_hf(payload: dict) -> list[dict]:
    docs = []
    for item in payload.get("rows", []):
        row = item["row"]
        title = _clean(row.get("title", ""))
        docs.append({
            "id": f"ml-arxiv-{item['row_idx']}",
            "title": title,
            "text": _clean(row.get("abstract", "")),
            # The mirror has no arXiv ids; link to an exact-title search instead.
            "url": f"https://arxiv.org/search/?searchtype=title&query={quote_plus(title)}",
        })
    return docs


def hf_pages(start: int) -> Iterator[tuple[dict, callable]]:
    while True:
        params = {"dataset": HF_DATASET, "config": "default", "split": "train", "offset": start, "length": 100}
        yield params, lambda r: parse_hf(r.json())
        start += 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=5000)
    ap.add_argument("--source", choices=["hf", "arxiv"], default="hf")
    ap.add_argument("--page-size", type=int, default=200, help="arxiv only")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "corpus.jsonl")
    ap.add_argument("--delay", type=float, default=None, help="seconds between calls (arXiv asks for >=3)")
    ap.add_argument("--retries", type=int, default=6)
    args = ap.parse_args()
    delay = args.delay if args.delay is not None else (3.0 if args.source == "arxiv" else 0.2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8") as f:
            seen = {json.loads(line)["id"] for line in f if line.strip()}
        print(f"Resuming with {len(seen)} documents already saved", flush=True)

    if args.source == "arxiv":
        url, pages = ARXIV_API, arxiv_pages((len(seen) // args.page_size) * args.page_size, args.page_size)
    else:
        url, pages = HF_ROWS_API, hf_pages(len(seen) // 100 * 100)

    with httpx.Client(timeout=httpx.Timeout(120, connect=30), follow_redirects=True) as client, \
            args.out.open("a", encoding="utf-8") as out:
        for params, parse in pages:
            if len(seen) >= args.count:
                break
            batch = None
            for attempt in range(args.retries):
                try:
                    r = client.get(url, params=params)
                    r.raise_for_status()
                    batch = parse(r)
                    break
                except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
                    wait = min(60, max(delay, 1) * 2 ** attempt)
                    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
                        wait = float(exc.response.headers.get("retry-after", 30))
                    print(f"  attempt {attempt + 1} failed ({str(exc).splitlines()[0]}); retrying in {wait:.0f}s",
                          file=sys.stderr, flush=True)
                    time.sleep(wait)
            if batch is None:
                print("Source kept failing; re-run to resume.", file=sys.stderr, flush=True)
                break
            if not batch:
                print("Source exhausted.", flush=True)
                break
            new = 0
            for d in batch:
                if d["text"] and d["id"] not in seen and len(seen) < args.count:
                    seen.add(d["id"])
                    out.write(json.dumps(d, ensure_ascii=False) + "\n")
                    new += 1
            out.flush()
            if len(seen) % 1000 < new or len(seen) >= args.count:
                print(f"fetched {len(seen)}/{args.count}", flush=True)
            time.sleep(delay)

    print(f"{args.out} now holds {len(seen)} documents", flush=True)


if __name__ == "__main__":
    main()
