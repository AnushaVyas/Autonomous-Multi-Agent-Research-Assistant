"""Concurrent load test against the SSE endpoint.

    python scripts/load_test.py --users 25 --requests-per-user 2 --url http://127.0.0.1:8000

Each virtual user opens an SSE stream per request and records time-to-first-token (TTFT),
end-to-end latency and whether the answer came from the semantic cache.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from dataclasses import dataclass, field

import httpx

QUERIES = [
    "How does retrieval-augmented generation reduce hallucinations in large language models?",
    "Compare LoRA and full fine-tuning for adapting LLMs to new domains.",
    "What are the main approaches to evaluating multi-agent LLM systems?",
    "Explain mixture-of-experts architectures and their efficiency trade-offs.",
    "What techniques improve long-context reasoning in transformers?",
    "How do vector databases perform approximate nearest neighbour search?",
    "What is direct preference optimization and how does it differ from RLHF?",
    "Summarize recent work on tool use and function calling by language models.",
    "What are the risks of prompt injection in LLM agents and known mitigations?",
    "How are diffusion models applied to text generation?",
    "What methods exist for detecting AI-generated text?",
    "How does speculative decoding speed up LLM inference?",
    "What are state space models like Mamba and how do they compare to attention?",
    "How do graph neural networks handle heterogeneous graphs?",
    "What is chain-of-thought prompting and when does it help?",
    "Survey approaches to hybrid sparse-dense retrieval for question answering.",
    "How is reinforcement learning used for LLM reasoning models?",
    "What are best practices for chunking documents in RAG pipelines?",
    "How do multimodal LLMs align vision encoders with language models?",
    "What benchmarks measure code generation ability of LLMs?",
    "How can knowledge graphs be combined with LLMs?",
    "What are the main causes of catastrophic forgetting and how is it mitigated?",
    "How does quantization affect LLM accuracy and latency?",
    "What is federated learning and what privacy guarantees does it provide?",
    "How do recommender systems use sequential user behaviour models?",
]


@dataclass
class Result:
    ok: bool
    latency_s: float
    ttft_s: float | None = None
    cache_hit: bool = False
    error: str | None = None


@dataclass
class Stats:
    results: list[Result] = field(default_factory=list)


async def run_one(client: httpx.AsyncClient, url: str, query: str, timeout: float) -> Result:
    t0 = time.perf_counter()
    ttft = None
    event = None
    try:
        async with client.stream(
            "POST", f"{url}/api/research/stream", json={"query": query}, timeout=timeout
        ) as resp:
            if resp.status_code != 200:
                return Result(False, time.perf_counter() - t0, error=f"HTTP {resp.status_code}")
            async for line in resp.aiter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    if event == "token" and ttft is None:
                        ttft = time.perf_counter() - t0
                    elif event == "error":
                        return Result(False, time.perf_counter() - t0, ttft, error=line[5:].strip())
                    elif event == "done":
                        done = json.loads(line[5:].strip())
                        return Result(True, time.perf_counter() - t0, ttft, cache_hit=done.get("cache_hit", False))
        return Result(False, time.perf_counter() - t0, ttft, error="stream ended without 'done'")
    except Exception as exc:
        return Result(False, time.perf_counter() - t0, ttft, error=f"{type(exc).__name__}: {exc}")


async def user(uid: int, client, args, stats: Stats, start_gate: asyncio.Event) -> None:
    await start_gate.wait()
    await asyncio.sleep(random.uniform(0, args.ramp))  # stagger arrivals over the ramp window
    rng = random.Random(args.seed + uid)
    for _ in range(args.requests_per_user):
        query = QUERIES[uid % len(QUERIES)] if args.distinct else rng.choice(QUERIES)
        r = await run_one(client, args.url, query, args.timeout)
        stats.results.append(r)
        status = "cache" if r.cache_hit else ("ok" if r.ok else f"ERR {r.error}")
        print(f"user {uid:02d}: {r.latency_s:6.2f}s  ttft={r.ttft_s or 0:5.2f}s  {status}")


def pct(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(p * len(s)))]


def summarize(label: str, rs: list[Result]) -> None:
    if not rs:
        return
    lat = [r.latency_s for r in rs]
    ttft = [r.ttft_s for r in rs if r.ttft_s is not None]
    print(f"\n{label} (n={len(rs)})")
    print(f"  end-to-end  p50={pct(lat, .5):.2f}s  p95={pct(lat, .95):.2f}s  max={max(lat):.2f}s  mean={statistics.mean(lat):.2f}s")
    if ttft:
        print(f"  first token p50={pct(ttft, .5):.2f}s  p95={pct(ttft, .95):.2f}s")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--users", type=int, default=25)
    ap.add_argument("--requests-per-user", type=int, default=1)
    ap.add_argument("--ramp", type=float, default=2.0, help="seconds over which users arrive")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--distinct", action="store_true", help="each user asks a different query (no cache hits on first pass)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    limits = httpx.Limits(max_connections=args.users + 5, max_keepalive_connections=args.users + 5)
    async with httpx.AsyncClient(limits=limits) as client:
        # Warm up connections first: on Windows, a cold loopback connection adds ~0.2-0.3s
        # that would otherwise be misattributed to the server.
        h = await client.get(f"{args.url}/api/health", timeout=30)
        h.raise_for_status()
        print("server:", h.json())
        await asyncio.gather(*(client.get(f"{args.url}/api/metrics") for _ in range(args.users)))

        stats = Stats()
        gate = asyncio.Event()
        tasks = [asyncio.create_task(user(i, client, args, stats, gate)) for i in range(args.users)]
        t0 = time.perf_counter()
        gate.set()
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0

    rs = stats.results
    ok = [r for r in rs if r.ok]
    print("\n" + "=" * 60)
    print(f"{args.users} concurrent users, {len(rs)} requests in {wall:.1f}s "
          f"({len(rs) / wall:.2f} req/s), errors={len(rs) - len(ok)}")
    summarize("All successful", ok)
    summarize("Cache misses (full multi-agent pipeline)", [r for r in ok if not r.cache_hit])
    summarize("Cache hits", [r for r in ok if r.cache_hit])
    errors = [r.error for r in rs if not r.ok]
    if errors:
        print("\nSample errors:", *errors[:5], sep="\n  ")


if __name__ == "__main__":
    asyncio.run(main())
