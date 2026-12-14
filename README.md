# Autonomous Multi-Agent Research Assistant

A multi-agent research assistant built on **LangGraph** (orchestration) and **LlamaIndex** (RAG).
It has **Tavily** web search, a **Pinecone** vector store and semantic cache, **Claude** for
planning, tool calling and synthesis, and a **FastAPI** service that streams progress and
answer tokens over **Server-Sent Events**.

```
                ┌──────────────┐  hit (cosine ≥ 0.93)
query ─────────►│ cache_lookup │─────────────────────────────────────────────► answer (≈50 ms)
                └──────┬───────┘
                       │ miss
                ┌──────▼───────┐  structured output: 1-4 sub-questions + source routing
                │   planner    │
                └──────┬───────┘
          Send() fan-out, one researcher per sub-question (run in parallel)
        ┌──────────────┼──────────────┐
  ┌─────▼─────┐  ┌─────▼─────┐  ┌─────▼─────┐   each researcher = autonomous tool-use loop
  │researcher1│  │researcher2│  │researcherN│   (web_search ‖ knowledge_base_search,
  └─────┬─────┘  └─────┬─────┘  └─────┬─────┘    parallel tool calls, ≤ MAX_TOOL_TURNS)
        └──────────────┼──────────────┘
                ┌──────▼───────┐  optional (MAX_RESEARCH_ROUNDS > 1): requests
                │   reviewer   │──► follow-up questions → another parallel research round
                └──────┬───────┘
                ┌──────▼───────┐  streamed tokens → SSE; inline [n.m] citations
                │ synthesizer  │
                └──────┬───────┘
                ┌──────▼───────┐  fire-and-forget upsert to the cache namespace
                │ cache_store  │
                └──────────────┘
```

## Features

| Feature | Where |
|---|---|
| Multi-agent graph: planner, parallel researchers, reviewer, synthesizer | [app/graph.py](app/graph.py), [app/agents.py](app/agents.py) |
| Autonomous multi-step tool use / function calling (strict JSON-schema tools, parallel calls, bounded loop) | [app/agents.py](app/agents.py) `research()`, [app/tools.py](app/tools.py) |
| RAG over a 5,000-document corpus (LlamaIndex + FastEmbed `bge-small-en-v1.5`) | [app/knowledge_base.py](app/knowledge_base.py), [scripts/ingest.py](scripts/ingest.py) |
| Tavily web search | [app/web_search.py](app/web_search.py) |
| Pinecone vector store (docs namespace) and semantic answer cache (cache namespace) | [app/knowledge_base.py](app/knowledge_base.py), [app/cache.py](app/cache.py) |
| Streaming inference: FastAPI + SSE (plan, tool calls, agent progress, tokens, sources) | [app/main.py](app/main.py) |
| Web UI with live agent activity | [app/static/index.html](app/static/index.html) |
| Concurrent load test (25 users, TTFT/latency percentiles, cache hit/miss split) | [scripts/load_test.py](scripts/load_test.py) |
| Refusal fallback (`fallbacks: "default"`), retries, tool errors fed back to the model | [app/llm.py](app/llm.py), [app/tools.py](app/tools.py) |

Every external service can be swapped for a local equivalent, so the project runs at any
level of configuration:

| Not configured | Fallback |
|---|---|
| `PINECONE_API_KEY` | Persisted local LlamaIndex vector store (`storage/index`) and an in-process semantic cache |
| `TAVILY_API_KEY` | Agents use the knowledge base only |
| `ANTHROPIC_API_KEY` | Set `MOCK_LLM=true` for a scripted offline LLM (RAG, cache, SSE and the graph still run for real) |

## Setup

Requires **Python 3.11** (the FastEmbed/LlamaIndex stack doesn't support 3.14 yet).

```powershell
cd research-assistant
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then add ANTHROPIC_API_KEY, TAVILY_API_KEY, PINECONE_API_KEY
```

### 1. Build the 5,000-document knowledge base

```powershell
python scripts/fetch_corpus.py --count 5000   # 5,000 ML arXiv abstracts -> data/corpus.jsonl
python scripts/ingest.py                      # embeds and indexes into Pinecone (or storage/index)
```

`fetch_corpus.py` pulls from the Hugging Face mirror `CShorten/ML-ArXiv-Papers` by default because
it's fast. That mirror has no arXiv IDs, so each citation links to an arXiv title search.
`--source arxiv` uses the live arXiv API instead, which adds real IDs, dates and authors but often
times out. Both sources save after every page and resume if interrupted.

Embedding runs on CPU. On the build machine, 5,000 abstracts took about 16 minutes at roughly
6 docs/s; this is a one-time cost. Query embedding takes about 10 ms. Keep `--batch-size` small:
256 used more than 8 GB of RAM and swapped.

To index your own documents (PDF, Markdown, text, DOCX and more), run `python scripts/ingest.py --dir path\to\docs`.
If `PINECONE_API_KEY` is set, ingestion creates the serverless index (384-dim, cosine) automatically.

If you already built the local index, copy it to Pinecone, embeddings included, without embedding
again. This took 22 seconds for 5,002 chunks, compared with about 16 minutes to re-embed:

```powershell
python scripts/ingest.py --from-local
```

To use Pinecone without a cloud account, run the Pinecone Local emulator in Docker:

```powershell
docker run -d --name pinecone-local -e PORT=5080 -e PINECONE_HOST=localhost -p 5080-5090:5080-5090 ghcr.io/pinecone-io/pinecone-local:latest
# then in .env:  PINECONE_API_KEY=pclocal   PINECONE_HOST=http://localhost:5080
```

### 2. Run the API

```powershell
uvicorn app.main:app --port 8000
```

Then open http://127.0.0.1:8000 to use the web UI. Links of the form
`http://127.0.0.1:8000/?q=your+question` run that question as soon as the page loads.

### 3. Call the API

```bash
# Streaming (SSE)
curl -N "http://127.0.0.1:8000/api/research/stream?q=How+does+speculative+decoding+work"
curl -N -X POST http://127.0.0.1:8000/api/research/stream -H "Content-Type: application/json" \
     -d '{"query": "Compare LoRA and full fine-tuning"}'

# Blocking JSON
curl -X POST http://127.0.0.1:8000/api/research -H "Content-Type: application/json" \
     -d '{"query": "What is direct preference optimization?"}'

curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/metrics     # request count, cache hit rate, p50/p95 latency and TTFT
```

The SSE stream emits these events in order:

1. `start`
2. `status` (planning / reviewing / synthesizing)
3. `plan`
4. `agent_start`, `tool_call`, `tool_result` and `agent_done` from each researcher
5. `token` events with the answer text
6. `sources`
7. `done` (latency, TTFT, cache hit) or `error`

A cache hit emits `cache_hit`, then `sources` and a single `token`.

### 4. Load test

```powershell
python scripts/load_test.py --users 25 --requests-per-user 2
python scripts/load_test.py --users 25 --distinct     # every user asks a different question (no cache hits on pass 1)
```

The script warms up connections first, then reports end-to-end and first-token p50/p95. It
reports cache misses (the full multi-agent pipeline) and cache hits separately.

### Docker

```bash
docker compose up --build
```

### Measured results (build machine, 8-core CPU, Windows 11)

No Claude, Tavily or Pinecone cloud keys were configured, so the following setup was used:

- **Real:** the 5,000-document index and semantic cache, both on Pinecone Local, plus LangGraph,
  SSE, the web UI and the load test.
- **Simulated:** Claude, via `MOCK_LLM=true` with `MOCK_LLM_LATENCY=2.5`. Each call takes
  2.5 seconds, roughly the time for a short, low-effort Claude call.
- **Off:** web search.

The latency results therefore show the architecture under realistic model timing. They aren't a
measurement of real Claude; run the load test again once keys are set.

| Scenario (25 concurrent users) | Requests | Errors | p50 | p95 | First token p50 |
|---|---|---|---|---|---|
| Single user, full pipeline | 1 | 0 | 10.3 s | – | 7.8 s |
| Distinct queries, full multi-agent pipeline | 25 | 0 | 10.77 s | 11.00 s | 8.26 s |
| Repeated queries, Pinecone semantic-cache hits | 50 | 0 | 0.08 s | 0.09 s | 0.07 s |
| Distinct queries, `MOCK_LLM_LATENCY=0.05` (framework overhead only, local index) | 25 | 0 | 0.55 s | 0.65 s | 0.39 s |

Running 25 users at once instead of one adds about 0.5 s to the median. The full pipeline is four
sequential LLM steps: plan, researcher tool turn, researcher answer, then synthesis. With two
sub-questions, running the researchers one after another would add another two steps per extra
researcher.

Local knowledge-base search takes 14 ms per query, and 25 concurrent searches take 164 ms. Results
are identical to LlamaIndex's retriever, which took 140 ms and 5.4 s; see `_MatrixSearcher` in
[app/knowledge_base.py](app/knowledge_base.py).

## Tests

```powershell
python -m pytest -q
```

The suite runs offline using a fake LLM, fake search backends and a hash embedder. It covers:

- The full pipeline and citations
- That researchers and tool calls really run concurrently
- Cache short-circuiting
- SSE event order
- Tool errors returned to the model
- The bounded tool loop
- The reviewer follow-up round
- Running with no tools configured
- The SSE, JSON, validation and metrics endpoints
- 25 concurrent streams

Two suites go through the real client libraries with simulated HTTP servers, so they need no keys:

- [tests/test_claude_contract.py](tests/test_claude_contract.py) runs the whole graph through the
  Anthropic SDK. It checks the fallback beta header, structured output, strict tools and effort
  settings, and that thinking blocks come back unchanged (including signatures). It also checks
  that parallel tool results return in one message, that SSE token streaming works and that
  refusals raise an error.
- [tests/test_tavily_contract.py](tests/test_tavily_contract.py) runs `tavily-python` and checks
  the request shape, response parsing, and that API errors reach the agent as tool errors.

[tests/test_pinecone.py](tests/test_pinecone.py) covers the Pinecone semantic cache: hits and
misses, its separate namespace, the TTL, the 40 KB metadata limit and overwriting a repeated
question. These tests always run, using a fake index built from the Pinecone SDK's own response
classes. Two more live tests run the cache and knowledge-base search against Pinecone Local. They
skip automatically unless the emulator is running on port 5080 (see Setup).

## Configuration and latency tuning

All settings are in [app/config.py](app/config.py) and can be overridden in `.env`. The models
default to `claude-opus-5-5`, with `low` effort for the planner and researcher hops and `medium`
for synthesis. Latency depends mostly on three things:

- **Model and effort per role.** Use `PLANNER_MODEL`, `RESEARCHER_MODEL`, `SYNTHESIZER_MODEL` and
  the `*_EFFORT` settings. Planner and researcher calls are short tool-routing hops and are the
  first place to trade depth for speed.
- **`MAX_TOOL_TURNS` and `MAX_RESEARCH_ROUNDS`.** Each extra round adds a full LLM round-trip.
- **Semantic cache.** Repeated or paraphrased questions skip the pipeline entirely.

The critical path is planner, then the slowest researcher, then synthesis. Researchers run in
parallel, so the number of sub-questions barely affects latency.
