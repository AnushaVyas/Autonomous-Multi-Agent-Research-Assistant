import asyncio
import json
from types import SimpleNamespace

from app.graph import build_graph, initial_state
from app.llm import FakeLLM
from tests.conftest import FakeSearch, make_deps

QUERY = "How does retrieval-augmented generation reduce hallucination?"


async def test_full_pipeline_produces_cited_answer(graph, deps):
    result = await graph.ainvoke(initial_state(QUERY))

    assert not result["cache_hit"]
    assert len(result["sub_questions"]) == 2
    assert len(result["findings"]) == 2
    # every researcher called both tools (autonomous function calling)
    tools_used = {c["tool"] for f in result["findings"] for c in f["tool_calls"]}
    assert tools_used == {"web_search", "knowledge_base_search"}
    # citation ids are unique per sub-question and the answer cites them
    ids = [s["id"] for f in result["findings"] for s in f["sources"]]
    assert len(ids) == len(set(ids)) == 8
    assert "[1.1]" in result["answer"]
    assert result["sources"] and all(s["id"] in result["answer"] for s in result["sources"])


async def test_researchers_run_in_parallel():
    kb, web = FakeSearch("knowledge_base", delay=0.3), FakeSearch("web", delay=0.3)
    deps = make_deps(kb=kb, web=web, cache=False)
    graph = build_graph(deps)

    t0 = asyncio.get_running_loop().time()
    await graph.ainvoke(initial_state(QUERY))
    elapsed = asyncio.get_running_loop().time() - t0

    # 2 researchers x 2 tools at 0.3s each: sequential would be >= 1.2s
    assert kb.peak == 2 and web.peak == 2
    assert elapsed < 0.9


async def test_semantic_cache_short_circuits_pipeline(graph, deps):
    await graph.ainvoke(initial_state(QUERY))
    await asyncio.sleep(0.05)  # cache write is fire-and-forget
    calls_after_first = len(deps.llm.calls)

    second = await graph.ainvoke(initial_state(QUERY))
    assert second["cache_hit"]
    assert second["answer"]
    assert len(deps.llm.calls) == calls_after_first  # no LLM calls on a hit


async def test_stream_emits_events_in_order(graph):
    events = []
    async for mode, chunk in graph.astream(initial_state(QUERY), stream_mode=["custom", "values"]):
        if mode == "custom":
            events.append(chunk["type"])
    assert events[0] == "status"
    assert events.index("plan") < events.index("tool_call") < events.index("token")
    assert events.count("agent_done") == 2
    assert events[-1] == "sources"


async def test_tool_errors_are_returned_to_model_not_raised():
    kb = FakeSearch("knowledge_base", fail=True)
    deps = make_deps(kb=kb, cache=False)
    result = await build_graph(deps).ainvoke(initial_state(QUERY))

    assert result["answer"]
    tool_results = [
        block
        for call in deps.llm.calls
        for m in call.get("messages", [])
        if isinstance(m["content"], list)
        for block in m["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    assert any(b.get("is_error") and "unavailable" in b["content"] for b in tool_results)


class AlwaysToolLLM(FakeLLM):
    """A model that never stops calling tools - the loop must cap it."""

    async def create(self, **params):
        if params.get("tools") and (params.get("tool_choice") or {}).get("type") != "none":
            self.calls.append(params)
            return SimpleNamespace(
                stop_reason="tool_use",
                content=[SimpleNamespace(type="tool_use", id=f"t{len(self.calls)}", name="knowledge_base_search", input={"query": "x"})],
            )
        return await super().create(**params)


async def test_tool_loop_is_bounded():
    llm = AlwaysToolLLM(latency=0)
    deps = make_deps(llm=llm, cache=False, max_tool_turns=2)
    result = await build_graph(deps).ainvoke(initial_state(QUERY))
    for f in result["findings"]:
        assert len(f["tool_calls"]) == 2
    forced = [c for c in llm.calls if (c.get("tool_choice") or {}).get("type") == "none"]
    assert len(forced) == 2  # one final no-tools turn per researcher


class InsufficientOnceLLM(FakeLLM):
    def __init__(self):
        super().__init__(latency=0)
        self.reviews = 0

    async def create(self, **params):
        fmt = (params.get("output_config") or {}).get("format")
        if fmt and "sufficient" in fmt["schema"]["properties"]:
            self.reviews += 1
            self.calls.append(params)
            data = {"sufficient": False, "follow_up_questions": ["What are the failure modes of RAG?"]}
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(data))])
        return await super().create(**params)


async def test_reviewer_triggers_follow_up_round():
    llm = InsufficientOnceLLM()
    deps = make_deps(llm=llm, cache=False, max_research_rounds=2)
    result = await build_graph(deps).ainvoke(initial_state(QUERY))

    assert llm.reviews == 1  # round cap stops a second review
    assert len(result["findings"]) == 3
    assert result["sub_questions"][-1]["index"] == 3
    assert {f["index"] for f in result["findings"]} == {1, 2, 3}


async def test_works_without_any_search_tools():
    kb, web = FakeSearch("knowledge_base"), FakeSearch("web")
    kb.available = web.available = False
    deps = make_deps(kb=kb, web=web, cache=False)
    result = await build_graph(deps).ainvoke(initial_state(QUERY))
    assert result["answer"]
    assert kb.calls == [] and web.calls == []
