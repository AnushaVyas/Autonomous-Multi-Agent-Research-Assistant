"""The four agents: planner, researcher (tool-using), reviewer, synthesizer."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Callable

from app.config import Settings
from app.llm import LLM, text_of
from app.tools import SourceRegistry, ToolBox

Emit = Callable[[dict], None]

# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

PLANNER_SYSTEM = """You are the planning agent of an autonomous research assistant.
Break the user's research query into focused, independent sub-questions that separate research
agents will investigate in parallel. Use between 1 and {max_sub} sub-questions: a simple factual
query needs one; a comparative or multi-faceted query needs more. Avoid overlapping sub-questions.

For each sub-question pick the most suitable source:
- "web": current events, recent releases, prices, anything time-sensitive
- "knowledge_base": established research, methods and concepts covered by the indexed corpus
- "both": when either could help

Sources available right now: {available}."""

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "sub_questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "source": {"type": "string", "enum": ["web", "knowledge_base", "both"]},
                },
                "required": ["question", "source"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["reasoning", "sub_questions"],
    "additionalProperties": False,
}


async def plan(llm: LLM, settings: Settings, query: str, available: list[str]) -> dict:
    message = await llm.create(
        model=settings.planner_model,
        max_tokens=8000,
        system=PLANNER_SYSTEM.format(
            max_sub=settings.max_subquestions, available=", ".join(available) or "none"
        ),
        messages=[{"role": "user", "content": f"Research query: {query}"}],
        output_config={
            "effort": settings.planner_effort,
            "format": {"type": "json_schema", "schema": PLAN_SCHEMA},
        },
    )
    data = json.loads(text_of(message))
    subs = [s for s in data.get("sub_questions", []) if s.get("question", "").strip()]
    if not subs:
        subs = [{"question": query, "source": "both"}]
    return {"reasoning": data.get("reasoning", ""), "sub_questions": subs[: settings.max_subquestions]}


# ---------------------------------------------------------------------------
# Researcher - autonomous multi-step tool use
# ---------------------------------------------------------------------------

RESEARCHER_SYSTEM = """You are a research agent investigating one sub-question of a larger research query.

Use the tools to gather evidence. When several searches are independent, issue them together in
one turn so they run in parallel. Search again with a refined query only if the results are
insufficient - you have at most {max_turns} rounds of tool calls.

Then write concise findings (bullet points, roughly 80-200 words) that answer the sub-question.
Cite every claim with the id of the supporting result in square brackets, e.g. [2.1]. Only cite
ids that appear in tool results. If the evidence is thin or conflicting, say so explicitly."""

NO_TOOLS_NOTE = (
    "\n\nNo search tools are configured. Answer from your own knowledge, keep it brief, "
    "and state clearly that no sources were retrieved."
)


async def research(
    llm: LLM,
    settings: Settings,
    toolbox: ToolBox,
    *,
    query: str,
    sub_question: dict,
    index: int,
    emit: Emit,
) -> dict:
    registry = SourceRegistry(prefix=index)
    tools = toolbox.definitions(sub_question.get("source", "both"))
    system = RESEARCHER_SYSTEM.format(max_turns=settings.max_tool_turns) + ("" if tools else NO_TOOLS_NOTE)
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                f"{sub_question['question']}\n\n"
                f"Overall research query: {query}\n"
                f"Planner's suggested source: {sub_question.get('source', 'both')}"
            ),
        }
    ]
    tool_calls: list[dict] = []
    message = None

    for turn in range(settings.max_tool_turns + 1):
        params: dict[str, Any] = dict(
            model=settings.researcher_model,
            max_tokens=8000,
            system=system,
            messages=messages,
            output_config={"effort": settings.researcher_effort},
        )
        if tools:
            params["tools"] = tools
            if turn == settings.max_tool_turns:  # out of tool rounds: force a written answer
                params["tool_choice"] = {"type": "none"}
        message = await llm.create(**params)

        tool_uses = [b for b in message.content if b.type == "tool_use"]
        if message.stop_reason != "tool_use" or not tool_uses:
            break

        for b in tool_uses:
            call = {"index": index, "tool": b.name, "query": (b.input or {}).get("query", "")}
            tool_calls.append(call)
            emit({"type": "tool_call", **call})

        # Execute this turn's tool calls concurrently; return all results in ONE user message.
        outputs = await asyncio.gather(*(toolbox.execute(b.name, b.input, registry) for b in tool_uses))
        results = []
        for b, (content, is_error) in zip(tool_uses, outputs):
            result = {"type": "tool_result", "tool_use_id": b.id, "content": content}
            if is_error:
                result["is_error"] = True
            results.append(result)
        emit({"type": "tool_result", "index": index, "sources_so_far": len(registry.sources)})

        # Append the assistant turn unchanged (thinking blocks must round-trip untouched).
        messages.append({"role": "assistant", "content": message.content})
        messages.append({"role": "user", "content": results})

    return {
        "index": index,
        "question": sub_question["question"],
        "summary": text_of(message) if message else "",
        "sources": registry.sources,
        "tool_calls": tool_calls,
    }


# ---------------------------------------------------------------------------
# Reviewer - decides whether another research round is needed
# ---------------------------------------------------------------------------

REVIEWER_SYSTEM = """You are the review agent of a research assistant. Given a research query and the
findings gathered so far, decide whether they are sufficient to write a well-supported answer.
If not, propose at most {max_sub} new, specific follow-up questions that fill the gaps (do not
repeat questions already researched)."""

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "sufficient": {"type": "boolean"},
        "follow_up_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["sufficient", "follow_up_questions"],
    "additionalProperties": False,
}


async def review(llm: LLM, settings: Settings, query: str, findings: list[dict]) -> dict:
    message = await llm.create(
        model=settings.planner_model,
        max_tokens=8000,
        system=REVIEWER_SYSTEM.format(max_sub=max(1, settings.max_subquestions // 2)),
        messages=[{"role": "user", "content": f"Research query: {query}\n\n{format_findings(findings)}"}],
        output_config={
            "effort": settings.planner_effort,
            "format": {"type": "json_schema", "schema": REVIEW_SCHEMA},
        },
    )
    data = json.loads(text_of(message))
    return {
        "sufficient": bool(data.get("sufficient", True)),
        "follow_up_questions": [q for q in data.get("follow_up_questions", []) if q.strip()],
    }


# ---------------------------------------------------------------------------
# Synthesizer - streamed final answer
# ---------------------------------------------------------------------------

SYNTH_SYSTEM = """You are the synthesis agent of a research assistant. Write the final answer to the
research query using only the findings produced by the research agents.

- Open with a direct 1-3 sentence answer, then supporting detail in Markdown (short headings / bullets).
- Cite claims inline with source ids in square brackets, e.g. [1.2]. Only use ids listed in the findings.
- Point out conflicting evidence and remaining gaps.
- Aim for 200-450 words.
Latency-sensitive; begin your visible answer immediately."""


def format_findings(findings: list[dict]) -> str:
    parts = []
    for f in sorted(findings, key=lambda f: f["index"]):
        parts.append(f"### Sub-question {f['index']}: {f['question']}\n{f['summary'] or '(no findings)'}")
        for s in f["sources"]:
            parts.append(f"[{s['id']}] {s['title']} - {s['url'] or s['type']}")
    return "Findings:\n\n" + "\n\n".join(parts)


async def synthesize(llm: LLM, settings: Settings, query: str, findings: list[dict]) -> AsyncIterator[str]:
    async for text in llm.stream_text(
        model=settings.synthesizer_model,
        max_tokens=16000,
        system=SYNTH_SYSTEM,
        messages=[{"role": "user", "content": f"Research query: {query}\n\n{format_findings(findings)}"}],
        output_config={"effort": settings.synthesizer_effort},
    ):
        yield text
