"""The RAG pipeline: rewrite -> retrieve -> guardrail -> grounded generation -> citation check."""
from __future__ import annotations

import re
import time
from typing import Iterator

from . import config, llm
from .retrieve import rerank, search_candidates

REFUSAL = "This isn't covered in the available policy documents."

SYSTEM_PROMPT = f"""You are a precise assistant that answers questions about organisational policy documents.

Rules:
1. Answer ONLY using the numbered SOURCES provided. Never use outside knowledge.
2. After every sentence that states a fact, cite its source number in square brackets, e.g. [1] or [2][3].
3. Quote exact wording for numbers, limits, amounts, dates, durations and eligibility conditions.
4. If the sources do not contain the answer, reply exactly: "{REFUSAL}"
5. If the sources only partially answer, answer what you can and say what is not covered.
5a. Always include the conditions, exceptions, approvals and limits that apply. Never answer just "yes" or "no":
    give the reason from the policy (e.g. a probation period, or "not permitted, except with written approval, up to 30 days").
6. Be concise. Use bullet points for lists of conditions or steps.
7. Do not write phrases like "According to SOURCE [1]"; state the fact directly and put the citation after it."""

REWRITE_PROMPT = """Rewrite the user's latest question as a single standalone question, using the conversation for context.
Resolve pronouns and references like "that", "it", "what about X". Output ONLY the rewritten question.

Conversation:
{history}

Latest question: {question}
Standalone question:"""


def rewrite_query(question: str, history: list[dict]) -> str:
    if not history:
        return question
    convo = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-6:])
    out = llm.chat([{"role": "user", "content": REWRITE_PROMPT.format(history=convo, question=question)}],
                   temperature=0).strip().strip('"')
    return out.splitlines()[0] if out else question


def select_context(ranked: list[dict]) -> list[dict]:
    """Top-N reranked chunks, minus those far less relevant than the best one.

    Relative (not absolute) so paraphrased questions, whose best score is low
    but still clearly the best, keep their evidence.
    """
    top = ranked[:config.TOP_N]
    if not top or top[0].get("score") is None:
        return top
    floor = top[0]["score"] * config.CONTEXT_REL_CUTOFF
    return [c for c in top if c["score"] >= floor]


def build_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        pages = f"p.{c['page_start']}" + (f"-{c['page_end']}" if c["page_end"] != c["page_start"] else "")
        parts.append(f"SOURCE [{i}] ({c['doc_name']} | {c['section']} | {pages})\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def public_source(i: int, c: dict) -> dict:
    return {
        "n": i, "chunk_id": c["id"], "doc_id": c["doc_id"], "doc_name": c["doc_name"],
        "section": c["section"], "page_start": c["page_start"], "page_end": c["page_end"],
        "score": c.get("score"), "text": c["text"].split("\n", 1)[-1][:900],
    }


def answer_stream(question: str, history: list[dict] | None = None,
                  doc_ids: list[str] | None = None) -> Iterator[dict]:
    """Yields events: {type: meta|token|done|error, ...}"""
    history = history or []
    trace: dict = {"model": config.LLM_MODEL, "rewritten": bool(history)}
    # `stage` events let the UI animate the pipeline as each step actually starts.
    yield {"type": "stage", "stage": "understand"}
    t0 = time.perf_counter()
    try:
        standalone = rewrite_query(question, history)
    except Exception as e:
        yield {"type": "error", "message": f"LLM unavailable: {e}"}
        return
    trace["rewrite_ms"] = round((time.perf_counter() - t0) * 1000)

    yield {"type": "stage", "stage": "search"}
    candidates = search_candidates(standalone, doc_ids=doc_ids, trace=trace)
    yield {"type": "stage", "stage": "rerank", "candidates": len(candidates)}
    chunks = select_context(rerank(standalone, candidates, trace))
    trace["kept"] = len(chunks)
    top = chunks[0]["score"] if chunks else 0.0
    # Two-layer guardrail. Reranker scores are poorly calibrated for paraphrases
    # ("pen drive" vs "USB drive") so a low score only flags low confidence; the
    # grounded prompt makes the final refuse/answer decision. See eval/run_eval.py.
    confident = top is not None and top >= config.MIN_RELEVANCE
    sources = [public_source(i, c) for i, c in enumerate(chunks, 1)]

    yield {"type": "meta", "standalone_question": standalone, "top_score": top,
           "confident": confident, "sources": sources, "trace": trace}

    if not chunks:
        yield {"type": "token", "text": REFUSAL}
        yield {"type": "done", "answer": REFUSAL, "cited": [], "grounded": True, "refused": True,
               "generate_ms": 0}
        return

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in history[-4:]:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user",
                     "content": f"SOURCES:\n\n{build_context(chunks)}\n\nQUESTION: {question}"})

    yield {"type": "stage", "stage": "write"}
    full = ""
    t1 = time.perf_counter()
    try:
        for piece in llm.chat_stream(messages):
            full += piece
            yield {"type": "token", "text": piece}
    except Exception as e:
        yield {"type": "error", "message": f"LLM error: {e}"}
        return

    # Citation verification: only citations that point at real retrieved sources count.
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", full) if 1 <= int(n) <= len(chunks)})
    refused = REFUSAL.lower()[:30] in full.lower()
    yield {"type": "done", "answer": full, "cited": [] if refused else cited,
           "grounded": refused or bool(cited), "refused": refused,
           "generate_ms": round((time.perf_counter() - t1) * 1000)}
