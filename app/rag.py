"""The RAG pipeline: rewrite -> retrieve -> guardrail -> grounded generation -> citation check."""
from __future__ import annotations

import json
import re
import time
from typing import Iterator

from . import config, llm
from .retrieve import rerank, rerank_query, search_candidates
from .store import tokenize

REFUSAL = "This isn't covered in the available policy documents."

SYSTEM_PROMPT = f"""You are a precise assistant that answers questions about organisational policy documents.

Rules:
1. Answer ONLY using the numbered SOURCES provided. Never use outside knowledge.
2. After every sentence that states a fact, cite its source number in square brackets, e.g. [1] or [2][3].
3. Quote exact wording for numbers, limits, amounts, dates, durations and eligibility conditions.
4. If the sources do not contain the answer, reply exactly: "{REFUSAL}" (always in English, whatever the question's language)
5. If the sources only partially answer, answer what you can and say what is not covered.
5a. Always include the conditions, exceptions, approvals and limits that apply. Never answer just "yes" or "no":
    give the reason from the policy (e.g. a probation period, or "not permitted, except with written approval, up to 30 days").
6. Be concise. Use bullet points for lists of conditions or steps.
7. Do not write phrases like "According to SOURCE [1]"; state the fact directly and put the citation after it."""

UNDERSTAND_PROMPT = """You prepare a user's question for searching an organisation's policy documents, which are written in English.
The user may write in English, Hindi, or Hinglish (Hindi in Roman script mixed with English).

Conversation so far (may be empty):
{history}

Latest question: {question}

Return a JSON object with exactly these keys:
"question": the latest question as ONE standalone question in English. Translate it if needed and resolve references
            to the conversation ("that", "what about X"). Keep numbers and names unchanged.
"keywords": 3 to 5 short English phrases that a formal policy document would use for this topic: synonyms and official
            terms (for example "pen drive" -> "USB drive", "removable storage"; "WFH" -> "work from home", "remote work")."""

LANGUAGE_INSTRUCTION = {
    "english": "Answer in English.",
    "hinglish": "Hinglish (Hindi written in Roman script mixed with English, like the user)",
    "hindi": "Hindi (Devanagari script, with numbers written as 0-9)",
}

# A 3B model reasons poorly *in* Hindi/Hinglish (it inverted a probation rule in testing), so it first states
# the rule in English, then answers in the user's language. The English line is also directly checkable
# against the PDF.
BILINGUAL_FORMAT = """Reply in exactly this format:
**Policy:** the rule(s) that answer the question, in English, close to the source wording, with citations.
**{label}:** the answer to the user's question in {language}, with the same citations. Keep numbers, amounts and policy terms exactly as in the sources.
If the sources do not answer the question, reply only: "{refusal}\""""

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Common romanised Hindi words; two or more in a question means Hinglish.
_HINGLISH = set("""kya kyu kyun kitna kitne kitni kaise kab kaun kahan kisko kise kisne hai hain hoga hogi ho hota hoti
mujhe mera meri mere hum humko tum aap apna apni ka ki ke ko se me mein par pe nahi nhi haan agar toh to bhi aur ya
milta milti milega milegi mil sakta sakti sakte chahiye karna krna kar kr karu karun kru batao bata bolo din mahine
saal paisa wala wali wale liye lie""".split())


def detect_language(text: str) -> str:
    if re.search(r"[ऀ-ॿ]", text):
        return "hindi"
    words = re.findall(r"[a-z]+", text.lower())
    hits = sum(w in _HINGLISH for w in words)
    return "hinglish" if hits >= 2 or (hits == 1 and len(words) <= 3) else "english"


def understand(question: str, history: list[dict]) -> dict:
    """Detect language, translate to an English standalone question, and add policy vocabulary.

    One small JSON-mode LLM call. With QUERY_UNDERSTANDING off, English first questions skip it.
    """
    language = detect_language(question)
    if not config.QUERY_UNDERSTANDING and language == "english" and not history:
        return {"question": question, "keywords": [], "language": language}
    convo = "\n".join(f"{m['role']}: {m['content'][:400]}" for m in history[-4:]) or "(none)"
    raw = llm.chat([{"role": "user", "content": UNDERSTAND_PROMPT.format(history=convo, question=question)}],
                   temperature=0, fmt="json", max_tokens=150)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {}
    q = data.get("question")
    standalone = q.strip() if isinstance(q, str) and q.strip() else question
    keywords = [k.strip() for k in data.get("keywords", []) if isinstance(k, str) and k.strip()][:5]
    return {"question": standalone, "keywords": keywords, "language": language}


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


def attribute(answer: str, chunks: list[dict], min_overlap: float = 0.6) -> int | None:
    """Source number whose text contains most of the answer's (English) content words, if it's a clear match."""
    words = set(tokenize(answer))
    if len(words) < 4:
        return None
    best, best_k = 0.0, None
    for k, c in enumerate(chunks, 1):
        overlap = len(words & set(tokenize(c["text"]))) / len(words)
        if overlap > best:
            best, best_k = overlap, k
    return best_k if best >= min_overlap else None


def user_turn(context: str, question: str, standalone: str, language: str) -> str:
    if language == "english":
        return f"SOURCES:\n\n{context}\n\nQUESTION: {question}\n\n{LANGUAGE_INSTRUCTION['english']}"
    label = "उत्तर" if language == "hindi" else "Jawab"
    return (f"SOURCES:\n\n{context}\n\nQUESTION: {standalone}\n(The user asked in {language}: {question})\n\n"
            + BILINGUAL_FORMAT.format(label=label, language=LANGUAGE_INSTRUCTION[language], refusal=REFUSAL))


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
        u = understand(question, history)
    except Exception as e:
        yield {"type": "error", "message": f"LLM unavailable: {e}"}
        return
    standalone, keywords, language = u["question"], u["keywords"], u["language"]
    trace.update(rewrite_ms=round((time.perf_counter() - t0) * 1000), language=language, keywords=keywords)

    yield {"type": "stage", "stage": "search"}
    candidates = search_candidates(standalone, doc_ids=doc_ids, trace=trace, expansions=keywords)
    yield {"type": "stage", "stage": "rerank", "candidates": len(candidates)}
    chunks = select_context(rerank(rerank_query(standalone, keywords), candidates, trace))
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
                     "content": user_turn(build_context(chunks), question, standalone, language)})

    yield {"type": "stage", "stage": "write"}
    full = ""
    t1 = time.perf_counter()
    try:
        for piece in llm.chat_stream(messages):
            # Hindi answers sometimes use Devanagari digits (१२); policies use 0-9, so normalise.
            piece = piece.translate(DEVANAGARI_DIGITS)
            full += piece
            yield {"type": "token", "text": piece}
    except Exception as e:
        yield {"type": "error", "message": f"LLM error: {e}"}
        return

    # Citation verification: only citations that point at real retrieved sources count.
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", full) if 1 <= int(n) <= len(chunks)})
    refused = REFUSAL.lower()[:30] in full.lower()
    if refused and cited:
        # A cited answer that also tacks on the refusal line is a partial answer, not a refusal.
        full = re.sub(re.escape(REFUSAL), "", full, flags=re.I).strip()
        refused = False
    auto_cited = False
    if not cited and not refused and (k := attribute(full, chunks)):
        # The model forgot to cite, but the answer demonstrably comes from source k: cite it, and say so.
        full = full.rstrip() + f" [{k}]"
        cited, auto_cited = [k], True
    yield {"type": "done", "answer": full, "cited": [] if refused else cited, "auto_cited": auto_cited,
           "grounded": refused or bool(cited), "refused": refused,
           "generate_ms": round((time.perf_counter() - t1) * 1000)}
