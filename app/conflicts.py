"""Policy conflict detection: find clauses in different documents that give contradictory rules.

1. Candidate pairs: for each clause, its most similar clause in *another* document (cosine
   similarity of the stored embeddings). Same-topic pairs are where contradictions live.
2. For each pair, the LLM extracts the values both clauses state (days, limits, deadlines,
   approvers); tables are compared cell by cell in code. Code, not the model, decides
   whether values differ.

With a single document, pairs come from different sections of that document instead.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Iterator

import numpy as np

from . import config, llm
from .store import get_store

RESULTS_PATH = config.DATA_DIR / "conflicts.json"
# bge-small cosine scores are compressed: true same-topic pairs scored 0.85-0.96 on the sample policies,
# unrelated ones ("Sick Leave" vs "Work From Home Days") 0.77-0.80. Each pair costs one LLM call (~10 s on CPU).
MIN_SIMILARITY = float(os.getenv("CONFLICT_MIN_SIMILARITY", "0.82"))
MAX_PAIRS = int(os.getenv("CONFLICT_MAX_PAIRS", "15"))

# The LLM only *extracts* what each clause says; code decides whether values differ. In testing, llama3.2:3b
# asked for a yes/no verdict missed 3 of 4 planted conflicts, even writing "different day limits ... no conflict".
EXTRACT_PROMPT = """Compare two clauses from an organisation's policy documents.

CLAUSE A (from "{doc_a}", section "{sec_a}"):
{text_a}

CLAUSE B (from "{doc_b}", section "{sec_b}"):
{text_b}

List the specific rules that BOTH clauses state about the same thing: number of days, amounts or limits,
deadlines, whether something is allowed, and who must approve (list EVERY approver named, e.g. "HR and Legal").
For each one, copy the value each clause gives, briefly. Only include things BOTH clauses mention. At most 5 items.

Return a JSON object:
{{"topic": "2-5 word topic", "comparisons": [{{"aspect": "what is being compared", "a": "value in A", "b": "value in B"}}]}}"""

_UNKNOWN = re.compile(r"not (specified|mentioned|stated|given)|n/?a\b|^none$|unknown|^-$", re.I)
_FILLER = set("and or the a an of to from with by per for in on only both prior written approval approve approved "
              "required requires must be is are up at least may can within".split())


def _numbers(s: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*", s)}


def _differ(a: str, b: str) -> bool:
    na, nb = _numbers(a), _numbers(b)
    if na and nb:
        return na != nb
    wa = set(re.findall(r"[a-z]+", a.lower())) - _FILLER
    wb = set(re.findall(r"[a-z]+", b.lower())) - _FILLER
    return wa != wb


def _tables(text: str) -> dict[tuple[str, str], str]:
    """Markdown tables -> {(row label, column header): cell}."""
    cells: dict[tuple[str, str], str] = {}
    header = None
    for line in text.splitlines():
        if not re.match(r"^\s*\|.*\|\s*$", line):
            header = None
            continue
        if re.match(r"^\s*\|[\s|:-]+\|\s*$", line):
            continue
        row = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = row
            continue
        for col, val in zip(header[1:], row[1:]):
            cells[(row[0].lower(), col.lower())] = val
    return cells


_ROLES = {"HR": r"\bhr\b|human resources", "Legal": r"\blegal\b", "Finance": r"\bfinance\b",
          "Manager": r"\bmanager\b", "Compliance": r"\bcompliance\b", "Director": r"\bdirector\b",
          "CEO": r"\bceo\b", "IT": r"\bit (team|department)\b"}
_APPROVAL = re.compile(r"approv\w*\s+(?:from|by|of)\s+([^.;]+)", re.I)


def approvers(text: str) -> set[str]:
    """Roles named as approvers ("approval from both HR and Legal" -> {HR, Legal})."""
    found = set()
    for phrase in _APPROVAL.findall(text):
        found |= {role for role, pat in _ROLES.items() if re.search(pat, phrase, re.I)}
    return found


def approver_comparison(a_text: str, b_text: str) -> list[dict]:
    ra, rb = approvers(_body(a_text)), approvers(_body(b_text))
    if not ra or not rb:
        return []  # only one clause names an approver: added detail, not a contradiction
    fmt = lambda r: " and ".join(sorted(r))
    return [{"aspect": "Who must approve", "a": fmt(ra), "b": fmt(rb), "differ": ra != rb,
             "source": "rule", "kind": "approver"}]


def table_comparisons(a_text: str, b_text: str) -> list[dict]:
    """Deterministic: same row label + same column header in both tables."""
    ta, tb = _tables(a_text), _tables(b_text)
    out = []
    for key in ta.keys() & tb.keys():
        row, col = key
        out.append({"aspect": f"{col.title()} for {row.upper() if len(row) < 12 else row}", "a": ta[key], "b": tb[key],
                    "differ": _differ(ta[key], tb[key]), "source": "table", "kind": "table"})
    return sorted(out, key=lambda c: (not c["differ"], c["aspect"]))


def _body(text: str) -> str:
    return text.split("\n", 1)[-1][:900]


def candidate_pairs(max_pairs: int = MAX_PAIRS) -> list[tuple[str, str, float]]:
    data = get_store().col.get(include=["embeddings", "metadatas"])
    ids, metas = data["ids"], data["metadatas"]
    if len(ids) < 2:
        return []
    emb = np.asarray(data["embeddings"], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    sims = emb @ emb.T
    docs = [m["doc_id"] for m in metas]
    sections = [m["section"] for m in metas]
    multi_doc = len(set(docs)) > 1

    best: dict[tuple[str, str], float] = {}
    for i in range(len(ids)):
        if multi_doc:
            mask = np.array([d != docs[i] for d in docs])
        else:
            mask = np.array([s != sections[i] for s in sections])
        if not mask.any():
            continue
        row = np.where(mask, sims[i], -1.0)
        j = int(row.argmax())
        if row[j] >= MIN_SIMILARITY:
            key = tuple(sorted((ids[i], ids[j])))
            best[key] = max(best.get(key, 0.0), float(row[j]))
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:max_pairs]
    return [(a, b, s) for (a, b), s in ranked]


def _side(c: dict) -> dict:
    return {"chunk_id": c["id"], "doc_id": c["doc_id"], "doc_name": c["doc_name"], "section": c["section"],
            "page_start": c["page_start"], "page_end": c["page_end"], "text": _body(c["text"])}


def judge(a: dict, b: dict) -> dict:
    raw = llm.chat([{"role": "user", "content": EXTRACT_PROMPT.format(
        doc_a=a["doc_name"], sec_a=a["section"].split(" > ")[-1], text_a=_body(a["text"]),
        doc_b=b["doc_name"], sec_b=b["section"].split(" > ")[-1], text_b=_body(b["text"]))}],
        temperature=0, fmt="json", max_tokens=300)
    try:
        v = json.loads(raw)
    except json.JSONDecodeError:
        v = {}
    comparisons = table_comparisons(a["text"], b["text"]) + approver_comparison(a["text"], b["text"])
    seen = {(c["a"].lower(), c["b"].lower()) for c in comparisons}
    for c in v.get("comparisons", []) if isinstance(v.get("comparisons"), list) else []:
        if not isinstance(c, dict):
            continue
        va, vb = str(c.get("a", "")).strip(), str(c.get("b", "")).strip()
        if not va or not vb or _UNKNOWN.search(va) or _UNKNOWN.search(vb) or (va.lower(), vb.lower()) in seen:
            continue  # one side doesn't address it: adding detail is not a contradiction
        if re.search(r"approv", str(c.get("aspect", "")), re.I) and any(x["kind"] == "approver" for x in comparisons):
            continue  # approvers are compared by rule above
        seen.add((va.lower(), vb.lower()))
        numeric = bool(_numbers(va) and _numbers(vb))
        comparisons.append({"aspect": str(c.get("aspect", "")).strip()[:60], "a": va, "b": vb,
                            "differ": _differ(va, vb), "source": "model", "kind": "number" if numeric else "text"})
    diffs = [c for c in comparisons if c["differ"]]
    # Different numbers, table cells or approvers are hard contradictions; differently worded text may only
    # be a difference in scope, so it is flagged for human review instead.
    severity = ("conflict" if any(c["kind"] != "text" for c in diffs) else "review") if diffs else "ok"
    explanation = ("; ".join(f"{c['aspect']}: {c['a']} vs {c['b']}" for c in diffs) if diffs
                   else "Both clauses state the same values for everything they both cover.")
    return {
        "conflict": severity == "conflict",
        "severity": severity,
        "topic": str(v.get("topic") or "").strip()[:60],
        "comparisons": comparisons,
        "a_says": diffs[0]["a"] if diffs else "",
        "b_says": diffs[0]["b"] if diffs else "",
        "explanation": explanation,
    }


def scan() -> Iterator[dict]:
    """Yields events: start, checked (one per pair), done. Saves results for GET /api/conflicts."""
    t0 = time.perf_counter()
    store = get_store()
    pairs = candidate_pairs()
    yield {"type": "start", "pairs": len(pairs), "documents": len(store.list_documents())}
    results = []
    for k, (ida, idb, sim) in enumerate(pairs, 1):
        a, b = store.get_chunk(ida), store.get_chunk(idb)
        if not a or not b:
            continue
        yield {"type": "checking", "i": k, "a": a["section"].split(" > ")[-1], "b": b["section"].split(" > ")[-1]}
        verdict = judge(a, b)
        item = {"similarity": round(sim, 3), "a": _side(a), "b": _side(b), **verdict}
        results.append(item)
        yield {"type": "checked", "i": k, **item}
    summary = {
        "type": "done", "checked": len(results), "conflicts": sum(r["conflict"] for r in results),
        "reviews": sum(r["severity"] == "review" for r in results),
        "seconds": round(time.perf_counter() - t0, 1), "model": config.LLM_MODEL,
        "scanned_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    RESULTS_PATH.write_text(json.dumps({**summary, "results": results}, indent=2), encoding="utf-8")
    yield summary


def last_results() -> dict:
    if RESULTS_PATH.exists():
        return {"available": True, **json.loads(RESULTS_PATH.read_text(encoding="utf-8"))}
    return {"available": False}
