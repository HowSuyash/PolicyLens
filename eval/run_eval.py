"""Evaluate retrieval (and optionally end-to-end answers) against eval/gold.jsonl.

    python -m eval.run_eval                 # retrieval ablation, no LLM needed
    python -m eval.run_eval --with-llm      # also score full answers (needs Ollama)

Retrieval metrics (answerable questions):
  hit@1 / hit@5  - expected section appears in the top 1 / top 5 chunks
  MRR            - mean reciprocal rank of the first correct chunk
Score-threshold check (rerank mode only), i.e. top score < MIN_RELEVANCE:
  unanswerable flagged       - out-of-scope questions caught by the threshold (want high)
  answerable wrongly flagged - in-scope questions the threshold would reject (want low)
  A high second number is why the threshold only flags "low confidence" and the
  LLM makes the final refusal decision.
End-to-end (--with-llm):
  answer acc.    - answer contains all `must_contain` keywords
  citation rate  - answers that include at least one valid [n] citation
  refusal acc.   - unanswerable questions the pipeline refused
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from app import config
from app.retrieve import retrieve

GOLD = Path(__file__).with_name("gold.jsonl")
MODES = ["vector", "bm25", "hybrid", "hybrid+rerank"]
DOC_IDS: list[str] | None = None  # set from --doc


def load_gold():
    return [json.loads(l) for l in GOLD.read_text(encoding="utf-8").splitlines() if l.strip()]


def is_english(g):
    from app.rag import detect_language
    return detect_language(g["question"]) == "english"


def eval_retrieval(gold, mode, understood=None):
    """`mode` is a retriever, or "hybrid+rerank+understand" (LLM query understanding first; needs `understood`)."""
    answerable = [g for g in gold if g.get("answerable", True)]
    unanswerable = [g for g in gold if not g.get("answerable", True)]
    base = mode.removesuffix("+understand")

    def run(g, top_n):
        if mode.endswith("+understand"):
            u = understood[g["question"]]
            return retrieve(u["question"], top_n=top_n, mode=base, expansions=u["keywords"], doc_ids=DOC_IDS)
        return retrieve(g["question"], top_n=top_n, mode=base, doc_ids=DOC_IDS)

    hit1 = hit5 = mrr = 0.0
    hit1_other = n_other = 0
    t0 = time.perf_counter()
    for g in answerable:
        chunks = run(g, 5)
        ranks = [i for i, c in enumerate(chunks, 1) if g["expected_section"].lower() in c["section"].lower()]
        first = bool(ranks) and ranks[0] == 1
        if ranks:
            hit1 += first
            hit5 += 1
            mrr += 1 / ranks[0]
        if not is_english(g):
            n_other += 1
            hit1_other += first
    row = {"mode": mode, "hit@1": hit1 / len(answerable), "hit@5": hit5 / len(answerable),
           "MRR": mrr / len(answerable)}
    if n_other:
        row["hit@1 Hindi/Hinglish"] = hit1_other / n_other
    row["ms/query"] = (time.perf_counter() - t0) * 1000 / len(answerable)
    if base == "hybrid+rerank" and unanswerable:
        # Could a score threshold alone act as the guardrail? Report both error types.
        low = lambda g: (r := run(g, 1)) == [] or r[0]["score"] < config.MIN_RELEVANCE
        row["unanswerable flagged"] = sum(map(low, unanswerable)) / len(unanswerable)
        row["answerable wrongly flagged"] = sum(map(low, answerable)) / len(answerable)
    return row


def eval_end_to_end(gold):
    from app.rag import answer_stream
    correct = cited = refused_ok = 0
    correct_other = n_other = 0
    answerable = [g for g in gold if g.get("answerable", True)]
    unanswerable = [g for g in gold if not g.get("answerable", True)]
    details = []
    seconds = []
    for g in gold:
        t0 = time.perf_counter()
        done = next(e for e in answer_stream(g["question"], doc_ids=DOC_IDS) if e["type"] in ("done", "error"))
        seconds.append(time.perf_counter() - t0)
        if done["type"] == "error":
            raise SystemExit(done["message"])
        ans = done["answer"]
        if g.get("answerable", True):
            ok = all(k.lower() in ans.lower() for k in g["must_contain"])
            correct += ok
            cited += bool(done["cited"])
            if not is_english(g):
                n_other += 1
                correct_other += ok
        else:
            ok = done["refused"]
            refused_ok += ok
        details.append({"question": g["question"], "answer": ans, "ok": ok, "cited": done["cited"]})
        print(("PASS " if ok else "FAIL ") + g["question"], flush=True)
    summary = {"answer acc.": correct / len(answerable), "citation rate": cited / len(answerable),
               "refusal acc.": refused_ok / max(1, len(unanswerable))}
    if n_other:
        summary["answer acc. Hindi/Hinglish"] = correct_other / n_other
    summary["s/answer"] = sum(seconds) / len(seconds)
    return summary, details


def fmt(v):
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def print_table(rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(fmt(r.get(c, "-")) for c in cols) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-llm", action="store_true")
    ap.add_argument("--doc", default="handbook", help="only search documents whose name contains this ('' = all); the gold set is written for the sample handbook")
    args = ap.parse_args()
    global DOC_IDS
    if args.doc:
        from app.store import get_store
        DOC_IDS = [d["doc_id"] for d in get_store().list_documents() if args.doc.lower() in d["name"].lower()] or None
        print(f"Evaluating against {len(DOC_IDS or [])} document(s) matching '{args.doc}'")
    gold = load_gold()

    print("\n## Retrieval ablation\n", flush=True)
    rows = [eval_retrieval(gold, m) for m in MODES]
    if args.with_llm:
        from app.rag import understand
        understood = {g["question"]: understand(g["question"], []) for g in gold}
        rows.append(eval_retrieval(gold, "hybrid+rerank+understand", understood))
    print_table(rows)
    results = {"retrieval": rows, "questions": len(gold),
               "unanswerable": sum(1 for g in gold if not g.get("answerable", True))}

    if args.with_llm:
        print(f"\n## End-to-end ({config.LLM_MODEL})\n")
        summary, details = eval_end_to_end(gold)
        print()
        print_table([summary])
        results["end_to_end"] = summary
        results["model"] = config.LLM_MODEL
        results["details"] = details

    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
