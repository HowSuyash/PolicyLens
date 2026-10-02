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


def load_gold():
    return [json.loads(l) for l in GOLD.read_text(encoding="utf-8").splitlines() if l.strip()]


def eval_retrieval(gold, mode):
    answerable = [g for g in gold if g.get("answerable", True)]
    unanswerable = [g for g in gold if not g.get("answerable", True)]
    hit1 = hit5 = mrr = 0.0
    t0 = time.perf_counter()
    for g in answerable:
        chunks = retrieve(g["question"], top_n=5, mode=mode)
        ranks = [i for i, c in enumerate(chunks, 1) if g["expected_section"].lower() in c["section"].lower()]
        if ranks:
            hit1 += ranks[0] == 1
            hit5 += 1
            mrr += 1 / ranks[0]
    row = {"mode": mode, "hit@1": hit1 / len(answerable), "hit@5": hit5 / len(answerable),
           "MRR": mrr / len(answerable)}
    row["ms/query"] = (time.perf_counter() - t0) * 1000 / len(answerable)
    if mode == "hybrid+rerank" and unanswerable:
        # Could a score threshold alone act as the guardrail? Report both error types.
        low = lambda g: (r := retrieve(g["question"], top_n=1, mode=mode)) == [] or r[0]["score"] < config.MIN_RELEVANCE
        row["unanswerable flagged"] = sum(map(low, unanswerable)) / len(unanswerable)
        row["answerable wrongly flagged"] = sum(map(low, answerable)) / len(answerable)
    return row


def eval_end_to_end(gold):
    from app.rag import answer_stream
    correct = cited = refused_ok = 0
    answerable = [g for g in gold if g.get("answerable", True)]
    unanswerable = [g for g in gold if not g.get("answerable", True)]
    details = []
    for g in gold:
        done = next(e for e in answer_stream(g["question"]) if e["type"] in ("done", "error"))
        if done["type"] == "error":
            raise SystemExit(done["message"])
        ans = done["answer"]
        if g.get("answerable", True):
            ok = all(k.lower() in ans.lower() for k in g["must_contain"])
            correct += ok
            cited += bool(done["cited"])
        else:
            ok = done["refused"]
            refused_ok += ok
        details.append({"question": g["question"], "answer": ans, "ok": ok, "cited": done["cited"]})
        print(("PASS " if ok else "FAIL ") + g["question"])
    return {"answer acc.": correct / len(answerable), "citation rate": cited / len(answerable),
            "refusal acc.": refused_ok / max(1, len(unanswerable))}, details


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
    args = ap.parse_args()
    gold = load_gold()

    print("\n## Retrieval ablation\n")
    rows = [eval_retrieval(gold, m) for m in MODES]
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
