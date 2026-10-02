# PolicyLens: AI-Based QA for Policy Documents (RAG)

HCL training project **P_121**. Ask questions in plain English about policy PDFs and get answers that:

- **cite the exact clause.** Every claim links to `[n]`, and clicking it renders the PDF page with that clause **highlighted**.
- **refuse instead of hallucinating.** If nothing relevant is retrieved, the system says the topic isn't covered and never guesses.
- **run fully locally and free.** Embeddings, reranker and LLM (via Ollama) all run on your machine. No API keys, and no data leaves the laptop.
- **are measured.** An evaluation harness produces a retrieval ablation table and end-to-end accuracy numbers.

## The interface

- **Library:** drag-and-drop PDFs with live indexing steps. Tick or untick documents to control the search scope. Click a document to see its **detected section structure**.
- **Conversation:** streamed answers with inline citation chips (hover to preview the clause), a *Grounded / Not covered / Unverified* badge, a best-match relevance gauge, copy, and 👍/👎 feedback (logged to `data/feedback.jsonl`).
- **"How I found this":** every answer expands into a pipeline trace with real numbers: query rewrite, semantic vs. keyword hits, reranking, and generation, each with timings.
- **Evidence panel:** ranked source cards with query terms marked, plus a **page view** that renders the original PDF page with the exact clause highlighted and auto-scrolled into view.
- **Insights:** the evaluation results (answer accuracy, citation rate, refusal accuracy, retriever ablation charts) inside the app.
- Light/dark theme, keyboard shortcuts (`/` focus, `Alt+N` new chat, `Esc`), and a responsive mobile layout.

Front-end is plain HTML/CSS/JS in [static/](static/) with no build step. Models are pre-loaded when the server starts, so the first question is fast.

## Architecture

```
PDF ──► Parse (PyMuPDF)                        text, font sizes, bold, bboxes, tables → markdown
    ──► Structure-aware chunking               split by headings ("4.2 Eligibility"), keep section path,
                                               pages and paragraph bounding boxes as metadata
    ──► Index: Chroma (bge-small embeddings) + BM25 keyword index

Question ──► Query rewrite (uses chat history for follow-ups)
         ──► Hybrid retrieval: vector top-20 ∪ BM25 top-20 → Reciprocal Rank Fusion
         ──► Cross-encoder rerank (bge-reranker-base) → top-5 with 0–1 relevance
         ──► Guardrail layer 1: top relevance < MIN_RELEVANCE → flagged "low confidence"
         ──► Guardrail layer 2: local LLM (Ollama) with strict grounding prompt decides
             answer vs. "not covered", streamed
         ──► Citation verification: only [n] that map to retrieved sources count
         ──► UI: answer + grounded/unverified badge + sources + highlighted page
```

| Design choice | Why it matters for policy documents |
|---|---|
| Structure-aware chunks with section path header | Clauses stay intact; "Eligibility" under Maternity vs. Paternity stays distinguishable |
| BM25 + vectors | Policies use exact terms (grade codes, "Section 4.2", amounts) that embeddings miss |
| Cross-encoder reranker | Much more precise top-5, and gives a calibrated score for the refusal guardrail |
| Tables → markdown | Reimbursement or limit tables keep row/column meaning |
| Bounding boxes per chunk | Enables clause-level highlighting, so users can verify in one click |

## Setup (Windows / macOS / Linux)

1. **Python 3.10+**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Ollama** (local LLM): install the native app (`winget install Ollama.Ollama` or https://ollama.com), then:
   ```bash
   ollama pull llama3.2:3b         # ~2 GB, the evaluated default
   ```
   Use native Ollama rather than Docker on a laptop: the model loads in ~8 s instead of 30–70 s.
3. **Sample data + index** (optional, for a quick demo)
   ```bash
   python sample_data/make_sample_policy.py
   python -m app.cli sample_data/acme_employee_policy_handbook.pdf --show-chunks
   ```
4. **Run**
   ```bash
   uvicorn app.main:app --reload
   ```
   Open http://localhost:8000 and upload PDFs from the sidebar.

The first run downloads the embedding and reranker models (~500 MB) from Hugging Face.

## Evaluation

```bash
python -m eval.run_eval              # retrieval ablation: vector vs BM25 vs hybrid vs hybrid+rerank
python -m eval.run_eval --with-llm   # + answer accuracy, citation rate, refusal accuracy
```
Put these tables in your report.

**Finding worth reporting:** the reranker ranks the right clause first even for paraphrased questions ("pen drive" when the policy says "USB drive"), but its *absolute* score for those questions is as low as for truly out-of-scope ones. A score threshold alone would wrongly reject in-scope questions. That's why the threshold only flags low confidence and the grounded LLM makes the final refusal decision. The `answerable wrongly flagged` column shows this. Query expansion (having the LLM rephrase the question into policy vocabulary) or a stronger reranker (`BAAI/bge-reranker-v2-m3`) are good experiments to close the gap. For real documents, extend [eval/gold.jsonl](eval/gold.jsonl) with 50+ questions, including some that are *not* answerable.

## Configuration

Set these as environment variables (see [app/config.py](app/config.py)):

| Variable | Default | Notes |
|---|---|---|
| `LLM_MODEL` | `llama3.2:3b` | Any Ollama chat model |
| `LLM_KEEP_ALIVE` | `60m` | How long the model stays in RAM between questions |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | `BAAI/bge-m3` for multilingual policies |
| `MIN_RELEVANCE` | `0.25` | Below this, answers are flagged "low confidence" |
| `TOP_N` | `3` | Clauses passed to the LLM |
| `CHUNK_MAX_CHARS` | `1200` | Max chunk size within a section |

## Performance (CPU-only laptop: Ryzen 7 5850U, 16 GB, no GPU)

| Change | Time per answer |
|---|---|
| Initial: Ollama in Docker, model unloaded between questions, 5 clauses, 8k context | ~93 s |
| Keep model in RAM (`keep_alive`), 4k context, native Ollama, warm-up at server start | ~18 s total, first words in ~5–7 s (streamed) |

How many clauses to send was decided by evaluation, not guesswork:

| Clauses sent to the LLM | Answer accuracy | Citation rate |
|---|---|---|
| 1 (only near-top scores) | 94% | 100% |
| 5 | 100% | 94% |
| **3 (chosen)** | **100%** | **100%** |

With a single clause the 3B model answered tersely and dropped conditions ("not permitted" without "…except with HR + Legal approval, up to 30 days"). The prompt also requires stating conditions and exceptions, not a bare yes/no.

## Project layout

```
app/
  config.py    settings
  ingest.py    PDF parsing, heading detection, table extraction, chunking
  store.py     Chroma vector store, BM25 index, document registry
  retrieve.py  hybrid retrieval + RRF + reranking (with ablation modes)
  rag.py       query rewrite, guardrail, grounded prompt, citation check
  llm.py       Ollama client
  main.py      FastAPI endpoints (upload, chat stream, highlighted page render)
  cli.py       bulk indexing from the command line
static/index.html   single-page UI
eval/               gold Q&A set + evaluation script
sample_data/        sample policy PDF generator
```

## Next steps (ideas to extend)

- **OCR for scanned PDFs:** `page.get_textpage_ocr()` in PyMuPDF (needs Tesseract).
- **Policy version diff:** index v1 and v2, align sections by path, and have the LLM summarise changes.
- **Role-based access:** add an `access_role` metadata field and filter in `vector_search`/`bm25_search`.
- **Feedback loop:** add thumbs up/down in the UI, log to a file, and turn failures into new gold questions.
- **Docker Compose:** app + Ollama in one command.
