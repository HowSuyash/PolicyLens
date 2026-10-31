<picture>
  <source media="(prefers-color-scheme: dark)" srcset="static/img/logo-dark.svg">
  <img alt="PolicyLens" src="static/img/logo-light.svg" width="300">
</picture>

# PolicyLens: AI-Based QA for Policy Documents (RAG)

![PolicyLens answering a Hinglish question with the cited clause highlighted on the PDF page](docs/screenshots/answer-with-highlight.png)

HCL training project **P_121**. Ask questions about policy PDFs, in **English, Hindi or Hinglish**, and get answers that:

- **cite the exact clause.** Every claim links to `[n]`, and clicking it renders the PDF page with that clause **highlighted**.
- **refuse instead of hallucinating.** When the policies don't cover something, the system says so and doesn't guess.
- **flag contradictions between policies.** A conflict scanner finds clauses in different documents that set different limits, deadlines or approvers for the same thing.
- **run fully locally and free.** Embeddings, reranker and LLM (via Ollama) all run on your machine. No API keys, and no data leaves the laptop.
- **are measured.** Every design decision below is backed by an evaluation run, not guesswork.

## Results

On the sample handbook (27 gold questions: 22 answerable, of which 6 are Hindi/Hinglish, plus 5 deliberately unanswerable), with `llama3.2:3b` on a CPU-only laptop:

| Answer accuracy | Hindi/Hinglish accuracy | Refusal accuracy | Citation rate |
|---|---|---|---|
| **100%** | **100%** | **100%** | **100%** |

Retriever ablation (does each stage earn its place?):

| Retriever | hit@1 | hit@5 | MRR | hit@1 Hindi/Hinglish | valid questions wrongly flagged low-confidence |
|---|---|---|---|---|---|
| Vector only | 0.86 | 0.86 | 0.86 | 0.50 | - |
| BM25 only | 0.77 | 0.82 | 0.80 | 0.50 | - |
| Hybrid (RRF) | 0.86 | 0.86 | 0.86 | 0.50 | - |
| Hybrid + rerank | 0.91 | 0.95 | 0.93 | 0.67 | 45% |
| **Hybrid + rerank + query understanding** | **1.00** | **1.00** | **1.00** | **1.00** | **23%** |

The sample set is small and clean. Re-run on real policies with a larger gold set before drawing strong conclusions.

## The interface

- **Library:** drag-and-drop PDFs with live indexing steps. Toggle documents to control the search scope. Click a document to see its **detected section structure**.
- **Live pipeline:** while answering, *Understanding → Searching → Reranking → Writing* light up as each stage actually starts (real server events).
- **Answers:** streamed, with citation chips (hover to preview the clause), a *Grounded / Not covered / Unverified* badge, a relevance gauge, copy, and 👍/👎 feedback (logged to `data/feedback.jsonl`). Hindi/Hinglish answers show a language chip, the English translation used for search, and the policy keywords added.
- **"How I found this":** every answer expands into a trace with real numbers: translation and keywords, semantic vs. keyword hits, reranking, and generation, each with timings.
- **Evidence panel:** ranked source cards plus a **page view** that renders the original PDF page with the exact clause highlighted and auto-scrolled into view.
- **Conflicts:** scan the library for contradicting rules; each conflict shows both clauses side by side with a value-by-value table and "View on page".
- **Insights:** the evaluation results inside the app.
- **Command palette** (`Ctrl+K`), dark/light theme, keyboard shortcuts (`/` focus, `Alt+N` new chat, `Esc`), responsive mobile layout.

The design is deliberately quiet: neutral greys with white as the only accent, flat surfaces separated by 1px borders, and system fonts, so nothing is fetched from the internet. The one extra colour is the highlighter yellow, used only for evidence (it matches the highlight drawn on the PDF page). Green, amber and red are reserved for status.

| Home | Conflict scan |
|---|---|
| ![Home screen](docs/screenshots/home.png) | ![Conflict scan](docs/screenshots/conflicts.png) |
| **Evaluation inside the app** | **Light theme, with the "How I found this" trace** |
| ![Insights](docs/screenshots/insights.png) | ![Light theme](docs/screenshots/light-theme-trace.png) |

Front-end is plain HTML/CSS/JS in [static/](static/), no build step.

## Architecture

| Data Flow Diagram, Level 0 | System block diagram |
|---|---|
| ![Data Flow Diagram, Level 0](docs/diagrams/dfd_level0.png) | ![System block diagram](docs/diagrams/system_block.png) |

Pipeline in detail:

```
PDF ──► Parse (PyMuPDF)                     text, font sizes, bold, bboxes, tables → markdown
    ──► Structure-aware chunking            split by headings ("4.2 Eligibility"), keep section path,
                                            pages and paragraph bounding boxes as metadata
    ──► Index: Chroma (bge-small embeddings) + BM25 keyword index

Question ──► Query understanding (1 small JSON-mode LLM call)
               detect English / Hindi / Hinglish, translate to a standalone English question,
               resolve follow-ups, add policy vocabulary ("pen drive" → "USB drive")
         ──► Hybrid retrieval: vector(question) + vector(question + keywords) + BM25(question + keywords)
             → Reciprocal Rank Fusion
         ──► Cross-encoder rerank (bge-reranker-base) → top 3 with 0–1 relevance
         ──► Guardrail 1: best relevance < MIN_RELEVANCE → flagged "low confidence"
         ──► Guardrail 2: grounded prompt; the model answers only from sources or refuses
             Hindi/Hinglish: "Policy: <English rule> [n]" then "Jawab / उत्तर: <answer> [n]"
         ──► Citation verification: only [n] that map to retrieved sources count; if the model
             forgot to cite, the verifier attributes the answer by word overlap (≥60%) or leaves it unverified

Conflict scan ──► pair each clause with its most similar clause in another document (cosine ≥ 0.82)
              ──► LLM extracts what both clauses state; tables compared cell by cell and approvers
                  by rule, in code; differing numbers / cells / approvers = conflict,
                  differing wording only = "needs review"
```

| Design choice | Why it matters for policy documents |
|---|---|
| Structure-aware chunks with section path header | Clauses stay intact; "Eligibility" under Maternity vs. Paternity stays distinguishable |
| BM25 + vectors | Policies use exact terms (grade codes, "Section 4.2", amounts) that embeddings miss |
| Cross-encoder reranker | Much more precise ranking, and a score for the confidence flag |
| Query understanding | Hindi/Hinglish questions over English documents; everyday words mapped to policy terms |
| Tables → markdown | Reimbursement or limit tables keep row/column meaning, and can be diffed exactly |
| Bounding boxes per chunk | Clause-level highlighting, so users can verify in one click |

## Findings (good material for the report and viva)

1. **A relevance threshold can't be the refusal guardrail on its own.** The reranker ranks the right clause first even for paraphrases ("pen drive" vs "USB drive"), but its *absolute* score for them is as low as for out-of-scope questions: a cut-off wrongly rejected 45% of valid questions. So the score only flags low confidence, and the grounded model makes the final call (refusal accuracy 100%). Query understanding halved the wrong flags to 23%.
2. **How many clauses to send was decided by evaluation.** 1 clause: 94% accuracy, because the model dropped conditions ("not permitted" without "…except with HR + Legal approval"). 5 clauses: 100% accuracy but 94% citations and slower. **3 clauses: 100% / 100%.** The prompt also requires conditions and exceptions, never a bare yes/no.
3. **Small models reason worse in Hindi/Hinglish.** Asked directly in Hinglish, `llama3.2:3b` inverted a probation rule. Making it state the rule in English first (**Policy:**) and then answer in the user's language (**Jawab:**) fixed it, and the English line is checkable against the PDF. Hindi/Hinglish accuracy went from 83% to 100%. Devanagari digits (१२) are normalised to 12.
4. **Don't let a small model judge; let it extract.** Asked "do these clauses conflict?", the model missed 3 of 4 planted conflicts, once writing "different day limits… no conflict". Extracting values with the model and comparing them in code (tables cell by cell, approvers by rule) caught **4/4 with 0 false alarms** on the sample pair of documents.
5. **Speed on CPU is mostly about not reloading.** Keeping the model in RAM, native Ollama instead of Docker, a 4k context and server-start warm-up took an answer from ~93 s to ~24 s on average, with first words after a few seconds (streamed).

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
3. **Sample data + index** (optional, for a quick demo). This creates a handbook and a second guidelines document that deliberately contradicts it in four places.
   ```bash
   python sample_data/make_sample_policy.py
   python -m app.cli sample_data/acme_employee_policy_handbook.pdf sample_data/acme_travel_and_remote_work_guidelines_2026.pdf
   ```
4. **Run**
   ```bash
   uvicorn app.main:app
   ```
   Wait for `PolicyLens: LLM loaded.` in the log, then open http://localhost:8000.

The first run downloads the embedding and reranker models (~500 MB) from Hugging Face.

## Evaluation

```bash
python -m eval.run_eval              # retrieval ablation, no LLM needed
python -m eval.run_eval --with-llm   # + query-understanding ablation, end-to-end accuracy (~15 min on CPU)
python -m eval.run_eval --doc ""     # search all indexed documents instead of only the handbook
```
The gold set ([eval/gold.jsonl](eval/gold.jsonl)) is written for the sample handbook, so by default the evaluation only searches documents whose name contains "handbook". For real policies, write 50+ questions, including unanswerable ones and some in Hindi/Hinglish.

## Configuration

Environment variables (see [app/config.py](app/config.py)):

| Variable | Default | Notes |
|---|---|---|
| `LLM_MODEL` | `llama3.2:3b` | Any Ollama chat model; bigger ones are slower but answer better |
| `LLM_KEEP_ALIVE` | `60m` | How long the model stays in RAM between questions |
| `QUERY_UNDERSTANDING` | `1` | `0` skips the understanding call for plain-English first questions (faster, less accurate) |
| `TOP_N` | `3` | Clauses passed to the LLM |
| `MIN_RELEVANCE` | `0.25` | Below this, answers are flagged "low confidence" |
| `CONFLICT_MIN_SIMILARITY` | `0.82` | Similarity needed to pair two clauses for the conflict scan |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | `BAAI/bge-m3` for multilingual documents |
| `CHUNK_MAX_CHARS` | `1200` | Max chunk size within a section |

## Project layout

```
app/
  config.py     settings
  ingest.py     PDF parsing, heading detection, table extraction, chunking
  store.py      Chroma vector store, BM25 index, document registry
  retrieve.py   hybrid retrieval + RRF + reranking (with ablation modes)
  rag.py        query understanding, guardrails, grounded/bilingual prompt, citation verification
  conflicts.py  cross-document conflict scan
  llm.py        Ollama client
  main.py       FastAPI endpoints
  cli.py        bulk indexing from the command line
static/         single-page UI (HTML, CSS, JS); img/ holds the logo and favicon
eval/           gold Q&A set, evaluation script, latest results
sample_data/    sample policy PDF generator
docs/           project synopsis, diagrams (DFD level 0, system block) and screenshots
```

## Known limitations

- `llama3.2:3b` is small: the Hinglish/Hindi wording is sometimes awkward (the English **Policy:** line is the reliable part), and complex multi-clause reasoning is weaker than with larger models.
- CPU-only inference: ~20–30 s per answer, ~15–20 s per conflict pair.
- No OCR yet, so scanned PDFs are rejected. No login or role-based access.
- The conflict scan compares the most similar clause pairs only; a contradiction between two clauses that don't look alike won't be found.

## Next steps

- **OCR for scanned PDFs:** `page.get_textpage_ocr()` in PyMuPDF (needs Tesseract).
- **Policy version diff:** align sections of v1 and v2 by path and summarise what changed.
- **Role-based access:** an `access_role` metadata field, filtered in `vector_search` / `bm25_search`.
- **Voice input** (browser speech recognition) and **export answer + highlighted page as PDF**.
