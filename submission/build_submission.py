"""Build the submission documents from one source of content.

    python submission/build_submission.py

Writes to submission/:
    Project_Report_<Name>.docx and .pdf      the project report (min. 8 pages required)
    Project_Synopsis_<Name>_<RollNo>.docx    the HCL synopsis template, filled in
Learner details come from submission/learner.json. Any "[FILL IN]" left there is
highlighted in yellow in the documents.

The numbers quoted here come from eval/results.json, dataset/cleaning_report.json
and the executed EDA notebook; re-run those first if anything changes.
"""
from __future__ import annotations

import html
import io
import json
import re
from pathlib import Path

import docx
import pymupdf as fitz
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
L = json.loads((HERE / "learner.json").read_text(encoding="utf-8"))
EVAL = json.loads((ROOT / "eval" / "results.json").read_text(encoding="utf-8"))
CLEAN = json.loads((ROOT / "dataset" / "cleaning_report.json").read_text(encoding="utf-8"))
FIG = "notebooks/figures/"
TEMPLATE = HERE / "templates" / "Project_Synopsis_Template.docx"

ACCENT = RGBColor(0x3D, 0x1A, 0x6E)
ACCENT2 = RGBColor(0x70, 0x30, 0xA0)


def pct(x):
    return f"{x * 100:.0f}%"


R = {r["mode"]: r for r in EVAL["retrieval"]}
E2E = EVAL["end_to_end"]
FULL = R["hybrid+rerank+understand"]

# =============================================================================
# Report content. Block types:
#   ("h1", text) ("h2", text) ("p", text) ("bullets", [..]) ("numbered", [..])
#   ("table", [header], [[row], ..]) ("img", path, width_cm, caption) ("code", text)
#   ("pagebreak",)   Inline **bold** is supported in text.
# =============================================================================

REPORT: list[tuple] = [
    ("h1", "Abstract"),
    ("p", "Organisations keep their rules, schemes and procedures in long PDF and Word documents that are slow to search and easy to misread. This project builds **PolicyLens**, a Retrieval-Augmented Generation (RAG) system that answers natural-language questions about such documents, in English, Hindi or Hinglish, and cites the exact clause behind every claim. Documents (PDF, Word, Markdown, HTML or plain text) are parsed with their section structure, split into clause-level chunks and indexed in a ChromaDB vector store and a BM25 keyword index. A question is understood and translated by a small LLM call, answered from the top three clauses found by hybrid search and a cross-encoder reranker, and checked so that every citation points to a retrieved clause. When the documents do not cover a question, the system refuses instead of guessing. A conflict scanner flags rules that contradict each other across documents. Everything runs locally on a CPU laptop with an open-source LLM (Llama 3.2 3B via Ollama), so no document leaves the machine."),
    ("p", f"The programme's dataset was extended from 500 to 5,000 rows following the supplied Dataset Generation Prompt, cleaned to {CLEAN['rows_out']:,} rows and analysed in an EDA notebook with ten visualisations. On a 27-question gold set the system reached **{pct(FULL['hit@1'])} retrieval hit@1**, **{pct(E2E['answer acc.'])} answer accuracy**, **{pct(E2E['citation rate'])} citation rate** and **{pct(E2E['refusal acc.'])} correct refusals**, at about {E2E['s/answer']:.0f} seconds per answer on a CPU."),

    ("h1", "1. Introduction"),
    ("h2", "1.1 Background"),
    ("p", "Large Language Models (LLMs) write fluent answers, but they answer from what they memorised during training. They do not know an organisation's own documents, and when they do not know something they can invent a convincing answer (hallucination). Retrieval-Augmented Generation addresses both problems: the system first retrieves the passages relevant to a question from a document collection, and the LLM then writes its answer only from those passages. Because the answer is tied to retrieved text, it can be cited and checked."),
    ("h2", "1.2 Problem statement"),
    ("p", "**Who:** employees, citizens and support staff who need answers from policy documents, government scheme guidelines and technical manuals. **What:** the answers are buried in long PDF and Word files. Keyword search (Ctrl+F) fails when the user's words differ from the document's (\"pen drive\" vs \"USB drive\"), and general chatbots invent answers and require uploading confidential documents to the cloud. **When/where:** every time someone checks an eligibility rule, a limit, a deadline or an approval step. **Why it matters:** a confident wrong answer about eligibility or approval is worse than no answer, and many users in India ask in Hindi or Hinglish while documents are in English. **How:** a local RAG system that retrieves the right clause, answers only from it with a citation, refuses when the documents are silent, and flags contradictions between documents."),
    ("h2", "1.3 Objectives"),
    ("numbered", [
        "Ingest enterprise documents (PDF and Word, plus Markdown, HTML and text) while preserving headings, numbered clauses, tables and page positions.",
        "Retrieve the right clause even when the wording differs, using hybrid semantic + keyword search with reranking.",
        "Generate answers grounded only in retrieved clauses, with a verifiable citation for every claim.",
        "Refuse clearly when the documents do not cover a question.",
        "Support questions in English, Hindi and Hinglish over English documents.",
        "Detect contradictions between documents.",
        "Clean, pre-process and analyse the programme dataset (EDA with at least 3 visualisations).",
        "Measure every design decision with an evaluation set, and run fully offline on a CPU laptop.",
    ]),
    ("h2", "1.4 Scope"),
    ("table", ["In scope", "Out of scope (current version)"], [
        ["Text-based PDF, Word (.docx), Markdown, HTML and TXT documents, including tables", "Scanned / image-only PDFs (no OCR yet); old binary .doc files"],
        ["Questions in English, Hindi and Hinglish", "Documents in languages other than English"],
        ["Single-user web interface on a local machine", "Login, role-based access and multi-user deployment"],
        ["Clause-level citations with highlighting on the page", "Editing or approving documents inside the tool"],
        ["Conflict scan across indexed documents; offline evaluation", "Legal or medical advice (see Ethical Considerations)"],
    ]),

    ("h1", "2. Literature Review and Existing Systems"),
    ("p", "**Retrieval-Augmented Generation.** Lewis et al. (2020) combined a dense retriever with a sequence-to-sequence generator and showed that conditioning generation on retrieved passages improves factual accuracy on knowledge-intensive tasks and makes answers traceable to sources. PolicyLens follows this retrieve-then-generate design."),
    ("p", "**Keyword retrieval (BM25).** BM25 (Robertson and Zaragoza, 2009) ranks passages by term frequency and inverse document frequency. It is strong on exact terms such as section numbers, grade codes and amounts, which embeddings often blur."),
    ("p", "**Dense retrieval.** Sentence embedding models map questions and passages into one vector space so that paraphrases land close together. This project uses BGE-small (Xiao et al., 2023) through Sentence-Transformers (Reimers and Gurevych, 2019), stored in ChromaDB."),
    ("p", "**Fusion and reranking.** Reciprocal Rank Fusion (Cormack et al., 2009) merges ranked lists without tuning score scales. Cross-encoder rerankers (Nogueira and Cho, 2019) read the question and passage together and are much more precise than bi-encoders; PolicyLens uses bge-reranker-base."),
    ("p", "**Hallucination.** Surveys of LLM hallucination (Ji et al., 2023) recommend grounding, citation and abstention. PolicyLens applies all three: a grounded prompt, citation verification in code and explicit refusal."),
    ("h2", "2.1 Existing system vs proposed system"),
    ("table", ["Aspect", "Manual search / helpdesk", "Generic cloud chatbot", "PolicyLens (proposed)"], [
        ["Finds the clause when wording differs", "No", "Partly", "Yes: hybrid search + query rewriting"],
        ["Gives a direct answer", "Only via staff, with delay", "Yes", "Yes, streamed in seconds"],
        ["Shows the exact source", "Manual", "Rarely", "Every claim cited, clause highlighted on the page"],
        ["Behaviour when the document is silent", "Varies", "Often invents an answer", "Refuses explicitly"],
        ["Hindi / Hinglish questions", "Depends on staff", "Partly", "Yes, with an English 'Policy' line to check"],
        ["Detects conflicting rules", "No", "No", "Yes: conflict scanner"],
        ["Data privacy", "Internal", "Documents uploaded to a vendor", "Fully local, no API keys"],
    ]),

    ("pagebreak",),
    ("h1", "3. Dataset and Exploratory Data Analysis"),
    ("h2", "3.1 The programme dataset"),
    ("p", "The brief supplies dataset.csv (500 rows, 7 columns). Each row is one retrieval event in a RAG system: a question of a given **query_type** retrieved chunk **chunk_id** (**word_count** words) from document **doc_id** in format **doc_type**, with similarity **retrieval_score**, and the answer was graded **answer_quality_score**."),
    ("h2", "3.2 Extending the dataset to 5,000 rows"),
    ("p", "Following the programme's Dataset Generation Prompt, 4,500 rows were generated with the exact same columns (dataset/generate_dataset.py, fixed seed, so the output is reproducible). The rows refer to a catalogue of **50 public-domain documents** (corpus_catalogue.csv): 13 parts of the Constitution of India, 7 Acts (RTI Act 2005, DPDP Act 2023, IT Act 2000 and others), 18 government scheme guidelines (PM-KISAN, PM-JAY, PMAY, Jal Jeevan Mission and others), 2 national policies and 10 technical manuals (NIST, NASA, FAA, OSHA, CERT-In)."),
    ("p", "The 500 provided rows are independent uniform random values (correlation between retrieval and answer quality r = 0.06). Real RAG systems do not behave like that, so the generator models stated assumptions: answer quality depends on retrieval quality, comparative and analytical questions are harder than factual ones, structured legal text retrieves better than table-heavy guidelines, and chunk size depends on file format. **3.0% of generated rows (135) are labelled anomalies** of four types, within the 2-5% the prompt asks for, and about 2% carry realistic logging problems (duplicates, missing values, label variants, impossible values) so that cleaning is a real step. The generated rows are synthetic and are marked as such in the source column. The dataset has no timestamp column, so the prompt's timestamp instruction does not apply."),
    ("h2", "3.3 Cleaning and pre-processing"),
    ("table", ["Step", "What was done", "Rows affected"], [
        ["Standardise labels", "Trim, fix case, map synonyms (docx -> Word, md -> Markdown)", str(CLEAN["category_labels_standardised"])],
        ["Validate", "Categories and doc_id checked against allowed sets / catalogue", "0 invalid"],
        ["Remove duplicates", "Exact duplicate events dropped", str(CLEAN["exact_duplicates_removed"])],
        ["Impossible values", "Scores outside 0-1 and word counts <= 0 set to missing",
         str(CLEAN["out_of_range_retrieval_score"] + CLEAN["out_of_range_answer_quality_score"] + CLEAN["out_of_range_word_count"])],
        ["Missing target", "Rows without answer_quality_score dropped (never imputed)", str(CLEAN["rows_dropped_missing_target"])],
        ["Impute", "retrieval_score by query-type median, word_count by format median, doc_type by the document's usual format; flagged was_imputed", str(CLEAN["rows_imputed"])],
        ["Feature engineering", "doc_title, doc_category, bands, quality_gap, source", "all rows"],
        ["Anomaly flags", "Four explainable rules -> is_anomaly, anomaly_type", str(sum(CLEAN["anomalies_flagged"].values()))],
    ]),
    ("p", f"Result: **{CLEAN['rows_out']:,} rows x {CLEAN['columns_out']} columns with no missing values** (dataset/dataset.csv). Every column is described in dataset/data_dictionary.csv (type, three sample values, nullability, description, valid range, unit and origin)."),
    ("img", FIG + "fig01_quality_issues.png", 12, "Figure 1. Data-quality issues found in the raw 5,000 rows."),
    ("h2", "3.4 Exploratory analysis"),
    ("p", "The EDA notebook (notebooks/EDA_RAG_Document_QA.ipynb) contains ten visualisations. The most important ones are shown here."),
    ("img", FIG + "fig02_distributions.png", 16, "Figure 2. Distributions of chunk size, retrieval score and answer quality (provided vs generated rows)."),
    ("img", FIG + "fig04_retrieval_vs_quality.png", 15, "Figure 3. Retrieval score vs answer quality. Provided rows show no relationship (r = 0.06); generated rows model it (r = 0.72)."),
    ("img", FIG + "fig06_query_type.png", 16, "Figure 4. Comparative and analytical questions get lower retrieval and answer scores than factual ones."),
    ("img", FIG + "fig07_category_query_heatmap.png", 12.5, "Figure 5. Mean answer quality by document category and query type."),
    ("img", FIG + "fig09_anomalies.png", 12, "Figure 6. Flagged anomalies: retrieval failures, extraction failures (fragments), unsupported answers (hallucination risk) and generation failures."),
    ("h2", "3.5 EDA findings and how they shaped the system"),
    ("table", ["Finding", "Design decision in PolicyLens"], [
        ["Answer quality follows retrieval quality (quality 0.70 at low retrieval vs 0.89 at high)", "Most effort goes into retrieval: hybrid search, reranking and query understanding, not a bigger LLM"],
        ["Comparative / analytical questions are hardest (quality ~0.76 vs 0.87 for factual)", "Top 3 clauses go to the LLM (1 clause lost conditions: 94% accuracy); the prompt requires conditions and exceptions"],
        ["Table-heavy documents score lower than numbered legal text", "Tables converted to markdown; chunks follow the document's own headings"],
        ["Chunk size between 50 and 499 words barely matters; fragments under 40 words fail", "Structure-aware chunking with a section-path header; extraction_failure rule"],
        ["14 provided rows show weak evidence but top-rated answers (hallucination risk)", "Source clause shown next to every answer, citations verified, low-confidence flag"],
    ]),
    ("p", "Anomaly detection: the four rules recover all 135 labelled anomalies, but only because their thresholds mirror how the generator injected them. An independent Isolation Forest, which knows nothing about the rules, recovers 97.8% (precision 0.978, recall 0.978), which confirms the anomalies are separable. On real logs, the thresholds would be tuned on labelled incidents."),

    ("pagebreak",),
    ("h1", "4. System Design"),
    ("h2", "4.1 Architecture"),
    ("img", "docs/diagrams/dfd_level0.png", 15, "Figure 7. Data Flow Diagram, Level 0."),
    ("img", "docs/diagrams/system_block.png", 16, "Figure 8. System block diagram."),
    ("h2", "4.2 Pipeline"),
    ("code", """Document --> Convert   Word / Markdown / HTML / TXT rendered to PDF (PyMuPDF Story)
         --> Parse     text, font sizes, bold, bounding boxes, tables -> markdown (PyMuPDF)
         --> Chunk     split by headings ("4.2 Eligibility"), keep section path + page boxes
         --> Index     ChromaDB (bge-small embeddings) + BM25 keyword index

Question --> Understand  detect English / Hindi / Hinglish, translate, resolve follow-ups,
                         add document vocabulary ("pen drive" -> "USB drive")   [1 LLM call]
         --> Retrieve    vector + BM25 -> Reciprocal Rank Fusion -> cross-encoder rerank -> top 3
         --> Guardrail 1 best relevance < 0.25 -> "low confidence" flag
         --> Generate    grounded prompt: answer only from sources, cite [n], or refuse
         --> Verify      keep only citations that map to retrieved clauses"""),
    ("h2", "4.3 Modules"),
    ("table", ["Module", "Responsibility"], [
        ["app/convert.py", "Word, Markdown, HTML and text -> PDF, so every format shares one pipeline"],
        ["app/ingest.py", "PDF parsing, heading detection, table extraction, structure-aware chunking"],
        ["app/store.py", "ChromaDB vector store, BM25 index, document registry"],
        ["app/retrieve.py", "Hybrid retrieval, Reciprocal Rank Fusion, cross-encoder reranking (with ablation modes)"],
        ["app/rag.py", "Query understanding, guardrails, grounded bilingual prompt, citation verification"],
        ["app/conflicts.py", "Cross-document conflict scan"],
        ["app/llm.py, app/main.py", "Ollama client; FastAPI endpoints with streamed answers"],
        ["static/", "Single-page web UI (HTML/CSS/JS): library, chat, evidence panel, conflicts, insights"],
        ["eval/, tests/", "Gold-set evaluation with ablations; format and retrieval tests"],
        ["dataset/, notebooks/", "Dataset generation, cleaning, data dictionary; EDA notebook"],
    ]),
    ("h2", "4.4 Technology stack"),
    ("table", ["Layer", "Technology", "Why"], [
        ["Frontend / UI", "HTML, CSS, JavaScript (no build step), served by FastAPI", "Streaming answers, page view with highlights, works offline"],
        ["Backend / logic", "Python 3.10+, FastAPI, Uvicorn", "Async streaming API; one language for the whole pipeline"],
        ["Document parsing", "PyMuPDF, python-docx, Markdown", "Fonts, bounding boxes and tables, not just raw text"],
        ["Database", "ChromaDB (vectors) + BM25 (rank-bm25) + JSON registry", "Semantic and exact-term search side by side"],
        ["AI / ML", "BGE-small embeddings, bge-reranker-base (Sentence-Transformers), Llama 3.2 3B via Ollama", "Open-source and local: no API keys, no data leaves the machine"],
        ["Analysis / visualisation", "pandas, scikit-learn, matplotlib, seaborn, Jupyter", "Cleaning, anomaly detection and EDA"],
        ["Hardware", "CPU-only laptop (no GPU)", "Shows the system is affordable to deploy"],
    ]),
    ("p", "**Relation to the brief's suggested tools.** ChromaDB, an open-source LLM through Ollama, and Python are used as suggested. Three substitutions were made deliberately. PyMuPDF replaces PyPDF2 because it gives font sizes, bounding boxes and table detection, which heading detection and clause highlighting need. The RAG chain is implemented directly instead of through LangChain: it is the same pattern (document loader, text splitter, vector store retriever, prompt + LLM chain), but each stage can be measured and ablated on its own and there are fewer dependencies. The UI is FastAPI + HTML instead of Streamlit, because token streaming, live pipeline stages and highlighted page images needed finer control."),

    ("pagebreak",),
    ("h1", "5. Implementation"),
    ("h2", "5.1 Document ingestion (PDF and Word)"),
    ("p", "PDF pages are read with PyMuPDF. The most common font size is taken as body text; lines that are larger, bold or numbered like \"4.2 Eligibility\" become headings, and a heading stack gives every chunk its section path (\"Leave Policy > 4 Maternity Leave > 4.2 Eligibility\"). Tables are detected and converted to markdown so row and column meaning survives. Each chunk stores the pages and bounding boxes of its paragraphs, used later to highlight the clause."),
    ("p", "Word, Markdown, HTML and text files are converted to HTML (Word heading styles, lists, tables and bold text are preserved; scripts, styles and navigation are removed from HTML) and laid out as a PDF with PyMuPDF's Story engine. They then go through exactly the same pipeline, so a Word document also gets section detection, citations and the highlighted page view. Ligatures (\"fi\", \"ff\") are expanded during extraction so keyword search sees normal words, which also improves real PDFs exported from Word or LaTeX. Automated tests (tests/test_formats.py) check every format: 6 of 6 pass."),
    ("h2", "5.2 Retrieval"),
    ("p", "Three ranked lists are produced: vector search on the question, vector search on the question plus added keywords, and BM25 on the question plus keywords. Reciprocal Rank Fusion merges them, and the cross-encoder reranks the top 20 candidates. The top 3 clauses, with a 0-1 relevance score, go to the LLM."),
    ("h2", "5.3 Query understanding"),
    ("p", "One small JSON-mode LLM call detects the language (English, Hindi or Hinglish), translates the question to a standalone English question, resolves follow-ups using the conversation, and adds document vocabulary (\"pen drive\" -> \"USB drive\"). Devanagari digits are normalised."),
    ("h2", "5.4 Grounded generation and guardrails"),
    ("bullets", [
        "The prompt allows answers only from the numbered sources, requires a [n] citation for every claim, and requires conditions and exceptions, never a bare yes or no.",
        "If the sources do not contain the answer, the model must reply that the documents do not cover it.",
        "For Hindi/Hinglish, the model first states the rule in English (\"Policy: ...\") and then answers in the user's language (\"Jawab: ...\"); the English line can be checked against the document.",
        "Citation verification in code keeps only [n] that map to retrieved clauses. If the model forgot to cite, the verifier attributes the answer by word overlap (60% or more) or marks it unverified.",
        "A best relevance below 0.25 shows a \"low confidence\" badge.",
    ]),
    ("h2", "5.5 Conflict scanner"),
    ("p", "Each clause is paired with its most similar clause in another document (cosine similarity 0.82 or more). The LLM extracts what both clauses state (numbers, deadlines, approvers), and the comparison is done in code: tables cell by cell and approvers by rule. Different values are reported as a conflict; different wording only is reported as \"needs review\"."),
    ("h2", "5.6 User interface"),
    ("p", "The web interface has a document library (drag-and-drop upload of PDF, Word, Markdown, HTML and TXT with live indexing steps, per-document search scope and detected section structure), streamed answers with citation chips, a Grounded / Not covered / Unverified badge and a relevance gauge, a \"How I found this\" trace with real timings, an evidence panel that renders the original page with the clause highlighted, the conflict scan, and an Insights view with the evaluation results. It also has a command palette, dark and light themes, and a mobile layout."),
    ("img", "docs/screenshots/word-answer-with-highlight.png", 16, "Figure 9. Answer about a Word policy, with the cited clause highlighted on the rendered page. The 'low retrieval confidence' badge appears because the question says 'lose' while the clause says 'lost or stolen'; the answer is still correct and grounded, which is why a low score only flags and never blocks (section 6.4)."),
    ("img", "docs/screenshots/word-document-structure.png", 15, "Figure 10. Section structure detected automatically in the Word document (from its heading styles)."),
    ("img", "docs/screenshots/answer-with-highlight.png", 16, "Figure 11. A Hinglish question answered from an English PDF, with the English policy line and the highlighted clause."),
    ("img", "docs/screenshots/conflicts.png", 16, "Figure 12. Conflict scan: contradicting clauses side by side with a value-by-value comparison."),

    ("pagebreak",),
    ("h1", "6. Testing and Evaluation"),
    ("h2", "6.1 Method"),
    ("p", "A gold set (eval/gold.jsonl) of 27 questions was written for the sample policy handbook: 22 answerable questions (6 of them in Hindi or Hinglish), each with the expected section and keywords the answer must contain, and 5 deliberately unanswerable questions. Retrieval is scored with hit@1, hit@5 and Mean Reciprocal Rank (MRR). End-to-end, an answer counts as correct if it contains all required keywords; citation rate counts answers with at least one valid citation; refusal accuracy counts unanswerable questions that were refused."),
    ("h2", "6.2 Retrieval ablation"),
    ("table", ["Retriever", "hit@1", "hit@5", "MRR", "hit@1 Hindi/Hinglish"], [
        [name, f"{R[m]['hit@1']:.2f}", f"{R[m]['hit@5']:.2f}", f"{R[m]['MRR']:.2f}", f"{R[m]['hit@1 Hindi/Hinglish']:.2f}"]
        for m, name in [("vector", "Vector only"), ("bm25", "BM25 only"), ("hybrid", "Hybrid (RRF)"),
                        ("hybrid+rerank", "Hybrid + rerank"), ("hybrid+rerank+understand", "Hybrid + rerank + query understanding")]
    ]),
    ("img", FIG + "fig10_system_ablation.png", 14, "Figure 13. Every retrieval stage was kept only because it improved the gold-set scores."),
    ("h2", "6.3 End-to-end results"),
    ("table", ["Metric", "Result"], [
        ["Answer accuracy (22 answerable questions)", pct(E2E["answer acc."])],
        ["Answer accuracy, Hindi/Hinglish (6 questions)", pct(E2E["answer acc. Hindi/Hinglish"])],
        ["Citation rate", pct(E2E["citation rate"])],
        ["Refusal accuracy (5 unanswerable questions)", pct(E2E["refusal acc."])],
        ["Average time per answer (CPU, llama3.2:3b)", f"{E2E['s/answer']:.1f} s (first words after a few seconds, streamed)"],
        ["Conflict scan on the sample document pair", "4 of 4 planted conflicts found, 0 false alarms"],
        ["Format tests (PDF, Word, Markdown, HTML, TXT)", "6 of 6 pass"],
    ]),
    ("h2", "6.4 What the experiments showed"),
    ("numbered", [
        "A relevance threshold cannot be the refusal guardrail on its own: the reranker ranks paraphrases first but scores them as low as out-of-scope questions, so a cut-off wrongly rejected 45% of valid questions. The score only flags low confidence and the grounded model makes the final call; query understanding halved the wrong flags to 23%.",
        "The number of clauses sent to the LLM was decided by evaluation: 1 clause gave 94% accuracy (conditions dropped), 5 clauses gave 100% accuracy but 94% citations and slower answers, and 3 clauses gave 100% / 100%.",
        "Small models reason worse in Hindi/Hinglish. Making the model state the rule in English first and then answer in the user's language raised Hindi/Hinglish accuracy from 83% to 100%.",
        "Let a small model extract, not judge: asked whether clauses conflict, it missed 3 of 4 conflicts. Extracting values and comparing them in code found 4 of 4 with no false alarms.",
        "Speed on CPU is mostly about not reloading the model: keeping it in RAM, native Ollama, a 4k context and warm-up at start took an answer from about 93 s to about 24 s.",
    ]),
    ("p", "The gold set is small and written for a sample handbook, so these figures show the method works; they need confirming on a larger set of real documents."),

    ("h1", "7. Results and Business Value"),
    ("bullets", [
        "Answers in seconds instead of searching long documents or waiting for a helpdesk reply, with the source clause one click away.",
        "Fewer wrong answers: the system refuses when documents are silent and every claim is cited, which keeps a person in control.",
        "Inclusive: questions in Hindi and Hinglish are answered from English documents.",
        "Governance: contradictions between documents are found before they confuse users.",
        "Private and low-cost: runs on an ordinary laptop with open-source models, so confidential documents never leave the organisation and there is no per-query API cost.",
    ]),

    ("h1", "8. Challenges and Resolutions"),
    ("table", ["Challenge", "Resolution"], [
        ["Paraphrased questions (\"pen drive\" vs \"USB drive\") retrieved the wrong clause", "Query understanding adds document vocabulary; hybrid search + reranking. hit@1 went from 0.86 to 1.00"],
        ["The small LLM inverted rules when answering directly in Hinglish", "Answer first as an English 'Policy' line, then in the user's language. Hindi/Hinglish accuracy rose from 83% to 100%"],
        ["Answers took about 93 s on a CPU", "Model kept in RAM, native Ollama, 4k context, warm-up, streaming. Now about 24 s, first words in a few seconds"],
        ["A relevance cut-off rejected 45% of valid questions", "Cut-off only flags low confidence; the grounded prompt decides refusals (100% correct)"],
        ["The brief requires Word documents, but the pipeline was PDF-only", "Word / Markdown / HTML / TXT rendered to PDF, so one pipeline keeps headings, citations and highlighting for every format"],
        ["The provided dataset has no relationship between its columns and no faults to clean", "Extended per the generation prompt with documented assumptions, labelled anomalies and realistic logging faults; cleaning and EDA made reproducible"],
    ]),

    ("h1", "9. Ethical Considerations"),
    ("bullets", [
        "**Hallucination:** RAG systems can still be wrong. The source clause is always displayed next to the answer, citations are verified in code, and weak evidence is flagged.",
        "**Not for legal or medical advice:** answers about the Constitution, Acts or health schemes are information, not advice, and must be reviewed by a qualified expert before being relied on.",
        "**Privacy (DPDP Act 2023):** all processing is local; no document or question is sent to an external service. The dataset contains no personal data. Feedback is stored locally and contains only the question, answer and rating.",
        "**Data licences:** the corpus catalogue lists public documents: Indian enactments (reproduction permitted under s.52(1)(q) of the Copyright Act 1957), Government of India publications used for non-commercial study, and US federal works in the public domain. Sample policies are fictional (\"Acme Corp\").",
        "**Transparency:** 90% of the dataset rows are synthetic, generated by a documented script, and marked in the source column. Use of AI tools is disclosed in Appendix B.",
    ]),

    ("h1", "10. Limitations and Future Work"),
    ("bullets", [
        "Small local model: wording in Hindi/Hinglish can be awkward and complex multi-clause reasoning is weaker than with larger models. A 7-8B model or a GPU would improve both.",
        "CPU inference takes about 20-30 s per answer.",
        "No OCR, so scanned PDFs are rejected. Next step: PyMuPDF OCR with Tesseract.",
        "No login or role-based access. Next step: an access-role metadata field filtered at search time.",
        "The conflict scan compares only the most similar clause pairs.",
        "Evaluation uses a small gold set; a larger set with real documents (for example, the 50-document corpus) is the next step.",
    ]),

    ("h1", "11. Conclusion"),
    ("p", "The project delivers a working RAG-based document Q&A system that meets the brief: it queries PDF and Word documents with a vector store and an open-source LLM, validates the solution against measurable criteria, and documents the findings. Measured choices (hybrid retrieval, reranking, query understanding, three-clause context and citation verification) took retrieval hit@1 from 0.86 to 1.00 and produced fully cited answers and correct refusals on the gold set, while running privately on a laptop. The dataset work extended, cleaned and analysed the programme data and connected its findings to design decisions in the system."),

    ("h1", "References"),
    ("numbered", [
        "Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. Advances in Neural Information Processing Systems 33 (NeurIPS 2020). arXiv:2005.11401.",
        "Robertson, S. and Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 3(4), 333-389.",
        "Cormack, G. V., Clarke, C. L. A. and Buettcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. Proceedings of SIGIR 2009, 758-759.",
        "Nogueira, R. and Cho, K. (2019). Passage Re-ranking with BERT. arXiv:1901.04085.",
        "Reimers, N. and Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. Proceedings of EMNLP-IJCNLP 2019.",
        "Xiao, S. et al. (2023). C-Pack: Packaged Resources To Advance General Chinese Embedding (BGE models). arXiv:2309.07597.",
        "Ji, Z. et al. (2023). Survey of Hallucination in Natural Language Generation. ACM Computing Surveys, 55(12).",
        "Liu, F. T., Ting, K. M. and Zhou, Z.-H. (2008). Isolation Forest. Proceedings of IEEE ICDM 2008, 413-422.",
        "Government of India (2023). The Digital Personal Data Protection Act, 2023 (No. 22 of 2023).",
        "Documentation: ChromaDB (docs.trychroma.com), Ollama (ollama.com), PyMuPDF (pymupdf.readthedocs.io), FastAPI (fastapi.tiangolo.com), Meta Llama 3.2 model card.",
    ]),

    ("pagebreak",),
    ("h1", "Appendix A. How to Run"),
    ("code", """python -m venv .venv && .venv\\Scripts\\activate
pip install -r requirements.txt
ollama pull llama3.2:3b
python sample_data/make_sample_policy.py && python sample_data/make_sample_docx.py
python -m app.cli sample_data/acme_employee_policy_handbook.pdf ^
                  sample_data/acme_it_asset_and_data_protection_policy.docx
uvicorn app.main:app            # open http://localhost:8000

python -m tests.test_formats                    # format + retrieval tests
python -m eval.run_eval --with-llm              # evaluation
python dataset/generate_dataset.py && python dataset/clean_dataset.py
python notebooks/build_eda_notebook.py          # re-run the EDA notebook"""),
    ("h1", "Appendix B. Disclosure of AI Tool Use"),
    ("p", "AI assistants (Claude, Anthropic) were used for coding assistance, for generating the 4,500 additional dataset rows through a documented script as instructed by the programme's Dataset Generation Prompt, and for help drafting documentation. All design decisions were evaluated with the gold set and tests described in this report, and the learner reviewed all code and text. Inside the system, the open-source Llama 3.2 3B model (Meta) runs locally through Ollama."),
    ("h1", "Appendix C. Deliverables Checklist"),
    ("table", ["Deliverable (brief, section 3)", "Location"], [
        ["Completed project (working prototype)", "app/, static/ (run: uvicorn app.main:app)"],
        ["Project report (minimum 8 pages)", "submission/Project_Report_*.docx and .pdf (this document)"],
        ["EDA notebook with 3+ visualisations", "notebooks/EDA_RAG_Document_QA.ipynb (10 figures; HTML copy alongside)"],
        ["dataset.csv, cleaned and pre-processed", "dataset/dataset.csv (raw files in dataset/raw/)"],
        ["data_dictionary.csv, all columns described", "dataset/data_dictionary.csv"],
        ["Demo video (1-2 minutes)", "submission/PolicyLens_Demo.mp4"],
        ["Signed Ethical Compliance Declaration", "Appendix D below, and section 9 of the synopsis"],
        ["Project synopsis (HCL template)", "submission/Project_Synopsis_*.docx"],
    ]),
    ("h1", "Appendix D. Ethical Compliance Declaration"),
    ("p", "I confirm that:"),
    ("bullets", [
        "☑  All dataset usage complies with the source licence.",
        "☑  No personally identifiable information (PII) is stored without consent.",
        "☑  AI tools used for code/writing are disclosed in the Appendix.",
        "☑  This project complies with the DPDP Act 2023 where applicable.",
    ]),
    ("p", f"Learner name: {L['name']}        Roll number: {L['roll_number']}"),
    ("p", f"Learner signature: _________________________        Date: {L['submission_date']}"),
]

# =============================================================================
# DOCX rendering
# =============================================================================


def _add_runs(par, text, size=None, color=None):
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not part:
            continue
        for j, chunk in enumerate(re.split(r"(\[FILL IN\])", part)):
            if not chunk:
                continue
            r = par.add_run(chunk)
            r.bold = bool(i % 2) or None
            if size:
                r.font.size = Pt(size)
            if color is not None:
                r.font.color.rgb = color
            if chunk == "[FILL IN]":
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
                r.bold = True


def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def _page_number_field(par):
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        r = par.add_run()
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        r._r.append(el)


def _docx_table(d, header, rows, font=9.5):
    t = d.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c, h in enumerate(header):
        cell = t.cell(0, c)
        cell.text = ""
        _add_runs(cell.paragraphs[0], f"**{h}**", font)
        _shade(cell, "EDE7F6")
    for r, row in enumerate(rows, start=1):
        for c, v in enumerate(row):
            cell = t.cell(r, c)
            cell.text = ""
            _add_runs(cell.paragraphs[0], str(v), font)
    d.add_paragraph()
    return t


def render_docx(blocks, out: Path):
    d = docx.Document()
    sec = d.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(2.3))
    sec.top_margin = sec.bottom_margin = Cm(2.2)
    st = d.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.15
    for name, size in (("Heading 1", 16), ("Heading 2", 13)):
        h = d.styles[name]
        h.font.name = "Calibri"
        h.font.size = Pt(size)
        h.font.color.rgb = ACCENT if name == "Heading 1" else ACCENT2

    # ---- cover page
    sec.different_first_page_header_footer = True
    for text, size, bold, color, space in [
        ("HCLTech Career Shaper Programme", 14, True, ACCENT2, 4),
        ("III Year Industry Project · Academic Year 2025-26", 11, False, None, 90),
        ("PROJECT REPORT", 13, True, ACCENT2, 10),
        ("RAG-Based Document Q&A System", 26, True, ACCENT, 6),
        ("PolicyLens: grounded, cited answers from PDF and Word documents", 13, False, None, 70),
    ]:
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space)
        _add_runs(p, f"**{text}**" if bold else text, size, color)
    info = [("Project No.", "72"), ("Domain", "LLM / Python"), ("Difficulty", "Advanced"),
            ("Format", "Individual Project, 4 weeks"), ("Learner Name", L["name"]),
            ("Roll Number", L["roll_number"]), ("College / Campus", L["college"]),
            ("Mentor Name", L["mentor"]), ("Submission Date", L["submission_date"])]
    t = d.add_table(rows=len(info), cols=2)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (k, v) in enumerate(info):
        t.cell(i, 0).text = ""
        t.cell(i, 1).text = ""
        _add_runs(t.cell(i, 0).paragraphs[0], f"**{k}**", 11)
        _shade(t.cell(i, 0), "EDE7F6")
        _add_runs(t.cell(i, 1).paragraphs[0], v, 11)
        t.cell(i, 0).width, t.cell(i, 1).width = Cm(5), Cm(9)
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---- contents
    d.add_heading("Contents", level=1)
    for b in blocks:
        if b[0] == "h1" and b[1] != "Contents":
            p = d.add_paragraph(style="List Bullet" if not re.match(r"^\d+\.|Appendix|References|Abstract", b[1]) else None)
            p.paragraph_format.space_after = Pt(2)
            _add_runs(p, b[1])
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---- header / footer (not on cover)
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    _add_runs(hp, "Project 72 · RAG-Based Document Q&A System (PolicyLens) · Project Report", 8.5, RGBColor(0x70, 0x70, 0x70))
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_runs(fp, f"{L['name']} · Page ", 8.5, RGBColor(0x70, 0x70, 0x70))
    _page_number_field(fp)

    for b in blocks:
        kind = b[0]
        if kind == "h1":
            d.add_heading(b[1], level=1)
        elif kind == "h2":
            d.add_heading(b[1], level=2)
        elif kind == "p":
            p = d.add_paragraph()
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            _add_runs(p, b[1])
        elif kind in ("bullets", "numbered"):
            for item in b[1]:
                p = d.add_paragraph(style="List Bullet" if kind == "bullets" else "List Number")
                p.paragraph_format.space_after = Pt(3)
                _add_runs(p, item)
        elif kind == "table":
            _docx_table(d, b[1], b[2])
        elif kind == "img":
            p = d.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(ROOT / b[1]), width=Cm(b[2]))
            cap = d.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _add_runs(cap, b[3], 9, RGBColor(0x5F, 0x63, 0x68))
        elif kind == "code":
            p = d.add_paragraph()
            p.paragraph_format.line_spacing = 1.0
            r = p.add_run(b[1])
            r.font.name = "Consolas"
            r.font.size = Pt(8.5)
        elif kind == "pagebreak":
            d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    d.save(out)


# =============================================================================
# PDF rendering (HTML laid out by PyMuPDF Story), used for the PDF copy and to
# verify the page count.
# =============================================================================

CSS = """
* { font-family: sans-serif; }
body { font-size: 10.5pt; line-height: 1.38; }
h1 { font-size: 16pt; color: #3d1a6e; margin: 12pt 0 6pt 0; }
h2 { font-size: 12.5pt; color: #7030a0; margin: 10pt 0 4pt 0; }
p { margin: 0 0 6pt 0; text-align: justify; }
li { margin: 0 0 3pt 0; }
table { border-collapse: collapse; margin: 4pt 0 10pt 0; width: 100%; }
th, td { border: 0.6pt solid #999; padding: 3pt 4pt; font-size: 9pt; vertical-align: top; }
th { background-color: #ede7f6; }
.cap { font-size: 8.5pt; color: #5f6368; text-align: center; margin-bottom: 10pt; }
.img { text-align: center; margin: 4pt 0 2pt 0; }
pre { font-family: monospace; font-size: 7.6pt; background-color: #f4f4f6; padding: 6pt; }
.c { text-align: center; }
"""


def _inline(text: str) -> str:
    s = html.escape(text, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return s.replace("[FILL IN]", "<b style='background-color:#fff200'>[FILL IN]</b>")


def blocks_to_html_parts(blocks) -> list[str]:
    parts, cur = [], []
    for b in blocks:
        k = b[0]
        if k == "pagebreak":  # the PDF flows continuously; forced breaks left near-empty pages
            continue
        elif k in ("h1", "h2"):
            cur.append(f"<{k}>{_inline(b[1])}</{k}>")
        elif k == "p":
            cur.append(f"<p>{_inline(b[1])}</p>")
        elif k == "bullets":
            cur.append("<ul>" + "".join(f"<li>{_inline(i)}</li>" for i in b[1]) + "</ul>")
        elif k == "numbered":
            cur.append("<ol>" + "".join(f"<li>{_inline(i)}</li>" for i in b[1]) + "</ol>")
        elif k == "table":
            head = "".join(f"<th>{_inline(h)}</th>" for h in b[1])
            body = "".join("<tr>" + "".join(f"<td>{_inline(str(c))}</td>" for c in r) + "</tr>" for r in b[2])
            cur.append(f"<table><tr>{head}</tr>{body}</table>")
        elif k == "img":
            w = int(b[2] / 16.4 * 483)
            cur.append(f"<div class='img'><img src='{b[1]}' width='{w}'/></div><p class='cap'>{_inline(b[3])}</p>")
        elif k == "code":
            cur.append(f"<pre>{html.escape(b[1])}</pre>")
    parts.append("\n".join(cur))
    return parts


def cover_html() -> str:
    rows = [("Project No.", "72"), ("Domain", "LLM / Python"), ("Difficulty", "Advanced"),
            ("Format", "Individual Project, 4 weeks"), ("Learner Name", L["name"]),
            ("Roll Number", L["roll_number"]), ("College / Campus", L["college"]),
            ("Mentor Name", L["mentor"]), ("Submission Date", L["submission_date"])]
    table = "".join(f"<tr><th>{k}</th><td>{_inline(v)}</td></tr>" for k, v in rows)
    return f"""<p class='c' style='font-size:14pt;color:#7030a0'><b>HCLTech Career Shaper Programme</b></p>
<p class='c'>III Year Industry Project · Academic Year 2025-26</p>
<p style='margin-top:110pt' class='c'><b style='color:#7030a0'>PROJECT REPORT</b></p>
<p class='c' style='font-size:25pt;color:#3d1a6e'><b>RAG-Based Document Q&amp;A System</b></p>
<p class='c' style='font-size:12.5pt;margin-bottom:80pt'>PolicyLens: grounded, cited answers from PDF and Word documents</p>
<table style='width:75%'>{table}</table>"""


def contents_html(blocks) -> str:
    items = "".join(f"<li>{_inline(b[1])}</li>" for b in blocks if b[0] == "h1")
    return f"<h1>Contents</h1><ul>{items}</ul>"


def render_pdf(blocks, out: Path) -> int:
    archive = fitz.Archive(str(ROOT))
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    page = fitz.paper_rect("a4")
    frame = page + (62, 60, -62, -58)
    for part in [cover_html(), contents_html(blocks)] + blocks_to_html_parts(blocks):
        story = fitz.Story(html=part, user_css=CSS, archive=archive)
        more = True
        while more:
            dev = writer.begin_page(page)
            more, _ = story.place(frame)
            story.draw(dev)
            writer.end_page()
    writer.close()
    doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
    for i, pg in enumerate(doc):
        if i == 0:
            continue
        pg.insert_text((62, 36), "Project 72 · RAG-Based Document Q&A System (PolicyLens) · Project Report",
                       fontsize=7.5, color=(0.45, 0.45, 0.45))
        pg.insert_text((page.width / 2 - 40, page.height - 28), f"{L['name']} · Page {i + 1}",
                       fontsize=7.5, color=(0.45, 0.45, 0.45))
    doc.save(out, garbage=4, deflate=True, deflate_images=True, use_objstms=1)
    n = doc.page_count
    doc.close()
    return n


# =============================================================================
# Synopsis: fill the programme's template in place
# =============================================================================

SYN = {
    "1. Problem Statement": [
        "**Who:** employees, citizens and support staff who must find answers in long policy documents, government scheme guidelines and technical manuals. **What:** the answers are buried in PDF and Word files; keyword search fails when the user's words differ from the document's, and general chatbots invent answers and need confidential files uploaded to the cloud. **When/where:** every time someone checks an eligibility rule, a limit, a deadline or an approval step, often in Hindi or Hinglish while documents are in English.",
        "**Why it matters:** a confident wrong answer about eligibility or approval is worse than no answer, and repeated questions overload helpdesks. **How:** a local Retrieval-Augmented Generation (RAG) system that finds the right clause, answers only from it with a citation, refuses when the documents are silent, and flags contradictions between documents.",
    ],
    "2. Proposed Solution & Approach": [
        "I built **PolicyLens**, a RAG-based document Q&A web application. Documents (PDF, Word, Markdown, HTML or TXT) are parsed with their headings, numbered clauses and tables, split into clause-level chunks, and indexed in a ChromaDB vector store plus a BM25 keyword index.",
        "A question is first understood by a small LLM call (language detection, translation of Hindi/Hinglish, follow-up resolution, document vocabulary). Hybrid search with Reciprocal Rank Fusion and a cross-encoder reranker selects the top 3 clauses, and a local open-source LLM (Llama 3.2 3B via Ollama) writes an answer only from them, citing [n] for every claim. Citations are verified in code; clicking one shows the original page with the clause highlighted. When the documents do not cover a question, the system refuses. A conflict scanner flags contradicting rules across documents.",
        "Everything runs offline on a CPU laptop, so no document leaves the machine, and every design choice was kept only if it improved a gold-set evaluation.",
    ],
    "4. Technology Stack": [
        "**Frontend / UI:** HTML, CSS and JavaScript single-page app (no build step), served by FastAPI; streamed answers, evidence panel with highlighted pages",
        "**Backend / Logic:** Python 3, FastAPI, Uvicorn; PyMuPDF and python-docx for parsing; rank-bm25",
        "**Database:** ChromaDB (vector store) + BM25 keyword index + JSON document registry",
        "**AI/ML Framework:** Sentence-Transformers (BAAI bge-small-en-v1.5 embeddings, bge-reranker-base cross-encoder), Llama 3.2 3B via Ollama; scikit-learn for anomaly detection",
        "**Visualisation:** pandas, matplotlib, seaborn, Jupyter (EDA notebook with 10 charts)",
        "**Hardware:** CPU-only laptop, no GPU and no paid API",
    ],
    "5. Dataset Used": [
        "**Dataset file name:** dataset.csv (provided in project folder); cleaned version: dataset/dataset.csv",
        f"**Number of rows:** 5,000 after extension (500 provided + 4,500 generated); **{CLEAN['rows_out']:,}** after cleaning",
        f"**Number of columns:** 7 in the raw file; **{CLEAN['columns_out']}** after pre-processing (10 engineered features), all described in data_dictionary.csv",
        "**Key columns (list 5):** doc_id, doc_type, query_type, retrieval_score, answer_quality_score (also chunk_id, word_count)",
        "**Any additional data collected:** 4,500 rows generated with the programme's Dataset Generation Prompt over a catalogue of 50 public-domain documents (Constitution of India, Acts, government schemes, technical manuals), with 3.0% labelled anomalies; a 27-question gold evaluation set; sample policy documents in PDF and Word.",
    ],
    "6. Key Results & Metrics": [
        f"**Metric 1: Answer accuracy (gold set, 27 questions)** — {pct(E2E['answer acc.'])} (Hindi/Hinglish {pct(E2E['answer acc. Hindi/Hinglish'])}); correct refusals {pct(E2E['refusal acc.'])}; citation rate {pct(E2E['citation rate'])}",
        f"**Metric 2: Response time** — about {E2E['s/answer']:.0f} s per answer on a CPU laptop (first words after a few seconds, streamed); down from about 93 s",
        f"**Metric 3: Retrieval hit@1 / MRR** — {FULL['hit@1']:.2f} / {FULL['MRR']:.2f} (vector-only baseline {R['vector']['hit@1']:.2f}); conflict scan 4/4 conflicts found, 0 false alarms",
        "**Business value achieved:** instant, verifiable answers from long documents in English, Hindi or Hinglish; fewer wrong answers because the system cites every claim and refuses when unsure; contradictions found before they confuse users; private and free to run (no cloud, no per-query cost).",
    ],
    "7. Challenges Faced & How Resolved": [
        "**Challenge 1:** paraphrased questions (\"pen drive\" vs \"USB drive\") and Hinglish questions retrieved the wrong clause → **Resolution:** query understanding (translation + document vocabulary) with hybrid search and reranking; hit@1 rose from 0.86 to 1.00.",
        "**Challenge 2:** the small LLM inverted rules when answering directly in Hinglish, and answers took about 93 s on a CPU → **Resolution:** the model states the rule in English first, then answers in the user's language (Hindi/Hinglish accuracy 83% → 100%); keeping the model in RAM, a 4k context and streaming brought answers to about 24 s.",
        "**Challenge 3:** the brief requires Word documents but the pipeline was PDF-only → **Resolution:** Word, Markdown, HTML and TXT are rendered to PDF so every format keeps headings, citations and clause highlighting (6/6 format tests pass).",
    ],
    "8. References": [
        "1. Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 2020. arXiv:2005.11401.",
        "2. Robertson, S. and Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 3(4).",
        "3. Cormack, G. V., Clarke, C. L. A. and Buettcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR 2009.",
        "4. Nogueira, R. and Cho, K. (2019). Passage Re-ranking with BERT. arXiv:1901.04085.",
        "5. Ji, Z. et al. (2023). Survey of Hallucination in Natural Language Generation. ACM Computing Surveys, 55(12).",
        "6. Government of India (2023). The Digital Personal Data Protection Act, 2023.",
    ],
    "9. Ethical Compliance Declaration": [
        "I confirm that:",
        "☑  All dataset usage complies with the source licence.",
        "☑  No personally identifiable information (PII) is stored without consent.",
        "☑  AI tools used for code/writing are disclosed in the Appendix.",
        "☑  This project complies with the DPDP Act 2023 where applicable.",
        "**Appendix (AI tool disclosure):** AI assistants (Claude, Anthropic) were used for coding help, for generating the 4,500 additional dataset rows through a documented script as the programme's Dataset Generation Prompt instructs, and for drafting documentation; all results were verified with the project's tests and evaluation. The system itself uses the open-source Llama 3.2 3B model locally. RAG answers can still be wrong: the source clause is always shown, and the system is not for legal or medical advice without expert review.",
        f"Learner Signature: _________________________    Date: {L['submission_date']}",
    ],
}


def _insert_after(par, text="", style=None):
    new = OxmlElement("w:p")
    par._p.addnext(new)
    p = docx.text.paragraph.Paragraph(new, par._parent)
    if style:
        p.style = style
    return p


def _set_body(par, lines):
    for r in list(par.runs):
        r._r.getparent().remove(r._r)
    _add_runs(par, lines[0], 10)
    last = par
    for line in lines[1:]:
        last = _insert_after(last)
        last.paragraph_format.space_after = Pt(4)
        _add_runs(last, line, 10)
    return last


def build_synopsis(out: Path):
    d = docx.Document(TEMPLATE)
    title = d.paragraphs[0].runs[0]
    title.text = title.text.replace("Submission Template", "RAG-Based Document Q&A System (PolicyLens)")
    fields = {"Learner Name": L["name"], "Roll Number": L["roll_number"], "College / Campus": L["college"],
              "Mentor Name": L["mentor"], "Submission Date": L["submission_date"]}
    for row in d.tables[0].rows:
        key = row.cells[0].text.strip()
        if key in fields:
            cell = row.cells[1]
            for p in cell.paragraphs:
                for r in list(p.runs):
                    r._r.getparent().remove(r._r)
            _add_runs(cell.paragraphs[0], fields[key], 10)
    heads = {p.text.strip(): i for i, p in enumerate(d.paragraphs) if p.style.name == "Heading 2"}
    bodies = {h: d.paragraphs[i + 1] for h, i in heads.items()}
    for h, lines in SYN.items():
        _set_body(bodies[h], lines)
    arch = bodies["3. System Architecture"]
    for r in list(arch.runs):
        r._r.getparent().remove(r._r)
    _add_runs(arch, "**Data Flow Diagram, Level 0**", 10)
    p = _insert_after(arch)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(ROOT / "docs/diagrams/dfd_level0.png"), width=Cm(15))
    p2 = _insert_after(p)
    _add_runs(p2, "**System block diagram**", 10)
    p3 = _insert_after(p2)
    p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p3.add_run().add_picture(str(ROOT / "docs/diagrams/system_block.png"), width=Cm(16))
    d.save(out)


def main():
    stem = L["name"].replace(" ", "_")
    roll = L["roll_number"] if "FILL" not in L["roll_number"] else "RollNo"
    rep_docx = HERE / f"Project_Report_{stem}.docx"
    render_docx(REPORT, rep_docx)
    pages = render_pdf(REPORT, rep_docx.with_suffix(".pdf"))
    syn = HERE / f"Project_Synopsis_{stem}_{roll}.docx"
    build_synopsis(syn)
    print(f"Wrote {rep_docx.name} (+ PDF, {pages} pages)")
    print(f"Wrote {syn.name}")
    missing = [k for k, v in L.items() if "FILL" in str(v)]
    if missing:
        print("Still to fill in submission/learner.json:", ", ".join(missing))


if __name__ == "__main__":
    main()
