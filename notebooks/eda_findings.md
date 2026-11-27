**1. The raw data needed cleaning, and the cleaning kept every decision traceable.**
The raw 5,000 rows had 121 problems: 65 inconsistent labels (`docx`, ` HTML`, `FACTUAL`), 31 missing values,
15 duplicate events and 10 impossible values (scores of 1.21 or -1, word counts of 0). After cleaning:
**4,974 rows x 17 columns, no missing values**. 11 rows were dropped because the target (`answer_quality_score`)
was missing, since imputing it would invent results. 30 rows were imputed, and each one is marked with `was_imputed`.

**2. In the 500 provided rows, retrieval and answer quality are unrelated (r = 0.06).**
All three numeric columns in the provided rows are flat (uniform) and independent, and a linear model explains only
1% of answer quality (R² = 0.01). Those rows alone cannot show what drives answer quality. The generated rows model
the dependency a RAG system is built on (r = 0.72, R² = 0.57): mean quality rises from **0.70** when retrieval is low
to **0.89** when it is high. This relationship is an assumption of the generator, and the working system's own
evaluation supports it: when retrieval improved, end-to-end answer accuracy improved with it (finding 7).
*Design consequence:* most of the effort in PolicyLens goes into retrieval (hybrid search, reranking and query
understanding), not into a bigger LLM.

**3. Comparative and analytical questions are the hardest.**
Factual questions retrieve best (mean 0.80) and get the best answers (0.87). Comparative (0.71 / 0.76) and analytical
(0.72 / 0.77) questions need evidence from several clauses, so both scores drop.
*Design consequence:* PolicyLens passes the top 3 clauses to the LLM, not 1. With 1 clause, conditions and exceptions
were lost and accuracy fell to 94%. The prompt also requires the answer to state conditions and exceptions.

**4. Table-heavy documents are harder than cleanly numbered legal text.**
Across every query type, Acts and the Constitution score slightly higher than scheme guidelines and technical manuals
(Figure 7), whose answers often sit in tables and annexures.
*Design consequence:* tables are converted to markdown so rows and columns survive chunking, and chunks follow the
document's own headings ("4.2 Eligibility").

**5. Chunk size between 50 and 499 words barely matters. Fragments do.**
Mean retrieval is 0.749 / 0.756 / 0.754 for short / medium / long chunks. The real problem is fragments under 40 words
(headers, footers and page numbers indexed as text), which make up all 32 extraction failures.
*Design consequence:* structure-aware chunking with a section-path header, a size limit within each section, and the
`extraction_failure` rule to catch broken chunks.

**6. Anomalies can be detected automatically, including the hallucination risk.**
135 generated rows (3.0%) carry anomaly labels. The four rules recover all of them, but only because their thresholds
mirror how the generator injected the faults, so this is not evidence of real-world accuracy. The independent check is an
Isolation Forest that knows nothing about the rules: it recovers **97.8%** of the anomalies (precision 0.978, recall 0.978),
which confirms that the anomalies stand out from normal events. On real logs, the thresholds would be tuned on labelled
incidents. **14 of the provided rows** also match the `unsupported_answer` rule: weak evidence (retrieval below 0.58)
but an answer rated 0.95 or higher. This is the hallucination case the brief's ethical note warns about.
*Design consequence:* every answer in PolicyLens shows its source clause highlighted on the page, citations are checked
against the retrieved chunks, and weak evidence raises a "low confidence" flag.

**7. The working system meets the targets on its own gold set.**
Retrieval hit@1 rose from 0.86 (vector only) to **1.00** with reranking and query understanding. Hindi/Hinglish hit@1 rose
from 0.50 to 1.00. End to end on 27 questions: **100%** answer accuracy, **100%** citation rate and **100%** correct
refusals, at about 24 s per answer on a CPU laptop. The gold set is small, so these figures need confirming on a
larger set of real documents.

**Limitations.** 90% of the rows are synthetic, so the patterns in findings 2-5 reflect the generator's stated
assumptions (`dataset/generate_dataset.py`), not measurements. The dataset has no timestamp column, so the prompt's
timestamp instruction does not apply. How `answer_quality_score` was graded in the provided rows is not documented.
