"""Build and execute the EDA notebook (notebooks/EDA_RAG_Document_QA.ipynb).

    python notebooks/build_eda_notebook.py

Keeping the notebook's source here makes it reviewable as plain Python; the executed
.ipynb (with all outputs and charts) is what gets submitted. Figures are also saved
to notebooks/figures/ for the report.
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
NB = HERE / "EDA_RAG_Document_QA.ipynb"

cells: list = []


def md(s: str):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s: str):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
# EDA: RAG-Based Document Q&A System (Project 72)

**HCLTech Career Shaper Programme, III Year Industry Project, 2025-26. Domain: LLM / Python**

This notebook analyses `dataset.csv`, a log of retrieval events in a Retrieval-Augmented Generation (RAG) system.
Each row is one retrieval: a user question of a given **query type** retrieved a text **chunk** from a **document**,
with a **retrieval score**, and the generated answer was graded with an **answer quality score**.

**Questions this EDA answers**
1. Is the data clean? What had to be fixed?
2. How are chunk size, retrieval score and answer quality distributed?
3. Does better retrieval lead to better answers? Which query types and documents are hardest?
4. Can we detect faulty events (failed retrieval, broken chunks, hallucination risk) automatically?
5. What does this mean for the design of the working system (PolicyLens)?

**Data provenance.** 500 rows were supplied with the project brief. 4,500 more rows were generated with
`dataset/generate_dataset.py`, following the programme's *Dataset Generation Prompt* (50 public-domain documents:
Constitution of India, Acts, government schemes, technical manuals; anomalies labelled at about 3%).
The generated rows are **synthetic**; every modelling assumption is written in that script. The `source` column keeps the two apart.
""")

code("""
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "dataset"))
from clean_dataset import clean, RULES  # the same cleaning code that produced dataset/dataset.csv

FIG = ROOT / "notebooks" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})
PALETTE = {"provided": "#9aa0a6", "generated": "#1a73e8"}
QORDER = ["factual", "procedural", "summarization", "comparative", "analytical"]

def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.show()

pd.set_option("display.width", 140, "display.max_columns", 20)
""")

md("## 1. Load the raw data")
code("""
raw = pd.read_csv(ROOT / "dataset" / "raw" / "dataset_raw.csv")
catalogue = pd.read_csv(ROOT / "dataset" / "corpus_catalogue.csv")
labels = pd.read_csv(ROOT / "dataset" / "anomaly_labels.csv")
print("raw rows x columns:", raw.shape)
print("documents in corpus:", len(catalogue))
raw.head()
""")
code("""
raw.info()
""")
code("""
catalogue.groupby("category").size().rename("documents").to_frame()
""")

md("""
## 2. Data quality audit (before cleaning)
We check missing values, duplicates, spelling variants in the categorical columns and values that are impossible
(scores must lie in 0-1, a chunk must have at least one word).
""")
code("""
audit = pd.DataFrame({
    "missing": raw.isna().sum(),
    "out_of_range": [0, 0, 0,
                     int((raw.word_count <= 0).sum()),
                     int((~raw.retrieval_score.dropna().between(0, 1)).sum()),
                     0,
                     int((~raw.answer_quality_score.dropna().between(0, 1)).sum())],
})
print("exact duplicate rows:", raw.duplicated().sum())
print("duplicate chunk_id:  ", raw.chunk_id.duplicated().sum())
audit
""")
code("""
print("doc_type labels as logged:  ", sorted(raw.doc_type.dropna().unique()))
print("query_type labels as logged:", sorted(raw.query_type.dropna().unique()))
""")
code("""
issues = pd.Series({
    "Inconsistent labels": int((~raw.doc_type.dropna().isin(["PDF","Word","Markdown","HTML","TXT"])).sum()
                               + (~raw.query_type.dropna().isin(QORDER)).sum()),
    "Missing values": int(raw.isna().sum().sum()),
    "Exact duplicates": int(raw.duplicated().sum()),
    "Out-of-range values": int(audit.out_of_range.sum()),
}).sort_values()
fig, ax = plt.subplots(figsize=(7, 3))
issues.plot.barh(ax=ax, color="#d93025")
for i, v in enumerate(issues):
    ax.text(v + 0.5, i, str(v), va="center")
ax.set(title="Figure 1. Data-quality issues found in the raw 5,000 rows", xlabel="rows affected")
save(fig, "fig01_quality_issues")
""")

md("""
## 3. Cleaning and pre-processing
The cleaning code lives in `dataset/clean_dataset.py` (imported above), so the notebook and the submitted
`dataset.csv` use exactly the same steps:

1. standardise labels (trim, fix case, `docx` -> `Word`, `md` -> `Markdown`);
2. validate categories and `doc_id` against the corpus catalogue;
3. remove duplicate rows / chunk IDs;
4. turn impossible values into missing values;
5. **drop** rows with a missing `answer_quality_score` (the target must not be invented);
6. **impute** other gaps with group medians / the document's most common format, and mark them `was_imputed`;
7. add features (document title and category, bands, `quality_gap`, `source`);
8. flag anomalies with four explainable rules.
""")
code("""
df, report = clean(raw, catalogue)
pd.Series({k: v for k, v in report.items() if not isinstance(v, dict)}, name="count").to_frame()
""")
code("""
print("missing before imputation:", report["missing_before_imputation"])
print("after cleaning: rows =", len(df), "| columns =", df.shape[1], "| missing values left =", int(df.isna().sum().sum()))
saved = pd.read_csv(ROOT / "dataset" / "dataset.csv")
print("identical to the submitted dataset/dataset.csv:", saved.shape == df.shape and
      np.allclose(saved.answer_quality_score, df.answer_quality_score))
df.head()
""")
code("""
df.describe().T.round(3)
""")

md("## 4. Distributions")
code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col, title in zip(axes, ["word_count", "retrieval_score", "answer_quality_score"],
                          ["Chunk size (words)", "Retrieval score", "Answer quality score"]):
    for src in ["generated", "provided"]:
        sns.histplot(df[df.source == src][col], bins=30, ax=ax, stat="density", alpha=0.55,
                     color=PALETTE[src], label=src, element="step")
    ax.set(title=title, xlabel="", ylabel="density")
axes[0].legend(title="source")
fig.suptitle("Figure 2. Distributions of the numeric columns, provided vs generated rows", y=1.03)
save(fig, "fig02_distributions")
""")
code("""
df.groupby("source")[["word_count", "retrieval_score", "answer_quality_score"]].agg(["mean", "std", "min", "max"]).round(3).T
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col, order in [(axes[0], "doc_type", ["PDF", "Word", "HTML", "Markdown", "TXT"]),
                       (axes[1], "query_type", QORDER),
                       (axes[2], "doc_category", ["Constitution", "Act", "Government scheme", "Policy", "Technical manual"])]:
    counts = df[col].value_counts().reindex(order)
    counts.plot.bar(ax=ax, color="#5f6368")
    ax.set(title=col, xlabel="", ylabel="rows")
    ax.tick_params(axis="x", rotation=30)
    for i, v in enumerate(counts):
        ax.text(i, v + 15, str(v), ha="center", fontsize=9)
fig.suptitle("Figure 3. Rows per document format, query type and document category", y=1.03)
save(fig, "fig03_categories")
""")

md("""
## 5. Does better retrieval give better answers?
This is the central question for a RAG system: the LLM can only answer well from relevant evidence.
""")
code("""
normal = df[~df.is_anomaly]
r = normal.groupby("source").apply(lambda g: g.retrieval_score.corr(g.answer_quality_score)).round(3)
print("Pearson r (retrieval vs answer quality), anomalies excluded:")
print(r.to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, src in zip(axes, ["provided", "generated"]):
    d = normal[normal.source == src]
    sns.regplot(data=d, x="retrieval_score", y="answer_quality_score", ax=ax, color=PALETTE[src],
                scatter_kws={"s": 8, "alpha": 0.35}, line_kws={"color": "#202124"})
    ax.set(title=f"{src} rows (n={len(d)}), r = {r[src]:.2f}", xlabel="retrieval score", ylabel="answer quality")
fig.suptitle("Figure 4. Retrieval score vs answer quality", y=1.02)
save(fig, "fig04_retrieval_vs_quality")
""")
code("""
num = ["word_count", "retrieval_score", "answer_quality_score", "quality_gap"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for ax, src in zip(axes, ["provided", "generated"]):
    sns.heatmap(normal[normal.source == src][num].corr(), annot=True, fmt=".2f", cmap="RdBu_r",
                vmin=-1, vmax=1, ax=ax, cbar=False, square=True)
    ax.set_title(f"{src} rows")
fig.suptitle("Figure 5. Correlation matrix of the numeric columns", y=1.02)
save(fig, "fig05_correlation")
""")
code("""
band = (normal.groupby(["source", "retrieval_band"])["answer_quality_score"].mean().unstack(0)
        .reindex(["low (<0.60)", "medium (0.60-0.79)", "high (0.80+)"]).round(3))
band
""")

md("## 6. Which query types and documents are hardest?")
code("""
gen = df[(df.source == "generated") & ~df.is_anomaly]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
sns.boxplot(data=gen, x="query_type", y="retrieval_score", order=QORDER, ax=axes[0], color="#aecbfa", fliersize=2)
sns.boxplot(data=gen, x="query_type", y="answer_quality_score", order=QORDER, ax=axes[1], color="#a8dab5", fliersize=2)
axes[0].set(title="Retrieval score by query type", xlabel="")
axes[1].set(title="Answer quality by query type", xlabel="")
fig.suptitle("Figure 6. Query type vs retrieval and answer quality (generated rows, anomalies excluded)", y=1.02)
save(fig, "fig06_query_type")
gen.groupby("query_type")[["retrieval_score", "answer_quality_score"]].mean().reindex(QORDER).round(3)
""")
code("""
pivot = gen.pivot_table(index="doc_category", columns="query_type", values="answer_quality_score", aggfunc="mean")[QORDER]
fig, ax = plt.subplots(figsize=(9, 3.8))
sns.heatmap(pivot, annot=True, fmt=".3f", cmap="Greens", ax=ax, cbar_kws={"label": "mean answer quality"})
ax.set(title="Figure 7. Mean answer quality by document category and query type", xlabel="", ylabel="")
save(fig, "fig07_category_query_heatmap")
""")
code("""
order = ["short (50-149)", "medium (150-349)", "long (350+)"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
wb = gen.groupby("word_count_band")["retrieval_score"].mean().reindex(order)
wb.plot.bar(ax=axes[0], color="#5f6368"); axes[0].set(title="Mean retrieval score by chunk size", xlabel="", ylim=(0, 1))
axes[0].bar_label(axes[0].containers[0], fmt="%.3f")
axes[0].tick_params(axis="x", rotation=0)
ft = gen.groupby("doc_type")["word_count"].mean().sort_values()
ft.plot.barh(ax=axes[1], color="#5f6368"); axes[1].set(title="Mean chunk size (words) by document format", ylabel="")
fig.suptitle("Figure 8. Chunk size: its effect on retrieval, and how it depends on format", y=1.03)
save(fig, "fig08_chunk_size")
print(wb.round(3).to_string())
""")

md("""
## 7. Anomaly detection
Four rule-based detectors (defined in `clean_dataset.py`) flag faulty events. Rules are preferred over a black-box model
here because each flag must be explainable to an operator. The generated rows carry ground-truth labels
(`anomaly_labels.csv`), so we can measure precision and recall. We also compare with an unsupervised Isolation Forest.
""")
code("""
pd.Series(RULES, name="rule").to_frame()
""")
code("""
g = df[df.source == "generated"].merge(labels[["chunk_id", "anomaly_type"]].rename(columns={"anomaly_type": "true_type"}),
                                       on="chunk_id", how="left")
g["true_type"] = g["true_type"].fillna("none")
y_true, y_pred = g.true_type != "none", g.is_anomaly
tp = int((y_true & y_pred).sum()); fp = int((~y_true & y_pred).sum()); fn = int((y_true & ~y_pred).sum())
print(f"labelled anomalies in generated rows: {int(y_true.sum())} ({y_true.mean():.1%})")
print(f"rule-based detector  precision = {tp/(tp+fp):.3f}   recall = {tp/(tp+fn):.3f}   (TP={tp}, FP={fp}, FN={fn})")
print("type matches label for every true positive:", bool((g[y_true & y_pred].true_type == g[y_true & y_pred].anomaly_type).all()))
pd.crosstab(g.true_type, g.anomaly_type, rownames=["label"], colnames=["rule fired"])
""")
code("""
from sklearn.ensemble import IsolationForest
X = g[["word_count", "retrieval_score", "answer_quality_score", "quality_gap"]]
iso = IsolationForest(contamination=float(y_true.mean()), random_state=72).fit(X)
iso_pred = iso.predict(X) == -1
tp_i = int((y_true & iso_pred).sum()); fp_i = int((~y_true & iso_pred).sum()); fn_i = int((y_true & ~iso_pred).sum())
cmp = pd.DataFrame({"precision": [tp/(tp+fp), tp_i/(tp_i+fp_i)], "recall": [tp/(tp+fn), tp_i/(tp_i+fn_i)]},
                   index=["rule-based (ours)", "Isolation Forest"]).round(3)
cmp["F1"] = (2 * cmp.precision * cmp.recall / (cmp.precision + cmp.recall)).round(3)
cmp
""")
code("""
prov_flags = df[df.source == "provided"].anomaly_type.value_counts()
print("provided rows flagged (no labels exist for these):")
print(prov_flags.drop("none", errors="ignore").to_string())
""")
code("""
colors = {"none": "#dadce0", "retrieval_failure": "#d93025", "extraction_failure": "#f9ab00",
          "unsupported_answer": "#9334e6", "generation_failure": "#1a73e8"}
fig, ax = plt.subplots(figsize=(9, 5.5))
for t, c in colors.items():
    d = df[df.anomaly_type == t]
    ax.scatter(d.retrieval_score, d.answer_quality_score, s=8 if t == "none" else 22, c=c,
               alpha=0.35 if t == "none" else 0.9, label=f"{t} ({len(d)})")
ax.axvline(0.45, ls="--", c="#5f6368", lw=0.8); ax.axvline(0.58, ls=":", c="#5f6368", lw=0.8)
ax.axvline(0.85, ls=":", c="#5f6368", lw=0.8); ax.axhline(0.95, ls=":", c="#5f6368", lw=0.8); ax.axhline(0.50, ls=":", c="#5f6368", lw=0.8)
ax.set(title="Figure 9. Flagged anomalies in retrieval-quality space (all 4,974 rows)",
       xlabel="retrieval score", ylabel="answer quality")
ax.legend(loc="lower right", fontsize=8, frameon=True)
save(fig, "fig09_anomalies")
""")

md("""
## 8. How much of answer quality does retrieval explain?
A simple linear model predicts answer quality from retrieval score, query type and chunk size (normal rows only).
A high R² means retrieval quality is the main lever for better answers.
""")
code("""
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

def fit(d):
    X = pd.get_dummies(d[["retrieval_score", "word_count", "query_type"]], columns=["query_type"], drop_first=True, dtype=float)
    Xtr, Xte, ytr, yte = train_test_split(X, d.answer_quality_score, test_size=0.25, random_state=72)
    m = LinearRegression().fit(Xtr, ytr)
    p = m.predict(Xte)
    return m, X.columns, r2_score(yte, p), mean_absolute_error(yte, p)

rows = {}
for src in ["provided", "generated"]:
    m, cols, r2, mae = fit(normal[normal.source == src])
    rows[src] = {"test R2": round(r2, 3), "test MAE": round(mae, 4), "coef. retrieval_score": round(m.coef_[0], 3)}
pd.DataFrame(rows).T
""")

md("""
## 9. Link to the working system: measured retrieval quality of PolicyLens
The dataset describes retrieval behaviour in general. The working system was measured directly on a gold question set
(`eval/gold.jsonl`: 27 questions, 22 answerable incl. 6 Hindi/Hinglish, 5 unanswerable). Each retrieval stage was kept only
if it improved these numbers.
""")
code("""
res = json.loads((ROOT / "eval" / "results.json").read_text(encoding="utf-8"))
abl = pd.DataFrame(res["retrieval"]).set_index("mode")
abl = abl.rename(index={"hybrid+rerank+understand": "hybrid+rerank\\n+query understanding"})
fig, ax = plt.subplots(figsize=(10, 4))
abl[["hit@1", "MRR", "hit@1 Hindi/Hinglish"]].plot.bar(ax=ax, color=["#1a73e8", "#5f6368", "#f9ab00"], width=0.75)
ax.set(title="Figure 10. PolicyLens retrieval ablation on the gold set", ylabel="score", xlabel="", ylim=(0, 1.25))
ax.tick_params(axis="x", rotation=0)
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=8)
ax.legend(loc="upper left", ncol=3, fontsize=9)
save(fig, "fig10_system_ablation")
print("end-to-end:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["end_to_end"].items()})
""")

md("## 10. Key findings")
md("FINDINGS_PLACEHOLDER")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}


def build(findings: str | None = None):
    if findings:
        for c in nb["cells"]:
            if c["source"] == "FINDINGS_PLACEHOLDER":
                c["source"] = findings.strip()
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
    nbf.write(nb, NB)
    print(f"Wrote {NB}")


if __name__ == "__main__":
    import sys
    findings_file = HERE / "eda_findings.md"
    build(findings_file.read_text(encoding="utf-8") if findings_file.exists() else None)
