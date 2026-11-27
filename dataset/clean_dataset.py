"""Clean and pre-process the 5,000-row raw dataset into dataset/dataset.csv, and write
the completed data dictionary.

    python dataset/clean_dataset.py      (run generate_dataset.py first)

Steps (each one is counted in dataset/cleaning_report.json):
  1. Standardise text: trim spaces, fix case, map synonyms ("docx" -> "Word", "md" -> "Markdown").
  2. Validate every categorical value against its allowed set and doc_id against the corpus catalogue.
  3. Remove exact duplicate rows, then any remaining duplicate chunk_id.
  4. Treat impossible values as missing: scores outside [0, 1], word_count <= 0.
  5. Drop rows with no answer_quality_score (it is the target; imputing it would invent results).
  6. Impute other gaps: retrieval_score by query_type median, word_count by doc_type median,
     doc_type by that document's most common format. Imputed rows are marked `was_imputed`.
  7. Feature engineering: document title and category, bands, quality gap, data source.
  8. Rule-based anomaly flags (explainable; checked against the injected labels in the EDA).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw" / "dataset_raw.csv"
OUT = HERE / "dataset.csv"

DOC_TYPES = ["PDF", "Word", "Markdown", "HTML", "TXT"]
QUERY_TYPES = ["factual", "procedural", "summarization", "comparative", "analytical"]
DOC_TYPE_SYNONYMS = {"pdf": "PDF", "word": "Word", "docx": "Word", "doc": "Word", "markdown": "Markdown",
                     "md": "Markdown", "html": "HTML", "htm": "HTML", "txt": "TXT", "text": "TXT"}

# Anomaly rules. The 500 provided rows span retrieval 0.50-1.00, quality 0.60-1.00 and
# 50-499 words, so values outside that envelope are suspect; the two mixed rules catch
# answers whose quality does not match the evidence behind them.
RULES = {
    "retrieval_failure": "retrieval_score < 0.45 (nothing relevant was found)",
    "extraction_failure": "word_count < 40 (a header/footer fragment was indexed as a chunk)",
    "unsupported_answer": "retrieval_score < 0.58 and answer_quality_score >= 0.95 (answer rated far above its evidence: hallucination risk)",
    "generation_failure": "retrieval_score >= 0.85 and answer_quality_score < 0.50 (good evidence, failed answer)",
}


def flag_anomalies(df: pd.DataFrame) -> pd.Series:
    """Name of the first rule a row breaks, or 'none'."""
    conditions = [
        df["retrieval_score"] < 0.45,
        df["word_count"] < 40,
        (df["retrieval_score"] < 0.58) & (df["answer_quality_score"] >= 0.95),
        (df["retrieval_score"] >= 0.85) & (df["answer_quality_score"] < 0.50),
    ]
    return pd.Series(np.select(conditions, list(RULES), default="none"), index=df.index)


def clean(raw: pd.DataFrame, catalogue: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw.copy()
    report: dict = {"rows_in": len(df)}

    # 1. standardise text
    before = df[["doc_type", "query_type"]].astype("string").fillna("<NA>").copy()
    for col in ("doc_id", "chunk_id"):
        df[col] = df[col].astype("string").str.strip().str.upper()
    df["doc_type"] = (df["doc_type"].astype("string").str.strip().str.lower()
                      .map(DOC_TYPE_SYNONYMS).astype("string"))
    df["query_type"] = df["query_type"].astype("string").str.strip().str.lower()
    after = df[["doc_type", "query_type"]].fillna("<NA>")
    report["category_labels_standardised"] = int(((before != after) & (before != "<NA>")).to_numpy().sum())

    # 2. validate domains
    bad_doc = ~df["doc_id"].isin(catalogue["doc_id"])
    bad_q = ~df["query_type"].isin(QUERY_TYPES)
    bad_t = df["doc_type"].notna() & ~df["doc_type"].isin(DOC_TYPES)
    report["invalid_doc_id"] = int(bad_doc.sum())
    report["invalid_query_type"] = int(bad_q.sum())
    report["invalid_doc_type"] = int(bad_t.sum())
    df = df[~(bad_doc | bad_q)]
    df.loc[bad_t, "doc_type"] = pd.NA

    # 3. duplicates
    n = len(df)
    df = df.drop_duplicates()
    report["exact_duplicates_removed"] = n - len(df)
    n = len(df)
    df = df.drop_duplicates(subset="chunk_id", keep="first")
    report["duplicate_chunk_ids_removed"] = n - len(df)

    # 4. impossible values -> missing
    for col in ("retrieval_score", "answer_quality_score"):
        bad = df[col].notna() & ~df[col].between(0, 1)
        report[f"out_of_range_{col}"] = int(bad.sum())
        df.loc[bad, col] = np.nan
    bad = df["word_count"].notna() & (df["word_count"] <= 0)
    report["out_of_range_word_count"] = int(bad.sum())
    df.loc[bad, "word_count"] = np.nan

    report["missing_before_imputation"] = {c: int(v) for c, v in df.isna().sum().items() if v}

    # 5. the target cannot be imputed
    n = len(df)
    df = df[df["answer_quality_score"].notna()]
    report["rows_dropped_missing_target"] = n - len(df)

    # 6. impute the rest (statistics from observed values only)
    imputed = df[["retrieval_score", "word_count", "doc_type"]].isna().any(axis=1)
    df["retrieval_score"] = df["retrieval_score"].fillna(
        df.groupby("query_type")["retrieval_score"].transform("median")).round(4)
    df["word_count"] = df["word_count"].fillna(df.groupby("doc_type")["word_count"].transform("median"))
    df["word_count"] = df["word_count"].fillna(df["word_count"].median()).round().astype(int)
    mode_type = df.dropna(subset=["doc_type"]).groupby("doc_id")["doc_type"].agg(lambda s: s.mode().iloc[0])
    df["doc_type"] = df["doc_type"].fillna(df["doc_id"].map(mode_type))
    df["was_imputed"] = imputed
    report["rows_imputed"] = int(imputed.sum())
    assert not df.isna().any().any(), df.isna().sum()

    # 7. feature engineering
    cat = catalogue.set_index("doc_id")
    df["doc_title"] = df["doc_id"].map(cat["title"])
    df["doc_category"] = df["doc_id"].map(cat["category"])
    df["source"] = np.where(df["chunk_id"].str[3:].astype(int) <= 500, "provided", "generated")
    df["word_count_band"] = pd.cut(df["word_count"], [0, 49, 149, 349, 10_000],
                                   labels=["fragment (<50)", "short (50-149)", "medium (150-349)", "long (350+)"]).astype(str)
    df["retrieval_band"] = pd.cut(df["retrieval_score"], [-0.01, 0.6, 0.8, 1.0], right=False,
                                  labels=["low (<0.60)", "medium (0.60-0.79)", "high (0.80+)"]).astype(str)
    df.loc[df["retrieval_score"] >= 1.0, "retrieval_band"] = "high (0.80+)"
    df["quality_band"] = pd.cut(df["answer_quality_score"], [-0.01, 0.7, 0.85, 1.01], right=False,
                                labels=["poor (<0.70)", "fair (0.70-0.84)", "good (0.85+)"]).astype(str)
    df["quality_gap"] = (df["answer_quality_score"] - df["retrieval_score"]).round(4)

    # 8. anomaly flags
    df["anomaly_type"] = flag_anomalies(df)
    df["is_anomaly"] = df["anomaly_type"] != "none"
    report["anomalies_flagged"] = df["anomaly_type"].value_counts().drop("none", errors="ignore").to_dict()

    df = df.sort_values("chunk_id").reset_index(drop=True)
    df = df[["chunk_id", "doc_id", "doc_title", "doc_category", "doc_type", "query_type", "word_count",
             "word_count_band", "retrieval_score", "retrieval_band", "answer_quality_score", "quality_band",
             "quality_gap", "is_anomaly", "anomaly_type", "was_imputed", "source"]]
    for c in ("doc_type", "query_type", "doc_category", "word_count_band", "retrieval_band", "quality_band",
              "anomaly_type", "source"):
        df[c] = df[c].astype(str)
    report["rows_out"] = len(df)
    report["columns_out"] = df.shape[1]
    return df, report


DESCRIPTIONS = {
    "chunk_id": ("string", "Unique ID of the retrieved text chunk (CHK00001-CHK05000). Primary key: one row per retrieval event. CHK00001-CHK00500 are the rows supplied with the brief.", "CHK + 5 digits, unique", "-", "provided"),
    "doc_id": ("string", "ID of the source document in the 50-document corpus (DOC001-DOC050). Join key to corpus_catalogue.csv.", "DOC001-DOC050", "-", "provided"),
    "doc_title": ("string", "Title of the source document, from corpus_catalogue.csv (e.g. 'Right to Information Act, 2005').", "50 titles", "-", "derived (catalogue join)"),
    "doc_category": ("string", "Kind of source document: Constitution, Act, Government scheme, Policy or Technical manual.", "Constitution | Act | Government scheme | Policy | Technical manual", "-", "derived (catalogue join)"),
    "doc_type": ("string", "File format the chunk was extracted from. Cleaned to 5 canonical labels (e.g. 'docx'/'word' -> Word). One document can be published in several formats, so doc_id -> doc_type is one-to-many.", "PDF | Word | Markdown | HTML | TXT", "-", "provided (cleaned)"),
    "query_type": ("string", "Intent of the user question that retrieved the chunk: factual (single fact), procedural (how-to / steps), summarization, comparative (two or more items) or analytical (reasoning over clauses). Lower-cased and trimmed.", "factual | procedural | summarization | comparative | analytical", "-", "provided (cleaned)"),
    "word_count": ("int64", "Number of words in the retrieved chunk. Very small chunks (< 40) usually mean a header/footer fragment was indexed.", "3-499 (normal rows 50-499)", "words", "provided (cleaned, imputed if missing)"),
    "word_count_band": ("string", "word_count grouped into bands for analysis.", "fragment (<50) | short (50-149) | medium (150-349) | long (350+)", "-", "derived"),
    "retrieval_score": ("float64", "Similarity between the question and the chunk as scored by the retriever (cosine similarity / reranker relevance), 0 = unrelated, 1 = exact match.", "0-1 (normal rows 0.50-1.00)", "score", "provided (cleaned, imputed if missing)"),
    "retrieval_band": ("string", "retrieval_score grouped into low / medium / high.", "low (<0.60) | medium (0.60-0.79) | high (0.80+)", "-", "derived"),
    "answer_quality_score": ("float64", "Graded quality of the generated answer (correctness, completeness and grounding in the retrieved chunk), 0 = wrong, 1 = fully correct. Target variable; rows where it was missing were dropped, never imputed.", "0-1 (normal rows 0.60-1.00)", "score", "provided (cleaned)"),
    "quality_band": ("string", "answer_quality_score grouped into poor / fair / good.", "poor (<0.70) | fair (0.70-0.84) | good (0.85+)", "-", "derived"),
    "quality_gap": ("float64", "answer_quality_score minus retrieval_score. A large positive gap means the answer was rated much better than its evidence: a hallucination-risk signal.", "-1 to 1", "score", "derived"),
    "is_anomaly": ("bool", "True if the row breaks one of the four anomaly rules (see anomaly_type).", "True | False", "-", "derived"),
    "anomaly_type": ("string", "Which anomaly rule the row breaks: " + "; ".join(f"{k}: {v}" for k, v in RULES.items()) + "; otherwise none.", "none | " + " | ".join(RULES), "-", "derived"),
    "was_imputed": ("bool", "True if retrieval_score, word_count or doc_type was missing in the raw data and filled in during cleaning.", "True | False", "-", "derived"),
    "source": ("string", "Where the row came from: provided (the 500 rows supplied with the brief) or generated (the 4,500 rows produced by generate_dataset.py following the programme's Dataset Generation Prompt; synthetic).", "provided | generated", "-", "derived"),
}


def write_dictionary(df: pd.DataFrame, path: Path):
    rows = []
    for col in df.columns:
        dtype, desc, valid, unit, origin = DESCRIPTIONS[col]
        samples = df[col].head(3).tolist()
        rows.append({"column_name": col, "data_type": dtype,
                     "sample_value_1": samples[0], "sample_value_2": samples[1], "sample_value_3": samples[2],
                     "nullable": "Yes" if df[col].isna().any() else "No",
                     "description": desc, "valid_range_or_values": valid, "unit": unit, "origin": origin})
    pd.DataFrame(rows).to_csv(path, index=False)


def main():
    raw = pd.read_csv(RAW)
    catalogue = pd.read_csv(HERE / "corpus_catalogue.csv")
    df, report = clean(raw, catalogue)
    df.to_csv(OUT, index=False)
    write_dictionary(df, HERE / "data_dictionary.csv")
    (HERE / "cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {OUT.name}: {df.shape[0]} rows x {df.shape[1]} columns")


if __name__ == "__main__":
    main()
