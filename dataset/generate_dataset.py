"""Extend the programme's dataset.csv (500 rows) to 5,000 rows, following the
Dataset Generation Prompt supplied with the project brief:

    "Create a corpus of 50 public-domain documents (Indian Constitution, government
     schemes, technical manuals) ... CSV with the exact same columns as dataset.csv,
     realistic value ranges, consistent data types, anomalies / faults labelled at
     approx 2-5% of rows."

    python dataset/generate_dataset.py

Outputs (all under dataset/):
    corpus_catalogue.csv          the 50 source documents DOC001-DOC050
    (input) raw/dataset_provided.csv   the 500 rows as supplied with the brief, unchanged
    raw/dataset_generated.csv     4,500 new rows, same 7 columns
    raw/dataset_raw.csv           both together: 5,000 rows, before cleaning
    anomaly_labels.csv            ground truth for the injected anomalies

What each row means: one retrieval event in a RAG system. A user question of a
given `query_type` retrieved chunk `chunk_id` (of `word_count` words) from document
`doc_id` in format `doc_type`, with similarity `retrieval_score`, and the generated
answer was graded `answer_quality_score` (0-1).

How the generated rows differ from the provided ones: in the 500 provided rows all
numeric columns are independent uniform random values (correlations are ~0). In a
real RAG system they are not: weak retrieval produces weak answers, and some query
types are harder than others. The generated rows model those relationships with the
explicit, documented rules below, so they are synthetic but behave plausibly.
The EDA notebook compares both parts side by side.

Fixed seed: re-running produces byte-identical files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
SEED = 72  # project number
N_NEW = 4500
COLUMNS = ["doc_id", "doc_type", "chunk_id", "word_count", "retrieval_score", "query_type", "answer_quality_score"]

# ---------------------------------------------------------------------------
# 50 public-domain / public-sector documents. `formats` are the file formats in
# which the document is commonly published (the same Act is on India Code as PDF,
# HTML and text), which is why one doc_id appears with several doc_types.
# ---------------------------------------------------------------------------
LIC_ACT = "Indian enactment: reproduction permitted (Copyright Act 1957, s.52(1)(q))"
LIC_GOI = "Government of India publication: used for non-commercial academic study"
LIC_US = "US federal government work: public domain (17 U.S.C. s.105)"
SRC_IC = "India Code / Legislative Department (legislative.gov.in)"

CORPUS = [
    # (title, category, publisher/source, licence, formats)
    ("Constitution of India: Preamble and Part I (The Union and its Territory)", "Constitution", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("Constitution of India: Part II (Citizenship)", "Constitution", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("Constitution of India: Part III (Fundamental Rights)", "Constitution", SRC_IC, LIC_ACT, "PDF|HTML|TXT|Markdown"),
    ("Constitution of India: Part IV (Directive Principles of State Policy)", "Constitution", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("Constitution of India: Part IVA (Fundamental Duties)", "Constitution", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("Constitution of India: Part V (The Union)", "Constitution", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("Constitution of India: Part VI (The States)", "Constitution", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("Constitution of India: Part XI (Relations between the Union and the States)", "Constitution", SRC_IC, LIC_ACT, "PDF|HTML"),
    ("Constitution of India: Part XII (Finance, Property, Contracts and Suits)", "Constitution", SRC_IC, LIC_ACT, "PDF|HTML"),
    ("Constitution of India: Part XV (Elections)", "Constitution", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("Constitution of India: Part XVIII (Emergency Provisions)", "Constitution", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("Constitution of India: Part XX (Amendment of the Constitution)", "Constitution", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("Constitution of India: Seventh Schedule (Union, State and Concurrent Lists)", "Constitution", SRC_IC, LIC_ACT, "PDF|HTML"),
    ("Right to Information Act, 2005", "Act", SRC_IC, LIC_ACT, "PDF|HTML|TXT|Word"),
    ("Digital Personal Data Protection Act, 2023", "Act", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("Information Technology Act, 2000", "Act", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("Consumer Protection Act, 2019", "Act", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("Right of Children to Free and Compulsory Education Act, 2009", "Act", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("Mahatma Gandhi National Rural Employment Guarantee Act, 2005", "Act", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("National Food Security Act, 2013", "Act", SRC_IC, LIC_ACT, "PDF|HTML|TXT"),
    ("PM-KISAN Operational Guidelines", "Government scheme", "Ministry of Agriculture & Farmers Welfare", LIC_GOI, "PDF|Word|HTML"),
    ("Pradhan Mantri Jan Dhan Yojana: Scheme Guidelines and FAQs", "Government scheme", "Department of Financial Services", LIC_GOI, "PDF|HTML|Markdown"),
    ("Ayushman Bharat PM-JAY: Operational Guidelines", "Government scheme", "National Health Authority", LIC_GOI, "PDF|Word|HTML"),
    ("Pradhan Mantri Awas Yojana - Gramin: Framework for Implementation", "Government scheme", "Ministry of Rural Development", LIC_GOI, "PDF|Word"),
    ("Pradhan Mantri Awas Yojana - Urban 2.0: Operational Guidelines", "Government scheme", "Ministry of Housing and Urban Affairs", LIC_GOI, "PDF|Word|HTML"),
    ("Pradhan Mantri Ujjwala Yojana: Scheme Guidelines", "Government scheme", "Ministry of Petroleum and Natural Gas", LIC_GOI, "PDF|HTML"),
    ("Swachh Bharat Mission (Grameen) Phase II: Operational Guidelines", "Government scheme", "Department of Drinking Water and Sanitation", LIC_GOI, "PDF|Word"),
    ("Jal Jeevan Mission: Operational Guidelines", "Government scheme", "Department of Drinking Water and Sanitation", LIC_GOI, "PDF|Word|HTML"),
    ("Pradhan Mantri Mudra Yojana: Scheme Guidelines and FAQs", "Government scheme", "Department of Financial Services", LIC_GOI, "PDF|HTML|Markdown"),
    ("Stand-Up India Scheme: Operational Guidelines", "Government scheme", "Department of Financial Services / SIDBI", LIC_GOI, "PDF|HTML"),
    ("Atal Pension Yojana: Scheme Details and FAQs", "Government scheme", "PFRDA", LIC_GOI, "PDF|HTML|Markdown"),
    ("Pradhan Mantri Jeevan Jyoti Bima Yojana: Scheme Rules", "Government scheme", "Department of Financial Services", LIC_GOI, "PDF|HTML|TXT"),
    ("Pradhan Mantri Suraksha Bima Yojana: Scheme Rules", "Government scheme", "Department of Financial Services", LIC_GOI, "PDF|HTML|TXT"),
    ("Sukanya Samriddhi Account Scheme, 2019", "Government scheme", "Department of Economic Affairs", LIC_ACT, "PDF|HTML|TXT"),
    ("Pradhan Mantri Fasal Bima Yojana: Operational Guidelines", "Government scheme", "Ministry of Agriculture & Farmers Welfare", LIC_GOI, "PDF|Word"),
    ("Pradhan Mantri Kaushal Vikas Yojana 4.0: Scheme Guidelines", "Government scheme", "Ministry of Skill Development and Entrepreneurship", LIC_GOI, "PDF|Word|HTML"),
    ("PM SVANidhi: Operational Guidelines", "Government scheme", "Ministry of Housing and Urban Affairs", LIC_GOI, "PDF|Word"),
    ("Startup India Action Plan", "Government scheme", "DPIIT, Ministry of Commerce and Industry", LIC_GOI, "PDF|HTML|Markdown"),
    ("National Education Policy 2020", "Policy", "Ministry of Education", LIC_GOI, "PDF|HTML|TXT|Word"),
    ("Digital India Programme: Overview and Pillars", "Policy", "Ministry of Electronics and IT", LIC_GOI, "PDF|HTML|Markdown"),
    ("CERT-In Directions under Section 70B(6) of the IT Act (April 2022) and FAQs", "Technical manual", "CERT-In, MeitY", LIC_GOI, "PDF|HTML"),
    ("NIST Cybersecurity Framework (CSF) 2.0", "Technical manual", "US National Institute of Standards and Technology", LIC_US, "PDF|HTML|Markdown"),
    ("NIST SP 800-53 Rev. 5: Security and Privacy Controls", "Technical manual", "US National Institute of Standards and Technology", LIC_US, "PDF|HTML|Word"),
    ("NIST SP 800-61 Rev. 2: Computer Security Incident Handling Guide", "Technical manual", "US National Institute of Standards and Technology", LIC_US, "PDF|HTML"),
    ("NIST SP 800-63-3: Digital Identity Guidelines", "Technical manual", "US National Institute of Standards and Technology", LIC_US, "PDF|HTML|Markdown"),
    ("NIST AI Risk Management Framework (AI RMF 1.0)", "Technical manual", "US National Institute of Standards and Technology", LIC_US, "PDF|HTML|Markdown"),
    ("NASA Systems Engineering Handbook (SP-2016-6105 Rev 2)", "Technical manual", "NASA", LIC_US, "PDF|HTML"),
    ("FAA Pilot's Handbook of Aeronautical Knowledge (FAA-H-8083-25)", "Technical manual", "US Federal Aviation Administration", LIC_US, "PDF|TXT"),
    ("FAA Aviation Maintenance Technician Handbook - General (FAA-H-8083-30)", "Technical manual", "US Federal Aviation Administration", LIC_US, "PDF|TXT"),
    ("OSHA Technical Manual", "Technical manual", "US Occupational Safety and Health Administration", LIC_US, "PDF|HTML|Word"),
]
assert len(CORPUS) == 50

# ---------------------------------------------------------------------------
# Generation rules (each line is a modelling assumption, stated so it can be checked)
# ---------------------------------------------------------------------------
QUERY_MIX = {"factual": 0.24, "procedural": 0.20, "summarization": 0.20, "comparative": 0.18, "analytical": 0.18}
# Retrieval is easiest for factual lookups ("what is the age limit?") and hardest for
# questions whose answer is spread over several clauses (comparative, analytical).
RETRIEVAL_BASE = {"factual": 0.81, "procedural": 0.78, "summarization": 0.75, "comparative": 0.71, "analytical": 0.72}
# Even with good context, the LLM finds comparative / analytical answers harder to get fully right.
QUALITY_SHIFT = {"factual": 0.025, "procedural": 0.010, "summarization": 0.000, "comparative": -0.035, "analytical": -0.030}
# Cleanly numbered legal text retrieves well; scheme guidelines are table-heavy; manuals are long and technical.
CATEGORY_SHIFT = {"Constitution": 0.025, "Act": 0.015, "Government scheme": -0.015, "Policy": 0.0, "Technical manual": -0.020}
# Chunk size depends on how much structure the parser can find: plain text has no headings
# (chunks fill up to the limit), HTML has many short sections.
WORDS_MEAN = {"PDF": 300, "Word": 285, "Markdown": 245, "HTML": 220, "TXT": 330}

# Anomaly types injected at ~3% of the generated rows (the prompt asks for 2-5%).
ANOMALY_SHARE = {
    "retrieval_failure": 0.009,    # nothing relevant found: very low similarity, poor answer
    "extraction_failure": 0.007,   # header/footer fragment indexed as a chunk: < 30 words
    "unsupported_answer": 0.008,   # weak evidence but a confident, highly rated answer (hallucination risk)
    "generation_failure": 0.006,   # right chunk retrieved, answer still poor (LLM error)
}


def _clip_normal(rng, mean, sd, lo, hi, size=None):
    """Normal values redrawn until they fall inside [lo, hi] (no pile-up at the bounds)."""
    x = rng.normal(mean, sd, size)
    bad = (x < lo) | (x > hi)
    while np.any(bad):
        x[bad] = rng.normal(mean if np.isscalar(mean) else mean[bad], sd, bad.sum())
        bad = (x < lo) | (x > hi)
    return x


def build_catalogue() -> pd.DataFrame:
    rows = []
    for i, (title, cat, src, lic, fmts) in enumerate(CORPUS, start=1):
        rows.append({"doc_id": f"DOC{i:03d}", "title": title, "category": cat, "publisher": src,
                     "licence": lic, "formats": fmts})
    return pd.DataFrame(rows)


def generate(cat: pd.DataFrame, rng: np.random.Generator, start_chunk: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = N_NEW
    # Longer documents (Constitution parts with many articles, technical manuals) contribute more chunks.
    weight = cat["category"].map({"Constitution": 1.0, "Act": 1.0, "Government scheme": 0.9,
                                  "Policy": 1.1, "Technical manual": 1.3}).to_numpy()
    doc_idx = rng.choice(len(cat), size=n, p=weight / weight.sum())
    doc_id = cat["doc_id"].to_numpy()[doc_idx]
    category = cat["category"].to_numpy()[doc_idx]
    fmts = [cat["formats"].iloc[i].split("|") for i in doc_idx]
    # PDF is the most common published format; other formats share the rest equally.
    doc_type = np.array([f[0] if len(f) == 1 or rng.random() < 0.45 else rng.choice(f[1:]) for f in fmts])

    qtypes = list(QUERY_MIX)
    query_type = rng.choice(qtypes, size=n, p=list(QUERY_MIX.values()))

    wmean = np.array([WORDS_MEAN[t] for t in doc_type], dtype=float)
    word_count = _clip_normal(rng, wmean, 105, 50, 499).round().astype(int)

    r_mean = (np.array([RETRIEVAL_BASE[q] for q in query_type])
              + np.array([CATEGORY_SHIFT[c] for c in category])
              - 0.03 * (word_count < 100)        # tiny chunks carry little context
              - 0.02 * (word_count > 430))       # very long chunks dilute the embedding
    retrieval = _clip_normal(rng, r_mean, 0.085, 0.50, 0.999)

    q_mean = 0.37 + 0.60 * retrieval + np.array([QUALITY_SHIFT[q] for q in query_type])
    quality = _clip_normal(rng, q_mean, 0.055, 0.60, 1.0)

    # ---- inject labelled anomalies
    anomaly = np.array([""] * n, dtype=object)
    order = rng.permutation(n)
    pos = 0
    for kind, share in ANOMALY_SHARE.items():
        k = round(share * n)
        idx = order[pos:pos + k]
        pos += k
        anomaly[idx] = kind
        if kind == "retrieval_failure":
            retrieval[idx] = rng.uniform(0.12, 0.42, k)
            quality[idx] = rng.uniform(0.15, 0.50, k)
        elif kind == "extraction_failure":
            word_count[idx] = rng.integers(3, 30, k)
            retrieval[idx] = rng.uniform(0.50, 0.70, k)
            quality[idx] = rng.uniform(0.40, 0.65, k)
        elif kind == "unsupported_answer":
            retrieval[idx] = rng.uniform(0.50, 0.56, k)
            quality[idx] = rng.uniform(0.96, 1.0, k)
        elif kind == "generation_failure":
            retrieval[idx] = rng.uniform(0.88, 0.99, k)
            quality[idx] = rng.uniform(0.18, 0.45, k)

    df = pd.DataFrame({
        "doc_id": doc_id,
        "doc_type": doc_type,
        "chunk_id": [f"CHK{i:05d}" for i in range(start_chunk, start_chunk + n)],
        "word_count": word_count,
        "retrieval_score": retrieval.round(4),
        "query_type": query_type,
        "answer_quality_score": quality.round(3),
    })
    labels = df.loc[anomaly != "", ["chunk_id", "doc_id"]].assign(anomaly_type=anomaly[anomaly != ""])
    return df, labels.sort_values("chunk_id").reset_index(drop=True)


def inject_quality_issues(df: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Realistic logging problems for the cleaning step to fix (~2% of generated rows).
    Anomaly rows are left untouched so their labels stay valid. Row count stays 4,500."""
    df = df.copy()
    df["word_count"] = df["word_count"].astype("Int64")  # nullable, so missing counts can be logged
    labelled = set(ANOMALY_ROWS)
    pool = [i for i in rng.permutation(len(df)) if df.at[i, "chunk_id"] not in labelled]
    take = iter(pool)
    log = {}

    def pick(k):
        return [next(take) for _ in range(k)]

    # 1. Exact duplicates: the same event logged twice (a later row overwritten by an earlier one).
    idx = pick(30)
    src, dst = idx[:15], idx[15:]
    for s, d in zip(src, dst):
        df.loc[d] = df.loc[s].values
    log["exact_duplicate_rows"] = 15
    # 2. Inconsistent spelling / case / whitespace in categorical columns.
    variants = {"PDF": ["pdf", "PDF "], "Word": ["docx", "word", "DOCX"], "Markdown": ["md", "markdown"],
                "HTML": ["html", " HTML"], "TXT": ["txt", "Text"]}
    for i in pick(40):
        df.at[i, "doc_type"] = rng.choice(variants[df.at[i, "doc_type"]])
    for i in pick(25):
        q = df.at[i, "query_type"]
        df.at[i, "query_type"] = rng.choice([q.capitalize(), q.upper(), f" {q}", f"{q} "])
    log["inconsistent_category_labels"] = 65
    # 3. Missing values.
    for col, k in (("retrieval_score", 12), ("answer_quality_score", 8), ("doc_type", 6), ("word_count", 5)):
        for i in pick(k):
            df.at[i, col] = pd.NA if col == "word_count" else np.nan
        log[f"missing_{col}"] = k
    # 4. Impossible values from logging bugs.
    for i in pick(4):
        df.at[i, "retrieval_score"] = rng.choice([1.0731, 1.214, -0.0412, -1.0])
    for i in pick(3):
        df.at[i, "answer_quality_score"] = rng.choice([1.25, 9.1, -0.2])
    for i in pick(3):
        df.at[i, "word_count"] = rng.choice([0, -1])
    log["out_of_range_values"] = 10
    return df, log


ANOMALY_ROWS: list[str] = []


def main():
    RAW.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    provided = pd.read_csv(RAW / "dataset_provided.csv")  # as supplied with the brief, never modified
    assert list(provided.columns) == COLUMNS and len(provided) == 500

    cat = build_catalogue()
    cat.to_csv(HERE / "corpus_catalogue.csv", index=False)

    new, labels = generate(cat, rng, start_chunk=len(provided) + 1)
    ANOMALY_ROWS[:] = labels["chunk_id"].tolist()
    new, issues = inject_quality_issues(new, rng)
    new = new[COLUMNS]
    new.to_csv(RAW / "dataset_generated.csv", index=False)
    labels.to_csv(HERE / "anomaly_labels.csv", index=False)

    raw = pd.concat([provided, new], ignore_index=True)[COLUMNS]
    raw.to_csv(RAW / "dataset_raw.csv", index=False)

    print(f"provided rows : {len(provided)}")
    print(f"generated rows: {len(new)}  (anomalies labelled: {len(labels)} = {len(labels) / len(new):.1%})")
    print(f"raw total     : {len(raw)}")
    print("injected data-quality issues:", issues)
    print(labels["anomaly_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
