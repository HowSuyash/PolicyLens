"""Checks that every supported format (PDF, Word, Markdown, HTML, TXT) is parsed into
the right sections and that retrieval finds the right clause in a Word document.

    python -m tests.test_formats        (also works with pytest)

Runs against a temporary data folder, so your real library is not touched.
The first run downloads the embedding and reranker models if they are missing.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="policylens_test_"))
os.environ["DATA_DIR"] = str(_TMP)  # must be set before app.config is imported

from app import convert  # noqa: E402
from app.ingest import ingest_pdf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DOCX = ROOT / "sample_data" / "acme_it_asset_and_data_protection_policy.docx"

MARKDOWN = """# Visitor Policy

## 1 Registration
All visitors must register at reception and wear a visitor badge at all times.

## 2 Escort Rules
### 2.1 Restricted Areas
Visitors may enter the server room only with an escort from IT.

| Area | Escort needed |
|---|---|
| Lobby | No |
| Server room | Yes |
"""

HTML = """<html><head><title>x</title><style>body{color:red}</style>
<script>var secret = "do not index";</script></head>
<body><nav>Home | About</nav>
<h1>Canteen Rules</h1>
<h2>1 Timings</h2><p>Lunch is served from 12:30 to 14:30 on working days.</p>
<h2>2 Payment</h2><div>Meals are paid through the employee ID card wallet.</div>
<footer>Copyright</footer></body></html>"""

TEXT = """PARKING GUIDELINES

1 Allocation
Two-wheeler parking is free for all employees.
Car parking slots are allocated by seniority.

2 Visitors
Visitor cars must park in the P2 basement.
"""


def _sections(data: bytes, name: str) -> list[str]:
    pdf = _TMP / f"{name}.pdf"
    pdf.write_bytes(convert.to_pdf(data, name))
    chunks, _ = ingest_pdf(str(pdf), name)
    return [c.section for c in chunks], chunks


def test_markdown():
    sections, chunks = _sections(MARKDOWN.encode(), "visitors.md")
    assert any(s.endswith("2.1 Restricted Areas") for s in sections), sections
    assert "|Server room|Yes|" in "".join(c.text for c in chunks)  # table kept as markdown


def test_html_drops_scripts_and_navigation():
    sections, chunks = _sections(HTML.encode(), "canteen.html")
    text = " ".join(c.text for c in chunks)
    assert "do not index" not in text and "Home | About" not in text and "color:red" not in text
    assert any(s.endswith("2 Payment") for s in sections), sections
    assert "employee ID card wallet" in text


def test_plain_text():
    sections, _ = _sections(TEXT.encode(), "parking.txt")
    assert any(s.endswith("1 Allocation") for s in sections), sections
    assert any(s.endswith("2 Visitors") for s in sections), sections


def test_word_structure():
    if not DOCX.exists():
        import runpy
        runpy.run_path(str(ROOT / "sample_data" / "make_sample_docx.py"), run_name="__main__")
    sections, chunks = _sections(DOCX.read_bytes(), DOCX.name)
    assert any(s.endswith("1 Laptop and Asset Issue > 1.3 Damage and Loss") for s in sections), sections
    table = next(c for c in chunks if c.section.endswith("1.2 Standard Configurations"))
    assert "|Laptop (engineering)|32 GB RAM, 1 TB SSD|Every 3 years|" in table.text
    assert "ﬁ" not in " ".join(c.text for c in chunks)  # ligatures expanded


def test_unsupported_type():
    for bad in ("notes.doc", "sheet.xlsx", "noext"):
        try:
            convert.to_pdf(b"x", bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} should be rejected")


def test_word_retrieval():
    """Index the Word policy and check that questions land on the right clause."""
    from app.retrieve import retrieve
    from app.store import get_store

    data = DOCX.read_bytes()
    pdf = _TMP / "docx.pdf"
    pdf.write_bytes(convert.to_pdf(data, DOCX.name))
    chunks, pages = ingest_pdf(str(pdf), "docxtest")
    get_store().add_document("docxtest", DOCX.name, pages, chunks, fmt="Word")
    cases = {
        "How long is CCTV footage kept?": "3.1 Retention Periods",
        "What do I pay if I damage my laptop through negligence?": "1.3 Damage and Loss",
        "How often are engineering laptops replaced?": "1.2 Standard Configurations",
        "Can restricted data be sent to a personal email address?": "2.2 Handling Restricted Data",
        "Who handles a request to delete my personal data?": "3.2 Personal Data Requests",
    }
    misses = []
    for q, expected in cases.items():
        top = retrieve(q, top_n=1, doc_ids=["docxtest"])[0]
        if not top["section"].endswith(expected):
            misses.append((q, expected, top["section"]))
    assert not misses, misses


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:  # report every test, not just the first failure
            failed += 1
            print(f"FAIL  {t.__name__}: {e!r}")
    shutil.rmtree(_TMP, ignore_errors=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
