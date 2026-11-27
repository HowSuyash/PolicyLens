"""PDF parsing + structure-aware chunking.

Instead of cutting text every N characters, we detect headings (by font size,
boldness and numbering like "4.2 Eligibility"), keep a heading stack, and chunk
*within* sections. Every chunk remembers:
  - its section path, e.g. "Leave Policy > 4 Maternity Leave > 4.2 Eligibility"
  - the pages it spans
  - the bounding boxes of its paragraphs (used to highlight the exact clause)
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

import pymupdf as fitz

from . import config

# Expand ligatures ("ﬁ" -> "fi") so keyword search and embeddings see normal words.
TEXT_FLAGS = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_LIGATURES
NUMBERED_HEADING = re.compile(r"^(?:section\s+)?(\d+(?:\.\d+)*)[.)]?\s+\S", re.IGNORECASE)


@dataclass
class Unit:
    """A paragraph, table or heading, in reading order."""
    kind: str  # "heading" | "para" | "table"
    text: str
    page: int  # 1-based
    bbox: tuple[float, float, float, float]
    level: int = 0


@dataclass
class Chunk:
    id: str
    text: str
    section: str
    page_start: int
    page_end: int
    boxes: list = field(default_factory=list)  # [[page, x0, y0, x1, y1], ...]

    def metadata(self, doc_id: str, doc_name: str) -> dict:
        return {
            "doc_id": doc_id,
            "doc_name": doc_name,
            "section": self.section,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "boxes": json.dumps(self.boxes),
        }


def _body_font_size(doc: fitz.Document) -> float:
    sizes: Counter = Counter()
    for page in doc:
        for block in page.get_text("dict", flags=TEXT_FLAGS)["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    sizes[round(span["size"], 1)] += len(span["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _heading_level(text: str, size: float, bold: bool, body: float) -> int | None:
    """Return heading level or None if the line is body text.

    0 = document title (much larger font), N = numbered heading depth ("4.2" -> 2),
    1 = larger unnumbered heading, 9 = bold run-in sub-heading (always a leaf).
    """
    t = text.strip()
    if not t or len(t) > 120:
        return None
    m = NUMBERED_HEADING.match(t)
    if t.endswith((".", ",", ";")) and not m:
        return None
    if m:
        if (bold or size > body + 0.5) and len(t) < 100:
            return m.group(1).count(".") + 1
        return None  # numbered list item in body text
    if size >= body + 4:
        return 0
    if size >= body + 1.5:
        return 1
    if bold and len(t) < 80:
        return 9
    return None


def parse_pdf(path: str) -> tuple[list[Unit], int]:
    doc = fitz.open(path)
    body = _body_font_size(doc)
    units: list[Unit] = []

    for pno, page in enumerate(doc, start=1):
        page_units: list[Unit] = []

        # Tables -> markdown, so rows/columns survive into the LLM context.
        table_rects: list[fitz.Rect] = []
        try:
            for tab in page.find_tables().tables:
                rect = fitz.Rect(tab.bbox)
                table_rects.append(rect)
                md = tab.to_markdown().strip()
                if md:
                    page_units.append(Unit("table", md, pno, tuple(rect)))
        except Exception:  # table detection is best-effort
            pass

        for block in page.get_text("dict", flags=TEXT_FLAGS)["blocks"]:
            if block.get("type") != 0:  # skip images
                continue
            brect = fitz.Rect(block["bbox"])
            if any(brect.intersects(r) for r in table_rects):
                continue
            para_lines: list[str] = []
            para_rect: fitz.Rect | None = None

            def flush():
                nonlocal para_lines, para_rect
                if para_lines:
                    text = re.sub(r"-\n(\w)", r"\1", "\n".join(para_lines)).replace("\n", " ")
                    page_units.append(Unit("para", text.strip(), pno, tuple(para_rect)))
                para_lines, para_rect = [], None

            for line in block.get("lines", []):
                text = "".join(s["text"] for s in line["spans"]).strip()
                if not text:
                    continue
                size = max(s["size"] for s in line["spans"])
                bold = all((s["flags"] & 16) or "Bold" in s["font"] for s in line["spans"] if s["text"].strip())
                level = _heading_level(text, size, bold, body)
                lrect = fitz.Rect(line["bbox"])
                if level is not None:
                    flush()
                    page_units.append(Unit("heading", text, pno, tuple(lrect), level))
                else:
                    para_lines.append(text)
                    para_rect = lrect if para_rect is None else para_rect | lrect
            flush()

        page_units.sort(key=lambda u: (round(u.bbox[1]), u.bbox[0]))
        units.extend(page_units)

    return units, doc.page_count


def chunk_units(units: list[Unit], doc_id: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    stack: list[tuple[int, str]] = []
    section_units: list[Unit] = []

    def section_path() -> str:
        return " > ".join(h for _, h in stack) or "(untitled)"

    def emit_section():
        if not section_units:
            return
        path = section_path()
        current: list[Unit] = []
        size = 0
        for u in section_units:
            if current and size + len(u.text) > config.CHUNK_MAX_CHARS:
                _make_chunk(current, path)
                current = current[-config.CHUNK_OVERLAP_UNITS:] if config.CHUNK_OVERLAP_UNITS else []
                size = sum(len(x.text) for x in current)
            current.append(u)
            size += len(u.text)
        _make_chunk(current, path)
        section_units.clear()

    def _make_chunk(us: list[Unit], path: str):
        body = "\n\n".join(u.text for u in us)
        chunks.append(Chunk(
            id=f"{doc_id}:{len(chunks)}",
            # Contextual header: the section path is embedded with the text,
            # so "Eligibility" chunks from different sections stay distinguishable.
            text=f"[{path}]\n{body}",
            section=path,
            page_start=min(u.page for u in us),
            page_end=max(u.page for u in us),
            boxes=[[u.page, *[round(v, 1) for v in u.bbox]] for u in us],
        ))

    for u in units:
        if u.kind == "heading":
            emit_section()
            while stack and stack[-1][0] >= u.level:
                stack.pop()
            stack.append((u.level, u.text))
        else:
            section_units.append(u)
    emit_section()
    return chunks


def ingest_pdf(path: str, doc_id: str) -> tuple[list[Chunk], int]:
    units, pages = parse_pdf(path)
    return chunk_units(units, doc_id), pages
