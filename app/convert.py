"""Turn Word, Markdown, HTML and plain-text files into PDF, so every format goes
through the same structure-aware pipeline (headings, chunking, page view with
clause highlighting) as a native PDF.

    Word (.docx) -> HTML (headings, lists, tables, bold) -> PDF
    Markdown     -> HTML -> PDF
    HTML         -> cleaned HTML (scripts, styles, navigation dropped) -> PDF
    Plain text   -> HTML (numbered / ALL-CAPS lines become headings) -> PDF

The HTML is laid out on A4 pages with PyMuPDF's Story engine. Heading sizes are
chosen so `ingest._heading_level` recognises them: h1 = document title,
h2 = section, h3-h6 = bold sub-heading.
"""
from __future__ import annotations

import html as htmllib
import io
import re
from html.parser import HTMLParser
from pathlib import Path

import pymupdf as fitz

FORMATS = {
    ".pdf": "PDF",
    ".docx": "Word",
    ".txt": "TXT",
    ".md": "Markdown",
    ".markdown": "Markdown",
    ".html": "HTML",
    ".htm": "HTML",
}
SUPPORTED_LABEL = "PDF, Word (.docx), Markdown, HTML or plain text"

_CSS = """
* { font-family: sans-serif; }
body { font-size: 10.5pt; line-height: 1.4; }
h1 { font-size: 20pt; font-weight: bold; margin: 0 0 10pt 0; }
h2 { font-size: 15pt; font-weight: bold; margin: 14pt 0 6pt 0; }
h3, h4, h5, h6 { font-size: 11.5pt; font-weight: bold; margin: 10pt 0 4pt 0; }
p, li { margin: 0 0 6pt 0; }
table { border-collapse: collapse; margin: 4pt 0 8pt 0; }
th, td { border: 0.6pt solid #888; padding: 3pt 5pt; font-size: 9.5pt; vertical-align: top; }
th { font-weight: bold; }
pre { font-family: monospace; font-size: 9pt; }
"""


def file_format(filename: str) -> str | None:
    """"Word", "PDF", ... or None if the extension isn't supported."""
    return FORMATS.get(Path(filename).suffix.lower())


def to_pdf(data: bytes, filename: str) -> bytes:
    """PDF bytes for any supported file. Raises ValueError for unsupported or empty files."""
    ext = Path(filename).suffix.lower()
    if ext not in FORMATS:
        raise ValueError(f"Unsupported file type '{ext or filename}'. Use {SUPPORTED_LABEL}.")
    if ext == ".pdf":
        return data
    title = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    if ext == ".docx":
        body = docx_to_html(data)
    elif ext in (".md", ".markdown"):
        body = markdown_to_html(_decode(data))
    elif ext in (".html", ".htm"):
        body = clean_html(_decode(data))
    else:
        body = text_to_html(_decode(data))
    if not re.sub(r"<[^>]+>", "", body).strip():
        raise ValueError("The file contains no text.")
    if "<h1" not in body:  # give every document a title, like a PDF cover line
        body = f"<h1>{htmllib.escape(title)}</h1>\n{body}"
    return html_to_pdf(body)


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _esc(s: str) -> str:
    return htmllib.escape(s, quote=False)


# ---------------------------------------------------------------- Word

def docx_to_html(data: bytes) -> str:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = docx.Document(io.BytesIO(data))
    except Exception as e:  # .doc renamed to .docx, corrupt zip, ...
        raise ValueError(f"Not a valid Word (.docx) file ({e}). Old .doc files must be saved as .docx.") from e

    out: list[str] = []
    open_list: str | None = None

    def close_list():
        nonlocal open_list
        if open_list:
            out.append(f"</{open_list}>")
            open_list = None

    def runs_html(p: Paragraph) -> str:
        parts = []
        for r in p.runs:
            t = _esc(r.text)
            if t and r.bold:
                t = f"<b>{t}</b>"
            parts.append(t)
        return "".join(parts).replace("\n", "<br/>") or _esc(p.text)

    for el in doc.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(el, doc)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name if p.style is not None else "").lower()
            if style == "title":
                close_list()
                out.append(f"<h1>{_esc(text)}</h1>")
            elif style.startswith("heading"):
                close_list()
                m = re.search(r"\d+", style)
                level = min(int(m.group()) if m else 1, 4) + 1  # Heading 1 -> h2
                out.append(f"<h{level}>{_esc(text)}</h{level}>")
            elif "list" in style or p._p.pPr is not None and p._p.pPr.numPr is not None:
                kind = "ol" if "number" in style else "ul"
                if open_list != kind:
                    close_list()
                    out.append(f"<{kind}>")
                    open_list = kind
                out.append(f"<li>{runs_html(p)}</li>")
            else:
                close_list()
                out.append(f"<p>{runs_html(p)}</p>")
        elif tag == "tbl":
            close_list()
            table = Table(el, doc)
            rows = []
            for i, row in enumerate(table.rows):
                cell_tag = "th" if i == 0 else "td"
                cells = "".join(f"<{cell_tag}>{_esc(c.text.strip())}</{cell_tag}>" for c in row.cells)
                rows.append(f"<tr>{cells}</tr>")
            out.append("<table>" + "".join(rows) + "</table>")
    close_list()
    return "\n".join(out)


# ---------------------------------------------------------------- Markdown / HTML

def markdown_to_html(text: str) -> str:
    import markdown
    return clean_html(markdown.markdown(text, extensions=["tables", "sane_lists"]))


class _Cleaner(HTMLParser):
    """Keeps only structural tags the PDF layout engine handles; drops scripts,
    styles, navigation, forms and attributes."""
    KEEP = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "ul", "ol", "li", "table", "thead",
            "tbody", "tr", "th", "td", "b", "strong", "i", "em", "br", "pre", "code", "blockquote"}
    SKIP = {"script", "style", "nav", "header", "footer", "noscript", "form", "svg", "template", "head", "button"}
    BLOCK = {"div", "section", "article", "main", "dd", "dt"}  # unwrap into paragraphs
    VOID = {"br"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif self.skip:
            return
        elif tag in self.KEEP:
            self.out.append(f"<{tag}/>" if tag in self.VOID else f"<{tag}>")
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif self.skip:
            return
        elif tag in self.KEEP and tag not in self.VOID:
            self.out.append(f"</{tag}>")
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(_esc(data))


def clean_html(raw: str) -> str:
    c = _Cleaner()
    c.feed(raw)
    c.close()
    html = "".join(c.out)
    # Bare text left between block tags (from unwrapped <div>s) becomes paragraphs.
    parts = re.split(r"(<(?:h\d|p|ul|ol|table|pre|blockquote)>.*?</(?:h\d|p|ul|ol|table|pre|blockquote)>)", html, flags=re.S)
    out = []
    for part in parts:
        if re.match(r"<(h\d|p|ul|ol|table|pre|blockquote)>", part):
            out.append(part)
        else:
            out += [f"<p>{t.strip()}</p>" for t in re.split(r"\n\s*\n|\n", part) if t.strip()]
    return "\n".join(out)


# ---------------------------------------------------------------- plain text

_NUMBERED = re.compile(r"^(?:section\s+|article\s+|chapter\s+)?\d+(?:\.\d+)*[.)]?\s+\S", re.IGNORECASE)
_ITEM = re.compile(r"^([-*•]|\(?[a-z0-9]{1,3}[.)])\s+", re.IGNORECASE)
_BULLET = re.compile(r"^[-*•]\s+")


def text_to_html(text: str) -> str:
    """Blank-line separated paragraphs; short numbered or ALL-CAPS lines are headings."""
    out = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = [l.strip() for l in block.split("\n") if l.strip()]
        if not lines:
            continue
        first = lines[0]
        is_heading = len(first) < 90 and not first.endswith((".", ",", ";", ":")) and (
            _NUMBERED.match(first) or (first.isupper() and len(first.split()) <= 10))
        if is_heading:
            depth = first.split()[0].rstrip(".)").count(".") if _NUMBERED.match(first) else 0
            out.append(f"<h{3 if depth else 2}>{_esc(first)}</h{3 if depth else 2}>")
            lines = lines[1:]
        if lines and all(_ITEM.match(l) for l in lines):
            items = (_esc(_BULLET.sub("", l)) for l in lines)  # keep "(a)" / "1." markers, drop bullets
            out.append("<ul>" + "".join(f"<li>{t}</li>" for t in items) + "</ul>")
        elif lines:
            out.append(f"<p>{_esc(' '.join(lines))}</p>")
    return "\n".join(out)


# ---------------------------------------------------------------- layout

def html_to_pdf(body: str) -> bytes:
    story = fitz.Story(html=f"<body>{body}</body>", user_css=_CSS)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    page = fitz.paper_rect("a4")
    frame = page + (56, 56, -56, -56)
    more = True
    while more:
        dev = writer.begin_page(page)
        more, _ = story.place(frame)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return buf.getvalue()
