"""Index documents from the command line (same pipeline as the upload endpoint).
Supports PDF, Word (.docx), Markdown, HTML and plain text.

    python -m app.cli sample_data/acme_employee_policy_handbook.pdf
    python -m app.cli sample_data/acme_it_asset_and_data_protection_policy.docx
    python -m app.cli path/to/folder --show-chunks
"""
import argparse
import hashlib
from pathlib import Path

from . import config, convert
from .ingest import ingest_pdf
from .store import get_store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--show-chunks", action="store_true", help="print detected sections for debugging")
    args = ap.parse_args()

    files = []
    for p in map(Path, args.paths):
        files += sorted(x for x in p.iterdir() if convert.file_format(x.name)) if p.is_dir() else [p]

    for f in files:
        fmt = convert.file_format(f.name)
        if not fmt:
            print(f"Skipped {f.name}: unsupported type (use {convert.SUPPORTED_LABEL})")
            continue
        data = f.read_bytes()
        doc_id = hashlib.sha1(data).hexdigest()[:12]
        dest = config.UPLOAD_DIR / f"{doc_id}.pdf"
        dest.write_bytes(convert.to_pdf(data, f.name))
        chunks, pages = ingest_pdf(str(dest), doc_id)
        get_store().add_document(doc_id, f.name, pages, chunks, fmt=fmt)
        print(f"Indexed {f.name} ({fmt}): {pages} pages, {len(chunks)} chunks")
        if args.show_chunks:
            for c in chunks:
                print(f"  - p{c.page_start}-{c.page_end} | {c.section} | {len(c.text)} chars")


if __name__ == "__main__":
    main()
