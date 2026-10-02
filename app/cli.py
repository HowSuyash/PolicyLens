"""Index PDFs from the command line (same pipeline as the upload endpoint).

    python -m app.cli sample_data/acme_employee_policy_handbook.pdf
    python -m app.cli path/to/folder_of_pdfs --show-chunks
"""
import argparse
import hashlib
import shutil
from pathlib import Path

from . import config
from .ingest import ingest_pdf
from .store import get_store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--show-chunks", action="store_true", help="print detected sections for debugging")
    args = ap.parse_args()

    files = []
    for p in map(Path, args.paths):
        files += sorted(p.glob("*.pdf")) if p.is_dir() else [p]

    for f in files:
        doc_id = hashlib.sha1(f.read_bytes()).hexdigest()[:12]
        dest = config.UPLOAD_DIR / f"{doc_id}.pdf"
        shutil.copy(f, dest)
        chunks, pages = ingest_pdf(str(dest), doc_id)
        get_store().add_document(doc_id, f.name, pages, chunks)
        print(f"Indexed {f.name}: {pages} pages, {len(chunks)} chunks")
        if args.show_chunks:
            for c in chunks:
                print(f"  - p{c.page_start}-{c.page_end} | {c.section} | {len(c.text)} chars")


if __name__ == "__main__":
    main()
