"""FastAPI app. Run: uvicorn app.main:app --reload"""
from __future__ import annotations

import hashlib
import json
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pymupdf as fitz
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, conflicts, convert, llm
from .ingest import ingest_pdf
from .rag import answer_stream
from .store import get_store

def _warm_up():
    """Load embedder + reranker at boot so the first question isn't slow."""
    try:
        from .retrieve import reranker
        from .store import embedder
        get_store()
        embedder().encode("warm up")
        reranker().predict([("warm up", "warm up")])
        print("PolicyLens: models loaded, ready.")
    except Exception as e:  # never block startup
        print(f"PolicyLens: warm-up skipped ({e})")
    try:  # load the LLM into RAM too (kept there by LLM_KEEP_ALIVE)
        llm.chat([{"role": "user", "content": "Reply with OK."}])
        print("PolicyLens: LLM loaded.")
    except Exception as e:
        print(f"PolicyLens: LLM not reachable yet ({e})")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="PolicyLens — RAG QA for Policy Documents", lifespan=lifespan)


def _pdf_path(doc_id: str) -> Path:
    return config.UPLOAD_DIR / f"{doc_id}.pdf"


@app.get("/api/health")
def health():
    return {"llm": llm.health(), "documents": len(get_store().list_documents())}


@app.get("/api/documents")
def list_documents():
    return get_store().list_documents()


@app.post("/api/documents")
async def upload(file: UploadFile):
    name = file.filename or ""
    fmt = convert.file_format(name)
    if not fmt:
        raise HTTPException(400, f"Unsupported file type. Upload {convert.SUPPORTED_LABEL}.")
    data = await file.read()
    doc_id = hashlib.sha1(data).hexdigest()[:12]  # same file => same id (dedup)
    try:
        # Word / Markdown / HTML / text are rendered to PDF first, so every format gets
        # the same section detection, page view and clause highlighting.
        pdf = convert.to_pdf(data, name)
    except Exception as e:
        raise HTTPException(422, f"Could not read {fmt} file: {e}")
    path = _pdf_path(doc_id)
    path.write_bytes(pdf)
    try:
        chunks, pages = ingest_pdf(str(path), doc_id)
    except Exception as e:
        path.unlink(missing_ok=True)
        raise HTTPException(422, f"Could not parse {fmt} file: {e}")
    if not chunks:
        path.unlink(missing_ok=True)
        raise HTTPException(422, "No text found. Scanned PDFs need OCR (see README: next steps).")
    conflicts.RESULTS_PATH.unlink(missing_ok=True)  # library changed: old scan is stale
    return get_store().add_document(doc_id, name, pages, chunks, fmt=fmt)


@app.delete("/api/documents/{doc_id}")
def delete(doc_id: str):
    get_store().delete_document(doc_id)
    conflicts.RESULTS_PATH.unlink(missing_ok=True)
    _pdf_path(doc_id).unlink(missing_ok=True)
    return {"deleted": doc_id}


@app.get("/api/documents/{doc_id}/outline")
def outline(doc_id: str):
    if not get_store().get_document(doc_id):
        raise HTTPException(404)
    return get_store().outline(doc_id)


@app.get("/api/documents/{doc_id}/file")
def get_file(doc_id: str):
    path = _pdf_path(doc_id)
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="application/pdf")


@app.get("/api/documents/{doc_id}/pages/{page}.png")
def page_image(doc_id: str, page: int, chunk_id: str | None = None):
    """Render a page, highlighting the exact paragraphs of `chunk_id` on it."""
    path = _pdf_path(doc_id)
    if not path.exists():
        raise HTTPException(404)
    doc = fitz.open(path)
    if not 1 <= page <= doc.page_count:
        raise HTTPException(404, "Page out of range")
    pg = doc[page - 1]
    headers = {"Cache-Control": "max-age=3600"}
    if chunk_id and (chunk := get_store().get_chunk(chunk_id)):
        ys = []
        for p, x0, y0, x1, y1 in json.loads(chunk["boxes"]):
            if p == page:
                annot = pg.add_highlight_annot(fitz.Rect(x0, y0, x1, y1))
                annot.set_colors(stroke=(1.0, 0.85, 0.2))
                annot.update()
                ys += [y0, y1]
        if ys:  # where the highlight sits, as a fraction of page height (UI auto-scrolls to it)
            headers["X-Highlight-Top"] = f"{min(ys) / pg.rect.height:.4f}"
            headers["X-Highlight-Bottom"] = f"{max(ys) / pg.rect.height:.4f}"
    png = pg.get_pixmap(matrix=fitz.Matrix(2, 2), annots=True).tobytes("png")
    return Response(png, media_type="image/png", headers=headers)


class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []
    doc_ids: list[str] | None = None


@app.post("/api/chat")
def chat(req: ChatRequest):
    """Streams newline-delimited JSON events: meta, token..., done (or error)."""
    def gen():
        for event in answer_stream(req.question, req.history, req.doc_ids or None):
            yield json.dumps(event) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/api/conflicts/scan")
def conflicts_scan():
    """Streams NDJSON progress while checking clause pairs across documents for contradictions."""
    def gen():
        try:
            for event in conflicts.scan():
                yield json.dumps(event) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "message": str(e)}) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/api/conflicts")
def conflicts_results():
    return conflicts.last_results()


class Feedback(BaseModel):
    question: str
    answer: str
    rating: int  # 1 = helpful, -1 = not helpful
    comment: str = ""
    sources: list[str] = []


@app.post("/api/feedback")
def feedback(fb: Feedback):
    """Append to data/feedback.jsonl; failures here are future eval cases."""
    record = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fb.model_dump()}
    with open(config.DATA_DIR / "feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return {"ok": True}


@app.get("/api/eval")
def eval_results():
    path = config.BASE_DIR / "eval" / "results.json"
    if not path.exists():
        return {"available": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("details", None)
    return {"available": True, "threshold": config.MIN_RELEVANCE, "generated_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
            .isoformat(timespec="minutes"), **data}


app.mount("/", StaticFiles(directory=config.BASE_DIR / "static", html=True), name="static")
