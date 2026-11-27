"""Vector store (Chroma) + keyword index (BM25) + document registry."""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from functools import lru_cache

import chromadb
from rank_bm25 import BM25Okapi

from . import config

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")  # keeps "4.2", "rs.500"
_STOP = set("a an the of to in on for and or is are be by with as at from that this it its what how does do can i my".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


def embed_passages(texts: list[str]) -> list[list[float]]:
    return embedder().encode(texts, normalize_embeddings=True, batch_size=32).tolist()


def embed_query(text: str) -> list[float]:
    return embedder().encode(config.EMBED_QUERY_PREFIX + text, normalize_embeddings=True).tolist()


class Store:
    def __init__(self):
        self._client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.col = self._client.get_or_create_collection("policy_chunks", metadata={"hnsw:space": "cosine"})
        self._lock = threading.Lock()
        self._rebuild_bm25()

    # ---------- registry ----------
    def list_documents(self) -> list[dict]:
        if config.REGISTRY_PATH.exists():
            return json.loads(config.REGISTRY_PATH.read_text(encoding="utf-8"))
        return []

    def get_document(self, doc_id: str) -> dict | None:
        return next((d for d in self.list_documents() if d["doc_id"] == doc_id), None)

    def _save_registry(self, docs: list[dict]):
        config.REGISTRY_PATH.write_text(json.dumps(docs, indent=2), encoding="utf-8")

    # ---------- write ----------
    def add_document(self, doc_id: str, name: str, pages: int, chunks, fmt: str = "PDF") -> dict:
        with self._lock:
            self.col.delete(where={"doc_id": doc_id})
            if chunks:
                self.col.add(
                    ids=[c.id for c in chunks],
                    documents=[c.text for c in chunks],
                    embeddings=embed_passages([c.text for c in chunks]),
                    metadatas=[c.metadata(doc_id, name) for c in chunks],
                )
            docs = [d for d in self.list_documents() if d["doc_id"] != doc_id]
            entry = {
                "doc_id": doc_id, "name": name, "format": fmt, "pages": pages, "chunks": len(chunks),
                "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            docs.append(entry)
            self._save_registry(docs)
            self._rebuild_bm25()
            return entry

    def delete_document(self, doc_id: str):
        with self._lock:
            self.col.delete(where={"doc_id": doc_id})
            self._save_registry([d for d in self.list_documents() if d["doc_id"] != doc_id])
            self._rebuild_bm25()

    # ---------- read ----------
    def _rebuild_bm25(self):
        data = self.col.get(include=["documents", "metadatas"])
        self._ids = data["ids"]
        self._docs = {i: (t, m) for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])}
        self._bm25 = BM25Okapi([tokenize(t) for t in data["documents"]]) if self._ids else None

    def outline(self, doc_id: str) -> list[dict]:
        """Detected section structure of a document, in reading order."""
        rows = sorted(((int(cid.rsplit(":", 1)[1]), m) for cid, (_, m) in self._docs.items()
                       if m["doc_id"] == doc_id), key=lambda x: x[0])
        sections: list[dict] = []
        for _, m in rows:
            if sections and sections[-1]["section"] == m["section"]:
                sections[-1]["chunks"] += 1
                sections[-1]["page_end"] = max(sections[-1]["page_end"], m["page_end"])
            else:
                sections.append({"section": m["section"], "page_start": m["page_start"],
                                 "page_end": m["page_end"], "chunks": 1})
        return sections

    def get_chunk(self, chunk_id: str) -> dict | None:
        if chunk_id not in self._docs:
            return None
        text, meta = self._docs[chunk_id]
        return {"id": chunk_id, "text": text, **meta}

    def vector_search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[str]:
        if not self._ids:
            return []
        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        res = self.col.query(query_embeddings=[embed_query(query)], n_results=min(k, len(self._ids)), where=where)
        return res["ids"][0]

    def bm25_search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[str]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self._ids, scores), key=lambda x: x[1], reverse=True)
        out = []
        for cid, s in ranked:
            if s <= 0:
                break
            if doc_ids and self._docs[cid][1]["doc_id"] not in doc_ids:
                continue
            out.append(cid)
            if len(out) == k:
                break
        return out


@lru_cache(maxsize=1)
def get_store() -> Store:
    return Store()
