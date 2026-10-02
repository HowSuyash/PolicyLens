"""Central configuration. Override any value with an environment variable."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"
REGISTRY_PATH = DATA_DIR / "documents.json"

# --- Local LLM (Ollama) ---
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")  # the evaluated default; bigger/slower: qwen2.5:7b, llama3.1:8b
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", "4096"))  # prompts are ~1k tokens; a bigger window only costs RAM/speed
LLM_KEEP_ALIVE = os.getenv("LLM_KEEP_ALIVE", "60m")  # keep the model in RAM between questions (reloads cost 30s+)

# --- Embeddings / reranker (run locally via sentence-transformers) ---
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")

# --- Chunking ---
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "1200"))
CHUNK_OVERLAP_UNITS = 1  # paragraphs carried over between consecutive chunks of one section

# --- Retrieval ---
CANDIDATES_K = int(os.getenv("CANDIDATES_K", "20"))  # per retriever, before fusion
TOP_N = int(os.getenv("TOP_N", "3"))  # chunks sent to the LLM (3 beat 5 and 1 on accuracy + speed, see README)
RRF_K = 60
# Query understanding (one small LLM call): translate Hindi/Hinglish, resolve follow-ups and add policy
# vocabulary ("pen drive" -> "USB drive"). Hindi/Hinglish and follow-ups always use it; this flag controls
# whether plain English first questions do too.
QUERY_UNDERSTANDING = os.getenv("QUERY_UNDERSTANDING", "1") == "1"
# Only send the LLM chunks scoring at least this fraction of the best chunk's score.
# Irrelevant context slows CPU inference (prompt reading dominates) and invites wrong citations.
CONTEXT_REL_CUTOFF = float(os.getenv("CONTEXT_REL_CUTOFF", "0"))  # 0 = off; 0.1 cut answers short (eval: 94%)
# Reranker relevance (0-1) below which an answer is flagged "low confidence" in the UI.
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0.25"))

for d in (DATA_DIR, UPLOAD_DIR, CHROMA_DIR):
    d.mkdir(parents=True, exist_ok=True)
