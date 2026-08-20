# config.py — Stroke RAG System  (Phase 1 + Phase 2 + Phase 3)
import os

# ── Ollama / LLM ─────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL_NAME  = os.getenv("LLM_MODEL_NAME", "qwen2.5:7b")

# ── Embedding ─────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"   # DO NOT change without evaluation

# ── ChromaDB ──────────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME    = "stroke_rag_kb"             # actual collection name in the DB

# ── Retrieval ─────────────────────────────────────────────────────────────────
RETRIEVAL_TOP_K_DENSE  = 5    # dense retrieval candidates
RETRIEVAL_TOP_K_SPARSE = 5    # BM25 candidates
CANDIDATE_POOL_SIZE    = 20   # merged candidate pool before reranking
RERANKER_TOP_K         = 3    # final chunks after reranking

# ── Evidence sufficiency gate ─────────────────────────────────────────────────
# Chroma cosine_distance is in [0, 2].  Lower = more similar.
# Queries where ALL retrieved chunks have distance > this threshold
# are treated as having Insufficient Evidence and LLM is NOT called.
# Justification: empirical threshold — in-scope questions score ≤ 0.39
# (worst observed: Q10 at 0.384); out-of-scope queries score > 0.45 in testing.
EVIDENCE_DISTANCE_THRESHOLD = 0.45
MIN_EVIDENCE_TEXT_LENGTH    = 50    # characters; below this = empty / garbage chunk

# ── Reranker ──────────────────────────────────────────────────────────────────
# cross-encoder/ms-marco-MiniLM-L-6-v2 selected because:
#   - Available offline after first download via sentence-transformers
#   - Lightweight (22 M params), runs on CPU in < 1 s for 20 candidates
#   - Strong passage-ranking performance on short QA pairs
#   - Abstraction in retrieval/reranker.py allows swap to Qwen3-Reranker
#     without touching any other module
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── Chunks data (BM25 corpus) ─────────────────────────────────────────────────
CHUNKS_JSONL_PATH = "./data/processed/chunks.jsonl"

# ── Evaluation ────────────────────────────────────────────────────────────────
EVAL_QUESTIONS_PATH = "./evaluation_questions_v2.csv"
EVAL_RESULTS_DIR    = "./eval/results"

# ── Generation ────────────────────────────────────────────────────────────────
LLM_TEMPERATURE     = 0.0    # deterministic; important for reproducibility
LLM_MAX_TOKENS      = 1500
LLM_REQUEST_TIMEOUT = 300    # seconds (allows headroom for cold-loading 7B model)

# ── Evidence Status values (do NOT use "confidence") ─────────────────────────
EVIDENCE_STATUS_STRONG      = "Strong Evidence"
EVIDENCE_STATUS_MODERATE    = "Moderate Evidence"
EVIDENCE_STATUS_LIMITED     = "Limited Evidence"
EVIDENCE_STATUS_INSUFFICIENT = "Insufficient Evidence"

# ── Kept for backward compatibility with Phase 2 notebooks ───────────────────
MIN_CONFIDENCE_THRESHOLD   = 0.50   # legacy alias; kept so old notebooks still import
