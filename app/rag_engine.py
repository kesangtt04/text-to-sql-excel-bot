"""2-Layer RAG Engine for taught Q&A retrieval and answer generation.

Layer 1: Pure embedding similarity using OpenAI text-embedding-3-small
Layer 2: LLM generates SQL using top-5 Q&A as examples + schema knowledge
"""

import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


def _safe_stdout_reconfigure() -> None:
    """Ensure UTF-8 console output on Windows without crashing."""
    try:
        stream = getattr(sys, "stdout", None)
        if stream and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
        err_stream = getattr(sys, "stderr", None)
        if err_stream and hasattr(err_stream, "reconfigure"):
            err_stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


_safe_stdout_reconfigure()


# ─── Config ───────────────────────────────────────────────────────────────────

LAYER2_MIN_SCORE = float(os.getenv("RAG_LAYER2_MIN_SCORE", "0.3"))
LAYER2_DIRECT_USE_SCORE = float(os.getenv("RAG_DIRECT_USE_SCORE", "0.85"))
LAYER2_TOP_K = int(os.getenv("RAG_TOP_K", "5"))

# ─── Hybrid Search Config ─────────────────────────────────────────────────────
# BM25 parameters
_BM25_K1 = float(os.getenv("BM25_K1", "1.5"))
_BM25_B = float(os.getenv("BM25_B", "0.75"))
_BM25_AVGDL = 50  # Default average document length for Vietnamese text

# Cross-encoder model (ms-marco models work well for Vietnamese)
_CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Weights for hybrid retrieval score
_HYBRID_WEIGHTS = {
    "bi_encoder": float(os.getenv("HYBRID_BI_ENCODER_WEIGHT", "0.30")),
    "bm25": float(os.getenv("HYBRID_BM25_WEIGHT", "0.25")),
    "cross_encoder": float(os.getenv("HYBRID_CROSS_ENCODER_WEIGHT", "0.45")),
}
# Ensure weights sum to 1.0
_total_weight = sum(_HYBRID_WEIGHTS.values())
if _total_weight > 0:
    _HYBRID_WEIGHTS = {k: v / _total_weight for k, v in _HYBRID_WEIGHTS.items()}

# Weights for final score (metadata + retrieval)
_RERANK_WEIGHTS = {
    "bi_encoder_score": 0.15,
    "bm25_score": 0.10,
    "cross_encoder_score": 0.25,  # Cross-encoder is most accurate
    "fuzzy_score": 0.05,
    "intent_score": 0.17,
    "metric_score": 0.13,
    "entity_role_score": 0.05,
    "time_pattern_score": 0.10,
}
# Sum of retrieval weights should be ~0.55, metadata ~0.45


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class RAGCandidate:
    """A candidate Q&A from Layer 1 retrieval."""
    qa_id: str
    question: str
    question_norm: str
    sql: str
    table_name: str | None
    rating: float
    verified: bool
    usage_count: int
    embedding: list[float]
    keywords: list[tuple[str, float]]

    # Scores computed during retrieval (hybrid)
    bi_encoder_score: float = 0.0  # Cosine similarity (bi-encoder)
    bm25_score: float = 0.0        # BM25 score
    cross_encoder_score: float = 0.0  # Cross-encoder score
    fuzzy_score: float = 0.0
    hybrid_score: float = 0.0  # Combined retrieval score
    matched_keywords: list[str] = field(default_factory=list)
    keyword_score: float = 0.0
    table_score: float = 0.0
    intent_score: float = 0.0
    metric_score: float = 0.0
    entity_role_score: float = 0.0
    time_pattern_score: float = 0.0
    sql_pattern_score: float = 0.0
    final_score: float = 0.0
    debug_reason: str = ""
    score_breakdown: dict = field(default_factory=dict)
    intent: str = "unknown"
    metric: str = "unknown"
    entity_values: list[str] = field(default_factory=list)
    entity_columns: list[str] = field(default_factory=list)
    entity_roles: list[str] = field(default_factory=list)
    time_grain: str = "none"
    time_pattern: str = "none"
    has_month_filter: bool = False
    has_year_filter: bool = False
    top_n: int | None = None
    sql_pattern: str = "unknown"
    used_columns: list[str] = field(default_factory=list)
    business_rules: list[str] = field(default_factory=list)

    def quality_score(self) -> float:
        """Compute normalized quality score from metadata.

        Returns a score in [0, 1] based on verified, usage_count, and rating.
        This is kept SEPARATE from embedding_score to avoid contaminating
        semantic ranking with metadata quality.
        """
        # Verified: strongly positive signal
        base = 0.7 if self.verified else 0.0

        # Usage bonus: proven in production (diminishing returns, capped)
        usage_bonus = min(self.usage_count * 0.05, 0.2)

        # Rating bonus: user feedback quality
        rating_bonus = (self.rating - 0.5) * 0.2

        return max(0.0, min(1.0, base + usage_bonus + rating_bonus))

    @property
    def embedding_score(self) -> float:
        """Backward compatibility alias for bi_encoder_score."""
        return self.bi_encoder_score

    def to_dict(self) -> dict:
        return {
            "qa_id": self.qa_id,
            "question": self.question,
            "question_norm": self.question_norm,
            "sql": self.sql,
            "table_name": self.table_name,
            "rating": self.rating,
            "verified": self.verified,
            "usage_count": self.usage_count,
            "bi_encoder_score": round(self.bi_encoder_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "cross_encoder_score": round(self.cross_encoder_score, 4),
            "fuzzy_score": round(self.fuzzy_score, 4),
            "hybrid_score": round(self.hybrid_score, 4),
            "final_score": round(self.final_score or self.hybrid_score, 4),
            "matched_keywords": self.matched_keywords,
            "quality_score": round(self.quality_score(), 4),
            "score_breakdown": self.score_breakdown,
            "metadata": {
                "intent": self.intent,
                "metric": self.metric,
                "entity_values": self.entity_values,
                "entity_columns": self.entity_columns,
                "entity_roles": self.entity_roles,
                "time_grain": self.time_grain,
                "time_pattern": self.time_pattern,
                "has_month_filter": self.has_month_filter,
                "has_year_filter": self.has_year_filter,
                "top_n": self.top_n,
                "sql_pattern": self.sql_pattern,
                "used_columns": self.used_columns,
                "business_rules": self.business_rules,
            },
        }


@dataclass
class Layer2Result:
    """Result from Layer 2: LLM generates SQL using top-5 Q&A as examples + schema."""
    candidates: list[RAGCandidate]  # top-5 Q&A from Layer 1
    confidence: float
    reasoning: str
    generated_sql: str | None  # NEW SQL generated from examples + schema
    fallback_to_llm: bool = False

    def to_dict(self) -> dict:
        return {
            "candidates": [
                {
                    "qa_id": c.qa_id,
                    "question": c.question,
                    "sql": c.sql,
                    "hybrid_score": round(c.hybrid_score, 4),
                }
                for c in self.candidates
            ],
            "confidence": round(self.confidence, 4),
            "reasoning": self.reasoning,
            "generated_sql": self.generated_sql,
            "fallback_to_llm": self.fallback_to_llm,
        }


# ─── Layer 1: Hybrid Retrieval (BM25 + Bi-Encoder + Cross-Encoder) ─────────────

def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    return dot / (norm_a * norm_b)


# ─── BM25 Implementation ────────────────────────────────────────────────────────

class _BM25:
    """BM25 scorer for Vietnamese text retrieval."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = 0
        self.avgdl = 0.0
        self.doc_freqs: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.doc_len: list[int] = []
        self.corpus: list[list[str]] = []

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text for BM25."""
        from app.text_normalizer import normalize_text
        norm = normalize_text(text or "")
        tokens = re.findall(r"[\w]+", norm)
        return [t for t in tokens if len(t) >= 2 and t not in _STOPWORDS]

    def fit(self, corpus: list[str]) -> None:
        """Build BM25 index from corpus of documents."""
        self.corpus_size = len(corpus)
        self.corpus = [self._tokenize(doc) for doc in corpus]
        self.doc_len = [len(doc) for doc in self.corpus]
        self.avgdl = sum(self.doc_len) / max(self.corpus_size, 1)

        # Calculate document frequencies
        for doc in self.corpus:
            seen = set()
            for word in doc:
                if word not in seen:
                    self.doc_freqs[word] = self.doc_freqs.get(word, 0) + 1
                    seen.add(word)

        # Calculate IDF
        for word, freq in self.doc_freqs.items():
            self.idf[word] = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1)

    def score(self, query: str, doc_idx: int) -> float:
        """Score a document against a query."""
        if doc_idx >= len(self.corpus) or self.avgdl == 0:
            return 0.0

        doc = self.corpus[doc_idx]
        doc_len = self.doc_len[doc_idx]
        query_tokens = self._tokenize(query)

        score = 0.0
        for term in query_tokens:
            if term not in self.idf:
                continue
            idf = self.idf[term]

            # Term frequency in document
            tf = doc.count(term)
            if tf == 0:
                continue

            # BM25 formula
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
            score += idf * numerator / denominator

        return score

    def score_all(self, query: str) -> list[float]:
        """Score all documents against a query."""
        return [self.score(query, i) for i in range(self.corpus_size)]

    def score_batch(self, query: str, doc_indices: list[int]) -> list[float]:
        """Score specific documents against a query."""
        return [self.score(query, i) for i in doc_indices]


import math
_bm25_index: _BM25 | None = None
_bm25_corpus_ids: list[str] = []


def _get_bm25_index() -> _BM25:
    """Get or create global BM25 index."""
    global _bm25_index, _bm25_corpus_ids
    return _bm25_index


def _build_bm25_index(candidates: list) -> _BM25:
    """Build BM25 index from candidates."""
    global _bm25_index, _bm25_corpus_ids

    bm25 = _BM25(k1=_BM25_K1, b=_BM25_B)
    corpus = [c.question_norm or c.question for c in candidates]
    _bm25_corpus_ids = [c.id for c in candidates]
    bm25.fit(corpus)
    _bm25_index = bm25
    return bm25


def _normalize_bm25_scores(scores: list[float]) -> list[float]:
    """Normalize BM25 scores to [0, 1] range."""
    if not scores:
        return []
    max_score = max(scores)
    min_score = min(scores)
    if max_score == min_score:
        return [0.5] * len(scores)
    return [(s - min_score) / (max_score - min_score) for s in scores]


# ─── Cross-Encoder Implementation ───────────────────────────────────────────────

_cross_encoder_model = None
_cross_encoder_device = None


def _get_cross_encoder_model():
    """Load cross-encoder model lazily."""
    global _cross_encoder_model, _cross_encoder_device

    if _cross_encoder_model is not None:
        return _cross_encoder_model

    try:
        from sentence_transformers import CrossEncoder
        import torch

        _cross_encoder_model = CrossEncoder(
            _CROSS_ENCODER_MODEL,
            max_length=512,
            device=_cross_encoder_device or ("cuda" if torch.cuda.is_available() else "cpu"),
        )
        logger.info(f"[CROSS_ENCODER] Loaded model: {_CROSS_ENCODER_MODEL}")
        return _cross_encoder_model
    except ImportError:
        logger.warning("[CROSS_ENCODER] sentence-transformers not installed. Install with: pip install sentence-transformers")
        return None
    except Exception as e:
        logger.warning(f"[CROSS_ENCODER] Failed to load model: {e}")
        return None


def _cross_encoder_score_pairs(query: str, questions: list[str], batch_size: int = 32) -> list[float]:
    """Compute cross-encoder similarity scores for multiple question pairs."""
    model = _get_cross_encoder_model()
    if model is None:
        return [0.0] * len(questions)

    try:
        # Create pairs: (query, candidate_question)
        pairs = [(query, q) for q in questions]

        # Predict scores in batches
        scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)

        # Convert to list and normalize to [0, 1]
        if isinstance(scores, np.ndarray):
            scores = scores.tolist()
        elif hasattr(scores, 'tolist'):
            scores = scores.tolist()

        # Normalize using sigmoid (cross-encoder outputs raw logits)
        normalized = [1 / (1 + math.exp(-s)) for s in scores]
        return normalized
    except Exception as e:
        logger.warning(f"[CROSS_ENCODER] Scoring failed: {e}")
        return [0.0] * len(questions)


def _is_nonzero_vector(vec: list[float]) -> bool:
    """Check if a vector has meaningful values (not all zeros)."""
    if not vec or len(vec) < 10:
        return False
    return any(abs(x) > 1e-6 for x in vec)


_TIME_TOKENS = {"nam", "thang", "ngay", "quy", "tuan"}

_BASE_STOPWORDS = {
    "la", "cua", "co", "voi", "va", "trong", "theo", "moi",
    "bao", "tinh", "chi", "het", "tat", "ca", "cho", "toi",
    "xem", "hay", "hoi", "ve",
    "khong", "dau", "ra", "di", "len", "xuong",
    "nao", "nhung", "cung", "nay", "khi", "neu",
    "thi", "sau", "truoc", "luc", "cach",
}

_STOPWORDS = _BASE_STOPWORDS | _TIME_TOKENS


def _tokens(text: str, *, keep_time_tokens: bool = True) -> set[str]:
    from app.text_normalizer import normalize_text
    norm = normalize_text(text or "")
    stopwords = _BASE_STOPWORDS if keep_time_tokens else _STOPWORDS
    return {t for t in re.findall(r"[\w]+", norm) if t not in stopwords and len(t) >= 2}


def _detect_time_pattern(question: str, meta: dict | None = None) -> str:
    from app.text_normalizer import normalize_text

    q_norm = normalize_text(question or "")
    meta = meta or {}
    time_grain = meta.get("time_grain", "none")

    if re.search(r"\bthang\s+\d{1,2}\b", q_norm):
        return "specific_month"
    if re.search(r"\bnam\s+20\d{2}\b", q_norm) and time_grain == "year":
        return "specific_year"
    if any(phrase in q_norm for phrase in ("qua cac thang", "cac thang", "theo thang", "tung thang", "moi thang")):
        return "monthly_series"
    if any(phrase in q_norm for phrase in ("qua cac nam", "theo nam", "tung nam", "moi nam")):
        return "yearly_series"
    if any(phrase in q_norm for phrase in ("qua cac ngay", "theo ngay", "tung ngay", "moi ngay")):
        return "daily_series"
    if meta.get("has_month_filter"):
        return "specific_month"
    if meta.get("has_year_filter"):
        return "specific_year"
    return "none"


def _overlap_score(a: list | set, b: list | set) -> float:
    sa, sb = set(a or []), set(b or [])
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(len(sa), len(sb), 1)


def _metadata_score(query_meta: dict, qa, table_name: str | None) -> dict:
    table_score = 1.0 if table_name and qa.table_name == table_name else (0.7 if qa.table_name is None else 0.0)

    q_intent = query_meta.get("intent", "unknown")
    c_intent = getattr(qa, "intent", "unknown") or "unknown"
    if q_intent == c_intent and q_intent != "unknown":
        intent_score = 1.0
    elif q_intent == "breakdown" and c_intent in {"breakdown", "revenue", "order_count", "quantity_sold"}:
        intent_score = 0.85
    elif q_intent == "distinct_list" and c_intent in {"lookup", "distinct_list"}:
        intent_score = 0.7
    elif q_intent in {"revenue", "quantity_sold", "order_count"} and c_intent == "top_ranking":
        intent_score = 0.4
    else:
        intent_score = 0.0

    q_metric = query_meta.get("metric", "unknown")
    c_metric = getattr(qa, "metric", "unknown") or "unknown"
    if q_metric == c_metric and q_metric != "unknown":
        metric_score = 1.0
    elif q_metric in {"sum_revenue", "count_orders", "sum_quantity"} and c_metric in {"sum_revenue", "count_orders", "sum_quantity"}:
        metric_score = 0.0
    else:
        metric_score = 0.0

    entity_role_score = _overlap_score(query_meta.get("entity_roles", []), getattr(qa, "entity_roles", []))

    q_time_pattern = query_meta.get("time_pattern", "none")
    c_time_pattern = getattr(qa, "time_pattern", "none") or "none"
    q_time_grain = query_meta.get("time_grain", "none")
    c_time_grain = getattr(qa, "time_grain", "none") or "none"
    if q_time_pattern == c_time_pattern and q_time_pattern != "none":
        time_score = 1.0
    elif q_time_grain == c_time_grain and q_time_grain != "none":
        if {q_time_pattern, c_time_pattern} <= {"specific_month", "monthly_series"}:
            time_score = 0.92
        elif {q_time_pattern, c_time_pattern} <= {"specific_year", "yearly_series"}:
            time_score = 0.88
        elif bool(query_meta.get("has_month_filter")) == bool(getattr(qa, "has_month_filter", False)) and query_meta.get("has_month_filter"):
            time_score = 0.8
        elif bool(query_meta.get("has_year_filter")) == bool(getattr(qa, "has_year_filter", False)) and query_meta.get("has_year_filter"):
            time_score = 0.65
        else:
            time_score = 0.45
    else:
        time_score = 0.0

    sql_pattern_score = 1.0 if (
        query_meta.get("sql_pattern")
        and query_meta.get("sql_pattern") == getattr(qa, "sql_pattern", None)
        and query_meta.get("sql_pattern") != "unknown"
    ) else 0.0

    return {
        "table_score": table_score,
        "intent_score": intent_score,
        "metric_score": metric_score,
        "entity_role_score": entity_role_score,
        "time_pattern_score": time_score,
        "sql_pattern_score": sql_pattern_score,
    }


def _build_debug_reason(score_breakdown: dict, meta_scores: dict) -> str:
    """Build a human-readable reason why this candidate was ranked this way."""
    reasons = []

    # Cross-encoder is most important
    if score_breakdown.get("cross_encoder_score", 0) >= 0.7:
        reasons.append("cross_encoder cao")
    elif score_breakdown.get("cross_encoder_score", 0) < 0.3:
        reasons.append("cross_encoder thap")

    # Bi-encoder secondary
    if score_breakdown.get("bi_encoder_score", 0) >= 0.7:
        reasons.append("bi_encoder cao")
    elif score_breakdown.get("bi_encoder_score", 0) < 0.3:
        reasons.append("bi_encoder thap")

    # BM25
    if score_breakdown.get("bm25_score", 0) >= 0.6:
        reasons.append(f"bm25={score_breakdown.get('bm25_score', 0):.2f}")

    # Metadata
    if meta_scores.get("intent_score", 0) >= 0.85:
        reasons.append(f"intent={meta_scores.get('intent_score', 0):.2f}")
    if meta_scores.get("metric_score", 0) >= 0.85:
        reasons.append(f"metric={meta_scores.get('metric_score', 0):.2f}")
    elif meta_scores.get("metric_score", 0) == 0:
        reasons.append("metric khac")
    if meta_scores.get("time_pattern_score", 0) >= 0.8:
        reasons.append(f"time_pattern={meta_scores.get('time_pattern_score', 0):.2f}")
    elif meta_scores.get("time_pattern_score", 0) == 0:
        reasons.append("time_pattern khac")
    if meta_scores.get("entity_role_score", 0) >= 0.5:
        reasons.append(f"entity_role={meta_scores.get('entity_role_score', 0):.2f}")
    if not reasons:
        reasons.append("diem thap chung")
    return "; ".join(reasons)


def _debug_retrieval(
    question: str,
    query_meta: dict,
    initial_pool: list[RAGCandidate],
    final_top: list[RAGCandidate],
    use_real_embedding: bool,
    dedup_debug: dict | None = None,
) -> dict:
    """Build a debug dict explaining why top candidates were chosen."""
    return {
        "question": question,
        "use_embedding": use_real_embedding,
        "query_metadata": {
            "intent": query_meta.get("intent"),
            "metric": query_meta.get("metric"),
            "time_grain": query_meta.get("time_grain"),
            "time_pattern": query_meta.get("time_pattern"),
            "entity_roles": query_meta.get("entity_roles"),
            "has_month_filter": query_meta.get("has_month_filter"),
        },
        "initial_pool_raw_top5": [
            {
                "qa_id": c.qa_id,
                "question": c.question,
                "question_norm": c.question_norm,
                "hybrid_score": round(c.hybrid_score, 4),
                "final_score": round(c.final_score, 4),
            }
            for c in initial_pool[:5]
        ],
        "dedup": dedup_debug or {
            "initial_candidate_count": len(initial_pool),
            "returned_candidate_count": len(final_top),
            "dropped_duplicate_count": 0,
            "dropped_by_reason": {},
            "dropped_duplicates": [],
        },
        "final_top5": [
            {
                "qa_id": c.qa_id,
                "question": c.question,
                "question_norm": c.question_norm,
                "final_score": round(c.final_score, 4),
                "score_breakdown": c.score_breakdown,
                "debug_reason": getattr(c, "debug_reason", ""),
                "metadata": {
                    "intent": c.intent,
                    "metric": c.metric,
                    "time_grain": c.time_grain,
                    "time_pattern": getattr(c, "time_pattern", "none"),
                    "entity_roles": c.entity_roles,
                },
            }
            for c in final_top
        ],
        "weights": dict(_RERANK_WEIGHTS),
    }


def _dedupe_candidates(
    ranked_candidates: list[RAGCandidate],
    top_k: int,
) -> tuple[list[RAGCandidate], dict]:
    """Deduplicate retrieval candidates while preserving ranking priority."""
    final: list[RAGCandidate] = []
    seen_qa_ids: set[str] = set()
    seen_question_norms: set[str] = set()
    seen_question_sql_pairs: set[tuple[str, str]] = set()
    dropped_by_reason = {
        "qa_id": 0,
        "question_norm": 0,
        "question_sql_pair": 0,
    }
    dropped_details: list[dict] = []

    for cand in ranked_candidates:
        q_norm = (cand.question_norm or "").strip().lower()
        sql_norm = re.sub(r"\s+", " ", (cand.sql or "").strip().lower())
        pair = (q_norm, sql_norm)

        if cand.qa_id in seen_qa_ids:
            dropped_by_reason["qa_id"] += 1
            dropped_details.append({"qa_id": cand.qa_id, "question": cand.question, "reason": "qa_id"})
            continue
        if q_norm and q_norm in seen_question_norms:
            dropped_by_reason["question_norm"] += 1
            dropped_details.append({"qa_id": cand.qa_id, "question": cand.question, "reason": "question_norm"})
            continue
        if q_norm and sql_norm and pair in seen_question_sql_pairs:
            dropped_by_reason["question_sql_pair"] += 1
            dropped_details.append({"qa_id": cand.qa_id, "question": cand.question, "reason": "question_sql_pair"})
            continue

        final.append(cand)
        seen_qa_ids.add(cand.qa_id)
        if q_norm:
            seen_question_norms.add(q_norm)
        if q_norm and sql_norm:
            seen_question_sql_pairs.add(pair)
        if len(final) >= top_k:
            break

    debug = {
        "initial_candidate_count": len(ranked_candidates),
        "returned_candidate_count": len(final),
        "dropped_duplicate_count": sum(dropped_by_reason.values()),
        "dropped_by_reason": dropped_by_reason,
        "dropped_duplicates": dropped_details,
    }
    return final, debug


def layer1_retrieve(
    question: str,
    table_name: str | None = None,
    top_k: int = LAYER2_TOP_K,
) -> list[RAGCandidate]:
    """Layer 1: Hybrid retrieval combining BM25 + Bi-encoder + Cross-encoder.

    This function combines three retrieval methods for optimal semantic matching:
    1. BM25: Exact/partial keyword matching (handles typos, synonyms)
    2. Bi-encoder: Semantic embedding similarity (OpenAI text-embedding-3-small)
    3. Cross-encoder: Full semantic interaction scoring (best accuracy)

    The final ranking combines retrieval scores with metadata matching
    (intent, metric, entity roles, time patterns) for best results.
    """
    from app.teach_db import get_all_taught_qa, compute_embedding, infer_teach_metadata
    from rapidfuzz import fuzz
    from app.text_normalizer import normalize_text

    candidates_raw = get_all_taught_qa(table_name=table_name)
    if not candidates_raw:
        return []

    # ── Step 1: Extract query metadata ─────────────────────────────────────────
    try:
        query_meta = infer_teach_metadata(question, "", table_name)
    except Exception:
        query_meta = {
            "intent": "unknown",
            "metric": "unknown",
            "entity_values": [],
            "entity_columns": [],
            "entity_roles": [],
            "time_grain": "none",
            "time_pattern": "none",
            "has_month_filter": False,
            "has_year_filter": False,
            "sql_pattern": "unknown",
        }

    try:
        if table_name:
            from app.table_registry import get_table_schema
            from app.entity_value_resolver import resolve_entity_values
            schema = get_table_schema(table_name)
            if schema:
                filters = resolve_entity_values(question, schema, table_name)
                query_meta["entity_values"] = list(dict.fromkeys([f.get("value") for f in filters if f.get("value")]))
                query_meta["entity_columns"] = list(dict.fromkeys([f.get("column") for f in filters if f.get("column")]))
                query_meta["entity_roles"] = list(dict.fromkeys([f.get("role") for f in filters if f.get("role")]))
    except Exception as e:
        logger.warning(f"[LAYER1] Entity metadata enrichment failed: {e}")

    # ── Step 2: Compute Bi-encoder embeddings ──────────────────────────────────
    user_embedding: list[float] | None = None
    use_bi_encoder = False

    try:
        user_embedding = compute_embedding(question)
        use_bi_encoder = _is_nonzero_vector(user_embedding)
    except Exception as e:
        logger.warning(f"[LAYER1] Bi-encoder embedding failed: {e}")

    # ── Step 3: Build BM25 index ──────────────────────────────────────────────
    bm25_index = _build_bm25_index(candidates_raw)
    bm25_scores_raw = bm25_index.score_all(question)
    bm25_scores_norm = _normalize_bm25_scores(bm25_scores_raw)

    # ── Step 4: Compute Cross-encoder scores ───────────────────────────────────
    candidate_questions = [c.question_norm or c.question for c in candidates_raw]
    cross_encoder_scores = _cross_encoder_score_pairs(question, candidate_questions)

    # ── Step 5: Score each candidate ──────────────────────────────────────────
    results: list[RAGCandidate] = []

    for i, qa in enumerate(candidates_raw):
        # ── Bi-encoder score ──────────────────────────────────────────────────
        bi_encoder_score = 0.0
        if use_bi_encoder and user_embedding:
            has_stored_embedding = _is_nonzero_vector(qa.embedding)
            if has_stored_embedding:
                bi_encoder_score = _cosine_similarity(user_embedding, qa.embedding)

        # ── BM25 score ────────────────────────────────────────────────────────
        bm25_score = bm25_scores_norm[i] if i < len(bm25_scores_norm) else 0.0

        # ── Cross-encoder score ───────────────────────────────────────────────
        cross_encoder_score = cross_encoder_scores[i] if i < len(cross_encoder_scores) else 0.0

        # ── Fuzzy score (fallback/auxiliary) ─────────────────────────────────
        def fuzzy_sim(q1: str, q2: str) -> float:
            norm1 = normalize_text(q1 or "")
            norm2 = normalize_text(q2 or "")
            token = fuzz.token_sort_ratio(norm1, norm2)
            ratio = fuzz.ratio(norm1, norm2)
            return (token * 0.7 + ratio * 0.3) / 100.0

        fuzzy_score = max(
            fuzzy_sim(question, qa.question_norm),
            fuzzy_sim(question, qa.question),
        )

        # ── Compute hybrid retrieval score ─────────────────────────────────────
        hybrid_retrieval = (
            bi_encoder_score * _HYBRID_WEIGHTS["bi_encoder"] +
            bm25_score * _HYBRID_WEIGHTS["bm25"] +
            cross_encoder_score * _HYBRID_WEIGHTS["cross_encoder"]
        )

        # ── Metadata matching scores ───────────────────────────────────────────
        metadata_scores = _metadata_score(query_meta, qa, table_name)

        # ── Build score breakdown for debug ─────────────────────────────────────
        score_breakdown = {
            "embedding_score": round(bi_encoder_score, 4),
            "bi_encoder_score": round(bi_encoder_score, 4),
            "bm25_score": round(bm25_score, 4),
            "cross_encoder_score": round(cross_encoder_score, 4),
            "fuzzy_score": round(fuzzy_score, 4),
            **{k: round(v, 4) for k, v in metadata_scores.items()},
        }

        # ── Compute final score: hybrid retrieval + metadata ────────────────────
        final_score = sum(
            score_breakdown.get(name, 0.0) * weight
            for name, weight in _RERANK_WEIGHTS.items()
        )
        concrete_metrics = {"sum_revenue", "count_orders", "sum_quantity"}
        if (
            query_meta.get("metric") in concrete_metrics
            and getattr(qa, "metric", None) in concrete_metrics
            and query_meta.get("metric") != getattr(qa, "metric", None)
        ):
            final_score *= 0.65
        final_score = min(1.0, final_score)

        # ── Create candidate object ─────────────────────────────────────────────
        cand = RAGCandidate(
            qa_id=qa.id,
            question=qa.question,
            question_norm=qa.question_norm,
            sql=qa.sql,
            table_name=qa.table_name,
            rating=qa.rating,
            verified=qa.verified,
            usage_count=qa.usage_count,
            embedding=qa.embedding,
            keywords=qa.keywords,
            bi_encoder_score=bi_encoder_score,
            bm25_score=bm25_score,
            cross_encoder_score=cross_encoder_score,
            fuzzy_score=fuzzy_score,
            hybrid_score=hybrid_retrieval,
            score_breakdown=score_breakdown,
            final_score=final_score,
            debug_reason=_build_debug_reason(score_breakdown, metadata_scores),
            intent=qa.intent,
            metric=qa.metric,
            entity_values=qa.entity_values,
            entity_columns=qa.entity_columns,
            entity_roles=qa.entity_roles,
            time_grain=qa.time_grain,
            time_pattern=getattr(qa, "time_pattern", "none"),
            has_month_filter=qa.has_month_filter,
            has_year_filter=qa.has_year_filter,
            top_n=qa.top_n,
            sql_pattern=qa.sql_pattern,
            used_columns=qa.used_columns,
            business_rules=qa.business_rules,
            table_score=metadata_scores["table_score"],
            intent_score=metadata_scores["intent_score"],
            metric_score=metadata_scores["metric_score"],
            entity_role_score=metadata_scores["entity_role_score"],
            time_pattern_score=metadata_scores["time_pattern_score"],
            sql_pattern_score=metadata_scores["sql_pattern_score"],
        )
        results.append(cand)

    # ── Step 6: Sort by hybrid score and select initial pool ─────────────────
    initial_pool_size = max(30, top_k * 6)
    results.sort(key=lambda c: c.hybrid_score, reverse=True)
    initial_pool = results[:initial_pool_size]

    # ── Step 7: Re-rank by final score ───────────────────────────────────────
    reranked_pool = sorted(initial_pool, key=lambda c: c.final_score, reverse=True)

    # ── Step 8: Deduplicate and return top K ─────────────────────────────────
    final_top, dedup_debug = _dedupe_candidates(reranked_pool, top_k)

    # ── Step 9: Build debug payload ───────────────────────────────────────────
    debug_payload = _debug_retrieval(question, query_meta, reranked_pool, final_top, use_bi_encoder, dedup_debug)
    setattr(layer1_retrieve, "last_debug", debug_payload)

    return final_top


# ─── Layer 2: LLM generates SQL ───────────────────────────────────────────────

_LAYER2_SYSTEM_PROMPT = """Bạn là chuyên gia SQL cho SQLite. Dựa vào câu hỏi, schema bảng, và các ví dụ Q&A, hãy sinh SQL mới.

QUY TẮC QUAN TRỌNG:
- Chỉ dùng các cột có trong SCHEMA
- Tên bảng phải được bọc bằng dấu ngoặc kép: FROM "ten_bang"
- Tên cột nên bọc bằng dấu ngoặc kép nếu chứa ký tự đặc biệt
- Luôn kiểm tra lại tên bảng và cột TRƯỚC KHI viết SQL
- KHÔNG BAO GIỜ viết comment trong SQL (-- hoặc /* */)
- Nếu câu hỏi hỏi doanh thu/số lượng → phải lọc đơn hoàn thành (line_status = 294 hoặc tương đương)
- Nếu bảng có cột line_status với giá trị 294 = hoàn thành → THÊM VÀO WHERE
- Nếu bảng có cột total với giá trị 0 → LOẠI TRỪ đơn hàng có total = 0
"""


def _get_table_schema_for_layer2(table_name: str) -> dict | None:
    """Lấy schema và business_rules của bảng cho Layer 2."""
    try:
        from app.table_registry import get_table_schema
        schema = get_table_schema(table_name)
        if not schema:
            return None

        # Extract key info for prompt
        return {
            "table_name": table_name,
            "num_rows": schema.get("num_rows", 0),
            "columns": [
                {"name": c["name"], "type": c.get("inferred_type", "?")}
                for c in schema.get("columns", [])
            ],
            "semantic_roles": schema.get("semantic_roles", {}),
            "business_rules": schema.get("business_rules", {}),
            "data_date_range": schema.get("data_date_range"),
        }
    except Exception as e:
        logger.warning(f"[LAYER2] Failed to get schema for {table_name}: {e}")
        return None


def _build_schema_text(schema: dict) -> str:
    """Build text representation of schema for LLM prompt."""
    lines = [f"BẢNG: {schema['table_name']} ({schema['num_rows']} dòng)"]
    lines.append("CỘT:")
    for col in schema["columns"]:
        lines.append(f"  - {col['name']} ({col['type']})")

    if schema.get("data_date_range"):
        dr = schema["data_date_range"]
        lines.append(f"KHOẢNG THỜI GIAN: {dr.get('min', '?')} -> {dr.get('max', '?')}")

    if schema.get("semantic_roles"):
        lines.append("SEMANTIC ROLES:")
        for role, info in schema["semantic_roles"].items():
            if isinstance(info, dict):
                cols = info.get("date_columns") or info.get("amount_columns") or info.get("name_columns") or []
                if cols:
                    lines.append(f"  {role}: {', '.join(cols)}")

    if schema.get("business_rules"):
        lines.append("BUSINESS RULES:")
        biz = schema["business_rules"]
        if biz.get("completed_order_status"):
            cs = biz["completed_order_status"]
            lines.append(f"  - completed_order_status: {cs.get('description', '')}")
        if biz.get("metric_columns"):
            lines.append(f"  - metric_columns: {biz['metric_columns']}")

    return "\n".join(lines)


def layer2_llm_generate_sql(
    question: str,
    table_name: str | None,
    candidates: list[RAGCandidate],
) -> Layer2Result:
    """Layer 2: LLM generates SQL using top-5 Q&A as examples + schema knowledge.

    Returns Layer2Result with generated SQL, confidence, and reasoning.
    """
    if not candidates:
        return Layer2Result(
            candidates=[],
            confidence=0.0,
            reasoning="Khong co Q&A nao trong danh sach",
            generated_sql=None,
            fallback_to_llm=True,
        )

    # Get schema for the table (if we have one)
    schema_info = None
    if table_name:
        schema_info = _get_table_schema_for_layer2(table_name)

    # Build examples from top-5 candidates
    examples_text = []
    for i, cand in enumerate(candidates[:5], 1):
        examples_text.append(f"Ví dụ {i}:")
        examples_text.append(f"  Câu hỏi: {cand.question}")
        examples_text.append(f"  SQL: {cand.sql}")
        if cand.intent or cand.metric:
            examples_text.append(f"  Intent/Metric: {cand.intent}/{cand.metric}")
        examples_text.append("")

    examples_block = "\n".join(examples_text)

    # Build schema block
    schema_block = ""
    if schema_info:
        schema_block = f"\n\n=== SCHEMA ===\n{_build_schema_text(schema_info)}"
    else:
        # Fallback: extract table name from candidates if available
        sample_sql = candidates[0].sql if candidates else ""
        match = re.search(r'FROM\s+["\']?(\w+)', sample_sql, re.IGNORECASE)
        if match:
            schema_block = f"\n\n[TIP] Tên bảng có thể là: {match.group(1)}"

    user_prompt = f"""=== CÂU HỎI CẦN TRẢ LỜI ===
{question}

{schema_block}

=== CÁC VÍ DỤ TỪ HỆ THỐNG (dùng làm reference pattern) ===
{examples_block}

Hãy sinh SQL mới cho câu hỏi trên, dựa trên schema và các ví dụ.

Trả về JSON:
{{
  "confidence": 0.0-1.0,
  "reasoning": "Giai thich ngắn gọn cách tiếp cận",
  "generated_sql": "SQL hoàn chỉnh cho SQLite"
}}

Quy tắc:
- Nếu hỏi "doanh thu" hoặc "số đơn" → phải lọc đơn hoàn thành (line_status = 294)
- Nếu hỏi "tháng X" → dùng strftime('%Y-%m', order_date) = 'YYYY-MM'
- Nếu hỏi "top N" → dùng ORDER BY ... LIMIT N
- Nếu hỏi "theo thương hiệu/nhãn hàng" → GROUP BY brand
"""

    try:
        api_key = os.getenv("OPENAI_API_KEY", "")
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

        if not api_key:
            logger.warning("[LAYER2] No API key, returning no match")
            return Layer2Result(
                candidates=candidates[:5],
                confidence=0.0,
                reasoning="Khong co API key de goi LLM",
                generated_sql=None,
                fallback_to_llm=True,
            )

        import openai
        client = openai.OpenAI(api_key=api_key, base_url=base_url)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _LAYER2_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=1024,
            response_format={"type": "json_object"},
        )

        raw = resp.choices[0].message.content.strip()
        logger.info(f"[LAYER2] LLM response: {raw[:300]}")

        # Parse JSON response
        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                result = json.loads(match.group())
            else:
                return Layer2Result(
                    candidates=candidates[:5],
                    confidence=0.0,
                    reasoning=f"Khong parse duoc JSON: {raw[:100]}",
                    generated_sql=None,
                    fallback_to_llm=True,
                )

        confidence = float(result.get("confidence", 0.0))
        reasoning = str(result.get("reasoning", ""))
        generated_sql = result.get("generated_sql")

        if not generated_sql:
            return Layer2Result(
                candidates=candidates[:5],
                confidence=confidence,
                reasoning=f"{reasoning} (khong co SQL tra ve)",
                generated_sql=None,
                fallback_to_llm=True,
            )

        return Layer2Result(
            candidates=candidates[:5],
            confidence=confidence,
            reasoning=reasoning,
            generated_sql=generated_sql.strip(),
            fallback_to_llm=False,
        )

    except Exception as e:
        logger.warning(f"[LAYER2] LLM call failed: {e}")
        return Layer2Result(
            candidates=candidates[:5],
            confidence=0.0,
            reasoning=f"Lỗi LLM: {str(e)}",
            generated_sql=None,
            fallback_to_llm=True,
        )


# Backward compatibility alias
layer2_llm_pick_best = layer2_llm_generate_sql


# ─── Main 2-Layer RAG ─────────────────────────────────────────────────────────

def rag_answer(
    question: str,
    table_name: str | None = None,
    top_k: int = LAYER2_TOP_K,
) -> Layer2Result:
    """Main entry point: run full 2-layer RAG.

    Layer 1: Embedding retrieval → top-K candidates
    Layer 2: LLM picks best → adapted SQL + confidence

    Returns Layer2Result. Check .fallback_to_llm to decide next step.
    """
    # Layer 1: Embedding retrieval
    candidates = layer1_retrieve(question, table_name=table_name, top_k=top_k)
    logger.info(f"[RAG] Layer1 retrieved {len(candidates)} candidates")
    for c in candidates:
        logger.info(
            f"  cand: hybrid={c.hybrid_score:.3f} embed={c.embedding_score:.3f} "
            f"fuzzy={c.fuzzy_score:.3f} quality={c.quality_score():.3f} "
            f"kw={c.matched_keywords} q={c.question[:60]}"
        )

    if not candidates:
        return Layer2Result(
            selected_candidate=None,
            confidence=0.0,
            reasoning="Khong co Q&A nao trong he thong day",
            adapted_sql=None,
            fallback_to_llm=True,
        )

    # Layer 2: LLM generates SQL from top-5 + schema
    result = layer2_llm_generate_sql(question, table_name, candidates)
    logger.info(
        f"[RAG] Layer2: generated_sql={result.generated_sql[:60] if result.generated_sql else None} "
        f"conf={result.confidence:.3f} fallback={result.fallback_to_llm}"
    )

    return result


def retrieve_qa_examples(
    question: str,
    table_name: str | None = None,
    schema_hash: str | None = None,
    top_k: int = LAYER2_TOP_K,
    run_layer2: bool = True,
) -> dict:
    """Retrieve Q&A examples from teach.db as candidates for LLM reference.

    Q&A RAG is NEVER used to execute SQL directly. It only provides:
    - SQL template reference patterns
    - Adapted SQL candidates (MUST pass validation before execution)

    Strict compatibility requirements before using a Q&A candidate:
    - top_score >= 0.80 AND layer2_confidence >= 0.80
    - candidate.table_name == current_table_name
    - SQL columns still exist in current schema
    - SQL doesn't contradict entity resolver matches
    - SQL passes sql_guard.validate_output()
    - SQL passes sql_guard.validate_columns()
    - SQL passes validate_sql_semantics()

    Args:
        question: User question
        table_name: Current table name
        schema_hash: Current schema hash for compatibility check
        top_k: Number of candidates to retrieve

    Returns:
        {
            "candidates": [...],
            "source": "rag",
            "note": "Q&A RAG is for reference only, NOT direct execution"
        }
    """
    # Layer 1: Embedding retrieval
    candidates = layer1_retrieve(question, table_name=table_name, top_k=top_k)
    logger.info(f"[retrieve_qa_examples] Layer1 retrieved {len(candidates)} candidates")
    for c in candidates:
        logger.info(
            f"  cand: hybrid={c.hybrid_score:.3f} embed={c.embedding_score:.3f} "
            f"fuzzy={c.fuzzy_score:.3f} q={c.question[:60]}"
        )

    if not candidates:
        return {
            "candidates": [],
            "source": "rag",
            "note": "No Q&A candidates found",
        }

    # Layer 2 is optional here. /ask uses candidates as examples only and
    # should avoid an extra LLM call before the main answer-generation LLM.
    if run_layer2:
        result = layer2_llm_generate_sql(question, table_name, candidates)
        logger.info(
            f"[retrieve_qa_examples] Layer2: generated_sql={result.generated_sql[:60] if result.generated_sql else None} "
            f"conf={result.confidence:.3f} fallback={result.fallback_to_llm}"
        )
    else:
        result = Layer2Result(
            candidates=candidates[:5],
            confidence=0.0,
            reasoning="Layer2 skipped; candidates are examples only",
            generated_sql=None,
            fallback_to_llm=True,
        )

    # Build candidate list with compatibility metadata
    candidate_list = []
    for c in candidates:
        # Check schema compatibility
        is_compatible = True
        compat_reason = ""
        if table_name and c.table_name and c.table_name != table_name:
            is_compatible = False
            compat_reason = f"table mismatch: candidate={c.table_name}, current={table_name}"
        elif schema_hash:
            # NOTE: schema_hash comparison would require storing hash per Q&A
            # For now, we only check table_name
            pass

        candidate_list.append({
            "question": c.question,
            "sql": c.sql,
            "qa_id": c.qa_id,
            "hybrid_score": round(c.hybrid_score, 4),
            "final_score": round(c.final_score or c.hybrid_score, 4),
            "embedding_score": round(c.embedding_score, 4),
            "fuzzy_score": round(c.fuzzy_score, 4),
            "keyword_score": round(c.keyword_score, 4),
            "quality_score": round(c.quality_score(), 4),
            "score_breakdown": c.score_breakdown,
            "debug_reason": getattr(c, "debug_reason", ""),
            "metadata": {
                "intent": c.intent,
                "metric": c.metric,
                "entity_values": c.entity_values,
                "entity_columns": c.entity_columns,
                "entity_roles": c.entity_roles,
                "time_grain": c.time_grain,
                "time_pattern": getattr(c, "time_pattern", "none"),
                "has_month_filter": c.has_month_filter,
                "has_year_filter": c.has_year_filter,
                "top_n": c.top_n,
                "sql_pattern": c.sql_pattern,
                "used_columns": c.used_columns,
                "business_rules": c.business_rules,
            },
            "layer2_confidence": round(result.confidence, 4) if c.qa_id in {x.qa_id for x in result.candidates} else 0.0,
            "is_layer2_selected": c.qa_id in {x.qa_id for x in result.candidates},
            "is_compatible": is_compatible,
            "compat_reason": compat_reason,
            "verified": c.verified,
            "rating": c.rating,
            "usage_count": c.usage_count,
            "matched_keywords": c.matched_keywords,
        })

    candidate_list.sort(key=lambda x: x["final_score"], reverse=True)

    return {
        "candidates": candidate_list,
        "retrieval_debug": getattr(layer1_retrieve, "last_debug", None),
        "layer2_confidence": round(result.confidence, 4),
        "layer2_reasoning": result.reasoning,
        "generated_sql": result.generated_sql,
        "source": "rag",
        "note": "Q&A RAG is for reference only. All SQL must pass validation before execution.",
    }


def rag_answer_with_fallback(
    question: str,
    table_name: str | None = None,
) -> tuple[str | None, float, RAGCandidate | None, bool, str]:
    """DEPRECATED: Kept for backward compatibility.

    This function previously EXECUTED SQL directly when confidence >= 0.3.
    That behavior is now FORBIDDEN. Use retrieve_qa_examples() instead.

    This wrapper now behaves identically to retrieve_qa_examples but returns
    the old tuple format for any callers that still depend on it.
    """
    result = retrieve_qa_examples(question, table_name=table_name)

    if not result["candidates"]:
        return None, 0.0, None, True, "No Q&A candidates"

    top_cand = result["candidates"][0]
    top_score = top_cand["hybrid_score"]
    layer2_conf = result["layer2_confidence"]

    # NOTE: We no longer return adapted_sql directly for execution.
    # The caller must use retrieve_qa_examples() and validate the SQL.
    if layer2_conf >= 0.80 and top_score >= 0.80:
        # High confidence candidate found, but MUST be validated before use
        # Return the candidate for reference, NOT for direct execution
        return None, layer2_conf, None, True, (
            f"Q&A candidate found (conf={layer2_conf:.2f}, score={top_score:.2f}) "
            f"but MUST pass validation before execution. "
            f"Use retrieve_qa_examples() for the full candidate list."
        )

    return None, 0.0, None, True, f"No high-confidence Q&A match (best={top_score:.2f})"
