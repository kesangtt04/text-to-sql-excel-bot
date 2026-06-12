"""Teachable Q&A storage with embeddings for 2-layer RAG.

Stores user-taught question-SQL pairs with semantic embeddings,
TF-IDF keywords, and quality metadata.
"""

import json
import logging
import math
import os
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
TEACH_DB_PATH = BASE_DIR / "memory" / "teach.db"


# ─── Data model ────────────────────────────────────────────────────────────────

@dataclass
class TaughtQA:
    """A taught question-SQL pair."""
    id: str
    question: str
    question_norm: str
    sql: str
    table_name: str | None
    rating: float = 1.0
    verified: bool = True
    usage_count: int = 0
    confidence: float = 1.0
    created_at: str = ""
    updated_at: str = ""
    # Embedding vector (list of floats, 384-dim for OpenAI ada/text-embedding-3-small)
    embedding: list[float] = field(default_factory=list)
    # TF-IDF keyword features (list of (word, tfidf_score) tuples)
    keywords: list[tuple[str, float]] = field(default_factory=list)
    # All text stored for backward compat
    description: str = ""
    question_patterns: list[str] = field(default_factory=list)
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

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def quality_score(self) -> float:
        """Compute normalized quality score from metadata.

        Returns a score in [0, 1] based on verified, usage_count, and rating.
        Kept SEPARATE from embedding similarity to avoid contaminating
        semantic ranking with metadata quality.
        """
        # Verified: strongly positive signal
        base = 0.7 if self.verified else 0.0

        # Usage bonus: proven in production (diminishing returns, capped at 0.2)
        usage_bonus = min(self.usage_count * 0.05, 0.2)

        # Rating bonus: user feedback quality (range: -0.1 to +0.1)
        rating_bonus = (self.rating - 0.5) * 0.2

        return max(0.0, min(1.0, base + usage_bonus + rating_bonus))

    @classmethod
    def from_dict(cls, d: dict) -> "TaughtQA":
        # Backward compat: load from query_memory.json format
        if "embedding" not in d:
            d["embedding"] = []
        if "keywords" not in d:
            d["keywords"] = []
        if "confidence" not in d:
            d["confidence"] = 1.0
        if "description" not in d:
            d["description"] = d.get("description", d.get("question", ""))
        if "question_patterns" not in d:
            d["question_patterns"] = d.get("question_patterns", [])
        for key in ("entity_values", "entity_columns", "entity_roles", "used_columns", "business_rules"):
            if key not in d:
                d[key] = []
        for key in ("intent", "metric", "time_grain", "time_pattern", "sql_pattern"):
            if key not in d or d[key] is None:
                d[key] = "unknown" if key not in {"time_grain", "time_pattern"} else "none"
        for key in ("has_month_filter", "has_year_filter"):
            if key not in d:
                d[key] = False
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ─── SQLite storage ───────────────────────────────────────────────────────────

import sqlite3


def _get_conn() -> sqlite3.Connection:
    TEACH_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(TEACH_DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db() -> None:
    conn = _get_conn()
    try:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS taught_qa (
            id              TEXT PRIMARY KEY,
            question        TEXT NOT NULL,
            question_norm   TEXT NOT NULL,
            sql             TEXT NOT NULL,
            table_name      TEXT,
            rating          REAL DEFAULT 1.0,
            verified        INTEGER DEFAULT 1,
            usage_count     INTEGER DEFAULT 0,
            confidence      REAL DEFAULT 1.0,
            embedding       TEXT NOT NULL DEFAULT '[]',
            keywords        TEXT NOT NULL DEFAULT '[]',
            description     TEXT DEFAULT '',
            question_patterns TEXT NOT NULL DEFAULT '[]',
            created_at      TEXT NOT NULL,
            updated_at      TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_teach_table ON taught_qa(table_name);
        CREATE INDEX IF NOT EXISTS idx_teach_rating ON taught_qa(rating);
        CREATE INDEX IF NOT EXISTS idx_teach_usage ON taught_qa(usage_count);
        """)
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(taught_qa)").fetchall()
        }
        migrations = {
            "intent": "TEXT DEFAULT 'unknown'",
            "metric": "TEXT DEFAULT 'unknown'",
            "entity_values": "TEXT NOT NULL DEFAULT '[]'",
            "entity_columns": "TEXT NOT NULL DEFAULT '[]'",
            "entity_roles": "TEXT NOT NULL DEFAULT '[]'",
            "time_grain": "TEXT DEFAULT 'none'",
            "time_pattern": "TEXT DEFAULT 'none'",
            "has_month_filter": "INTEGER DEFAULT 0",
            "has_year_filter": "INTEGER DEFAULT 0",
            "top_n": "INTEGER",
            "sql_pattern": "TEXT DEFAULT 'unknown'",
            "used_columns": "TEXT NOT NULL DEFAULT '[]'",
            "business_rules": "TEXT NOT NULL DEFAULT '[]'",
        }
        for col, ddl in migrations.items():
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE taught_qa ADD COLUMN {col} {ddl}")

        conn.execute("CREATE INDEX IF NOT EXISTS idx_teach_intent ON taught_qa(intent)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_teach_metric ON taught_qa(metric)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_teach_pattern ON taught_qa(sql_pattern)")
        conn.commit()
    finally:
        conn.close()


_init_db()


# ─── Embedding helpers ────────────────────────────────────────────────────────

_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
_EMBEDDING_DIM = 1536  # OpenAI text-embedding-3-small outputs 1536-dim vectors
_OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
_USE_OPENAI_EMBEDDINGS = os.getenv("USE_OPENAI_EMBEDDINGS", "1").lower() in ("1", "true", "yes")


def _normalize_for_embedding(text: str) -> str:
    """Normalize text for embedding computation."""
    import unicodedata
    text = text.lower().strip()
    nfd = unicodedata.normalize('NFD', text)
    return ''.join(c for c in nfd if unicodedata.category(c) != 'Mn')


def compute_embedding(text: str) -> list[float]:
    """Compute embedding vector for text.

    Uses OpenAI embeddings API if configured, otherwise returns zero vector
    (TF-IDF fallback will handle similarity).
    """
    if not _USE_OPENAI_EMBEDDINGS:
        return [0.0] * _EMBEDDING_DIM

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        logger.warning("[EMBEDDING] No API key, using zero vector")
        return [0.0] * _EMBEDDING_DIM

    try:
        import openai
        client = openai.OpenAI(api_key=api_key, base_url=_OPENAI_BASE_URL)
        resp = client.embeddings.create(
            model=_EMBEDDING_MODEL,
            input=_normalize_for_embedding(text),
        )
        return resp.data[0].embedding
    except Exception as e:
        logger.warning(f"[EMBEDDING] Failed to compute embedding: {e}")
        return [0.0] * _EMBEDDING_DIM


def compute_tfidf_keywords(text: str) -> list[tuple[str, float]]:
    """Extract TF-IDF-style keyword features from text.

    Returns list of (word, score) sorted by relevance.
    Uses simple TF-IDF: TF * IDF approximation (IDF based on corpus size).
    """
    # Stopwords
    stopwords = {
        "la", "cua", "co", "voi", "va", "trong", "theo", "moi",
        "bao", "tinh", "chi", "het", "tat", "ca", "cho", "toi",
        "xem", "hay", "hoi", "ve",
        "khong", "dau", "ra", "di", "len", "xuong",
        "nao", "nhung", "cung", "nay", "khi", "neu",
        "thi", "sau", "truoc", "luc", "cach",
    }

    # Tokenize
    tokens = re.findall(r"[\w]+", text.lower())
    tokens = [t for t in tokens if len(t) >= 2 and t not in stopwords]

    if not tokens:
        return []

    # Term frequency
    tf = Counter(tokens)
    total = len(tokens)
    tf_norm = {w: (c / total) for w, c in tf.items()}

    # IDF approximation: more tokens = less IDF (simplified)
    # In a real system we'd use a corpus. Here we use a reasonable heuristic.
    idf_approx = {w: math.log(1.0 / (0.01 + tf[w] / (total + 1))) + 1
                  for w in tf}

    # Score = TF * IDF
    scores = {w: tf_norm[w] * idf_approx[w] for w in tf}
    sorted_tokens = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return sorted_tokens[:20]  # top 20 keywords


# ─── CRUD operations ──────────────────────────────────────────────────────────

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_JSON_LIST_FIELDS = {
    "entity_values",
    "entity_columns",
    "entity_roles",
    "used_columns",
    "business_rules",
}


def _loads_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        loaded = json.loads(value)
        return loaded if isinstance(loaded, list) else []
    except Exception:
        return []


def _unique(items: list) -> list:
    out = []
    for item in items:
        if item is None:
            continue
        if item not in out:
            out.append(item)
    return out


def _infer_table_from_sql(sql: str) -> str | None:
    m = re.search(r'\bFROM\s+("([^"]+)"|`([^`]+)`|\[([^\]]+)\]|([A-Za-z_][\w]*|\d[\w]*))', sql or "", re.IGNORECASE)
    if not m:
        return None
    return next((g for g in m.groups()[1:] if g), None)


def _load_table_metadata(table_name: str | None) -> tuple[list[str], dict[str, str], dict | None]:
    if not table_name:
        return [], {}, None
    profile = None
    try:
        from app.table_profile import load_table_profile
        profile = load_table_profile(table_name)
    except Exception:
        profile = None

    schema = None
    try:
        from app.table_registry import get_table_schema
        schema = get_table_schema(table_name)
    except Exception:
        schema = None

    cols = []
    role_by_col: dict[str, str] = {}

    if profile:
        for c in profile.get("columns", []) or []:
            name = c.get("column_name") or c.get("name")
            if name:
                cols.append(name)
                role_by_col[name] = c.get("semantic_role") or "unknown"
        for role, col in (profile.get("semantic_roles") or {}).items():
            if isinstance(col, str):
                role_by_col.setdefault(col, role)

    if schema:
        for c in schema.get("columns", []) or []:
            name = c.get("name") or c.get("column_name")
            if name and name not in cols:
                cols.append(name)
            if name and c.get("semantic_role"):
                role_by_col.setdefault(name, c.get("semantic_role"))
        for role, info in (schema.get("semantic_roles") or {}).items():
            for key in ("id_columns", "name_columns", "code_columns", "metric_columns", "date_columns", "columns"):
                for col in info.get(key, []) or []:
                    role_by_col.setdefault(col, role)

    return cols, role_by_col, profile or schema


def infer_teach_metadata(question: str, sql: str, table_name: str | None = None) -> dict:
    """Infer safe retrieval metadata from taught SQL and cached schema/profile."""
    from app.text_normalizer import normalize_text

    table = table_name or _infer_table_from_sql(sql)
    columns, role_by_col, profile = _load_table_metadata(table)
    sql_no_literals = re.sub(r"'(?:''|[^'])*'", "''", sql or "")
    sql_l = (sql or "").lower()
    q_norm = normalize_text(question or "")
    sql_norm = normalize_text(sql or "")

    used_columns = []
    for col in columns:
        pat = r'(?<![\w])"?`?\[?' + re.escape(col) + r'"?`?\]?(?![\w])'
        shadow_pat = r'(?<![\w])"?`?\[?' + re.escape(col) + r'_(?:norm|compact)"?`?\]?(?![\w])'
        if re.search(pat, sql_no_literals, re.IGNORECASE) or re.search(shadow_pat, sql_no_literals, re.IGNORECASE):
            used_columns.append(col)

    entity_columns = []
    entity_roles = []
    entity_role_names = {
        "brand", "category", "product", "product_code", "customer",
        "salesperson", "status",
    }
    for col in used_columns:
        role = role_by_col.get(col) or "unknown"
        if role in entity_role_names or col.endswith("_name") or col.endswith("_description"):
            entity_columns.append(col)
            entity_roles.append(role)

    entity_values = []
    for val in re.findall(r"'((?:''|[^'])*)'", sql or ""):
        raw = val.replace("''", "'").strip()
        if not raw:
            continue
        if re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", raw):
            continue
        if raw == "294":
            continue
        entity_values.append(raw)

    has_group_by = bool(re.search(r"\bGROUP\s+BY\b", sql_l))
    has_order_by = bool(re.search(r"\bORDER\s+BY\b", sql_l))
    has_limit = bool(re.search(r"\bLIMIT\s+\d+", sql_l))
    has_distinct = bool(re.search(r"\bDISTINCT\b", sql_l))
    has_count = bool(re.search(r"\bCOUNT\s*\(", sql_l))
    has_sum = bool(re.search(r"\bSUM\s*\(", sql_l))

    top_n = None
    m_limit = re.search(r"\bLIMIT\s+(\d+)", sql_l)
    if m_limit:
        top_n = int(m_limit.group(1))
    else:
        m_top = re.search(r"\btop\s+(\d+)", q_norm)
        if m_top:
            top_n = int(m_top.group(1))

    has_specific_month = bool(re.search(r"\bthang\s+\d{1,2}\b", q_norm) or re.search(r"\b20\d{2}-\d{2}\b", sql_l))
    has_month_filter = bool(
        re.search(r"%Y-%m|strftime\s*\(\s*'%Y-%m'|\b20\d{2}-\d{2}\b", sql_l)
        or has_specific_month
    )
    has_year_filter = bool(
        re.search(r"%Y'|strftime\s*\(\s*'%Y'|\b20\d{2}\b", sql_l)
        or re.search(r"\bnam\s+20\d{2}\b", q_norm)
    )

    if re.search(r"%Y-%m", sql_l) or any(phrase in q_norm for phrase in ("theo thang", "qua cac thang", "cac thang", "tung thang", "moi thang")):
        time_grain = "month"
    elif re.search(r"%Y", sql_l) or any(phrase in q_norm for phrase in ("theo nam", "qua cac nam", "tung nam", "moi nam")):
        time_grain = "year"
    elif any(phrase in q_norm for phrase in ("theo ngay", "qua cac ngay", "tung ngay", "moi ngay")):
        time_grain = "day"
    else:
        time_grain = "none"

    if any(phrase in q_norm for phrase in ("qua cac thang", "cac thang", "theo thang", "tung thang", "moi thang")):
        time_pattern = "monthly_series"
    elif any(phrase in q_norm for phrase in ("qua cac nam", "cac nam", "theo nam", "tung nam", "moi nam")):
        time_pattern = "yearly_series"
    elif any(phrase in q_norm for phrase in ("qua cac ngay", "cac ngay", "theo ngay", "tung ngay", "moi ngay")):
        time_pattern = "daily_series"
    elif has_specific_month:
        time_pattern = "specific_month"
    elif has_year_filter:
        time_pattern = "specific_year"
    else:
        time_pattern = "none"

    revenue_cols = {"total", "revenue", "amount"}
    quantity_cols = {"quantity", "qty"}
    metric = "unknown"
    if any(re.search(r"\bSUM\s*\(\s*\"?" + re.escape(c) + r"\"?\s*\)", sql_l) for c in revenue_cols) or "doanh thu" in q_norm:
        metric = "sum_revenue"
    elif any(re.search(r"\bSUM\s*\(\s*\"?" + re.escape(c) + r"\"?\s*\)", sql_l) for c in quantity_cols) or "so luong" in q_norm:
        metric = "sum_quantity"
    elif has_count or "so don" in q_norm or "bao nhieu don" in q_norm:
        metric = "count_orders"
    elif has_distinct or "danh sach" in q_norm or "liet ke" in q_norm:
        metric = "distinct_values"

    if has_distinct or "danh sach" in q_norm or "liet ke" in q_norm:
        intent = "distinct_list"
    elif top_n is not None or ("top" in q_norm and has_order_by):
        intent = "top_ranking"
    elif time_pattern in {"monthly_series", "yearly_series", "daily_series"}:
        intent = "breakdown"
    elif metric == "count_orders":
        intent = "order_count"
    elif metric == "sum_revenue":
        intent = "revenue"
    elif metric == "sum_quantity":
        intent = "quantity_sold"
    elif has_group_by:
        intent = "breakdown"
    else:
        intent = "lookup"

    business_rules = []
    if re.search(r"\bline_status\s*=\s*294\b", sql_l):
        business_rules.append("completed_status_filter")
    if re.search(r"\bHAVING\s+SUM\s*\(\s*total\s*\)\s*>\s*0\b", sql_l):
        business_rules.append("exclude_zero_total_orders")
    if has_group_by:
        business_rules.append("uses_group_by")
    if has_order_by:
        business_rules.append("uses_order_by")
    if has_limit:
        business_rules.append("uses_limit")
    if has_distinct:
        business_rules.append("uses_distinct")
    if profile and (profile.get("known_business_rules") or profile.get("business_rules")):
        business_rules.append("uses_cached_business_rules")

    pattern_parts = [intent, metric]
    if entity_roles:
        pattern_parts.append("entity_" + "_".join(sorted(set(entity_roles))))
    if time_grain != "none":
        pattern_parts.append("time_" + time_grain)
    if time_pattern != "none":
        pattern_parts.append("timepattern_" + time_pattern)
    if top_n is not None:
        pattern_parts.append("topn")
    sql_pattern = "|".join(pattern_parts)

    return {
        "intent": intent,
        "metric": metric,
        "entity_values": _unique(entity_values),
        "entity_columns": _unique(entity_columns),
        "entity_roles": _unique(entity_roles),
        "time_grain": time_grain,
        "time_pattern": time_pattern,
        "has_month_filter": has_month_filter,
        "has_year_filter": has_year_filter,
        "top_n": top_n,
        "sql_pattern": sql_pattern,
        "used_columns": _unique(used_columns),
        "business_rules": _unique(business_rules),
    }


def save_taught_qa(
    question: str,
    sql: str,
    table_name: str | None = None,
    rating: float = 1.0,
    verified: bool = True,
    description: str = "",
    question_patterns: list[str] | None = None,
) -> TaughtQA:
    """Save or update a taught Q&A pair."""
    from app.text_normalizer import normalize_text

    qa_id = str(uuid.uuid4())
    now = _now_iso()
    question_norm = normalize_text(question)

    # Compute embedding and keywords
    embedding = compute_embedding(question)
    keywords = compute_tfidf_keywords(question)

    if question_patterns is None:
        question_patterns = [question, question.lower(), " ".join(question.split())]

    metadata = infer_teach_metadata(question, sql, table_name)

    qa = TaughtQA(
        id=qa_id,
        question=question,
        question_norm=question_norm,
        sql=sql,
        table_name=table_name,
        rating=max(0.0, min(1.0, rating)),
        verified=verified,
        usage_count=0,
        confidence=1.0,
        embedding=embedding,
        keywords=keywords,
        description=description or question[:100],
        question_patterns=question_patterns,
        intent=metadata["intent"],
        metric=metadata["metric"],
        entity_values=metadata["entity_values"],
        entity_columns=metadata["entity_columns"],
        entity_roles=metadata["entity_roles"],
        time_grain=metadata["time_grain"],
        time_pattern=metadata["time_pattern"],
        has_month_filter=metadata["has_month_filter"],
        has_year_filter=metadata["has_year_filter"],
        top_n=metadata["top_n"],
        sql_pattern=metadata["sql_pattern"],
        used_columns=metadata["used_columns"],
        business_rules=metadata["business_rules"],
        created_at=now,
        updated_at=now,
    )

    conn = _get_conn()
    try:
        conn.execute("""
            INSERT INTO taught_qa (
                id, question, question_norm, sql, table_name, rating, verified,
                usage_count, confidence, embedding, keywords, description,
                question_patterns, intent, metric, entity_values, entity_columns,
                entity_roles, time_grain, time_pattern, has_month_filter, has_year_filter, top_n,
                sql_pattern, used_columns, business_rules, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            qa.id, qa.question, qa.question_norm, qa.sql, qa.table_name,
            qa.rating, int(qa.verified), qa.usage_count, qa.confidence,
            json.dumps(qa.embedding, ensure_ascii=False),
            json.dumps(qa.keywords, ensure_ascii=False),
            qa.description,
            json.dumps(qa.question_patterns, ensure_ascii=False),
            qa.intent,
            qa.metric,
            json.dumps(qa.entity_values, ensure_ascii=False),
            json.dumps(qa.entity_columns, ensure_ascii=False),
            json.dumps(qa.entity_roles, ensure_ascii=False),
            qa.time_grain,
            qa.time_pattern,
            int(qa.has_month_filter),
            int(qa.has_year_filter),
            qa.top_n,
            qa.sql_pattern,
            json.dumps(qa.used_columns, ensure_ascii=False),
            json.dumps(qa.business_rules, ensure_ascii=False),
            qa.created_at, qa.updated_at,
        ))
        conn.commit()
        logger.info(f"[TEACH_DB] Saved Q&A id={qa_id}: {question[:50]}")
    finally:
        conn.close()

    return qa


def get_all_taught_qa(table_name: str | None = None) -> list[TaughtQA]:
    """Load all taught Q&A pairs, optionally filtered by table."""
    conn = _get_conn()
    try:
        if table_name:
            rows = conn.execute(
                "SELECT * FROM taught_qa WHERE table_name = ? OR table_name IS NULL",
                (table_name,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM taught_qa").fetchall()

        results = []
        for row in rows:
            d = dict(row)
            d["embedding"] = json.loads(d.get("embedding", "[]"))
            d["keywords"] = json.loads(d.get("keywords", "[]"))
            d["question_patterns"] = json.loads(d.get("question_patterns", "[]"))
            for key in _JSON_LIST_FIELDS:
                d[key] = _loads_list(d.get(key))
            d["verified"] = bool(d.get("verified", 0))
            d["has_month_filter"] = bool(d.get("has_month_filter", 0))
            d["has_year_filter"] = bool(d.get("has_year_filter", 0))
            results.append(TaughtQA.from_dict(d))
        return results
    finally:
        conn.close()


def get_taught_qa_by_id(qa_id: str) -> TaughtQA | None:
    """Get a single taught Q&A by ID."""
    conn = _get_conn()
    try:
        row = conn.execute("SELECT * FROM taught_qa WHERE id = ?", (qa_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["embedding"] = json.loads(d.get("embedding", "[]"))
        d["keywords"] = json.loads(d.get("keywords", "[]"))
        d["question_patterns"] = json.loads(d.get("question_patterns", "[]"))
        for key in _JSON_LIST_FIELDS:
            d[key] = _loads_list(d.get(key))
        d["verified"] = bool(d.get("verified", 0))
        d["has_month_filter"] = bool(d.get("has_month_filter", 0))
        d["has_year_filter"] = bool(d.get("has_year_filter", 0))
        return TaughtQA.from_dict(d)
    finally:
        conn.close()


def update_taught_qa_rating(qa_id: str, rating: float) -> bool:
    """Update rating of a taught Q&A."""
    conn = _get_conn()
    try:
        cur = conn.execute(
            "UPDATE taught_qa SET rating = ?, updated_at = ? WHERE id = ?",
            (max(0.0, min(1.0, rating)), _now_iso(), qa_id),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def update_taught_qa_usage(qa_id: str) -> None:
    """Increment usage count."""
    conn = _get_conn()
    try:
        conn.execute(
            "UPDATE taught_qa SET usage_count = usage_count + 1, updated_at = ? WHERE id = ?",
            (_now_iso(), qa_id),
        )
        conn.commit()
    finally:
        conn.close()


def delete_taught_qa(qa_id: str) -> bool:
    """Delete a taught Q&A."""
    conn = _get_conn()
    try:
        cur = conn.execute("DELETE FROM taught_qa WHERE id = ?", (qa_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def update_taught_qa_metadata(
    qa_id: str,
    question: str,
    sql: str,
    table_name: str | None,
) -> bool:
    """Recompute and save metadata for a taught Q&A."""
    metadata = infer_teach_metadata(question, sql, table_name)
    conn = _get_conn()
    try:
        cur = conn.execute("""
            UPDATE taught_qa
            SET intent=?, metric=?, entity_values=?, entity_columns=?,
                entity_roles=?, time_grain=?, time_pattern=?, has_month_filter=?,
                has_year_filter=?, top_n=?, sql_pattern=?, used_columns=?,
                business_rules=?, updated_at=?
            WHERE id=?
        """, (
            metadata["intent"],
            metadata["metric"],
            json.dumps(metadata["entity_values"], ensure_ascii=False),
            json.dumps(metadata["entity_columns"], ensure_ascii=False),
            json.dumps(metadata["entity_roles"], ensure_ascii=False),
            metadata["time_grain"],
            metadata["time_pattern"],
            int(metadata["has_month_filter"]),
            int(metadata["has_year_filter"]),
            metadata["top_n"],
            metadata["sql_pattern"],
            json.dumps(metadata["used_columns"], ensure_ascii=False),
            json.dumps(metadata["business_rules"], ensure_ascii=False),
            _now_iso(),
            qa_id,
        ))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def _embedding_is_valid(vec: list[float] | None) -> bool:
    if not vec or len(vec) < 10:
        return False
    return any(abs(x) > 1e-6 for x in vec)


def reindex_taught_qa(
    qa_id: str,
    *,
    recompute_embedding: bool = True,
    recompute_metadata: bool = True,
) -> TaughtQA | None:
    """Recompute embedding/keywords/metadata for one taught Q&A."""
    qa = get_taught_qa_by_id(qa_id)
    if not qa:
        return None

    embedding = qa.embedding
    keywords = qa.keywords
    if recompute_embedding or not _embedding_is_valid(embedding):
        embedding = compute_embedding(qa.question)
        keywords = compute_tfidf_keywords(qa.question)

    metadata = infer_teach_metadata(qa.question, qa.sql, qa.table_name) if recompute_metadata else {
        "intent": qa.intent,
        "metric": qa.metric,
        "entity_values": qa.entity_values,
        "entity_columns": qa.entity_columns,
        "entity_roles": qa.entity_roles,
        "time_grain": qa.time_grain,
        "time_pattern": getattr(qa, "time_pattern", "none"),
        "has_month_filter": qa.has_month_filter,
        "has_year_filter": qa.has_year_filter,
        "top_n": qa.top_n,
        "sql_pattern": qa.sql_pattern,
        "used_columns": qa.used_columns,
        "business_rules": qa.business_rules,
    }

    conn = _get_conn()
    try:
        conn.execute("""
            UPDATE taught_qa
            SET embedding=?, keywords=?, intent=?, metric=?, entity_values=?, entity_columns=?,
                entity_roles=?, time_grain=?, time_pattern=?, has_month_filter=?, has_year_filter=?,
                top_n=?, sql_pattern=?, used_columns=?, business_rules=?, updated_at=?
            WHERE id=?
        """, (
            json.dumps(embedding, ensure_ascii=False),
            json.dumps(keywords, ensure_ascii=False),
            metadata["intent"],
            metadata["metric"],
            json.dumps(metadata["entity_values"], ensure_ascii=False),
            json.dumps(metadata["entity_columns"], ensure_ascii=False),
            json.dumps(metadata["entity_roles"], ensure_ascii=False),
            metadata["time_grain"],
            metadata.get("time_pattern", "none"),
            int(metadata["has_month_filter"]),
            int(metadata["has_year_filter"]),
            metadata["top_n"],
            metadata["sql_pattern"],
            json.dumps(metadata["used_columns"], ensure_ascii=False),
            json.dumps(metadata["business_rules"], ensure_ascii=False),
            _now_iso(),
            qa_id,
        ))
        conn.commit()
    finally:
        conn.close()

    return get_taught_qa_by_id(qa_id)


def bulk_reindex_taught_qa(*, force_embedding: bool = False, force_metadata: bool = False) -> dict:
    """Reindex all taught Q&A rows and return summary."""
    rows = get_all_taught_qa()
    updated = 0
    embedding_updated = 0
    metadata_updated = 0

    for qa in rows:
        needs_embedding = force_embedding or not _embedding_is_valid(qa.embedding)
        needs_metadata = force_metadata or qa.intent == "unknown" or qa.metric == "unknown" or qa.sql_pattern == "unknown" or getattr(qa, "time_pattern", "none") == "none"
        if not needs_embedding and not needs_metadata:
            continue
        updated_qa = reindex_taught_qa(
            qa.id,
            recompute_embedding=needs_embedding,
            recompute_metadata=needs_metadata,
        )
        if updated_qa:
            updated += 1
            if needs_embedding:
                embedding_updated += 1
            if needs_metadata:
                metadata_updated += 1

    return {
        "total": len(rows),
        "updated": updated,
        "embedding_updated": embedding_updated,
        "metadata_updated": metadata_updated,
    }


def backfill_teach_metadata(force: bool = False) -> int:
    """Backfill retrieval metadata for existing taught Q&A rows."""
    rows = get_all_taught_qa()
    updated = 0
    for qa in rows:
        if not force and qa.intent != "unknown" and qa.metric != "unknown" and qa.sql_pattern != "unknown":
            continue
        if update_taught_qa_metadata(qa.id, qa.question, qa.sql, qa.table_name):
            updated += 1
    if updated:
        logger.info(f"[TEACH_DB] Backfilled metadata for {updated} taught Q&A rows")
    return updated


def get_teach_stats() -> dict:
    """Return teaching statistics."""
    conn = _get_conn()
    try:
        row = conn.execute("""
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN verified = 1 THEN 1 ELSE 0 END) as verified,
                AVG(rating) as avg_rating,
                SUM(usage_count) as total_usage
            FROM taught_qa
        """).fetchone()
        return {
            "total": row["total"] or 0,
            "verified": row["verified"] or 0,
            "avg_rating": round(row["avg_rating"] or 0.0, 3),
            "total_usage": row["total_usage"] or 0,
        }
    finally:
        conn.close()


def migrate_from_query_memory() -> int:
    """Migrate existing templates from query_memory.json to teach.db.

    Safe: only imports templates with verified=True or rating >= 0.5.
    Skips templates that already exist (dedup by question_norm).
    """
    from app.query_memory import load_templates
    from app.text_normalizer import normalize_text

    existing_norms = set(
        row[0] for row in _get_conn().execute(
            "SELECT question_norm FROM taught_qa"
        ).fetchall()
    )

    migrated = 0
    for tmpl in load_templates():
        q_norm = tmpl.get("normalized_question", "") or normalize_text(
            tmpl.get("question_patterns", [""])[0]
        )
        if q_norm in existing_norms:
            continue

        rating = float(tmpl.get("rating", 1.0))
        verified = bool(tmpl.get("verified", True))
        if not verified and rating < 0.5:
            continue

        try:
            save_taught_qa(
                question=tmpl.get("question_patterns", [""])[0],
                sql=tmpl.get("sql", ""),
                table_name=tmpl.get("table_name"),
                rating=rating,
                verified=verified,
                description=tmpl.get("description", ""),
                question_patterns=tmpl.get("question_patterns", []),
            )
            migrated += 1
        except Exception as e:
            logger.warning(f"[TEACH_DB] Migration skip template {tmpl.get('id')}: {e}")

    if migrated > 0:
        logger.info(f"[TEACH_DB] Migrated {migrated} templates from query_memory")
    return migrated
