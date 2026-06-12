"""Schema RAG: SQLite-backed storage for schema chunks with embeddings.

This module provides persistent storage for:
1. Schema chunks (column profiles, business rules, entity definitions)
2. Embedding vectors for each chunk (via OpenAI text-embedding-3-small)
3. Schema hash to detect when rebuild is needed

Tables:
  schema_chunks: individual chunk + embedding + metadata
  schema_hash: tracks current schema version per table

Design:
- All chunks are small, focused pieces (one column, one rule, one entity group)
- Embeddings enable semantic similarity retrieval (cosine similarity)
- Schema hash lets us skip rebuild when table data hasn't changed
- Chunk types: column_profile, business_rule, entity_group, table_overview
"""

import json
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any

from app.text_normalizer import normalize_for_search as _norm

logger = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent.parent
SCHEMA_RAG_DB = BASE_DIR / "memory" / "schema_rag.db"

_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
_EMBEDDING_DIM = 1536
_OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
_USE_EMBEDDINGS = os.getenv("USE_OPENAI_EMBEDDINGS", "1").lower() in ("1", "true", "yes")


# ─── Schema hash utilities ─────────────────────────────────────────────────────

def compute_schema_hash(schema: dict) -> str:
    """Compute a stable hash of the table schema for change detection.

    Hash is based on:
    - table name
    - column names + types + unique counts
    - row count
    - semantic roles version (which roles are defined)
    - business rules version (completed_order_status values, metric columns)
    - entity index version + total distinct values (detect data changes)
    - top values fingerprint per column (detect sample value changes)

    If any of these change, the hash changes and triggers schema rebuild.
    """
    import hashlib

    table_name = schema.get("table_name", "")
    num_rows = schema.get("num_rows", 0)
    num_cols = schema.get("num_cols", 0)

    # Build a stable string from columns
    col_parts = []
    for col in sorted(schema.get("columns", []), key=lambda c: c.get("name", "")):
        cname = col.get('name', '')
        ctype = col.get('inferred_type', '')
        uniq = col.get('unique_count', 0)
        # Include top values fingerprint to detect sample changes
        top_vals = col.get('top_values', [])
        top_fp = ','.join(str(v)[:20] for v in top_vals[:3])
        col_parts.append(f"{cname}:{ctype}:{uniq}:{top_fp}")

    # Semantic roles version: which roles are defined
    sem_roles = schema.get("semantic_roles", {})
    sem_keys = sorted(sem_roles.keys())
    sem_fp = ";".join(f"{k}:{sorted(sem_roles[k].keys())}" for k in sem_keys)

    # Business rules version
    biz = schema.get("business_rules", {})
    biz_parts = []
    # completed_order_status
    cos = biz.get("completed_order_status", {})
    biz_parts.append(f"cos:{cos.get('status_column')}:{sorted(str(v) for v in cos.get('completed_values', []))}")
    # metric_columns
    mc = biz.get("metric_columns", {})
    biz_parts.append(f"mc:{sorted(mc.items())}")
    biz_fp = "|".join(biz_parts)

    # Entity index version from schema metadata
    entity_meta = schema.get("_entity_index_meta", {})
    entity_version = entity_meta.get("scan_version", "unknown")
    entity_total = entity_meta.get("total_distinct_values", 0)
    entity_fp = f"v={entity_version}:n={entity_total}"

    stable_str = (
        f"{table_name}"
        f"|rows={num_rows}"
        f"|cols={num_cols}"
        f"|sem={sem_fp}"
        f"|biz={biz_fp}"
        f"|entity={entity_fp}"
        f"|col_defs=" + "|".join(col_parts)
    )
    return hashlib.md5(stable_str.encode("utf-8")).hexdigest()[:16]


def get_stored_hash(table_name: str) -> str | None:
    """Get the stored schema hash for a table, or None if not yet stored."""
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT schema_hash FROM schema_hash WHERE table_name = ?",
            (table_name,),
        ).fetchone()
        return row["schema_hash"] if row else None
    finally:
        conn.close()


def save_schema_hash(table_name: str, schema_hash: str) -> None:
    """Save or update the schema hash for a table."""
    conn = _get_conn()
    try:
        conn.execute("""
            INSERT INTO schema_hash (table_name, schema_hash, updated_at)
            VALUES (?, ?, datetime('now'))
            ON CONFLICT(table_name) DO UPDATE SET
                schema_hash = excluded.schema_hash,
                updated_at = excluded.updated_at
        """, (table_name, schema_hash))
        conn.commit()
    finally:
        conn.close()


def needs_rebuild(table_name: str, schema: dict) -> bool:
    """Return True if the stored schema hash differs from current schema hash."""
    # Inject entity_index_meta so hash is consistent with what was stored
    schema = dict(schema) if schema else schema
    if schema:
        try:
            from app.entity_value_index_builder import load_entity_value_index
            entity_idx = load_entity_value_index(table_name)
            if entity_idx and "_meta" in entity_idx:
                schema["_entity_index_meta"] = entity_idx["_meta"]
        except Exception:
            pass
    current_hash = compute_schema_hash(schema)
    stored_hash = get_stored_hash(table_name)
    if stored_hash is None:
        return True
    return current_hash != stored_hash


# ─── DB init ──────────────────────────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    """Get a connection to the schema RAG DB."""
    SCHEMA_RAG_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(SCHEMA_RAG_DB), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db() -> None:
    conn = _get_conn()
    try:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS schema_chunks (
            id              TEXT PRIMARY KEY,
            table_name      TEXT NOT NULL,
            chunk_type      TEXT NOT NULL,
            column_name     TEXT,
            content         TEXT NOT NULL,
            embedding       TEXT NOT NULL DEFAULT '[]',
            metadata        TEXT NOT NULL DEFAULT '{}',
            schema_hash     TEXT NOT NULL,
            chunk_order     INTEGER DEFAULT 0,
            created_at      TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS schema_hash (
            table_name      TEXT PRIMARY KEY,
            schema_hash     TEXT NOT NULL,
            updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_table ON schema_chunks(table_name);
        CREATE INDEX IF NOT EXISTS idx_chunks_type ON schema_chunks(chunk_type);
        CREATE INDEX IF NOT EXISTS idx_chunks_col ON schema_chunks(column_name);
        CREATE INDEX IF NOT EXISTS idx_chunks_hash ON schema_chunks(schema_hash);
        """)
        conn.commit()
    finally:
        conn.close()


_init_db()


# ─── Embedding helpers ────────────────────────────────────────────────────────

def _is_nonzero_vector(vec: list[float]) -> bool:
    """Check if a vector has meaningful (non-zero) values."""
    if not vec or len(vec) < 10:
        return False
    return any(abs(x) > 1e-6 for x in vec)


def compute_chunk_embedding(text: str) -> list[float]:
    """Compute embedding vector for a text chunk via OpenAI."""
    if not _USE_EMBEDDINGS:
        return [0.0] * _EMBEDDING_DIM

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        return [0.0] * _EMBEDDING_DIM

    try:
        import openai
        client = openai.OpenAI(api_key=api_key, base_url=_OPENAI_BASE_URL)
        resp = client.embeddings.create(
            model=_EMBEDDING_MODEL,
            input=text[:8000],  # Truncate to stay within token limits
        )
        return resp.data[0].embedding
    except Exception as e:
        logger.warning(f"[SCHEMA_EMBED] Embedding failed: {e}")
        return [0.0] * _EMBEDDING_DIM


# ─── Cosine similarity ────────────────────────────────────────────────────────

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


# ─── CRUD ────────────────────────────────────────────────────────────────────

def save_chunk(
    chunk_id: str,
    table_name: str,
    chunk_type: str,
    content: str,
    embedding: list[float],
    column_name: str | None = None,
    metadata: dict | None = None,
    schema_hash: str = "",
    chunk_order: int = 0,
) -> None:
    """Save a single schema chunk with its embedding."""
    conn = _get_conn()
    try:
        conn.execute("""
            INSERT INTO schema_chunks
                (id, table_name, chunk_type, column_name, content, embedding,
                 metadata, schema_hash, chunk_order, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(id) DO UPDATE SET
                content = excluded.content,
                embedding = excluded.embedding,
                metadata = excluded.metadata,
                schema_hash = excluded.schema_hash,
                chunk_order = excluded.chunk_order,
                updated_at = datetime('now')
        """, (
            chunk_id,
            table_name,
            chunk_type,
            column_name,
            content,
            json.dumps(embedding, ensure_ascii=False),
            json.dumps(metadata or {}, ensure_ascii=False),
            schema_hash,
            chunk_order,
        ))
        conn.commit()
    finally:
        conn.close()


def delete_table_chunks(table_name: str) -> int:
    """Delete all chunks for a table. Returns number of chunks deleted."""
    conn = _get_conn()
    try:
        cur = conn.execute(
            "DELETE FROM schema_chunks WHERE table_name = ?",
            (table_name,),
        )
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def get_chunks_by_type(table_name: str, chunk_type: str) -> list[dict]:
    """Get all chunks of a specific type for a table."""
    conn = _get_conn()
    try:
        rows = conn.execute("""
            SELECT * FROM schema_chunks
            WHERE table_name = ? AND chunk_type = ?
            ORDER BY chunk_order
        """, (table_name, chunk_type)).fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()


def get_all_chunks(table_name: str) -> list[dict]:
    """Get all chunks for a table."""
    conn = _get_conn()
    try:
        rows = conn.execute("""
            SELECT * FROM schema_chunks
            WHERE table_name = ?
            ORDER BY chunk_type, chunk_order
        """, (table_name,)).fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()


def _row_to_dict(row: sqlite3.Row) -> dict:
    """Convert a database row to a dict."""
    d = dict(row)
    d["embedding"] = json.loads(d.get("embedding", "[]"))
    d["metadata"] = json.loads(d.get("metadata", "{}"))
    return d


# ─── High-level: Build chunks from schema ─────────────────────────────────────

def build_and_save_chunks(schema: dict) -> dict[str, int]:
    """Build all schema chunks from a table schema and save to DB.

    Creates the following chunk types:
    - table_overview: overall description of the table
    - column_profile: one chunk per column
    - business_rule: one chunk per business rule
    - entity_group: one chunk per entity group (brand, category, etc.)

    Returns dict of chunk_type -> count saved.
    """
    table_name = schema.get("table_name", "")
    schema_hash = compute_schema_hash(schema)

    # Check if rebuild needed
    stored_hash = get_stored_hash(table_name)
    if stored_hash == schema_hash:
        logger.info(f"[SCHEMA_RAG] Schema hash unchanged for '{table_name}', skipping rebuild")
        chunks = get_all_chunks(table_name)
        counts = {}
        for c in chunks:
            ct = c["chunk_type"]
            counts[ct] = counts.get(ct, 0) + 1
        return counts

    # Delete old chunks
    deleted = delete_table_chunks(table_name)
    logger.info(f"[SCHEMA_RAG] Deleted {deleted} old chunks for '{table_name}'")

    counts: dict[str, int] = {}

    # ── 1. Table overview ───────────────────────────────────────────────
    overview = _build_table_overview_chunk(schema)
    save_chunk(
        chunk_id=f"{table_name}__overview",
        table_name=table_name,
        chunk_type="table_overview",
        content=overview["content"],
        embedding=overview["embedding"],
        metadata=overview["metadata"],
        schema_hash=schema_hash,
        chunk_order=0,
    )
    counts["table_overview"] = 1

    # ── 2. Column chunks ─────────────────────────────────────────────────
    col_chunks = _build_column_chunks(schema, schema_hash)
    for order, chunk in enumerate(col_chunks):
        save_chunk(
            chunk_id=chunk["id"],
            table_name=table_name,
            chunk_type="column_profile",
            content=chunk["content"],
            embedding=chunk["embedding"],
            column_name=chunk["column_name"],
            metadata=chunk["metadata"],
            schema_hash=schema_hash,
            chunk_order=order + 1,
        )
    counts["column_profile"] = len(col_chunks)

    # ── 3. Business rule chunks ─────────────────────────────────────────
    rule_chunks = _build_business_rule_chunks(schema, schema_hash)
    for order, chunk in enumerate(rule_chunks):
        save_chunk(
            chunk_id=chunk["id"],
            table_name=table_name,
            chunk_type="business_rule",
            content=chunk["content"],
            embedding=chunk["embedding"],
            metadata=chunk["metadata"],
            schema_hash=schema_hash,
            chunk_order=order + 1,
        )
    counts["business_rule"] = len(rule_chunks)

    # ── 4. Entity group chunks ───────────────────────────────────────────
    entity_chunks = _build_entity_group_chunks(schema, schema_hash)
    for order, chunk in enumerate(entity_chunks):
        save_chunk(
            chunk_id=chunk["id"],
            table_name=table_name,
            chunk_type="entity_group",
            content=chunk["content"],
            embedding=chunk["embedding"],
            metadata=chunk["metadata"],
            schema_hash=schema_hash,
            chunk_order=order + 1,
        )
    counts["entity_group"] = len(entity_chunks)

    # Save schema hash
    save_schema_hash(table_name, schema_hash)

    total = sum(counts.values())
    logger.info(f"[SCHEMA_RAG] Saved {total} chunks for '{table_name}': {counts}")
    return counts


# ─── Chunk builders ───────────────────────────────────────────────────────────

def _build_table_overview_chunk(schema: dict) -> dict:
    """Build the table overview chunk."""
    table_name = schema.get("table_name", "")
    num_rows = schema.get("num_rows", 0)
    num_cols = schema.get("num_cols", 0)
    date_range = schema.get("data_date_range", {})

    sem = schema.get("semantic_roles", {})
    entity_summary = []
    for role in ["brand", "customer", "product", "salesperson", "category"]:
        rinfo = sem.get(role, {})
        cols = rinfo.get("columns", [])
        if cols:
            entity_summary.append(f"{role}: {', '.join(cols)}")

    content = f"""Bang {table_name} co {num_cols} cot, {num_rows} dong.
Cac cot chinh: {', '.join(entity_summary)}.
Ngay: {date_range.get('min', '?')} -> {date_range.get('max', '?')}."""
    content += "\nCac cot trong bang: " + ", ".join(c.get("name", "") for c in schema.get("columns", []))

    return {
        "id": f"{table_name}__overview",
        "content": content,
        "embedding": compute_chunk_embedding(content),
        "metadata": {
            "table_name": table_name,
            "num_rows": num_rows,
            "num_cols": num_cols,
        },
    }


def _build_column_chunks(schema: dict, schema_hash: str) -> list[dict]:
    """Build one chunk per column."""
    table_name = schema.get("table_name", "")
    sem = schema.get("semantic_roles", {})
    fc = schema.get("field_catalog", {})
    vk = schema.get("value_knowledge", {})

    # Build role lookup
    role_by_col: dict[str, str] = {}
    for role, rinfo in sem.items():
        for key in ["id_columns", "name_columns", "code_columns", "columns"]:
            for col in rinfo.get(key, []):
                if col not in role_by_col:
                    role_by_col[col] = role

    chunks = []
    for col in schema.get("columns", []):
        cname = col.get("name", "")
        dtype = col.get("inferred_type", "text")
        unique = col.get("unique_count", 0)
        null_pct = col.get("null_percent", 0)
        role = role_by_col.get(cname, "unknown")

        fc_info = fc.get(cname, {})
        vk_info = vk.get(cname, {})

        # Build content
        lines = [f"Cot {cname} trong bang {table_name}:"]
        lines.append(f"- Loai du lieu: {dtype}")
        lines.append(f"- So gia tri khac nhau: {unique}")
        if null_pct < 100:
            lines.append(f"- Ty le null: {null_pct:.1f}%")

        if role != "unknown":
            lines.append(f"- Vai tro nghiệp vu: {role}")

        meaning = fc_info.get("business_meaning", "")
        if meaning:
            lines.append(f"- Y nghia: {meaning}")

        use_for = fc_info.get("use_for", [])
        if use_for:
            lines.append(f"- Dung de: {', '.join(use_for[:3])}")

        aliases = fc_info.get("aliases", [])
        if aliases:
            lines.append(f"- Ten khac: {', '.join(aliases[:5])}")

        # Sample values from value_knowledge
        top_vals = vk_info.get("top_values", [])
        if top_vals:
            sample = ", ".join(str(v) for v in top_vals[:10])
            lines.append(f"- Gia tri vi du: {sample}")

        # Normalized column availability
        if fc_info.get("has_norm_column"):
            lines.append(f"- Co cot _norm: {cname}_norm")
        if fc_info.get("has_compact_column"):
            lines.append(f"- Co cot _compact: {cname}_compact")

        content = "\n".join(lines)

        chunks.append({
            "id": f"{table_name}__col__{cname}",
            "column_name": cname,
            "content": content,
            "embedding": compute_chunk_embedding(content),
            "metadata": {
                "table_name": table_name,
                "column_name": cname,
                "role": role,
                "dtype": dtype,
                "unique_count": unique,
                "has_norm": fc_info.get("has_norm_column", False),
                "has_compact": fc_info.get("has_compact_column", False),
            },
        })

    return chunks


def _build_business_rule_chunks(schema: dict, schema_hash: str) -> list[dict]:
    """Build one chunk per business rule."""
    table_name = schema.get("table_name", "")
    br = schema.get("business_rules", {})
    sem = schema.get("semantic_roles", {})
    chunks = []

    # ── Completed order rule ──────────────────────────────────────────────
    cos = br.get("completed_order_status", {})
    if cos:
        rule_content = cos.get("rule", "")
        if rule_content:
            content = f"Business rule - Completed order:\n{rule_content}"
            chunks.append({
                "id": f"{table_name}__rule_completed_order",
                "content": content,
                "embedding": compute_chunk_embedding(content),
                "metadata": {
                    "table_name": table_name,
                    "rule_type": "completed_order_status",
                    "raw": cos,
                },
            })

    # ── Zero value filter ────────────────────────────────────────────────
    zvf = br.get("zero_value_filter", {})
    if zvf:
        rule_content = zvf.get("rule", "")
        if rule_content:
            content = f"Business rule - Zero value filter:\n{rule_content}"
            chunks.append({
                "id": f"{table_name}__rule_zero_value",
                "content": content,
                "embedding": compute_chunk_embedding(content),
                "metadata": {
                    "table_name": table_name,
                    "rule_type": "zero_value_filter",
                    "raw": zvf,
                },
            })

    # ── Metric columns ───────────────────────────────────────────────────
    mc = br.get("metric_columns", {})
    if mc:
        revenue_col = mc.get("revenue", [])
        qty_col = mc.get("quantity_sold", [])
        price_col = mc.get("price", [])
        cost_col = mc.get("cost", [])

        parts = []
        if revenue_col:
            parts.append(f"Doanh thu/revenue: cot {revenue_col[0] if isinstance(revenue_col, list) else revenue_col}")
        if qty_col:
            parts.append(f"So luong/quantity: cot {qty_col[0] if isinstance(qty_col, list) else qty_col}")
        if price_col:
            parts.append(f"Gia/price: cot {price_col[0] if isinstance(price_col, list) else price_col}")
        if cost_col:
            parts.append(f"Gia von/cost: cot {cost_col[0] if isinstance(cost_col, list) else cost_col}")

        if parts:
            content = "Business rule - Metric columns:\n" + "\n".join(f"- {p}" for p in parts)
            chunks.append({
                "id": f"{table_name}__rule_metric_columns",
                "content": content,
                "embedding": compute_chunk_embedding(content),
                "metadata": {
                    "table_name": table_name,
                    "rule_type": "metric_columns",
                    "raw": mc,
                },
            })

    # ── Order count rule ─────────────────────────────────────────────────
    # Derived from semantic roles
    date_col = None
    order_id_col = None
    status_col = None

    date_info = sem.get("date", {})
    date_col = date_info.get("primary_date_column")

    order_info = sem.get("order", {})
    order_id_col = order_info.get("id_columns", [""])[0] if order_info.get("id_columns") else None

    status_info = sem.get("status", {})
    status_col = status_info.get("columns", [""])[0] if status_info.get("columns") else None

    if order_id_col and date_col and status_col:
        content = (
            f"Business rule - Order counting:\n"
            f"- Cot ma don hang: {order_id_col}\n"
            f"- Cot ngay: {date_col}\n"
            f"- Cot trang thai: {status_col}\n"
            f"- Khi dem so don: phai GROUP BY {order_id_col} truoc roi dem ben ngoai.\n"
            f"- Vi du: SELECT COUNT(*) FROM (SELECT {order_id_col} FROM bang WHERE ... GROUP BY {order_id_col} HAVING SUM(total) > 0) t;"
        )
        chunks.append({
            "id": f"{table_name}__rule_order_count",
            "content": content,
            "embedding": compute_chunk_embedding(content),
            "metadata": {
                "table_name": table_name,
                "rule_type": "order_count",
                "order_id_col": order_id_col,
                "date_col": date_col,
                "status_col": status_col,
            },
        })

    return chunks


def _build_entity_group_chunks(schema: dict, schema_hash: str) -> list[dict]:
    """Build one chunk per entity group (brand, category, customer, product)."""
    table_name = schema.get("table_name", "")
    sem = schema.get("semantic_roles", {})
    chunks = []

    ENTITY_ROLES = ["brand", "customer", "product", "salesperson", "category"]

    for role in ENTITY_ROLES:
        rinfo = sem.get(role, {})
        id_cols = rinfo.get("id_columns", [])
        name_cols = rinfo.get("name_columns", [])
        code_cols = rinfo.get("code_columns", [])
        metric_cols = rinfo.get("metric_columns", [])

        if not (id_cols or name_cols or code_cols):
            continue

        lines = [f"Entity group: {role}"]

        if id_cols:
            lines.append(f"- Cot ID: {', '.join(id_cols)}")
        if name_cols:
            lines.append(f"- Cot ten: {', '.join(name_cols)}")
        if code_cols:
            lines.append(f"- Cot ma: {', '.join(code_cols)}")
        if metric_cols:
            lines.append(f"- Cot tinh: {', '.join(metric_cols)}")

        confidence = rinfo.get("confidence", 0)
        lines.append(f"- Do chinh xac nhan dang: {confidence:.2f}")

        content = "\n".join(lines)
        chunks.append({
            "id": f"{table_name}__entity_{role}",
            "content": content,
            "embedding": compute_chunk_embedding(content),
            "metadata": {
                "table_name": table_name,
                "entity_role": role,
                "id_columns": id_cols,
                "name_columns": name_cols,
                "code_columns": code_cols,
                "confidence": confidence,
            },
        })

    return chunks


# ─── Retrieval ────────────────────────────────────────────────────────────────

def retrieve_chunks(
    table_name: str,
    query_embedding: list[float],
    chunk_types: list[str] | None = None,
    top_k: int = 8,
    min_score: float = 0.0,
) -> list[dict]:
    """Retrieve top-K relevant schema chunks using cosine similarity.

    Args:
        table_name: The table to search within
        query_embedding: Embedding vector of the user question
        chunk_types: Optional list of chunk types to filter (e.g. ["column_profile", "business_rule"])
        top_k: Maximum number of chunks to return
        min_score: Minimum cosine similarity score (0-1)

    Returns:
        List of chunk dicts sorted by relevance (highest first).
        Each chunk has: id, chunk_type, column_name, content, embedding, metadata, score
    """
    if not query_embedding or not _is_nonzero_vector(query_embedding):
        return []

    conn = _get_conn()
    try:
        if chunk_types:
            type_placeholder = ",".join(["?" for _ in chunk_types])
            rows = conn.execute(f"""
                SELECT * FROM schema_chunks
                WHERE table_name = ? AND chunk_type IN ({type_placeholder})
                ORDER BY chunk_type, chunk_order
            """, [table_name] + list(chunk_types)).fetchall()
        else:
            rows = conn.execute("""
                SELECT * FROM schema_chunks
                WHERE table_name = ?
                ORDER BY chunk_type, chunk_order
            """, (table_name,)).fetchall()

        scored = []
        for row in rows:
            chunk = _row_to_dict(row)
            emb = chunk.get("embedding", [])
            if emb and _is_nonzero_vector(emb):
                score = _cosine_similarity(query_embedding, emb)
            else:
                # Fallback: fuzzy match on content using keyword overlap
                content = chunk.get("content", "")
                score = _content_keyword_score(content, query_embedding)

            chunk["score"] = round(score, 4)
            scored.append(chunk)

        # Sort by score descending
        scored.sort(key=lambda c: c["score"], reverse=True)
        return scored[:top_k]

    finally:
        conn.close()


def _content_keyword_score(content: str, query_embedding: list[float]) -> float:
    """Keyword-based fallback score when embedding is unavailable.

    Uses column name matching + keyword overlap to score columns.
    Returns a score in [0, 1].
    """
    import re
    from app.text_normalizer import normalize_for_search as _nq

    if not content:
        return 0.0

    # Extract meaningful words from content
    words = re.findall(r"[\w]+", content.lower())
    stop = {"cot", "trong", "bang", "loai", "du lieu", "ma", "ten", "id", "so",
            "vai tro", "y nghia", "dung de", "gia tri", "vi du", "cot norm",
            "compact", "chi tiet", "so gia", "khac nhau", "ty le"}
    words = [w for w in words if len(w) >= 2 and w not in stop]
    unique_words = set(words)
    base = len(unique_words) * 0.02

    # Check if content has meaningful business terms
    business_terms = {
        "brand": 0.4, "thuong hieu": 0.4,
        "category": 0.4, "danh muc": 0.4,
        "customer": 0.4, "khach hang": 0.4,
        "product": 0.4, "san pham": 0.4,
        "order": 0.3, "don hang": 0.3,
        "date": 0.3, "ngay": 0.3,
        "revenue": 0.3, "doanh thu": 0.3,
        "quantity": 0.3, "so luong": 0.3,
        "status": 0.2, "trang thai": 0.2,
        "price": 0.2, "gia": 0.2,
    }
    term_bonus = 0.0
    for term, bonus in business_terms.items():
        if term in content.lower():
            term_bonus = max(term_bonus, bonus)

    return max(0.10, min(0.55, base + term_bonus))


def get_relevant_columns(question: str, table_name: str, top_k: int = 5) -> list[dict]:
    """Convenience: get only column_profile chunks relevant to a question."""
    if not _USE_EMBEDDINGS or not os.getenv("OPENAI_API_KEY"):
        # Fallback: return all column chunks without scoring
        return get_chunks_by_type(table_name, "column_profile")[:top_k]

    q_emb = compute_chunk_embedding(question)
    return retrieve_chunks(
        table_name,
        q_emb,
        chunk_types=["column_profile"],
        top_k=top_k,
        min_score=0.3,
    )


def get_relevant_rules(question: str, table_name: str) -> list[dict]:
    """Convenience: get business_rule chunks relevant to a question."""
    if not _USE_EMBEDDINGS or not os.getenv("OPENAI_API_KEY"):
        return get_chunks_by_type(table_name, "business_rule")

    q_emb = compute_chunk_embedding(question)
    return retrieve_chunks(
        table_name,
        q_emb,
        chunk_types=["business_rule"],
        top_k=5,
        min_score=0.2,
    )


def get_relevant_entities(question: str, table_name: str) -> list[dict]:
    """Convenience: get entity_group chunks relevant to a question."""
    if not _USE_EMBEDDINGS or not os.getenv("OPENAI_API_KEY"):
        return get_chunks_by_type(table_name, "entity_group")

    q_emb = compute_chunk_embedding(question)
    return retrieve_chunks(
        table_name,
        q_emb,
        chunk_types=["entity_group"],
        top_k=5,
        min_score=0.2,
    )


def get_table_overview(table_name: str) -> dict | None:
    """Get the table overview chunk."""
    chunks = get_chunks_by_type(table_name, "table_overview")
    return chunks[0] if chunks else None


# ─── Stats ────────────────────────────────────────────────────────────────────

def get_schema_rag_stats() -> dict:
    """Return storage statistics."""
    conn = _get_conn()
    try:
        total = conn.execute("SELECT COUNT(*) FROM schema_chunks").fetchone()[0]
        by_type = {}
        rows = conn.execute("""
            SELECT chunk_type, COUNT(*) FROM schema_chunks GROUP BY chunk_type
        """).fetchall()
        for r in rows:
            by_type[r[0]] = r[1]

        tables = conn.execute(
            "SELECT COUNT(DISTINCT table_name) FROM schema_chunks"
        ).fetchone()[0]

        return {
            "total_chunks": total,
            "by_type": by_type,
            "tables_with_chunks": tables,
            "db_path": str(SCHEMA_RAG_DB),
        }
    finally:
        conn.close()
