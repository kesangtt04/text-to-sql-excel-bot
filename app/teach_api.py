"""Teach & Test API - CRUD for Q&A and RAG testing endpoints."""

import json
import logging
import os
import re
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.db_engine import execute_sql
from app.prompt_builder import build_single_table_prompt
from app.rag_engine import (
    layer1_retrieve,
    rag_answer,
    RAGCandidate,
)
from app.teach_db import (
    TaughtQA,
    delete_taught_qa,
    get_all_taught_qa,
    save_taught_qa,
    update_taught_qa_metadata,
    update_taught_qa_rating,
    reindex_taught_qa,
    bulk_reindex_taught_qa,
)
from app.openai_client import get_openai_client
from app.response_cleaner import clean_model_output
from app.sql_guard import validate_columns, validate_output, validate_sql_joins
from app.table_registry import get_all_tables, table_exists

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/teach", tags=["teach"])

# In local dev, no auth needed
_LOCAL_USER = {"id": 0, "username": "local", "role": "developer"}


def _normalize_name_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _build_table_name_variants(table_name: str) -> set[str]:
    base = table_name.strip().lower()
    variants = {
        base,
        f"sale_{base}",
        f"tbl_{base}",
        f"table_{base}",
        f"data_{base}",
    }
    if base.startswith("sale_"):
        variants.add(base[len("sale_"):])
    if base.startswith("tbl_"):
        variants.add(base[len("tbl_"):])
    if base.startswith("table_"):
        variants.add(base[len("table_"):])
    if base.startswith("data_"):
        variants.add(base[len("data_"):])
    return {v for v in variants if v}


def _replace_table_reference(sql: str, source_name: str, target_name: str) -> str:
    patterns = [
        (rf'(?<![A-Za-z0-9_])"{re.escape(source_name)}"(?![A-Za-z0-9_])', f'"{target_name}"'),
        (rf'(?<![A-Za-z0-9_])\[{re.escape(source_name)}\](?![A-Za-z0-9_])', f'"{target_name}"'),
        (rf'(?<![A-Za-z0-9_])`{re.escape(source_name)}`(?![A-Za-z0-9_])', f'"{target_name}"'),
        (rf'(?<![A-Za-z0-9_]){re.escape(source_name)}(?![A-Za-z0-9_])', f'"{target_name}"'),
    ]
    updated = sql
    for pattern, replacement in patterns:
        updated = re.sub(pattern, replacement, updated, flags=re.IGNORECASE)
    return updated


def _canonicalize_sql_table_names(sql: str, preferred_table_name: str | None = None) -> str:
    tables = get_all_tables()
    if not tables:
        return sql

    canonical_map: dict[str, str] = {}
    normalized_to_canonical: dict[str, str] = {}

    for table in tables:
        canonical = (table.get("table_name") or "").strip()
        if not canonical:
            continue
        for variant in _build_table_name_variants(canonical):
            canonical_map[variant] = canonical
            normalized_to_canonical[_normalize_name_token(variant)] = canonical

    if preferred_table_name:
        preferred = preferred_table_name.strip()
        if preferred:
            for variant in _build_table_name_variants(preferred):
                canonical_map[variant] = preferred
                normalized_to_canonical[_normalize_name_token(variant)] = preferred

    table_like_names = set(re.findall(r'\b(?:FROM|JOIN|UPDATE|INTO)\s+(?:"([^"]+)"|\[([^\]]+)\]|`([^`]+)`|([A-Za-z_][A-Za-z0-9_]*))', sql, flags=re.IGNORECASE))
    flattened_names = [next((part for part in match if part), "") for match in table_like_names]

    updated_sql = sql
    for raw_name in flattened_names:
        candidate = raw_name.strip()
        if not candidate:
            continue
        canonical = canonical_map.get(candidate.lower())
        if not canonical:
            canonical = normalized_to_canonical.get(_normalize_name_token(candidate))
        if canonical and canonical.lower() != candidate.lower():
            updated_sql = _replace_table_reference(updated_sql, candidate, canonical)

    return updated_sql


# ─── Request/Response models ─────────────────────────────────────────────────

class SaveQARequest(BaseModel):
    question: str
    sql: str
    table_name: str | None = None
    description: str | None = ""


class UpdateQARequest(BaseModel):
    question: str | None = None
    sql: str | None = None
    table_name: str | None = None
    description: str | None = None


class TestQuestionRequest(BaseModel):
    question: str
    table_name: str | None = None


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _cand_to_dict(c: RAGCandidate) -> dict:
    return {
        "qa_id": c.qa_id,
        "question": c.question,
        "question_norm": c.question_norm,
        "sql": c.sql,
        "table_name": c.table_name,
        "rating": c.rating,
        "verified": c.verified,
        "usage_count": c.usage_count,
        # Hybrid retrieval scores
        "bi_encoder_score": round(c.bi_encoder_score, 4),
        "bm25_score": round(c.bm25_score, 4),
        "cross_encoder_score": round(c.cross_encoder_score, 4),
        "fuzzy_score": round(c.fuzzy_score, 4),
        "hybrid_score": round(c.hybrid_score, 4),
        "final_score": round(c.final_score or c.hybrid_score, 4),
        # Metadata scores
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
    }


def _qa_to_dict(q: TaughtQA) -> dict:
    return {
        "id": q.id,
        "question": q.question,
        "question_norm": q.question_norm,
        "sql": q.sql,
        "table_name": q.table_name,
        "rating": q.rating,
        "verified": q.verified,
        "usage_count": q.usage_count,
        "created_at": q.created_at,
        "updated_at": q.updated_at,
        "metadata": {
            "intent": q.intent,
            "metric": q.metric,
            "entity_values": q.entity_values,
            "entity_columns": q.entity_columns,
            "entity_roles": q.entity_roles,
            "time_grain": q.time_grain,
            "has_month_filter": q.has_month_filter,
            "has_year_filter": q.has_year_filter,
            "top_n": q.top_n,
            "sql_pattern": q.sql_pattern,
            "used_columns": q.used_columns,
            "business_rules": q.business_rules,
        },
    }


def _validate_teach_sql(sql: str) -> None:
    is_safe, safety_error = validate_output(sql)
    if not is_safe:
        logger.warning("[TEACH_VALIDATE] validate_output failed: %s | sql=%s", safety_error, sql)
        raise HTTPException(status_code=400, detail=f"SQL khong hop le: {safety_error}")

    col_ok, col_error, _ = validate_columns(sql)
    if not col_ok:
        logger.warning("[TEACH_VALIDATE] validate_columns failed: %s | sql=%s", col_error, sql)
        raise HTTPException(status_code=400, detail=f"Cot trong SQL khong hop le: {col_error}")

    try:
        join_valid, join_error = validate_sql_joins(sql)
        if not join_valid:
            logger.warning("[TEACH_VALIDATE] validate_sql_joins failed: %s | sql=%s", join_error, sql)
            raise HTTPException(status_code=400, detail=f"JOIN khong hop le: {join_error}")
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("[TEACH_VALIDATE] validate_sql_joins crashed but was ignored: %s | sql=%s", exc, sql)
        pass


# ─── CRUD Endpoints ───────────────────────────────────────────────────────────

def _validate_sql_for_test(sql: str) -> tuple[bool, str | None]:
    is_safe, safety_error = validate_output(sql)
    if not is_safe:
        return False, safety_error

    col_ok, col_error, _ = validate_columns(sql)
    if not col_ok:
        return False, col_error

    try:
        join_valid, join_error = validate_sql_joins(sql)
        if not join_valid:
            return False, join_error
    except Exception:
        pass

    return True, None


@router.get("/qa")
async def list_qa(
    table_name: str | None = None,
):
    """List all taught Q&A pairs, optionally filtered by table."""
    items = get_all_taught_qa(table_name=table_name)
    return {
        "success": True,
        "items": [_qa_to_dict(q) for q in items],
        "total": len(items),
    }


@router.post("/qa")
async def create_qa(req: SaveQARequest):
    """Add a new Q&A pair. Embedding is computed automatically."""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Cau hoi khong duoc trong")
    if not req.sql.strip():
        raise HTTPException(status_code=400, detail="SQL khong duoc trong")

    # Validate table exists
    if req.table_name and not table_exists(req.table_name):
        raise HTTPException(status_code=400, detail=f"Bang '{req.table_name}' khong ton tai")

    sql = _canonicalize_sql_table_names(req.sql.strip(), req.table_name)
    _validate_teach_sql(sql)

    qa = save_taught_qa(
        question=req.question.strip(),
        sql=sql,
        table_name=req.table_name,
        description=req.description or "",
    )

    return {
        "success": True,
        "item": _qa_to_dict(qa),
    }


@router.put("/qa/{qa_id}")
async def edit_qa(qa_id: str, req: UpdateQARequest):
    """Update a taught Q&A and automatically refresh embedding/metadata when needed."""
    from app.teach_db import get_taught_qa_by_id, _get_conn, _now_iso, compute_embedding, compute_tfidf_keywords

    existing = get_taught_qa_by_id(qa_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Khong tim thay cau hoi nay")

    if req.table_name and not table_exists(req.table_name):
        raise HTTPException(status_code=400, detail=f"Bang '{req.table_name}' khong ton tai")

    from app.text_normalizer import normalize_text
    question = req.question.strip() if req.question is not None else existing.question
    table_name = req.table_name if req.table_name is not None else existing.table_name
    sql = _canonicalize_sql_table_names(req.sql.strip() if req.sql is not None else existing.sql, table_name)
    question_norm = normalize_text(question)

    _validate_teach_sql(sql)

    question_changed = question != existing.question
    sql_changed = sql != existing.sql
    table_changed = table_name != existing.table_name

    embedding = existing.embedding
    keywords = existing.keywords
    if question_changed:
        embedding = compute_embedding(question)
        keywords = compute_tfidf_keywords(question)

    conn = _get_conn()
    try:
        conn.execute("""
            UPDATE taught_qa
            SET question=?, question_norm=?, sql=?, table_name=?, embedding=?, keywords=?,
                updated_at=?
            WHERE id=?
        """, (
            question,
            question_norm,
            sql,
            table_name,
            json.dumps(embedding, ensure_ascii=False),
            json.dumps(keywords, ensure_ascii=False),
            _now_iso(),
            qa_id,
        ))
        conn.commit()
    finally:
        conn.close()

    if question_changed or sql_changed or table_changed:
        reindex_taught_qa(
            qa_id,
            recompute_embedding=question_changed,
            recompute_metadata=True,
        )
    updated = get_taught_qa_by_id(qa_id)
    return {
        "success": True,
        "item": _qa_to_dict(updated),
    }


@router.post("/qa/{qa_id}/reindex")
async def reindex_qa(qa_id: str):
    """Recompute embedding and metadata for a Q&A pair."""
    updated = reindex_taught_qa(qa_id, recompute_embedding=True, recompute_metadata=True)
    if not updated:
        raise HTTPException(status_code=404, detail="Khong tim thay cau hoi nay")
    return {
        "success": True,
        "message": f"Da tinh lai embedding va metadata cho cau hoi {qa_id}",
        "item": _qa_to_dict(updated),
    }


@router.post("/qa/reindex")
async def bulk_reindex_qa(force_embedding: bool = False, force_metadata: bool = False):
    """Bulk reindex all taught Q&A rows."""
    result = bulk_reindex_taught_qa(
        force_embedding=force_embedding,
        force_metadata=force_metadata,
    )
    return {
        "success": True,
        "message": "Da reindex toan bo taught Q&A",
        **result,
    }


@router.put("/qa/{qa_id}/rating")
async def rate_qa(qa_id: str, rating: float):
    """Update rating for a Q&A pair (0.0 - 1.0)."""
    ok = update_taught_qa_rating(qa_id, rating)
    if not ok:
        raise HTTPException(status_code=404, detail="Khong tim thay cau hoi nay")
    return {"success": True}


@router.delete("/qa/{qa_id}")
async def remove_qa(qa_id: str):
    """Delete a taught Q&A pair."""
    ok = delete_taught_qa(qa_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Khong tim thay cau hoi nay")
    return {"success": True}


# ─── Test Endpoint ────────────────────────────────────────────────────────────

@router.post("/retrieve")
async def retrieve_candidates(req: TestQuestionRequest):
    """
    Layer 1 retrieval only — returns top-5 similar Q&A without SQL generation or execution.
    Used for testing/debugging the retrieval quality.
    """
    question = req.question.strip()
    table_name = req.table_name

    if not question:
        raise HTTPException(status_code=400, detail="Cau hoi khong duoc trong")

    available = [t["table_name"] for t in get_all_tables()]
    if not available:
        raise HTTPException(status_code=400, detail="Chua co bang nao trong he thong")

    if not table_name:
        table_name = available[0]

    candidates = layer1_retrieve(question, table_name=table_name, top_k=5)
    logger.info(f"[TEACH_RETRIEVE] Retrieved {len(candidates)} candidates for: {question[:60]}")

    return {
        "success": True,
        "question": question,
        "table_name": table_name,
        "candidates": [_cand_to_dict(c) for c in candidates],
    }


@router.post("/test")
async def test_question(req: TestQuestionRequest):
    """
    Test a question through the full RAG pipeline.

    Returns:
    - candidates: Layer 1 retrieval results (top 5)
    - layer2: Layer 2 LLM reasoning
    - test_result: final SQL execution result
    """
    question = req.question.strip()
    table_name = req.table_name

    if not question:
        raise HTTPException(status_code=400, detail="Cau hoi khong duoc trong")

    available = [t["table_name"] for t in get_all_tables()]
    if not available:
        raise HTTPException(status_code=400, detail="Chua co bang nao trong he thong")

    # Auto-select table if not specified
    if not table_name:
        table_name = available[0]

    # ── Layer 1: Hybrid retrieval ──────────────────────────────────────────────
    candidates = layer1_retrieve(question, table_name=table_name, top_k=5)
    logger.info(f"[TEACH_TEST] Layer1 retrieved {len(candidates)} candidates for: {question[:60]}")

    # ── Layer 2: LLM generates SQL from top-5 + schema ─────────────────────────
    layer2_result = rag_answer(question, table_name=table_name, top_k=5)

    # ── Build layer2 response dict ─────────────────────────────────────────────
    layer2_dict = {
        "candidates": [
            {
                "qa_id": c.qa_id,
                "question": c.question,
                "sql": c.sql,
                "hybrid_score": round(c.hybrid_score, 4),
            }
            for c in layer2_result.candidates
        ],
        "confidence": round(layer2_result.confidence, 4),
        "reasoning": layer2_result.reasoning,
        "generated_sql": layer2_result.generated_sql,
        "fallback_to_llm": layer2_result.fallback_to_llm,
    }

    # ── Execute SQL ───────────────────────────────────────────────────────────
    final_sql: str | None = None
    exec_result: dict | None = None

    if layer2_result.generated_sql and not layer2_result.fallback_to_llm:
        # Layer 2 generated a new SQL from examples + schema
        final_sql = layer2_result.generated_sql
    else:
        # No SQL from Layer 2 — fallback to LLM generation
        layer2_dict["fallback_to_llm"] = True

    # Execute SQL if we have one
    if final_sql:
        ok, validation_error = _validate_sql_for_test(final_sql)
        if ok:
            exec_result = execute_sql(final_sql)
        else:
            exec_result = {
                "success": False,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "error": f"SQL validation failed before execute: {validation_error}",
            }
    elif layer2_result.fallback_to_llm or layer2_result.confidence < 0.5:
        # Generate SQL via LLM
        try:
            client = get_openai_client()
            prompt = build_single_table_prompt(question, table_name)
            raw_output = client.generate_sql(prompt)
            final_sql = clean_model_output(raw_output)

            if final_sql and (final_sql.upper().startswith("SELECT") or final_sql.upper().startswith("WITH")):
                ok, validation_error = _validate_sql_for_test(final_sql)
                if ok:
                    exec_result = execute_sql(final_sql)
                    exec_result["llm_generated"] = True
                else:
                    exec_result = {
                        "success": False,
                        "columns": [],
                        "rows": [],
                        "row_count": 0,
                        "error": f"SQL validation failed before execute: {validation_error}",
                        "llm_generated": True,
                    }
            else:
                exec_result = {
                    "success": False,
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                    "error": final_sql or "LLM khong tra ra SQL hop le",
                    "llm_generated": True,
                }
        except Exception as e:
            logger.warning(f"[TEACH_TEST] LLM fallback failed: {e}")
            exec_result = {
                "success": False,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "error": str(e),
                "llm_generated": True,
            }
    else:
        exec_result = {
            "success": False,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "error": "Khong co SQL nao duoc chon",
        }

    # ── Build test_result ──────────────────────────────────────────────────────
    source = "rag_2layer" if not layer2_dict.get("fallback_to_llm") else ("llm" if exec_result.get("llm_generated") else "none")
    source_label = {
        "rag_2layer": "2-Layer RAG",
        "llm": "LLM (khong co match)",
        "none": "Khong co nguon",
    }.get(source, source)

    test_result = {
        "success": exec_result.get("success", False) if exec_result else False,
        "question": question,
        "sql": final_sql or "",
        "error": exec_result.get("error") if exec_result else None,
        "source": source,
        "source_label": source_label,
        "source_detail": {
            "confidence": layer2_dict["confidence"],
            "reasoning": layer2_dict["reasoning"],
            "candidates_count": len(layer2_dict.get("candidates", [])),
            "generated_sql": layer2_dict.get("generated_sql"),
            "fallback": layer2_dict.get("fallback_to_llm", False),
        },
        "match_score": layer2_dict["confidence"],
        "results": None,
    }

    if exec_result and exec_result.get("success"):
        test_result["results"] = {
            "columns": exec_result.get("columns", []),
            "rows": exec_result.get("rows", []),
            "row_count": exec_result.get("row_count", 0),
        }

    return {
        "success": True,
        "question": question,
        "candidates": [_cand_to_dict(c) for c in candidates],
        "layer2": layer2_dict,
        "test_result": test_result,
    }


# ─── SQL Execute endpoint ─────────────────────────────────────────────────────

class ExecuteSQLRequest(BaseModel):
    sql: str


@router.post("/execute")
async def execute_sql_endpoint(req: ExecuteSQLRequest):
    """Execute a raw SQL query."""
    result = execute_sql(req.sql.strip())
    return result
