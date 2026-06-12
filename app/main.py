"""FastAPI application for text-to-SQL conversion with multi-table support."""

import json
import logging
import os
import shutil
import uuid
import sqlite3
import pandas as pd
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import re

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.responses import JSONResponse as StarletteJSONResponse

from app.auth_api import router as auth_router
from app.teach_api import router as teach_router
from app.routers import pages
from app.auth_models import init_auth_db
from app.auth_service import get_current_user
from app.excel_analyzer import analyze_excel
from app.openai_client import OpenAIClient, get_openai_client
from app.prompt_builder import (
    build_prompt,
    build_single_table_prompt,
    validate_input,
    _find_best_table_for_entity,
)
from app.query_memory import (
    add_template,
    append_candidate,
    append_history,
    delete_template,
    find_match,
    find_match_rag,
    increment_usage,
    load_candidates,
    load_history,
    load_templates,
    remove_candidate,
    retrieve_template_matches,
)
from app.rag_engine import (
    rag_answer_with_fallback,  # deprecated, kept for backward compat
    retrieve_qa_examples,       # new: Q&A RAG as EXAMPLES ONLY
    layer1_retrieve,
    RAGCandidate,
    Layer2Result,
)
from app.teach_db import (
    save_taught_qa,
    get_all_taught_qa,
    get_teach_stats,
    delete_taught_qa,
    update_taught_qa_rating,
    update_taught_qa_usage,
    migrate_from_query_memory,
    backfill_teach_metadata,
)
from app.response_cleaner import clean_model_output
from app.schema_memory import (
    load_schema_description,
    save_schema_description,
    reset_schema_memory,
    get_system_table_count,
)
from app.sql_guard import validate_output, validate_columns, validate_sql_semantic_roles, validate_sql_joins, build_semantic_retry_prompt, ensure_line_status_filter
from app.sql_validator import fix_order_by_direction, ensure_completed_status_filter
from app.sql_semantic_validator import (
    validate_sql_semantics,
    validate_time_series_subquery,
    ensure_completed_status,
    strip_status_for_neutral,
    auto_fix_year,
    fix_product_list_columns,
    validate_resolved_filters,
    auto_fix_normalized_literals,
)
from app.entity_value_resolver import resolve_entity_values
from app.question_intent import detect_question_intents
from app.db_engine import (
    load_excel_to_sqlite,
    execute_sql,
    list_tables,
    get_table_row_count,
    drop_table,
)
from app.table_registry import (
    get_all_tables,
    get_table_schema,
    get_table_info,
    table_exists,
    delete_table,
)
from app.relationship_store import (
    detect_relationships,
    load_relationships,
    save_relationships,
    get_all_joinable_columns,
)

import re

def validate_sql_post_generation(
    sql: str,
    question: str,
    question_intent: dict | None,
    table_name: str | None,
    all_tables: list[dict],
) -> tuple[bool, str | None]:
    """Validate SQL after LLM generation — catch structural and column errors.

    Returns (needs_retry, retry_feedback_message).
    If needs_retry is False, retry_feedback_message is None.
    """
    if not sql or sql.startswith("ERROR:") or "ERROR:" in sql[:100]:
        return False, None

    sql_stripped = sql.strip()
    sql_up = sql_stripped.upper()

    # ── Check 1: FROM clause must exist ───────────────────────────────────────
    has_from = bool(re.search(r"\bFROM\b", sql_up))
    has_with = bool(re.search(r"\bWITH\b", sql_up))

    if not has_from and not has_with:
        feedback = (
            "\n\n=== LOI: SQL THIEU FROM CLAUSE ===\n"
            f"Cau hoi: \"{question}\"\n"
            f"SQL cu (SAI): {sql_stripped}\n"
            f"\nLOI: SQL chi co SELECT cot, thieu FROM ten_bang.\n"
            f"MOI SQL phai co FROM <table_name>.\n"
            f"\nHay sinh lai SQL dung:\n"
            f"  DUNG: SELECT cot FROM ten_bang\n"
            f"  SAI:  SELECT cot (thieu FROM)\n"
            f"\nChi tra ve SQL da sua, khong giai thich.\n"
        )
        return True, feedback

    # ── Check 2: Extract ALL table names from SQL (FROM + JOINs) ──────────────
    # Build registry: table_name -> set of column names
    table_registry: dict[str, set[str]] = {}
    table_aliases: dict[str, str] = {}  # alias -> real_table

    # Parse all FROM/JOIN sources
    from_join_pattern = re.compile(
        r"\b(FROM|JOIN|LEFT\s+JOIN|RIGHT\s+JOIN|INNER\s+JOIN|RIGHT\s+OUTER\s+JOIN|LEFT\s+OUTER\s+JOIN|FULL\s+OUTER\s+JOIN|OUTER\s+JOIN|CROSS\s+JOIN)\s+(\w+)",
        re.IGNORECASE,
    )
    all_sql_tables = set()
    for m in from_join_pattern.finditer(sql_stripped):
        tbl = m.group(2).lower()
        all_sql_tables.add(tbl)

    # Also find table aliases (FROM t AS alias / FROM t alias)
    alias_pattern = re.compile(
        r"\b(FROM|JOIN|LEFT\s+JOIN|RIGHT\s+JOIN|INNER\s+JOIN)\s+(\w+)(?:\s+AS\s+(\w+)|\s+(\w+))(?:\s+WHERE|\s+ON|\s+ORDER|\s+GROUP|\s+LEFT|\s+INNER|\s*$|\s*\))",
        re.IGNORECASE,
    )
    for m in alias_pattern.finditer(sql_stripped):
        real_tbl = m.group(2).lower()
        alias = (m.group(3) or m.group(4) or "").lower()
        if alias and alias != real_tbl:
            table_aliases[alias] = real_tbl

    # Map aliases to real tables
    def resolve_table(name: str) -> str | None:
        n = name.lower()
        if n in table_aliases:
            return table_aliases[n]
        # Check if it's a real table name
        for t in all_tables:
            if t.get("table_name", "").lower() == n:
                return n
        return None

    # Build column sets for each table in SQL
    for tbl in all_sql_tables:
        real_tbl = resolve_table(tbl)
        if real_tbl and real_tbl not in table_registry:
            schema = get_table_schema(real_tbl)
            if schema:
                table_registry[real_tbl] = {c["name"].lower() for c in schema.get("columns", [])}

    subquery_outputs = _extract_subquery_projection_aliases(sql_stripped)
    for alias, exposed_cols in subquery_outputs.items():
        table_registry[alias] = set(exposed_cols)

    # Check: every table in SQL must exist
    known_table_names = {t.get("table_name", "").lower() for t in all_tables}
    for tbl in all_sql_tables:
        if resolve_table(tbl) is None:
            feedback = (
                f"\n\n=== LOI: BANG '{tbl}' KHONG TON TAI ===\n"
                f"Cau hoi: \"{question}\"\n"
                f"\nBang '{tbl}' khong co trong he thong.\n"
                f"Cac bang hop le: {[t.get('table_name','?') for t in all_tables]}\n"
                f"\nHay sinh lai SQL voi bang ton tai.\n"
                f"\nChi tra ve SQL da sua, khong giai thich.\n"
            )
            return True, feedback

    # ── Check 3: All columns must exist in at least one table in the SQL ──────
    skip_words = {
        "as", "and", "or", "not", "in", "on", "by", "to", "from", "where", "join",
        "left", "right", "inner", "outer", "full", "cross", "null", "true", "false",
        "count", "sum", "avg", "min", "max", "coalesce", "nullif", "cast", "extract",
        "date", "now", "current_date", "current_timestamp", "interval", "day", "month", "year",
        "strftime", "julianday", "time", "timestamp",
        "distinct", "all", "any", "some",
        "group", "order", "having", "limit", "offset", "union", "except", "intersect",
        "case", "when", "then", "else", "end", "over", "partition", "between", "like",
        "ilike", "is", "asc", "desc", "nulls", "first", "last", "with", "recursive",
        "select", "insert", "update", "delete", "drop", "alter", "create", "grant",
        "revoke", "truncate", "merge", "call", "exec", "execute", "copy", "vacuum",
        "begin", "commit", "rollback", "transaction", "import", "export", "load",
        "backup", "restore", "values",
    }

    # Find all bare identifiers
    bare_pattern = re.compile(
        r"(?<![a-zA-Z0-9_])([a-zA-Z_][a-zA-Z0-9_]*)(?=\s*(?:[=,<>+\-/\)]|\s*\(|,|\s+FROM|\s+WHERE|\s+AND|\s+OR|\s+ON|\s+IN|\s+GROUP|\s+ORDER|\s+HAVING|\s+AS|\s+LIMIT|$))"
    )

    # Also find qualified column references: table.column or alias.column
    qualified_pattern = re.compile(
        r"\b([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)\b"
    )

    sql_for_scan = re.sub(r"'(?:[^']|'')*'", "''", sql_stripped)

    # Collect all column references and their table context
    all_unknown_cols: list[str] = []
    for m in qualified_pattern.finditer(sql_for_scan):
        qualifier = m.group(1).lower()
        col = m.group(2).lower()
        # Resolve qualifier to table
        real_tbl = resolve_table(qualifier)
        if real_tbl and real_tbl in table_registry:
            if col not in table_registry[real_tbl]:
                all_unknown_cols.append(f"{qualifier}.{col}")
        elif not any(col in cols for cols in table_registry.values()):
            all_unknown_cols.append(f"{qualifier}.{col}")

    for m in bare_pattern.finditer(sql_for_scan):
        token = m.group(1)
        token_lower = token.lower()
        if token_lower in skip_words:
            continue
        # Skip known table names and aliases
        if token_lower in all_sql_tables or resolve_table(token_lower) is not None:
            continue
        # Check if column exists in any table in the SQL
        if token_lower not in {"union", "intersect", "except"}:
            found_in = [tbl for tbl, cols in table_registry.items() if token_lower in cols]
            if not found_in:
                all_unknown_cols.append(token)

    if all_unknown_cols:
        unique_unknown = list(dict.fromkeys(all_unknown_cols))
        available = {col for cols in table_registry.values() for col in cols}
        scope_hints = []
        if subquery_outputs:
            for alias, cols in subquery_outputs.items():
                scope_hints.append(f"{alias}: {sorted(cols)}")
        scope_text = f"\nCot expose boi subquery/CTE hien tai:\n  " + "\n  ".join(scope_hints) if scope_hints else ""
        feedback = (
            f"\n\n=== LOI: COT '{', '.join(unique_unknown)}' KHONG TON TAI TRONG CAC BANG SQL ===\n"
            f"Cau hoi: \"{question}\"\n"
            f"SQL cu (SAI): {sql_stripped}\n"
            f"\nCac bang trong SQL: {list(table_registry.keys())}\n"
            f"Cac cot trong cac bang do:\n  {', '.join(sorted(available))}\n"
            f"{scope_text}\n"
            f"Neu outer query doc tu subquery thi CHI duoc dung cac alias da expose. "
            f"Vi du neu subquery co SUM(total) AS order_total thi outer query phai SUM(order_total), khong duoc SUM(total).\n"
            f"\nHay sinh lai SQL chi dung cac cot ton tai.\n"
            f"\nChi tra ve SQL da sua, khong giai thich.\n"
        )
        return True, feedback

    return False, None


def _extract_subquery_projection_aliases(sql: str) -> dict[str, set[str]]:
    """Extract aliases exposed by inline subqueries in FROM/JOIN clauses."""
    outputs: dict[str, set[str]] = {}
    pattern = re.compile(
        r"\b(?:FROM|JOIN)\s*\(\s*SELECT\s+(?P<select>.*?)\s+FROM\b.*?\)\s+(?:AS\s+)?(?P<alias>[a-zA-Z_][a-zA-Z0-9_]*)",
        re.IGNORECASE | re.DOTALL,
    )
    skip_words = {
        "as", "and", "or", "not", "in", "on", "by", "to", "from", "where", "join",
        "left", "right", "inner", "outer", "full", "cross", "null", "true", "false",
        "count", "sum", "avg", "min", "max", "coalesce", "nullif", "cast", "extract",
        "date", "now", "current_date", "current_timestamp", "interval", "day", "month", "year",
        "strftime", "julianday", "time", "timestamp", "distinct", "all", "any", "some",
        "group", "order", "having", "limit", "offset", "union", "except", "intersect",
        "case", "when", "then", "else", "end", "over", "partition", "between", "like",
        "ilike", "is", "asc", "desc", "nulls", "first", "last", "with", "recursive",
        "select", "insert", "update", "delete", "drop", "alter", "create", "grant",
        "revoke", "truncate", "merge", "call", "exec", "execute", "copy", "vacuum",
        "begin", "commit", "rollback", "transaction", "import", "export", "load",
        "backup", "restore", "values",
    }
    for match in pattern.finditer(sql):
        alias = match.group("alias").lower()
        select_clause = match.group("select")
        exposed: set[str] = set()
        for alias_match in re.finditer(r"\bAS\s+([a-zA-Z_][a-zA-Z0-9_]*)", select_clause, re.IGNORECASE):
            exposed.add(alias_match.group(1).lower())
        if not exposed:
            for token_match in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", select_clause):
                token = token_match.group(1).lower()
                if token not in skip_words:
                    exposed.add(token)
        outputs[alias] = exposed
    return outputs



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _is_retriable_error(err: str) -> bool:
    """Check if an LLM error should trigger a retry."""
    if not err:
        return False
    err_lower = err.lower()
    return "out_of_scope" in err_lower or "need_more_info" in err_lower or "cannot_join" in err_lower


BASE_DIR = Path(__file__).parent.parent
MEMORY_DIR = BASE_DIR / "memory"
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = BASE_DIR / "uploads"
MEMORY_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
UPLOADS_DIR.mkdir(exist_ok=True)

LLM_PROVIDER = "openai"
_client_instance = None
# LOCAL_DEV_NO_AUTH = os.getenv(...)  # disabled for now
LOCAL_DEV_NO_AUTH = True  # hardcoded for local dev


def get_llm_client():
    """Get the configured LLM client (OpenAI)."""
    global _client_instance
    if _client_instance is None:
        _client_instance = get_openai_client()
    return _client_instance
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Multi-Table Text-to-SQL Bot (LLM-only)...")
    try:
        client = get_llm_client()
        logger.info(f"LLM Provider: {LLM_PROVIDER}, model: {client.model}")
    except Exception as e:
        logger.warning(f"LLM client initialization deferred: {e}")

    table_count = get_system_table_count()
    logger.info(f"Registered tables: {table_count}")

    # Initialize auth DB
    try:
        init_auth_db()
        logger.info("Auth DB initialized.")
        # Create default admin user
        from app.auth_models import create_default_admin
        create_default_admin()
    except Exception as e:
        logger.warning(f"Auth DB init error: {e}")

    # Run schema migrations on startup
    try:
        from app.schema_migrations import migrate_all
        results = migrate_all()
        if results["migrated"]:
            logger.info(f"Schema migrations applied: {results['migrated']}")
    except Exception as e:
        logger.warning(f"Schema migration error: {e}")

    try:
        updated = backfill_teach_metadata()
        if updated:
            logger.info(f"Taught Q&A metadata backfilled: {updated}")
    except Exception as e:
        logger.warning(f"Taught Q&A metadata backfill error: {e}")

    yield
    logger.info("Shutting down application...")


app = FastAPI(
    title="Multi-Table Text to SQL Bot",
    description="Chuyen cau hoi tieng Viet thanh SQL voi ho tro nhieu bang du lieu",
    version="3.0.0",
    lifespan=lifespan,
)

import traceback
from fastapi.responses import JSONResponse
from fastapi import Request

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception(
        "Unhandled API error on %s %s",
        request.method,
        request.url.path,
        exc_info=exc,
    )
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "INTERNAL_SERVER_ERROR",
            "message": str(exc),
            "path": request.url.path,
        },
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "https://minioo.online",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Auth endpoints (no auth required)
app.include_router(auth_router)
app.include_router(teach_router)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


# ─── Auth dependency ────────────────────────────────────────────────────────────
def require_current_user(request: Request):
    """Dependency: require valid auth cookie. Raises 401 if not authenticated."""
    if LOCAL_DEV_NO_AUTH:
        return {"id": 0, "username": "local", "role": "developer"}

    from app.auth_service import get_current_user
    from app.auth_api import _token_from_cookie

    token = _token_from_cookie(request)
    if not token:
        raise HTTPException(status_code=401, detail="Chua dang nhap. Vui long dang nhap de tiep tuc.")
    user = get_current_user(token)
    if not user:
        raise HTTPException(status_code=401, detail="Token khong hop le hoac da het han. Vui long dang nhap lai.")
    return user


# --- Request/Response Models ---

class GenerateSQLRequest(BaseModel):
    question: str
    table_name: str | None = None


class GenerateSQLResponse(BaseModel):
    success: bool
    sql: str
    error: str | None
    source: str | None = None
    match_score: float | None = None
    suggested_template: dict | None = None
    source_label: str | None = None
    source_detail: dict | None = None


class AnalyzeExcelRequest(BaseModel):
    filename: str
    table_name: str | None = None


class AskRequest(BaseModel):
    question: str
    table_name: str | None = None
    table: str | None = None  # alias for table_name (frontend uses 'table')
    debug: bool = False

    def get_table(self) -> str | None:
        t = self.table_name or self.table
        return t if t and t.strip() else None  # treat empty string as None


class SaveTemplateRequest(BaseModel):
    description: str
    question_patterns: list[str]
    sql: str
    table_name: str | None = None
    rating: float | None = None
    verified: bool = True


# --- Static Files ---

app.include_router(pages.router)


# --- Table Management Endpoints ---

@app.get("/tables")
async def list_all_tables(user: dict = Depends(require_current_user)):
    """Return list of all registered tables."""
    tables = get_all_tables()
    return {
        "success": True,
        "tables": tables,
        "count": len(tables),
    }


@app.get("/api/tables", include_in_schema=False)
async def api_list_tables(user: dict = Depends(require_current_user)):
    """Alias for /tables — used by frontend."""
    return await list_all_tables(user)


@app.get("/schema/{table_name}")
async def get_schema_columns(table_name: str, user: dict = Depends(require_current_user)):
    """Get column details for a specific table (for table detail modal)."""
    schema = get_table_schema(table_name)
    if not schema:
        return JSONResponse(
            status_code=404,
            content={"success": False, "message": f"Khong tim thay bang '{table_name}'"},
        )
    return {
        "success": True,
        "table_name": table_name,
        "columns": schema,
    }


@app.get("/data/{table_name}/search")
async def search_table_data(table_name: str, q: str = "", limit: int = 100, user: dict = Depends(require_current_user)):
    """Search across all columns in a table (full table search)."""
    if not table_exists(table_name):
        return JSONResponse(
            status_code=404,
            content={"success": False, "message": f"Bang '{table_name}' khong ton tai"},
        )
    
    if not q or len(q.strip()) < 1:
        return JSONResponse(
            status_code=400,
            content={"success": False, "message": "Vui long nhap tu khoa tim kiem"},
        )
    
    try:
        from app.db_engine import get_db
        conn = get_db()
        cursor = conn.cursor()
        
        # Get column names
        cursor.execute(f"PRAGMA table_info(\"{table_name}\")")
        columns = [{"name": row[1], "type": row[2]} for row in cursor.fetchall()]
        col_names = [c["name"] for c in columns]
        
        # Build search query - search across all columns using OR
        search_term = f"%{q.strip()}%"
        where_clauses = [f"CAST(\"{col}\" AS TEXT) LIKE ?" for col in col_names]
        params = [search_term] * len(col_names)
        
        where_clause = " OR ".join(where_clauses)
        
        # Get total match count
        cursor.execute(f"SELECT COUNT(*) FROM \"{table_name}\" WHERE {where_clause}", params)
        match_count = cursor.fetchone()[0]
        
        # Get matching rows (limit to prevent huge results)
        select_query = f"SELECT * FROM \"{table_name}\" WHERE {where_clause} LIMIT ?"
        cursor.execute(select_query, params + [limit])
        rows = cursor.fetchall()
        
        # Highlight matches in results
        def highlight_match(val, search_q):
            if val is None:
                return ""
            val_str = str(val)
            if search_q.lower() in val_str.lower():
                return val_str.replace(search_q, f"**{search_q}**")
            return val_str
        
        highlighted_rows = []
        for row in rows:
            row_dict = dict(row)
            for col in col_names:
                if col in row_dict:
                    row_dict[col] = highlight_match(row_dict[col], q.strip())
            highlighted_rows.append(row_dict)
        
        return {
            "success": True,
            "table_name": table_name,
            "search_query": q.strip(),
            "columns": columns,
            "rows": highlighted_rows,
            "match_count": match_count,
            "returned_count": len(rows),
            "limit": limit,
        }
    except Exception as e:
        logger.error(f"Error searching table data: {e}")
        return JSONResponse(
            status_code=500,
            content={"success": False, "message": str(e)},
        )


@app.get("/data/{table_name}")
async def get_table_data(table_name: str, limit: int = 50, offset: int = 0, user: dict = Depends(require_current_user)):
    """Get sample rows from a table (like Excel preview)."""
    if not table_exists(table_name):
        return JSONResponse(
            status_code=404,
            content={"success": False, "message": f"Bang '{table_name}' khong ton tai"},
        )
    
    try:
        from app.db_engine import get_db
        conn = get_db()
        cursor = conn.cursor()
        
        # Get total count
        cursor.execute(f"SELECT COUNT(*) FROM \"{table_name}\"")
        total_count = cursor.fetchone()[0]
        
        # Get sample rows
        cursor.execute(f"SELECT * FROM \"{table_name}\" LIMIT ? OFFSET ?", (limit, offset))
        rows = cursor.fetchall()
        
        # Get column names
        cursor.execute(f"PRAGMA table_info(\"{table_name}\")")
        columns = [{"name": row[1], "type": row[2]} for row in cursor.fetchall()]
        
        return {
            "success": True,
            "table_name": table_name,
            "columns": columns,
            "rows": [dict(row) for row in rows],
            "total_count": total_count,
            "limit": limit,
            "offset": offset,
        }
    except Exception as e:
        logger.error(f"Error getting table data: {e}")
        return JSONResponse(
            status_code=500,
            content={"success": False, "message": str(e)},
        )


@app.get("/tables/{table_name}")
async def get_table_details(table_name: str, user: dict = Depends(require_current_user)):
    """Get detailed information about a specific table."""
    info = get_table_info(table_name)
    if not info:
        return JSONResponse(
            status_code=404,
            content={"success": False, "message": f"Khong tim thay bang '{table_name}'"},
        )

    sqlite_info = None
    if table_exists(table_name):
        from app.db_engine import get_table_info_sqlite, get_table_row_count
        sqlite_info = get_table_info_sqlite(table_name)
        if sqlite_info:
            sqlite_info["row_count"] = get_table_row_count(table_name)

    return {
        "success": True,
        "table": info,
        "sqlite": sqlite_info,
    }


@app.delete("/tables/{table_name}/")
@app.delete("/tables/{table_name}")
async def remove_table(table_name: str, user: dict = Depends(require_current_user)):
    """Delete a table from the system."""
    if not table_exists(table_name):
        return JSONResponse(
            status_code=404,
            content={
                "success": False,
                "message": f"Bang '{table_name}' khong ton tai trong he thong",
                "error_type": "table_not_found",
            },
        )

    try:
        delete_table(table_name)
        drop_table(table_name)

        from app.query_memory import QUERY_TEMPLATES_PATH
        if QUERY_TEMPLATES_PATH.exists():
            templates = load_templates()
            new_templates = [t for t in templates if t.get("table_name") != table_name]
            if len(new_templates) < len(templates):
                with open(QUERY_TEMPLATES_PATH, "w", encoding="utf-8") as f:
                    json.dump(new_templates, f, ensure_ascii=False, indent=2)

        return {"success": True, "message": f"Da xoa bang '{table_name}' thanh cong"}
    except Exception as e:
        logger.error(f"Failed to delete table '{table_name}': {e}")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": f"Khong the xoa bang '{table_name}': {str(e)}",
                "error_type": "delete_failed",
            },
        )


@app.post("/tables/{table_name}/rebuild-search-index")
async def rebuild_search_index(table_name: str, user: dict = Depends(require_current_user)):
    """Rebuild normalized columns and entity value index for an existing table.

    This endpoint rebuilds shadow columns (*_norm, *_compact) and the
    entity_value_index from actual SQLite data using the canonical
    normalize_for_search function, fixing stale normalization issues
    (e.g., Vietnamese Đ/đ not converted to d).
    """
    if not table_exists(table_name):
        return JSONResponse(
            status_code=404,
            content={"success": False, "message": f"Bang '{table_name}' khong ton tai"},
        )

    from app.db_engine import ensure_normalized_columns
    from app.entity_value_index_builder import build_entity_value_index

    # Step 1: Rebuild normalized columns (always overwrite all data)
    norm_ok, norm_err = ensure_normalized_columns(table_name, force_rebuild=True)
    if not norm_ok:
        logger.error(f"[rebuild-search-index] ensure_normalized_columns failed: {norm_err}")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "table_name": table_name,
                "message": f"Loi khi rebuild normalized columns: {norm_err}",
                "checks": {"normalized_columns_rebuilt": False, "entity_value_index_rebuilt": False},
            },
        )

    # Step 2: Rebuild entity value index from actual SQLite data
    evi_ok = False
    evi_count = 0
    evi_values = 0
    try:
        evi_index = build_entity_value_index(table_name)
        if evi_index:
            evi_ok = True
            evi_count = evi_index.get("_meta", {}).get("total_distinct_values", 0)
            evi_values = sum(len(v) for v in evi_index.get("entity_pairs", {}).values())
            logger.info(
                f"[rebuild-search-index] entity_value_index rebuilt: "
                f"{evi_count} distinct values, {evi_values} entity pairs"
            )
        # Clear in-memory cache so next request uses fresh data
        from app.entity_value_resolver import clear_entity_index_cache
        clear_entity_index_cache(table_name)
        logger.info(f"[rebuild-search-index] Cleared entity index cache for '{table_name}'")
    except Exception as e:
        logger.error(f"[rebuild-search-index] build_entity_value_index failed: {e}")

    # Step 3: Rebuild schema RAG chunks (column profiles + business rules + entity groups)
    rag_ok = False
    rag_counts = {}
    try:
        from app.schema_rag_db import build_and_save_chunks
        from app.table_registry import get_table_schema
        schema = get_table_schema(table_name)
        if schema:
            rag_counts = build_and_save_chunks(schema)
            rag_ok = True
            logger.info(f"[rebuild-search-index] Schema RAG chunks rebuilt: {rag_counts}")
    except Exception as e:
        logger.error(f"[rebuild-search-index] Schema RAG rebuild failed: {e}")

    return {
        "success": True,
        "table_name": table_name,
        "message": "Rebuilt normalized columns, entity value index, and schema RAG chunks",
        "checks": {
            "normalized_columns_rebuilt": norm_ok,
            "entity_value_index_rebuilt": evi_ok,
            "entity_value_index_distinct_values": evi_count,
            "entity_value_index_entity_pairs": evi_values,
            "schema_rag_rebuilt": rag_ok,
            "schema_rag_chunk_counts": rag_counts,
        },
    }


@app.get("/tables/{table_name}/schema-description")
async def get_table_schema_description(table_name: str, user: dict = Depends(require_current_user)):
    """Return the schema summary/description for a specific table.

    Returns the LLM-generated summary, not a SQL query.
    """
    if not table_exists(table_name):
        return JSONResponse(
            status_code=404,
            content={"success": False, "message": f"Bang '{table_name}' chua duoc phan tich."},
        )

    from app.table_registry import get_table_info
    info = get_table_info(table_name)
    summary = info.get("summary") if info else None

    schema = info.get("schema") if info else None
    columns = schema.get("columns", []) if schema else []

    return {
        "success": True,
        "table_name": table_name,
        "summary": summary or "",
        "columns": columns,
        "num_rows": schema.get("num_rows") if schema else None,
        "num_cols": schema.get("num_cols") if schema else None,
    }


# --- Relationship Management ---

@app.get("/relationships")
async def get_relationships(user: dict = Depends(require_current_user)):
    """Get all detected relationships between tables."""
    relationships = load_relationships()
    return {
        "success": True,
        "relationships": relationships,
        "count": len(relationships),
    }


@app.post("/relationships/detect")
async def detect_all_relationships(
    include_confirmed_only: bool = False,
    user: dict = Depends(require_current_user),
):
    """Re-detect all relationships using multi-factor scoring engine.

    Returns relationships with confidence scores, value overlap, containment,
    cardinality, and semantic compatibility metadata.
    """
    from app.relationship_store import regenerate_all_relationships
    relationships = regenerate_all_relationships(
        include_confirmed_only=include_confirmed_only,
    )
    return {
        "success": True,
        "relationships": relationships,
        "count": len(relationships),
        "message": f"Da phat hien {len(relationships)} moi quan he",
    }


@app.get("/tables/{table_name}/joinable")
async def get_joinable_tables(table_name: str, user: dict = Depends(require_current_user)):
    """Get all tables that can be joined with the specified table."""
    if not table_exists(table_name):
        return JSONResponse(
            status_code=404,
            content={"success": False, "message": f"Bang '{table_name}' khong ton tai"},
        )

    joinable = get_all_joinable_columns(table_name)
    return {
        "success": True,
        "table": table_name,
        "joinable_tables": joinable,
    }


# --- Excel Upload & Analysis ---

@app.post("/upload-excel")
async def upload_excel(file: UploadFile, user: dict = Depends(require_current_user)):
    """Upload an Excel file."""
    if not file.filename:
        return JSONResponse(
            status_code=400,
            content={"success": False, "filename": "", "message": "No file provided"},
        )

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in (".xlsx", ".xls", ".csv"):
        return JSONResponse(
            status_code=400,
            content={"success": False, "filename": "", "message": "Chi ho tro file .xlsx, .xls, hoac .csv"},
        )

    unique_name = f"{uuid.uuid4().hex[:8]}_{file.filename}"
    filepath = UPLOADS_DIR / unique_name

    with open(filepath, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    data_filepath = DATA_DIR / file.filename
    shutil.copy2(filepath, data_filepath)

    logger.info(f"Uploaded Excel: {unique_name} (also saved to data/{file.filename})")

    # ── Auto-run full analysis pipeline ──────────────────────────────────
    table_name = os.path.splitext(file.filename)[0]
    table_name = table_name.lower().replace(" ", "_").replace("-", "_")
    analysis_error = None

    try:
        from app.excel_analyzer import analyze_excel
        from app.db_engine import load_excel_to_sqlite, get_table_row_count, ensure_normalized_columns
        from app.table_registry import save_table_summary
        from app.relationship_store import regenerate_all_relationships
        from app.entity_value_index_builder import build_entity_value_index
        from app.schema_context_retriever import rebuild_if_needed
        from app.schema_memory import save_schema_description
        from app.text_normalizer import clean_model_output

        logger.info(f"[UPLOAD] Step 1/6: Analyzing Excel for table '{table_name}'...")
        profile = analyze_excel(str(data_filepath), table_name)

        logger.info(f"[UPLOAD] Step 2/6: Loading data into SQLite...")
        load_ok = load_excel_to_sqlite(str(data_filepath), table_name)
        if load_ok:
            rows = get_table_row_count(table_name)
            logger.info(f"[UPLOAD] SQLite table '{table_name}' loaded with {rows} rows")
        else:
            logger.warning("[UPLOAD] Failed to load data into SQLite")

        logger.info(f"[UPLOAD] Step 3/6: Generating schema description with LLM...")
        client = get_llm_client()
        schema_prompt = _build_schema_analysis_prompt(profile)
        raw_description = client.generate_sql(schema_prompt)
        cleaned = clean_model_output(raw_description)
        if cleaned.startswith("ERROR:"):
            description_to_save = f"Tu dong phan tich: {profile.get('filename', table_name)}"
        else:
            description_to_save = cleaned
        save_table_summary(table_name, description_to_save)
        save_schema_description(description_to_save, table_name)
        logger.info(f"[UPLOAD] Schema description saved.")

        logger.info(f"[UPLOAD] Step 4/6: Regenerating relationships...")
        relationships = regenerate_all_relationships()
        logger.info(f"[UPLOAD] {len(relationships)} relationships detected.")

        logger.info(f"[UPLOAD] Step 5/6: Building entity value index...")
        ensure_normalized_columns(table_name)
        entity_idx = build_entity_value_index(table_name)
        total_vals = sum(len(v) for v in entity_idx.get("entity_pairs", {}).values())
        logger.info(f"[UPLOAD] Entity index built: {total_vals} entity values.")

        logger.info(f"[UPLOAD] Step 6/6: Rebuilding schema RAG chunks...")
        rebuild_result = rebuild_if_needed(table_name)
        logger.info(f"[UPLOAD] Schema RAG rebuild: {rebuild_result}")

        logger.info(f"[UPLOAD] Analysis pipeline COMPLETE for table '{table_name}'")

    except Exception as e:
        logger.error(f"[UPLOAD] Analysis pipeline FAILED: {e}")
        analysis_error = str(e)

    return {
        "success": True,
        "filename": unique_name,
        "table_name": table_name,
        "original_filename": file.filename,
        "saved_to_data": str(data_filepath),
        "message": "Upload thanh cong",
        "analysis_complete": analysis_error is None,
        "analysis_error": analysis_error,
    }


@app.post("/analyze-excel")
async def analyze_excel_endpoint(body: AnalyzeExcelRequest, user: dict = Depends(require_current_user)):
    """Analyze an uploaded Excel file and generate schema description."""
    # Check DATA_DIR first (upload-excel copies file there), then UPLOADS_DIR (legacy)
    filepath = DATA_DIR / body.filename
    if not filepath.exists():
        filepath = UPLOADS_DIR / body.filename
    if not filepath.exists():
        return JSONResponse(
            status_code=404,
            content={"success": False, "message": "File khong tim thay. Vui long upload lai."},
        )

    table_name = body.table_name
    if not table_name:
        table_name = os.path.splitext(body.filename)[0]
        table_name = table_name.lower().replace(" ", "_").replace("-", "_")

    try:
        profile = analyze_excel(str(filepath), table_name)
        logger.info(f"Schema profile saved for table: {table_name}")

        load_ok = load_excel_to_sqlite(str(filepath), table_name)
        if load_ok:
            logger.info(f"SQLite table '{table_name}' loaded with {get_table_row_count(table_name)} rows")
        else:
            logger.warning("Failed to load data into SQLite")
    except Exception as e:
        logger.error(f"Excel analysis failed: {e}")
        return JSONResponse(
            status_code=500,
            content={"success": False, "message": f"Loi khi phan tich Excel: {str(e)}"},
        )

    try:
        client = get_llm_client()
    except ValueError:
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "message": "ERROR: LLM_NOT_CONFIGURED - Khong the tao mo ta schema. Vui long kiem tra API key.",
            },
        )

    schema_prompt = _build_schema_analysis_prompt(profile)
    raw_description = client.generate_sql(schema_prompt)
    cleaned = clean_model_output(raw_description)

    if cleaned.startswith("ERROR:"):
        from app.table_registry import save_table_summary
        save_table_summary(table_name, f"Tu dong phan tich: {profile.get('filename', table_name)}")
        description_to_save = f"Tu dong phan tich: {profile.get('filename', table_name)}"
    else:
        description_to_save = cleaned
        from app.table_registry import save_table_summary
        save_table_summary(table_name, cleaned)

    save_schema_description(description_to_save, table_name)
    logger.info("Schema description generated and saved.")

    from app.relationship_store import regenerate_all_relationships
    relationships = regenerate_all_relationships()
    logger.info(f"Detected {len(relationships)} relationships after adding new table")

    # ── Rebuild entity_value_index from actual SQLite data ──
    # This must happen AFTER load_excel_to_sqlite so the table exists in SQLite
    try:
        from app.entity_value_index_builder import build_entity_value_index
        from app.db_engine import ensure_normalized_columns

        # First ensure normalized columns exist
        ensure_normalized_columns(table_name)
        # Then build the entity value index
        evi_index = build_entity_value_index(table_name)
        if evi_index:
            total_vals = evi_index.get("_meta", {}).get("total_distinct_values", 0)
            entity_pairs_count = sum(len(v) for v in evi_index.get("entity_pairs", {}).values())
            logger.info(
                f"[index_builder] Rebuilt entity_value_index for '{table_name}': "
                f"{total_vals} distinct values, {entity_pairs_count} entity pairs"
            )
            # Clear in-memory cache so next request uses fresh data
            from app.entity_value_resolver import clear_entity_index_cache
            clear_entity_index_cache(table_name)
            logger.info(f"[index_builder] Cleared entity index cache for '{table_name}'")
        else:
            logger.warning(f"[index_builder] Failed to build entity_value_index for '{table_name}'")
    except Exception as e:
        logger.warning(f"[index_builder] Entity value index rebuild error (ignored): {e}")

    # ── Schema RAG chunks are built inside analyze_excel() ──
    # Get stats for response
    rag_stats = {}
    try:
        from app.schema_rag_db import get_schema_rag_stats
        rag_stats = get_schema_rag_stats()
    except Exception:
        pass

    return {
        "success": True,
        "table_name": table_name,
        "message": f"Phan tich bang '{table_name}' thanh cong! Bay gio ban co the hoi ve du lieu.",
        "profile": {
            "num_rows": profile["num_rows"],
            "num_cols": profile["num_cols"],
            "columns": [{"name": c["name"], "type": c["inferred_type"]} for c in profile["columns"]],
        },
        "relationships_detected": len(relationships),
        "schema_rag": {
            "built": True,
            "chunk_counts": rag_stats.get("by_type", {}),
        },
    }


def _build_schema_analysis_prompt(profile: dict) -> str:
    """Build prompt for LLM to generate schema description."""
    schema_profile_json = json.dumps(profile, ensure_ascii=False, indent=2)

    return f"""Ban la data analyst va data engineer.
Toi cung cap profile cua mot bang du lieu lay tu Excel.
Hay viet tai lieu mo ta bang that chi tiet de mot AI Text-to-SQL co the hieu va sinh SQL chinh xac sau nay.

Yeu cau:
1. Xac dinh bang nay noi ve du lieu gi.
2. Mo ta y nghia tong quan cua bang.
3. Mo ta tung cot:
   - ten cot
   - kieu du lieu suy luan
   - y nghia nghiep vu
   - vi du gia tri
   - khi nao nen dung cot nay
   - khi nao khong nen dung cot nay
4. Xac dinh cac entity chinh.
5. Xac dinh cac metric chinh (neu co).
6. Viet rule nghiep vu de sinh SQL.
7. Viet rule thoi gian: hom nay, thang nay, nam nay...
8. Viet rule top/xep hang: top N, cao nhat, nhieu nhat.
9. Viet rule filter: tim kiem theo ten (dung ILIKE).
10. Viet cac vi du cau hoi va SQL mau.
11. Khong biet cot ngoai profile.
12. Ket qua tra ve bang tieng Viet, ro rang, co cau truc Markdown.

Profile bang:
{schema_profile_json}

Output:
"""


@app.get("/schema-status")
async def schema_status(user: dict = Depends(require_current_user)):
    """Return current schema memory status."""
    tables = get_all_tables()
    return {
        "has_schema": len(tables) > 0,
        "table_count": len(tables),
        "tables": [t.get("table_name") for t in tables],
    }


@app.get("/schema-description")
async def get_schema_description(table_name: str | None = None, user: dict = Depends(require_current_user)):
    """Return the schema description content for a table."""
    if table_name:
        if not table_exists(table_name):
            return JSONResponse(
                status_code=404,
                content={"success": False, "message": f"Bang '{table_name}' chua duoc phan tich."},
            )
        info = get_table_info(table_name)
        return {
            "success": True,
            "content": info.get("summary") or "",
            "table_name": table_name,
        }
    else:
        content = load_schema_description()
        return {
            "success": True,
            "content": content or "",
            "table_name": get_all_tables()[0].get("table_name") if get_all_tables() else None,
        }


@app.post("/reset-all")
async def reset_all(user: dict = Depends(require_current_user)):
    """Reset all tables and relationships."""
    for table_info in get_all_tables():
        tname = table_info.get("table_name")
        if tname:
            delete_table(tname)
            drop_table(tname)

    reset_schema_memory()
    return {"success": True, "message": "Da xoa tat ca bang va quan he. Ban can phan tich lai."}


# --- SQL Generation ---

@app.post("/generate-sql", response_model=GenerateSQLResponse)
async def generate_sql(request: GenerateSQLRequest, user: dict = Depends(require_current_user)):
    try:
        return await _generate_sql_internal(request, user)
    except Exception as exc:
        logger.exception("/generate-sql failed")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "question": request.question if request else None,
                "sql": "",
                "results": None,
                "error": "INTERNAL_SERVER_ERROR",
                "message": str(exc),
            },
        )

async def _generate_sql_internal(request: GenerateSQLRequest, user: dict = Depends(require_current_user)):
    """Generate SQL via the CORRECT flow (Schema RAG first, no direct Q&A execution).

    CORRECT FLOW:
      1. Validate input
      2. Get table + schema
      3. Schema RAG retrieval (columns + entities + rules)
      4. Entity Resolver (multi-tier)
      5. Mandatory Business Rules (intent-driven)
      6. Q&A RAG retrieve (EXAMPLES ONLY, never direct execution)
      7. Build compact prompt (Schema RAG context + mandatory rules + Q&A examples)
      8. LLM generate SQL
      9. SQL Guard (safety)
      10. SQL Semantic Validator (schema + entity + mandatory rules)
      11. Auto-fixes
      12. Return

    FORBIDDEN (permanently removed):
      - Q&A RAG confidence >= 0.3 -> execute directly
      - Any SQL execution without full validation pipeline
    """

    # ── Step 0: Validate input ───────────────────────────────────────────────
    is_valid, validation_error = validate_input(request.question)
    if not is_valid:
        return GenerateSQLResponse(
            success=False, sql="", error=validation_error, source=None,
            source_label=None, source_detail=None, match_score=None,
        )

    tables = get_all_tables()
    if not tables:
        return GenerateSQLResponse(
            success=False, sql="", error="ERROR: NO_TABLES_REGISTERED",
            source=None, source_label=None, source_detail=None, match_score=None,
        )

    table_name = request.table_name or (tables[0].get("table_name") if tables else None)
    if not table_name:
        return GenerateSQLResponse(
            success=False, sql="", error="ERROR: NO_TABLE_SPECIFIED",
            source=None, source_label=None, source_detail=None, match_score=None,
        )

    # Get schema for the table
    schema = get_table_schema(table_name)
    if not schema:
        return GenerateSQLResponse(
            success=False, sql="", error=f"ERROR: TABLE_NOT_FOUND: {table_name}",
            source=None, source_label=None, source_detail=None, match_score=None,
        )

    # Get schema hash for logging
    schema_hash = "unknown"
    try:
        from app.schema_rag_db import get_stored_hash
        schema_hash = get_stored_hash(table_name) or "unknown"
    except Exception:
        pass

    # ── Step 1: Schema RAG Retrieval (ALWAYS runs first) ─────────────────────
    schema_context = None
    try:
        from app.schema_context_retriever import retrieve_schema_context
        schema_context = retrieve_schema_context(request.question, table_name)
        logger.info(
            f"[FLOW] Schema RAG: table={table_name} hash={schema_hash} "
            f"cols={len(schema_context.relevant_columns)} "
            f"entities={len(schema_context.matched_entities)} "
            f"embed={schema_context.embed_available}"
        )
    except Exception as e:
        logger.warning(f"[FLOW] Schema RAG failed: {e}")
        schema_context = None

    # ── Step 2: Entity Resolver ────────────────────────────────────────────────
    # Use entities from Schema RAG if available, otherwise resolve separately
    resolved_filters: list = []
    if schema_context and schema_context.matched_entities:
        resolved_filters = [
            {
                "column": e.matched_column,
                "value": e.matched_value,
                "confidence": e.confidence,
                "role": e.semantic_role,
                "match_type": e.match_type,
                "raw_text": e.entity_text,
                "normalized": e.normalized,
            }
            for e in schema_context.matched_entities
        ]
        logger.info(f"[FLOW] Entity Resolver: using {len(resolved_filters)} from Schema RAG")
    else:
        # Fallback: direct entity resolution
        try:
            from app.entity_value_resolver import resolve_entity_values
            resolved_filters = resolve_entity_values(request.question, schema, table_name)
            logger.info(f"[FLOW] Entity Resolver: resolved {len(resolved_filters)} filters")
        except Exception as e:
            logger.warning(f"[FLOW] Entity resolver fallback failed: {e}")
            resolved_filters = []

    # ── Step 3: Mandatory Business Rules (intent-driven, ALWAYS applied) ────────
    mandatory_rules_applied: list[str] = []
    try:
        from app.mandatory_rules import get_mandatory_rules, build_mandatory_rules_section
        mandatory_rules_list = get_mandatory_rules(request.question, resolved_filters)
        mandatory_rules_applied = [r.code for r in mandatory_rules_list]
        mandatory_rules_section = build_mandatory_rules_section(request.question, resolved_filters)
        logger.info(f"[FLOW] Mandatory Rules: {mandatory_rules_applied}")
    except Exception as e:
        logger.warning(f"[FLOW] Mandatory rules failed: {e}")
        mandatory_rules_section = ""

    # ── Step 4: Q&A RAG (EXAMPLES ONLY, never direct execution) ──────────────
    qa_rag_candidates: list = []
    qa_rag_used_as_examples = False
    try:
        from app.rag_engine import retrieve_qa_examples, LAYER2_TOP_K
        qa_result = retrieve_qa_examples(request.question, table_name, schema_hash, top_k=LAYER2_TOP_K)
        qa_rag_candidates = qa_result.get("candidates", [])
        logger.info(f"[FLOW] Q&A RAG: {len(qa_rag_candidates)} candidates, top_score={qa_rag_candidates[0]['hybrid_score'] if qa_rag_candidates else 0}")
    except Exception as e:
        logger.warning(f"[FLOW] Q&A RAG failed: {e}")

    # ── Step 5: Build Compact Prompt ───────────────────────────────────────────
    try:
        client = get_llm_client()
    except ValueError:
        return GenerateSQLResponse(
            success=False, sql="", error="ERROR: LLM_NOT_CONFIGURED",
            source="llm", source_label="LLM (not configured)",
            source_detail={"provider": LLM_PROVIDER, "model": None},
            match_score=None,
        )

    try:
        if request.table_name and table_exists(request.table_name):
            prompt = build_single_table_prompt(request.question, request.table_name)
        else:
            prompt = build_prompt(request.question, request.table_name)
    except RuntimeError as e:
        return GenerateSQLResponse(
            success=False, sql="", error=f"ERROR: {str(e)}",
            source=None, source_label=None, source_detail=None, match_score=None,
        )

    # ── 5a: Inject mandatory rules ───────────────────────────────────────────
    if mandatory_rules_section:
        prompt = prompt + "\n\n" + mandatory_rules_section
        logger.info("[FLOW] Injected mandatory rules section")

    # ── 5b: Inject resolved entity filters ────────────────────────────────────
    if resolved_filters:
        try:
            from app.prompt_builder import _build_resolved_values_section
            resolved_section = _build_resolved_values_section(
                request.question, table_name, schema, resolved_filters
            )
            if resolved_section and "MUST USE" in resolved_section:
                prompt = prompt + "\n\n" + resolved_section
                logger.info("[FLOW] Injected resolved entity filters section")
        except Exception as ex:
            logger.warning(f"[FLOW] Resolved filters injection failed: {ex}")

    # ── 5c: Inject Q&A RAG as EXAMPLES (never as source of truth) ────────────
    if qa_rag_candidates:
        from app.rag_engine import LAYER2_TOP_K

        qa_example_lines = [
            "\n\n=== TOP Q&A EXAMPLES (FOR REFERENCE ONLY) ===",
            "Duoi day la cac Q&A tuong tu nhat. KHONG copy nguyen SQL cu — hay hoc pattern nghiep vu tu toan bo examples, ket hop schema va business rules de sinh SQL moi.",
            "Uu tien nhung vi du cung metric, intent, entity role va time pattern voi cau hoi hien tai.",
            f"Dang su dung toi da {min(len(qa_rag_candidates), LAYER2_TOP_K)} / {LAYER2_TOP_K} examples.",
        ]
        for i, cand in enumerate(qa_rag_candidates[:LAYER2_TOP_K], 1):
            meta = cand.get("metadata", {}) or {}
            qa_example_lines.append(
                f"\nVi du {i} (final={cand.get('final_score', cand.get('hybrid_score', 0)):.3f}, hybrid={cand.get('hybrid_score', 0):.3f}):"
            )
            qa_example_lines.append(f"  Cau hoi: {cand.get('question', '')[:160]}")
            qa_example_lines.append(f"  SQL: {cand.get('sql', '')[:300]}")
            qa_example_lines.append(
                "  Metadata: "
                f"intent={meta.get('intent')}, metric={meta.get('metric')}, table={cand.get('table_name')}, "
                f"time_pattern={meta.get('time_pattern', meta.get('time_grain'))}, entity_role={','.join(meta.get('entity_roles', []) or []) or 'none'}"
            )
            if cand.get("debug_reason"):
                qa_example_lines.append(f"  Retrieval note: {cand.get('debug_reason')}")
        prompt = prompt + "\n".join(qa_example_lines)
        qa_rag_used_as_examples = True
        logger.info(f"[FLOW] Q&A RAG injected as examples ({len(qa_rag_candidates[:LAYER2_TOP_K])} candidates)")

    # ── 5d: Inject time filter constraint ─────────────────────────────────────
    try:
        question_intent = detect_question_intents(request.question)
    except Exception:
        question_intent = None

    if question_intent:
        month = question_intent.get("time_filter", {}).get("month")
        if month:
            inferred_year = None
            try:
                dr = schema.get("data_date_range") if schema else None
                if dr and dr.get("max"):
                    max_date = dr["max"]
                    if isinstance(max_date, str):
                        m = re.search(r"(\d{4})", max_date)
                        if m:
                            inferred_year = m.group(1)
            except Exception:
                pass
            year_str = inferred_year or "2026"
            date_literal = f"'{year_str}-{int(month):02d}'"
            time_constraint = (
                f"\n\n=== TIME FILTER ===\n"
                f"Neu hoi 'thang {month}', dung: "
                f"WHERE strftime('%Y-%m', order_date) = {date_literal}\n"
            )
            prompt = prompt + time_constraint

    logger.info(
        f"[FLOW] Prompt built: mandatory_rules={mandatory_rules_applied}, "
        f"entities={len(resolved_filters)}, "
        f"qa_candidates={len(qa_rag_candidates)}, "
        f"qa_used_as_examples={qa_rag_used_as_examples}"
    )

    # Debug: write prompt
    try:
        debug_file = BASE_DIR / "memory" / "last_prompt.txt"
        with open(debug_file, "w", encoding="utf-8") as f:
            f.write(f"QUESTION: {request.question}\n")
            f.write(f"TABLE: {table_name}\n")
            f.write(f"SCHEMA_HASH: {schema_hash}\n")
            f.write(f"MANDATORY_RULES: {mandatory_rules_applied}\n")
            f.write(f"QA_CANDIDATES: {len(qa_rag_candidates)}\n")
            f.write(f"QA_USED_AS_EXAMPLES: {qa_rag_used_as_examples}\n")
            f.write(f"RESOLVED_ENTITIES: {resolved_filters}\n")
            f.write(f"{'='*80}\n")
            f.write(prompt)
        logger.info(f"[FLOW] Prompt saved to {debug_file}")
    except Exception as ex:
        logger.warning(f"[FLOW] Debug write failed: {ex}")

    # ── Step 6: LLM Generate SQL ─────────────────────────────────────────────
    raw_output = client.generate_sql(prompt)

    try:
        cleaned_output = clean_model_output(raw_output)
    except Exception as ex:
        logger.warning(f"clean_model_output error: {ex}")
        cleaned_output = raw_output.strip() if raw_output else "ERROR: CANNOT_GENERATE_SQL"

    # ── Step 7: SQL Guard (safety check) ──────────────────────────────────────
    is_safe, safety_error = validate_output(cleaned_output)
    if not is_safe:
        _src = _build_llm_source(LLM_PROVIDER, getattr(client, 'model', None), table_name, "SQL safety check failed", False)
        append_history(request.question, cleaned_output, source="llm", safe=False, table_name=table_name,
                       source_label=_src["source_label"], source_detail=_src["source_detail"])
        return GenerateSQLResponse(
            success=False, sql=cleaned_output, error=safety_error,
            source="llm", source_label=_src["source_label"], source_detail=_src["source_detail"],
            match_score=None,
        )

    if cleaned_output.startswith("ERROR:"):
        _src = _build_llm_source(LLM_PROVIDER, getattr(client, 'model', None), table_name, "LLM returned ERROR", True)
        append_history(request.question, cleaned_output, source="llm", safe=True, table_name=table_name,
                       source_label=_src["source_label"], source_detail=_src["source_detail"])
        return GenerateSQLResponse(
            success=False, sql="", error=cleaned_output,
            source="llm", source_label=_src["source_label"], source_detail=_src["source_detail"],
            match_score=None,
        )

    # ── Step 8: SQL Semantic Validator ────────────────────────────────────────
    all_errors: list[str] = []

    # 8a: Column existence
    try:
        col_ok, col_msg, _ = validate_columns(cleaned_output, table_name)
        if not col_ok:
            all_errors.append(f"[columns] {col_msg}")
    except Exception as e:
        logger.warning(f"[FLOW] validate_columns error: {e}")

    # 8b: Full semantic validation with schema + resolved filters + schema_context + mandatory_rules
    try:
        sem_valid, sem_errors = validate_sql_semantics(
            cleaned_output, request.question, schema,
            resolved_filters=resolved_filters,
            schema_context=schema_context,
            mandatory_rules=mandatory_rules,
        )
        if not sem_valid:
            all_errors.extend(sem_errors)
    except Exception as e:
        logger.warning(f"[FLOW] validate_sql_semantics error: {e}")

    # ── Step 9: Retry with ALL errors combined ────────────────────────────────
    if all_errors:
        logger.info(f"[FLOW] Collected {len(all_errors)} errors, retrying ONCE...")
        retry_feedback = (
            f"\n\n=== SQL KHONG HOP LE ===\n"
            f"Cau hoi: \"{request.question}\"\n"
            f"Mandatory rules applied: {mandatory_rules_applied}\n"
            f"Resolved entities: {[e.get('column') + '=' + e.get('value', '') for e in resolved_filters]}\n"
            f"Loi:\n  " + "\n  ".join(all_errors) + "\n\n"
            f"Hay tra lai SQL da sua.\n"
            f"Chi SQL thuan, khong giai thich.\n"
        )
        try:
            retry_prompt = prompt + retry_feedback
            raw = client.generate_sql(retry_prompt)
            cleaned_output = clean_model_output(raw)
            cleaned_output = fix_order_by_direction(cleaned_output, request.question)
            logger.info("[FLOW] Retry successful")
        except Exception as ex:
            logger.warning(f"[FLOW] Retry error: {ex}")

    # ── Step 10: Post-validation auto-fixes ──────────────────────────────────
    try:
        cleaned_output = strip_status_for_neutral(cleaned_output, request.question, schema)
        cleaned_output = auto_fix_year(cleaned_output, request.question, schema)
        cleaned_output = auto_fix_normalized_literals(cleaned_output)
    except Exception as ex:
        logger.warning(f"[FLOW] Auto-fix error: {ex}")

    # Auto-fix: ensure line_status = 294 when mandatory rules say so
    if "COMPLETED_ORDER_REQUIRED" in mandatory_rules_applied:
        try:
            has_status = bool(re.search(r"line_status\s*=\s*294", cleaned_output, re.IGNORECASE))
            if not has_status:
                fixed = ensure_completed_status(cleaned_output, schema)
                if fixed != cleaned_output:
                    logger.info("[FLOW] Auto-fix: injected line_status = 294")
                    cleaned_output = fixed
        except Exception as ex:
            logger.warning(f"[FLOW] ensure_completed_status error: {ex}")

    # ── Final safety check ────────────────────────────────────────────────────
    is_safe_final, safety_error_final = validate_output(cleaned_output)
    if not is_safe_final:
        _src = _build_llm_source(LLM_PROVIDER, getattr(client, 'model', None), table_name, "Final safety check failed", False)
        return GenerateSQLResponse(
            success=False, sql=cleaned_output, error=safety_error_final,
            source="llm", source_label=_src["source_label"], source_detail=_src["source_detail"],
            match_score=None,
        )

    # ── Log final result ───────────────────────────────────────────────────────
    _src = _build_llm_source(LLM_PROVIDER, getattr(client, 'model', None), table_name, "Generated by LLM", True)
    append_history(request.question, cleaned_output, source="llm", safe=True, table_name=table_name,
                   source_label=_src["source_label"], source_detail=_src["source_detail"])
    append_candidate(request.question, cleaned_output, source="llm", safe=True, table_name=table_name)

    logger.info(
        f"[FLOW] SUCCESS: question='{request.question[:50]}' "
        f"table={table_name} hash={schema_hash} "
        f"rules={mandatory_rules_applied} "
        f"entities={len(resolved_filters)} "
        f"qa_candidates={len(qa_rag_candidates)} "
        f"qa_as_examples={qa_rag_used_as_examples} "
        f"sql='{cleaned_output[:100]}'"
    )

    return GenerateSQLResponse(
        success=True, sql=cleaned_output, error=None,
        source="llm", source_label=_src["source_label"],
        source_detail={
            **_src["source_detail"],
            "flow": {
                "schema_rag_first": True,
                "qa_rag_never_direct_execute": True,
                "schema_hash": schema_hash,
                "mandatory_rules": mandatory_rules_applied,
                "resolved_entities_count": len(resolved_filters),
                "qa_candidates_count": len(qa_rag_candidates),
                "qa_rag_used_as_examples": qa_rag_used_as_examples,
            },
        },
        match_score=None,
        suggested_template=None,
    )


_SQL_TABLE_REF_RE = re.compile(
    r'\b(FROM|JOIN)\s+("(?:""|[^"])+"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][A-Za-z0-9_]*|\d[A-Za-z0-9_]*)',
    re.IGNORECASE,
)


def _quote_sql_identifier(identifier: str) -> str:
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", identifier):
        return identifier
    return '"' + identifier.replace('"', '""') + '"'


def _strip_sql_identifier_quotes(identifier: str) -> str:
    ident = (identifier or "").strip()
    if len(ident) >= 2 and ident[0] == '"' and ident[-1] == '"':
        return ident[1:-1].replace('""', '"')
    if len(ident) >= 2 and ((ident[0] == "`" and ident[-1] == "`") or (ident[0] == "[" and ident[-1] == "]")):
        return ident[1:-1]
    return ident


def _rewrite_single_bad_table_ref(sql: str, resolved_table: str | None) -> str:
    """Repair old taught SQL that references a stale single table name."""
    if not sql or not resolved_table:
        return sql

    refs = [_strip_sql_identifier_quotes(m.group(2)) for m in _SQL_TABLE_REF_RE.finditer(sql)]
    unique_refs = list(dict.fromkeys(refs))
    if len(unique_refs) != 1 or unique_refs[0] == resolved_table:
        return sql

    try:
        sqlite_tables = set(list_tables())
    except Exception:
        sqlite_tables = set()

    old_ref = unique_refs[0]
    if resolved_table not in sqlite_tables or old_ref in sqlite_tables:
        return sql

    replacement = _quote_sql_identifier(resolved_table)

    def replace_ref(match: re.Match) -> str:
        if _strip_sql_identifier_quotes(match.group(2)) == old_ref:
            return f"{match.group(1)} {replacement}"
        return match.group(0)

    fixed = _SQL_TABLE_REF_RE.sub(replace_ref, sql)
    if fixed != sql:
        logger.info("[ASK] Repaired taught SQL table ref: %s -> %s", old_ref, resolved_table)
    return fixed


def _find_exact_taught_qa(question: str, table_name: str | None):
    from app.text_normalizer import normalize_text

    normalized = normalize_text(question)
    matches = []
    for qa in get_all_taught_qa(table_name=table_name):
        if not qa.verified:
            continue
        patterns = [qa.question, qa.question_norm] + list(qa.question_patterns or [])
        if any(normalize_text(p or "") == normalized for p in patterns):
            matches.append(qa)

    if not matches:
        return None

    matches.sort(
        key=lambda qa: (
            qa.table_name == table_name,
            qa.rating,
            qa.usage_count,
            qa.updated_at,
        ),
        reverse=True,
    )
    return matches[0]


def _try_execute_exact_taught_qa(question: str, resolved_table: str | None, schema: dict | None):
    """Use a verified exact taught Q&A locally before any LLM work."""
    qa = _find_exact_taught_qa(question, resolved_table)
    if not qa:
        return None

    sql = _rewrite_single_bad_table_ref(qa.sql.strip(), resolved_table)

    is_safe, safety_error = validate_output(sql)
    if not is_safe:
        logger.warning("[ASK] Exact taught Q&A skipped by safety check qa_id=%s error=%s", qa.id, safety_error)
        return None

    try:
        col_ok, col_msg, _ = validate_columns(sql)
        if not col_ok:
            logger.warning("[ASK] Exact taught Q&A skipped by column check qa_id=%s error=%s", qa.id, col_msg)
            return None
    except Exception as exc:
        logger.warning("[ASK] Exact taught Q&A column check failed qa_id=%s error=%s", qa.id, exc)
        return None

    try:
        join_valid, join_msg = validate_sql_joins(sql)
        if not join_valid:
            logger.warning("[ASK] Exact taught Q&A skipped by join check qa_id=%s error=%s", qa.id, join_msg)
            return None
    except Exception:
        pass

    mandatory_rules_list = []
    try:
        from app.mandatory_rules import get_mandatory_rules
        mandatory_rules_list = get_mandatory_rules(question, [])
    except Exception:
        mandatory_rules_list = []

    if schema:
        try:
            sem_valid, sem_errors = validate_sql_semantics(
                sql,
                question,
                schema,
                resolved_filters=[],
                schema_context=None,
                mandatory_rules=mandatory_rules_list,
            )
            if not sem_valid:
                logger.warning(
                    "[ASK] Exact taught Q&A skipped by semantic check qa_id=%s errors=%s",
                    qa.id,
                    sem_errors,
                )
                return None
        except Exception as exc:
            logger.warning("[ASK] Exact taught Q&A semantic check failed qa_id=%s error=%s", qa.id, exc)
            return None

    exec_result = execute_sql(sql)
    if not exec_result.get("success"):
        logger.warning(
            "[ASK] Exact taught Q&A execution failed qa_id=%s error=%s",
            qa.id,
            exec_result.get("error"),
        )
        return None

    try:
        update_taught_qa_usage(qa.id)
    except Exception:
        pass

    source_detail = {
        "type": "taught_qa",
        "provider": None,
        "model": None,
        "qa_id": qa.id,
        "matched_question": qa.question,
        "table_name": resolved_table,
        "sql_from_template": True,
        "reason": "Exact taught question matched locally",
    }
    append_history(
        question,
        sql,
        source="taught_qa",
        safe=True,
        table_name=resolved_table,
        source_label="Taught Q&A",
        source_detail=source_detail,
    )

    return {
        "success": True,
        "question": question,
        "sql": sql,
        "source": "taught_qa",
        "source_label": "Taught Q&A",
        "source_detail": source_detail,
        "match_score": 100.0,
        "results": {
            "columns": exec_result["columns"],
            "rows": exec_result["rows"],
            "row_count": exec_result["row_count"],
        },
        "error": None,
        "columns": exec_result["columns"],
        "rows": exec_result["rows"],
        "row_count": exec_result["row_count"],
    }


@app.post("/ask")
async def ask_question(request: AskRequest, user: dict = Depends(require_current_user)):
    try:
        return await _ask_question_internal(request, user)
    except Exception as exc:
        logger.exception("/ask failed")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "question": request.question if request else None,
                "sql": "",
                "results": None,
                "error": "INTERNAL_SERVER_ERROR",
                "message": str(exc),
            },
        )

async def _ask_question_internal(request: AskRequest, user: dict = Depends(require_current_user)):
    """Generate SQL and EXECUTE via CORRECT flow.

    CORRECT FLOW:
      1. Validate input + table
      2. Schema RAG retrieval (ALWAYS first)
      3. Entity Resolver
      4. Mandatory Business Rules
      5. Q&A RAG (EXAMPLES ONLY)
      6. Build compact prompt
      7. LLM generate SQL
      8. SQL Guard (safety)
      9. SQL Semantic Validator
      10. Auto-fixes
      11. Execute SQL (ONLY after full validation)
      12. Return results

    FORBIDDEN:
      - Q&A RAG confidence >= 0.3 -> execute directly
      - Any SQL execution without full validation
    """
    question = request.question.strip()
    table_name = request.get_table()  # accepts both 'table' and 'table_name'

    available_tables = list_tables()

    if table_name and table_name not in available_tables:
        return JSONResponse(
            status_code=400,
            content={
                "success": False, "question": question, "sql": "",
                "results": None,
                "error": f"Chua co du lieu '{table_name}'. Vui long upload va analyze Excel truoc.",
            },
        )

    if not available_tables:
        return JSONResponse(
            status_code=400,
            content={
                "success": False, "question": question, "sql": "",
                "results": None,
                "error": "ERROR: NO_TABLES_REGISTERED",
            },
        )

    is_valid, validation_error = validate_input(question)
    if not is_valid:
        return JSONResponse(
            status_code=400,
            content={
                "success": False, "question": question, "sql": "",
                "results": None,
                "error": validation_error,
            },
        )

    # Resolve actual table name
    resolved_table = table_name or (
        available_tables[0].get("table_name") if isinstance(available_tables[0], dict) else available_tables[0]
    )

    # Get schema
    schema = get_table_schema(resolved_table)
    if not schema:
        return JSONResponse(
            status_code=400,
            content={
                "success": False, "question": question, "sql": "",
                "results": None,
                "error": f"ERROR: TABLE_NOT_FOUND: {resolved_table}",
            },
        )

    # Get schema hash for logging
    schema_hash = "unknown"
    try:
        from app.schema_rag_db import get_stored_hash
        schema_hash = get_stored_hash(resolved_table) or "unknown"
    except Exception:
        pass

    table_profile = None
    table_profile_file = None
    try:
        from app.table_profile import load_table_profile, table_profile_path
        table_profile = load_table_profile(resolved_table)
        table_profile_file = str(table_profile_path(resolved_table))
    except Exception as e:
        logger.warning(f"[ASK] Table profile load failed: {e}")

    validation_steps: list[dict] = []
    debug_info = {
        "used_cached_analysis": True,
        "ask_did_not_call_analyze_excel": True,
        "table_profile_path": table_profile_file,
        "table_profile_loaded": bool(table_profile),
        "schema_context_used": None,
        "entity_matches": [],
        "top_similar_qa": [],
        "rerank_scores": [],
        "prompt_context_summary": {},
        "llm_output": None,
        "generated_sql": None,
        "final_sql": None,
        "validation_steps": validation_steps,
    }

    direct_taught_response = _try_execute_exact_taught_qa(question, resolved_table, schema)
    if direct_taught_response:
        if request.debug:
            debug_info["top_similar_qa"] = [{
                "source": "exact_taught_qa",
                "qa_id": direct_taught_response.get("source_detail", {}).get("qa_id"),
                "matched_question": direct_taught_response.get("source_detail", {}).get("matched_question"),
            }]
            debug_info["generated_sql"] = direct_taught_response.get("sql")
            debug_info["final_sql"] = direct_taught_response.get("sql")
            debug_info["validation_steps"] = [
                {"step": "exact_taught_safety", "ok": True},
                {"step": "exact_taught_column_validation", "ok": True},
                {"step": "exact_taught_semantic_validation", "ok": True},
                {"step": "execute", "ok": True},
            ]
            direct_taught_response["debug"] = debug_info
        logger.info(
            "[ASK] RESULT: exact taught Q&A question='%s' table=%s rows=%s",
            question[:50],
            resolved_table,
            direct_taught_response.get("row_count"),
        )
        return direct_taught_response

    # Step 1: Schema RAG Retrieval (ALWAYS runs first)
    schema_context = None
    try:
        from app.schema_context_retriever import retrieve_schema_context
        schema_context = retrieve_schema_context(question, resolved_table)
        logger.info(
            f"[ASK] SchemaRAG table={resolved_table} hash={schema_hash} "
            f"cols={len(schema_context.relevant_columns)} "
            f"entities={len(schema_context.matched_entities)} "
            f"embed={schema_context.embed_available}"
        )
    except Exception as e:
        logger.warning(f"[ASK] SchemaRAG failed: {e}")
        schema_context = None
    if schema_context:
        try:
            debug_info["schema_context_used"] = schema_context.to_dict()
        except Exception:
            debug_info["schema_context_used"] = {
                "matched_entities_count": len(getattr(schema_context, "matched_entities", []) or []),
                "embed_available": getattr(schema_context, "embed_available", None),
                "rebuild_needed": getattr(schema_context, "rebuild_needed", None),
                "schema_hash": schema_hash,
            }

    # Step 2: Entity Resolver (READ-ONLY debug evidence; never auto-inject)
    resolved_filters: list = []
    resolver_debug = {
        "entity_candidates": [],
        "accepted_entities": [],
        "rejected_entities": [],
        "note": "Only for debug. Do not auto-inject filters.",
    }
    if schema_context and schema_context.matched_entities:
        resolved_filters = [
            {
                "column": e.matched_column,
                "value": e.matched_value,
                "confidence": e.confidence,
                "role": e.semantic_role,
                "match_type": e.match_type,
                "raw_text": e.entity_text,
                "normalized": e.normalized,
            }
            for e in schema_context.matched_entities
        ]
        logger.info(f"[ASK] Entity Resolver debug evidence: {len(resolved_filters)} from Schema RAG")
    else:
        try:
            from app.entity_value_resolver import resolve_entity_values
            resolved_filters = resolve_entity_values(question, schema, resolved_table)
            logger.info(f"[ASK] Entity Resolver debug evidence: {len(resolved_filters)} from direct resolution")
        except Exception as e:
            logger.warning(f"[ASK] Entity resolver fallback failed: {e}")
    resolver_debug["entity_candidates"] = resolved_filters
    debug_info["entity_matches"] = resolved_filters
    debug_info["entity_resolver"] = resolver_debug

    # Step 3: Mandatory Business Rules
    mandatory_rules_applied: list[str] = []
    mandatory_rules_list: list = []
    mandatory_rules_section = ""
    try:
        from app.mandatory_rules import get_mandatory_rules, build_mandatory_rules_section
        mandatory_rules_list = get_mandatory_rules(question, [])
        mandatory_rules_applied = [r.code for r in mandatory_rules_list]
        mandatory_rules_section = build_mandatory_rules_section(question, [])
        logger.info(f"[ASK] Mandatory Rules: {mandatory_rules_applied}")
    except Exception as e:
        logger.warning(f"[ASK] Mandatory rules failed: {e}")

    # Step 4: Q&A RAG (EXAMPLES ONLY, never direct execution)
    qa_rag_candidates: list = []
    qa_rag_used_as_examples = False
    try:
        from app.rag_engine import retrieve_qa_examples, LAYER2_TOP_K
        qa_result = retrieve_qa_examples(question, resolved_table, schema_hash, top_k=LAYER2_TOP_K, run_layer2=False)
        qa_rag_candidates = qa_result.get("candidates", [])
        debug_info["top_similar_qa"] = qa_rag_candidates
        debug_info["retrieval_debug"] = qa_result.get("retrieval_debug")
        debug_info["rerank_scores"] = [
            {
                "qa_id": c.get("qa_id"),
                "question": c.get("question"),
                "final_score": c.get("final_score"),
                "score_breakdown": c.get("score_breakdown"),
                "metadata": c.get("metadata"),
            }
            for c in qa_rag_candidates
        ]
        logger.info(f"[ASK] Q&A RAG: {len(qa_rag_candidates)} candidates")
    except Exception as e:
        logger.warning(f"[ASK] Q&A RAG failed: {e}")

    # Step 5: Build Prompt
    try:
        client = get_llm_client()
    except ValueError:
        return JSONResponse(
            status_code=503,
            content={
                "success": False, "question": question, "sql": "",
                "results": None,
                "error": "ERROR: LLM_NOT_CONFIGURED",
                "source": "llm", "source_label": "LLM (not configured)",
            },
        )

    try:
        if resolved_table and table_exists(resolved_table):
            prompt = build_single_table_prompt(question, resolved_table)
        else:
            prompt = build_prompt(question, resolved_table)
    except RuntimeError as e:
        return JSONResponse(
            status_code=400,
            content={
                "success": False, "question": question, "sql": "",
                "results": None,
                "error": f"ERROR: {str(e)}",
            },
        )

    # 5a: Inject mandatory rules
    if mandatory_rules_section:
        prompt = prompt + "\n\n" + mandatory_rules_section

    # 5b: Entity resolver is debug-only. Do NOT inject filters into prompt.
    if resolved_filters:
        debug_info["entity_resolver"]["accepted_entities"] = []
        debug_info["entity_resolver"]["rejected_entities"] = resolved_filters

    # 5c: Inject Q&A RAG as EXAMPLES and PROPOSED TEMPLATE
    if qa_rag_candidates:
        qa_lines = [
            "\n\n=== CÂU HỎI GỐC TIẾNG VIỆT ===",
            question,
            "\n=== TOP 5 Q&A EXAMPLES (FOR REFERENCE ONLY) ===",
            "Nhung vi du nay la top Q&A tuong tu nhat sau retrieval + rerank.",
            "LLM phai doc NGUYEN VAN cau hoi goc tieng Viet o tren, so sanh voi toan bo top 5 Q&A, hoc pattern SQL tu cac vi du, ket hop voi schema va business rules de sinh SQL MOI.",
            "Khong copy nguyen SQL cu khi cau hoi hien tai khac. Khong tu them filter entity neu cau hoi goc khong neu entity ro rang.",
        ]

        # Check if we have a high-confidence generated_sql from Layer 2
        layer2_conf = qa_result.get("layer2_confidence", 0.0)
        generated_sql = qa_result.get("generated_sql")

        if generated_sql and layer2_conf >= 0.5:
            qa_lines.append("\n=== PROPOSED GENERATED SQL ===")
            qa_lines.append("He thong da sinh SQL moi tu top-5 Q&A examples + schema knowledge:")
            qa_lines.append(f"{generated_sql}")
            qa_lines.append(f"(Confidence: {layer2_conf:.2f} - {qa_result.get('layer2_reasoning', '')})")
            qa_lines.append("Hay dung mau tren lam co so, ket hop voi SCHEMA CONTEXT va BUSINESS RULES de sinh ra SQL cuoi cung chinh xac nhat.\n")

        qa_lines.append(f"Tim thay {len(qa_rag_candidates)} vi du goc:")
        for i, cand in enumerate(qa_rag_candidates[:5], 1):
            meta = cand.get("metadata", {}) or {}
            qa_lines.append(
                f"\nVi du {i} (final={cand.get('final_score', cand.get('hybrid_score', 0)):.3f}, "
                f"hybrid={cand.get('hybrid_score', 0):.3f}, "
                f"intent={meta.get('intent')}, metric={meta.get('metric')}, table={cand.get('table_name')}, "
                f"time_pattern={meta.get('time_pattern', meta.get('time_grain'))}):"
            )
            qa_lines.append(f"\nVí dụ {i}:")
            qa_lines.append(f"  Câu hỏi đã dạy: {cand.get('question', '')[:160]}")
            qa_lines.append(f"  SQL đã lưu: {cand.get('sql', '')[:300]}")
            qa_lines.append(f"  Entity roles: {', '.join(meta.get('entity_roles', []) or []) or 'none'}")
            qa_lines.append(f"  Score breakdown: {cand.get('score_breakdown', {})}")
            if cand.get('debug_reason'):
                qa_lines.append(f"  Retrieval note: {cand.get('debug_reason')}")

        prompt = prompt + "\n".join(qa_lines)
        qa_rag_used_as_examples = True
        logger.info(f"[ASK] Q&A RAG injected (with generated_sql: {bool(generated_sql and layer2_conf >= 0.5)})")

    # 5d: Inject time filter
    try:
        ask_intent = detect_question_intents(question)
    except Exception:
        ask_intent = None

    if ask_intent:
        month = ask_intent.get("time_filter", {}).get("month")
        if month:
            dr = (schema or {}).get("data_date_range")
            inferred_year = None
            if dr and dr.get("max"):
                m = re.search(r"(\d{4})", str(dr["max"]))
                if m:
                    inferred_year = m.group(1)
            year_str = inferred_year or "2026"
            date_literal = f"'{year_str}-{int(month):02d}'"
            prompt = prompt + (
                f"\n\n=== TIME FILTER ===\n"
                f"Neu hoi 'thang {month}', dung: "
                f"WHERE strftime('%Y-%m', order_date) = {date_literal}\n"
            )

    logger.info(
        f"[ASK] Prompt: rules={mandatory_rules_applied} "
        f"entities={len(resolved_filters)} "
        f"qa_candidates={len(qa_rag_candidates)} "
        f"qa_as_examples={qa_rag_used_as_examples}"
    )
    debug_info["llm_prompt"] = prompt
    debug_info["prompt_context_summary"] = {
        "has_table_profile": "TABLE PROFILE" in prompt,
        "has_schema_context": "SCHEMA CONTEXT" in prompt,
        "has_entity_matches": bool(resolved_filters),
        "has_top_5_qa": "TOP 5 Q&A" in prompt,
        "has_original_question": "=== CÂU HỎI GỐC TIẾNG VIỆT ===" in prompt,
        "entity_resolver_injected_filters": False,
        "mandatory_rules": mandatory_rules_applied,
        "qa_candidates_count": len(qa_rag_candidates),
        "prompt_chars": len(prompt),
    }

    # Step 6: LLM Generate SQL
    raw_output = client.generate_sql(prompt)
    debug_info["llm_output"] = raw_output
    try:
        cleaned_output = clean_model_output(raw_output)
    except Exception as ex:
        logger.warning(f"clean_model_output error: {ex}")
        cleaned_output = raw_output.strip() if raw_output else "ERROR: CANNOT_GENERATE_SQL"
    debug_info["generated_sql"] = cleaned_output

    # Step 7: SQL Guard
    is_safe, safety_error = validate_output(cleaned_output)
    validation_steps.append({"step": "output_safety", "ok": bool(is_safe), "message": safety_error})
    if not is_safe:
        _src = _build_llm_source(LLM_PROVIDER, getattr(client, 'model', None), resolved_table, "SQL safety check failed", False)
        content = {
                "success": False, "question": question, "sql": cleaned_output,
                "results": None, "error": safety_error,
                "source": "llm", "source_label": _src["source_label"],
            }
        if request.debug:
            content["debug"] = debug_info
        return JSONResponse(status_code=400, content=content)

    if cleaned_output.startswith("ERROR:"):
        _src = _build_llm_source(LLM_PROVIDER, getattr(client, 'model', None), resolved_table, "LLM returned ERROR", True)
        validation_steps.append({"step": "llm_error_output", "ok": False, "message": cleaned_output})
        content = {
                "success": False, "question": question, "sql": "",
                "results": None, "error": cleaned_output,
                "source": "llm", "source_label": _src["source_label"],
            }
        if request.debug:
            content["debug"] = debug_info
        return JSONResponse(status_code=400, content=content)

    # Step 8: SQL Semantic Validator
    all_errors: list[str] = []
    try:
        col_ok, col_msg, _ = validate_columns(cleaned_output)
        validation_steps.append({"step": "column_validation", "ok": bool(col_ok), "message": None if col_ok else col_msg})
        if not col_ok:
            all_errors.append(f"[columns] {col_msg}")
    except Exception as e:
        validation_steps.append({"step": "column_validation", "ok": False, "message": str(e)})
        logger.warning(f"[ASK] validate_columns error: {e}")

    # 8b: Full semantic validation with schema + resolved filters + schema_context + mandatory_rules
    try:
        sem_valid, sem_errors = validate_sql_semantics(
            cleaned_output, question, schema,
            resolved_filters=resolved_filters,
            schema_context=schema_context,
            mandatory_rules=mandatory_rules_list,
        )
        validation_steps.append({"step": "semantic_validation", "ok": bool(sem_valid), "message": sem_errors})
        if not sem_valid:
            all_errors.extend(sem_errors)
    except Exception as e:
        validation_steps.append({"step": "semantic_validation", "ok": False, "message": str(e)})
        logger.warning(f"[ASK] validate_sql_semantics error: {e}")

    # Step 9: Retry with ALL errors
    if all_errors:
        logger.info(f"[ASK] Collected {len(all_errors)} errors, retrying ONCE...")
        retry_feedback = (
            f"\n\n=== SQL KHONG HOP LE ===\n"
            f"Cau hoi: \"{question}\"\n"
            f"Mandatory rules: {mandatory_rules_applied}\n"
            f"Entity resolver debug only: {len(resolved_filters)} candidates found. DO NOT auto-inject these into SQL.\n"
            f"Loi:\n  " + "\n  ".join(all_errors) + "\n\n"
            f"Hay tra lai SQL da sua.\n"
            f"Chi SQL thuan, khong giai thich.\n"
        )
        try:
            retry_prompt = prompt + retry_feedback
            raw = client.generate_sql(retry_prompt)
            cleaned_output = clean_model_output(raw)
            cleaned_output = fix_order_by_direction(cleaned_output, question)
        except Exception as ex:
            logger.warning(f"[ASK] Retry error: {ex}")

    # Step 10: Auto-fixes
    try:
        cleaned_output = strip_status_for_neutral(cleaned_output, question, schema)
        cleaned_output = auto_fix_year(cleaned_output, question, schema)
        cleaned_output = auto_fix_normalized_literals(cleaned_output)
    except Exception as ex:
        logger.warning(f"[ASK] Auto-fix error: {ex}")

    if "COMPLETED_ORDER_REQUIRED" in mandatory_rules_applied:
        try:
            has_status = bool(re.search(r"line_status\s*=\s*294", cleaned_output, re.IGNORECASE))
            if not has_status:
                fixed = ensure_completed_status(cleaned_output, schema)
                if fixed != cleaned_output:
                    logger.info("[ASK] Auto-fix: injected line_status = 294")
                    cleaned_output = fixed
        except Exception as ex:
            logger.warning(f"[ASK] ensure_completed_status error: {ex}")

    try:
        fixed = fix_product_list_columns(cleaned_output, question, schema)
        if fixed != cleaned_output:
            logger.info("[ASK] Auto-fix: added product columns")
            cleaned_output = fixed
    except Exception as ex:
        logger.warning(f"[ASK] fix_product_list_columns error: {ex}")

    # Final safety check
    is_safe_final, safety_final = validate_output(cleaned_output)
    validation_steps.append({"step": "final_safety", "ok": bool(is_safe_final), "message": safety_final})
    if not is_safe_final:
        _src = _build_llm_source(LLM_PROVIDER, getattr(client, 'model', None), resolved_table, "Final safety check failed", False)
        content = {
                "success": False, "question": question, "sql": cleaned_output,
                "results": None, "error": safety_final,
                "source": "llm", "source_label": _src["source_label"],
            }
        if request.debug:
            content["debug"] = debug_info
        return JSONResponse(status_code=400, content=content)

    _src = _build_llm_source(LLM_PROVIDER, getattr(client, 'model', None), resolved_table, "Generated by LLM", True)
    append_history(question, cleaned_output, source="llm", safe=True, table_name=resolved_table,
                  source_label=_src["source_label"], source_detail=_src["source_detail"])
    append_candidate(question, cleaned_output, source="llm", safe=True, table_name=resolved_table)

    # Step 11: Execute SQL (ONLY after full validation)
    exec_result = execute_sql(cleaned_output)
    validation_steps.append({"step": "execute", "ok": bool(exec_result.get("success")), "message": exec_result.get("error")})

    # Self-heal: column error
    col_err = str(exec_result.get("error") or "")
    is_col_err = "no such column" in col_err.lower() or "ambiguous column name" in col_err.lower()
    if not exec_result["success"] and is_col_err:
        try:
            all_cols = {f"{resolved_table}.{c['name']}" for c in (schema.get("columns") or [])}
            retry_p2 = prompt + (
                f"\n\n=== LOI COT ===\n{exec_result['error']}\n"
                f"Tat ca cot: {sorted(all_cols)}\n"
                f"Hay sinh lai SQL dung cot ton tai.\n"
            )
            raw2 = client.generate_sql(retry_p2)
            cleaned2 = clean_model_output(raw2)
            exec2 = execute_sql(cleaned2)
            if exec2["success"]:
                cleaned_output = cleaned2
                exec_result = exec2
        except Exception as ex:
            logger.warning(f"[ASK] Column error retry failed: {ex}")

    # Optional maintenance-only self-heal. Disabled by default because /ask must
    # only read cached artifacts/indexes and must not scan/rebuild table data.
    allow_rebuild_on_ask = os.getenv("AUTO_REBUILD_ON_ASK", "0").lower() in ("1", "true", "yes")
    if allow_rebuild_on_ask and exec_result["success"] and exec_result["row_count"] == 0:
        tbl_h = resolved_table
        norm_pat = re.compile(r"(\w+_norm)\s+LIKE\s+'%([^']+)%'", re.IGNORECASE)
        for norm_col, like_val in norm_pat.findall(cleaned_output):
            if norm_col.endswith("_norm"):
                orig = norm_col[:-5]
            elif norm_col.endswith("_compact"):
                orig = norm_col[:-8]
            else:
                continue
            from app.text_normalizer import normalize_for_search
            norm_like = normalize_for_search(like_val)
            try:
                from app.db_engine import get_db
                conn = get_db()
                cur = conn.execute(
                    f"SELECT COUNT(*) FROM \"{tbl_h}\" WHERE {orig} IS NOT NULL AND LOWER({orig}) LIKE '%{norm_like.lower()}%'"
                )
                raw_match = cur.fetchone()[0] if cur.fetchone()[0] else 0
                conn.close()
                if raw_match > 0:
                    logger.warning(f"[ASK] Self-heal: stale {norm_col} detected, rebuilding...")
                    from app.db_engine import ensure_normalized_columns
                    from app.entity_value_index_builder import build_entity_value_index
                    ensure_normalized_columns(tbl_h, force_rebuild=True)
                    build_entity_value_index(tbl_h)
                    exec_result = execute_sql(cleaned_output)
                    break
            except Exception:
                pass

    # Fix norm in SELECT
    norm_fix_pat = re.compile(r'\b(\w+?)(?:_norm|_compact)\b(?!\s*LIKE)', re.IGNORECASE)
    def _strip_norm(m):
        return m.group(1)
    if norm_fix_pat.search(cleaned_output):
        fixed_sql = norm_fix_pat.sub(_strip_norm, cleaned_output)
        if fixed_sql != cleaned_output:
            logger.info("[ASK] Fixed _norm/_compact in SELECT")
            cleaned_output = fixed_sql
            exec_result2 = execute_sql(cleaned_output)
            if exec_result2["success"]:
                exec_result = exec_result2

    logger.info(
        f"[ASK] RESULT: question='{question[:50]}' "
        f"table={resolved_table} hash={schema_hash} "
        f"rules={mandatory_rules_applied} "
        f"entities={len(resolved_filters)} "
        f"qa_candidates={len(qa_rag_candidates)} "
        f"qa_as_examples={qa_rag_used_as_examples} "
        f"exec_success={exec_result['success']} rows={exec_result.get('row_count')}"
    )

    # Step 12: Return
    debug_info["final_sql"] = cleaned_output
    debug_info["validation_steps"] = validation_steps
    response = {
        "success": exec_result["success"],
        "question": question,
        "sql": cleaned_output,
        "source": "llm",
        "source_label": _src["source_label"],
        "source_detail": {
            **_src["source_detail"],
            "flow": {
                "schema_rag_first": True,
                "qa_rag_never_direct_execute": True,
                "schema_hash": schema_hash,
                "mandatory_rules": mandatory_rules_applied,
                "resolved_entities_count": len(resolved_filters),
                "qa_candidates_count": len(qa_rag_candidates),
                "qa_rag_used_as_examples": qa_rag_used_as_examples,
            },
        },
        "match_score": None,
        "results": {
            "columns": exec_result["columns"],
            "rows": exec_result["rows"],
            "row_count": exec_result["row_count"],
        } if exec_result["success"] else None,
        "error": exec_result.get("error"),
        "columns": exec_result["columns"] if exec_result["success"] else None,
        "rows": exec_result["rows"] if exec_result["success"] else None,
        "row_count": exec_result["row_count"] if exec_result["success"] else None,
    }
    if request.debug:
        response["debug"] = debug_info
    return response

    available_tables = list_tables()

    if table_name and table_name not in available_tables:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "question": question,
                "sql": "",
                "results": None,
                "error": f"Chua co du lieu '{table_name}'. Vui long upload va analyze Excel truoc.",
            },
        )

    if not available_tables:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "question": question,
                "sql": "",
                "results": None,
                "error": "ERROR: NO_TABLES_REGISTERED",
            },
        )

    is_valid, validation_error = validate_input(question)
    if not is_valid:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "question": question,
                "sql": "",
                "results": None,
                "error": validation_error,
            },
        )




@app.get("/query-templates")
async def get_query_templates(table_name: str | None = None, user: dict = Depends(require_current_user)):
    """Return saved query templates, optionally filtered by table."""
    templates = load_templates()
    if table_name:
        templates = [t for t in templates if t.get("table_name") == table_name]
    return {"success": True, "templates": templates}


def _infer_template_table_name(sql: str) -> str | None:
    """Infer the table scope of a taught SQL template from known tables."""
    known_tables = list_tables()
    matches = []
    sql_lower = (sql or "").lower()
    for table in known_tables:
        table_lower = table.lower()
        if re.search(rf"\b(from|join)\s+{re.escape(table_lower)}\b", sql_lower):
            matches.append(table)
    return matches[0] if len(matches) == 1 else None


@app.get("/query-template-matches")
async def get_query_template_matches(
    question: str,
    table_name: str | None = None,
    user: dict = Depends(require_current_user),
):
    """Return top taught-question matches for debugging RAG retrieval."""
    matches = _get_safe_template_rag_matches(question, table_name, top_k=5, min_score=0)
    return {
        "success": True,
        "question": question,
        "table_name": table_name,
        "matches": [
            {
                "score": m.get("score"),
                "template_id": m.get("template_id"),
                "description": m.get("description"),
                "matched_pattern": m.get("matched_pattern"),
                "common_terms": m.get("common_terms"),
                "can_direct": m.get("can_direct"),
                "compatibility_warnings": m.get("compatibility_warnings"),
                "sql": m.get("sql"),
            }
            for m in matches
        ],
    }


@app.post("/save-query-template")
async def save_query_template(body: SaveTemplateRequest, user: dict = Depends(require_current_user)):
    """Save a new query template after validating the SQL."""
    is_safe, safety_error = validate_output(body.sql)
    if not is_safe:
        return JSONResponse(
            status_code=400,
            content={"success": False, "message": f"SQL khong an toan: {safety_error}"},
        )
    # Validate JOIN pairs
    try:
        join_valid, join_msg = validate_sql_joins(body.sql)
        if not join_valid:
            return JSONResponse(
                status_code=400,
                content={"success": False, "message": f"JOIN_VALIDATION_ERROR: {join_msg}"},
            )
    except Exception:
        pass

    template = add_template(
        description=body.description,
        question_patterns=body.question_patterns,
        sql=body.sql,
        table_name=body.table_name or _infer_template_table_name(body.sql),
        verified=body.verified,
        rating=body.rating if body.rating is not None else 1.0,
    )
    return {"success": True, "template": template, "message": "Da luu cau hoi pho bien."}


@app.delete("/query-templates/{template_id}")
async def remove_query_template(template_id: str, user: dict = Depends(require_current_user)):
    """Delete a query template."""
    deleted = delete_template(template_id)
    if deleted:
        return {"success": True, "message": "Da xoa cau hoi pho bien."}
    return JSONResponse(
        status_code=404,
        content={"success": False, "message": "Khong tim thay cau hoi pho bien."},
    )


@app.get("/query-history")
async def get_query_history(limit: int = 50, user: dict = Depends(require_current_user)):
    """Return recent query history."""
    history = load_history(limit=limit)
    return {"success": True, "history": history}


@app.get("/query-candidates")
async def get_query_candidates(user: dict = Depends(require_current_user)):
    """Return unconfirmed query candidates."""
    candidates = load_candidates()
    return {"success": True, "candidates": candidates}


@app.post("/promote-candidate")
async def promote_candidate(body: SaveTemplateRequest, user: dict = Depends(require_current_user)):
    """Promote a candidate to a saved template."""
    is_safe, safety_error = validate_output(body.sql)
    if not is_safe:
        return JSONResponse(
            status_code=400,
            content={"success": False, "message": f"SQL khong an toan: {safety_error}"},
        )
    # Validate JOIN pairs
    try:
        join_valid, join_msg = validate_sql_joins(body.sql)
        if not join_valid:
            return JSONResponse(
                status_code=400,
                content={"success": False, "message": f"JOIN_VALIDATION_ERROR: {join_msg}"},
            )
    except Exception:
        pass

    template = add_template(
        description=body.description,
        question_patterns=body.question_patterns,
        sql=body.sql,
        table_name=body.table_name or _infer_template_table_name(body.sql),
        verified=body.verified,
        rating=body.rating if body.rating is not None else 1.0,
    )
    remove_candidate(body.question_patterns[0] if body.question_patterns else "")
    return {"success": True, "template": template, "message": "Da luu cau hoi pho bien."}


@app.delete("/query-candidates/{normalized_question}")
async def remove_query_candidate(normalized_question: str, user: dict = Depends(require_current_user)):
    """Delete a query candidate."""
    remove_candidate(normalized_question)
    return {"success": True, "message": "Da xoa candidate."}


# ─── 2-Layer RAG Teaching Endpoints ────────────────────────────────────────────

class TeachQAResquest(BaseModel):
    question: str
    sql: str
    table_name: str | None = None
    rating: float = 1.0
    verified: bool = True
    description: str = ""
    question_patterns: list[str] | None = None


class TeachRatingRequest(BaseModel):
    rating: float


@app.post("/api/teach")
async def api_teach_qa(body: TeachQAResquest, user: dict = Depends(require_current_user)):
    """Save a new taught Q&A to the 2-layer RAG knowledge base."""
    is_safe, safety_error = validate_output(body.sql)
    if not is_safe:
        return JSONResponse(
            status_code=400,
            content={"success": False, "message": f"SQL khong an toan: {safety_error}"},
        )
    try:
        join_valid, join_msg = validate_sql_joins(body.sql)
        if not join_valid:
            return JSONResponse(
                status_code=400,
                content={"success": False, "message": f"JOIN_VALIDATION_ERROR: {join_msg}"},
            )
    except Exception:
        pass

    qa = save_taught_qa(
        question=body.question,
        sql=body.sql,
        table_name=body.table_name or _infer_template_table_name(body.sql),
        rating=body.rating,
        verified=body.verified,
        description=body.description or body.question[:100],
        question_patterns=body.question_patterns,
    )
    return {
        "success": True,
        "qa": {
            "id": qa.id,
            "question": qa.question,
            "sql": qa.sql,
            "table_name": qa.table_name,
            "rating": qa.rating,
            "verified": qa.verified,
            "usage_count": qa.usage_count,
        },
        "message": "Da luu vao he thong day.",
    }


@app.get("/api/teach")
async def api_list_taught_qa(
    table_name: str | None = None,
    user: dict = Depends(require_current_user),
):
    """List all taught Q&A pairs."""
    all_qa = get_all_taught_qa(table_name=table_name)
    return {
        "success": True,
        "count": len(all_qa),
        "items": [
            {
                "id": qa.id,
                "question": qa.question,
                "question_norm": qa.question_norm,
                "sql": qa.sql,
                "table_name": qa.table_name,
                "rating": qa.rating,
                "verified": qa.verified,
                "usage_count": qa.usage_count,
                "description": qa.description,
                "created_at": qa.created_at,
                "updated_at": qa.updated_at,
            }
            for qa in all_qa
        ],
    }


@app.get("/api/teach/stats")
async def api_teach_stats(user: dict = Depends(require_current_user)):
    """Get teaching statistics."""
    stats = get_teach_stats()
    return {"success": True, **stats}


@app.patch("/api/teach/{qa_id}/rating")
async def api_rate_taught_qa(
    qa_id: str,
    body: TeachRatingRequest,
    user: dict = Depends(require_current_user),
):
    """Update rating of a taught Q&A."""
    ok = update_taught_qa_rating(qa_id, body.rating)
    if ok:
        return {"success": True, "message": f"Da cap nhat rating = {body.rating}"}
    return JSONResponse(
        status_code=404,
        content={"success": False, "message": "Khong tim thay Q&A."},
    )


@app.delete("/api/teach/{qa_id}")
async def api_delete_taught_qa(qa_id: str, user: dict = Depends(require_current_user)):
    """Delete a taught Q&A."""
    deleted = delete_taught_qa(qa_id)
    if deleted:
        return {"success": True, "message": "Da xoa Q&A."}
    return JSONResponse(
        status_code=404,
        content={"success": False, "message": "Khong tim thay Q&A."},
    )


@app.post("/api/teach/migrate")
async def api_migrate_from_memory(user: dict = Depends(require_current_user)):
    """Migrate existing templates from query_memory.json to teach.db."""
    count = migrate_from_query_memory()
    return {"success": True, "migrated": count, "message": f"Da migrate {count} templates."}


@app.get("/api/rag/debug")
async def api_rag_debug(
    question: str,
    table_name: str | None = None,
    user: dict = Depends(require_current_user),
):
    """Debug endpoint: show Layer 1 and Layer 2 results for a question."""
    from app.rag_engine import layer1_retrieve, layer2_llm_pick_best

    # Layer 1
    layer1_candidates = layer1_retrieve(question, table_name=table_name, top_k=5)
    layer1_data = [c.to_dict() for c in layer1_candidates]

    # Layer 2
    layer2_result = layer2_llm_pick_best(question, table_name, layer1_candidates)
    layer2_data = layer2_result.to_dict()

    return {
        "success": True,
        "question": question,
        "table_name": table_name,
        "layer1": {
            "count": len(layer1_candidates),
            "candidates": layer1_data,
        },
        "layer2": layer2_data,
    }


# --- Direct SQL Query ---

class ExecuteSQLRequest(BaseModel):
    sql: str
    original_sql: str | None = None
    original_source: dict | None = None


@app.post("/execute-sql")
async def execute_sql_direct(request: ExecuteSQLRequest, user: dict = Depends(require_current_user)):
    """Execute a SQL query directly without LLM."""
    sql = request.sql.strip()
    if not sql:
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": "SQL query is empty"},
        )

    is_safe, safety_error = validate_output(sql)
    if not is_safe:
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": safety_error},
        )

    col_valid, col_error, _ = validate_columns(sql)
    if not col_valid:
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": col_error},
        )

    # Validate JOIN pairs against relationship metadata
    try:
        join_valid, join_msg = validate_sql_joins(sql)
        if not join_valid:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": f"JOIN_VALIDATION_ERROR: {join_msg}"},
            )
    except Exception:
        pass  # Fallback: skip join validation if relationship_store unavailable

    result = execute_sql(sql)


    # Determine if SQL was edited vs direct
    is_edited = False
    if request.original_sql:
        norm_original = re.sub(r"\s+", " ", request.original_sql.strip().lower())
        norm_current = re.sub(r"\s+", " ", sql.lower())
        is_edited = norm_original != norm_current

    # Detect table names from SQL
    table_names = re.findall(r"FROM\s+([a-zA-Z0-9_]+)", sql, re.IGNORECASE)
    table_names += re.findall(r"JOIN\s+([a-zA-Z0-9_]+)", sql, re.IGNORECASE)
    table_names = list(dict.fromkeys(table_names))  # dedupe, preserve order

    _src = _build_direct_sql_source(is_edited, request.original_source, request.original_sql, sql, table_names)

    return {
        "success": result["success"],
        "sql": sql,
        "columns": result["columns"],
        "rows": result["rows"],
        "row_count": result["row_count"],
        "error": result["error"],
        "source": _src["source"],
        "source_label": _src["source_label"],
        "source_detail": _src["source_detail"],
    }


@app.get("/db-tables")
async def get_db_tables(user: dict = Depends(require_current_user)):
    """Return list of tables in the SQLite database."""
    tables = list_tables()
    table_info = []
    for t in tables:
        count = get_table_row_count(t)
        table_info.append({"name": t, "row_count": count})
    return {"success": True, "tables": table_info}


# ---------------------------------------------------------------------------
# Source metadata builder
# ---------------------------------------------------------------------------

def _build_memory_source(sql: str, score: float, template: dict | None, table_name: str | None) -> dict:
    """Build source metadata for a memory/template match."""
    label = "Memory"
    detail = {
        "type": "memory",
        "provider": None,
        "model": None,
        "template_id": template.get("id") if template else None,
        "template_description": template.get("description") if template else None,
        "matched_pattern": template.get("_matched_pattern") or template.get("question_patterns", [None])[0] if template else None,
        "match_score": score,
        "table_name": table_name,
        "sql_from_template": True,
        "reason": f"Template matched with score {score}",
    }
    return {"source": "memory", "source_label": label, "source_detail": detail}


def _validate_template_sql_for_rag(sql: str) -> tuple[bool, str | None]:
    """Validate a taught SQL template before direct use or prompt retrieval."""
    try:
        out_ok, out_msg = validate_output(sql)
        if not out_ok:
            return False, out_msg
        col_ok, col_msg, _ = validate_columns(sql)
        if not col_ok:
            return False, col_msg
        return True, None
    except Exception as exc:
        return False, str(exc)


def _get_safe_template_rag_matches(
    question: str,
    table_name: str | None,
    top_k: int = 3,
    min_score: float = 58,
) -> list[dict]:
    """Return top taught question matches whose SQL passes current validators."""
    matches = retrieve_template_matches(
        question,
        table_name=table_name,
        top_k=top_k * 3,
        min_score=min_score,
    )
    safe_matches: list[dict] = []
    for match in matches:
        ok, err = _validate_template_sql_for_rag(match.get("sql") or "")
        if not ok:
            logger.warning(
                "[RAG_TEMPLATE_SKIP] template_id=%s score=%s reason=%s",
                match.get("template_id"),
                match.get("score"),
                err,
            )
            continue
        safe_matches.append(match)
        if len(safe_matches) >= top_k:
            break
    return safe_matches


def _build_template_rag_prompt_section(matches: list[dict]) -> str:
    """Build compact prompt context from taught question/SQL examples (fuzzy-based, legacy)."""
    if not matches:
        return ""

    lines = [
        "=== RAG: CAU HOI DA DAY GAN NHAT ===",
        "Day la cac cau hoi/SQL da duoc day va validate. Dung nhu vi du uu tien cao, nhung van phai dieu chinh filter/table/limit cho cau hoi hien tai.",
    ]
    for idx, match in enumerate(matches, start=1):
        lines.extend([
            f"[{idx}] score={match.get('score')} template_id={match.get('template_id')}",
            f"pattern: {match.get('matched_pattern')}",
            f"description: {match.get('description')}",
            "sql:",
            (match.get("sql") or "").strip(),
        ])
    return "\n".join(lines)


def _build_embedding_rag_prompt_section(candidates: list[RAGCandidate]) -> str:
    """Build prompt context from embedding-based RAGCandidate list.

    This provides the LLM with the top candidates retrieved via embedding similarity,
    so the LLM can use semantic understanding (not just fuzzy string matching)
    when adapting the SQL.
    """
    if not candidates:
        return ""

    lines = [
        "=== RAG CONTEXT: TOP CANDIDATES (Hybrid Retrieval: Cross-encoder + BM25 + Bi-encoder) ===",
        "Day la cac cau hoi da day, duoc tra cuu bang hybrid retrieval. "
        "Su dung chung nhu vi du uu tien cao nhung phai dieu chinh WHERE/LIMIT cho cau hoi hien tai.",
    ]
    for idx, cand in enumerate(candidates, start=1):
        lines.extend([
            f"[{idx}] hybrid={cand.hybrid_score:.3f} cross_enc={cand.cross_encoder_score:.3f} bm25={cand.bm25_score:.3f} bi_enc={cand.bi_encoder_score:.3f}",
            f"Câu hỏi: {cand.question}",
            f"SQL: {cand.sql}",
        ])
    return "\n".join(lines)


def _build_llm_source(
    provider: str, model: str | None, table_name: str | None,
    reason: str, success: bool,
) -> dict:
    """Build source metadata for LLM-generated SQL."""
    label_map = {
        "openai": "LLM: OpenAI",
    }
    if not success:
        label = label_map.get(provider, f"LLM: {provider}") + " (failed)"
    else:
        label = label_map.get(provider, f"LLM: {provider}")

    detail = {
        "type": "llm",
        "provider": provider,
        "model": model,
        "prompt_type": "single_table_schema_prompt" if table_name else "multi_table_schema_prompt",
        "table_name": table_name,
        "reason": reason,
    }
    return {"source": "llm", "source_label": label, "source_detail": detail}


def _build_direct_sql_source(is_edited: bool, original_source: dict | None, original_sql: str | None, sql: str, table_names: list[str]) -> dict:
    """Build source metadata for direct/edited SQL execution."""
    if is_edited:
        source = "edited_sql"
        label = "User Edited SQL"
        reason = "SQL was edited by user before execution"
    elif original_source:
        src = original_source.get("source", "")
        if src in ("llm",):
            source = src
            label = original_source.get("source_label", src)
            reason = "Generated SQL executed without modification"
        else:
            source = "direct_sql"
            label = "User SQL"
            reason = "SQL executed from unknown source"
    else:
        source = "direct_sql"
        label = "User SQL"
        reason = "Direct SQL execution by user"

    detail = {
        "type": source,
        "edited": is_edited,
        "original_source": original_source,
        "original_sql": original_sql,
        "table_names": table_names,
        "reason": reason,
    }
    return {"source": source, "source_label": label, "source_detail": detail}


def _auto_save_to_templates(question: str, sql: str, table_name: str | None = None) -> None:
    """Auto-save a successful query to templates for future fast lookup."""
    from app.text_normalizer import normalize_text

    normalized_q = normalize_text(question)
    templates = load_templates()

    for t in templates:
        if t.get("sql", "").strip().lower() == sql.strip().lower():
            patterns = t.get("question_patterns", [])
            if normalized_q not in patterns:
                patterns.append(question)
                t["question_patterns"] = patterns
                t["updated_at"] = datetime.now(timezone.utc).isoformat()
                t["usage_count"] = t.get("usage_count", 0) + 1
                save_templates(templates)
                logger.info(f"Added pattern to existing template: {t['description']}")
            return

    description = question.strip()
    if description and description[0].islower():
        description = description[0].upper() + description[1:]
    description = description[:100]

    patterns = [question, question.lower(), " ".join(question.split())]
    add_template(
        description=description,
        question_patterns=patterns[:5],
        sql=sql,
        table_name=table_name,
    )
    logger.info(f"Auto-saved new template: {description}")


def save_templates(templates: list) -> None:
    """Save templates list (imported from query_memory)."""
    from app.query_memory import save_templates as _save_templates
    _save_templates(templates)


# --- Debug Endpoints ---
@app.get("/debug/health")
async def debug_health():
    return {"success": True, "status": "ok"}

class DebugTestQuestionRequest(BaseModel):
    question: str
    table_name: str | None = None

@app.post("/debug/test-question")
async def debug_test_question(request: DebugTestQuestionRequest):
    try:
        question = request.question.strip()
        table_name = request.table_name

        from app.prompt_builder import validate_input
        from app.entity_value_resolver import resolve_entity_values

        is_valid, validation_error = validate_input(question)
        if not is_valid:
            return {"success": False, "stage": "validate", "error": validation_error}

        schema_for_resolution = None
        if table_name:
            from app.db_engine import get_table_schema
            schema_for_resolution = get_table_schema(table_name)
        
        resolved_filters = resolve_entity_values(question, schema_for_resolution, table_name)
        
        return {
            "success": True,
            "stage": "resolver",
            "resolved_filters": resolved_filters,
            "sql": "",
            "error": None
        }
    except Exception as exc:
        return {
            "success": False,
            "stage": "unknown",
            "error": str(exc)
        }
