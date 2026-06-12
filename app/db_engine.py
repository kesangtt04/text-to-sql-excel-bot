"""SQLite database engine — loads multiple Excel tables into SQLite and executes SQL."""

import logging
import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from app.sql_transpiler import transpile_sql
from app.table_registry import get_all_tables, get_table_schema
from app.text_normalizer import normalize_for_search, compact_for_search

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "memory" / "data.db"
_db_connection: sqlite3.Connection | None = None


def get_db() -> sqlite3.Connection:
    """Get the SQLite database connection."""
    global _db_connection
    if _db_connection is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        _db_connection = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        _db_connection.row_factory = sqlite3.Row
    return _db_connection


def close_db() -> None:
    """Close the database connection."""
    global _db_connection
    if _db_connection:
        _db_connection.close()
        _db_connection = None


def _get_entity_columns_from_schema(schema: dict) -> list[tuple[str, str, str]]:
    """Extract entity columns from schema that need normalized shadow columns.

    Priority: value_knowledge > field_catalog > semantic_roles.
    Priority 1 and 2 trust the schema metadata — no pattern filtering.
    Priority 3 (semantic_roles) and 4 (fallback) apply pattern filters
    to avoid adding normalized columns to obvious non-entity columns.

    IMPORTANT: value_knowledge with role="unknown" is INCLUDED to fix the bug
    where order_system_type has role="unknown" but is still a text entity column.
    """
    # These patterns exclude ONLY clearly non-entity columns.
    # DO NOT include generic words like "name" or "type" as substrings —
    # they appear in legitimate entity columns (organization_name, order_system_type).
    _NON_ENTITY_SUBSTRINGS = frozenset({
        "_date", "_time", "_at", "_on",
        "ngay_", "thang_", "nam_",
        "_status", "_state",
        "_total", "_amount", "_revenue", "_doanh_thu",
        "_qty", "_quantity", "_soluong",
        "_price", "_gia", "_cost",
        "_id", "_no", "_num",
        "_lat", "_lon", "_lng", "_x", "_y", "_z",
        "_width", "_height", "_length", "_size",
        "_pct", "_percent", "_rate",
        "_weight", "_kg", "_can",
        "pct", "percent", "rate",
    })

    entity_cols: list[tuple[str, str, str]] = []
    seen: set = set()

    def _add(col_name: str, skip_pattern_filter: bool = False) -> None:
        if col_name in seen:
            return
        if not skip_pattern_filter:
            col_lower = col_name.lower()
            # Skip only if clearly a non-entity column (date, status, amount, etc.)
            # Do NOT filter out columns containing "name" or "type" — those are legitimate
            if any(pat in col_lower for pat in _NON_ENTITY_SUBSTRINGS):
                return
        seen.add(col_name)
        entity_cols.append((col_name, f"{col_name}_norm", f"{col_name}_compact"))

    # Priority 1: value_knowledge — trust the schema, no pattern filter
    vk = schema.get("value_knowledge", {})
    for col_name, info in vk.items():
        role = info.get("role", "")
        # Include all roles including "unknown" (e.g., order_system_type)
        if role in ("brand", "customer", "product", "salesperson",
                   "category", "order", "unknown"):
            _add(col_name, skip_pattern_filter=True)

    # Priority 2: field_catalog — trust the schema, no pattern filter
    fc = schema.get("field_catalog", {})
    for col_name, info in fc.items():
        if col_name in seen:
            continue
        role = info.get("semantic_role", "")
        if role in ("brand", "customer", "product", "salesperson",
                   "category", "entity", "text"):
            _add(col_name, skip_pattern_filter=True)

    # Priority 3: semantic_roles — apply pattern filter
    sem = schema.get("semantic_roles", {})
    for role_name, rinfo in sem.items():
        if role_name in ("brand", "customer", "product", "salesperson",
                        "category", "entity", "order"):
            for key in ("id_columns", "name_columns", "code_columns", "columns"):
                for col in rinfo.get(key, []):
                    _add(col)

    # Priority 4: fall back to ALL text columns from columns list
    # (for old schemas that have no entity info at all)
    if not entity_cols:
        for col in schema.get("columns", []):
            cname = col.get("name", "")
            if cname in seen:
                continue
            dtype = str(col.get("type", "")).lower()
            if "text" in dtype or "varchar" in dtype or "char" in dtype:
                _add(cname)

    return entity_cols


def _add_normalized_columns_to_df(
    df: "pd.DataFrame",
    entity_cols: list[tuple[str, str, str]],
) -> None:
    """Add normalized shadow columns to a DataFrame in-place."""
    for orig_col, norm_col, compact_col in entity_cols:
        if orig_col in df.columns:
            df[norm_col] = df[orig_col].apply(
                lambda x: normalize_for_search(str(x)) if pd.notna(x) else ""
            )
            df[compact_col] = df[orig_col].apply(
                lambda x: compact_for_search(str(x)) if pd.notna(x) else ""
            )


def load_excel_to_sqlite(filepath: str, table_name: str = "data") -> bool:
    """Load an Excel file into SQLite with normalized/compact shadow columns.

    For entity columns (brand, customer, product, salesperson, category),
    creates additional <col>_norm and <col>_compact columns for search.

    After loading, always calls ensure_normalized_columns(table_name, force_rebuild=True)
    to guarantee normalized data is correct, regardless of stale shadow columns.

    Normalized columns are created for:
    - Columns identified in value_knowledge (with entity roles)
    - Columns identified in field_catalog
    - Columns identified in semantic_roles
    - All text columns as fallback (for old schemas)
    """
    conn = get_db()
    try:
        # Read file based on extension
        path = Path(filepath)
        ext = path.suffix.lower()
        if ext == ".csv":
            try:
                df = pd.read_csv(filepath, encoding="utf-8")
            except UnicodeDecodeError:
                try:
                    df = pd.read_csv(filepath, encoding="utf-8-sig")
                except UnicodeDecodeError:
                    df = pd.read_csv(filepath, encoding="latin-1")
        else:
            df = pd.read_excel(filepath, engine="openpyxl" if ext == ".xlsx" else "xlrd")

        # Drop existing table
        conn.execute(f"DROP TABLE IF EXISTS \"{table_name}\"")

        # Get entity columns from schema
        entity_cols: list[tuple[str, str, str]] = []
        try:
            schema = get_table_schema(table_name)
            if schema:
                entity_cols = _get_entity_columns_from_schema(schema)
        except Exception as e:
            logger.warning(f"Could not get schema for normalized columns: {e}")

        # Add normalized shadow columns
        if entity_cols:
            _add_normalized_columns_to_df(df, entity_cols)
            for orig_col, norm_col, compact_col in entity_cols:
                if orig_col in df.columns:
                    logger.info(f"  Added normalized columns: {norm_col}, {compact_col}")

        df.to_sql(table_name, conn, if_exists="replace", index=False)
        logger.info(f"Loaded {len(df)} rows into SQLite table '{table_name}'")

        # Create indexes on normalized columns for fast lookups
        for orig_col, norm_col, compact_col in entity_cols:
            try:
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{norm_col} ON \"{table_name}\"({norm_col})")
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{compact_col} ON \"{table_name}\"({compact_col})")
                conn.commit()
                logger.info(f"  Created indexes on {norm_col}, {compact_col}")
            except Exception as e:
                logger.warning(f"  Could not create index: {e}")

        # ── CRITICAL: Always rebuild normalized columns to guarantee correctness ──
        # This overwrites any stale shadow columns (e.g. created with broken normalization)
        ok, err = ensure_normalized_columns(table_name, force_rebuild=True)
        if not ok:
            logger.warning(f"[load_excel_to_sqlite] ensure_normalized_columns failed: {err}")
            return False

        return True
    except Exception as e:
        logger.error(f"Failed to load Excel to SQLite: {e}")
        return False


def get_existing_columns(table_name: str) -> set[str]:
    """Get the set of column names that currently exist in a SQLite table."""
    conn = get_db()
    cursor = conn.cursor()
    try:
        cursor.execute(f"PRAGMA table_info(\"{table_name}\")")
        return {row[1] for row in cursor.fetchall()}
    except Exception:
        return set()


def ensure_normalized_columns(
    table_name: str,
    force_rebuild: bool = True,
) -> tuple[bool, str]:
    """Ensure all *_norm and *_compact columns exist and are populated in SQLite.

    This function ALWAYS rebuilds normalized data when force_rebuild=True,
    regardless of whether columns already exist. This is critical for fixing
    stale shadow columns created with old/broken normalization logic.

    Args:
        table_name: Name of the SQLite table to process.
        force_rebuild: If True (default), always UPDATE all rows with fresh
            normalized values. If False, only CREATE missing columns.

    Returns:
        (True, "") on success
        (False, "ERROR_MESSAGE") on failure
    """
    conn = get_db()

    # Get existing columns
    existing = get_existing_columns(table_name)
    if not existing:
        return False, f"ERROR: TABLE_NOT_FOUND - Table '{table_name}' does not exist"

    # Get entity columns from schema
    entity_cols: list[tuple[str, str, str]] = []
    try:
        schema = get_table_schema(table_name)
        if schema:
            entity_cols = _get_entity_columns_from_schema(schema)
        else:
            return False, f"ERROR: SCHEMA_NOT_FOUND - No schema found for table '{table_name}'"
    except Exception as e:
        return False, f"ERROR: SCHEMA_LOAD_FAILED - Could not load schema: {e}"

    # ── Step 1: Add missing normalized columns ───────────────────────────
    to_create: list[tuple[str, str, str]] = []
    for orig_col, norm_col, compact_col in entity_cols:
        if orig_col not in existing:
            continue  # Original column doesn't exist, skip
        if norm_col not in existing:
            to_create.append((orig_col, norm_col, compact_col))

    if to_create:
        logger.info(f"[ensure_normalized_columns] Adding {len(to_create)} normalized column pairs to '{table_name}'")
        for orig_col, norm_col, compact_col in to_create:
            try:
                conn.execute(f"ALTER TABLE \"{table_name}\" ADD COLUMN {norm_col} TEXT")
                conn.execute(f"ALTER TABLE \"{table_name}\" ADD COLUMN {compact_col} TEXT")
                conn.commit()
                logger.info(f"  Added: {norm_col}, {compact_col}")
            except Exception as e:
                logger.error(f"  Failed to ALTER TABLE ADD {norm_col}: {e}")
                return False, f"ERROR: ALTER_TABLE_FAILED - Could not add column {norm_col}: {e}"
    else:
        logger.info(f"[ensure_normalized_columns] All normalized columns already exist for '{table_name}'")

    # ── Step 2: Rebuild ALL normalized columns (force_rebuild or missing) ─
    cols_to_rebuild: list[tuple[str, str, str]] = []
    if force_rebuild:
        # Rebuild ALL entity columns that exist in the table
        for orig_col, norm_col, compact_col in entity_cols:
            if orig_col in existing:
                cols_to_rebuild.append((orig_col, norm_col, compact_col))
    else:
        # Only rebuild newly created columns
        cols_to_rebuild = to_create

    if not cols_to_rebuild:
        logger.info(f"[ensure_normalized_columns] No columns to rebuild for '{table_name}'")
        return True, ""

    logger.info(f"[ensure_normalized_columns] Rebuilding {len(cols_to_rebuild)} normalized column pairs (force_rebuild={force_rebuild})")

    # Re-fetch existing columns (may have changed after ALTER TABLE)
    existing = get_existing_columns(table_name)

    for orig_col, norm_col, compact_col in cols_to_rebuild:
        if orig_col not in existing:
            logger.warning(f"  Skipping {norm_col}: original column '{orig_col}' not found")
            continue

        norm_col_exists = norm_col in existing
        compact_col_exists = compact_col in existing

        try:
            # Fetch all rows for this column
            cursor = conn.cursor()
            cursor.execute(f"SELECT ROWID, {orig_col} FROM \"{table_name}\"")
            rows = cursor.fetchall()

            updated = 0
            for rowid, val in rows:
                if val is None or (isinstance(val, float) and str(val) == "nan"):
                    norm_val, compact_val = "", ""
                else:
                    s = str(val)
                    norm_val = normalize_for_search(s)
                    compact_val = compact_for_search(s)

                if norm_col_exists:
                    cursor.execute(
                        f"UPDATE \"{table_name}\" SET {norm_col} = ? WHERE ROWID = ?",
                        (norm_val, rowid)
                    )
                if compact_col_exists:
                    cursor.execute(
                        f"UPDATE \"{table_name}\" SET {compact_col} = ? WHERE ROWID = ?",
                        (compact_val, rowid)
                    )
                updated += 1

                if updated % 5000 == 0:
                    conn.commit()  # Commit in batches to avoid long locks

            conn.commit()
            logger.info(f"  Rebuilt {norm_col}, {compact_col} ({updated} rows)")

        except Exception as e:
            logger.error(f"  Failed to rebuild {norm_col}: {e}")
            return False, f"ERROR: REBUILD_FAILED - Could not rebuild {norm_col}: {e}"

    # ── Step 3: Create indexes ─────────────────────────────────────────
    existing = get_existing_columns(table_name)  # Refresh after updates
    for orig_col, norm_col, compact_col in entity_cols:
        if norm_col in existing:
            try:
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{norm_col} ON \"{table_name}\"({norm_col})")
            except Exception as e:
                logger.warning(f"  Could not create index for {norm_col}: {e}")
        if compact_col in existing:
            try:
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{compact_col} ON \"{table_name}\"({compact_col})")
            except Exception as e:
                logger.warning(f"  Could not create index for {compact_col}: {e}")
    conn.commit()

    logger.info(f"[ensure_normalized_columns] Completed for '{table_name}' (force_rebuild={force_rebuild})")
    return True, ""


def load_all_tables_to_sqlite() -> dict[str, bool]:
    """Load all registered Excel tables into SQLite."""
    from app.table_registry import get_table_schema

    results = {}
    tables = get_all_tables()

    for table_info in tables:
        tname = table_info.get("table_name")
        if not tname:
            continue

        schema = get_table_schema(tname)
        if not schema:
            continue

        filename = schema.get("filename")
        if not filename:
            continue

        excel_path = Path(__file__).parent.parent / "data" / filename
        if not excel_path.exists():
            excel_path = Path(__file__).parent.parent / "uploads" / filename

        if not excel_path.exists():
            logger.warning(f"Excel file not found for table '{tname}': {filename}")
            results[tname] = False
            continue

        success = load_excel_to_sqlite(str(excel_path), tname)
        results[tname] = success

    return results


def execute_sql(sql: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute a SQL query and return results.

    Returns dict with keys:
        success: bool
        columns: list[str]
        rows: list[dict]
        row_count: int
        error: str | None
    """
    # Safety: only allow SELECT and WITH (CTE)
    transpiled = transpile_sql(sql)
    stripped = transpiled.strip().upper()
    if not (stripped.startswith("SELECT") or stripped.startswith("WITH")):
        return {
            "success": False,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "error": "ERROR: ONLY_SELECT_ALLOWED",
        }

    sql = transpiled

    import re
    from app.table_registry import get_all_tables
    tables = get_all_tables()
    for t in tables:
        tname = t.get("table_name")
        if tname and re.match(r'^\d', tname):
            # Replace unquoted table names with quoted ones
            sql = re.sub(rf'(?<!["\[])\b{tname}\b(?!["\]])', f'"{tname}"', sql, flags=re.IGNORECASE)

    conn = get_db()
    try:
        cursor = conn.cursor()
        if params:
            cursor.execute(sql, params)
        else:
            cursor.execute(sql)

        if sql.strip().upper().startswith(("SELECT", "WITH")):
            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            return {
                "success": True,
                "columns": columns,
                "rows": [dict(row) for row in rows],
                "row_count": len(rows),
                "error": None,
            }
        else:
            conn.commit()
            return {
                "success": True,
                "columns": [],
                "rows": [],
                "row_count": cursor.rowcount,
                "error": None,
            }
    except Exception as e:
        logger.error(f"SQL execution error: {e}\nSQL: {sql}")
        return {
            "success": False,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "error": str(e),
        }


def list_tables() -> list[str]:
    """Return list of table names in the SQLite database."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    return [row[0] for row in cursor.fetchall()]


def get_table_row_count(table_name: str) -> int:
    """Return row count for a table."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(f"SELECT COUNT(*) FROM \"{table_name}\"")
    return cursor.fetchone()[0]


def drop_table(table_name: str) -> bool:
    """Drop a table from SQLite."""
    conn = get_db()
    try:
        cursor = conn.cursor()
        cursor.execute(f"DROP TABLE IF EXISTS \"{table_name}\"")
        conn.commit()
        logger.info(f"Dropped table '{table_name}' from SQLite")
        return True
    except Exception as e:
        logger.error(f"Failed to drop table '{table_name}': {e}")
        return False


def get_table_info_sqlite(table_name: str) -> dict[str, Any] | None:
    """Get table info from SQLite (column names, types)."""
    conn = get_db()
    cursor = conn.cursor()
    try:
        cursor.execute(f"PRAGMA table_info(\"{table_name}\")")
        columns = cursor.fetchall()
        if not columns:
            return None
        return {
            "name": table_name,
            "columns": [{"name": c[1], "type": c[2], "notnull": c[3], "default": c[4]} for c in columns],
            "row_count": get_table_row_count(table_name),
        }
    except Exception as e:
        logger.error(f"Failed to get table info for '{table_name}': {e}")
        return None
