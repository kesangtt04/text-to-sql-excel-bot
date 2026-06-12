# -*- coding: utf-8 -*-
"""Build entity_value_index from actual data in SQLite.

This module scans the REAL values in the SQLite database (not just sample_values
from schema analysis) and creates a comprehensive index for entity resolution.

The index is saved to: analysis/<table_name>/entity_value_index.json

Design principles:
- Index is built from ACTUAL DISTINCT VALUES in the database.
- Frequency (count) is computed from real data.
- All text/categorical columns are scanned, not just entity-role columns.
- The index contains both norm and compact forms for flexible matching.
- The index is table-specific and regenerated after each Excel upload.
"""

import json
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any

from app.text_normalizer import normalize_for_search as _normalize_for_search
from app.text_normalizer import compact_for_search as _compact_for_search

logger = logging.getLogger(__name__)

# Internal aliases (existing code uses _normalize and _compact_normalize)
_normalize = _normalize_for_search
_compact_normalize = _compact_for_search


def _get_analysis_dir(table_name: str) -> Path:
    """Get the analysis directory for a table."""
    from app.table_registry import _sanitize_table_name
    base = Path(__file__).parent.parent / "analysis"
    safe = _sanitize_table_name(table_name)
    return base / safe


# ─────────────────────────────────────────────────────────────────────────────
# Core builder
# ─────────────────────────────────────────────────────────────────────────────

def build_entity_value_index(table_name: str) -> dict[str, Any] | None:
    """Build entity_value_index from actual SQLite data for a table.

    Scans ALL text/categorical columns (identified via semantic_roles, field_catalog,
    or direct dtype inspection) and builds a frequency-ranked index of distinct values.

    Also builds entity_pairs: maps entity IDs to their names for lookup support.
    E.g. brand_id=36017 -> brand_name="...", part_id -> part_description, etc.

    Returns the index dict (also saved to disk), or None on failure.
    """
    from app.table_registry import get_table_schema
    from app.db_engine import get_db

    schema = get_table_schema(table_name)
    if not schema:
        logger.error(f"[index_builder] No schema found for table '{table_name}'")
        return None

    # ── Step 1: Identify which columns to scan ─────────────────────────────
    columns_to_scan = _identify_scannable_columns(schema)
    if not columns_to_scan:
        logger.warning(f"[index_builder] No scannable columns found for '{table_name}'")
        return None

    logger.info(f"[index_builder] Scanning {len(columns_to_scan)} columns for '{table_name}'")

    # ── Step 2: Connect to SQLite and scan values ──────────────────────────
    conn = get_db()

    # Check if table exists
    cursor = conn.cursor()
    cursor.execute(f"SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?", (table_name,))
    if cursor.fetchone()[0] == 0:
        logger.error(f"[index_builder] Table '{table_name}' not found in SQLite")
        return None

    # Check if normalized columns exist
    cursor.execute(f"PRAGMA table_info(\"{table_name}\")")
    existing_cols = {row[1] for row in cursor.fetchall()}

    index: dict[str, Any] = {
        "table_name": table_name,
        "columns": {},
        "entity_pairs": {},  # NEW: maps entity roles to their id->name pairs
        "_meta": {
            "total_distinct_values": 0,
            "columns_scanned": len(columns_to_scan),
            "scan_version": "2.0",
        },
    }

    for col_info in columns_to_scan:
        col_name = col_info["name"]
        norm_col = col_info.get("norm_column") or f"{col_name}_norm"
        compact_col = col_info.get("compact_column") or f"{col_name}_compact"
        semantic_role = col_info.get("role", "unknown")
        is_id_col = col_info.get("is_id_column", False)

        # Use norm/compact columns if they exist, otherwise use original
        use_norm = norm_col in existing_cols
        use_compact = compact_col in existing_cols

        if not use_norm:
            logger.debug(f"[index_builder] Norm column '{norm_col}' not found, using original for '{col_name}'")

        # ── Step 3: Query distinct values with frequency ───────────────────
        # IMPORTANT: Always read from the ORIGINAL column and normalize with our
        # comprehensive _normalize function. The _norm columns in SQLite may have been
        # created with a different normalization method. We re-normalize everything
        # to ensure consistent matching.
        try:
            sql = f"""
                SELECT
                    {col_name} AS raw_value,
                    COUNT(*) AS freq
                FROM \"{table_name}\"
                WHERE {col_name} IS NOT NULL
                  AND TRIM({col_name}) != ''
                GROUP BY {col_name}
                ORDER BY freq DESC
                LIMIT 50000
            """
            cursor.execute(sql)
            rows = cursor.fetchall()

        except Exception as e:
            logger.warning(f"[index_builder] Failed to query '{col_name}': {e}")
            continue

        # ── Step 4: Build column index ────────────────────────────────────
        col_index: dict[str, Any] = {
            "semantic_role": semantic_role,
            "original_column": col_name,
            "norm_column": norm_col if use_norm else None,
            "compact_column": compact_col if use_compact else None,
            "is_id_column": is_id_col,
            "values": [],
            "_total_distinct": len(rows),
            "_total_rows_with_value": sum(r[1] for r in rows),
        }

        for raw_val, freq in rows:
            raw_str = str(raw_val) if raw_val is not None else ""
            if not raw_str:
                continue

            # ALWAYS normalize from the original column with our comprehensive _normalize
            norm_str = _normalize(raw_str)
            compact_str = _compact_normalize(raw_str)

            if not norm_str or len(norm_str) < 1:
                continue

            # For short raw values (<=2 chars), skip very common ones unless they are codes/IDs
            # Compute freq_percent FIRST, then use it
            total_rows = col_index.get("_total_rows_with_value", 0)
            freq_percent = round(freq / total_rows * 100, 2) if total_rows > 0 else 0

            if len(raw_str) <= 2 and freq_percent > 50:
                # Check if it's a product code pattern
                if not re.match(r"^[A-Z0-9\-]+$", raw_str.upper()):
                    continue

            # For ID columns, skip frequency-based filtering — index all distinct values
            if is_id_col:
                freq_percent = 100.0  # Mark as high frequency for ID columns

            entry = {
                "raw": raw_str,
                "norm": norm_str,
                "compact": compact_str,
                "freq": freq,
                "freq_percent": freq_percent,
            }
            col_index["values"].append(entry)

        index["columns"][col_name] = col_index
        index["_meta"]["total_distinct_values"] += len(col_index["values"])

        logger.info(
            f"[index_builder] Column '{col_name}' (role={semantic_role}, is_id={is_id_col}): "
            f"{len(col_index['values'])} distinct values indexed"
        )

    # ── Step 5: Build entity_pairs ─────────────────────────────────────────
    index["entity_pairs"] = _build_entity_pairs(schema, conn, table_name, existing_cols)
    for role, pairs in index["entity_pairs"].items():
        logger.info(f"[index_builder] entity_pairs[{role}]: {len(pairs)} pairs indexed")

    # ── Step 6: Save to disk ───────────────────────────────────────────────
    output_dir = _get_analysis_dir(table_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "entity_value_index.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

    logger.info(
        f"[index_builder] Saved entity_value_index for '{table_name}' "
        f"({index['_meta']['total_distinct_values']} total values) to {output_path}"
    )

    return index


def _identify_scannable_columns(schema: dict) -> list[dict]:
    """Identify which columns should be scanned for entity values.

    Priority:
    1. Columns in value_knowledge with entity roles
    2. Columns in field_catalog with semantic_role
    3. Columns in semantic_roles with entity roles (including ID columns)
    4. All text columns as fallback
    5. Integer/ID columns (brand_id, organization_id, part_id, etc.) for lookup

    Returns list of {name, norm_column, compact_column, role, is_id_column} dicts.
    """
    columns: list[dict] = []
    seen: set[str] = set()

    def _add(name: str, norm_col: str | None, compact_col: str | None, role: str, is_id: bool = False) -> None:
        if name in seen or not name:
            return
        seen.add(name)
        columns.append({
            "name": name,
            "norm_column": norm_col,
            "compact_column": compact_col,
            "role": role,
            "is_id_column": is_id,
        })

    # ── Priority 1: value_knowledge ──────────────────────────────────────
    vk = schema.get("value_knowledge", {})
    for col_name, info in vk.items():
        role = info.get("role", "unknown")
        if role in ("brand", "customer", "product", "salesperson",
                   "category", "order", "status", "unknown"):
            _add(col_name, f"{col_name}_norm", f"{col_name}_compact", role)

    # ── Priority 2: field_catalog ────────────────────────────────────────
    fc = schema.get("field_catalog", {})
    for col_name, info in fc.items():
        if col_name in seen:
            continue
        role = info.get("semantic_role", "")
        if role in ("brand", "customer", "product", "salesperson",
                   "category", "order", "status", "entity", "text"):
            _add(col_name, f"{col_name}_norm", f"{col_name}_compact", role)

    # ── Priority 3: semantic_roles (including ID columns) ─────────────────
    sem = schema.get("semantic_roles", {})
    ENTITY_ROLES = {"brand", "customer", "product", "salesperson",
                   "category", "order", "status", "entity"}
    for role_name, rinfo in sem.items():
        if role_name not in ENTITY_ROLES:
            continue
        for key in ("id_columns", "name_columns", "code_columns", "columns"):
            for col in rinfo.get(key, []):
                if col not in seen:
                    is_id = (key == "id_columns")
                    _add(col, f"{col}_norm", f"{col}_compact", role_name, is_id=is_id)

    # ── Priority 4: all text columns from column profiles ────────────────
    for col in schema.get("columns", []):
        cname = col.get("name", "")
        if cname in seen:
            continue
        dtype = str(col.get("inferred_type", "")).lower()
        if "text" in dtype:
            _add(cname, f"{cname}_norm", f"{cname}_compact", "text")

    # ── Priority 5: ID/integer columns for lookup support ───────────────
    # Scan all integer columns that look like entity IDs
    ID_COLUMN_PATTERNS = [
        r"brand_id", r"part_id", r"organization_id", r"org_id",
        r"customer_id", r"cust_id", r"so_sale_id", r"so_sale_id",
        r"category_id", r"cat_id", r"product_id", r"item_id",
        r"order_id", r"invoice_id", r"line_id",
        r"id$",  # Any column ending in "_id"
    ]
    for col in schema.get("columns", []):
        cname = col.get("name", "")
        if cname in seen:
            continue
        dtype = str(col.get("inferred_type", "")).lower()
        # Check if it's an integer-like ID column
        is_id_like = (
            "int" in dtype or "integer" in dtype or "numeric" in dtype
        )
        if not is_id_like:
            continue
        # Check if it matches ID naming patterns
        cname_lower = cname.lower()
        matches_pattern = any(
            re.search(pat, cname_lower) for pat in ID_COLUMN_PATTERNS
        )
        if matches_pattern:
            # Determine the role from the column name
            role = "unknown"
            if re.search(r"brand", cname_lower):
                role = "brand"
            elif re.search(r"(organization|customer|cust|org)", cname_lower):
                role = "customer"
            elif re.search(r"(so_sale|sale|nhan\s*vien)", cname_lower):
                role = "salesperson"
            elif re.search(r"(category|cat)", cname_lower):
                role = "category"
            elif re.search(r"(part|product|item)", cname_lower):
                role = "product"
            elif re.search(r"order|invoice", cname_lower):
                role = "order"
            _add(cname, None, None, role, is_id=True)

    return columns


# ─────────────────────────────────────────────────────────────────────────────
# Loader — load index from disk
# ─────────────────────────────────────────────────────────────────────────────

def load_entity_value_index(table_name: str) -> dict[str, Any] | None:
    """Load entity_value_index from disk."""
    index_path = _get_analysis_dir(table_name) / "entity_value_index.json"
    if not index_path.exists():
        return None
    try:
        with open(index_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"[index_builder] Failed to load index for '{table_name}': {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Rebuild all indexes
# ─────────────────────────────────────────────────────────────────────────────

def rebuild_all_indexes() -> dict[str, bool]:
    """Rebuild entity_value_index for all registered tables."""
    from app.table_registry import get_all_tables

    results = {}
    tables = get_all_tables()

    for table_info in tables:
        tname = table_info.get("table_name")
        if not tname:
            continue
        try:
            idx = build_entity_value_index(tname)
            results[tname] = idx is not None
        except Exception as e:
            logger.error(f"[index_builder] Failed to build index for '{tname}': {e}")
            results[tname] = False

    success = sum(1 for v in results.values() if v)
    logger.info(f"[index_builder] Rebuilt {success}/{len(results)} indexes")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Entity pairs builder — maps entity IDs to their display names
# ─────────────────────────────────────────────────────────────────────────────

def _build_entity_pairs(
    schema: dict,
    conn: sqlite3.Connection,
    table_name: str,
    existing_cols: set[str],
) -> dict[str, list[dict]]:
    """Build entity_pairs: maps entity IDs to their names for lookup support.

    For each entity role (brand, product, customer, salesperson, category),
    this function identifies the ID column and its corresponding name/display columns,
    then builds a list of id->name mappings from actual SQLite data.

    Example:
      entity_pairs["brand"] = [
        {
          "id_column": "brand_id",
          "id_value": "36017",
          "display_columns": {"brand_name": "SATA"},
          "frequency": 150,
        }
      ]
    """
    entity_pairs: dict[str, list[dict]] = {}
    sem = schema.get("semantic_roles", {})

    # Map entity role -> list of (id_col, name_cols) pairs
    ENTITY_CONFIGS = [
        ("brand",        ["brand_id"],                        ["brand_name"]),
        ("product",      ["part_id"],                         ["part_number", "part_description"]),
        ("customer",     ["organization_id", "org_id"],       ["organization_name"]),
        ("salesperson",  ["so_sale_id", "sale_id"],          ["so_sale_name", "sale_name"]),
        ("category",     ["category_id"],                      ["category_name", "leaf_category_name"]),
        ("order",        ["order_id"],                        ["order_id"]),
    ]

    cursor = conn.cursor()

    for entity_role, id_candidates, name_candidates in ENTITY_CONFIGS:
        # Find actual ID column that exists (case-insensitive match)
        id_col = None
        existing_lower = {c.lower(): c for c in existing_cols}
        for cand in id_candidates:
            cand_lower = cand.lower()
            if cand_lower in existing_lower:
                id_col = existing_lower[cand_lower]  # Use actual case from DB
                break

        # Find actual name columns that exist (case-insensitive match)
        name_cols = [existing_lower[c.lower()] for c in name_candidates if c.lower() in existing_lower]

        if not id_col:
            continue

        # Query distinct (id, name) pairs
        name_col = name_cols[0] if name_cols else id_col

        try:
            # For INTEGER id columns, use the column as-is
            # For TEXT id columns, also index
            cursor.execute(f"PRAGMA table_info(\"{table_name}\")")
            col_types = {row[1]: row[2] for row in cursor.fetchall()}
            id_dtype = col_types.get(id_col, "").upper()

            if name_col == id_col:
                # Order ID — just get distinct IDs
                sql = f"""
                    SELECT {id_col} AS id_val, COUNT(*) AS freq
                    FROM \"{table_name}\"
                    WHERE {id_col} IS NOT NULL
                    GROUP BY {id_col}
                    ORDER BY freq DESC
                    LIMIT 500
                """
            else:
                # Build SELECT with id + name columns
                all_cols = [id_col] + [c for c in name_cols if c != id_col]
                select_parts = [f"MIN({c})" if id_dtype == "INTEGER" else f"MAX({c})" for c in all_cols]
                sql = f"""
                    SELECT {id_col} AS id_val, COUNT(*) AS freq,
                           {', '.join(select_parts)} AS display_name
                    FROM \"{table_name}\"
                    WHERE {id_col} IS NOT NULL
                    GROUP BY {id_col}
                    ORDER BY freq DESC
                    LIMIT 500
                """
            cursor.execute(sql)
            rows = cursor.fetchall()

        except Exception as e:
            logger.warning(f"[index_builder] Failed to build entity_pairs[{entity_role}]: {e}")
            continue

        pairs = []
        for row in rows:
            id_val = str(row[0]) if row[0] is not None else ""
            freq = row[1]
            display_name = str(row[2]) if len(row) > 2 and row[2] is not None else id_val

            if not id_val:
                continue

            pairs.append({
                "id_column": id_col,
                "id_value": id_val,
                "display_columns": {
                    name_col: display_name,
                },
                "frequency": freq,
            })

        if pairs:
            entity_pairs[entity_role] = pairs
            logger.info(
                f"[index_builder] Built entity_pairs[{entity_role}]: "
                f"id_col={id_col}, name_col={name_col}, {len(pairs)} pairs"
            )

    return entity_pairs
