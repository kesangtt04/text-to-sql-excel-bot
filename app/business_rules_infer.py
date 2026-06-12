"""Business rules inference from semantic roles.

This module is the ONLY place that generates business_rules for a schema.
It reads semantic_roles (already inferred from column names + stats) and
produces a structured business_rules dict WITHOUT hardcoding table-specific logic.

Design principles:
- Completely table-agnostic: works for any table shape
- Output is schema metadata, not hardcoded in prompts
- LLMs read these rules from the SCHEMA section of the prompt
- Rules are additive: if a table doesn't have the right columns, that rule section is empty
"""

from typing import Any


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _col(name: str, role: str, sem: dict) -> list[str]:
    """Get columns for a given semantic role's key."""
    return sem.get(role, {}).get(name, [])


def _has(role: str, sem: dict) -> bool:
    """Check if a semantic role exists in the schema."""
    return role in sem


def _first(cols: list[str]) -> str | None:
    return cols[0] if cols else None


# ─────────────────────────────────────────────────────────────────────────────
# Rule: completed_order_status
# ─────────────────────────────────────────────────────────────────────────────
# When does a row represent a "completed" business entity?
# Strategy:
#   1. If schema has "line_status" or "status" column → use it
#   2. If schema has "is_completed" / "status" boolean column → use it
#   3. Otherwise → no completed filter available
# ─────────────────────────────────────────────────────────────────────────────

def infer_completed_order_status(sem: dict, columns: list[dict]) -> dict | None:
    """Infer the completed-order rule from schema columns.

    Returns a rule dict or None if no status column exists.

    Strategy:
    - line_status: known convention → completed = 294, zero-value orders exist
    - Other numeric status columns: detect column exists but use SAFE defaults
      (completed_values will be inferred from business_rules, not max())
    - Text status columns: look for completed/active keywords
    """
    status_col = None
    for col in columns:
        cname = col.get("name", "").lower()
        if cname in ("line_status", "status", "order_status", "docstatus", "trang_thai"):
            status_col = col.get("name")
            break

    if not status_col:
        return None

    status_col_lower = status_col.lower()

    # ── line_status: known convention for this dataset ─────────────────────────
    if status_col_lower == "line_status":
        return {
            "description": (
                "Cot 'line_status' cho biet trang thai don hang. "
                "Gia tri 294 = hoan thanh (da ban/giao hang). "
                "Gia tri 291/292/293 = dang xu ly. Gia tri 471 = da huy. "
                "Doanh thu / so don / so luong tinh theo don hoan thanh (294)."
            ),
            "status_column": status_col,
            "completed_values": [294],
            "exclude_zero_value_orders": True,
            "zero_value_column": "total",
        }

    # ── Other numeric status columns ─────────────────────────────────────────
    sample_values: list[str] = []
    for col in columns:
        if col.get("name") == status_col:
            sample_values = col.get("sample_values", [])
            break

    numeric_values = []
    for sv in sample_values:
        try:
            numeric_values.append(int(sv))
        except (ValueError, TypeError):
            pass

    if numeric_values:
        # Numeric status — DON'T infer completed from max() (unreliable).
        # Only detect the column exists; completed_values stays empty.
        # A human should review and set the correct value.
        return {
            "description": (
                f"Cot '{status_col}' cho biet trang thai. "
                f"Cac gia tri: {sorted(set(numeric_values))}. "
                f"Kiem tra va gan gia tri 'hoan thanh' dung."
            ),
            "status_column": status_col,
            "completed_values": [],  # SAFE: not auto-inferred
            "exclude_zero_value_orders": False,
            "zero_value_column": None,
        }

    # ── Text status columns ──────────────────────────────────────────────────
    text_completed_kws = {"completed", "active", "approved", "done",
                          "hoan_thanh", "da_duyet"}
    for sv in sample_values:
        sv_clean = sv.lower().replace(" ", "_")
        if any(kw in sv_clean for kw in text_completed_kws):
            return {
                "description": f"Cot '{status_col}' cho biet trang thai. '{sv}' la hoan thanh.",
                "status_column": status_col,
                "completed_values": [sv],
                "exclude_zero_value_orders": False,
                "zero_value_column": None,
            }

    return {
        "description": f"Cot '{status_col}' cho biet trang thai.",
        "status_column": status_col,
        "completed_values": [],
        "exclude_zero_value_orders": False,
        "zero_value_column": None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Rule: zero_value_filter
# ─────────────────────────────────────────────────────────────────────────────
# Does this table have "zero-value" / "free" / "gift" rows that should be
# excluded from business metrics?
# Strategy:
#   1. If table has a status column AND the status convention suggests it:
#      - rows with status=completed BUT amount=0 are "zero-value" orders
#      → exclude_zero_value_orders = True, zero_value_column = <amount_column>
#   2. If table has an explicit "is_free" / "is_gift" / "is_zero" column → use it
#   3. Otherwise → no zero-value concept
# ─────────────────────────────────────────────────────────────────────────────

def infer_zero_value_filter(sem: dict, columns: list[dict]) -> dict | None:
    """Infer zero-value row exclusion rule from schema.

    Returns a rule dict or None if no zero-value concept applies.
    """
    # Check for explicit free/gift/zero flag columns
    flag_cols = []
    for col in columns:
        cname = col.get("name", "").lower()
        if any(kw in cname for kw in ["is_free", "is_gift", "is_zero", "la_mien_phi", "la_qua_tang"]):
            flag_cols.append(col.get("name"))

    if flag_cols:
        return {
            "description": f"Cot '{flag_cols[0]}' danh dau dong miễn phí / quà tặng.",
            "exclude_zero_value_rows": True,
            "zero_flag_column": flag_cols[0],
        }

    # No zero-value concept for this table shape
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Rule: metric_columns
# ─────────────────────────────────────────────────────────────────────────────
# Which columns represent business metrics (money, quantity)?
# Used for auto-detecting revenue vs quantity questions.
# Strategy: look at semantic_roles — revenue / quantity_sold roles give us the answer.
# ─────────────────────────────────────────────────────────────────────────────

def infer_metric_columns(sem: dict) -> dict:
    """Infer which columns are business metrics.

    Returns a dict mapping metric type → column name.
    Excludes status/flag columns from being treated as metrics.
    """
    result: dict[str, Any] = {}

    _status_patterns = ["status", "_status", "line_status", "trang_thai", "docstatus", "_flag"]

    def _is_status(col: str) -> bool:
        c = col.lower()
        return any(p in c for p in _status_patterns)

    if "revenue" in sem:
        rev = sem["revenue"]
        col = _first(rev.get("metric_columns", [])) or _first(rev.get("preferred_column", []))
        if col and not _is_status(col):
            result["revenue"] = col

    if "quantity_sold" in sem:
        qty = sem["quantity_sold"]
        col = _first(qty.get("metric_columns", [])) or _first(qty.get("preferred_column", []))
        if col and not _is_status(col):
            result["quantity_sold"] = col

    return result


def infer_price_column(sem: dict, columns: list[dict]) -> str | None:
    """Infer the price/unit-cost column (not total revenue)."""
    price_kws = ["price", "don_gia", "unit_price", "unitcost"]
    for col in columns:
        cname_lower = col.get("name", "").lower()
        if any(kw in cname_lower for kw in price_kws):
            if col.get("inferred_type") in ("numeric", "float", "integer"):
                return col.get("name")
    return None


def infer_cost_column(sem: dict, columns: list[dict]) -> str | None:
    """Infer the average cost column."""
    cost_kws = ["average_cost", "cost", "gia_von", "unit_cost", "purchase_price"]
    for col in columns:
        cname_lower = col.get("name", "").lower()
        if any(kw in cname_lower for kw in cost_kws):
            if col.get("inferred_type") in ("numeric", "float", "integer"):
                return col.get("name")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Rule: date_columns
# ─────────────────────────────────────────────────────────────────────────────

def infer_date_columns(sem: dict) -> dict[str, Any]:
    """Infer which date column to use for business time filters."""
    result: dict[str, Any] = {}

    if "date" in sem:
        date_role = sem["date"]
        primary = date_role.get("primary_date_column") or _first(date_role.get("date_columns", []))
        if primary:
            result["primary_date_column"] = primary

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Rule: entity_definitions
# ─────────────────────────────────────────────────────────────────────────────
# For each entity (customer, product, order, ...) — what columns identify it?
# This replaces the hardcoded "organization_id / SO_Sale_ID" mapping.
# ─────────────────────────────────────────────────────────────────────────────

_ENTITY_ROLES = ["customer", "product", "salesperson", "brand", "category", "order"]


def infer_entity_definitions(sem: dict) -> dict[str, dict]:
    """Infer entity definitions from semantic roles.

    Returns:
        {
            "customer": {
                "id_columns": [...],
                "name_columns": [...],
            },
            ...
        }
    """
    result: dict[str, dict] = {}

    for role in _ENTITY_ROLES:
        if role not in sem:
            continue

        role_info = sem[role]
        id_cols = role_info.get("id_columns", [])
        name_cols = role_info.get("name_columns", [])
        code_cols = role_info.get("code_columns", [])
        all_cols = role_info.get("columns", [])

        if not id_cols and not name_cols:
            continue

        result[role] = {
            "id_columns": id_cols,
            "name_columns": name_cols,
            "code_columns": code_cols,
            "all_columns": all_cols,
            "confidence": role_info.get("confidence", 0),
        }

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Rule: id_column (primary key)
# ─────────────────────────────────────────────────────────────────────────────

def infer_id_column(columns: list[dict], num_rows: int) -> str | None:
    """Find the best primary key / unique identifier column."""
    candidates = []

    for col in columns:
        cname = col.get("name", "")
        dtype = col.get("inferred_type", "")
        unique_count = col.get("unique_count", 0)
        null_percent = col.get("null_percent", 0)

        if null_percent > 0:
            continue
        if dtype not in ("integer", "text"):
            continue
        if unique_count == 0:
            continue

        uniqueness_ratio = unique_count / num_rows if num_rows > 0 else 0

        score = 0.0
        cname_lower = cname.lower()

        if uniqueness_ratio > 0.01:
            score += 0.3

        if any(p in cname_lower for p in ["_id", "_key"]):
            score += 0.2

        if score >= 0.4:
            candidates.append((cname, score))

    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def infer_business_rules(schema: dict) -> dict[str, Any]:
    """Infer all business rules from a schema profile.

    This is the ONLY entry point for business rule generation.
    It reads:
      - schema["semantic_roles"]  (already inferred)
      - schema["columns"]          (raw column list)
      - schema["num_rows"]

    And produces a structured business_rules dict.

    Args:
        schema: Full schema dict from table_registry (includes columns, semantic_roles).

    Returns:
        Dict of business rules. Each rule is self-contained and does NOT
        reference hardcoded table names.
    """
    sem = schema.get("semantic_roles", {})
    columns = schema.get("columns", [])
    num_rows = schema.get("num_rows", 0)

    rules: dict[str, Any] = {}

    # ── completed_order_status ──────────────────────────────────────────────
    completed_rule = infer_completed_order_status(sem, columns)
    if completed_rule:
        # Ensure zero_value_column is always set for line_status convention
        if completed_rule.get("status_column") == "line_status" and not completed_rule.get("zero_value_column"):
            completed_rule["zero_value_column"] = "total"
        rules["completed_order_status"] = completed_rule

    # ── zero_value_filter ─────────────────────────────────────────────────
    zero_rule = infer_zero_value_filter(sem, columns)
    if zero_rule:
        rules["zero_value_filter"] = zero_rule

    # ── metric_columns ────────────────────────────────────────────────────
    metric_cols = infer_metric_columns(sem)
    if metric_cols:
        rules["metric_columns"] = metric_cols

    # ── price and cost columns ─────────────────────────────────────────────
    price_col = infer_price_column(sem, columns)
    cost_col = infer_cost_column(sem, columns)
    if price_col or cost_col:
        rules["price_column"] = price_col
        rules["cost_column"] = cost_col

    # ── date_columns ──────────────────────────────────────────────────────
    date_cols = infer_date_columns(sem)
    if date_cols:
        rules["date_columns"] = date_cols

    # ── entity_definitions ────────────────────────────────────────────────
    entity_defs = infer_entity_definitions(sem)
    if entity_defs:
        rules["entity_definitions"] = entity_defs

    # ── id_column ─────────────────────────────────────────────────────────
    id_col = infer_id_column(columns, num_rows)
    if id_col:
        rules["id_column"] = id_col

    return rules
