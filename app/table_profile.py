"""Cached table profile helpers.

The profile is derived from an already-built schema profile during
upload/analyze/rebuild. It is intentionally cheap to read at /ask time and does
not inspect the source Excel file or scan the SQLite table.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.table_registry import _sanitize_table_name


BASE_DIR = Path(__file__).parent.parent
ANALYSIS_DIR = BASE_DIR / "analysis"


ROLE_ALIASES = {
    "order": "order_id",
    "date": "date",
    "customer": "customer",
    "product": "product",
    "brand": "brand",
    "category": "category",
    "revenue": "revenue",
    "quantity_sold": "quantity",
    "quantity": "quantity",
    "salesperson": "salesperson",
    "status": "status",
}


def _analysis_dir(table_name: str) -> Path:
    return ANALYSIS_DIR / _sanitize_table_name(table_name)


def table_profile_path(table_name: str) -> Path:
    return _analysis_dir(table_name) / "table_profile.json"


def _first(values: list | str | None) -> str | None:
    if isinstance(values, str):
        return values
    if isinstance(values, list) and values:
        return values[0]
    return None


def _data_type(inferred_type: str | None) -> str:
    t = (inferred_type or "").lower()
    if t in ("integer", "numeric", "float", "double", "decimal"):
        return "number"
    if t in ("timestamp", "datetime", "date"):
        return "date"
    if t in ("boolean", "bool"):
        return "boolean"
    if t in ("text", "varchar", "string", "object"):
        return "text"
    return "unknown"


def _role_for_column_name(col_name: str, current_role: str | None) -> str:
    c = (col_name or "").lower()
    if c in ("line_status", "status", "order_status", "trang_thai"):
        return "status"
    if c in ("order_id", "order_number", "order_no") or "order_id" in c:
        return "order_id"
    if c in ("order_date", "sale_date", "sales_date", "transaction_date"):
        return "date"
    if "part_number" in c or "product_code" in c or "sku" in c:
        return "product_code"
    if "quantity" in c or c == "qty":
        return "quantity"
    if c in ("total", "revenue", "amount") or "doanh_thu" in c:
        return "revenue"
    if current_role:
        return ROLE_ALIASES.get(current_role, current_role)
    return "unknown"


def _is_dimension(role: str, data_type: str, unique_count: int, num_rows: int) -> bool:
    if role in {
        "order_id", "date", "customer", "product", "brand", "category",
        "status", "salesperson", "product_code",
    }:
        return True
    if data_type == "text":
        if num_rows <= 0:
            return True
        return unique_count <= max(1000, int(num_rows * 0.5))
    return False


def _is_metric(role: str, data_type: str) -> bool:
    return role in {"revenue", "quantity"} or (
        data_type == "number" and role not in {"order_id", "status"}
    )


def _search_priority(role: str, data_type: str) -> int:
    if role in {"product", "brand", "category", "customer"}:
        return 100
    if role in {"product_code", "salesperson"}:
        return 90
    if role in {"order_id", "status"}:
        return 80
    if role == "date":
        return 60
    if data_type == "text":
        return 50
    return 0


def _role_confidence(schema: dict, role: str) -> float:
    sem = schema.get("semantic_roles", {})
    reverse = {v: k for k, v in ROLE_ALIASES.items()}
    raw_role = reverse.get(role, role)
    info = sem.get(raw_role) or sem.get(role) or {}
    try:
        return float(info.get("confidence", 0.0))
    except Exception:
        return 0.0


def _role_columns(schema: dict, role: str) -> list[str]:
    sem = schema.get("semantic_roles", {})
    info = sem.get(role, {})
    cols: list[str] = []
    for key in ("id_columns", "name_columns", "code_columns", "metric_columns", "date_columns", "columns"):
        for col in info.get(key, []) or []:
            if col not in cols:
                cols.append(col)
    return cols


def _first_matching(columns: list[dict], names: set[str], contains: str | None = None) -> str | None:
    for col in columns:
        name = col.get("name") or col.get("column_name")
        low = (name or "").lower()
        if low in names or (contains and contains in low):
            return name
    return None


def enrich_schema_columns(schema: dict) -> dict:
    """Add requirement-friendly aliases to schema column profiles."""
    role_by_col: dict[str, str] = {}
    for role, info in (schema.get("semantic_roles") or {}).items():
        for col in _role_columns({"semantic_roles": {role: info}}, role):
            role_by_col.setdefault(col, role)

    num_rows = int(schema.get("num_rows") or schema.get("row_count") or 0)
    for col in schema.get("columns", []) or []:
        name = col.get("name") or col.get("column_name") or ""
        raw_role = role_by_col.get(name) or col.get("semantic_role")
        role = _role_for_column_name(name, raw_role)
        dtype = _data_type(col.get("inferred_type") or col.get("type") or col.get("data_type"))
        unique_count = int(col.get("unique_count") or 0)

        col["column_name"] = name
        col["clean_name"] = name
        col["data_type"] = dtype
        col["semantic_role"] = role
        col.setdefault("description", "")
        col.setdefault("sample_values", [])
        col.setdefault("top_values", [])
        col.setdefault("unique_count", unique_count)
        col.setdefault("null_count", int(col.get("null_count") or 0))
        col.setdefault("null_percent", float(col.get("null_percent") or 0.0))
        col["is_candidate_dimension"] = _is_dimension(role, dtype, unique_count, num_rows)
        col["is_candidate_metric"] = _is_metric(role, dtype)
        col["search_priority"] = _search_priority(role, dtype)
        col["confidence"] = max(float(col.get("confidence") or 0.0), _role_confidence(schema, role))

    return schema


def build_table_profile(schema: dict) -> dict:
    schema = enrich_schema_columns(dict(schema))
    sem = schema.get("semantic_roles", {}) or {}
    biz = schema.get("business_rules", {}) or {}
    columns = schema.get("columns", []) or []

    semantic_roles = {
        "order_id": _first(_role_columns(schema, "order")),
        "date": _first((sem.get("date") or {}).get("date_columns")) or (biz.get("date_columns") or {}).get("primary_date_column"),
        "brand": _first((sem.get("brand") or {}).get("name_columns")) or _first(_role_columns(schema, "brand")),
        "category": _first_matching(columns, {"leaf_category_name"}, "leaf_category") or _first((sem.get("category") or {}).get("name_columns")) or _first(_role_columns(schema, "category")),
        "product": _first((sem.get("product") or {}).get("name_columns")) or _first(_role_columns(schema, "product")),
        "product_code": _first((sem.get("product") or {}).get("code_columns")) or next((c["name"] for c in columns if c.get("semantic_role") == "product_code"), None),
        "quantity": (biz.get("metric_columns") or {}).get("quantity_sold") or _first((sem.get("quantity_sold") or {}).get("metric_columns")),
        "revenue": (biz.get("metric_columns") or {}).get("revenue") or _first((sem.get("revenue") or {}).get("metric_columns")),
        "status": (biz.get("completed_order_status") or {}).get("status_column") or next((c["name"] for c in columns if c.get("semantic_role") == "status"), None),
        "customer": _first((sem.get("customer") or {}).get("name_columns")) or _first(_role_columns(schema, "customer")),
        "salesperson": _first((sem.get("salesperson") or {}).get("name_columns")) or _first(_role_columns(schema, "salesperson")),
    }
    semantic_roles = {k: v for k, v in semantic_roles.items() if v}

    domain = "unknown"
    if semantic_roles.get("order_id") and semantic_roles.get("revenue"):
        domain = "sales"
    elif semantic_roles.get("quantity") and not semantic_roles.get("revenue"):
        domain = "inventory"

    now = datetime.now(timezone.utc).isoformat()
    return {
        "table_name": schema.get("table_name"),
        "row_count": schema.get("num_rows") or schema.get("row_count") or 0,
        "columns": [
            {
                "column_name": c.get("column_name") or c.get("name"),
                "data_type": c.get("data_type"),
                "semantic_role": c.get("semantic_role"),
                "description": c.get("description", ""),
                "search_priority": c.get("search_priority", 0),
                "confidence": c.get("confidence", 0.0),
                "is_candidate_dimension": c.get("is_candidate_dimension", False),
                "is_candidate_metric": c.get("is_candidate_metric", False),
            }
            for c in columns
        ],
        "semantic_roles": semantic_roles,
        "business_domain": domain,
        "default_date_column": semantic_roles.get("date"),
        "default_revenue_column": semantic_roles.get("revenue"),
        "default_quantity_column": semantic_roles.get("quantity"),
        "default_order_id_column": semantic_roles.get("order_id"),
        "default_status_column": semantic_roles.get("status"),
        "known_business_rules": biz,
        "created_at": schema.get("created_at") or now,
        "updated_at": now,
    }


def save_table_profile(table_name: str, schema_or_profile: dict) -> Path:
    profile = (
        schema_or_profile
        if "business_domain" in schema_or_profile and "semantic_roles" in schema_or_profile
        else build_table_profile(schema_or_profile)
    )
    out_dir = _analysis_dir(table_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "table_profile.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)
    return path


def load_table_profile(table_name: str) -> dict | None:
    path = table_profile_path(table_name)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_prompt_section(table_name: str, profile: dict | None = None) -> str:
    profile = profile or load_table_profile(table_name)
    if not profile:
        return ""
    roles = profile.get("semantic_roles", {})
    lines = [
        "\n=== TABLE PROFILE (CACHED ANALYSIS) ===",
        f"table_name: {profile.get('table_name')}",
        f"business_domain: {profile.get('business_domain')}",
        f"row_count: {profile.get('row_count')}",
        "default columns:",
        f"  date: {profile.get('default_date_column')}",
        f"  revenue: {profile.get('default_revenue_column')}",
        f"  quantity: {profile.get('default_quantity_column')}",
        f"  order_id: {profile.get('default_order_id_column')}",
        f"  status: {profile.get('default_status_column')}",
        "semantic roles:",
    ]
    for role, col in roles.items():
        lines.append(f"  {role}: {col}")
    return "\n".join(lines)
