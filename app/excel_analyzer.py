"""Read Excel file and generate schema profile for any table.

This module produces:
- column profiles (name, type, stats, sample values)
- semantic_roles (table-agnostic role inference)
- field_catalog (role-level metadata per column)
- value_knowledge (searchable index of actual values per entity column)
- business_rules (inferred from semantic roles)
"""

import logging
import os
import unicodedata
from pathlib import Path
import re
from typing import Any

import pandas as pd

from app.table_registry import save_table_schema, save_table_sample_rows
from app.semantic_roles import infer_semantic_roles
from app.business_rules_infer import infer_business_rules
from app.table_profile import enrich_schema_columns, save_table_profile
from app.text_normalizer import normalize_for_search as _normalize_value
from app.text_normalizer import compact_for_search as _compact_normalize_val

logger = logging.getLogger(__name__)

MAX_SAMPLE_ROWS = 20
MAX_SAMPLE_VALUES_PER_COLUMN = 10
MAX_TOP_VALUES = 30  # max distinct values for top_values list

ALLOWED_EXTENSIONS = {".xlsx", ".xls", ".csv"}

_DATE_COLUMN_PATTERNS = [
    "date", "time", "ngay", "thoi_gian", "created", "updated", "timestamp",
]


def infer_dtype(series: pd.Series) -> str:
    """Infer SQL-friendly dtype from a pandas Series."""
    dtype_str = str(series.dtype).lower()

    mapping = {
        "int64": "integer",
        "int32": "integer",
        "int16": "integer",
        "int8": "integer",
        "float64": "numeric",
        "float32": "numeric",
        "float16": "numeric",
        "bool": "boolean",
        "boolean": "boolean",
        "datetime64[ns]": "timestamp",
        "datetime64[ns, tz]": "timestamp",
        "datetime64[us]": "timestamp",
        "datetime64[us, tz]": "timestamp",
    }
    if dtype_str in mapping:
        return mapping[dtype_str]

    if dtype_str == "object":
        non_null = series.dropna()
        if len(non_null) > 0:
            sample = non_null.iloc[:50]
            if _looks_like_date(sample):
                return "timestamp"
        return "text"

    return "text"


def _looks_like_date(series: pd.Series) -> bool:
    """Return True if most values in the series look like date/datetime strings."""
    if len(series) == 0:
        return False
    count = 0
    for val in series:
        s = str(val).strip()
        if re.match(r"^\d{4}[-/]\d{2}[-/]\d{2}(\s+\d{2}:\d{2}:\d{2})?$", s):
            count += 1
    return count >= len(series) * 0.8


def _looks_like_id(series: pd.Series) -> bool:
    """Return True if most values look like IDs."""
    if len(series) == 0:
        return False

    name_lower = series.name.lower() if series.name else ""

    if any(p in name_lower for p in _DATE_COLUMN_PATTERNS):
        return False

    non_null = series.dropna()
    if len(non_null) == 0:
        return False

    if non_null.dtype in ("int64", "int32", "float64"):
        unique_ratio = non_null.nunique() / len(non_null)
        if unique_ratio > 0.8:
            return True

    return False


def _looks_like_foreign_key(col_name: str, series: pd.Series) -> bool:
    """Check if a column might be a foreign key."""
    col_lower = col_name.lower()

    fk_indicators = ["_id", "_key", "id_", "_code"]
    for indicator in fk_indicators:
        if indicator in col_lower:
            return True

    if "id" in col_lower and len(col_lower) < 15:
        return True

    return False


def clean_column_name(col: Any) -> str:
    """Clean a column name to be SQL-safe."""
    name = str(col).strip()
    name = name.replace(" ", "_")
    name = name.replace("\n", "_")
    name = name.replace("\r", "_")
    name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in name)
    name = name.strip("_")
    if not name:
        name = "unnamed_column"
    return name


def _clean_value(val: Any) -> str:
    """Clean a cell value for storage."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    if isinstance(val, (int, float)):
        return str(val)
    return str(val).strip()


def _get_sample_values(series: pd.Series, max_values: int = MAX_SAMPLE_VALUES_PER_COLUMN) -> list[str]:
    """Get sample unique values from a series."""
    non_null = series.dropna()
    unique_vals = non_null.unique()
    sample = unique_vals[:max_values]
    return [_clean_value(v) for v in sample]


def _get_top_values(series: pd.Series, max_values: int = MAX_TOP_VALUES) -> list[str]:
    """Get the most frequent values from a series, with counts."""
    non_null = series.dropna()
    if len(non_null) == 0:
        return []
    # Get value counts, top N
    vc = non_null.value_counts()
    top = vc.head(max_values)
    return [_clean_value(v) for v in top.index.tolist()]


def _describe_column(col_name: str, dtype: str, profile: dict) -> str:
    """Generate a human-readable description for a column based on its name and type."""
    cname_lower = col_name.lower()

    # Date columns
    if dtype == "timestamp" or any(p in cname_lower for p in ["date", "time", "ngay"]):
        if "order_date" in cname_lower or "sale_date" in cname_lower:
            return "Ngay tao hoac giao dich don hang"
        if "created_date" in cname_lower:
            return "Ngay tao record trong he thong"
        if "updated" in cname_lower:
            return "Ngay cap nhat cuoi cung"
        return "Cot ngay/thoi gian"

    # Status columns
    if any(p in cname_lower for p in ["status", "line_status", "trang_thai"]):
        if "line_status" in cname_lower:
            return "Trang thai don hang: 291/292/293=dang xu ly, 294=hoan thanh, 471=da huy"
        return "Trang thai xu ly"

    # Order ID
    if any(p in cname_lower for p in ["order_id", "don_hang", "hoa_don"]):
        return "Ma don hang duy nhat, 1 don co nhieu dong"

    # Organization / customer
    if any(p in cname_lower for p in ["organization", "khach_hang", "customer"]):
        if "_name" in cname_lower or "_ten" in cname_lower:
            return "Ten cong ty/khach hang mua hang"
        return "Ma ID cua khach hang/to chuc"

    # Salesperson
    if any(p in cname_lower for p in ["sale_id", "sale_name", "nhan_vien"]):
        if "_name" in cname_lower:
            return "Ten/Sales cua nhan vien sale"
        return "Ma ID cua nhan vien sale"

    # Product
    if any(p in cname_lower for p in ["part_id", "part_number", "part_description", "san_pham"]):
        if "_description" in cname_lower or "_name" in cname_lower:
            return "Mo ta/ten san pham"
        if "_number" in cname_lower or "_code" in cname_lower:
            return "Ma so/ma vach san pham"
        return "Ma ID san pham"

    # Brand
    if "brand" in cname_lower:
        if "_name" in cname_lower or "_ten" in cname_lower:
            return "Ten thuong hieu/nhan san xuat"
        return "Ma ID thuong hieu"

    # Category
    if any(p in cname_lower for p in ["category", "danh_muc", "phan_loai"]):
        if "leaf" in cname_lower:
            return "Danh muc chi tiet (phan loai cuoi cung)"
        if "level1" in cname_lower or "lvl1" in cname_lower:
            return "Danh muc cap 1"
        if "level" in cname_lower:
            return "Danh muc theo cap"
        return "Danh muc san pham"

    # Numeric - amount/revenue
    if dtype in ("numeric", "float", "integer"):
        if any(p in cname_lower for p in ["total", "tong", "amount", "doanh_thu", "gia_tri"]):
            return "Tong gia tri don hang (tien)"
        if any(p in cname_lower for p in ["price", "gia", "don_gia"]):
            return "Don gia san pham"
        if any(p in cname_lower for p in ["cost", "gia_von", "average_cost"]):
            return "Gia von/chi phi trung binh"
        if any(p in cname_lower for p in ["quantity", "so_luong", "qty"]):
            return "So luong san pham trong don"
        if any(p in cname_lower for p in ["id", "_no"]):
            return "Ma dinh danh"
        return "Cot gia tri so"

    # Generic
    if dtype == "text":
        return f"Cot text: {col_name}"
    return f"Cot {dtype}"


def _detect_possible_keys(profile: dict) -> dict[str, Any]:
    """Detect possible primary key and foreign keys from column analysis."""
    columns = profile.get("columns", [])
    num_rows = profile.get("num_rows", 0)

    possible_keys = {
        "primary_key": None,
        "foreign_keys": [],
    }

    best_pk = None
    best_pk_score = 0

    for col in columns:
        cname = col.get("name", "")
        unique_count = col.get("unique_count", 0)
        null_count = col.get("null_count", 0)
        dtype = col.get("inferred_type", "text")

        if null_count > 0:
            continue

        if dtype not in ("integer", "text"):
            continue

        uniqueness_ratio = unique_count / num_rows if num_rows > 0 else 0

        if uniqueness_ratio > 0.99 and unique_count > 1:
            score = uniqueness_ratio
            if any(pk in cname.lower() for pk in ["id", "key", "code", "_no"]):
                score += 0.2

            if score > best_pk_score:
                best_pk_score = score
                best_pk = cname

    if best_pk:
        possible_keys["primary_key"] = best_pk

    for col in columns:
        cname = col.get("name", "")
        if _looks_like_foreign_key(cname, pd.Series()):
            other_cols = [c.get("name") for c in columns if c.get("name") != cname]
            possible_keys["foreign_keys"].append({
                "column": cname,
                "likely_references": other_cols,
            })

    return possible_keys


def _detect_date_columns(profile: dict) -> list[dict[str, Any]]:
    """Detect which columns are date columns."""
    columns = profile.get("columns", [])
    date_columns = []

    for col in columns:
        cname = col.get("name", "")
        dtype = col.get("inferred_type", "")

        if dtype == "timestamp":
            date_columns.append({
                "column": cname,
                "type": "timestamp",
                "min": col.get("min"),
                "max": col.get("max"),
            })
        elif dtype == "text":
            if any(p in cname.lower() for p in _DATE_COLUMN_PATTERNS):
                date_columns.append({
                    "column": cname,
                    "type": "potential_date",
                    "min": None,
                    "max": None,
                })

    return date_columns


def analyze_excel(filepath: str, table_name: str = "data") -> dict:
    """Read an Excel file and generate a comprehensive schema profile.

    Args:
        filepath: Path to the Excel file (.xlsx or .xls).
        table_name: SQL table name to assign.

    Returns:
        A dict containing table metadata, column profiles, and sample rows.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}. Use .xlsx, .xls, or .csv")

    # Read file based on extension
    if ext == ".csv":
        try:
            # Try UTF-8 first, then fall back to other encodings
            df = pd.read_csv(filepath, encoding="utf-8")
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(filepath, encoding="utf-8-sig")
            except UnicodeDecodeError:
                df = pd.read_csv(filepath, encoding="latin-1")
    elif ext == ".xlsx":
        df = pd.read_excel(filepath, engine="openpyxl")
    else:  # .xls
        df = pd.read_excel(filepath, engine="xlrd")

    original_columns = df.columns.tolist()
    df.columns = [clean_column_name(c) for c in df.columns]

    num_rows = len(df)
    num_cols = len(df.columns)

    column_profiles = []
    date_columns = []
    date_min = None
    date_max = None

    for orig_col, clean_col in zip(original_columns, df.columns):
        series = df[clean_col]
        dtype = infer_dtype(series)

        sample_vals = _get_sample_values(series)
        top_vals = _get_top_values(series)
        norm_top_vals = [_normalize_value(v) for v in top_vals]

        col_profile = {
            "original_name": str(orig_col),
            "name": clean_col,
            "inferred_type": dtype,
            "null_count": int(series.isna().sum()),
            "null_percent": round(float(series.isna().sum()) / num_rows * 100, 2) if num_rows > 0 else 0,
            "unique_count": int(series.nunique()),
            "sample_values": sample_vals,
            "top_values": top_vals,
            "normalized_top_values": norm_top_vals,
        }

        if dtype in ("integer", "numeric", "float"):
            non_null = pd.to_numeric(series.dropna(), errors="coerce").dropna()
            if len(non_null) > 0:
                col_profile["min"] = float(non_null.min())
                col_profile["max"] = float(non_null.max())
                col_profile["mean"] = float(non_null.mean())

        elif dtype == "timestamp":
            non_null = pd.to_datetime(series.dropna(), errors="coerce").dropna()
            if len(non_null) > 0:
                col_profile["min"] = str(non_null.min())
                col_profile["max"] = str(non_null.max())
                date_columns.append({
                    "column": clean_col,
                    "min": col_profile["min"],
                    "max": col_profile["max"],
                })
                if date_min is None or non_null.min() < pd.to_datetime(date_min):
                    date_min = non_null.min()
                    date_max = non_null.max()

        # ── Add description based on column name ─────────────────────────────────
        desc = _describe_column(clean_col, dtype, col_profile)
        col_profile["description"] = desc

        column_profiles.append(col_profile)

    sample_rows_raw = df.head(MAX_SAMPLE_ROWS)
    sample_rows = []
    for _, row in sample_rows_raw.iterrows():
        cleaned_row = {clean_col: _clean_value(val) for clean_col, val in zip(df.columns, row)}
        sample_rows.append(cleaned_row)

    profile = {
        "table_name": table_name,
        "display_name": table_name.replace("_", " ").title(),
        "filename": path.name,
        "original_filename": path.name,
        "num_rows": num_rows,
        "num_cols": num_cols,
        "columns": column_profiles,
        "sample_rows": sample_rows,
        "original_columns": original_columns,
        "data_date_range": {
            "min": str(date_min)[:10] if date_min else None,
            "max": str(date_max)[:10] if date_max else None,
        },
    }

    keys = _detect_possible_keys(profile)
    profile["possible_keys"] = keys
    profile["date_columns"] = date_columns

    # Infer semantic roles (table-agnostic business role detection)
    semantic_roles = infer_semantic_roles(profile)
    profile["semantic_roles"] = semantic_roles

    # Annotate each column with its semantic role (if detected)
    role_by_col: dict[str, str] = {}
    for role, rinfo in semantic_roles.items():
        for col_list_key in ["id_columns", "name_columns", "code_columns",
                             "metric_columns", "date_columns", "columns"]:
            for col in rinfo.get(col_list_key, []):
                if col not in role_by_col:
                    role_by_col[col] = role
    for col_profile in column_profiles:
        cname = col_profile["name"]
        if cname in role_by_col:
            col_profile["semantic_role"] = role_by_col[cname]

    # Infer business rules from semantic roles (table-agnostic)
    from app.business_rules_infer import infer_business_rules
    business_rules = infer_business_rules(profile)
    profile["business_rules"] = business_rules

    # Build field_catalog
    field_catalog = _build_field_catalog(profile)
    profile["field_catalog"] = field_catalog

    # Build value_knowledge
    value_knowledge = _build_value_knowledge(profile)
    profile["value_knowledge"] = value_knowledge

    # Add cache-friendly aliases and write the cheap /ask table profile.
    profile = enrich_schema_columns(profile)
    save_table_schema(table_name, profile)
    save_table_sample_rows(table_name, sample_rows)
    save_table_profile(table_name, profile)

    logger.info(f"Analyzed Excel '{path.name}': {num_rows} rows, {num_cols} columns, table: {table_name}")

    # ── Build entity_value_index from actual database data ─────────────────
    # Entity value index is built by upload/analyze endpoints after SQLite load.
    # analyze_excel only reads the source file and writes cached analysis files.

    # ── Build schema RAG chunks with embeddings ────────────────────────────────
    try:
        from app.schema_rag_db import build_and_save_chunks
        chunk_counts = build_and_save_chunks(profile)
        logger.info(f"[analyzer] Schema RAG chunks built for '{table_name}': {chunk_counts}")
    except Exception as e:
        logger.warning(f"[analyzer] Failed to build schema RAG chunks for '{table_name}': {e}")

    return profile


def re_analyze_schema(table_name: str) -> dict:
    """Re-analyze an existing table schema to add/update semantic_roles.

    Loads the existing schema from the registry, infers semantic roles,
    infers business rules, and saves the updated schema. Used for migrating
    existing tables that were analyzed before semantic_roles was added.
    """
    from app.table_registry import get_table_schema, save_table_schema
    from app.business_rules_infer import infer_business_rules

    schema = get_table_schema(table_name)
    if not schema:
        raise FileNotFoundError(f"Schema not found for table: {table_name}")

    # Re-infer semantic roles (force=True to override existing)
    semantic_roles = infer_semantic_roles(schema, force=True)
    schema["semantic_roles"] = semantic_roles

    # Re-infer business rules
    business_rules = infer_business_rules(schema)
    schema["business_rules"] = business_rules

    # Re-build field_catalog
    field_catalog = _build_field_catalog(schema)
    schema["field_catalog"] = field_catalog

    # Re-build value_knowledge
    value_knowledge = _build_value_knowledge(schema)
    schema["value_knowledge"] = value_knowledge

    schema = enrich_schema_columns(schema)
    save_table_schema(table_name, schema)
    save_table_profile(table_name, schema)
    logger.info(f"Re-analyzed schema for '{table_name}': semantic_roles + business_rules + field_catalog + value_knowledge updated")

    # ── Rebuild entity_value_index from actual database data ───────────────
    try:
        from app.entity_value_index_builder import build_entity_value_index
        build_entity_value_index(table_name)
    except Exception as e:
        logger.warning(f"[analyzer] Failed to rebuild entity_value_index for '{table_name}': {e}")

    # ── Rebuild schema RAG chunks ───────────────────────────────────────────
    try:
        from app.schema_rag_db import build_and_save_chunks
        chunk_counts = build_and_save_chunks(schema)
        logger.info(f"[analyzer] Schema RAG chunks rebuilt for '{table_name}': {chunk_counts}")
    except Exception as e:
        logger.warning(f"[analyzer] Failed to rebuild schema RAG chunks for '{table_name}': {e}")

    return schema


def migrate_all_schemas() -> dict:
    """Migrate all existing schemas to add semantic_roles and business_rules.

    Returns a dict mapping table_name -> {"roles": [...], "rules": {...}}.
    """
    from app.table_registry import get_all_tables, get_table_schema, save_table_schema
    from app.business_rules_infer import infer_business_rules

    tables = get_all_tables()
    results = {}
    for table_info in tables:
        tname = table_info.get("table_name")
        if not tname:
            continue
        schema = get_table_schema(tname)
        if not schema:
            continue
        if schema.get("semantic_roles") and schema.get("business_rules") and schema.get("field_catalog"):
            schema = enrich_schema_columns(schema)
            save_table_schema(tname, schema)
            save_table_profile(tname, schema)
            results[tname] = {
                "roles": list(schema["semantic_roles"].keys()),
                "rules": list(schema["business_rules"].keys()),
            }
            continue
        semantic_roles = infer_semantic_roles(schema)
        schema["semantic_roles"] = semantic_roles
        business_rules = infer_business_rules(schema)
        schema["business_rules"] = business_rules
        field_catalog = _build_field_catalog(schema)
        schema["field_catalog"] = field_catalog
        value_knowledge = _build_value_knowledge(schema)
        schema["value_knowledge"] = value_knowledge
        schema = enrich_schema_columns(schema)
        save_table_schema(tname, schema)
        save_table_profile(tname, schema)

        # ── Build entity_value_index from actual database data ─────────────
        try:
            from app.entity_value_index_builder import build_entity_value_index
            build_entity_value_index(tname)
        except Exception as e:
            logger.warning(f"[migrate_all] Failed to build index for '{tname}': {e}")

        # ── Build schema RAG chunks ───────────────────────────────────────
        try:
            from app.schema_rag_db import build_and_save_chunks
            build_and_save_chunks(schema)
        except Exception as e:
            logger.warning(f"[migrate_all] Failed to build schema RAG chunks for '{tname}': {e}")

        results[tname] = {
            "roles": list(semantic_roles.keys()),
            "rules": list(business_rules.keys()),
        }
        logger.info(f"Migrated '{tname}': inferred roles = {list(semantic_roles.keys())}")

    return results


def get_column_mapping(filepath: str) -> dict[str, str]:
    """Get a mapping from original column names to cleaned names."""
    path = Path(filepath)
    df = pd.read_excel(filepath, engine="openpyxl" if path.suffix == ".xlsx" else "xlrd")

    mapping = {}
    for orig_col, clean_col in zip(df.columns, [clean_column_name(c) for c in df.columns]):
        mapping[str(orig_col)] = clean_col

    return mapping


# ─────────────────────────────────────────────────────────────────────────────
# Field Catalog — semantic metadata per column
# ─────────────────────────────────────────────────────────────────────────────

def _build_field_catalog(schema: dict) -> dict[str, dict]:
    """Build field_catalog from schema semantic_roles and column profiles.

    field_catalog maps column_name -> {
        column_name, semantic_role, business_meaning, data_type,
        aliases, use_for, do_not_use_for, example_questions, priority, confidence
    }

    This is table-agnostic: works for any table shape by reading from
    semantic_roles and column statistics.
    """
    sem = schema.get("semantic_roles", {})
    columns = schema.get("columns", [])

    # Map columns -> their role
    role_by_col: dict[str, str] = {}
    for role, rinfo in sem.items():
        for key in ["id_columns", "name_columns", "code_columns", "metric_columns", "date_columns", "columns"]:
            for col in rinfo.get(key, []):
                if col not in role_by_col:
                    role_by_col[col] = role

    catalog: dict[str, dict] = {}

    # Role-level metadata
    ROLE_METADATA: dict[str, dict] = {
        "customer": {
            "business_meaning": "Khach hang / Cong ty / Doanh nghiep mua hang",
            "use_for": ["loc theo khach hang", "doanh thu theo khach hang", "top khach hang"],
            "do_not_use_for": ["loc theo sale", "doanh thu theo nhan vien"],
            "aliases": ["khach hang", "customer", "buyer", "cong ty", "doanh nghiep", "organization", "client"],
            "priority": 3,
        },
        "salesperson": {
            "business_meaning": "Nhan vien sale / Sales",
            "use_for": ["loc theo sale", "doanh thu theo sale", "top sale"],
            "do_not_use_for": ["loc theo khach hang"],
            "aliases": ["sale", "nhan vien", "salesperson", "seller", "nv", "sale rep"],
            "priority": 3,
        },
        "product": {
            "business_meaning": "San pham / Mat hang / Vat tu",
            "use_for": ["loc theo san pham", "san pham ban chay", "doanh thu theo san pham"],
            "do_not_use_for": ["loc theo danh muc"],
            "aliases": ["san pham", "product", "item", "mat hang", "hang hoa", "vat tu"],
            "priority": 4,
        },
        "brand": {
            "business_meaning": "Thuong hieu / Nhan san xuat",
            "use_for": ["loc theo thuong hieu", "doanh thu theo brand", "top brand"],
            "do_not_use_for": ["loc theo san pham", "loc theo khach hang"],
            "aliases": ["thuong hieu", "brand", "hang sx", "manufacturer", "nhan hieu"],
            "priority": 3,
        },
        "category": {
            "business_meaning": "Danh muc / Phan loai san pham",
            "use_for": ["loc theo danh muc", "doanh thu theo danh muc", "top danh muc"],
            "do_not_use_for": ["loc theo san pham cu the"],
            "aliases": ["danh muc", "category", "phan loai", "loai", "nhom"],
            "priority": 2,
        },
        "order": {
            "business_meaning": "Ma don hang / Ma giao dich / So chung tu",
            "use_for": ["dem so don", "loc theo don", "chi tiet don hang"],
            "do_not_use_for": ["tinh doanh thu truc tiep"],
            "aliases": ["don hang", "order", "hoa don", "chung tu", "invoice", "transaction"],
            "priority": 5,
        },
        "revenue": {
            "business_meaning": "Doanh thu / Tong tien / Thanh tien",
            "use_for": ["tinh doanh thu", "tong tien", "doanh thu theo thoi gian", "top doanh thu"],
            "do_not_use_for": ["dem so don", "dem so luong"],
            "aliases": ["doanh thu", "revenue", "tong tien", "thanh tien", "gia tri", "total", "amount"],
            "priority": 5,
        },
        "quantity_sold": {
            "business_meaning": "So luong ban ra / So luong san pham",
            "use_for": ["tinh so luong ban", "san pham ban chay", "so luong theo thoi gian"],
            "do_not_use_for": ["tinh doanh thu"],
            "aliases": ["so luong", "quantity", "qty", "so luong ban", "units"],
            "priority": 5,
        },
        "price": {
            "business_meaning": "Don gia / Gia ban",
            "use_for": ["gia trung binh", "gia cao nhat thap nhat", "so sanh gia"],
            "do_not_use_for": ["tinh doanh thu", "dem so don"],
            "aliases": ["don gia", "price", "unit_price", "gia ban"],
            "priority": 4,
        },
        "cost": {
            "business_meaning": "Gia von / Chi phi / Gia nhap",
            "use_for": ["tinh loi nhuan", "gia von trung binh", "so sanh gia von"],
            "do_not_use_for": ["tinh doanh thu"],
            "aliases": ["gia von", "cost", "average_cost", "chi phi", "purchase_price"],
            "priority": 4,
        },
        "date": {
            "business_meaning": "Ngay giao dich / Ngay tao don",
            "use_for": ["loc theo thoi gian", "theo thang", "theo nam", "theo quy", "time series"],
            "do_not_use_for": [],
            "aliases": ["date", "ngay", "order_date", "sale_date", "timestamp", "thoi gian"],
            "priority": 5,
        },
        "status": {
            "business_meaning": "Trang thai don hang / Trang thai xu ly",
            "use_for": ["loc theo trang thai", "chi tinh don hoan thanh", "tinh don da huy"],
            "do_not_use_for": ["tinh doanh thu tong"],
            "aliases": ["status", "trang thai", "line_status", "order_status", "docstatus"],
            "priority": 5,
        },
    }

    for col in columns:
        cname = col.get("name", "")
        role = role_by_col.get(cname, "unknown")
        dtype = col.get("inferred_type", "text")
        desc = col.get("description", "")
        confidence = 0.5

        if role != "unknown":
            confidence = round(sem.get(role, {}).get("confidence", 0.7), 2)

        # Compute aliases from column name patterns
        aliases_from_name = _infer_aliases_from_name(cname)

        if role in ROLE_METADATA:
            meta = ROLE_METADATA[role]
        else:
            meta = {
                "business_meaning": desc or f"Cot {dtype}: {cname}",
                "use_for": [],
                "do_not_use_for": [],
                "aliases": aliases_from_name,
                "priority": 1,
            }

        # Determine if this is business_date vs created_date
        time_context = ""
        if role == "date":
            if any(p in cname.lower() for p in ["order_date", "sale_date", "trans_date", "invoice_date", "business_date"]):
                time_context = "business_date"
            elif any(p in cname.lower() for p in ["created_date", "created_at", "entry_date"]):
                time_context = "created_date"

        catalog[cname] = {
            "column_name": cname,
            "semantic_role": role,
            "business_meaning": meta["business_meaning"],
            "data_type": dtype,
            "aliases": list(set(meta["aliases"] + aliases_from_name)),
            "use_for": meta["use_for"],
            "do_not_use_for": meta["do_not_use_for"],
            "example_questions": _get_example_questions_for_role(role, cname),
            "priority": meta["priority"],
            "confidence": confidence,
            "null_percent": col.get("null_percent", 0),
            "unique_count": col.get("unique_count", 0),
            "is_business_date": time_context == "business_date",
            "is_created_date": time_context == "created_date",
            "is_id_column": "_id" in cname.lower() or cname.lower().endswith("_id"),
            "is_name_column": "_name" in cname.lower() or "_ten" in cname.lower(),
            "is_code_column": "_code" in cname.lower() or "_no" in cname.lower(),
        }

    return catalog


def _infer_aliases_from_name(col_name: str) -> list[str]:
    """Infer common aliases from a column name."""
    aliases = []
    c = col_name.lower()
    # Snake case -> space separated words
    words = c.replace("_", " ").split()
    aliases.extend(words)
    return list(set(w for w in aliases if len(w) > 2))


def _get_example_questions_for_role(role: str, col_name: str) -> list[str]:
    """Get example questions for a semantic role."""
    examples = {
        "customer": ["khach hang nao mua nhieu nhat", "doanh thu theo khach hang", "so don cua khach hang"],
        "salesperson": ["sale nao ban nhieu nhat", "doanh thu theo sale", "top sale thang nay"],
        "product": ["san pham ban chay nhat", "doanh thu theo san pham", "san pham nao co gia cao nhat"],
        "brand": ["brand nao ban nhieu nhat", "doanh thu theo thuong hieu", "top thuong hieu"],
        "category": ["danh muc nao ban chay nhat", "doanh thu theo danh muc", "phan loai theo doanh thu"],
        "revenue": ["tong doanh thu thang nay", "doanh thu theo quy", "doanh thu cao nhat"],
        "quantity_sold": ["tong so luong ban thang nay", "san pham ban nhieu nhat", "so luong theo thang"],
        "price": ["gia trung binh cua san pham", "gia cao nhat thap nhat", "don gia theo brand"],
        "cost": ["gia von trung binh", "loi nhuan tam tinh", "chi phi theo san pham"],
        "date": ["doanh thu theo thang", "so don theo quy", "tong doanh thu nam nay"],
        "status": ["so don hoan thanh", "don da huy", "thong ke theo trang thai"],
        "order": ["so don hang thang nay", "chi tiet don hang", "ma don hang"],
    }
    return examples.get(role, [])


# ─────────────────────────────────────────────────────────────────────────────
# Value Knowledge — searchable index of actual values per entity column
# ─────────────────────────────────────────────────────────────────────────────

_MAX_TOP_VALUES_KNOWLEDGE = 50
_MAX_EXAMPLES_KNOWLEDGE = 100
_MAX_INDEX_KNOWLEDGE = 1000


def _query_top_values_from_db(table_name: str, column: str, limit: int = 50) -> list[str]:
    """Query top values directly from SQLite for a given column."""
    import sqlite3
    # Use same db path logic as db_engine.py
    app_dir = Path(__file__).parent.parent
    db_path = Path(__file__).parent.parent / "memory" / "data.db"
    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute(
            f"SELECT {column}, COUNT(*) as cnt FROM \"{table_name}\" "
            f"WHERE {column} IS NOT NULL AND {column} != '' "
            f"GROUP BY {column} ORDER BY cnt DESC LIMIT ?",
            (limit,)
        )
        rows = cursor.fetchall()
        conn.close()
        return [str(r[0]) for r in rows]
    except Exception:
        return []


def _build_value_knowledge(schema: dict) -> dict[str, dict]:
    """Build value_knowledge from schema column profiles.

    value_knowledge maps column_name -> {
        role, top_values, distinct_examples, searchable_index: [
            {value, normalized_value, compact_value}
        ]
    }

    Limits:
    - top_values: 50
    - distinct_examples: 100
    - searchable_index: 1000 per column

    When top_values is empty (high-cardinality columns), queries SQLite directly.
    """
    sem = schema.get("semantic_roles", {})
    columns = schema.get("columns", [])
    table_name = schema.get("table_name", "")

    # Determine which columns have entity roles (text/low-cardinality)
    role_by_col: dict[str, str] = {}
    ENTITY_ROLES = {"brand", "customer", "product", "product_code", "salesperson",
                    "category", "order", "status", "transaction_type"}
    for role, rinfo in sem.items():
        for key in ["id_columns", "name_columns", "code_columns", "columns"]:
            for col in rinfo.get(key, []):
                if col not in role_by_col:
                    role_by_col[col] = role

    knowledge: dict[str, dict] = {}

    for col in columns:
        cname = col.get("name", "")
        role = role_by_col.get(cname, "")
        dtype = col.get("inferred_type", "text")
        unique_count = col.get("unique_count", 0)
        null_percent = col.get("null_percent", 100)

        # Include text columns and low-cardinality columns with entity roles
        is_entity_col = role in ENTITY_ROLES
        is_text = dtype == "text"
        is_low_card = 0 < unique_count <= 5000

        if not (is_entity_col or (is_text and is_low_card)):
            continue

        top_vals = col.get("top_values", [])[:_MAX_TOP_VALUES_KNOWLEDGE]
        sample_vals = col.get("sample_values", [])[:20]

        # CRITICAL FIX: if top_values is empty but this is an entity column,
        # query the database directly to populate it (fixes high-cardinality product cols)
        if not top_vals and is_entity_col and table_name:
            db_top_vals = _query_top_values_from_db(table_name, cname, _MAX_TOP_VALUES_KNOWLEDGE)
            if db_top_vals:
                top_vals = db_top_vals
                sample_vals = db_top_vals[:20]

        if not top_vals and not sample_vals:
            continue

        # Build searchable index
        search_index = []
        all_vals = list(dict.fromkeys(top_vals + sample_vals))[:_MAX_INDEX_KNOWLEDGE]

        for val in all_vals:
            if not val or len(str(val).strip()) < 1:
                continue
            norm = _normalize_value(str(val))
            compact = _compact_normalize_val(str(val))
            search_index.append({
                "value": val,
                "normalized_value": norm,
                "compact_value": compact,
            })

        # Deduplicate by compact_value to keep best representatives
        seen_compact: set = set()
        deduped_index: list = []
        for entry in search_index:
            cv = entry["compact_value"]
            if cv not in seen_compact:
                seen_compact.add(cv)
                deduped_index.append(entry)

        knowledge[cname] = {
            "role": role or "unknown",
            "top_values": top_vals,
            "distinct_examples": sample_vals,
            "searchable_index": deduped_index,
            "unique_count": unique_count,
            "null_percent": null_percent,
        }

    return knowledge
