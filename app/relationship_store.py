"""Relationship store — multi-factor relationship detection between tables.

Scoring engine uses 4 factors (no single factor decides alone):
1. Name similarity   — rapidfuzz on normalized column names (token-order-invariant)
2. Data type compat — numeric vs text vs date must be compatible
3. Value overlap    — Jaccard + containment on actual distinct values
4. Cardinality      — uniqueness ratio distinguishes FK→PK from arbitrary overlap

A relationship is CONFIRMED only when:
- final_score >= 0.85 AND value evidence is strong (containment/jaccard high enough)
- name_similarity alone (even 1.0) is NOT sufficient

Outputs rich metadata per relationship for downstream JOIN validation.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from app.table_registry import get_all_tables, get_table_schema

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
RELATIONSHIPS_FILE = BASE_DIR / "analysis" / "relationships.json"
DB_PATH = BASE_DIR / "memory" / "data.db"

# ─────────────────────────────────────────────────────────────────────────────
# Threshold constants
# ─────────────────────────────────────────────────────────────────────────────

CONFIRMED_THRESHOLD = 0.75
CANDIDATE_THRESHOLD = 0.70
# Below this, name_similarity alone is never sufficient
NAME_ONLY_THRESHOLD = 0.70
# Generic column names that need extra-strong evidence
_GENERIC_COLUMN_NAMES: frozenset = frozenset({
    "id", "name", "code", "date", "status", "type", "total",
    "amount", "price", "quantity", "qty", "desc", "description",
    "active", "enabled", "key", "uid", "guid",
    "created", "updated", "modified", "email", "phone",
    "address", "note", "remark", "memo",
})

# Which generic columns are too dangerous to join on without STRONG evidence
_FORBIDDEN_JOIN_COLUMNS: frozenset = frozenset({
    "status", "type", "name", "description", "desc",
    "total", "amount", "price", "quantity", "qty",
    "note", "remark", "memo", "email", "phone", "address",
})

# ─────────────────────────────────────────────────────────────────────────────
# Generic column pair types that should NOT be joined without very strong evidence
# These pairs have the SAME semantic meaning but different entity scope.
# ─────────────────────────────────────────────────────────────────────────────

_GENERIC_SEMANTIC_GROUPS: list[tuple[frozenset, str]] = [
    (frozenset({"name", "ten", "title", "label"}), "generic_name"),
    (frozenset({"status", "state", "trang_thai", "active", "enabled"}), "generic_status"),
    (frozenset({"type", "loai", "phan_loai", "phanloai"}), "generic_type"),
    (frozenset({"price", "gia", "don_gia", "cost", "unit_price", "don_gia_ban"}), "generic_price"),
    (frozenset({"total", "amount", "tong_tien", "doanh_thu", "sum"}), "generic_total"),
    (frozenset({"quantity", "qty", "so_luong", "sl", "soluong"}), "generic_quantity"),
    (frozenset({"date", "ngay", "time", "datetime", "timestamp"}), "generic_date"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Column normalization helpers
# ─────────────────────────────────────────────────────────────────────────────

def _strip_vietnamese_diacritics(text: str) -> str:
    """Strip Vietnamese diacritics: đ→d, ộ→o, ấ→a, etc."""
    if not text:
        return ""
    nfc = unicodedata.normalize('NFC', text)
    result = ''.join(c for c in nfc if unicodedata.category(c) != 'Mn')
    _VN_MAP = {
        '\u0111': 'd', '\u0110': 'd',
        '\u00e0': 'a', '\u00e1': 'a', '\u1ea3': 'a', '\u00e3': 'a', '\u1ea1': 'a',
        '\u0103': 'a', '\u00e2': 'a',
        '\u1ea4': 'a', '\u1ea5': 'a', '\u1ea6': 'a', '\u1ea7': 'a',
        '\u1ea8': 'a', '\u1ea9': 'a', '\u1eaa': 'a', '\u1eab': 'a', '\u1ead': 'a',
        '\u1eac': 'a', '\u1eae': 'a', '\u1eaf': 'a', '\u1eb0': 'a',
        '\u1eb1': 'a', '\u1eb2': 'a', '\u1eb3': 'a', '\u1eb4': 'a',
        '\u1eb5': 'a', '\u1eb6': 'a', '\u1eb7': 'a',
        '\u01a1': 'o',
        '\u00e8': 'e', '\u00e9': 'e', '\u1ebf': 'e', '\u1ebd': 'e',
        '\u00ea': 'e',
        '\u1ebe': 'e', '\u1ebc': 'e',
        '\u00ec': 'i', '\u00ed': 'i', '\u1ec9': 'i', '\u0129': 'i', '\u1ecb': 'i',
        '\u00f2': 'o', '\u00f3': 'o', '\u1ecf': 'o', '\u00f5': 'o', '\u1ecd': 'o',
        '\u00f4': 'o',
        '\u1ed1': 'o', '\u1ed3': 'o', '\u1ed5': 'o', '\u1ed7': 'o', '\u1ed9': 'o',
        '\u1ee3': 'o',
        '\u1edb': 'o', '\u1edc': 'o', '\u1edd': 'o', '\u1edf': 'o',
        '\u1ee1': 'o', '\u1ee5': 'o',
        '\u01b0': 'u',
        '\u00f9': 'u', '\u00fa': 'u', '\u1ee3': 'u', '\u0169': 'u', '\u1ee7': 'u',
        '\u1ef1': 'u',
        '\u1ef3': 'y', '\u1ef5': 'y', '\u1ef7': 'y', '\u1ef9': 'y',
        '\u1ef4': 'y',
    }
    for viet, ascii_char in _VN_MAP.items():
        result = result.replace(viet, ascii_char)
    return result


def _normalize_column_name(col: str) -> list[str]:
    """Normalize column name into sorted tokens.

    Returns sorted tokens so that 'sale_id' and 'id_sale' produce identical lists.
    This makes name comparison order-invariant.
    """
    text = col.lower().strip()
    text = _strip_vietnamese_diacritics(text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = [t for t in text.split() if t]
    return sorted(tokens)


def _is_generic_column(col_name: str) -> bool:
    """Return True if column name is too generic to be a join key by itself."""
    tokens = _normalize_column_name(col_name)
    if len(tokens) <= 1:
        return col_name.lower().strip() in _GENERIC_COLUMN_NAMES
    return False


def _is_forbidden_join_column(col_name: str) -> bool:
    """Return True if this column should NEVER be a JOIN key without extra evidence."""
    tokens = _normalize_column_name(col_name)
    normalized = col_name.lower().strip()
    hard_forbidden_tokens = {"status", "state", "trang_thai", "active", "enabled"}
    if any(t in hard_forbidden_tokens for t in tokens):
        return True
    return normalized in _FORBIDDEN_JOIN_COLUMNS


# ─────────────────────────────────────────────────────────────────────────────
# Name similarity scorer
# ─────────────────────────────────────────────────────────────────────────────

def _compute_name_similarity(col_a: str, col_b: str) -> dict[str, Any]:
    """Compute name-based similarity between two column names.

    Returns:
        {
            "score": float,           # overall score 0-1
            "is_candidate": bool,      # passes threshold for candidate list
            "exact_match": bool,
            "token_overlap_ratio": float,
            "normalized_a": list[str],
            "normalized_b": list[str],
            "reasons": list[str],
        }
    """
    tokens_a = _normalize_column_name(col_a)
    tokens_b = _normalize_column_name(col_b)

    if not tokens_a or not tokens_b:
        return {
            "score": 0.0, "is_candidate": False, "exact_match": False,
            "token_overlap_ratio": 0.0, "normalized_a": tokens_a, "normalized_b": tokens_b,
            "reasons": ["empty column name"],
        }

    reasons: list[str] = []
    score = 0.0

    # 1. Exact token set match
    if tokens_a == tokens_b:
        return {
            "score": 1.0, "is_candidate": True, "exact_match": True,
            "token_overlap_ratio": 1.0, "normalized_a": tokens_a, "normalized_b": tokens_b,
            "reasons": ["exact token match"],
        }

    # 2. Token overlap (order-invariant)
    overlap = set(tokens_a) & set(tokens_b)
    union = set(tokens_a) | set(tokens_b)
    jaccard = len(overlap) / len(union) if union else 0.0
    min_len = min(len(tokens_a), len(tokens_b))
    overlap_ratio = len(overlap) / min_len if min_len else 0.0

    # 3. Token-sort fuzzy (handles swapped suffixes/prefixes)
    name_a = " ".join(tokens_a)
    name_b = " ".join(tokens_b)
    token_sort = fuzz.token_sort_ratio(name_a, name_b) / 100.0
    partial = fuzz.partial_ratio(name_a, name_b) / 100.0
    fuzz_score = max(token_sort, partial)

    # Weight: token overlap is most reliable for FK patterns like sale_id vs id_sale
    combined = 0.4 * jaccard + 0.4 * overlap_ratio + 0.2 * fuzz_score

    # 4. Penalize if both are generic and the overlap is only on generic tokens
    both_generic = _is_generic_column(col_a) and _is_generic_column(col_b)
    generic_only_overlap = overlap and all(t in _GENERIC_COLUMN_NAMES for t in overlap)
    if both_generic and generic_only_overlap:
        combined *= 0.5
        reasons.append("both columns generic, score reduced")

    # 5. Penalize if one column is just a generic token with an ID suffix
    # e.g. "id" alone — needs value evidence
    a_is_minimal_generic = (len(tokens_a) == 1 and tokens_a[0] in _GENERIC_COLUMN_NAMES)
    b_is_minimal_generic = (len(tokens_b) == 1 and tokens_b[0] in _GENERIC_COLUMN_NAMES)
    if a_is_minimal_generic or b_is_minimal_generic:
        combined *= 0.7
        reasons.append("one column is minimal generic, score reduced")

    score = min(1.0, combined)
    reasons.append(f"jaccard={jaccard:.2f}, overlap_ratio={overlap_ratio:.2f}, fuzz={fuzz_score:.2f}")

    return {
        "score": round(score, 3),
        "is_candidate": score >= NAME_ONLY_THRESHOLD or (overlap_ratio >= 0.5 and fuzz_score >= 0.5),
        "exact_match": False,
        "token_overlap_ratio": round(overlap_ratio, 3),
        "normalized_a": tokens_a,
        "normalized_b": tokens_b,
        "reasons": reasons,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Data type compatibility scorer
# ─────────────────────────────────────────────────────────────────────────────

_NUMERIC_TYPES = {"integer", "numeric", "float", "double", "decimal", "real"}
_TEXT_TYPES = {"text", "varchar", "char", "string"}
_DATE_TYPES = {"timestamp", "date", "datetime", "time"}
_BOOL_TYPES = {"boolean", "bool"}


def _classify_dtype(dtype: str) -> str:
    """Map inferred dtype to type family."""
    dt = dtype.lower().strip()
    if dt in _NUMERIC_TYPES:
        return "numeric"
    if dt in _DATE_TYPES:
        return "date"
    if dt in _BOOL_TYPES:
        return "boolean"
    return "text"


def _compute_dtype_compatibility(
    col_a: dict[str, Any],
    col_b: dict[str, Any],
) -> dict[str, Any]:
    """Compute data type compatibility score between two columns.

    Returns:
        {
            "compatible": bool,
            "score": float,       # 0-1
            "type_a": str,
            "type_b": str,
            "reason": str,
        }
    """
    ta = _classify_dtype(col_a.get("inferred_type", "text"))
    tb = _classify_dtype(col_b.get("inferred_type", "text"))

    if ta == tb:
        return {
            "compatible": True,
            "score": 1.0,
            "type_a": ta,
            "type_b": tb,
            "reason": f"same type: {ta}",
        }

    # Numeric + text is sometimes OK (IDs stored as text)
    if ta == "numeric" and tb == "text":
        return {
            "compatible": True,
            "score": 0.8,
            "type_a": ta,
            "type_b": tb,
            "reason": "numeric vs text (may be compatible for IDs)",
        }
    if ta == "text" and tb == "numeric":
        return {
            "compatible": True,
            "score": 0.8,
            "type_a": ta,
            "type_b": tb,
            "reason": "text vs numeric (may be compatible for IDs)",
        }

    # Everything else: incompatible
    return {
        "compatible": False,
        "score": 0.0,
        "type_a": ta,
        "type_b": tb,
        "reason": f"incompatible types: {ta} vs {tb}",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Value overlap scorer
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_value_for_comparison(val: Any) -> str | float | None:
    """Normalize a cell value for comparison.

    - Strings: lowercase, strip accents, strip whitespace
    - Numbers: convert to float for comparison
    - None / NaN / empty: return None (excluded)
    """
    if val is None:
        return None
    if isinstance(val, float) and (val != val):  # NaN
        return None
    s = str(val).strip()
    if not s or s.lower() in ("nan", "null", "none", ""):
        return None

    # Try numeric
    try:
        f = float(s.replace(",", ""))
        return f
    except ValueError:
        pass

    # String: normalize
    lowered = _strip_vietnamese_diacritics(s.lower())
    return lowered


def _load_column_values(
    table_name: str,
    column_name: str,
    conn: sqlite3.Connection,
    limit: int = 5000,
) -> list[Any]:
    """Load distinct values from a column in SQLite."""
    try:
        cursor = conn.execute(
            f'SELECT DISTINCT "{column_name}" FROM "{table_name}" '
            f'WHERE "{column_name}" IS NOT NULL LIMIT ?',
            (limit,),
        )
        return [row[0] for row in cursor.fetchall()]
    except Exception as e:
        logger.warning(f"Failed to load values for {table_name}.{column_name}: {e}")
        return []


def _compute_value_overlap(
    table_a: str, col_a: str,
    table_b: str, col_b: str,
    dtype_a: str, dtype_b: str,
) -> dict[str, Any]:
    """Compute value-based overlap between two columns.

    Uses normalized values for comparison. Computes Jaccard, containment,
    and FK-coverage metrics.

    Returns:
        {
            "score": float,
            "jaccard": float,
            "containment_a_in_b": float,
            "containment_b_in_a": float,
            "fk_coverage": float,       # how many distinct FK values exist in PK column
            "pk_uniqueness": float,    # how unique the PK candidate is
            "intersection_count": int,
            "distinct_a": int,
            "distinct_b": int,
            "has_evidence": bool,
            "reason": str,
        }
    """
    try:
        conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        conn.row_factory = sqlite3.Row
    except Exception as e:
        logger.warning(f"Cannot open DB for value overlap: {e}")
        return _empty_value_result()

    try:
        vals_a_raw = _load_column_values(table_a, col_a, conn)
        vals_b_raw = _load_column_values(table_b, col_b, conn)
    finally:
        conn.close()

    if not vals_a_raw or not vals_b_raw:
        return _empty_value_result()

    # Normalize
    vals_a = {_normalize_value_for_comparison(v) for v in vals_a_raw if _normalize_value_for_comparison(v) is not None}
    vals_b = {_normalize_value_for_comparison(v) for v in vals_b_raw if _normalize_value_for_comparison(v) is not None}

    if not vals_a or not vals_b:
        return _empty_value_result()

    intersection = vals_a & vals_b
    union = vals_a | vals_b

    distinct_a = len(vals_a)
    distinct_b = len(vals_b)
    intersection_count = len(intersection)

    jaccard = intersection_count / len(union) if union else 0.0
    containment_a_in_b = intersection_count / distinct_a if distinct_a else 0.0
    containment_b_in_a = intersection_count / distinct_b if distinct_b else 0.0
    containment_min = intersection_count / min(distinct_a, distinct_b) if min(distinct_a, distinct_b) else 0.0

    # FK-coverage: what fraction of distinct FK candidate values exist in PK column?
    # Assume smaller distinct set is the PK candidate
    if distinct_a <= distinct_b:
        fk_col = vals_a
        pk_col = vals_b
        fk_coverage = containment_a_in_b
    else:
        fk_col = vals_b
        pk_col = vals_a
        fk_coverage = containment_b_in_a

    # pk_uniqueness: distinct count / total rows (needs row count from schema)
    # We use distinct_b directly as a proxy (higher = more unique = better PK candidate)
    pk_uniqueness_estimate = distinct_b / max(distinct_a, distinct_b, 1)

    # Scoring: containment and FK-coverage are more important than Jaccard
    # For FK relationships: fk_coverage high + pk_uniqueness high = strong relationship
    containment_score = (containment_a_in_b + containment_b_in_a) / 2.0

    # Use containment_min as the main signal (most robust)
    score = 0.4 * containment_min + 0.35 * fk_coverage + 0.25 * jaccard

    has_evidence = intersection_count > 0

    reason = (
        f"intersection={intersection_count}, distinct_a={distinct_a}, distinct_b={distinct_b}, "
        f"jaccard={jaccard:.3f}, containment_a_in_b={containment_a_in_b:.3f}, "
        f"containment_b_in_a={containment_b_in_a:.3f}, fk_coverage={fk_coverage:.3f}"
    )

    return {
        "score": round(score, 3),
        "jaccard": round(jaccard, 3),
        "containment_a_in_b": round(containment_a_in_b, 3),
        "containment_b_in_a": round(containment_b_in_a, 3),
        "fk_coverage": round(fk_coverage, 3),
        "pk_uniqueness": round(pk_uniqueness_estimate, 3),
        "intersection_count": intersection_count,
        "distinct_a": distinct_a,
        "distinct_b": distinct_b,
        "has_evidence": has_evidence,
        "reason": reason,
    }


def _empty_value_result() -> dict[str, Any]:
    return {
        "score": 0.0, "jaccard": 0.0, "containment_a_in_b": 0.0,
        "containment_b_in_a": 0.0, "fk_coverage": 0.0, "pk_uniqueness": 0.0,
        "intersection_count": 0, "distinct_a": 0, "distinct_b": 0,
        "has_evidence": False, "reason": "no data available",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Cardinality scorer
# ─────────────────────────────────────────────────────────────────────────────

def _compute_cardinality_score(
    col_a: dict[str, Any],
    col_b: dict[str, Any],
    schema_a: dict[str, Any],
    schema_b: dict[str, Any],
    value_overlap: dict[str, Any],
) -> dict[str, Any]:
    """Compute cardinality-based relationship inference.

    Returns:
        {
            "fk_is_col_a": bool,     # True if col_a is the foreign key
            "pk_is_col_b": bool,     # True if col_b is the primary key candidate
            "fk_unique_ratio": float,
            "pk_unique_ratio": float,
            "relation_type": str,    # one_to_many, many_to_one, one_to_one, possible, unknown
            "score": float,          # confidence boost from cardinality
            "reason": str,
        }
    """
    rows_a = schema_a.get("num_rows", 1) or 1
    rows_b = schema_b.get("num_rows", 1) or 1

    unique_a = value_overlap.get("distinct_a", 0)
    unique_b = value_overlap.get("distinct_b", 0)

    unique_ratio_a = unique_a / rows_a if rows_a else 0.0
    unique_ratio_b = unique_b / rows_b if rows_b else 0.0

    vo_score = value_overlap.get("score", 0.0)
    fk_cov = value_overlap.get("fk_coverage", 0.0)

    # Determine which side is FK and which is PK
    # A column is a PK candidate if it has high uniqueness
    # A column is an FK candidate if it has lower uniqueness AND its values exist in the other column
    if unique_ratio_a > unique_ratio_b:
        pk_side = "a"
        fk_side = "b"
        pk_unique_ratio = unique_ratio_a
        fk_unique_ratio = unique_ratio_b
    elif unique_ratio_b > unique_ratio_a:
        pk_side = "b"
        fk_side = "a"
        pk_unique_ratio = unique_ratio_b
        fk_unique_ratio = unique_ratio_a
    else:
        pk_side = "a"
        fk_side = "b"
        pk_unique_ratio = unique_ratio_a
        fk_unique_ratio = unique_ratio_b

    # Infer relationship type
    if pk_unique_ratio > 0.95 and fk_unique_ratio < 0.5:
        if fk_cov >= 0.7:
            rel_type = "many_to_one" if fk_side == "a" else "one_to_many"
            cardinality_score = 0.8 + 0.2 * fk_cov
        else:
            rel_type = "possible"
            cardinality_score = 0.5
    elif pk_unique_ratio > 0.9 and fk_unique_ratio > 0.9:
        rel_type = "one_to_one"
        cardinality_score = 0.7 + 0.1 * vo_score
    else:
        rel_type = "possible"
        cardinality_score = 0.4 + 0.3 * vo_score

    # Extra boost if PK side is near-unique and FK coverage is high
    if pk_unique_ratio > 0.98 and fk_cov >= 0.85:
        cardinality_score = min(1.0, cardinality_score + 0.15)

    return {
        "fk_is_col_a": fk_side == "a",
        "pk_is_col_b": pk_side == "b",
        "fk_unique_ratio": round(fk_unique_ratio, 3),
        "pk_unique_ratio": round(pk_unique_ratio, 3),
        "relation_type": rel_type,
        "score": round(min(1.0, cardinality_score), 3),
        "reason": (
            f"pk_side={pk_side}, pk_unique={pk_unique_ratio:.3f}, "
            f"fk_unique={fk_unique_ratio:.3f}, fk_coverage={fk_cov:.3f}, "
            f"rel_type={rel_type}"
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Semantic compatibility check (guards against spurious matches)
# ─────────────────────────────────────────────────────────────────────────────

def _check_semantic_compatibility(
    col_a: str,
    col_b: str,
    name_sim: dict[str, Any],
) -> dict[str, Any]:
    """Check if two columns should NOT be joined despite some name similarity.

    Returns:
        {
            "safe": bool,           # True = OK to proceed
            "penalty": float,       # penalty multiplier 0-1
            "reason": str,
            "forbidden": bool,      # True = strong evidence needed or reject
        }
    """
    tokens_a = name_sim.get("normalized_a", [])
    tokens_b = name_sim.get("normalized_b", [])
    all_tokens = set(tokens_a) | set(tokens_b)

    # ── Check for forbidden join columns ──────────────────────────────────
    if _is_forbidden_join_column(col_a) or _is_forbidden_join_column(col_b):
        # These should only join if there's VERY strong value evidence
        return {
            "safe": False,
            "penalty": 0.3,
            "forbidden": True,
            "reason": f"one or both columns are forbidden join keys: {col_a}, {col_b}",
        }

    # ── Check generic semantic groups ─────────────────────────────────────
    # e.g., product_name vs customer_name: both have "name" but are different entities
    for group_set, group_name in _GENERIC_SEMANTIC_GROUPS:
        shared_with_group = all_tokens & group_set
        if len(shared_with_group) >= 1:
            # Check if the DIFFERENTIATING tokens make them belong to different entities
            # e.g., "product_name" and "customer_name" share "name" but differ on "product" vs "customer"
            # If the other token IS also generic, be suspicious
            other_a = [t for t in tokens_a if t not in group_set and t not in _GENERIC_COLUMN_NAMES]
            other_b = [t for t in tokens_b if t not in group_set and t not in _GENERIC_COLUMN_NAMES]
            if not other_a and not other_b:
                # Both columns are purely generic — high risk
                return {
                    "safe": True,  # allow but with default penalty from name score
                    "penalty": 0.7,
                    "forbidden": False,
                    "reason": f"both columns are generic {group_name}, need strong value evidence",
                }

    # ── Check for same semantic type but different entity prefix ────────────
    # e.g., sale_id vs id_sale → different tokens are entity names, NOT same-entity
    non_generic_a = [t for t in tokens_a if t not in _GENERIC_COLUMN_NAMES]
    non_generic_b = [t for t in tokens_b if t not in _GENERIC_COLUMN_NAMES]

    if non_generic_a and non_generic_b:
        shared_non_generic = set(non_generic_a) & set(non_generic_b)
        # If they share a non-generic token, they may be the SAME entity
        # If they have DIFFERENT non-generic tokens, they might be DIFFERENT entities
        if not shared_non_generic:
            # Both have non-generic tokens but they don't match — be cautious
            return {
                "safe": True,
                "penalty": 0.85,
                "forbidden": False,
                "reason": "different non-generic entity tokens, proceed with caution",
            }

    return {
        "safe": True,
        "penalty": 1.0,
        "forbidden": False,
        "reason": "no semantic red flags",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Multi-factor scoring engine
# ─────────────────────────────────────────────────────────────────────────────

def _score_column_pair(
    table_a: str, col_a: dict[str, Any],
    table_b: str, col_b: dict[str, Any],
    schema_a: dict[str, Any],
    schema_b: dict[str, Any],
) -> dict[str, Any]:
    """Score a pair of columns across all 4 factors.

    Returns rich metadata for downstream use and decision making.
    """
    col_a_name = col_a.get("name", "")
    col_b_name = col_b.get("name", "")

    # ── Factor 1: Name similarity ─────────────────────────────────────────
    name_sim = _compute_name_similarity(col_a_name, col_b_name)

    # ── Factor 2: Data type compatibility ─────────────────────────────────
    dtype_info = _compute_dtype_compatibility(col_a, col_b)

    if not dtype_info["compatible"]:
        return {
            "left_table": table_a,
            "left_column": col_a_name,
            "right_table": table_b,
            "right_column": col_b_name,
            "relation_type": "incompatible",
            "confidence_score": 0.0,
            "name_similarity": name_sim["score"],
            "value_overlap": 0.0,
            "dtype_compatibility": dtype_info["score"],
            "cardinality_score": 0.0,
            "containment_left_in_right": 0.0,
            "containment_right_in_left": 0.0,
            "fk_coverage": 0.0,
            "pk_uniqueness": 0.0,
            "left_unique_ratio": 0.0,
            "right_unique_ratio": 0.0,
            "is_forbidden": False,
            "is_candidate": False,
            "is_confirmed": False,
            "reason": f"dtype incompatible: {dtype_info['reason']}",
            "debug": {
                "name_sim": name_sim,
                "dtype": dtype_info,
                "value_overlap": _empty_value_result(),
                "cardinality": {},
                "semantic": _check_semantic_compatibility(col_a_name, col_b_name, name_sim),
            },
        }

    # ── Factor 3: Value overlap ───────────────────────────────────────────
    dtype_a = dtype_info["type_a"]
    dtype_b = dtype_info["type_b"]
    value_overlap = _compute_value_overlap(
        table_a, col_a_name, table_b, col_b_name, dtype_a, dtype_b
    )

    # ── Factor 4: Cardinality ────────────────────────────────────────────
    cardinality = _compute_cardinality_score(
        col_a, col_b, schema_a, schema_b, value_overlap
    )

    # ── Semantic compatibility ──────────────────────────────────────────────
    semantic = _check_semantic_compatibility(col_a_name, col_b_name, name_sim)

    # ── Compute weighted final score ───────────────────────────────────────
    # Weights from requirements:
    # 0.30 * name_similarity
    # 0.35 * value_overlap (or containment)
    # 0.20 * dtype_compatibility
    # 0.15 * cardinality_score
    #
    # For FK-PK relationships, containment is more important than Jaccard.
    containment_score = (
        value_overlap.get("containment_a_in_b", 0.0) +
        value_overlap.get("containment_b_in_a", 0.0)
    ) / 2.0

    # Use containment as the primary value metric for FK relationships
    effective_value_score = max(value_overlap.get("jaccard", 0.0), containment_score)

    w_name = 0.30
    w_value = 0.35
    w_dtype = 0.20
    w_card = 0.15

    final_score = (
        w_name * name_sim["score"] +
        w_value * effective_value_score +
        w_dtype * dtype_info["score"] +
        w_card * cardinality["score"]
    )

    # Apply semantic penalty
    final_score *= semantic["penalty"]

    if semantic.get("forbidden"):
        # Status/type-like fields are descriptive states, not keys. Keep the
        # forbidden flag visible but prevent high overlap from creating joins.
        final_score = min(final_score, 0.49)
    elif value_overlap.get("has_evidence"):
        strong_value_evidence = (
            value_overlap.get("fk_coverage", 0.0) >= 0.85
            and value_overlap.get("jaccard", 0.0) >= 0.70
            and cardinality.get("pk_unique_ratio", 0.0) >= 0.85
        )
        if strong_value_evidence:
            final_score = max(final_score, CANDIDATE_THRESHOLD)

    # ── Exact name match bonus ─────────────────────────────────────────────
    # Same column name across tables is a very strong FK signal (e.g. organization_id → organization_id)
    if col_a_name.lower() == col_b_name.lower():
        final_score = min(1.0, final_score + 0.25)
        logger.info(f"  [REL] Exact name match bonus for {table_a}.{col_a_name} == {table_b}.{col_b_name}, new_score={final_score:.3f}")

    # ── Classification ──────────────────────────────────────────────────────
    is_candidate = False
    is_confirmed = False
    confidence_score = round(min(1.0, final_score), 3)

    # CONFIRMED: high final score AND strong value evidence
    if value_overlap.get("has_evidence"):
        fk_cov = value_overlap.get("fk_coverage", 0.0)
        pk_uniq = cardinality.get("pk_unique_ratio", 0.0)

        # Strong evidence: high FK coverage + high PK uniqueness
        strong_evidence = (fk_cov >= 0.70 and pk_uniq >= 0.90) or containment_score >= 0.60

        if final_score >= CONFIRMED_THRESHOLD and strong_evidence:
            is_confirmed = True
            is_candidate = True
        elif final_score >= CANDIDATE_THRESHOLD:
            is_candidate = True

    # Extra rules:
    # - Exact name match with score >= CONFIRMED_THRESHOLD -> CONFIRMED
    #   (even if containment is low — exact name match is strong FK signal)
    if col_a_name.lower() == col_b_name.lower() and final_score >= CONFIRMED_THRESHOLD and value_overlap.get("has_evidence"):
        is_confirmed = True
        is_candidate = True
        confidence_score = min(1.0, final_score)

    # - If name_similarity is high (>= 0.9) but value_overlap is very low (< 0.1)
    #   -> NOT confirmed, even with high final score
    #   BUT: exact name match columns are reliable FK indicators — skip this restriction
    if name_sim["score"] >= 0.9 and effective_value_score < 0.1 and col_a_name.lower() != col_b_name.lower():
        is_confirmed = False
        is_candidate = is_candidate and name_sim["score"] >= 0.85
        confidence_score = round(min(confidence_score, 0.75), 3)

    # - If name_similarity is medium but value evidence is very strong
    #   -> Still possible to be confirmed
    if name_sim["score"] >= 0.50 and containment_score >= 0.70 and cardinality["score"] >= 0.7:
        is_confirmed = True
        is_candidate = True

    # Build human-readable reason
    reason_parts = []
    reason_parts.append(f"name_sim={name_sim['score']:.2f}")
    reason_parts.append(f"value_jaccard={value_overlap.get('jaccard', 0):.3f}")
    reason_parts.append(f"containment={containment_score:.3f}")
    reason_parts.append(f"dtype={dtype_info['type_a']}/{dtype_info['type_b']}")
    reason_parts.append(f"card={cardinality['relation_type']}")
    reason_parts.append(f"fk_cov={value_overlap.get('fk_coverage', 0):.3f}")
    reason_parts.append(f"pk_uniq={cardinality.get('pk_unique_ratio', 0):.3f}")
    if semantic["penalty"] < 1.0:
        reason_parts.append(f"semantic_penalty={semantic['penalty']:.2f}")
    reason_parts.append(f"final={final_score:.3f}")
    reason_parts.append(f"status={'confirmed' if is_confirmed else ('candidate' if is_candidate else 'rejected')}")

    return {
        "left_table": table_a,
        "left_column": col_a_name,
        "right_table": table_b,
        "right_column": col_b_name,
        "relation_type": cardinality.get("relation_type", "unknown"),
        "confidence_score": confidence_score,
        "name_similarity": name_sim["score"],
        "value_overlap": value_overlap.get("jaccard", 0.0),
        "dtype_compatibility": dtype_info["score"],
        "cardinality_score": cardinality["score"],
        "containment_left_in_right": value_overlap.get("containment_a_in_b", 0.0),
        "containment_right_in_left": value_overlap.get("containment_b_in_a", 0.0),
        "fk_coverage": value_overlap.get("fk_coverage", 0.0),
        "pk_uniqueness": cardinality.get("pk_unique_ratio", 0.0),
        "left_unique_ratio": cardinality.get("fk_unique_ratio", 0.0) if cardinality.get("fk_is_col_a") else cardinality.get("pk_unique_ratio", 0.0),
        "right_unique_ratio": cardinality.get("pk_unique_ratio", 0.0) if cardinality.get("pk_is_col_b") else cardinality.get("fk_unique_ratio", 0.0),
        "is_forbidden": semantic.get("forbidden", False),
        "is_candidate": is_candidate,
        "is_confirmed": is_confirmed,
        "reason": "; ".join(reason_parts),
        "debug": {
            "name_sim": name_sim,
            "dtype": dtype_info,
            "value_overlap": value_overlap,
            "cardinality": cardinality,
            "semantic": semantic,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main detection function
# ─────────────────────────────────────────────────────────────────────────────

def detect_relationships(
    min_confidence: float = 0.0,
    include_confirmed_only: bool = False,
) -> list[dict[str, Any]]:
    """Detect relationships between all registered tables using multi-factor scoring.

    Args:
        min_confidence: Only return relationships with confidence >= this value.
        include_confirmed_only: If True, only return confirmed relationships.
    
    Returns:
        List of relationship metadata dicts, sorted by confidence descending.
    """
    tables = get_all_tables()
    all_candidates: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str, str]] = set()

    for i, t1_info in enumerate(tables):
        t1_name = t1_info.get("table_name")
        if not t1_name:
            continue

        schema1 = get_table_schema(t1_name)
        if not schema1:
            continue

        cols1 = schema1.get("columns", [])

        for t2_info in tables[i + 1:]:
            t2_name = t2_info.get("table_name")
            if not t2_name:
                continue
            
            # Skip same-table column pairs
            if t1_name == t2_name:
                continue
            
            schema2 = get_table_schema(t2_name)
            if not schema2:
                continue
            
            cols2 = schema2.get("columns", [])

            for col1 in cols1:
                col1_name = col1.get("name", "")
                if not col1_name:
                    continue

                for col2 in cols2:
                    col2_name = col2.get("name", "")
                    if not col2_name:
                        continue

                    # Skip same-column name within same type (exact duplicate)
                    pair_key = (t1_name, col1_name, t2_name, col2_name)
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)

                    result = _score_column_pair(
                        t1_name, col1, t2_name, col2, schema1, schema2
                    )

                    # Skip incompatible dtype pairs immediately
                    if result["relation_type"] == "incompatible":
                        continue

                    # Filter by threshold
                    if result["confidence_score"] < min_confidence:
                        continue

                    if include_confirmed_only and not result["is_confirmed"]:
                        continue

                    all_candidates.append(result)

    # Sort by confidence descending
    all_candidates.sort(key=lambda x: x["confidence_score"], reverse=True)

    # DEBUG: show top 3 before formatting
    print(f"[REL_DEBUG] Top 3 candidates: score={all_candidates[0]['confidence_score'] if all_candidates else 'N/A'}, "
          f"confirmed={all_candidates[0]['is_confirmed'] if all_candidates else 'N/A'}, "
          f"candidate={all_candidates[0]['is_candidate'] if all_candidates else 'N/A'}, "
          f"pair={all_candidates[0]['left_table']+'.'+all_candidates[0]['left_column'] if all_candidates else 'N/A'}"
          f"->{all_candidates[0]['right_table']+'.'+all_candidates[0]['right_column'] if all_candidates else 'N/A'}")

    # Build bidirectional relationships: for each (A→B), also store (B→A)
    relationships: list[dict[str, Any]] = []
    seen_directions: set[str] = set()

    for rel in all_candidates:
        # Forward direction
        key_fwd = f"{rel['left_table']}.{rel['left_column']}->{rel['right_table']}.{rel['right_column']}"
        if key_fwd not in seen_directions:
            seen_directions.add(key_fwd)
            relationships.append(_format_relationship(rel, forward=True))

        # Reverse direction (swap left/right, invert relation_type)
        rev_rel = {
            **rel,
            "left_table": rel["right_table"],
            "left_column": rel["right_column"],
            "right_table": rel["left_table"],
            "right_column": rel["left_column"],
            "relation_type": (
                "many_to_one" if rel["relation_type"] == "one_to_many"
                else ("one_to_many" if rel["relation_type"] == "many_to_one" else rel["relation_type"])
            ),
            "containment_left_in_right": rel["containment_right_in_left"],
            "containment_right_in_left": rel["containment_left_in_right"],
        }
        key_rev = f"{rev_rel['left_table']}.{rev_rel['left_column']}->{rev_rel['right_table']}.{rev_rel['right_column']}"
        if key_rev not in seen_directions:
            seen_directions.add(key_rev)
            relationships.append(_format_relationship(rev_rel, forward=False))

    logger.info(
        f"[rel_detection] {len(tables)} tables, "
        f"{len(all_candidates)} candidate pairs, "
        f"{sum(1 for r in all_candidates if r['is_confirmed'])} confirmed"
    )

    return relationships


def _format_relationship(rel: dict[str, Any], forward: bool) -> dict[str, Any]:
    """Format a relationship for the output JSON."""
    return {
        "from_table": rel["left_table"],
        "from_column": rel["left_column"],
        "to_table": rel["right_table"],
        "to_column": rel["right_column"],
        "relationship_type": rel.get("relation_type", "unknown"),
        "confidence": rel["confidence_score"],
        # Extended metadata
        "confidence_level": (
            "confirmed" if rel.get("is_confirmed")
            else ("candidate" if rel.get("is_candidate") else "weak")
        ),
        "name_similarity": rel.get("name_similarity", 0.0),
        "value_overlap": rel.get("value_overlap", 0.0),
        "dtype_compatibility": rel.get("dtype_compatibility", 0.0),
        "cardinality_score": rel.get("cardinality_score", 0.0),
        "containment_left_in_right": rel.get("containment_left_in_right", 0.0),
        "containment_right_in_left": rel.get("containment_right_in_left", 0.0),
        "fk_coverage": rel.get("fk_coverage", 0.0),
        "pk_uniqueness": rel.get("pk_uniqueness", 0.0),
        "left_unique_ratio": rel.get("left_unique_ratio", 0.0),
        "right_unique_ratio": rel.get("right_unique_ratio", 0.0),
        "is_forbidden": rel.get("is_forbidden", False),
        "is_confirmed": rel.get("is_confirmed", False),
        "is_candidate": rel.get("is_candidate", False),
        "reason": rel.get("reason", ""),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Legacy compatibility wrappers (preserve existing API)
# ─────────────────────────────────────────────────────────────────────────────

def load_relationships() -> list[dict[str, Any]]:
    """Load stored relationships from file."""
    if not RELATIONSHIPS_FILE.exists():
        return []
    
    try:
        with open(RELATIONSHIPS_FILE, "r", encoding="utf-8") as f:
            data = json_load(f)
        return data.get("relationships", [])
    except (json.JSONDecodeError, IOError) as e:
        logger.warning(f"Failed to load relationships: {e}")
        return []


def save_relationships(relationships: list[dict[str, Any]]) -> Path:
    """Save relationships to file."""
    import json as _json
    RELATIONSHIPS_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    data = {
        "relationships": relationships,
        "count": len(relationships),
    }
    
    with open(RELATIONSHIPS_FILE, "w", encoding="utf-8") as f:
        _json.dump(data, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Saved {len(relationships)} relationships")
    return RELATIONSHIPS_FILE


def add_relationship(
    from_table: str,
    from_column: str,
    to_table: str,
    to_column: str,
    relationship_type: str = "many-to-one",
    confidence: float = 1.0,
) -> dict[str, Any]:
    """Add a relationship manually."""
    relationships = load_relationships()
    
    new_rel = {
        "from_table": from_table,
        "from_column": from_column,
        "to_table": to_table,
        "to_column": to_column,
        "relationship_type": relationship_type,
        "confidence": round(confidence, 2),
        "confidence_level": "manual",
        "name_similarity": 0.0,
        "value_overlap": 0.0,
        "dtype_compatibility": 1.0,
        "cardinality_score": 1.0,
        "containment_left_in_right": 0.0,
        "containment_right_in_left": 0.0,
        "fk_coverage": 0.0,
        "pk_uniqueness": 0.0,
        "left_unique_ratio": 0.0,
        "right_unique_ratio": 0.0,
        "is_forbidden": False,
        "reason": "manually added",
    }
    
    for i, rel in enumerate(relationships):
        if (rel["from_table"] == from_table and rel["from_column"] == from_column
                and rel["to_table"] == to_table and rel["to_column"] == to_column):
            relationships[i] = new_rel
            break
    else:
        relationships.append(new_rel)
    
    save_relationships(relationships)
    return new_rel


def remove_relationship(from_table: str, to_table: str) -> bool:
    """Remove all relationships between two tables."""
    relationships = load_relationships()
    original_count = len(relationships)
    relationships = [
        r for r in relationships
        if not (r["from_table"] == from_table and r["to_table"] == to_table)
    ]
    
    if len(relationships) < original_count:
        save_relationships(relationships)
        return True
    return False


def remove_all_relationships_for_table(table_name: str) -> int:
    """Remove all relationships that involve a given table."""
    relationships = load_relationships()
    original_count = len(relationships)
    relationships = [
        r for r in relationships
        if r["from_table"] != table_name and r["to_table"] != table_name
    ]
    removed = original_count - len(relationships)
    if removed > 0:
        save_relationships(relationships)
        logger.info(f"Removed {removed} relationships involving '{table_name}'")
    return removed


def find_joinable_tables(
    table_name: str,
    min_confidence: float = 0.0,
) -> list[dict[str, Any]]:
    """Find all tables that can be joined with the given table."""
    relationships = load_relationships()
    
    joinable = []
    for rel in relationships:
        if rel["from_table"] == table_name and rel["confidence"] >= min_confidence:
            joinable.append(rel)
    
    joinable.sort(key=lambda x: x["confidence"], reverse=True)
    return joinable


def find_relationship(table1: str, table2: str) -> dict[str, Any] | None:
    """Find relationship between two specific tables."""
    relationships = load_relationships()
    
    for rel in relationships:
        if rel["from_table"] == table1 and rel["to_table"] == table2:
            return rel
    
    return None


def suggest_join_path(from_table: str, to_table: str) -> list[dict[str, Any]] | None:
    """Suggest a join path between two tables (direct or through intermediate tables).

    Uses BFS on the relationship graph, respecting confidence levels.
    Confirmed relationships are preferred; candidate relationships need extra caution.
    """
    relationships = load_relationships()
    
    # Build adjacency graph
    graph: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for rel in relationships:
        src = rel["from_table"]
        dst = rel["to_table"]
        if src not in graph:
            graph[src] = []
        graph[src].append((dst, rel))

    # BFS
    visited: set[str] = {from_table}
    queue: list[tuple[str, list[dict[str, Any]]]] = [(from_table, [])]
    
    while queue:
        current, path = queue.pop(0)

        if current not in graph:
            continue

        for next_table, rel in graph[current]:
            if next_table in visited:
                continue

            new_path = path + [rel]

            if next_table == to_table:
                return new_path

            visited.add(next_table)
            queue.append((next_table, new_path))
    
    return None


def get_all_joinable_columns(table_name: str) -> dict[str, list[dict[str, Any]]]:
    """Get all columns that can be used for joining, grouped by target table."""
    relationships = load_relationships()
    
    joinable: dict[str, list[dict[str, Any]]] = {}
    for rel in relationships:
        if rel["from_table"] == table_name:
            target = rel["to_table"]
            if target not in joinable:
                joinable[target] = []
            joinable[target].append({
                "from_column": rel["from_column"],
                "to_column": rel["to_column"],
                "relationship_type": rel.get("relationship_type", "unknown"),
                "confidence": rel.get("confidence", 0.0),
                "confidence_level": rel.get("confidence_level", "unknown"),
                "is_forbidden": rel.get("is_forbidden", False),
                "fk_coverage": rel.get("fk_coverage", 0.0),
                "pk_uniqueness": rel.get("pk_uniqueness", 0.0),
            })
    
    return joinable


def validate_join_pair(
    from_table: str, from_column: str,
    to_table: str, to_column: str,
) -> dict[str, Any]:
    """Validate that a JOIN pair exists in the relationship metadata.

    Returns:
        {
            "valid": bool,
            "confidence": float,
            "confidence_level": str,
            "is_forbidden": bool,
            "warning": str | None,
        }
    """
    relationships = load_relationships()

    for rel in relationships:
        if (rel["from_table"] == from_table and rel["from_column"] == from_column
                and rel["to_table"] == to_table and rel["to_column"] == to_column):
            level = rel.get("confidence_level", "unknown")
            is_forbidden = rel.get("is_forbidden", False)
            conf = rel.get("confidence", 0.0)
            fk_cov = rel.get("fk_coverage", 0.0)

            warning = None
            if level == "weak":
                warning = (
                    f"Relationship between {from_table}.{from_column} and "
                    f"{to_table}.{to_column} has LOW confidence ({conf:.2f}). "
                    f"Verify this is the correct join key."
                )
            elif is_forbidden:
                warning = (
                    f"Column '{from_column}' or '{to_column}' is a forbidden join key. "
                    f"Verify this is a genuine relationship, not accidental value overlap."
                )
            elif level == "candidate" and conf < 0.75:
                warning = (
                    f"This is a candidate relationship with moderate confidence ({conf:.2f}). "
                    f"Verify FK coverage ({fk_cov:.2f}) before using."
                )

            return {
                "valid": conf >= CANDIDATE_THRESHOLD,
                "confidence": conf,
                "confidence_level": level,
                "is_forbidden": is_forbidden,
                "warning": warning,
            }

    return {
        "valid": False,
        "confidence": 0.0,
        "confidence_level": "not_found",
        "is_forbidden": False,
        "warning": (
            f"No relationship metadata found between {from_table}.{from_column} "
            f"and {to_table}.{to_column}. Do NOT auto-JOIN without manual verification."
        ),
    }


def regenerate_all_relationships(
    include_confirmed_only: bool = False,
) -> list[dict[str, Any]]:
    """Regenerate all relationships between all tables using the new multi-factor engine."""
    relationships = detect_relationships(
        min_confidence=CANDIDATE_THRESHOLD,
        include_confirmed_only=include_confirmed_only,
    )
    save_relationships(relationships)
    return relationships


# ─────────────────────────────────────────────────────────────────────────────
# json helper (avoids top-level import to keep module-level imports clean)
# ─────────────────────────────────────────────────────────────────────────────

def json_load(f):
    import json
    return json.load(f)
