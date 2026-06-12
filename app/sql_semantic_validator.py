"""Semantic SQL validator — catches clear LLM mistakes.

Design philosophy:
- LLM is the primary decision-maker for question intent.
- Validators only block CLEAR, UNAMBIGUOUS mistakes.
- No over-interpretation of vague questions.
- No enforcement of ASC/DESC direction — accept either for ranking.
- Aliases in ORDER BY/HAVING are always valid.
- ALL rules are read from schema["business_rules"], NOT hardcoded.

Schema business_rules expected shape:
{
    "completed_order_status": {
        "status_column": str,
        "completed_values": list[int|str],
        "description": str,
        "exclude_zero_value_orders": bool,
        "zero_value_column": str | None,
    },
    "zero_value_filter": {
        "exclude_zero_value_rows": bool,
        "zero_flag_column": str,
    },
    "metric_columns": {
        "revenue": str,
        "quantity_sold": str,
    },
    "entity_definitions": {
        "customer": {"id_columns": [...], "name_columns": [...]},
        ...
    },
}
"""

import re
import logging
from app.text_normalizer import normalize_for_search

logger = logging.getLogger(__name__)

# Alias _no_accent to the central normalizer (lowercase + strip diacritics)
_no_accent = normalize_for_search

# Simple lowercase+strip for combining with _no_accent
def _normalize(text: str) -> str:
    return text.lower().strip()


def _has_group_by(sql: str) -> bool:
    return bool(re.search(r"\bGROUP\s+BY\b", sql, re.IGNORECASE))


def _has_order_by(sql: str) -> bool:
    return bool(re.search(r"\bORDER\s+BY\b", sql, re.IGNORECASE))


def _has_limit(sql: str) -> bool:
    return bool(re.search(r"\bLIMIT\b", sql, re.IGNORECASE))


def _has_distinct(sql: str) -> bool:
    return bool(re.search(r"\bSELECT\s+DISTINCT\b", sql, re.IGNORECASE))


def _has_aggregation(sql: str) -> bool:
    return bool(re.search(r"\b(SUM|COUNT|AVG|MAX|MIN|TOTAL)\s*\(", sql, re.IGNORECASE))


def _has_status_filter(sql: str, status_col: str) -> bool:
    sql_up = sql.upper()
    for p in [rf"\b{re.escape(status_col)}\s*=\s*\d+",
              rf"\b{re.escape(status_col)}\s*IN\s*\("]:
        if re.search(p, sql_up, re.IGNORECASE):
            return True
    return False


def _extract_limit(sql: str) -> int | None:
    m = re.search(r"\bLIMIT\s+(\d+)", sql, re.IGNORECASE)
    return int(m.group(1)) if m else None


def _get_business_rules(schema: dict) -> dict:
    """Safe accessor for business_rules from schema."""
    return schema.get("business_rules", {}) if schema else {}


def _get_completed_rule(schema: dict) -> dict | None:
    return _get_business_rules(schema).get("completed_order_status")


def _get_status_column(schema: dict) -> str | None:
    rule = _get_completed_rule(schema)
    return rule.get("status_column") if rule else None


def _get_completed_values(schema: dict) -> list:
    rule = _get_completed_rule(schema)
    return rule.get("completed_values", []) if rule else []


# ─────────────────────────────────────────────────────────────────────────────
# Intent detection helpers (pattern-based, no schema dependency)
# ─────────────────────────────────────────────────────────────────────────────

def _is_status_breakdown(q: str) -> bool:
    flat = _no_accent(q)
    patterns = [
        "theo line_status", "theo tung line_status",
        "theo trang thai", "theo tung trang thai",
        "tung trang thai",
        "thong ke theo trang thai",
        "thong ke so don hang theo line_status",
    ]
    return any(kw in flat for kw in patterns)


def _is_business_completed(q: str) -> bool:
    flat = _no_accent(q)
    if _is_status_breakdown(q):
        return False
    if any(kw in q for kw in ["da ban", "da mua", "da hoan thanh"]):
        return True
    metric = ["doanh thu", "doanh so", "tong doanh", "loi nhuan", "so luong ban ra", "ban ra"]
    has_status_phrase = any(kw in flat for kw in [
        "theo line_status", "theo trang thai", "tung trang thai",
        "theo tung trang thai", "thong ke theo trang thai",
    ])
    if any(kw in flat for kw in metric) and not has_status_phrase:
        return True
    if any(kw in flat for kw in ["mua nhieu tien", "chi nhieu tien", "mua nhieu"]):
        return True
    return False


def _is_neutral_entity_list(q: str) -> bool:
    flat = _no_accent(q)
    has_list = any(kw in q for kw in ["danh sach", "liet ke", "cac", "nhung"])
    if not has_list:
        return False
    if _is_status_breakdown(q):
        return False
    if any(kw in flat for kw in ["da ban", "da mua", "da hoan thanh", "hoan thanh"]):
        return False
    if any(kw in q for kw in ["doanh thu", "doanh so", "loi nhuan", "top", "ban chay"]):
        return False
    return True


def _is_lookup_question_pattern(q: str) -> bool:
    """Check if question is an ID lookup question (not a ranking question).

    Lookup questions like "id này 36017 là của brand nào" should NOT be
    treated as ranking questions, even if they contain words like "brand nào".
    """
    flat = _no_accent(_normalize(q))

    # Has numeric ID pattern
    has_id = bool(re.search(r"\b(?:id|mã|ma|code)\s*(?:này|nay)?\s*[:=]*\s*\d{3,}", flat, re.IGNORECASE))
    if not has_id:
        has_id = bool(re.search(r"\b\d{4,5}\b", flat))

    if not has_id:
        return False

    # Has lookup verb/context
    lookup_verbs = [
        r"(?:id|mã|ma|code)\s*(?:này|nay|là|la|của|cua|thuộc|thuoc)",
        r"(?:là|la|thuộc|thuoc)\s*(?:brand|product|customer|sale|danh\s*mục|khách|nhân|đơn)",
        r"(?:brand|product|customer|sale|danh\s*mục|khách\s*hàng)\s*(?:id|nào|nao|là|la|gì|gi)",
    ]
    for verb in lookup_verbs:
        if re.search(verb, flat, re.IGNORECASE):
            return True
    return False


def _is_entity_ranking_no_limit(q: str) -> bool:
    """Detect genuine ranking questions that require LIMIT.

    This does NOT match lookup questions (e.g. "brand nào" in "id này 36017 là brand nào").
    Only matches if there's a genuine ranking context (doanh thu, nhieu nhat, etc.)
    AND the question is NOT an ID lookup question.
    """
    flat = _no_accent(_normalize(q))

    # CRITICAL: Lookup questions are NOT ranking questions
    if _is_lookup_question_pattern(q):
        return False

    # Check for genuine ranking keywords FIRST
    has_ranking_kw = False

    # Explicit top N
    if re.search(r"\btop\s*\d+", flat):
        has_ranking_kw = True

    # Superlative markers that indicate genuine ranking
    superlative_kws = [
        r"nhieu\s*nhat", r"cao\s*nhat", r"it\s*nhat", r"thap\s*nhat",
        r"tot\s*nhat", r"ban\s*chay", r"ban\s*chay\s*nhat",
    ]
    if any(re.search(kw, flat) for kw in superlative_kws):
        has_ranking_kw = True

    # Explicit ranking entities with superlative
    ranking_entities = [
        r"khach?hang\s+nao", r"san\s*pham\s+nao", r"san pham\s+nao",
        r"ai\s+nao", r"\bsale\s+nao", r"brand\s+nao",
        r"danh\s*muc\s+nao", r"thuong\s*hieu\s+nao",
        r"nhan?\s*vien\s+nao", r"khach\s+nao",
    ]
    if any(re.search(pat, flat) for pat in ranking_entities):
        has_ranking_kw = True

    # If no genuine ranking keyword, NOT a ranking question
    if not has_ranking_kw:
        return False

    # Additional guard: "X nào" WITHOUT any ranking metric = likely lookup
    # "brand nào" + "doanh thu cao nhất" = ranking
    # "brand nào" + NO metric = could be lookup
    # We check if there's a metric/ranking context
    metric_contexts = [
        "doanh thu", "doanh so", "tong tien", "loi nhuan",
        "nhieu nhat", "cao nhat", "it nhat", "thap nhat",
        "ban chay", "ban nhieu", "top", "mua nhieu tien",
        "so luong", "tong so don", "tong don",
    ]
    has_metric_context = any(kw in flat for kw in metric_contexts)
    if not has_metric_context:
        return False

    return True


def _is_technical_count(q: str) -> bool:
    flat = _no_accent(q)
    return any(kw in flat for kw in ["bao nhieu dong", "so dong", "dong du lieu"])


def _is_ranking(q: str) -> bool:
    flat = _no_accent(_normalize(q))
    # Lookup questions are NOT ranking questions
    if _is_lookup_question_pattern(q):
        return False
    if re.search(r"\btop\s*\d+", flat):
        return True
    if _is_entity_ranking_no_limit(q):
        return True
    if re.search(r"ban\s*chay|ban\s*nhieu", flat):
        return True
    ranking_qualifiers = ["nhieu nhat", "cao nhat", "it nhat", "thap nhat", "tot nhat"]
    return any(qual in flat for qual in ranking_qualifiers)


def _is_revenue_ranking_question(q: str) -> bool:
    flat = _no_accent(q)
    if not _is_ranking(q):
        return False
    revenue_kws = [
        "doanh thu", "doanh so", "mua nhieu tien", "chi nhieu tien",
        "tong tien", "nhieu tien nhat", "top theo doanh thu",
        "sale co doanh thu", "khach hang theo doanh thu",
    ]
    return any(kw in flat for kw in revenue_kws)


def _is_quantity_ranking_question(q: str) -> bool:
    flat = _no_accent(q)
    if not _is_ranking(q):
        return False
    if _is_revenue_ranking_question(q):
        return False
    qty_kws = ["san pham", "product", "item", "ban chay", "ban nhieu"]
    return any(kw in flat for kw in qty_kws)


def _is_product_list_question(q: str) -> bool:
    flat = _no_accent(q)
    return any(kw in flat for kw in ["san pham", "sanpham", "product list", "ds san pham"])


def _is_order_count_question(q: str) -> bool:
    flat = _no_accent(q)
    if _is_zero_value_question(q):
        return False
    row_patterns = [
        "tong so dong", "tongsodong", "so dong", "sodong",
        "danh sach dong", "baonhieudong", "cobanhieudong",
        "dem dong", "demdong",
    ]
    if any(p in flat for p in row_patterns):
        return False
    tech_patterns = ["ma don khac nhau", "order_id khac nhau", "distinct order_id"]
    if any(p in flat for p in tech_patterns):
        return False
    generic = ["so luong don", "so don", "tong so don", "so don thang", "so don nam"]
    if any(kw in flat for kw in generic):
        return True
    return False


def _is_zero_value_question(q: str) -> bool:
    flat = _no_accent(q)
    patterns = [
        "don 0d", "don gia tri 0", "don mien phi",
        "don qua tang", "don gia cong", "don khong phat sinh tien",
    ]
    return any(kw in flat for kw in patterns)


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Product list — ensure all product columns in SELECT
# ─────────────────────────────────────────────────────────────────────────────

def validate_product_list_columns(sql: str, question: str, schema: dict) -> tuple[bool, str]:
    if not _is_product_list_question(question):
        return True, ""
    if not schema:
        return True, ""

    sem = schema.get("semantic_roles", {})
    prod = sem.get("product", {})
    if not prod:
        return True, ""

    id_cols = prod.get("id_columns", [])
    code_cols = prod.get("code_columns", [])
    name_cols = prod.get("name_columns", [])
    all_cols = prod.get("columns", [])
    extra_code_patterns = {"part_number", "product_number", "item_number", "product_code", "item_code", "sku"}
    extra_code_cols = [c for c in all_cols if c.lower() in extra_code_patterns]

    if not name_cols and not all_cols:
        return True, ""

    sel_match = re.search(r"\bSELECT\s+(.+?)\s+FROM\b", sql, re.IGNORECASE | re.DOTALL)
    if not sel_match:
        return True, ""

    sel_text = sel_match.group(1).upper()
    missing = []
    for col in id_cols + code_cols + extra_code_cols + name_cols:
        if col.upper() not in sel_text and f'"{col.upper()}"' not in sel_text:
            missing.append(col)

    if missing:
        return False, (
            f"Cau hoi danh sach san pham nhung SQL thieu cot: {', '.join(missing)}. "
            f"Phai SELECT tat ca cot nhan dien san pham."
        )
    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Entity list — must have DISTINCT or GROUP BY
# ─────────────────────────────────────────────────────────────────────────────

def validate_entity_list(sql: str, question: str) -> tuple[bool, str]:
    q = _normalize(question)
    flat = _no_accent(q)
    if _is_status_breakdown(q):
        return True, ""
    if not _is_neutral_entity_list(q):
        return True, ""
    if any(kw in flat for kw in ["chi tiet dong", "line item", "dong du lieu", "tat ca cot"]):
        return True, ""
    if _has_distinct(sql) or _has_group_by(sql):
        return True, ""
    return False, "Entity list queries must return unique entities. Use SELECT DISTINCT or GROUP BY."


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Entity list — DISTINCT/GROUP BY enforcement (ENTITY_LIST_REQUIRES_DISTINCT)
# ─────────────────────────────────────────────────────────────────────────────

def _is_list_entity_question(q: str) -> bool:
    """Detect LIST ENTITY question types (danh sach / liet ke)."""
    flat = _no_accent(_normalize(q))
    list_keywords = ["danh sach", "liet ke", "co nhung", "gom nhung",
                     "khach hang nao", "san pham nao", "thuong hieu nao",
                     "nhan vien nao", "danh muc nao", "sale nao"]
    if not any(kw in flat for kw in list_keywords):
        return False
    # NOT a list question if it's a KPI/ranking/revenue question
    exclude_kws = ["doanh thu", "doanh so", "top", "ban chay", "nhieu nhat",
                   "ban nhieu", "so luong", "tong tien", "loi nhuan",
                   "nhieu don nhat", "doanh thu cao", "mua nhieu tien"]
    if any(kw in flat for kw in exclude_kws):
        return False
    # NOT a list question if asking for status breakdown
    if _is_status_breakdown(q):
        return False
    return True


def _detect_list_entity_from_question(q: str) -> str | None:
    """Detect which entity type is being listed from the question."""
    flat = _no_accent(_normalize(q))
    entity_patterns = [
        ("customer",    ["khach hang", "customer", "buyer", "cong ty", "nguoi mua"]),
        ("product",     ["san pham", "sanpham", "product", "mat hang", "item"]),
        ("brand",       ["thuong hieu", "brand", "hang sx", "nhan hieu"]),
        ("salesperson", ["sale", "nhan vien", "seller", "salesperson"]),
        ("category",    ["danh muc", "category", "phan loai", "loai san pham"]),
    ]
    for entity, kws in entity_patterns:
        if any(kw in flat for kw in kws):
            return entity
    return None


def validate_entity_list_distinct(sql: str, question: str) -> tuple[bool, str]:
    """Validate that LIST ENTITY questions use DISTINCT or GROUP BY.

    Returns error code ENTITY_LIST_REQUIRES_DISTINCT when:
    - Question is a list/entity listing (danh sach / liet ke / ... nao)
    - Entity is customer/product/brand/salesperson/category
    - SQL is missing both DISTINCT and GROUP BY
    """
    if not _is_list_entity_question(question):
        return True, ""

    entity = _detect_list_entity_from_question(question)
    if not entity:
        return True, ""

    if _has_distinct(sql) or _has_group_by(sql):
        return True, ""

    return False, (
        "ENTITY_LIST_REQUIRES_DISTINCT: "
        "Danh sach entity phai dung DISTINCT hoac GROUP BY de tranh trung dong ban hang. "
        "Hay sua thanh: SELECT DISTINCT ... hoac SELECT ... GROUP BY ..."
    )


def validate_customer_list_output(sql: str, question: str, schema: dict) -> tuple[bool, str]:
    """Validate that customer list queries return name + ID + DISTINCT.

    When user asks about customers (khach hang / VIP / ...), SQL must:
    1) Use DISTINCT or GROUP BY to avoid duplicate sale lines
    2) Include at least one NAME column (organization_name, customer_name, name, ...)
       if it exists in the schema

    Reads name column from schema["business_rules"]["entity_definitions"]["customer"]["name_columns"]
    if available, otherwise falls back to pattern matching on column names.
    """
    q = _normalize(question)
    flat = _no_accent(q)

    # Only trigger for customer-related questions
    customer_kws = ["khach hang", "vip", "customer", "khach", "cong ty"]
    if not any(kw in flat for kw in customer_kws):
        return True, ""

    # NOT a customer list question if it's ranking/revenue
    exclude_kws = ["doanh thu", "doanh so", "top", "ban chay", "nhieu nhat",
                   "ban nhieu", "so luong", "tong tien", "loi nhuan",
                   "nhieu don nhat", "doanh thu cao", "mua nhieu tien", "chi phi"]
    if any(kw in flat for kw in exclude_kws):
        return True, ""

    errors: list[str] = []

    # 1) Must use DISTINCT or GROUP BY
    if not _has_distinct(sql) and not _has_group_by(sql):
        errors.append("DISTINCT/GROUP BY: Phai dung DISTINCT hoac GROUP BY de tranh trung lap dong ban hang.")

    # 2) Find name column from schema dynamically
    name_col: str | None = None
    id_col: str | None = None

    try:
        biz = schema.get("business_rules", {})
        entity_defs = biz.get("entity_definitions", {})
        cust_def = entity_defs.get("customer", {})
        name_cols = cust_def.get("name_columns", [])
        id_cols = cust_def.get("id_columns", [])
        if name_cols:
            name_col = name_cols[0]
        if id_cols:
            id_col = id_cols[0]
    except Exception:
        pass

    # Fallback: pattern matching on schema columns if not in business_rules
    if not name_col or not id_col:
        all_cols = {c["name"].lower() for c in schema.get("columns", [])}
        name_patterns = ["organization_name", "customer_name", "name", "ten"]
        id_patterns = ["organization_id", "customer_id", "id"]
        if not name_col:
            for pat in name_patterns:
                for col in all_cols:
                    if pat in col:
                        name_col = next((c["name"] for c in schema["columns"] if c["name"].lower() == col), None)
                        if name_col:
                            break
                if name_col:
                    break
        if not id_col:
            for pat in id_patterns:
                for col in all_cols:
                    if pat in col:
                        id_col = next((c["name"] for c in schema["columns"] if c["name"].lower() == col), None)
                        if id_col:
                            break
                if id_col:
                    break

    # 3) Check name column is present in SELECT
    sql_up = sql.upper()
    if name_col and name_col.upper() not in sql_up:
        if id_col:
            errors.append(
                f"Customer list phai tra ve TEN khach hang. "
                f"Hãy thêm '{name_col}' (và nếu có thì '{id_col}') vào SELECT. "
                f"Ví dụ: SELECT DISTINCT {id_col}, {name_col} FROM ..."
            )
        else:
            errors.append(
                f"Customer list phai tra ve TEN khach hang. "
                f"Hãy thêm '{name_col}' vào SELECT. "
                f"Ví dụ: SELECT DISTINCT {name_col} FROM ..."
            )

    if errors:
        return False, " ".join(errors)
    return True, ""



# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Ranking structure
# ─────────────────────────────────────────────────────────────────────────────

def validate_ranking(sql: str, question: str) -> tuple[bool, str]:
    """Validate ranking SQL structure (LIMIT + GROUP BY required).

    Lookup questions ("id 36017 là brand nào") are skipped entirely —
    they are NOT ranking questions and should not be validated here.
    """
    flat = _no_accent(_normalize(question))

    # CRITICAL: Skip lookup questions entirely
    if _is_lookup_question_pattern(question):
        return True, ""

    if not _is_entity_ranking_no_limit(flat):
        return True, ""
    errors = []
    if _has_limit(sql):
        pass  # OK if has LIMIT
    else:
        errors.append("Cau hoi ranking nhung SQL khong co LIMIT.")
    if _has_aggregation(sql) and not _has_group_by(sql):
        errors.append("Cau hoi ranking co aggregation nhung khong co GROUP BY.")
    if errors:
        return False, " ".join(errors)
    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Completed status filter
# ─────────────────────────────────────────────────────────────────────────────

def validate_completed_status(sql: str, question: str, schema: dict) -> tuple[bool, str]:
    if _is_status_breakdown(question):
        return True, ""
    if _is_technical_count(question):
        return True, ""
    if _is_neutral_entity_list(question):
        return True, ""
    if not _is_business_completed(question):
        return True, ""
    status_col = _get_status_column(schema)
    if not status_col:
        return True, ""
    if _has_status_filter(sql, status_col):
        return True, ""
    completed_vals = _get_completed_values(schema)
    vals_str = ", ".join(str(v) for v in completed_vals)
    return False, (
        f"Business completed metrics require completed row filter. "
        f"Add WHERE {status_col} IN ({vals_str}) or WHERE {status_col} = {vals_str.split(',')[0].strip()}."
    )


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Status breakdown — GROUP BY line_status
# ─────────────────────────────────────────────────────────────────────────────

def validate_status_breakdown(sql: str, question: str, schema: dict) -> tuple[bool, str]:
    flat = _no_accent(_normalize(question))
    has_doanh_thu = "doanh thu" in flat
    is_status_breakdown_q = _is_status_breakdown(question)
    is_status_revenue_q = has_doanh_thu and ("theo line_status" in flat or "theo trang thai" in flat)
    is_status_count_q = re.search(r"so\s+don\b(?![\w])|don\s+hang\s+theo", flat)

    if not (is_status_breakdown_q or is_status_revenue_q or is_status_count_q):
        return True, ""

    if _is_order_count_question(question):
        return True, ""

    row_patterns = ["tong so dong", "baonhieudong", "cobanhieudong"]
    if any(p in flat for p in row_patterns):
        if _has_group_by(sql):
            return False, "Cau hoi 'tong so dong' khong phai status breakdown. Chi can SELECT COUNT(*)."
        return True, ""

    errors = []
    status_col = _get_status_column(schema)

    if not _has_group_by(sql):
        errors.append("Cau hoi 'theo trang thai' can co GROUP BY.")
    elif status_col:
        gb_match = re.search(r"GROUP\s+BY\s+(.+?)(?:\s+HAVING|\s+ORDER|\s+LIMIT|;|$)", sql.upper())
        if gb_match and status_col.upper() not in gb_match.group(1).upper():
            errors.append("GROUP BY phai bao gom cot trang thai.")

    completed_vals = _get_completed_values(schema)
    sql_up = sql.upper()
    has_eq = bool(re.search(rf"{re.escape(status_col or 'status')}\s*=\s*\d+", sql_up, re.IGNORECASE))
    has_ne = bool(re.search(rf"{re.escape(status_col or 'status')}\s*(!=|<>)\s*\d+", sql_up, re.IGNORECASE))
    if has_eq and not has_ne:
        errors.append("Cau hoi thong ke theo trang thai KHONG duoc co WHERE trang_thai = gia tri. Phai tinh tat ca.")

    biz_rules = _get_business_rules(schema)
    metric_cols = biz_rules.get("metric_columns", {})
    revenue_col = metric_cols.get("revenue")

    if is_status_revenue_q and has_doanh_thu:
        if revenue_col:
            has_sum = bool(re.search(rf"\bSUM\s*\(\s*{re.escape(revenue_col)}\s*\)", sql_up, re.IGNORECASE))
            if not has_sum:
                errors.append(f"Cau hoi 'doanh thu theo trang thai' phai co SUM({revenue_col}).")

    if errors:
        return False, " ".join(errors)
    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Semantic roles (entity conflicts)
# ─────────────────────────────────────────────────────────────────────────────

def validate_semantic_roles(sql: str, question: str, schema: dict) -> tuple[bool, str]:
    q = _normalize(question)
    sql_up = sql.upper()
    biz_rules = _get_business_rules(schema)
    entity_defs = biz_rules.get("entity_definitions", {})

    customer_cols: set[str] = set()
    sale_cols: set[str] = set()
    if "customer" in entity_defs:
        for lst in entity_defs["customer"].get("id_columns", []):
            customer_cols.add(lst.upper())
        for lst in entity_defs["customer"].get("name_columns", []):
            customer_cols.add(lst.upper())
    if "salesperson" in entity_defs:
        for lst in entity_defs["salesperson"].get("id_columns", []):
            sale_cols.add(lst.upper())
        for lst in entity_defs["salesperson"].get("name_columns", []):
            sale_cols.add(lst.upper())

    # Customer question → cannot use sale columns
    is_customer = any(kw in q for kw in ["khach hang", "customer", "organization", "nguoi mua"])
    is_sale_q = any(kw in q for kw in ["sale", "nhan vien", "salesperson"])
    if is_customer and not is_sale_q:
        used_sale = [c for c in sale_cols if c in sql_up]
        if used_sale:
            used_names = [c for c in used_sale if re.search(rf"\b{re.escape(c)}\b", sql_up, re.IGNORECASE)]
            return False, (
                f"Cau hoi ve khach hang khong duoc dung cot sale: {', '.join(used_names)}. "
                f"Dung cot customer (organization_id, organization_name)."
            )

    # Salesperson question → cannot use customer columns
    if is_sale_q:
        used_cust = [c for c in customer_cols if c in sql_up]
        if used_cust:
            return False, (
                f"Cau hoi ve sale khong duoc dung cot customer: {', '.join(used_cust)}. "
                f"Dung cot sale (SO_Sale_ID, SO_Sale_Name)."
            )

    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Zero-value orders
# ─────────────────────────────────────────────────────────────────────────────

def _has_simple_count_distinct(sql_up: str) -> bool:
    return bool(re.search(r"\bCOUNT\s*\(\s*DISTINCT\s+order_id\s*\)", sql_up, re.IGNORECASE))


def _has_paid_order_subquery(sql_up: str) -> bool:
    has_having = bool(re.search(r"\bHAVING\s+SUM\s*\(\s*total\s*\)\s*[><=]", sql_up, re.IGNORECASE))
    if not has_having:
        return False
    # CTE pattern: WITH ... AS (
    has_cte = bool(re.search(r"\bWITH\b.*?\bAS\s*\(", sql_up, re.IGNORECASE | re.DOTALL))
    if has_cte:
        return True
    # Subquery pattern: SELECT COUNT(*) FROM (SELECT ... HAVING SUM(total) > 0) t
    has_subquery = bool(re.search(r"\bSELECT\b.*?\bFROM\s*\(\s*\bSELECT\b", sql_up, re.IGNORECASE | re.DOTALL))
    return has_subquery


def validate_zero_value_orders(sql: str, question: str, schema: dict) -> tuple[bool, str]:
    biz_rules = _get_business_rules(schema)
    completed_rule = _get_completed_rule(schema)
    if not completed_rule:
        return True, ""

    sql_up = sql.upper()
    sql_lower = sql.lower()

    is_zero_value = _is_zero_value_question(question)
    is_order_count = _is_order_count_question(question)
    is_revenue_ranking = _is_revenue_ranking_question(question)
    is_quantity_ranking = _is_quantity_ranking_question(question)

    # ZERO-VALUE QUESTION: must filter for zero-value rows
    if is_zero_value:
        has_group = _has_group_by(sql)
        has_having_eq_0 = bool(re.search(r"\bHAVING\s+SUM\s*\(\s*total\s*\)\s*=\s*0", sql_up, re.IGNORECASE))
        if not has_group:
            return False, "Cau hoi ve don gia tri 0 phai co GROUP BY."
        if not has_having_eq_0:
            return False, "Cau hoi ve don gia tri 0 phai co HAVING SUM(...) = 0."
        return True, ""

    # REVENUE RANKING: direct SQL, no CTE, no HAVING SUM(total) > 0
    if is_revenue_ranking:
        if re.search(r"\bWITH\b", sql_up):
            return False, "Cau hoi xep hang theo doanh thu khong can CTE."
        has_sum = bool(re.search(r"\bSUM\s*\(\s*total\s*\)", sql_up, re.IGNORECASE))
        if not has_sum:
            return False, "Cau hoi xep hang theo doanh thu phai co SUM(total)."
        return True, ""

    # QUANTITY RANKING: direct SQL, no CTE, no HAVING SUM(total) > 0
    if is_quantity_ranking:
        if re.search(r"\bWITH\b", sql_up):
            return False, "Cau hoi xep hang san pham khong can CTE."
        has_qty = bool(re.search(r"\bSUM\s*\(\s*quantity\s*\)", sql_up, re.IGNORECASE))
        if not has_qty:
            return False, "Cau hoi xep hang theo so luong phai co SUM(quantity)."
        return True, ""

    # ORDER COUNT: MUST use paid-order subquery
    if is_order_count:
        if _has_paid_order_subquery(sql_up):
            return True, ""
        if _has_simple_count_distinct(sql_up):
            return False, (
                "COUNT(DISTINCT order_id) van tinh cac don gia tri 0. "
                "Phai dung: SELECT COUNT(*) FROM (SELECT order_id ... GROUP BY order_id HAVING SUM(total) > 0) t."
            )
        if _has_group_by(sql) and not re.search(r"\bHAVING\b", sql_up):
            return False, "Cau hoi dem so don phai co HAVING SUM(total) > 0 de loai tru don 0d."
        return True, ""

    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Order count — zero-value exclusion (STRICT version)
# ─────────────────────────────────────────────────────────────────────────────

def _is_business_order_count_question(q: str) -> bool:
    """Detect business order count questions that MUST exclude zero-value orders."""
    flat = _no_accent(_normalize(q))
    if _is_zero_value_question(q):
        return False

    patterns = [
        "co bao nhieu don", "so don", "tong don", "tong so don",
        "dem don", "don hang hoan thanh", "don da ban",
        "khach hang nay co bao nhieu don", "hang nay co bao nhieu don",
        "san pham nay co bao nhieu don",
        "so don thang", "so don nam", "tong don thang", "tong don nam",
        "so don hang thang", "tong don hang thang",
    ]

    # Technical patterns that should NOT be treated as business order count
    tech_patterns = [
        "bao nhieu dong", "so dong", "tong so dong",
        "ma don khac nhau", "distinct order_id",
        "tinh ca don 0d", "tinh tat ca order_id",
    ]
    for p in tech_patterns:
        if p in flat:
            return False

    return any(p in flat for p in patterns)


def validate_zero_value_order_count(sql: str, question: str, schema: dict) -> tuple[bool, str]:
    """STRICT validator: business order count MUST use subquery with GROUP BY HAVING SUM(total) > 0.

    This is a stronger version of validate_zero_value_orders, specifically for
    catching the COUNT(DISTINCT order_id) anti-pattern.
    """
    if not _is_business_order_count_question(question):
        return True, ""

    sql_up = sql.upper()
    sql_lower = sql.lower()

    # Case 1: SQL uses the wrong COUNT(DISTINCT order_id) pattern directly
    if _has_simple_count_distinct(sql_up):
        # This is ALWAYS wrong for business order count
        return False, (
            "Cau hoi dem so don hang MAC DINH phai loai don 0d. "
            "COUNT(DISTINCT order_id) van tinh cac don gia tri 0. "
            "Phai dung: "
            "SELECT COUNT(*) FROM (SELECT order_id ... WHERE line_status=294 GROUP BY order_id HAVING SUM(total)>0) t. "
            "Khong dung COUNT(DISTINCT order_id) truc tiep."
        )

    # Case 2: Has GROUP BY but no HAVING SUM(total) > 0
    if _has_group_by(sql) and not re.search(r"\bHAVING\b", sql_up):
        # Has GROUP BY but no HAVING — likely wrong
        # Exception: if it's a status breakdown or neutral entity list
        if not _is_status_breakdown(question) and not _is_neutral_entity_list(question):
            return False, (
                "Cau hoi dem so don phai co HAVING SUM(total) > 0 de loai don 0d. "
                "Vidu dung: "
                "SELECT COUNT(*) FROM (SELECT order_id ... GROUP BY order_id HAVING SUM(total) > 0) t."
            )

    # Case 3: Correct subquery pattern
    if _has_paid_order_subquery(sql_up):
        # Check that HAVING uses > 0 (not just >= 0 or = 0)
        has_gt_zero = bool(re.search(r"\bHAVING\s+SUM\s*\(\s*total\s*\)\s*>\s*0", sql_up, re.IGNORECASE))
        has_eq_zero = bool(re.search(r"\bHAVING\s+SUM\s*\(\s*total\s*\)\s*=\s*0", sql_up, re.IGNORECASE))
        if has_eq_zero and not has_gt_zero:
            return False, (
                "Cau hoi dem so don MAC DINH phai loai don 0d. "
                "Dung HAVING SUM(total) > 0, khong phai = 0."
            )
        return True, ""

    # Case 4: No GROUP BY at all
    if not _has_group_by(sql):
        # This is only OK for technical questions, which we already excluded
        return False, (
            "Cau hoi dem so don phai dung subquery voi GROUP BY order_id HAVING SUM(total) > 0. "
            "Vidu: "
            "SELECT COUNT(*) FROM (SELECT order_id FROM [bang] WHERE line_status=294 GROUP BY order_id HAVING SUM(total)>0) t."
        )

    return True, ""


# Intent/metric stop phrases — these are not entity values, skip validation for them
def _is_unit_price_question(q: str) -> bool:
    """Detect unit price (don gia) questions.
    
    Unit price questions ask for the average selling price per unit.
    Keywords: "don gia", "gia ban", "gia trung binh", "don gia trung binh",
    "nhieu tien", "ban bao nhieu", "ban gia nao".
    """
    flat = _no_accent(_normalize(q))
    patterns = [
        "don gia", "gia ban", "gia trung binh", "don gia trung binh",
        "nhieu tien", "ban bao nhieu", "ban gia nao", "gia binh quan",
        "chi phi trung binh",
    ]
    return any(p in flat for p in patterns)


def validate_unit_price_formula(sql: str, question: str) -> tuple[bool, str]:
    """Validate unit price SQL uses SUM(total)/SUM(quantity), NOT AVG(price).

    GIA BAN (unit price / average selling price) questions ask:
    "giá bán của X là bao nhiêu" -> AVG(total/quantity)
    "don gia trung binh" -> SUM(total)/NULLIF(SUM(quantity),0)

    WRONG: AVG(price), AVG(price_avg), AVG(unit_price)
    RIGHT: SUM(total) / NULLIF(SUM(quantity), 0)

    GIA VON (cost price) questions should use average_cost directly.
    WRONG: SUM(total)/SUM(quantity) for gia von
    RIGHT: AVG(average_cost)
    """
    flat = _no_accent(_normalize(question))

    # Skip if not a unit price question
    if not _is_unit_price_question(question):
        return True, ""

    sql_upper = sql.upper()

    # Check if SQL contains AVG(price) pattern (WRONG for unit price)
    has_avg_price = bool(re.search(r"\bAVG\s*\(\s*price", sql_upper, re.IGNORECASE))
    has_avg_unit_price = bool(re.search(r"\bAVG\s*\(\s*unit_price", sql_upper, re.IGNORECASE))
    has_avg_price_avg = bool(re.search(r"\bAVG\s*\(\s*price_avg", sql_upper, re.IGNORECASE))

    if has_avg_price or has_avg_unit_price or has_avg_price_avg:
        return False, (
            "GIA BAN phai tinh: SUM(total) / NULLIF(SUM(quantity), 0) AS don_gia. "
            "KHONG dung AVG(price) vi cot price la don gia tung dong, khong phai gia trung binh. "
            "Cong thuc dung: SELECT SUM(total) / NULLIF(SUM(quantity), 0) AS don_gia_trung_binh ..."
        )

    # Check if SQL contains the CORRECT formula
    has_sum_total = bool(re.search(r"\bSUM\s*\(\s*total\s*\)", sql_upper, re.IGNORECASE))
    has_sum_qty = bool(re.search(r"\bSUM\s*\(\s*quantity\s*\)", sql_upper, re.IGNORECASE))

    if has_sum_total and has_sum_qty:
        # Correct formula detected
        return True, ""

    return True, ""


_INTENT_METRIC_STOP_PHRASES_VALIDATOR: frozenset = frozenset({
    "số đơn", "số đơn hàng", "đơn hàng", "số lượng đơn",
    "doanh thu", "doanh số", "lợi nhuận",
    "sản phẩm bán", "khách hàng",
    "qua các tháng", "theo tháng", "từng tháng", "mỗi tháng",
    "qua các năm", "theo năm", "từng năm",
    "theo ngày", "từng ngày", "theo quý", "từng quý",
})

_STOP_WORDS_VALIDATOR: frozenset = frozenset({
    "đơn", "hàng", "đơn hàng", "tổng", "số", "bán", "hoàn thành",
    "tháng", "năm", "quý", "ngày",
    "khách hàng", "công ty", "sản phẩm", "danh mục",
    "bao", "nhiêu", "có", "của", "là",
    "top", "cao nhất", "nhiều nhất",
    "hoàn", "tính", "đã",
})

_STOP_SINGLETON_VALIDATOR: frozenset = frozenset({
    "so", "tong", "co", "cua", "la", "chi", "cau",
    "hien", "luc", "gi", "nao", "ai", "khong",
    "thang", "nam", "quy", "ngay", "tuan",
    "dau", "cuoi", "tat", "cac", "nhung",
    "ra", "vao", "len", "xuong", "khoi", "tai",
    "số", "lượng", "đơn", "số đơn", "đơn hàng",
    "doanh", "thu", "doanh thu", "doanh số",
})

# Legal-only customer phrases — never enforceable as customer filter
_LEGAL_ONLY_VALIDATOR: frozenset = frozenset({
    "cong ty", "cty", "tnhh", "co phan", "co",
    "jsc", "ltd", "company", "limited",
    "thuong mai", "dich vu", "ky thuat", "cong nghe",
    "san xuat", "hop tac", "xay dung", "dau tu",
    "cong ty tnhh", "cty tnhh",
    "thuong mai dich vu", "dich vu ky thuat",
    "ky thuat cong nghe", "cong nghe ky thuat",
    "san xuat va kinh doanh", "sx va kd",
    "viet nam",
})


def _is_legal_only_phrase(norm_phrase: str) -> bool:
    """Return True if the phrase is purely legal/common business tokens."""
    if not norm_phrase:
        return True
    norm = norm_phrase.strip()
    if not norm:
        return True
    if norm in _LEGAL_ONLY_VALIDATOR:
        return True
    # Check if all tokens are legal-only
    tokens = norm.split()
    has_distinctive = False
    legal_stop: frozenset = frozenset({
        "cong", "ty", "tnhh", "co", "jsc", "ltd", "company", "limited",
        "thuong", "mai", "dich", "vu", "ky", "thuat", "cong", "nghe",
        "san", "xuat", "hop", "tac", "xay", "dung", "dau", "tu",
        "viet", "nam",
    })
    for tok in tokens:
        if tok not in legal_stop:
            has_distinctive = True
            break
    return not has_distinctive

_TIME_LEAD_WORDS: tuple = ("thang", "nam", "quy", "ngay", "tuan")

_VAL_SQL_RE = re.compile(r"[‘’'']")
_VAL_LIKE_RE = re.compile(r"[%_\\]")


def _val_contains_sql_chars(val: str) -> bool:
    """Check if a value contains characters that could be SQL injection attempts."""
    return bool(_VAL_SQL_RE.search(val)) or bool(_VAL_LIKE_RE.search(val.replace("\\", "")))


def validate_resolved_filters(
    sql: str,
    question: str,
    resolved_filters: list,
) -> tuple[bool, str]:
    """Validate that resolved entity values are actually used in the SQL.

    Enforces high-confidence, meaningful filters. Fails on:
    - ENTITY_RESOLUTION_MISMATCH: Resolver matched wrong product (different model/code/ton)
    - RESOLVED_FILTER_COLUMN_MISMATCH: LLM used wrong column (e.g., part_description
      instead of leaf_category_name for "Con Đội")
    - Missing exact filter when resolver found exact match

    Silently passes for:
    - confidence < 0.90 (warning-level only)
    - raw_text that is a stopword or time token
    - raw_text that is an intent/metric phrase
    - single-token matches on broad categories
    - LEGAL-ONLY customer phrases
    - weak product matches
    """
    if not resolved_filters:
        return True, ""

    sql_upper = sql.upper()
    norm_question = _no_accent(_normalize(question))
    errors: list = []

    # ── CRITICAL: STRONG TOKEN MISMATCH CHECK ────────────────────────────────
    # Before validating anything, check if resolver matched wrong product.
    # This catches the case where user asks for "Con Đội 8 Tấn SATA 97804A"
    # but resolver matched "Con Đội 4 Tấn SATA 97802A" (wrong model).
    from app.entity_value_resolver import (
        extract_product_strong_tokens as _extract_strong,
        _validate_strong_token_match as _validate_strong,
    )

    user_strong_tokens = _extract_strong(norm_question)

    for f in resolved_filters:
        confidence = f.get("confidence", 0)
        role = f.get("role", "")
        col = f.get("column", "")
        raw = f.get("raw_text", "")
        value = f.get("value", "")
        phrase_type = f.get("phrase_type", "")

        # Only check high-confidence product filters
        if confidence < 0.90:
            continue

        # Check if this is a product filter
        is_product_filter = (
            role == "product" or
            col.lower() in ("part_description", "part_number", "product_description")
        )

        if not is_product_filter:
            continue

        # Only check if user phrase has strong tokens
        if not user_strong_tokens:
            continue

        # Validate strong token match
        is_valid, error_msg = _validate_strong(question, value)
        if not is_valid:
            errors.append(
                f"ENTITY_RESOLUTION_MISMATCH: "
                f"User asked for product with strong tokens {user_strong_tokens}, "
                f"but resolver matched '{value}' which does not contain all required tokens. "
                f"Reason: {error_msg}. "
                f"Do not use this resolved filter. Re-resolve using exact strong tokens."
            )
            # Mark this filter as invalid (will be removed from resolved_filters for SQL validation)
            f["_invalid"] = True

    # Remove invalid filters from resolved_filters for subsequent validation
    resolved_filters = [f for f in resolved_filters if not f.get("_invalid")]

    # Extract time numbers from question to avoid false enforcement
    time_pattern = re.compile(r"(thang|nam|quy|ngay)\s*(\d+)", re.IGNORECASE)
    time_numbers: set = set()
    for m in time_pattern.finditer(norm_question):
        time_numbers.add(m.group(2))

    for f in resolved_filters:
        # Skip filters marked as invalid by strong token mismatch check
        if f.get("_invalid"):
            continue

        col = f.get("column", "")
        value = f.get("value", "")
        role = f.get("role", "")
        raw = f.get("raw_text", "")
        confidence = f.get("confidence", 0)
        match_type = f.get("match_type", "")
        operator = f.get("operator", "=")
        source = f.get("source", "")

        if not col:
            continue

        # Skip low-confidence filters (< 0.90) — these are guidance only, not enforced
        if confidence < 0.90:
            continue

        # Skip if value looks like SQL injection attempt
        if _val_contains_sql_chars(value):
            continue

        # Skip if raw_text is a stopword
        norm_raw = _no_accent(_normalize(raw))
        if norm_raw in _STOP_WORDS_VALIDATOR or norm_raw in _STOP_SINGLETON_VALIDATOR:
            continue

        # Skip if raw_text matches an intent/metric phrase
        if norm_raw in _INTENT_METRIC_STOP_PHRASES_VALIDATOR:
            continue

        # ─── GUARD: order_system_type requires explicit trigger in question ─────────
        # Product phrases like "bulong din933 m8 20" should NOT produce
        # order_system_type filters. If such a filter exists without explicit
        # "order system type" trigger in the question, skip it.
        if col.lower() == "order_system_type":
            from app.entity_value_resolver import (
                _has_explicit_order_system_type_trigger as _has_ost_trigger,
                _has_product_technical_tokens as _has_prod_tokens,
            )
            if not _has_ost_trigger(question):
                # No explicit trigger — skip this filter
                continue

        # ─── NEW: Skip LEGAL-ONLY customer phrases ─────────────────────────────
        # "cong ty tnhh", "ky thuat", etc. are never enforceable
        if role == "customer":
            if _is_legal_only_phrase(norm_raw):
                continue
            # Also check if raw itself is in legal-only set
            if norm_raw in _LEGAL_ONLY_VALIDATOR:
                continue
            # ── Customer distinctive phrase validation ──────────────────────────
            # If user asked about a customer (e.g. "Nhat Tinh"), the matched value
            # MUST contain the distinctive phrase. Otherwise the match is wrong.
            # E.g. user: "cong ty tnhh ky thuat cong nghe nhat tinh"
            #      matched_value: "Cong Ty TNHH Van Viet Rico" -> WRONG
            #      distinctive = "nhat tinh" NOT in "cong ty tnhh van viet rico" -> reject
            # IMPORTANT: Extract distinctive from `raw` (the entity phrase actually matched),
            # NOT from the full question. "nhat tinh" is in raw_text, not the full question.
            from app.entity_value_resolver import (
                _extract_distinctive_phrase as _extract_dist,
                compact_for_search as _compact_for_search,
            )
            # Extract distinctive from the raw entity phrase, not the full question
            dist = _extract_dist(norm_raw)
            if dist:
                # Get matched value with accents stripped
                val_norm = _no_accent(_normalize(value))
                if dist not in val_norm:
                    # Also check compact form
                    distinct_compact = _compact_for_search(dist)
                    val_compact = _compact_for_search(val_norm)
                    if distinct_compact not in val_compact:
                        # Distinctive phrase from user not found in matched customer
                        # Don't enforce this wrong filter
                        continue

            # ── Product strong token validation ─────────────────────────────────
            # If user typed strong tokens (DIN code, size, product noun), the
            # matched product MUST share those tokens. Otherwise the match is wrong.
            # E.g. user: "bulong din933 m8 20"
            #      matched_value: "Tan Inox 316 DIN934 M12x1.25" -> WRONG
            #      strong tokens of user: "din933", "bulong", "m8", "20"
            #      strong tokens of match: "din934", "tan", "m12" -> mismatch
            if role == "product":
                from app.entity_value_resolver import (
                    extract_product_strong_tokens as _extract_strong,
                    _score_product_strong_tokens as _score_strong,
                )
                user_strong = _extract_strong(norm_question)
                if user_strong:
                    # Check if matched value has the user's strong tokens
                    cand_strong = _extract_strong(value)
                    score = _score_strong(user_strong, cand_strong)
                    if score == 0.0:
                        # Strong token mismatch — don't enforce this wrong filter
                        continue

        # Skip if raw_text is too short (< 3) and not brand/code/id exact match
        is_single = " " not in raw and len(raw) < 10
        if is_single and len(norm_raw) < 3:
            continue

        # Skip single-token category/product/customer matches (too broad to enforce)
        if is_single and role in ("category", "customer"):
            continue

        # Skip weak_fuzzy source
        if source == "weak_fuzzy":
            continue

        # Skip partial_filter_fallback source — these are guidance filters, not resolved matches
        if source == "partial_filter_fallback":
            continue

        col_upper = col.upper()
        norm_col = f"{col_upper}_NORM"
        compact_col = f"{col_upper}_COMPACT"

        # ─── CRITICAL: RESOLVED_FILTER_COLUMN_MISMATCH ─────────────────────────────
        # Check if LLM used the WRONG column for this value.
        # E.g., resolver selected leaf_category_name for "Con Đội", but SQL uses
        # part_description LIKE '%con đội%' instead. This is a mismatch.
        enforce = f.get("enforce", False)
        is_high_conf = confidence >= 0.95

        if enforce or is_high_conf:
            norm_col_expected = f.get("norm_column", f"{col_upper}_NORM").upper()
            norm_val_expected = _no_accent(value.lower())

            # For category/brand/customer/salesperson columns, check if ANY wrong column
            # is used for this entity value. We scan ALL LIKE patterns in the SQL
            # (not just those matching norm_val_expected).
            if role in ("category", "brand", "customer", "salesperson", "order"):
                # Find ALL LIKE patterns in the SQL
                all_like_pattern = re.compile(
                    r"(\w+)\s+LIKE\s+[LN]?['\"]([^'\"]+)['\"]",
                    re.IGNORECASE,
                )
                for like_match in all_like_pattern.finditer(sql):
                    actual_col = like_match.group(1).upper()
                    like_value_raw = like_match.group(2)

                    # Skip if this is the expected column
                    if actual_col == norm_col_expected or actual_col == col_upper:
                        continue

                    # For entity columns (category/brand/customer/salesperson),
                    # ANY use of part_description for this entity phrase is WRONG
                    if actual_col == "PART_DESCRIPTION" or actual_col == "PART_DESCRIPTION_NORM":
                        # Check if the raw LIKE value contains the user phrase
                        # (raw Vietnamese with accents like "Con Đội" or norm form like "con doi")
                        like_value_norm = _no_accent(like_value_raw.lower())
                        # Check if it contains the expected normalized value
                        if norm_val_expected in like_value_norm:
                            errors.append(
                                f"RESOLVED_FILTER_COLUMN_MISMATCH: "
                                f"User phrase '{raw}' (role={role}, conf={confidence:.2f}, enforce={enforce}) "
                                f"was resolved from REAL TABLE DATA to column '{col}' with filter: "
                                f"{norm_col_expected} LIKE '%{norm_val_expected}%'. "
                                f"But SQL used '{actual_col} LIKE '%{like_value_raw}%' instead, which is WRONG. "
                                f"For '{raw}', the system detected it belongs to '{col}', NOT part_description. "
                                f"Regenerate SQL using exactly: {norm_col_expected} LIKE '%{norm_val_expected}%'. "
                                f"Do NOT use part_description for this entity value."
                            )

        # ─── Check if column appears in SQL ──────────────────────────────────
        # (col_upper, norm_col, compact_col already defined above)

        # Check if column (or its _norm/_compact variant) appears in SQL.
        # The LLM may generate `brand_name_norm LIKE '%sata%'` instead of
        # `brand_name LIKE '%sata%'`. Both are valid uses of the entity column.
        norm_col = f"{col_upper}_NORM"
        compact_col = f"{col_upper}_COMPACT"
        col_pattern = rf"\b({re.escape(col_upper)}|{re.escape(norm_col)}|{re.escape(compact_col)})\b"
        if not re.search(col_pattern, sql_upper):
            errors.append(
                f"Resolver da xac dinh user nhap \"{raw}\" thuoc cot {col} "
                f"(role={role}, conf={confidence:.2f}), "
                f"nhung SQL khong su dung cot {col} (hoac {col}_norm / {col}_compact). "
                f"Phai them: AND {col}_norm LIKE '%{_no_accent(value.lower())}%'"
            )
            continue

        # For LIKE operator, also check the value appears in the LIKE clause.
        # The SQL may use the normalized form of the schema value (e.g. "Sata" -> "sata"),
        # so we check for both the raw value and the normalized value.
        if operator == "LIKE":
            val_upper = value.upper()
            val_norm = _no_accent(value.lower())
            like_pattern = re.compile(
                rf"LIKE\s+[LN]?['\"].*?({re.escape(val_upper)}|{re.escape(val_norm)}).*?['\"]",
                re.IGNORECASE,
            )
            if not like_pattern.search(sql):
                # Also accept LOWER() wrapped patterns
                lwr_pattern = re.compile(
                    rf"LIKE\s+[LN]?['\"]\s*%\s*({re.escape(val_upper)}|{re.escape(val_norm)})\s*%\s*['\"]",
                    re.IGNORECASE,
                )
                if not lwr_pattern.search(sql):
                    errors.append(
                        f"Resolver da xac dinh filter LIKE tren {col}={value}, "
                        f"nhung SQL khong co LIKE cho gia tri nay. "
                        f"Phai them: AND {col}_norm LIKE '%{val_norm}%'"
                    )

    if errors:
        return False, " | ".join(errors)
    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: CTE paid_orders missing total
# ─────────────────────────────────────────────────────────────────────────────

def validate_cte_paid_orders_missing_total(sql: str, question: str) -> tuple[bool, str]:
    flat = _no_accent(_normalize(question))
    is_revenue_q = any(kw in flat for kw in ["nhieu tien", "doanh thu", "doanh so", "tong tien", "nhieu nhat"])
    is_order_count_q = any(kw in flat for kw in ["nhieu don nhat", "top khach hang theo so don"])
    if is_order_count_q:
        return True, ""
    if not is_revenue_q:
        return True, ""

    idx = sql.upper().find("PAID_ORDERS AS (")
    if idx < 0:
        return True, ""

    # Check if CTE body exposes total
    body_start = idx + len("PAID_ORDERS AS (")
    depth = 1
    n = len(sql)
    pos = body_start
    while pos < n and depth > 0:
        if sql[pos] == "(":
            depth += 1
        elif sql[pos] == ")":
            depth -= 1
        pos += 1
    cte_body = sql[body_start:pos - 1].upper()
    from_idx = cte_body.find("FROM")
    select_text = cte_body[:from_idx] if from_idx >= 0 else cte_body
    has_total = bool(re.search(r"\bAS\s+(TOTAL|ORDER_TOTAL|REVENUE)\b", select_text, re.IGNORECASE)) or \
                bool(re.search(r"(?<![A-Z0-9_])(TOTAL|ORDER_TOTAL|REVENUE)\s*[,\s]", select_text))
    if has_total:
        return True, ""
    return False, (
        "CTE paid_orders khong co cot total. "
        "Voi cau hoi doanh thu: dung SQL truc tiep voi SUM(total), "
        "hoac neu dung CTE phai SELECT SUM(total) AS order_total ben trong."
    )


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Year filter
# ─────────────────────────────────────────────────────────────────────────────

def _infer_year_from_schema(schema: dict) -> str | None:
    date_range = schema.get("data_date_range", {})
    max_date = date_range.get("max", "")
    if max_date:
        m = re.match(r"(\d{4})-", str(max_date))
        if m:
            return m.group(1)
    return None


def validate_year_filter(sql: str, question: str, schema: dict) -> tuple[bool, str]:
    flat = _no_accent(_normalize(question))
    q_year_match = re.search(r"\b(nam|năm)\s*(\d{4})\b", flat)
    q_year = q_year_match.group(2) if q_year_match else None
    correct_year = _infer_year_from_schema(schema)

    sql_year = None
    if re.search(r"strftime\s*\(\s*['\"]%Y-%m['\"]", sql, re.IGNORECASE):
        m = re.search(r"strftime\s*\(\s*['\"]%Y-%m['\"]\s*,\s*\w+\s*\)\s*=\s*['\"](\d{4})-", sql, re.IGNORECASE)
        if m:
            sql_year = m.group(1)
    elif re.search(r"strftime\s*\(\s*['\"]%Y['\"]", sql, re.IGNORECASE):
        m = re.search(r"strftime\s*\(\s*['\"]%Y['\"]\s*,\s*\w+\s*\)\s*=\s*['\"](\d{4})", sql, re.IGNORECASE)
        if m:
            sql_year = m.group(1)

    if q_year and sql_year and q_year != sql_year:
        return False, f"Cau hoi co 'nam {q_year}' nhung SQL co nam {sql_year}."
    if not q_year and sql_year and correct_year and sql_year != correct_year:
        return False, f"Cau hoi 'thang X' (khong noi nam) nhung SQL co nam {sql_year}. Du lieu co nam {correct_year}."
    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: SQL syntax basics
# ─────────────────────────────────────────────────────────────────────────────

def validate_syntax(sql: str, question: str, schema: dict) -> tuple[bool, str]:
    if re.search(r"\bWHERE\s+(?:GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT|;|\s*$)", sql, re.IGNORECASE):
        return False, "SQL syntax error: empty WHERE clause."
    if re.search(r"\bHAVING\s+(?:GROUP\s+BY|ORDER\s+BY|LIMIT|;|\s*$)", sql, re.IGNORECASE):
        return False, "SQL syntax error: empty HAVING clause."
    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# Auto-fix helpers
# ─────────────────────────────────────────────────────────────────────────────

def fix_product_list_columns(sql: str, question: str, schema: dict) -> str:
    if not _is_product_list_question(question):
        return sql
    if not schema:
        return sql

    sem = schema.get("semantic_roles", {})
    prod = sem.get("product", {})
    if not prod:
        return sql

    id_cols = prod.get("id_columns", [])
    code_cols = prod.get("code_columns", [])
    name_cols = prod.get("name_columns", [])
    extra_patterns = ["part_number", "product_number", "item_number", "product_code", "item_code", "sku"]
    for col in prod.get("columns", []):
        if any(pat in col.lower() for pat in extra_patterns) and col not in code_cols:
            code_cols.append(col)

    all_role_cols = id_cols + code_cols + name_cols
    if not all_role_cols:
        return sql

    sel_match = re.search(r"\b(SELECT\s+DISTINCT\s+)(.+?)(\s+FROM\b)", sql, re.IGNORECASE | re.DOTALL)
    if not sel_match:
        return sql

    existing = sel_match.group(2).upper()
    cols_to_add = [c for c in all_role_cols
                   if c.upper() not in existing
                   and f'"{c.upper()}"' not in existing
                   and f'`{c.upper()}`' not in existing]
    if not cols_to_add:
        return sql

    new_sel = sel_match.group(1) + sel_match.group(2).rstrip() + ", " + ", ".join(cols_to_add) + " " + sel_match.group(3)
    return sql[:sel_match.start()] + new_sel + sql[sel_match.end():]


def auto_fix_year(sql: str, question: str, schema: dict) -> str:
    flat = _no_accent(_normalize(question))
    if re.search(r"\b(nam|năm)\s*\d{4}\b", flat):
        return sql
    correct_year = _infer_year_from_schema(schema)
    if not correct_year:
        return sql

    def replace_yyyymm(m):
        old_date = m.group(1)
        old_year = old_date[:4]
        return f"= '{correct_year + old_date[4:]}'" if old_year != correct_year else f"= '{old_date}'"

    fixed = re.sub(r"=\s*'(\d{4}-\d{2})'", replace_yyyymm, sql, flags=re.IGNORECASE)

    def replace_yyyy(m):
        old_year = m.group(1)
        return f"= '{correct_year}'" if old_year != correct_year else f"= '{old_year}'"

    fixed = re.sub(r"=\s*'(\d{4})'(?!\d)", replace_yyyy, fixed, flags=re.IGNORECASE)
    return fixed


def ensure_completed_status(sql: str, schema: dict) -> str:
    completed_rule = _get_completed_rule(schema)
    if not completed_rule:
        return sql
    status_col = completed_rule.get("status_column")
    completed_vals = completed_rule.get("completed_values", [])
    if not status_col or not completed_vals:
        return sql
    if _has_status_filter(sql, status_col):
        return sql

    completed_val = completed_vals[0]
    filter_str = f"{status_col} = {completed_val}"

    if re.search(r"\bWHERE\b", sql.upper()):
        insert_pos = len(sql)
        for kw in ["GROUP BY", "HAVING", "ORDER BY", "LIMIT", ";"]:
            m = re.search(rf"\b{kw}\b", sql.upper())
            if m:
                insert_pos = min(insert_pos, m.start())
        return sql[:insert_pos].rstrip() + f" AND {filter_str} " + sql[insert_pos:]
    else:
        from_match = re.search(r"\bFROM\b", sql.upper())
        if from_match:
            insert_pos = len(sql)
            for kw in ["WHERE", "GROUP BY", "HAVING", "ORDER BY", "LIMIT"]:
                m = re.search(rf"\b{kw}\b", sql.upper())
                if m:
                    insert_pos = min(insert_pos, m.start())
            return sql[:insert_pos].rstrip() + f" WHERE {filter_str} " + sql[insert_pos:]
    return sql


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Time series subquery must expose date column
# ─────────────────────────────────────────────────────────────────────────────

def _is_time_series_question(q: str) -> bool:
    """Detect if question asks for time series (monthly/quarterly/yearly breakdown).

    Only treats as time-series if user explicitly asks for grouping over time.
    Single-period filter phrases are NOT time-series (e.g. "tháng 3", "tháng 3/2026").

    Time-series trigger phrases:
    - "qua các tháng" / "theo tháng" / "từng tháng" / "mỗi tháng"
    - "qua các năm" / "theo năm" / "từng năm"
    - "theo ngày" / "từng ngày"
    - "theo quý" / "từng quý"
    - "qua từng tháng" / "theo từng tháng"
    """
    flat = _no_accent(_normalize(q))
    # Only explicit time-series grouping phrases trigger this.
    # The key distinction: time-series phrases have "thang/nam/quy/ngay" WITHOUT a number
    # immediately following (after optional whitespace). Single-period "thang 3" has a number.
    #
    # Time-series: "theo thang", "tung thang", "moi thang", "hang thang" (no number after)
    # NOT time-series: "thang 3", "thang 3/2026", "theo thang 3" (number after "thang")
    #
    # Strategy: look for time word (thang/nam/quy/ngay) followed by whitespace+digits.
    # If found -> single period. Otherwise -> check for time-series phrases.
    single_period_pattern = re.compile(
        r"\b(thang|nam|quy|ngay|tuan)\s*\d",
        re.IGNORECASE
    )
    if single_period_pattern.search(flat):
        # Has "thang 3" or "nam 2026" pattern — NOT time-series
        return False

    # Now check for explicit time-series phrases
    # These are meaningful ONLY when NOT followed by a number
    time_series_patterns = [
        # "every X" patterns
        r"\bhang\s+thang\b",   # hàng tháng (every month)
        r"\bhang\s+quy\b",   # hàng quý (every quarter)
        r"\bhang\s+nam\b",   # hàng năm (every year)
        # "each/per" patterns
        r"\bmoi\s+thang\b",  # mỗi tháng (each month)
        r"\bmoi\s+quy\b",    # mỗi quý (each quarter)
        r"\bmoi\s+nam\b",    # mỗi năm (each year)
        # "through each" patterns
        r"\btung\s+thang\b",  # từng tháng (through each month)
        r"\btung\s+quy\b",   # từng quý
        r"\btung\s+nam\b",   # từng năm
        # "through all" patterns
        r"\bqua\s+cac\s+thang\b",  # qua các tháng (through all months)
        r"\bqua\s+cac\s+nam\b",   # qua các năm
        r"\bqua\s+tung\s+thang\b",
        r"\btheo\s+tung\s+thang\b",
        # "by" patterns (with explicit grouping intent)
        r"\btheo\s+thang\b",   # theo tháng (by month — grouping intent)
        r"\btheo\s+quy\b",    # theo quý
        r"\btheo\s+nam\b",   # theo năm
        r"\btheo\s+ngay\b",  # theo ngày
        r"\btheo\s+tung\s+ngay\b",
    ]
    for p in time_series_patterns:
        if re.search(p, flat, re.IGNORECASE):
            return True
    return False


def _get_date_col_from_schema(schema: dict) -> str | None:
    """Get primary date column from schema."""
    sem = schema.get("semantic_roles", {})
    date_info = sem.get("date", {})
    col = date_info.get("primary_date_column")
    if col:
        return col
    # Try field_catalog
    fc = schema.get("field_catalog", {})
    for col_name, info in fc.items():
        col_type = info.get("inferred_type", "")
        if "date" in col_type.lower() or "timestamp" in col_type.lower():
            return col_name
    # Try columns
    for col in schema.get("columns", []):
        col_type = col.get("inferred_type", "")
        if "date" in col_type.lower() or "timestamp" in col_type.lower():
            return col.get("name")
    return None


def validate_time_series_subquery(sql: str, question: str, schema: dict) -> tuple[bool, str]:
    """Validate that time series SQL exposes the date column in subquery.

    Only applies when:
    1. Question IS a time-series question (explicit "qua các tháng" / "theo tháng" etc.)
    2. SQL uses strftime on a date column in the outer query
    3. SQL has GROUP BY a time period (month/quarter/year)
    4. SQL is a subquery pattern

    Single-month filter questions ("tháng 3", "tháng 3/2026") do NOT trigger this
    validator because they don't ask for time-series grouping.
    """
    if not _is_time_series_question(question):
        return True, ""

    sql_up = sql.upper()

    # Check if this is a subquery pattern
    has_subquery = bool(re.search(r"\bSELECT\b.*?\bFROM\s*\(\s*\bSELECT\b", sql, re.IGNORECASE | re.DOTALL))
    if not has_subquery:
        return True, ""

    # Check if outer query references a date column via strftime
    outer_date_match = re.search(
        r"STRFTIME\s*\(\s*['\"][^'\"]*['\"]\s*,\s*(\w+)\s*\)",
        sql, re.IGNORECASE
    )
    if not outer_date_match:
        return True, ""

    # CRITICAL: Only validate if SQL also has GROUP BY a time period.
    # Single-month filter SQL uses strftime in WHERE, not in SELECT with GROUP BY.
    # E.g. "WHERE strftime('%Y-%m', order_date) = '2026-03'" does NOT need
    # the subquery to expose order_date.
    has_group_by_period = bool(re.search(
        r"\bGROUP\s+BY\s+(?:strftime\s*\([^)]+\)|[\w]+\s+AS\s+\w+|\w+)",
        sql, re.IGNORECASE
    ))
    if not has_group_by_period:
        # SQL uses strftime in WHERE or ORDER BY, not as a grouping dimension.
        # This is fine for single-period queries.
        return True, ""

    outer_date_col = outer_date_match.group(1).lower()

    # Get date column from schema if available
    schema_date_col = _get_date_col_from_schema(schema)
    if schema_date_col:
        schema_date_col = schema_date_col.lower()

    # Find the subquery SELECT list
    subq_match = re.search(
        r"\bFROM\s*\(\s*SELECT\s+(.+?)\s+FROM\b",
        sql, re.IGNORECASE | re.DOTALL
    )
    if not subq_match:
        # Try another pattern
        subq_match = re.search(
            r"\bSELECT\b.*?\bFROM\s*\(\s*\bSELECT\s+(.+?)\s+FROM\b",
            sql, re.IGNORECASE | re.DOTALL
        )
    if not subq_match:
        return True, ""

    subq_select = subq_match.group(1).lower()

    # Check if subquery exposes the date column (as alias or direct)
    # Patterns: "order_date", "MIN(order_date) AS order_date", "order_date AS ..."
    date_exposed = False
    if outer_date_col in subq_select:
        date_exposed = True
    elif schema_date_col and schema_date_col in subq_select:
        date_exposed = True
    elif re.search(rf"\bMIN\s*\(\s*{re.escape(outer_date_col)}\s*\)", sql, re.IGNORECASE):
        date_exposed = True
    elif re.search(rf"\bMIN\s*\(\s*{re.escape(schema_date_col or outer_date_col)}\s*\)", sql, re.IGNORECASE):
        date_exposed = True

    if not date_exposed:
        date_name = schema_date_col or outer_date_col
        return False, (
            f"Outer query uses strftime({date_name}) but subquery does not expose {date_name}. "
            f"Add MIN({date_name}) AS {date_name} to subquery SELECT. "
            f"Example: SELECT order_id, MIN({date_name}) AS {date_name} FROM ... GROUP BY order_id."
        )

    return True, ""


def strip_status_for_neutral(sql: str, question: str, schema: dict) -> str:
    if _is_zero_value_question(question):
        return sql
    q = _normalize(question)
    if not (_is_neutral_entity_list(q) or _is_status_breakdown(q)):
        return sql
    status_col = _get_status_column(schema)
    if not status_col or not _has_status_filter(sql, status_col):
        return sql

    s = re.sub(rf"\bAND\s+{re.escape(status_col)}\s*=\s*\d+", "", sql, flags=re.IGNORECASE)
    s = re.sub(rf"{re.escape(status_col)}\s*=\s*\d+\s+AND\b", "", s, flags=re.IGNORECASE)
    s = re.sub(rf"WHERE\s+{re.escape(status_col)}\s*=\s*\d+", "WHERE", s, flags=re.IGNORECASE)
    s = re.sub(r"\bWHERE\s+AND\b", "WHERE", s, flags=re.IGNORECASE)
    s = re.sub(r"\bWHERE\s+(GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT|;)", r"\1", s, flags=re.IGNORECASE).rstrip()
    s = re.sub(r"\bWHERE\s*$", "", s, flags=re.IGNORECASE).rstrip()
    return s.rstrip(";").rstrip()


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Full product match must NOT split into multiple LIKE tokens
# ─────────────────────────────────────────────────────────────────────────────

def _is_full_product_resolved(resolved_filters: list | None) -> tuple[bool, str | None, str | None]:
    """Check if any resolved entity is a full product phrase that should not be split.

    Returns (is_full_product, matched_value, column) if matched.
    """
    if not resolved_filters:
        return False, None, None

    for f in resolved_filters:
        confidence = f.get("confidence", 0)
        if confidence < 0.85:
            continue
        match_type = f.get("match_type", "")
        col = f.get("column", "") or f.get("matched_column", "")
        role = f.get("role", "") or f.get("semantic_role", "")
        value = f.get("value", "") or f.get("matched_value", "")
        phrase_type = f.get("phrase_type", "")

        # Full product: match_type is 'phrase' or 'exact' on part_description
        # or phrase_type is 'full_product'
        is_full_product_col = col.lower() in ("part_description", "product_description")
        is_full_product_match = (
            is_full_product_col and
            match_type in ("exact", "phrase") and
            len(value.split()) >= 3
        )
        if phrase_type == "full_product":
            is_full_product_match = True
            if not value:
                value = f.get("raw_text", "")

        if is_full_product_match and value and len(value.split()) >= 2:
            return True, value, col

    return False, None, None


def validate_full_product_no_split(
    sql: str,
    resolved_filters: list | None,
) -> tuple[bool, str]:
    """Validate that full product phrases are NOT split into multiple LIKE tokens.

    E.g., if resolver matched "Con Đội 4 Tấn SATA 97802A", SQL must use:
        part_description LIKE '%Con Đội 4 Tấn SATA 97802A%'
    NOT:
        part_description LIKE '%Con Đội%' AND part_description LIKE '%4 Tấn%' AND ...

    Only triggers when a full product was resolved with high confidence.
    Token-based LIKE is ONLY allowed as fallback when no clear full product match exists.
    """
    is_full, matched_value, col = _is_full_product_resolved(resolved_filters)
    if not is_full or not matched_value:
        return True, ""

    sql_upper = sql.upper()

    # Count LIKE patterns on the matched column
    col_pattern = rf"\b{re.escape(col)}\s+LIKE\b"
    like_matches = list(re.finditer(col_pattern, sql, re.IGNORECASE))

    if len(like_matches) <= 1:
        # 0 or 1 LIKE on the column — this is fine (full phrase)
        return True, ""

    # Multiple LIKE patterns on the same column — check if they're splitting the product
    # Extract the literal values from each LIKE
    like_values: list[str] = []
    for m in like_matches:
        # Find the LIKE literal
        like_literal_pattern = rf"\bLIKE\s+[LN]?['\"]([^'\"]+)['\"]"
        for lit_match in re.finditer(like_literal_pattern, sql[m.start():m.start()+200], re.IGNORECASE):
            lit = lit_match.group(1)
            lit_clean = lit.replace("%", "").replace("_", "").strip()
            if lit_clean:
                like_values.append(lit_clean)

    # If multiple LIKE values exist, check if the original matched_value
    # appears as a contiguous substring in any of them.
    # We check: does the FULL matched_value appear as a substring of at least one
    # LIKE literal? If yes -> not fragmented (the full phrase is present).
    # If the matched_value does NOT appear in ANY single LIKE value, and there are
    # 2+ separate LIKE values, then the product is FRAGMENTED.
    like_values_stripped = list(dict.fromkeys(
        lv.replace("%", "").replace("_", "").strip()
        for lv in like_values
    ))
    if len(like_values_stripped) >= 2:
        norm_matched = matched_value.lower().strip()
        # Check if the full matched_value appears as a substring of at least one LIKE literal
        is_fragmented = True
        for lv in like_values_stripped:
            lv_norm = lv.lower().strip()
            # Full product must appear as a substring of the LIKE literal
            # (LIKE '%Con Doi 4 Tan SATA 97802A%' contains the full product)
            # Split tokens do NOT contain the full product
            if lv_norm and norm_matched in lv_norm:
                is_fragmented = False
                break

        if is_fragmented:
            return False, (
                f"FULL_PRODUCT_SPLIT_ERROR: "
                f"Entity resolver matched full product '{matched_value}' from column '{col}', "
                f"but SQL split it into {len(like_values_stripped)} separate LIKE tokens: {like_values_stripped}. "
                f"Must use the FULL matched phrase as ONE contiguous LIKE clause: "
                f"WHERE {col}_norm LIKE '%{matched_value}%'. "
                f"Do NOT split full product into multiple LIKE tokens."
            )

    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Entity consistency — resolved entities must match SQL filters
# ─────────────────────────────────────────────────────────────────────────────

def validate_entity_consistency(
    sql: str,
    resolved_filters: list | None,
) -> tuple[bool, str]:
    """Validate that high-confidence resolved entities are used in the SQL.

    If the resolver matched an entity (brand/category/customer) with high confidence,
    the SQL must actually use that entity's column for filtering.
    """
    if not resolved_filters:
        return True, ""

    sql_upper = sql.upper()
    errors: list[str] = []

    for f in resolved_filters:
        confidence = f.get("confidence", 0)
        if confidence < 0.92:
            continue

        col = f.get("column", "") or f.get("matched_column", "")
        role = f.get("role", "") or f.get("semantic_role", "")
        value = f.get("value", "") or f.get("matched_value", "")
        raw = f.get("raw_text", "")
        source = f.get("source", "")

        if not col or not value:
            continue

        if source in ("weak_fuzzy", "partial_filter_fallback"):
            continue

        # Skip single-token brand/category matches
        if " " not in raw and len(raw) < 3:
            continue

        # Check if the column appears in the SQL
        col_upper = col.upper()
        col_norm = f"{col_upper}_NORM"
        col_compact = f"{col_upper}_COMPACT"

        col_pattern = rf"\b({re.escape(col_upper)}|{re.escape(col_norm)}|{re.escape(col_compact)})\b"
        if not re.search(col_pattern, sql_upper):
            # Check if the value appears in any LIKE clause (even on wrong column)
            # This is a stronger mismatch
            like_pattern = re.compile(
                r"(\w+)\s+LIKE\s+[LN]?['\"]([^'\"]+)['\"]",
                re.IGNORECASE,
            )
            for match in like_pattern.finditer(sql):
                actual_col = match.group(1).upper()
                like_val = match.group(2).lower()

                # If value appears on a different column (e.g., part_description instead of brand_name)
                # and this entity is brand/category, it's a mismatch
                if role in ("brand", "category") and actual_col not in (col_upper, col_norm, col_compact):
                    val_norm = value.lower()
                    if val_norm in like_val or like_val in val_norm:
                        errors.append(
                            f"ENTITY_COLUMN_MISMATCH: "
                            f"Entity '{raw}' (role={role}, col={col}, conf={confidence:.2f}) "
                            f"was resolved to column '{col}', "
                            f"but SQL filters using '{actual_col}' instead. "
                            f"Regenerate SQL using: {col_norm} LIKE '%{value}%'."
                        )

    if errors:
        return False, " | ".join(errors)
    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR: Mandatory rules consistency check
# ─────────────────────────────────────────────────────────────────────────────

def validate_mandatory_rules_consistency(
    sql: str,
    question: str,
    mandatory_rules: list | None,
    schema: dict,
) -> tuple[bool, str]:
    """Validate that mandatory business rules are applied in the SQL.

    This checks the rules from mandatory_rules.py that were injected into the prompt.
    Each rule has a specific validation check.
    """
    if not mandatory_rules:
        return True, ""

    errors: list[str] = []
    sql_upper = sql.upper()
    flat_q = _no_accent(_normalize(question))

    for rule in mandatory_rules:
        code = rule.code

        if code == "COMPLETED_ORDER_REQUIRED":
            # Must have line_status = 294 for business metrics
            # Only check if question is a business metric
            biz_keywords = ["doanh thu", "doanh so", "loi nhuan", "so don", "ban chay",
                           "top khach", "top san pham", "so luong ban"]
            if not any(kw in flat_q for kw in biz_keywords):
                continue

            status_col = _get_status_column(schema)
            if status_col and not _has_status_filter(sql, status_col):
                errors.append(
                    f"MANDATORY_RULE [{code}]: "
                    f"Câu hỏi yêu cầu chỉ số kinh doanh nhưng SQL thiếu "
                    f"WHERE {status_col} = 294. "
                    f"Phải thêm: AND {status_col} = 294."
                )

        elif code == "ORDER_COUNT_SUBQUERY":
            # Must use subquery with GROUP BY HAVING SUM(total) > 0
            if _has_simple_count_distinct(sql_upper):
                errors.append(
                    f"MANDATORY_RULE [{code}]: "
                    f"Không được dùng COUNT(DISTINCT order_id). "
                    f"Phải dùng: SELECT COUNT(*) FROM (SELECT order_id ... "
                    f"GROUP BY order_id HAVING SUM(total) > 0) t."
                )

        elif code == "EXCLUDE_ZERO_VALUE_ORDERS":
            # Must have HAVING SUM(total) > 0 for business metrics
            biz_keywords = ["doanh thu", "so don", "ban chay", "top khach", "top san pham"]
            if any(kw in flat_q for kw in biz_keywords):
                if not re.search(r"\bHAVING\b", sql_upper):
                    errors.append(
                        f"MANDATORY_RULE [{code}]: "
                        f"Câu hỏi yêu cầu chỉ số kinh doanh mặc định phải loại đơn 0đ. "
                        f"Phải có HAVING SUM(total) > 0."
                    )

        elif code == "REVENUE_USES_TOTAL":
            # Revenue must use SUM(total), not SUM(quantity)
            has_sum_total = bool(re.search(r"\bSUM\s*\(\s*total\s*\)", sql_upper, re.IGNORECASE))
            has_sum_qty = bool(re.search(r"\bSUM\s*\(\s*quantity\s*\)", sql_upper, re.IGNORECASE))
            if has_sum_qty and not has_sum_total:
                errors.append(
                    f"MANDATORY_RULE [{code}]: "
                    f"Doanh thu phải dùng SUM(total), không dùng SUM(quantity)."
                )

        elif code == "BEST_SELLING_USES_QUANTITY":
            # Best-selling must use SUM(quantity), not SUM(total) for ranking
            has_sum_total = bool(re.search(r"\bSUM\s*\(\s*total\s*\)", sql_upper, re.IGNORECASE))
            has_sum_qty = bool(re.search(r"\bSUM\s*\(\s*quantity\s*\)", sql_upper, re.IGNORECASE))
            if has_sum_total and not has_sum_qty:
                # Check if total is used in ORDER BY (wrong for best-selling)
                has_order_by_total = bool(re.search(
                    r"\bORDER\s+BY\b[^;]*SUM\s*\(\s*total\s*\)",
                    sql_upper, re.IGNORECASE
                ))
                if has_order_by_total:
                    errors.append(
                        f"MANDATORY_RULE [{code}]: "
                        f"Bán chạy phải dùng SUM(quantity) để xếp hạng, không dùng SUM(total)."
                    )

        elif code == "LIST_REQUIRES_DISTINCT":
            # List questions must have DISTINCT or GROUP BY
            if not _has_distinct(sql) and not _has_group_by(sql):
                errors.append(
                    f"MANDATORY_RULE [{code}]: "
                    f"Câu hỏi danh sách phải có SELECT DISTINCT hoặc GROUP BY."
                )

        elif code == "RANKING_REQUIRES_LIMIT":
            # Ranking questions must have LIMIT
            if not _has_limit(sql):
                errors.append(
                    f"MANDATORY_RULE [{code}]: "
                    f"Câu hỏi xếp hạng phải có LIMIT."
                )

    if errors:
        return False, " | ".join(errors)
    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# Master validator
# ─────────────────────────────────────────────────────────────────────────────

def _get_norm_col_from_sql(sql: str) -> list[str]:
    """Extract all _norm and _compact column references from SQL."""
    return re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*(?:_norm|_compact))\b", sql)


def validate_sql_columns_exist(
    sql: str,
    question: str,
    schema: dict,
) -> tuple[bool, str]:
    """Validate that _norm/_compact columns used in SQL actually exist in the SQLite table.

    If a _norm column is referenced in SQL but doesn't exist in the table:
    1. Attempt to call ensure_normalized_columns to create it
    2. If still missing, return ERROR: MISSING_NORMALIZED_COLUMN

    This prevents raw SQLite "no such column" errors.
    """
    norm_cols = _get_norm_col_from_sql(sql)
    if not norm_cols:
        return True, ""

    # Extract table name from SQL
    table_match = re.search(r"\bFROM\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", sql, re.IGNORECASE)
    if not table_match:
        return True, ""

    table_name = table_match.group(1)

    try:
        from app.db_engine import get_existing_columns, ensure_normalized_columns
        existing = get_existing_columns(table_name)
        missing = [c for c in norm_cols if c.upper() not in {ec.upper() for ec in existing}]

        if not missing:
            return True, ""

        # Try to create missing normalized columns
        ok, err = ensure_normalized_columns(table_name)
        if not ok:
            return False, (
                f"ERROR: MISSING_NORMALIZED_COLUMN - {missing[0]} chua ton tai trong SQLite. "
                f"_can not tao cot: {err}. Can re-analyze/reload bang."
            )

        # Re-check after migration
        existing2 = get_existing_columns(table_name)
        still_missing = [c for c in missing if c.upper() not in {ec.upper() for ec in existing2}]
        if still_missing:
            return False, (
                f"ERROR: MISSING_NORMALIZED_COLUMN - cac cot sau chua ton tai: {still_missing}. "
                f"Can re-analyze/reload bang '{table_name}'."
            )

        return True, ""
    except Exception as e:
        logger.error(f"validate_sql_columns_exist error: {e}")
        return False, f"ERROR: MISSING_NORMALIZED_COLUMN - kiem tra cot that bai: {e}"


def validate_normalized_literals(sql: str, question: str, schema: dict = None) -> tuple[bool, str]:
    """Verify that any filter on a _norm or _compact column uses normalized literals."""
    # Find all patterns: column_name (=|LIKE|!=|<>) 'value'
    pattern = re.compile(
        r"\b([a-zA-Z_][a-zA-Z0-9_]*(?:_norm|_compact))\s*(=|LIKE|!=|<>)\s*'([^']*)'",
        re.IGNORECASE
    )
    
    from app.text_normalizer import compact_for_search
    
    for match in pattern.finditer(sql):
        col = match.group(1)
        val = match.group(3)
        
        # Determine appropriate normalization
        if col.lower().endswith("_compact"):
            val_clean = val.replace("%", "")
            if compact_for_search(val_clean) != val_clean:
                return False, (
                    f"Literal '{val}' on compact column '{col}' is not normalized. "
                    f"Must be fully lowercase, no accents, and no separators."
                )
        else:
            val_clean = val.replace("%", "")
            if normalize_for_search(val_clean) != val_clean:
                return False, (
                    f"Literal '{val}' on normalized column '{col}' is not normalized. "
                    f"Must be fully lowercase and without accents."
                )
                
    # Also check IN clause
    in_pattern = re.compile(
        r"\b([a-zA-Z_][a-zA-Z0-9_]*(?:_norm|_compact))\s*IN\s*\(([^)]+)\)",
        re.IGNORECASE
    )
    for match in in_pattern.finditer(sql):
        col = match.group(1)
        in_vals_str = match.group(2)
        
        val_pattern = re.compile(r"'([^']*)'")
        for val_match in val_pattern.finditer(in_vals_str):
            val = val_match.group(1)
            if col.lower().endswith("_compact"):
                if compact_for_search(val) != val:
                    return False, (
                        f"Literal '{val}' in IN clause on compact column '{col}' is not normalized. "
                        f"Must be fully lowercase, no accents, and no separators."
                    )
            else:
                if normalize_for_search(val) != val:
                    return False, (
                        f"Literal '{val}' in IN clause on normalized column '{col}' is not normalized. "
                        f"Must be fully lowercase and without accents."
                    )
                    
    return True, ""


def validate_single_month_no_group_by(sql: str, question: str, schema: dict = None) -> tuple[bool, str]:
    """Verify that a specific single month query does not incorrectly GROUP BY month/time period."""
    flat_q = _no_accent(_normalize(question))
    
    # Check if it asks for a specific month number (e.g. "tháng 1")
    has_month_num = bool(re.search(r"\b(thang|tháng)\s*\d+", flat_q, re.IGNORECASE))
    
    # It must NOT be a time-series/time-breakdown question
    if has_month_num and not _is_time_series_question(question):
        sql_up = sql.upper()
        gb_match = re.search(r"\bGROUP\s+BY\s+(.+?)(?:\s+HAVING|\s+ORDER|\s+LIMIT|;|$)", sql_up)
        if gb_match:
            gb_cols = gb_match.group(1).strip()
            date_terms = ["STRFTIME", "DATE", "THANG", "MONTH", "NAM", "YEAR", "NGAY", "DAY", "QUY", "QUARTER"]
            for term in date_terms:
                if term in gb_cols:
                    if "ORDER_ID" in gb_cols:
                        continue
                    return False, (
                        "SINGLE_PERIOD_GROUP_BY_ERROR: "
                        f"Cau hoi yeu cau thong ke cho mot thang cu the ('{question}'), "
                        f"SQL khong duoc GROUP BY theo thoi gian ({gb_cols}). "
                        "Hay bo GROUP BY theo thang/nam va SELECT truc tiep."
                    )
    return True, ""


def normalize_literal_value(col_name: str, val: str) -> str:
    """Helper to normalize a literal value preserving the wildcards %."""
    from app.text_normalizer import compact_for_search
    col_lower = col_name.lower()
    if col_lower.endswith("_compact"):
        parts = val.split("%")
        compacted_parts = [compact_for_search(p) for p in parts]
        return "%".join(compacted_parts)
    else:
        parts = val.split("%")
        normalized_parts = [normalize_for_search(p) for p in parts]
        return "%".join(normalized_parts)


def auto_fix_normalized_literals(sql: str) -> str:
    """Automatically normalize literal values in _norm and _compact column filters."""
    # 1. Handle operator filters: column (=|LIKE|!=|<>) 'value'
    pattern_eq_like = re.compile(
        r"\b([a-zA-Z_][a-zA-Z0-9_]*(?:_norm|_compact))\s*(=|LIKE|!=|<>)\s*'([^']*)'",
        re.IGNORECASE
    )
    
    def replace_eq_like(match):
        col_name = match.group(1)
        operator = match.group(2)
        val = match.group(3)
        fixed_val = normalize_literal_value(col_name, val)
        return f"{col_name} {operator} '{fixed_val}'"
        
    fixed_sql = pattern_eq_like.sub(replace_eq_like, sql)
    
    # 2. Handle IN ('val1', 'val2', ...)
    pattern_in = re.compile(
        r"\b([a-zA-Z_][a-zA-Z0-9_]*(?:_norm|_compact))\s*IN\s*\(([^)]+)\)",
        re.IGNORECASE
    )
    
    def replace_in(match):
        col_name = match.group(1)
        in_values_str = match.group(2)
        val_pattern = re.compile(r"'([^']*)'")
        
        def replace_val(val_match):
            val = val_match.group(1)
            fixed_val = normalize_literal_value(col_name, val)
            return f"'{fixed_val}'"
            
        fixed_in_values = val_pattern.sub(replace_val, in_values_str)
        return f"{col_name} IN ({fixed_in_values})"
        
    fixed_sql = pattern_in.sub(replace_in, fixed_sql)
    return fixed_sql


def validate_sql_semantics(
    sql: str,
    question: str,
    schema: dict,
    resolved_filters: list | None = None,
    schema_context=None,
    mandatory_rules: list | None = None,
) -> tuple[bool, list[str]]:
    """Run all validators. All rules come from schema business_rules.

    Args:
        resolved_filters: Optional list of resolved entity filters from entity_value_resolver.
            If provided, also runs validate_resolved_filters.
        schema_context: Optional SchemaContext object from schema_context_retriever.
        mandatory_rules: Optional list of MandatoryRule objects from mandatory_rules.py.
    """
    validators = [
        ("entity_list", validate_entity_list),
        ("entity_list_distinct", validate_entity_list_distinct),
        ("customer_list_output", validate_customer_list_output),
        ("product_list_columns", validate_product_list_columns),
        ("ranking", validate_ranking),
        ("completed_status", validate_completed_status),
        ("status_breakdown", validate_status_breakdown),
        ("zero_value_orders", validate_zero_value_orders),
        ("zero_value_order_count", validate_zero_value_order_count),
        ("cte_paid_orders_missing_total", validate_cte_paid_orders_missing_total),
        ("semantic_roles", validate_semantic_roles),
        ("year_filter", validate_year_filter),
        ("time_series_subquery", validate_time_series_subquery),
        ("sql_columns_exist", validate_sql_columns_exist),
        ("unit_price_formula", validate_unit_price_formula),
        ("normalized_literals", validate_normalized_literals),
        ("single_month_no_group_by", validate_single_month_no_group_by),
        ("syntax", validate_syntax),
        ("full_product_no_split", validate_full_product_no_split),
        ("entity_consistency", validate_entity_consistency),
        ("mandatory_rules_consistency", validate_mandatory_rules_consistency),
    ]

    errors = []
    for name, fn in validators:
        try:
            if name in ("entity_list", "ranking", "cte_paid_orders_missing_total", "entity_list_distinct", "unit_price_formula"):
                ok, msg = fn(sql, question)
            elif name in ("zero_value_order_count", "customer_list_output", "normalized_literals", "single_month_no_group_by"):
                ok, msg = fn(sql, question, schema)
            elif name in ("full_product_no_split", "entity_consistency"):
                ok, msg = fn(sql, resolved_filters)
            elif name == "mandatory_rules_consistency":
                ok, msg = fn(sql, question, mandatory_rules, schema)
            else:
                ok, msg = fn(sql, question, schema)
            if not ok:
                errors.append(f"[{name}] {msg}")
        except Exception as e:
            logger.warning(f"Validator {name} raised exception: {e}")

    # Also run resolved_filters validator if filters were provided
    if resolved_filters:
        try:
            ok2, msg2 = validate_resolved_filters(sql, question, resolved_filters)
            if not ok2:
                errors.append(f"[resolved_filters] {msg2}")
        except Exception as e:
            logger.warning(f"Validator resolved_filters raised exception: {e}")

    return len(errors) == 0, errors
