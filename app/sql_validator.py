"""SQL output validator — ORDER BY direction fix and status filter auto-inject."""
import re
import logging

logger = logging.getLogger(__name__)

# Ordered from longest to shortest — prevents "it" from matching before "it nhat"
_LOW_KEYWORDS = [
    "it don hang nhat", "thap don hang nhat",
    "it don nhat", "thap don nhat",
    "it tien nhat", "thap tien nhat",
    "it doanh thu nhat", "thap doanh thu nhat",
    "it san pham nhat", "thap san pham nhat",
    "it nhien lieu nhat",
    "it ban nhat", "it nhieu nhat", "it xuat nhat",
    "it nhat", "thap nhat", "nho nhat", "re nhat", "yeu nhat",
    "it don", "thap don", "it tien", "thap tien",
]
_HIGH_KEYWORDS = [
    "nhieu don hang nhat", "cao don hang nhat",
    "nhieu don nhat", "cao don nhat",
    "nhieu tien nhat", "cao tien nhat",
    "nhieu doanh thu nhat", "cao doanh thu nhat",
    "nhieu san pham nhat", "cao san pham nhat",
    "ban chay nhat",
    "nhieu nhat", "cao nhat", "lon nhat", "tot nhat", "manh nhat",
    "nhieu don", "cao don", "nhieu tien", "cao tien",
]


def get_question_intent(question: str) -> str | None:
    """Determine if user wants least (low) or most (high) based on question keywords."""
    q = question.lower()
    low_score = sum(len(kw) for kw in _LOW_KEYWORDS if kw in q)
    high_score = sum(len(kw) for kw in _HIGH_KEYWORDS if kw in q)
    if low_score > high_score:
        return "low"
    if high_score > low_score:
        return "high"
    return None


def validate_order_by_direction(sql: str, question: str) -> tuple[bool, str]:
    """Check if ORDER BY direction matches the question intent."""
    sql_upper = sql.upper()
    intent = get_question_intent(question)
    if intent is None:
        return True, ""

    order_match = re.search(r"\bORDER\s+BY\s+[\w.`]+(?:\s+(?:ASC|DESC))?", sql_upper)
    if not order_match:
        return True, ""

    direction_match = re.search(r"\b(ASC|DESC)\b", order_match.group(0))
    if not direction_match:
        return True, ""

    direction = direction_match.group(1)

    if intent == "low" and direction == "DESC":
        return False, "Cau hoi yeu cau IT NHAT nhung SQL dung DESC. Tu dong doi thanh ASC."
    if intent == "high" and direction == "ASC":
        return False, "Cau hoi yeu cau NHIEU NHAT/CAO NHAT nhung SQL dung ASC. Tu dong doi thanh DESC."

    return True, ""


def fix_order_by_direction(sql: str, question: str) -> str:
    """Fix ORDER BY direction if it contradicts the question intent."""
    is_valid, _ = validate_order_by_direction(sql, question)
    if is_valid:
        return sql

    fixed = re.sub(
        r"\b(ASC|DESC)\b",
        lambda m: "DESC" if m.group(1) == "ASC" else "ASC",
        sql,
        count=1,
        flags=re.IGNORECASE,
    )
    return fixed


def _has_status_filter(sql: str, status_col: str) -> bool:
    """Check if SQL contains a filter on the status column."""
    sql_upper = sql.upper()
    patterns = [
        rf"\b{re.escape(status_col)}\s*=\s*\d+",
        rf"\b{re.escape(status_col)}\s+IN\s*\(",
        rf"\b{re.escape(status_col)}\s*!=\s*\d+",
    ]
    return any(re.search(p, sql_upper, re.IGNORECASE) for p in patterns)


def ensure_completed_status_filter(sql: str, schema: dict) -> str:
    """Auto-inject completed order status filter into SQL.

    Parses SQL to find WHERE clause position and inserts:
      line_status = <value>  (from schema business_rules.completed_order_status.completed_values[0])
    before GROUP BY / ORDER BY / LIMIT.
    """
    biz_rules = schema.get("business_rules", {}) if schema else {}
    completed_rule = biz_rules.get("completed_order_status")
    if not completed_rule:
        return sql

    status_col = completed_rule.get("status_column", "line_status")
    values = completed_rule.get("completed_values", [294])
    completed_val = values[0] if values else 294

    if _has_status_filter(sql, status_col):
        return sql

    filter_expr = f"{status_col} = {completed_val}"

    insert_pos = len(sql)
    for keyword in ["GROUP BY", "ORDER BY", "LIMIT", "HAVING", ";"]:
        idx = re.search(rf"\b{keyword}\b", sql.upper())
        if idx:
            insert_pos = min(insert_pos, idx.start())

    before = sql[:insert_pos].strip()
    after = sql[insert_pos:]

    has_where = re.search(r"\bWHERE\b", before.upper())
    if has_where:
        last_where = max(
            m.start() for m in re.finditer(r"\bWHERE\b", before.upper())
        )
        before_insert = before[:last_where + 5].strip()
        after_where = before[last_where + 5:].strip()
        if after_where:
            new_before = f"{before_insert} {after_where} AND {filter_expr}"
        else:
            new_before = f"{before_insert} {filter_expr}"
    else:
        new_before = f"{before} WHERE {filter_expr}"

    result = f"{new_before}{after}"
    logger.info(f"[ensure_completed_status_filter] Auto-injected '{filter_expr}' into SQL")
    return result
