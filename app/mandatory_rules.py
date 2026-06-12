"""Mandatory Business Rules — intent-driven rule injection.

These rules are ALWAYS enforced based on the user's question intent,
NOT based on embedding similarity. They are the authoritative business rules
for every query, regardless of whether a Q&A RAG match exists.

RULES ARE THE SOURCE OF TRUTH. Q&A RAG is only for reference/pattern examples.
"""

import re
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class MandatoryRule:
    """A mandatory business rule that MUST be enforced."""
    code: str              # unique error code
    description: str       # human-readable description
    applies_to: str        # "order_count", "revenue", "best_selling", "list", "all"
    rule_text: str        # text to inject into prompt
    validator_hint: str    # hint for semantic validator


# ─── Rule definitions ───────────────────────────────────────────────────────────

_COMPLETED_ORDER_RULE = MandatoryRule(
    code="COMPLETED_ORDER_REQUIRED",
    description="Completed order filter is required for business metrics",
    applies_to="all",
    rule_text=(
        "TRANG THAI HOAN THANH (BAT BUOC): "
        "Khi hoi chi so kinh doanh (doanh thu, so don, so luong ban, top khach hang, top san pham), "
        "PHAI co: WHERE line_status = 294. "
        "Khong co line_status = 294 thi ket qua sai rat nhieu."
    ),
    validator_hint="validate_completed_status",
)

_ORDER_COUNT_RULE = MandatoryRule(
    code="ORDER_COUNT_SUBQUERY",
    description="Order count must use subquery with GROUP BY HAVING SUM(total) > 0",
    applies_to="order_count",
    rule_text=(
        "DEM SO DON HANG (BAT BUOC): "
        "Khi dem so don hang, PHAI dung subquery: "
        "SELECT COUNT(*) FROM ("
        "  SELECT order_id FROM [bang] "
        "  WHERE line_status = 294 AND [filters] "
        "  GROUP BY order_id HAVING SUM(total) > 0"
        ") t; "
        "KHONG DUNG COUNT(DISTINCT order_id) truc tiep vi tinh ca don 0d. "
        "Phai co HAVING SUM(total) > 0 de loai don 0d (qua tang/khuyen mai/gia cong)."
    ),
    validator_hint="validate_zero_value_order_count",
)

_ZERO_VALUE_RULE = MandatoryRule(
    code="EXCLUDE_ZERO_VALUE_ORDERS",
    description="Default exclude zero-value orders for business metrics",
    applies_to="order_count",
    rule_text=(
        "LOAI DON 0D (MAC DINH BAT BUOC): "
        "Don co SUM(total) = 0 la don 0d (qua tang, khuyen mai, gia cong). "
        "MAC DINH loai khoi: so don hang, so luong ban, top khach hang, top san pham, doanh thu. "
        "CHI tinh neu nguoi dung hoi ro: 'don 0d', 'don qua tang', 'don mien phi'. "
        "Dung: HAVING SUM(total) > 0 de loai. "
        "Khi muon tinh don 0d: dung HAVING SUM(total) = 0."
    ),
    validator_hint="validate_zero_value_orders",
)

_REVENUE_RULE = MandatoryRule(
    code="REVENUE_USES_TOTAL",
    description="Revenue must use SUM(total)",
    applies_to="revenue",
    rule_text=(
        "DOANH THU (BAT BUOC): "
        "Doanh thu = SUM(total), khong dung SUM(quantity) hay AVG(price). "
        "Co line_status = 294. "
        "Loai don 0d: HAVING SUM(total) > 0."
    ),
    validator_hint="validate_completed_status",
)

_BEST_SELLING_RULE = MandatoryRule(
    code="BEST_SELLING_USES_QUANTITY",
    description="Best-selling must use SUM(quantity) not SUM(total)",
    applies_to="best_selling",
    rule_text=(
        "BAN CHAY (BAT BUOC): "
        "San pham ban chay / ban nhieu nhat dung SUM(quantity), "
        "KHONG dung SUM(total) vi gia cao khong nghia la ban chay. "
        "Dung: ORDER BY SUM(quantity) DESC. "
        "Co line_status = 294. Loai don 0d: HAVING SUM(total) > 0."
    ),
    validator_hint="validate_zero_value_order_count",
)

_BRAND_RULE = MandatoryRule(
    code="BRAND_FILTER_BRAND_COLUMN",
    description="Brand entity must use brand_name or brand_name_norm",
    applies_to="all",
    rule_text=(
        "BRAND / THUONG HIEU: "
        "Khi filter theo thuong hieu, PHAI dung cot brand_name_norm. "
        "Dung: WHERE brand_name_norm LIKE '%sata%'. "
        "KHONG dung part_description cho brand."
    ),
    validator_hint="validate_resolved_filters",
)

_CATEGORY_RULE = MandatoryRule(
    code="CATEGORY_FILTER_LEAF_COLUMN",
    description="Category entity must use leaf_category_name or leaf_category_name_norm",
    applies_to="all",
    rule_text=(
        "DANH MUC / LOAI SAN PHAM: "
        "Khi filter theo danh muc/loai san pham, PHAI dung cot leaf_category_name_norm. "
        "Dung: WHERE leaf_category_name_norm LIKE '%con doi%'. "
        "KHONG dung part_description cho category."
    ),
    validator_hint="validate_resolved_filters",
)

_FULL_PRODUCT_RULE = MandatoryRule(
    code="FULL_PRODUCT_NO_SPLIT",
    description="Full product match must use entire phrase, not split tokens",
    applies_to="all",
    rule_text=(
        "SAN PHAM DAY DU (QUAN TRONG): "
        "Khi entity resolver da xac dinh mot san pham day du (VD: 'Con Đội 4 Tấn SATA 97802A'), "
        "PHAI dung NGUYEN CUM matched_value trong filter. "
        "Dung: WHERE part_description LIKE '%Con Đội 4 Tấn SATA 97802A%'. "
        "TUYET DOI KHONG tach thanh nhieu LIKE rieng le: "
        "KHONG DUNG: part_description LIKE '%Con Đội%' AND part_description LIKE '%4 Tấn%' AND part_description LIKE '%SATA%'. "
        "Chi duoc tach tokens khi resolver khong tim thay exact/phrase match cho san pham day du."
    ),
    validator_hint="validate_resolved_filters",
)

_LIST_RULE = MandatoryRule(
    code="LIST_REQUIRES_DISTINCT",
    description="List questions require DISTINCT or GROUP BY",
    applies_to="list",
    rule_text=(
        "DANH SACH / LIET KE: "
        "Khi yeu cau danh sach (danh sach thuong hieu, danh sach danh muc, khach hang nao...), "
        "PHAI co SELECT DISTINCT hoac GROUP BY de tranh dong trung lap. "
        "Dung: SELECT DISTINCT brand_name FROM [bang]. "
        "Khong dung SELECT * vi se tra nhieu dong trung nhau."
    ),
    validator_hint="validate_entity_list_distinct",
)

_TOP_RULE = MandatoryRule(
    code="RANKING_REQUIRES_LIMIT",
    description="Ranking questions require LIMIT",
    applies_to="ranking",
    rule_text=(
        "TOP / XEP HANG: "
        "Khi hoi top N (top 5, top 10, nhieu nhat, it nhat...), "
        "PHAI co LIMIT N va GROUP BY entity column. "
        "Dung: SELECT brand_name, SUM(total) AS doanh_thu ... GROUP BY brand_name ORDER BY doanh_thu DESC LIMIT 5. "
        "LUU Y: neu hoi 'san pham nao ban chay nhat' thi dung SUM(quantity), khong phai SUM(total)."
    ),
    validator_hint="validate_ranking",
)

_ALL_RULES = {
    r.code: r for r in [
        _COMPLETED_ORDER_RULE,
        _ORDER_COUNT_RULE,
        _ZERO_VALUE_RULE,
        _REVENUE_RULE,
        _BEST_SELLING_RULE,
        _BRAND_RULE,
        _CATEGORY_RULE,
        _FULL_PRODUCT_RULE,
        _LIST_RULE,
        _TOP_RULE,
    ]
}


# ─── Intent detection ─────────────────────────────────────────────────────────

def _is_order_count_question(q: str) -> bool:
    """Detect order count questions."""
    flat = q.lower()
    stop_patterns = ["don 0d", "don gia tri 0", "don mien phi", "don qua tang",
                     "tong so dong", "so dong", "danh sach dong"]
    if any(p in flat for p in stop_patterns):
        return False
    patterns = ["so don", "tong don", "bao nhieu don", "dem don", "don hang hoan thanh",
                "don da ban", "khach hang nay co bao nhieu don", "hang nay co bao nhieu don"]
    return any(p in flat for p in patterns)


def _is_revenue_question(q: str) -> bool:
    """Detect revenue questions."""
    flat = q.lower()
    return any(kw in flat for kw in ["doanh thu", "doanh so", "tong doanh", "loi nhuan"])


def _is_best_selling_question(q: str) -> bool:
    """Detect best-selling / most-sold questions."""
    flat = q.lower()
    return any(kw in flat for kw in ["ban chay", "ban nhieu nhat", "nhieu nhat", "san pham nao ban chay"])


def _is_list_question(q: str) -> bool:
    """Detect list / enumerate questions."""
    flat = q.lower()
    if any(kw in flat for kw in ["doanh thu", "doanh so", "top", "ban chay", "nhieu nhat"]):
        return False
    return any(kw in flat for kw in ["danh sach", "liet ke", "cac thuong hieu", "danh muc nao"])


def _is_ranking_question(q: str) -> bool:
    """Detect ranking / top-N questions."""
    flat = q.lower()
    if re.search(r"\btop\s*\d+", flat):
        return True
    superlatives = ["nhieu nhat", "it nhat", "cao nhat", "thap nhat", "tot nhat", "ban chay"]
    return any(kw in flat for kw in superlatives)


# ─── Main function ─────────────────────────────────────────────────────────────

def get_mandatory_rules(question: str, resolved_entities: list | None = None) -> list[MandatoryRule]:
    """Get mandatory rules based on question intent and resolved entities.

    Rules are determined by intent, NOT by embedding similarity.
    All rules are ALWAYS returned for the matching intent types.

    Args:
        question: User's question
        resolved_entities: List of resolved entities from entity_value_resolver

    Returns:
        List of MandatoryRule objects that apply to this question
    """
    q_lower = question.lower()
    applied: list[MandatoryRule] = []

    # ALWAYS add completed order rule for business metrics
    if any(kw in q_lower for kw in [
        "doanh thu", "doanh so", "loi nhuan", "so luong ban", "ban ra",
        "so don", "tong don", "khach hang", "san pham", "thuong hieu", "ban chay",
        "mua nhieu tien", "chi nhieu tien",
    ]):
        applied.append(_COMPLETED_ORDER_RULE)

    # Order count
    if _is_order_count_question(question):
        applied.append(_ORDER_COUNT_RULE)
        applied.append(_ZERO_VALUE_RULE)

    # Revenue
    if _is_revenue_question(question):
        applied.append(_REVENUE_RULE)
        # Revenue should also exclude zero-value orders by default
        if not _is_best_selling_question(question):
            applied.append(_ZERO_VALUE_RULE)

    # Best-selling
    if _is_best_selling_question(question):
        applied.append(_BEST_SELLING_RULE)
        applied.append(_ZERO_VALUE_RULE)

    # List
    if _is_list_question(question):
        applied.append(_LIST_RULE)

    # Ranking
    if _is_ranking_question(question):
        applied.append(_TOP_RULE)

    # Check resolved entities for brand/category/product rules
    if resolved_entities:
        for ent in resolved_entities:
            role = ent.get("semantic_role", "") or ent.get("role", "")
            col = ent.get("matched_column", "") or ent.get("column", "")
            match_type = ent.get("match_type", "")
            confidence = ent.get("confidence", 0.0)

            # Only enforce for high-confidence matches
            if confidence < 0.80:
                continue

            if role == "brand" or "brand" in col.lower():
                applied.append(_BRAND_RULE)
            elif role == "category" or "category" in col.lower() or "leaf_category" in col.lower():
                applied.append(_CATEGORY_RULE)
            elif role == "full_product" or "product" in col.lower() or "part_description" in col.lower():
                if match_type in ("exact", "phrase"):
                    applied.append(_FULL_PRODUCT_RULE)

    # Deduplicate while preserving order
    seen = set()
    deduped = []
    for r in applied:
        if r.code not in seen:
            seen.add(r.code)
            deduped.append(r)

    if deduped:
        logger.info(f"[MANDATORY_RULES] Question: '{question[:50]}' -> {len(deduped)} rules: {[r.code for r in deduped]}")

    return deduped


def build_mandatory_rules_section(question: str, resolved_entities: list | None = None) -> str:
    """Build a prompt section with mandatory business rules.

    Args:
        question: User question
        resolved_entities: Resolved entities from Schema RAG

    Returns:
        Formatted string section for LLM prompt
    """
    rules = get_mandatory_rules(question, resolved_entities)
    if not rules:
        return ""

    lines = [
        "\n=== MANDATORY BUSINESS RULES (BAT BUOC AP DUNG) ===",
        "(Day la quy tac bat buoc - KHONG duoc bo qua)",
        "",
    ]

    for r in rules:
        lines.append(f"[{r.code}]")
        lines.append(r.rule_text)
        lines.append("")

    lines.append("=== END MANDATORY RULES ===")

    return "\n".join(lines)


def get_mandatory_rule_codes(question: str, resolved_entities: list | None = None) -> list[str]:
    """Get list of mandatory rule codes for validation routing."""
    rules = get_mandatory_rules(question, resolved_entities)
    return [r.code for r in rules]
