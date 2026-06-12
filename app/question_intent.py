"""Question intent detection — converts Vietnamese questions into structured JSON intent.

Design philosophy:
- LLM is the primary decision-maker; this module provides pattern-based fallback.
- Only patterns that are unambiguous (high precision) are hardcoded.
- No speculative inference — return None when uncertain and let LLM decide.
- Business metadata (line_status=294, column roles) is hardcoded as immutable facts.

Intent types:
- lookup: Entity/ID lookup questions ("brand id 36017 là brand nào", "mã 123 là gì").
  This is the HIGHEST priority intent — must be detected BEFORE ranking.
- aggregate: Single-value business metric (revenue total, quantity total, order count).
  -> completed_only=True unless neutral.
- ranking: "X nào ... nhất" or "top N" asking for best/worst entity.
  -> completed_only=True unless neutral, LIMIT N, GROUP BY entity.
- status_breakdown: Revenue/order count grouped by line_status.
  -> completed_only=False, GROUP BY line_status.
- list: Neutral entity listing.
  -> completed_only=False.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any


def _normalize(text: str) -> str:
    return text.lower().strip()


def _no_accent(text: str) -> str:
    nfd = unicodedata.normalize('NFD', text)
    return ''.join(c for c in nfd if unicodedata.category(c) != 'Mn')


# ─────────────────────────────────────────────────────────────────────────────
# Lookup / Entity-ID question detection — HIGHEST PRIORITY
# ─────────────────────────────────────────────────────────────────────────────

def _is_id_lookup_question(q: str, flat: str) -> bool:
    """Detect ID lookup questions: asking what entity a numeric ID refers to.

    Examples:
      "id này 36017 là của brand nào"       -> True (entity=brand, lookup_id=36017)
      "brand id 36017 là gì"                 -> True (entity=brand, lookup_id=36017)
      "mã 36017 thuộc thương hiệu nào"     -> True (entity=brand, lookup_id=36017)
      "product id 123 là sản phẩm nào"       -> True (entity=product, lookup_id=123)
      "organization id 456 là khách hàng nào" -> True (entity=customer, lookup_id=456)
      "sale id 789 là nhân viên nào"          -> True (entity=salesperson, lookup_id=789)
      "order id 999 là gì"                   -> True (entity=order, lookup_id=999)
      "danh mục id 100 là gì"               -> True (entity=category, lookup_id=100)

    These are NOT ranking questions — they are metadata lookups.
    The pattern must contain:
      1. A numeric ID (3+ digits, or standalone 4-5 digit number)
      2. An entity type keyword (brand, product, customer, sale, danh mục, đơn hàng...)
      3. A lookup verb (là, của, thuộc, thuoc, gì, nao)
    """
    # First, extract the ID number from the question
    # Patterns: "id 36017", "mã 36017", "code 36017", "36017", "id 12345"
    id_patterns = [
        r"\b(?:id|mã|ma|code|code_id)\s*(?:này|nay)?\s*[:=\s]*(\d{3,})",
        r"\b(\d{4,5})\b",  # standalone 4-5 digit numbers
        r"(?:brand|product|customer|sale|danh\s*mục|khách\s*hàng|nhân\s*viên|đơn\s*hàng|thương\s*hiệu|sản\s*phẩm)\s*(?:id|mã|ma)?\s*[:=\s]*(\d{3,})",
    ]

    id_number = None
    for pat in id_patterns:
        m = re.search(pat, flat, re.IGNORECASE)
        if m:
            id_number = m.group(1)
            break

    if not id_number:
        return False

    # Now check for lookup verb + entity context
    lookup_verbs = [
        r"là\s*(?:của|gì|brand|thuơng|thuong|thuoc|san|sản|khách|nhân|đơn|nao|nào|ai)",
        r"(?:của|cua|thuộc|thuoc|thuộc\s*thương|thuoc\s*thuong)\s*(?:brand|thuơng|thuong|thuoc|san|sản|khách|nhân|đơn|nao|nào)",
        r"(?:brand|thuơng|thuong|thuoc|san|sản|khách|nhân|đơn|nao|nào|gì)\s*(?:nao|nào|là|gì|la)",
        r"\d{3,}\s+(?:là|la|thuộc|thuoc|thuộc\s*của|thuoc\s*cua)",
    ]

    for verb_pat in lookup_verbs:
        if re.search(verb_pat, flat, re.IGNORECASE):
            return True

    return False


def _detect_lookup_entity(q: str, flat: str) -> str | None:
    """Detect which entity type is being looked up."""
    entity_patterns = [
        ("brand",       [
            r"brand\s*(?:id|ma|mã|code)", r"thuơng\s*hiệu\s*(?:id|ma|mã)",
            r"thuong\s*hieu\s*(?:id|ma|mã)", r"hang\s*sx", r"nhan\s*hieu",
            r"mã\s*(?:brand|thuơng)", r"ma\s*(?:brand|thuơng)",
            r"(?:brand|thuơng)\s*(?:id|nào|nao|là|la|gì|gi)",
        ]),
        ("product",     [
            r"product\s*(?:id|ma|mã|code)", r"san\s*phẩm\s*(?:id|ma|mã)",
            r"san\s*pham\s*(?:id|ma|mã)", r"mặt\s*hàng\s*(?:id|ma|mã)",
            r"mat\s*hang\s*(?:id|ma|mã)", r"mã\s*(?:sản|san)\s*phẩm",
            r"ma\s*(?:sản|san)\s*phẩm",
            r"(?:product|san\s*phẩm|sản\s*phẩm)\s*(?:id|nào|nao|là|la|gì|gi)",
        ]),
        ("customer",    [
            r"customer\s*(?:id|ma|mã|code)", r"khách\s*hàng\s*(?:id|ma|mã)",
            r"khach\s*hang\s*(?:id|ma|mã)", r"công\s*ty\s*(?:id|ma|mã)",
            r"cong\s*ty\s*(?:id|ma|mã)", r"mã\s*khách\s*hàng",
            r"ma\s*khach\s*hang", r"organization\s*(?:id|ma|mã)",
            r"(?:khách|khach)\s*(?:hàng|hang)\s*(?:id|nào|nao|là|la|gì|gi)",
        ]),
        ("salesperson", [
            r"sale\s*(?:id|ma|mã|code)", r"nhân\s*viên\s*(?:id|ma|mã)",
            r"nhan\s*vien\s*(?:id|ma|mã)", r"so_sale\s*(?:id|ma|mã)",
            r"nv\s*(?:id|ma|mã)", r"mã\s*(?:sale|nhân\s*viên)",
            r"ma\s*(?:sale|nhan\s*vien)",
            r"(?:sale|nhân\s*viên|nhan\s*vien)\s*(?:id|nào|nao|là|la|gì|gi)",
        ]),
        ("category",    [
            r"danh\s*mục\s*(?:id|ma|mã|code)", r"danh\s*muc\s*(?:id|ma|mã)",
            r"category\s*(?:id|ma|mã|code)", r"loại\s*(?:id|ma|mã)",
            r"loai\s*(?:id|ma|mã)", r"mã\s*danh\s*mục", r"ma\s*danh\s*muc",
            r"(?:danh\s*mục|danh\s*muc)\s*(?:id|nào|nao|là|la|gì|gi)",
        ]),
        ("order",       [
            r"order\s*(?:id|ma|mã|code)", r"đơn\s*hàng\s*(?:id|ma|mã)",
            r"đon\s*hang\s*(?:id|ma|mã)", r"hoá\s*đơn\s*(?:id|ma|mã)",
            r"hoa\s*đon\s*(?:id|ma|mã)", r"mã\s*(?:đơn|đon)\s*hàng",
            r"ma\s*(?:đơn|đon)\s*hang",
            r"(?:đơn|đon)\s*(?:hàng|hang)\s*(?:id|nào|nao|là|la|gì|gi)",
        ]),
    ]

    best_entity = None
    best_score = 0

    for entity, patterns in entity_patterns:
        for pat in patterns:
            if re.search(pat, flat, re.IGNORECASE):
                score = len(pat)
                if score > best_score:
                    best_score = score
                    best_entity = entity

    return best_entity


def _detect_lookup_id(q: str, flat: str) -> str | None:
    """Extract the lookup ID number from the question."""
    patterns = [
        r"\b(?:id|mã|ma|code|code_id)\s*(?:này|nay)?\s*[:=]*\s*(\d{3,})",
        r"\b(\d{4,5})\b",
    ]
    for pat in patterns:
        m = re.search(pat, flat, re.IGNORECASE)
        if m:
            return m.group(1)
    return None


def _is_lookup_question(q: str, flat: str) -> bool:
    """Broad check: does this question look like a lookup (not ranking) question?"""
    # Has an ID number AND a lookup verb/context
    has_id = _detect_lookup_id(q, flat) is not None
    if not has_id:
        return False

    # Check for lookup context — more flexible patterns
    lookup_contexts = [
        # id/mã/code followed by "là", "của", "thuộc", "gì", "la", etc.
        r"(?:id|mã|ma|code)\s*(?:này|nay)?\s*(?:là|la|của|cua|thuộc|thuoc|gì|gi)",
        # number followed by lookup verb
        r"\d{3,}\s+(?:là|la|thuộc|thuoc|của|cua|là gì|la gi)",
        # entity type + "id" + lookup question
        r"(?:brand|product|customer|sale|danh\s*mục|danh\s*muc|khách\s*hàng|khach\s*hang|nhân\s*viên|nhan\s*vien)\s*(?:id|mã|ma|code)\s*(?:là|la|gì|gi|nào|nao|nao)",
        # entity name + "là gì" / "là brand/product..."
        r"(?:brand|product|customer|sale|danh\s*mục|khách\s*hàng|nhân\s*viên)\s+(?:là|la|gì|gi)",
        # "X của brand/customer/..." pattern
        r"\d{3,}\s+(?:của|cua|thuộc|thuoc|là|la)\s+(?:brand|product|customer|sale|danh\s*mục|khách|nhân|đơn)",
        # "id này" pattern
        r"id\s*này|id\s*nay",
    ]
    for ctx in lookup_contexts:
        if re.search(ctx, flat, re.IGNORECASE):
            return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Entity detection
# ─────────────────────────────────────────────────────────────────────────────

_ENTITY_PATTERNS = [
    ("customer",  [
        r"khach\s*hang", r"khachhang", r"customer", r"client", r"buyer",
        r"nguoi\s*mua", r"nguoi\s*mua\s*hang",
        r"doanh\s*nghiep", r"cong\s*ty",
    ]),
    ("salesperson", [
        r"\bsale\b(?!\s+(?:2026|\d))",  # "sale" not followed by year
        r"nhan\s*vien", r"nv\b", r"sale\s*(person|rep|man|woman)",
        r"salesperson", r"seller", r"employee",
        r"nguoi\s*ban",
    ]),
    ("product", [
        r"san\s*pham", r"sanpham", r"mat\s*hang", r"mathang",
        r"product", r"item", r"hang\s*hoa",
    ]),
    ("brand", [
        r"thuong\s*hieu", r"brand\b", r"hang\s*sx", r"hang\s*san\s*xuat",
        r"nhan\s*hieu", r"manufacturer",
    ]),
    ("category", [
        r"danh\s*muc", r"category", r"phan\s*loai", r"loai\b",
        r"nhom\b", r"cap\b",
    ]),
    ("order", [
        r"don\s*hang", r"hoa\s*don", r"order\b",
    ]),
]


def _detect_entity(q: str, flat: str) -> str | None:
    """Detect the primary entity in the question."""
    best_entity = None
    best_score = 0

    for entity, patterns in _ENTITY_PATTERNS:
        score = 0
        for pat in patterns:
            if re.search(pat, flat):
                score += len(pat)
        if score > best_score:
            best_score = score
            best_entity = entity

    return best_entity if best_score >= 5 else None


# ─────────────────────────────────────────────────────────────────────────────
# Metric detection
# ─────────────────────────────────────────────────────────────────────────────

def _detect_metric(q: str, flat: str) -> str | None:
    """Detect the primary metric being asked about.

    Revenue: tiền, doanh thu, doanh số, tổng tiền
    Quantity: số lượng, bán ra, mua vào, xuất kho
    Order count: đơn hàng, đơn
    """
    # Check in order of specificity (most specific first)
    # Revenue indicators
    revenue_kws = [
        r"nhieu\s*tien", r"doanh\s*thu", r"doanh\s*so", r"tong\s*tien",
        r"thanh\s*tien", r"gia\s*tri", r"loi\s*nhuan",
        r"mua\s*nhieu\s*tien", r"ban\s*nhieu\s*tien",
        r"so\s*tien",
    ]
    for kw in revenue_kws:
        if re.search(kw, flat):
            return "revenue"

    # Quantity indicators
    qty_kws = [
        r"nhieu\s*s[oọ]\s*luong", r"so\s*luong\s*nhieu",
        r"ban\s*chay", r"ban\s*nhieu", r"ban\s*duoc\s*nhieu",
        r"mua\s*nhieu\s*s[oọ]\s*luong",
        r"xuats?\s*kho",
    ]
    for kw in qty_kws:
        if re.search(kw, flat):
            return "quantity"

    # Generic "nhieu nhat" without explicit metric — check nearby entity
    if re.search(r"nhieu\s*nhat|cao\s*nhat", flat):
        # If product question, default to quantity (best-selling)
        if re.search(r"san\s*pham|mat\s*hang|product|item", flat):
            return "quantity"
        # If customer question, default to revenue
        if re.search(r"khach\s*hang|customer|buyer", flat):
            return "revenue"
        # If sale question, default to revenue
        if re.search(r"\bsale\b|nhan\s*vien|seller", flat):
            return "revenue"
        # Default to revenue
        return "revenue"

    # Order count
    if re.search(r"so\s*don|so\s*don\s*hang|don\s*hang|tong\s*don|nhieu\s*don|it\s*don", flat):
        return "order_count"

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Intent classification
# ─────────────────────────────────────────────────────────────────────────────

def _is_ranking_intent(q: str, flat: str) -> bool:
    """Detect ranking intent: 'X nào ... nhất' or 'top N'."""
    # "top N" explicit
    if re.search(r"\btop\s*\d+", flat):
        return True

    # "X nào ... nhất" patterns (LIMIT 1 implicitly)
    ranking_entities = [
        r"khach?hang\s+nao", r"san\s*pham\s+nao", r"san pham\s+nao",
        r"ai\s+nao", r"\bsale\s+nao", r"brand\s+nao",
        r"danh\s*muc\s+nao", r"thuong\s*hieu\s+nao",
        r"nhan?\s*vien\s+nao", r"khach\s+nao",
        r"don\s*hang\s+nao",
    ]
    for pat in ranking_entities:
        if re.search(pat, flat):
            return True

    # "ban chay nhat" = best-selling
    if re.search(r"ban\s*chay", flat):
        return True

    # "nhieu nhat" / "cao nhat" with a superlative marker
    if re.search(r"nhieu\s*nhat|cao\s*nhat|nhat\b", flat):
        return True

    return False


def _is_status_breakdown(q: str, flat: str) -> bool:
    """Detect status breakdown intent: GROUP BY line_status."""
    patterns = [
        r"theo\s*tung?\s*line_status",
        r"theo\s*tung?\s*trang\s*thai",
        r"tung\s*trang\s*thai",
        r"theo\s*tung\s*trang\s*thai",
        r"thong\s*ke\s*theo\s*trang\s*thai",
        r"thong\s*ke\s*so\s*don\s*hang\s*theo\s*line_status",
        r"theo\s*trang\s*thai\s*don\s*hang",
    ]
    for pat in patterns:
        if re.search(pat, flat):
            return True
    return False


def _is_completed_business(q: str, flat: str) -> bool:
    """Detect if question asks for completed business metrics.

    Neutral questions (no completed intent):
    - Status breakdown (handled separately)
    - Neutral entity lists
    - Technical counts
    - "Tất cả" / "không lọc"

    Completed business questions:
    - Explicit completion: "đã bán", "đã mua", "đã hoàn thành"
    - Revenue/quantity without completion signal but with clear business metric
    """
    # Status breakdown is NOT completed
    if _is_status_breakdown(q, flat):
        return False

    # Explicit completion
    completion_kws = [
        r"da\s*ban", r"da\s*mua", r"da\s*hoan\s*than[hh]",
        r"hoan\s*than[hh]", r"khach\s*hang\s*da\s*mua",
        r"san\s*pham\s*da\s*ban", r"don\s*hang\s*da\s*ban",
    ]
    for kw in completion_kws:
        if re.search(kw, flat):
            return True

    # Implicit business: clear revenue/quantity question without neutral signals
    if any(kw in flat for kw in [
        "doanh thu", "doanh so", "loi nhuan",
        "mua nhieu tien", "nhieu tien",
        "ban chay", "ban nhieu",
        "so luong ban ra",
        "so don", "so don hang", "tong don", "don hang da ban", "don da ban"
    ]):
        return True

    # Neutral signals that override business intent
    neutral_kws = [
        r"tat\s*ca", r"khong\s*loc", r"bao\s*gom", r"m[oọ]\s*trang\s*thai",
        r"theo\s*line_status", r"thong\s*ke\s*theo",
        r"danh\s*sach",  # only if NO completion signal
    ]
    # "danh sach" is neutral unless there's a completion signal
    if re.search(r"danh\s*sach", flat) and not any(
        re.search(kw, flat) for kw in completion_kws
    ):
        return False

    for kw in neutral_kws:
        if re.search(kw, flat):
            return False

    return False


# ─────────────────────────────────────────────────────────────────────────────
# Time filter detection
# ─────────────────────────────────────────────────────────────────────────────

def _detect_time_filter(q: str, flat: str) -> dict[str, Any]:
    """Extract year and month from question."""
    result = {"year": None, "month": None}

    # Year
    year_match = re.search(r"(?:nam|n[aă]m)\s*(\d{4})", flat)
    if year_match:
        result["year"] = year_match.group(1)

    # Month
    month_match = re.search(r"(?:thang|tháng)\s*(\d{1,2})", flat)
    if month_match:
        result["month"] = month_match.group(1)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Sort direction
# ─────────────────────────────────────────────────────────────────────────────

def _detect_sort(q: str, flat: str) -> str | None:
    """Detect sort direction from question."""
    # Lowest/least
    low_kws = [
        r"it\s*nhat", r"thap\s*nhat", r"nho\s*nhat", r"re\s*nhat",
        r"yeu\s*nhat", r"it\s*don\s*nhat",
    ]
    for kw in low_kws:
        if re.search(kw, flat):
            return "asc"

    # Highest/most
    high_kws = [
        r"nhieu\s*nhat", r"cao\s*nhat", r"lon\s*nhat", r"tot\s*nhat",
        r"manh\s*nhat", r"ban\s*chay\s*nhat",
    ]
    for kw in high_kws:
        if re.search(kw, flat):
            return "desc"

    return None


# ─────────────────────────────────────────────────────────────────────────────
# LIMIT detection
# ─────────────────────────────────────────────────────────────────────────────

def _detect_limit(q: str, flat: str) -> int | None:
    """Detect LIMIT N from question."""
    top_match = re.search(r"\btop\s*(\d+)", flat)
    if top_match:
        return int(top_match.group(1))
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def detect_question_intents(question: str) -> dict[str, Any]:
    """Analyze a Vietnamese question and return structured intent JSON.

    Returns a dict with keys:
        intent: "lookup" | "aggregate" | "ranking" | "status_breakdown" | "list" | None
        entity: "customer" | "salesperson" | "product" | "brand" | "category" | "order" | "status" | None
        metric: "revenue" | "quantity" | "order_count" | "distinct_count" | None
        time_filter: {"year": str|None, "month": str|None}
        completed_only: bool
        sort: "asc" | "desc" | None
        limit: int | None
        lookup_id: str | None  (only when intent="lookup")
        lookup_kind: str | None  (only when intent="lookup")

    IMPORTANT: Lookup intent is detected FIRST (highest priority).
    Ranking intent only fires if there are genuine ranking keywords.
    When a field cannot be reliably determined, it is None (LLM decides).
    """
    q = _normalize(question)
    flat = _no_accent(q)

    # Step 0: Lookup intent — HIGHEST PRIORITY (before ranking check)
    lookup_id = None
    lookup_entity = None
    if _is_lookup_question(question, flat):
        lookup_id = _detect_lookup_id(question, flat)
        lookup_entity = _detect_lookup_entity(question, flat) or _detect_entity(question, flat)

        return {
            "intent": "lookup",
            "entity": lookup_entity,
            "metric": None,
            "time_filter": _detect_time_filter(question, flat),
            "completed_only": False,
            "sort": None,
            "limit": None,
            "lookup_id": lookup_id,
            "lookup_kind": "id",
        }

    # Step 1: Detect intent type (ORDER MATTERS - most specific first)
    # Status breakdown must come before aggregate to avoid misclassification
    if _is_status_breakdown(question, flat):
        intent = "status_breakdown"
    elif _is_ranking_intent(question, flat):
        intent = "ranking"
    elif _is_completed_business(question, flat):
        intent = "aggregate"
    else:
        # Neutral: list or technical
        intent = None  # Let LLM decide

    # Step 2: Detect entity
    entity = _detect_entity(question, flat)

    # Step 3: Detect metric
    metric = _detect_metric(question, flat)

    # Step 4: Time filter
    time_filter = _detect_time_filter(question, flat)

    # Step 5: Completed only
    completed_only = _is_completed_business(question, flat)

    # For status_breakdown, completed_only is always False
    if intent == "status_breakdown":
        completed_only = False

    # Step 6: Sort direction
    sort = _detect_sort(question, flat)

    # Step 7: LIMIT
    limit = _detect_limit(question, flat)
    # If ranking without explicit top N, implied LIMIT 1
    if intent == "ranking" and limit is None:
        limit = 1

    return {
        "intent": intent,
        "entity": entity,
        "metric": metric,
        "time_filter": time_filter,
        "completed_only": completed_only,
        "sort": sort,
        "limit": limit,
        "lookup_id": None,
        "lookup_kind": None,
    }
