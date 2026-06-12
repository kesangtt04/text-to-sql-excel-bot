# -*- coding: utf-8 -*-
"""Entity value resolver — maps user-entered values to schema columns.

Design philosophy:
|- Learn from schema/data, NEVER hard-code brand/product names.
|- Only resolve when confident, based on actual schema values.
|- Stopwords and time tokens are never resolvable as entity values.
|- Build searchable index from schema value_knowledge at resolve time.
|- Support approximate matching via compact normalization.
|- Customer matching requires distinctive phrase, not just common tokens.
|- Legal-only phrases (cong ty tnhh, ky thuat, cong nghe...) NEVER resolve as customer.
|- Product matching requires strong tokens (DIN code, size, numeric) to match.
"""

import logging
import re
import sqlite3
from app.text_normalizer import normalize_for_search, compact_for_search
import unicodedata
from pathlib import Path
from typing import Any, Optional

from rapidfuzz import fuzz

from app.entity_value_index_builder import load_entity_value_index

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# STOP WORDS — NEVER resolvable as entity values.
# ─────────────────────────────────────────────────────────────────────────────

_STOP_WORDS_NFC: frozenset = frozenset({
    "đơn", "hàng", "đơn hàng", "tổng", "số",
    "bao", "nhiêu", "có", "của", "là",
    "tháng", "năm", "quý", "ngày", "tuần",
    "hoàn thành", "hoàn", "đã bán", "bán", "tính",
    "khách hàng", "khách", "sản phẩm", "mặt hàng",
    "hàng", "thương hiệu", "hãng sx",
    "danh mục", "danh", "phân loại", "loại", "category",
    "top", "cao nhất", "nhiều nhất", "ít nhất", "thấp nhất",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with",
    "and", "or", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "can", "this", "that", "these",
    "those", "what", "which", "who", "whom", "whose",
    "brand", "product", "item", "order", "customer", "client",
    "total", "count", "sum", "quantity", "amount",
    "tổng hợp", "chi tiết", "tính năng", "sản xuất",
    "đầu tiên", "cuối cùng", "hiện tại", "trước đây",
    "với", "và", "hay", "được", "ra", "vào", "lên", "xuống", "khỏi",
    "tại", "này", "những", "nhưng", "các", "cũng", "cho", "trong",
    "not", "all", "any", "each", "every",
    # Price/query intent words - should NOT be entity candidates
    "gia", "von", "ban", "nhieu", "la", "nhung", "biet", "hoi", "tim", "xem",
    "trung", "binh", "trung binh", "gia ban", "gia von", "don gia",
    "bao nhieu", "gia ca", "so luong", "doanh thu", "loi nhuan",
    # Vietnamese stop words in various forms
    "cong ty", "cty", "co phan", "co", "jsc", "ltd",
    "thuong mai", "dich vu", "ky thuat", "cong nghe",
    "san xuat", "viet nam", "mtv", "company", "limited",
})

# ─────────────────────────────────────────────────────────────────────────────
# LEGAL_ORG_STOPWORDS — Vietnamese company name tokens that are too common
# to be used as the sole basis for customer matching.
# ─────────────────────────────────────────────────────────────────────────────

LEGAL_ORG_STOPWORDS: frozenset = frozenset({
    # Legal entity types
    "cong_ty", "cong ty", "cty", "cty tnhh", "tnhh",
    "trach nhiem", "huu han", "co phan", "cp", "ctcp",
    "co", "company", "ltd", "jsc", "mtc", "mtvn",
    "hop tac", "htx", "doanh nghiep", "dn",
    # Entity type components
    "trách nhiệm", "trach nhiem", "hữu hạn", "huu han",
    "cổ phần", "co phan", "trading", "import", "export",
    "international", "asia", "vietnam", "việt nam", "viet nam",
    # Common business words
    "thuong mai", "thuong mai", "tm", "tmv",
    "dich vu", "dv", "ky thuat", "kt", "cn",
    "cong nghe", "cntt", "san xuat", "sx",
    "van phong", "dai ly", "chi nhanh", "phong kinh doanh",
    "mat hang", "nhu san xuat", "cung cap",
    "tu van", "xay dung", "dau tu",
    "xuat nhap khau", "xnk",
    # Abbreviated forms
    "nhana", "dtd", "sc", "hc", "mt",
    # Tokens that appear in the middle of company names — not distinctive
    "mtn", "mta", "vna", "vtx", "ntc",
})

# ─────────────────────────────────────────────────────────────────────────────
# LEGAL_ONLY_CUSTOMER_PHRASES — phrases that are purely legal/common tokens
# and MUST NOT be used to resolve a customer.
# ─────────────────────────────────────────────────────────────────────────────

_LEGAL_ONLY_CUSTOMER_PHRASES: frozenset = frozenset({
    # Single legal tokens
    "cong ty", "cty", "tnhh", "co phan", "co",
    "jsc", "ltd", "company", "limited",
    "thuong mai", "dich vu", "ky thuat", "cong nghe",
    "san xuat", "hop tac", "xay dung", "dau tu",
    # 2-word combinations
    "cong ty tnhh", "cty tnhh",
    "thuong mai dich vu", "dich vu ky thuat",
    "ky thuat cong nghe", "cong nghe ky thuat",
    "san xuat va kinh doanh", "sx va kd",
    "viet nam",
})

# ─────────────────────────────────────────────────────────────────────────────
# MULTI-WORD LEGAL ORG STOPWORDS — replace before tokenization so they
# don't produce short n-grams that match customer fuzzy.
# ─────────────────────────────────────────────────────────────────────────────

_MULTI_WORD_LEGAL_ORG_STOPWORDS: list[str] = [
    # All forms — unaccented (these work with normalized input from _normalize)
    "cong ty", "cty tnhh", "co phan", "thuong mai",
    "dich vu", "ky thuat", "cong nghe", "san xuat",
    "hop tac", "doanh nghiep", "trach nhiem huu han",
    "trach nhiem", "huu han", "tnhh", "cty",
    "thuong mai dich vu", "dich vu ky thuat",
    "ky thuat cong nghe", "cong nghe ky thuat",
    "san xuat va kinh doanh", "viet nam",
    # Also add the individual legal tokens as multi-word for completeness
    "cong ty tnhh",
]

# ─────────────────────────────────────────────────────────────────────────────
# INTENT / METRIC / TIME STOP PHRASES — phrase-level stopwords that must be
# removed BEFORE entity extraction. These are multi-word phrases like "số đơn hàng"
# and "doanh thu" that are intent/metric words, NOT entity values.
# ─────────────────────────────────────────────────────────────────────────────

_INTENT_METRIC_STOP_PHRASES: list[str] = [
    # Order count metric phrases (both ASCII and Unicode forms)
    "so don", "so đon",
    "so don hang", "so đơn hàng",
    "don hang", "đơn hàng",
    "so luong don", "số lượng đơn",
    "tong don", "tổng đơn", "tong so don", "tong don hang",
    "doanh thu", "doanh số", "lợi nhuận", "loi nhuan",
    "san pham ban", "khach hang", "khách hàng",
    "bao nhieu", "bao nhiêu",
    # Preposition / direction phrases
    "trong thang", "trong tháng",
    # Metric quantifier
    "may", "mấy",
]

# Sort longest first so we replace multi-word phrases before single words
_INTENT_METRIC_STOP_PHRASES_SORTED: list[str] = sorted(
    _INTENT_METRIC_STOP_PHRASES, key=len, reverse=True
)


# ─────────────────────────────────────────────────────────────────────────────
# PRODUCT STRONG / WEAK TOKEN CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────

# Patterns for strong product identifiers (numeric codes, sizes, DIN, etc.)
_PRODUCT_STRONG_PATTERNS: list[re.Pattern] = [
    re.compile(r"^\d{3,}$"),           # e.g. 304, 316, 933, 934
    re.compile(r"^m\d+", re.IGNORECASE),   # e.g. M8, M12, M14
    re.compile(r"^\d+[.,]\d+$"),      # e.g. 1.25, 2.0
    re.compile(r"^din\d+", re.IGNORECASE),  # e.g. DIN933, DIN934
    re.compile(r"^iso\d+", re.IGNORECASE),
    re.compile(r"^jis\d+", re.IGNORECASE),
    re.compile(r"^unc$", re.IGNORECASE),
    re.compile(r"^unf$", re.IGNORECASE),
    # Model codes with letters: 97804A, 97802A, 2608585882, RP7, WD40, etc.
    re.compile(r"^\d+[a-zA-Z]+$"),       # e.g. 97804a, 2608585882a
    re.compile(r"^[a-zA-Z]+\d+[a-zA-Z]*$"), # e.g. rp7, wd40, abc123
]

# Ton/weight units for strong token matching
_TON_STRONG_UNITS: frozenset = frozenset({
    "tan", "tấn", "t",
    "kg", "lkg",
    "mm", "cm", "m",
})

# Grade/material codes
_GRADE_CODES: frozenset = frozenset({
    "201", "202", "304", "316", "403", "410", "430",
})

# Core product nouns — strong product identifier (distinctive part of name)
_PRODUCT_NOUNS: frozenset = frozenset({
    "bulong", "vít", "vit", "tán", "tan",
    "long đền", "long den", "đệm", "dem",
    "đai ốc", "dai oc", "ốc", "oc",
    "con đội", "con doi", "thước cuốn", "thuoc cuon",
    "thước", "thuoc", "mỏ lết", "mo let",
    "kìm", "kim", "búa", "bua", "dao",
    "máy khoan", "may khoan", "máy cắt", "may cat",
    "cảo", "cao", "dụng cụ", "dung cu",
    "thiết bị", "thiet bi", "lục", "luc",
    "mũi khoan", "mui khoan", "đầu cắt", "dau cat",
    "bạc đạn", "bac dan", "ống nước", "ong nuoc",
    "van", "ctu", "clamp",
})

# Weak tokens — material/finish/common words, insufficient alone for product match
_PRODUCT_WEAK_TOKENS: frozenset = frozenset({
    "inox", "thep", "thép", "inox304", "inox316",
    "nhựa", "nhua", "plastic", "gang", "đồng", "dong",
    "ren", "nhuyễn", "nhuyen", "nhuyên",
    "mạ", "ma", "xi", "xi mạ", "xi ma",
    "màu", "mau", "đen", "den", "bạc", "bac",
    "bóng", "bong", "mờ", "mo",
    "din",          # "din" alone without number is weak
    "size", "loại", "loai", "type", "model",
    "hàng", "hang", "san pham", "sanpham",
    "chính hãng", "chinh hang",
})

# ─────────────────────────────────────────────────────────────────────────────
# Normalization helpers
# ─────────────────────────────────────────────────────────────────────────────

def _no_accent(text: str) -> str:
    """Strip ALL Vietnamese diacritics — alias for _normalize.

    _normalize already does lowercase + strip diacritics + trim.
    This is an alias for compatibility.
    """
    return _normalize(text)

def _normalize(text: str) -> str:
    """Normalize Vietnamese text: lowercase, strip ALL Vietnamese diacritics, trim.

    Uses NFC + strip combining marks + explicit mapping for composed Vietnamese letters.
    This ensures đ -> d, ộ -> o, ấ -> a, etc. regardless of how the character is encoded.

    Examples:
      "Con Đội" -> "con doi"  (đ -> d, ộ -> o)
      "SATA"     -> "sata"
      "Bulong"  -> "bulong"
    """
    if not text:
        return ""
    text = text.lower().strip()
    # NFC: compose for standard combining marks
    nfc = unicodedata.normalize('NFC', text)
    # Strip combining marks
    result = ''.join(c for c in nfc if unicodedata.category(c) != 'Mn')
    # Comprehensive explicit mapping for ALL Vietnamese letters with diacritics
    # This handles both composed (NFC) and decomposed (NFD) forms
    _VN_MAP = {
        # a
        '\u00e0': 'a', '\u00e1': 'a', '\u1ea3': 'a', '\u00e3': 'a', '\u1ea1': 'a',
        '\u00c0': 'a', '\u00c1': 'a', '\u1ea2': 'a', '\u00c3': 'a', '\u1ea0': 'a',
        '\u0103': 'a', '\u0102': 'a',
        '\u00e2': 'a', '\u00c2': 'a',
        '\u1ea4': 'a', '\u1ea5': 'a', '\u1ea6': 'a', '\u1ea7': 'a',
        '\u1ea8': 'a', '\u1ea9': 'a', '\u1eaa': 'a', '\u1eab': 'a',
        '\u1ead': 'a', '\u1eac': 'a',
        '\u1eb0': 'a', '\u1eb1': 'a', '\u1eb2': 'a', '\u1eb3': 'a',
        '\u1eb4': 'a', '\u1eb5': 'a', '\u1eb6': 'a', '\u1eb7': 'a',
        '\u01a1': 'o', '\u01a0': 'o',  # ơ, ư (may appear)
        '\u01af': 'u', '\u01ae': 'u',
        # d
        '\u0111': 'd', '\u0110': 'd',
        # e
        '\u00e8': 'e', '\u00e9': 'e', '\u1ebf': 'e', '\u1ebd': 'e', '\u1ebf': 'e',
        '\u00c8': 'e', '\u00c9': 'e', '\u1ebe': 'e', '\u1ebc': 'e',
        '\u00ea': 'e', '\u00ca': 'e',
        '\u1ec0': 'e', '\u1ec1': 'e', '\u1ec2': 'e', '\u1ec3': 'e',
        '\u1ec4': 'e', '\u1ec5': 'e', '\u1ec6': 'e', '\u1ec7': 'e',
        # i
        '\u00ec': 'i', '\u00ed': 'i', '\u1ec9': 'i', '\u0129': 'i', '\u1ecb': 'i',
        '\u00cc': 'i', '\u00cd': 'i', '\u1ec8': 'i', '\u0128': 'i', '\u1eca': 'i',
        # o
        '\u00f2': 'o', '\u00f3': 'o', '\u1ecf': 'o', '\u00f5': 'o', '\u1ecd': 'o',
        '\u00d2': 'o', '\u00d3': 'o', '\u1ece': 'o', '\u00d5': 'o', '\u1ecc': 'o',
        '\u00f4': 'o', '\u00d4': 'o',
        '\u1ed1': 'o', '\u1ed2': 'o', '\u1ed3': 'o', '\u1ed4': 'o',
        '\u1ed5': 'o', '\u1ed6': 'o', '\u1ed7': 'o', '\u1ed8': 'o',
        '\u01a1': 'o', '\u01a0': 'o',
        '\u1edb': 'o', '\u1edc': 'o', '\u1ed9': 'o', '\u1edd': 'o',
        '\u1ede': 'o', '\u1edf': 'o', '\u1ee0': 'o', '\u1ee1': 'o',
        '\u1ee2': 'o', '\u1ee3': 'o', '\u1ee4': 'o', '\u1ee5': 'o',
        '\u1ee6': 'o', '\u1ee7': 'o', '\u1ee8': 'o', '\u1ee9': 'o',
        '\u1eea': 'o', '\u1eeb': 'o', '\u1eec': 'o', '\u1eed': 'o',
        '\u1eee': 'o', '\u1eef': 'o', '\u1ef0': 'o', '\u1ef1': 'o',
        # u
        '\u00f9': 'u', '\u00fa': 'u', '\u1ee3': 'u', '\u0169': 'u', '\u1ee7': 'u',
        '\u00d9': 'u', '\u00da': 'u', '\u1ee2': 'u', '\u0168': 'u', '\u1ee6': 'u',
        '\u01b0': 'u', '\u01af': 'u',
        '\u1eea': 'u', '\u1ee9': 'u', '\u1eed': 'u', '\u1eec': 'u',
        '\u1ee0': 'u', '\u1eef': 'u', '\u1ee1': 'u', '\u1ee4': 'u',
        '\u1ee5': 'u', '\u1ee8': 'u', '\u1ee7': 'u', '\u1ee2': 'u',
        '\u1ee9': 'u', '\u1ee8': 'u', '\u1eea': 'u', '\u1ee4': 'u',
        # y
        '\u1ef3': 'y', '\u1ef4': 'y', '\u1ef7': 'y', '\u1ef9': 'y', '\u1ef5': 'y',
        '\u1ef2': 'y', '\u1ef6': 'y', '\u1ef8': 'y', '\u00dd': 'y', '\u0178': 'y',
    }
    for viet, ascii_char in _VN_MAP.items():
        result = result.replace(viet, ascii_char)
    return result


def _strip_punct_and_collapse(text: str) -> str:
    """Remove punctuation and collapse whitespace."""
    text = re.sub(r"['''\"'`'""«»「」『]+", "", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _compact_normalize(text: str) -> str:
    """Compact normalization: lowercase, strip accents, remove all spaces and separators.

    Examples:
      "NACHI"     -> "nachi"
      "na chi"    -> "nachi"
      "na-chi"    -> "nachi"
      "na_chi"    -> "nachi"
      "n a c h i" -> "nachi"
      "SATA 91311A" -> "sata91311a"
      "M8x20"     -> "m8x20"
      "M8x20"     -> "m8x20"
      "con đoi"   -> "condoi"  (strips ơ accent so matches "doi" compact)
      "Con Đội"   -> "condoi"  (same result as "doi")
    """
    if not text:
        return ""
    base = _normalize(text)  # lowercase, NFD, strip accents
    # Then collapse separators
    compact = re.sub(r"[\s\-_\.,'x*/]+", "", base)
    return compact


def extract_product_strong_tokens(text: str) -> list[str]:
    """Extract strong tokens from a product description.

    Strong tokens include: product nouns (bulong, tan...), numeric codes,
    model codes (97804A, RP7), DIN codes, size specs (M8, M12, 304, 316...),
    and ton specs (4tan, 8tan).

    Examples:
      "Bulong Inox 304 DIN933 M8x20" -> ["bulong", "304", "din933", "m8", "20", "m8x20"]
      "Tan Inox 316 DIN934 M12x1.25 Ren Nhuyen" -> ["tan", "316", "din934", "m12", "1.25", "m12x125"]
      "Con Đội 8 Tấn SATA 97804A" -> ["con doi", "8", "tan", "sata", "97804a"]
      "Con Đội 4 Tấn SATA 97802A" -> ["con doi", "4", "tan", "sata", "97802a"]
    """
    norm = _normalize(text)
    # Normalize M-size separators (including Unicode ×) before tokenization
    norm = re.sub(r"m(\d+)[xX\xd7\xD7*.\-](\d+(?:\.\d+)?)", r"m\g<1> \g<2>", norm)
    # Normalize "8 tan", "8 tấn", "8tấn" -> "8 tan"
    norm = re.sub(r"(\d+)\s*(tan|tấn|t)\b", r"\1 tan", norm, flags=re.IGNORECASE)
    tokens = norm.split()
    strong: list[str] = []

    for tok in tokens:
        # Check if it's a strong pattern
        is_strong = False
        for pat in _PRODUCT_STRONG_PATTERNS:
            if pat.match(tok):
                is_strong = True
                break
        if is_strong:
            strong.append(tok)
            # Also add size variant M8x20 if separated as M8 and 20
            m_match = re.match(r"^m(\d+)$", tok)
            num_match = re.match(r"^\d+$", tok)
            if m_match:
                # Look for adjacent number token
                idx = tokens.index(tok)
                for j in range(idx + 1, min(idx + 3, len(tokens))):
                    nt = tokens[j]
                    if re.match(r"^\d+$", nt) or re.match(r"^\d+\.\d+$", nt):
                        strong.append(f"{tok}x{nt}")
                        break
            continue

        # Check if it's a ton unit with number (e.g., "8tan" or "8 tan")
        # Already normalized to "8 tan" above
        if tok in ("tan", "tấn", "t") and tok != tokens[0]:
            # Check if previous token is a number
            idx = tokens.index(tok)
            if idx > 0:
                prev = tokens[idx - 1]
                if re.match(r"^\d+$", prev):
                    strong.append(f"{prev}tan")
                    strong.append(tok)  # also add "tan"
                    continue

        # Check if it's a product noun
        if tok in _PRODUCT_NOUNS:
            strong.append(tok)

        # Check for standalone grade codes (201, 304, 316)
        if tok in _GRADE_CODES:
            strong.append(tok)

    return strong


def _is_stop_word(norm_token: str) -> bool:
    """Check if a normalized token is a stopword."""
    if not norm_token or len(norm_token) < 2:
        return True
    if norm_token in _STOP_WORDS_NFC:
        return True
    return False


def _is_legal_org_stopword(norm_token: str) -> bool:
    """Check if a normalized token is a legal org stopword."""
    return norm_token in LEGAL_ORG_STOPWORDS


def _is_legal_only_customer_phrase(phrase: str) -> bool:
    """Return True if phrase is purely composed of legal/common business tokens.

    Examples returning True:
      - "cong ty"
      - "cong ty tnhh"
      - "ky thuat"
      - "dich vu ky thuat"
      - "cong nghe"
      - "ty tnhh" (all tokens are legal org stopwords)

    Examples returning False:
      - "nhat tinh" (has distinctive token)
      - "van viet rico" (has distinctive tokens)
      - "abc co phan" (has distinctive token "abc")
    """
    if not phrase:
        return True
    norm = _normalize(phrase).strip()
    if not norm:
        return True

    # Check exact match in hardcoded set
    if norm in _LEGAL_ONLY_CUSTOMER_PHRASES:
        return True

    # Tokenize
    tokens = norm.split()

    # If the phrase contains at least one non-legal, non-stopword token, it's not legal-only
    has_distinctive = False
    for tok in tokens:
        if tok and not _is_stop_word(tok) and not _is_legal_org_stopword(tok):
            has_distinctive = True
            break

    if not has_distinctive:
        return True

    return False


# ─────────────────────────────────────────────────────────────────────────────
# TIME-SERIES PHRASE PATTERNS — words that indicate time-series intent,
# NOT entity values. Stripped from entity candidate extraction.
# ─────────────────────────────────────────────────────────────────────────────

_TIME_SERIES_PHRASE_PATTERNS: list[re.Pattern] = [
    re.compile(r"\bqua\s+cac\s+thang\b", re.IGNORECASE),
    re.compile(r"\btheo\s+thang\b", re.IGNORECASE),
    re.compile(r"\btung\s+thang\b", re.IGNORECASE),
    re.compile(r"\bmoi\s+thang\b", re.IGNORECASE),
    re.compile(r"\bhang\s+thang\b", re.IGNORECASE),
    re.compile(r"\bqua\s+cac\s+nam\b", re.IGNORECASE),
    re.compile(r"\btheo\s+nam\b", re.IGNORECASE),
    re.compile(r"\btung\s+nam\b", re.IGNORECASE),
    re.compile(r"\btheo\s+quy\b", re.IGNORECASE),
    re.compile(r"\btung\s+quy\b", re.IGNORECASE),
    re.compile(r"\bmoi\s+quy\b", re.IGNORECASE),
    re.compile(r"\bhang\s+quy\b", re.IGNORECASE),
    re.compile(r"\bhang\s+nam\b", re.IGNORECASE),
    re.compile(r"\bdai\s+han\b", re.IGNORECASE),
]

# ─────────────────────────────────────────────────────────────────────────────
# ORDER_SYSTEM_TYPE EXPLICIT TRIGGERS — order_system_type only resolves
# when user explicitly asks about order type/system.
# ─────────────────────────────────────────────────────────────────────────────

_ORDER_SYSTEM_TYPE_TRIGGERS: frozenset = frozenset({
    "loai don", "loai don hang",
    "loai he thong", "loai he thong don",
    "he thong don", "he thong don hang",
    "order system type", "order_system_type", "system type",
    "loại đơn", "loại hệ thống", "hệ thống đơn",
})


def _remove_intent_metric_phrases(norm_question: str) -> str:
    """Remove intent/metric/time stop phrases from normalized question.

    Removes multi-word phrases like "số đơn", "đơn hàng", "doanh thu", "tháng", etc.
    before entity extraction, so these words don't get matched as entity values.
    Also removes standalone numbers (from time expressions like "tháng 3", "năm 2026")
    and all time number pairs (e.g. "thang 3" -> both removed).

    The `norm_question` input should already be lowercase (from _normalize).
    This function further normalizes to strip accents so that Unicode phrases
    like "số đơn" match ASCII forms like "so don".

    Example:
      "so don hang sata thang 3" -> "sata "
      "so đơn hàng sata tháng 3" -> "sata "
      "doanh thu bosch thang 1"  -> "bosch "
      "tong don sata nam 2026"     -> "sata "
    """
    # Normalize input: use NFC + strip accents so both Unicode and ASCII forms match
    # NFC normalizes to composed form, then we strip accents
    nfd = unicodedata.normalize('NFC', norm_question.lower())
    cleaned = ''.join(
        c for c in nfd
        if unicodedata.category(c) != 'Mn'  # strip combining marks (accents)
    )

    # Step 1: Remove time expressions WITH their number tokens first
    # e.g. "thang 3" -> both removed, "nam 2026" -> both removed
    time_num_pattern = re.compile(
        r"\b(thang|nam|quy|ngay|tuan)\s*(\d+)\b",
        re.IGNORECASE
    )
    cleaned = time_num_pattern.sub(' ', cleaned)

    # Step 2: Remove intent/metric stop phrases (both ASCII and Unicode forms)
    for phrase in _INTENT_METRIC_STOP_PHRASES_SORTED:
        # Replace with space (not empty) to avoid joining adjacent words
        pattern = re.compile(r'\b' + re.escape(phrase) + r'\b', re.IGNORECASE)
        cleaned = pattern.sub(' ', cleaned)

    # Step 3: Remove standalone number tokens (they're time references)
    cleaned = re.sub(r'\b\d+\b', ' ', cleaned)

    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def _remove_time_expressions(norm_question: str) -> tuple[str, list[str]]:
    """Remove time expressions and time-series phrases from normalized question.

    Strips both:
    - "thang 3", "nam 2024" type expressions (number tokens)
    - "qua cac thang", "theo thang", "tung thang" phrase patterns
    """
    removed_numbers: list[str] = []

    # Remove time-series phrase patterns
    cleaned = norm_question
    for pat in _TIME_SERIES_PHRASE_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Remove "thang X", "nam X", "quy X" number tokens
    time_pattern = re.compile(
        r"\b(thang|nam|quy|ngay|tuan)\s*(\d+)",
        re.IGNORECASE
    )
    def replacer(m):
        removed_numbers.append(m.group(2))
        return " "
    cleaned = time_pattern.sub(replacer, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, removed_numbers


def _has_explicit_order_system_type_trigger(question: str) -> bool:
    """Return True if question explicitly asks about order system type.

    Only allow order_system_type resolution when user explicitly asks about
    order type/system (e.g., "loại đơn 3", "order system type 3").
    NOT for questions about products that happen to contain numbers.
    """
    norm = _normalize(question)
    # Check each trigger phrase
    for trigger in _ORDER_SYSTEM_TYPE_TRIGGERS:
        if trigger in norm:
            return True
    return False


def _has_product_technical_tokens(norm_question: str) -> bool:
    """Return True if question contains product-like technical tokens.

    These indicate the user is asking about a product, NOT order system type:
    - DIN codes: din933, din934
    - Size specs: m8, m12, m8x20, m12x125
    - Material/product nouns: bulong, tan, vit, long den, inox
    - Material codes: 304, 316
    """
    # Check for DIN codes
    if re.search(r"\bdin\d+\b", norm_question):
        return True
    # Check for M-size specs
    if re.search(r"\bm\d+", norm_question):
        return True
    # Check for product nouns
    if any(pnoun in norm_question for pnoun in _PRODUCT_NOUNS):
        return True
    # Check for material codes (3-digit numbers that could be 304/316)
    if re.search(r"\b(304|316|303|201)\b", norm_question):
        return True
    # Check for material words
    if re.search(r"\b(inox|thep|nhua|gang)\b", norm_question):
        return True
    return False


def _is_number_token(norm_token: str) -> bool:
    """Check if normalized token is just a number."""
    return bool(re.match(r"^\d+$", norm_token))


def _mask_multi_word_legal_org(text: str) -> str:
    """Replace multi-word legal org stopwords with placeholder before tokenization.

    This prevents "cong ty" from producing short n-grams that match fuzzy.
    """
    masked = text
    for phrase in sorted(_MULTI_WORD_LEGAL_ORG_STOPWORDS, key=len, reverse=True):
        # Replace with underscore-separated tokens so we can detect them later
        placeholder = "_".join(phrase.split())
        masked = masked.replace(phrase, placeholder)
    return masked


def _extract_distinctive_phrase(norm_phrase: str) -> str:
    """Extract distinctive phrase from a customer/organization name.

    Removes legal org stopwords and returns the meaningful distinctive part.
    E.g. "CÔNG TY TNHH KY THUAT CONG NGHE NHAT TINH" -> "nhat tinh" (distinctive)
    E.g. "CONG TY TNHH VAN VIET RICO" -> "van viet rico" (distinctive)
    """
    # Step 1: Mask multi-word legal org stopwords
    phrase = _mask_multi_word_legal_org(norm_phrase)

    # Step 2: Split by space and filter
    tokens = phrase.split()
    distinctive: list[str] = []
    for token in tokens:
        if "_" in token:
            # This was a masked multi-word stopword — check if it's legal-only
            parts = token.split("_")
            full_combined = " ".join(parts)
            if _is_legal_org_stopword(full_combined) or _is_stop_word(full_combined):
                continue
            # Multi-word legal form: skip all parts if combined is legal-only
            if _is_legal_only_customer_phrase(full_combined):
                continue
            # Otherwise, include non-stopword individual parts
            for part in parts:
                if _is_stop_word(part):
                    continue
                if _is_legal_org_stopword(part):
                    continue
                if _is_legal_only_customer_phrase(part):
                    continue
                distinctive.append(part)
        elif not _is_stop_word(token) and not _is_legal_org_stopword(token):
            if _is_legal_only_customer_phrase(token):
                continue
            distinctive.append(token)

    result = " ".join(distinctive)
    return result


def _customer_match_contains_distinctive(
    user_phrase: str,
    matched_value_norm: str,
) -> bool:
    """Check if matched customer value contains the user's distinctive phrase.

    E.g. user_phrase = "cong ty tnhh ky thuat cong nghe nhat tinh"
          matched_value_norm = "cong ty tnhh ky thuat cong nghe nhat tinh"
          -> True (distinctive = "nhat tinh" is in matched_value)

    E.g. user_phrase = "cong ty tnhh ky thuat cong nghe nhat tinh"
          matched_value_norm = "cong ty tnhh van viet rico"
          -> False (distinctive = "nhat tinh" NOT in matched_value)
    """
    distinctive = _extract_distinctive_phrase(user_phrase)
    if not distinctive:
        return False
    # distinctive phrase must appear in matched value
    return distinctive in matched_value_norm


def _extract_candidate_phrases(norm_question: str) -> list[dict]:
    """Extract candidate phrases for entity matching.

    Returns [{"norm": "...", "compact": "...", "is_single": bool}, ...]
    Sorted by length descending.

    NOTE: Legal-only customer phrases are excluded for customer role hints.
    """
    stripped = _strip_punct_and_collapse(norm_question)

    # Step 1: Remove intent/metric stop phrases FIRST
    # This prevents "số đơn hàng" from being matched as a brand/entity phrase
    cleaned = _remove_intent_metric_phrases(stripped)

    # Step 2: Remove time expressions and time-series phrases
    cleaned, _ = _remove_time_expressions(cleaned)

    # Step 3: Build accent-stripped version for stop word checking.
    # This ensures that "đơn" (Unicode) and "don" (ASCII) are both recognized
    # as stop words. The original cleaned text (with accents) is kept for
    # candidate generation to preserve the correct spelling.
    accent_stripped = ''.join(
        c for c in unicodedata.normalize('NFC', cleaned)
        if unicodedata.category(c) != 'Mn'
    )
    words_for_stop_check = accent_stripped.split()
    words_original = cleaned.split()

    # Build kept_words: only non-stopword, non-number, non-legal-org words
    # Use accent-stripped words for stop word detection
    kept_indices: list[int] = []
    for i, w in enumerate(words_for_stop_check):
        if (not _is_stop_word(w)
                and not _is_number_token(w)
                and not _is_legal_org_stopword(w)):
            kept_indices.append(i)

    # Build kept_words from original text using same indices
    kept_words: list[str] = [words_original[i] for i in kept_indices]

    candidates: list[dict] = []

    # FIX: Extract "sale 112" pattern as salesperson ID candidates
    # Pattern: [sale keyword] [number] -> treat as salesperson ID like SO_Sale_ID
    _sale_keywords = {"sale", "sales", "sale_id", "nhan_vien", "nhanvien", "nv"}
    for i, w in enumerate(words_for_stop_check):
        if w in _sale_keywords and i + 1 < len(words_for_stop_check):
            next_w = words_for_stop_check[i + 1]
            if _is_number_token(next_w):
                # Extract "sale 112" as single candidate for salesperson matching
                orig_phrase = words_original[i] + " " + next_w if i < len(words_original) else w + " " + next_w
                candidates.append({
                    "norm": orig_phrase,
                    "compact": compact_for_search(orig_phrase),
                    "is_single": True,
                })
                # Also add the number alone as candidate
                candidates.append({
                    "norm": next_w,
                    "compact": next_w,
                    "is_single": True,
                })

    # N-grams from kept_words (4-word down to 2-word)
    for n in range(min(4, len(kept_words)), 1, -1):
        for i in range(len(kept_words) - n + 1):
            gram_words = kept_words[i:i + n]
            if _is_stop_word(accent_stripped.split()[kept_indices[i + n - 1]] if kept_indices else gram_words[-1]):
                continue
            gram = " ".join(gram_words)
            candidates.append({
                "norm": gram,
                "compact": compact_for_search(gram),
                "is_single": False,
            })

    # Single tokens from kept_words
    for w in kept_words:
        w_stripped = ''.join(
            c for c in unicodedata.normalize('NFC', w)
            if unicodedata.category(c) != 'Mn'
        )
        compact_w = _compact_normalize(w_stripped)
        if len(compact_w) >= 2:
            candidates.append({
                "norm": w,
                "compact": compact_w,
                "is_single": True,
            })

    # Compact candidates from accent-stripped words (including stopwords)
    # Handles spaced brand names like "n a c h i" where "a" is a stopword.
    # Use accent-stripped words since they're normalized and consistent.
    accent_stripped_words = [w for w in accent_stripped.split() if not _is_number_token(w)]
    for n in range(3, min(8, len(accent_stripped_words) + 1)):
        for i in range(len(accent_stripped_words) - n + 1):
            chunk = accent_stripped_words[i:i + n]
            phrase = " ".join(chunk)
            compact = compact_for_search(phrase)
            if len(compact) >= 3:
                candidates.append({
                    "norm": phrase,
                    "compact": compact,
                    "is_single": False,
                })

    # Deduplicate by norm form
    seen: set = set()
    unique: list[dict] = []
    for c in candidates:
        key = c["norm"]
        if key not in seen:
            seen.add(key)
            unique.append(c)

    unique.sort(key=lambda x: len(x["norm"]), reverse=True)
    return unique


# ─────────────────────────────────────────────────────────────────────────────
# In-memory cache for entity_value_index (loaded once, reused across requests)
# ─────────────────────────────────────────────────────────────────────────────

_ENTITY_INDEX_CACHE: dict[str, dict[str, Any] | None] = {}

def _get_cached_entity_index(table_name: str) -> dict[str, Any] | None:
    """Get entity_value_index from in-memory cache or load from disk."""
    if table_name not in _ENTITY_INDEX_CACHE:
        _ENTITY_INDEX_CACHE[table_name] = load_entity_value_index(table_name)
    return _ENTITY_INDEX_CACHE[table_name]


def clear_entity_index_cache(table_name: str | None = None) -> None:
    """Clear the in-memory entity index cache.
    
    Call this after rebuilding the entity_value_index.
    If table_name is None, clears all cached indexes.
    """
    global _ENTITY_INDEX_CACHE
    if table_name:
        _ENTITY_INDEX_CACHE.pop(table_name, None)
    else:
        _ENTITY_INDEX_CACHE.clear()


def _build_schema_index(schema: dict) -> list[dict]:
    """Build a searchable index from entity_value_index.json (real data) or schema value_knowledge.

    Priority:
    1. entity_value_index.json — reads ACTUAL distinct values from SQLite with frequency.
       This is the PRIMARY source and MUST be used when available.
       Uses in-memory cache for performance (loaded once per process).
    2. schema["value_knowledge"] — fallback to schema's value_knowledge.
    3. column profiles — last resort.

    Also loads entity_pairs for ID lookup support.

    Each entry stores both normalized and compact forms for flexible matching.
    """
    table_name = schema.get("table_name", "")
    schema_index: list[dict] = []

    # ── Priority 1: entity_value_index (ACTUAL data from SQLite) ───────────
    # Uses in-memory cache for performance
    if table_name:
        evi_index = _get_cached_entity_index(table_name)
        if evi_index and "columns" in evi_index:
            for col_name, col_info in evi_index["columns"].items():
                role = col_info.get("semantic_role", "unknown")
                for entry in col_info.get("values", []):
                    if not entry.get("norm"):
                        continue
                    schema_index.append({
                        "column": col_name,
                        "role": role,
                        "value": entry.get("raw", ""),
                        "norm_value": entry.get("norm", ""),
                        "compact_value": entry.get("compact", entry.get("norm", "")),
                        "freq": entry.get("freq", 0),
                        "freq_percent": entry.get("freq_percent", 0),
                        "norm_column": col_info.get("norm_column"),
                        "compact_column": col_info.get("compact_column"),
                        "is_id_column": col_info.get("is_id_column", False),
                        "source": "entity_value_index",
                    })

            # Also load entity_pairs for ID lookup
            entity_pairs = evi_index.get("entity_pairs", {})
            if entity_pairs:
                logger.debug(
                    f"[resolver] Loaded entity_pairs from entity_value_index for '{table_name}': "
                    f"roles={list(entity_pairs.keys())}"
                )
                # entity_pairs is stored separately, used in _match_id_lookup
                # (not added to schema_index — handled in resolve_entity_values)

    # ── Priority 2: value_knowledge ─────────────────────────────────────────
    if not schema_index:  # Only if no entity_value_index
        columns = schema.get("columns", [])
        sem = schema.get("semantic_roles", {})
        vk = schema.get("value_knowledge", {})

        role_by_col: dict = {}
        for role, rinfo in sem.items():
            for key in ["id_columns", "name_columns", "code_columns", "columns"]:
                for col in rinfo.get(key, []):
                    role_by_col[col] = role

        if vk:
            for col_name, info in vk.items():
                role = info.get("role", "unknown")
                if role == "unknown":
                    role = role_by_col.get(col_name, "unknown")
                search_idx = info.get("searchable_index", [])
                for entry in search_idx:
                    if not entry.get("normalized_value"):
                        continue
                    schema_index.append({
                        "column": col_name,
                        "role": role,
                        "value": entry.get("value", ""),
                        "norm_value": entry.get("normalized_value", ""),
                        "compact_value": entry.get("compact_value", compact_for_search(entry.get("value", ""))),
                        "freq": 0,
                        "freq_percent": 0,
                        "source": "value_knowledge",
                    })
        else:
            # Fallback to column profiles
            for col in columns:
                cname = col.get("name", "")
                role = role_by_col.get(cname, "unknown")
                if role == "unknown":
                    continue

                top_vals = col.get("top_values", [])
                sample_vals = col.get("sample_values", [])
                norm_top = col.get("normalized_top_values", [])

                vals_source = list(top_vals) if top_vals else list(sample_vals)
                norms_source = list(norm_top) if norm_top else [_normalize(v) for v in vals_source]

                for orig, norm in zip(vals_source, norms_source):
                    if not norm or not orig:
                        continue
                    schema_index.append({
                        "column": cname,
                        "role": role,
                        "value": orig,
                        "norm_value": norm,
                        "compact_value": compact_for_search(orig),
                        "freq": 0,
                        "freq_percent": 0,
                        "source": "column_profiles",
                    })

    return schema_index


def _match_full_question_exact(norm_question: str, schema_index: list[dict]) -> dict | None:
    """Prefer an exact full-phrase entity match before token decomposition."""
    if not norm_question:
        return None
    compact_q = compact_for_search(norm_question)
    exact_entries = [
        e for e in schema_index
        if e.get("norm_value") == norm_question or e.get("compact_value") == compact_q
    ]
    if not exact_entries:
        return None

    strong_tokens = extract_product_strong_tokens(norm_question)

    def rank(entry: dict) -> tuple[int, float]:
        role = entry.get("role", "")
        col = (entry.get("column") or "").lower()
        if strong_tokens and role == "product" and col == "part_description":
            return (0, -float(entry.get("freq", 0) or 0))
        if role == "category" and "category" in col:
            return (1, -float(entry.get("freq", 0) or 0))
        if role == "brand":
            return (2, -float(entry.get("freq", 0) or 0))
        if role == "product":
            return (3, -float(entry.get("freq", 0) or 0))
        return (9, -float(entry.get("freq", 0) or 0))

    entry = sorted(exact_entries, key=rank)[0]
    candidate = {
        "norm": norm_question,
        "compact": compact_q,
        "is_single": len(norm_question.split()) == 1,
    }
    match = _make_match(candidate, entry, "=", 0.99, "full_phrase_exact", "entity_value_index_full_phrase")
    match["enforce"] = True
    match["phrase_type"] = "FULL_PRODUCT_PHRASE" if strong_tokens and entry.get("role") == "product" else "CATEGORY_PHRASE"
    match["user_strong_tokens"] = strong_tokens
    return match


def _score_product_strong_tokens(user_tokens: list[str], candidate_tokens: list[str]) -> float:
    """Score how well candidate's strong tokens match user's strong tokens.

    Returns 0.0 if any critical mismatch (DIN code, size, product noun).
    Returns 0.0-1.0 based on token overlap otherwise.
    """
    if not user_tokens:
        return 1.0  # No strong tokens = lenient

    user_set = set(user_tokens)
    cand_set = set(candidate_tokens)

    # Critical mismatch checks — DIN codes, sizes, product nouns
    user_din = {t for t in user_set if t.startswith("din") and re.match(r"^din\d+$", t)}
    user_sizes = {t for t in user_set if re.match(r"^m\d+", t)}
    user_nouns = user_set & _PRODUCT_NOUNS

    cand_din = {t for t in cand_set if t.startswith("din") and re.match(r"^din\d+$", t)}
    cand_sizes = {t for t in cand_set if re.match(r"^m\d+", t)}
    cand_nouns = cand_set & _PRODUCT_NOUNS

    mismatch_reasons: list[str] = []

    # If user specifies DIN, candidate MUST have same DIN
    if user_din and cand_din:
        if user_din != cand_din:
            mismatch_reasons.append(f"DIN_mismatch(user={user_din}, cand={cand_din})")
            return 0.0  # DIN mismatch — reject

    # If user specifies sizes, candidate should have same size family
    if user_sizes and cand_sizes:
        # Normalize sizes to "m{N}x{M}" format
        def norm_size(s):
            m = re.match(r"m(\d+)[xX\xd7\xD7*.\-]?(\d*\.?\d*)", s)
            if m:
                major = m.group(1)
                minor = m.group(2) or ""
                return f"m{major}x{minor}"
            # Handle plain "m8" (no separator)
            m2 = re.match(r"m(\d+)$", s)
            if m2:
                return f"m{m2.group(1)}x"
            return s
        user_norms = {norm_size(s) for s in user_sizes}
        cand_norms = {norm_size(s) for s in cand_sizes}
        if user_norms and cand_norms and user_norms != cand_norms:
            mismatch_reasons.append(f"Size_mismatch(user={user_norms}, cand={cand_norms})")
            return 0.0  # Size mismatch — reject

    # If user specifies product noun (bulong vs tan), candidate must match
    if user_nouns and cand_nouns:
        if user_nouns != cand_nouns:
            mismatch_reasons.append(f"Noun_mismatch(user={user_nouns}, cand={cand_nouns})")
            return 0.0  # Product type mismatch — reject

    # Score overlap
    overlap = len(user_set & cand_set)
    total = len(user_set)
    if total == 0:
        return 1.0

    # Also check material/grade mismatch (304 vs 316) — grade numbers
    user_grades = {t for t in user_set if re.match(r"^\d{3}$", t)}
    cand_grades = {t for t in cand_set if re.match(r"^\d{3}$", t)}
    if user_grades and cand_grades:
        if user_grades != cand_grades:
            mismatch_reasons.append(f"Grade_mismatch(user={user_grades}, cand={cand_grades})")
            return 0.0  # Grade mismatch — reject

    score = overlap / total

    logger.debug(
        f"[strong_tokens] score={score:.2f} user={user_set} cand={cand_set} "
        f"overlap={user_set & cand_set} mismatch_reasons={mismatch_reasons or 'none'}"
    )
    return score


def _get_strong_token_comparison(
    user_tokens: list[str],
    candidate_tokens: list[str],
) -> dict:
    """Return detailed comparison of strong tokens between user and candidate.

    Returns dict with matched, mismatched, and missing tokens for debugging.
    """
    if not user_tokens:
        return {"matched": [], "mismatched": [], "missing": [], "user_grades": set(), "cand_grades": set()}

    user_set = set(user_tokens)
    cand_set = set(candidate_tokens)

    matched = list(user_set & cand_set)

    # Build mismatch reasons (same logic as _score)
    mismatched: list[str] = []

    user_din = {t for t in user_set if t.startswith("din") and re.match(r"^din\d+$", t)}
    cand_din = {t for t in cand_set if t.startswith("din") and re.match(r"^din\d+$", t)}
    if user_din and cand_din and user_din != cand_din:
        mismatched.append(f"DIN:{user_din}!={cand_din}")

    user_sizes = {t for t in user_set if re.match(r"^m\d+", t)}
    cand_sizes = {t for t in cand_set if re.match(r"^m\d+", t)}
    if user_sizes and cand_sizes:
        def norm_size(s):
            m = re.match(r"m(\d+)[xX\xd7\xD7*.\-]?(\d*\.?\d*)", s)
            if m:
                return f"m{m.group(1)}x{m.group(2)}"
            m2 = re.match(r"m(\d+)$", s)
            if m2:
                return f"m{m2.group(1)}x"
            return s
        if {norm_size(s) for s in user_sizes} != {norm_size(s) for s in cand_sizes}:
            mismatched.append(f"Size:{user_sizes}!={cand_sizes}")

    user_nouns = user_set & _PRODUCT_NOUNS
    cand_nouns = cand_set & _PRODUCT_NOUNS
    if user_nouns and cand_nouns and user_nouns != cand_nouns:
        mismatched.append(f"Noun:{user_nouns}!={cand_nouns}")

    user_grades = {t for t in user_set if re.match(r"^\d{3}$", t)}
    cand_grades = {t for t in cand_set if re.match(r"^\d{3}$", t)}
    if user_grades and cand_grades and user_grades != cand_grades:
        mismatched.append(f"Grade:{user_grades}!={cand_grades}")

    missing = list(user_set - cand_set)

    return {
        "matched": matched,
        "mismatched": mismatched,
        "missing": missing,
        "user_grades": user_grades,
        "cand_grades": cand_grades,
    }


def _match_product_with_strong_tokens(
    user_tokens: list[str],
    candidate_norm: str,
) -> float:
    """Score product candidate against user's strong tokens.

    Returns 0.0 if reject, 0.0-1.0 for valid match.
    """
    cand_tokens = extract_product_strong_tokens(candidate_norm)
    return _score_product_strong_tokens(user_tokens, cand_tokens)


def _match_candidate_to_index(
    candidate: dict,
    schema_index: list[dict],
    role_hint: str | None = None,
    user_question_norm: str = "",
    _norm_lookup: dict | None = None,
    _compact_lookup: dict | None = None,
) -> Optional[dict]:
    """Match a candidate phrase against the schema index.

    Strategies (tried in order, highest confidence wins):
    1. Exact normalized match (score 0.98) — O(1) via hash lookup
    2. Compact exact match (score 0.97) — O(1) via hash lookup
    3. Compact contains (score 0.92) — for codes like "91311a" in "91311-A"
       NOTE: for customer role, COMPACT CONTAINS is skipped (too loose)
    4. Single-token exact (case-insensitive) for brand/product_code/customer_id (0.95)
    5. Phrase in schema value (score 0.88) — customer: requires distinctive validation
    6. Schema value in phrase (score 0.85)
    7. Fuzzy (score >= 0.90) — only for long text (>= 10 chars, >= 3 words)
       with strong token validation for product role.
       NOTE: skipped for legal-only customer phrases.
    8. SPECIAL: Salesperson ID numeric match (score 0.98) — for "sale 112" pattern
       Matches a bare number to SO_Sale_ID column where schema stores "112.0" (float)

    Uses norm_column/compact_column from entity_value_index when available.
    """
    phrase_norm = candidate["norm"]
    phrase_compact = candidate["compact"]
    is_single = candidate["is_single"]

    if not phrase_norm:
        return None

    # ── SPECIAL: Salesperson ID numeric match ──
    # Handle "sale 112" -> match "112.0" in SO_Sale_ID column
    # This catches patterns where user says "sale 112" and schema stores 112.0
    if is_single and re.match(r"^\d{2,3}$", phrase_norm) and role_hint == "salesperson":
        for entry in schema_index:
            col = entry.get("column", "").lower()
            if "sale" in col and ("id" in col or "code" in col):
                val = str(entry.get("value", ""))
                # Match: "112" matches "112.0" or "112"
                if val.rstrip("0").rstrip(".") == phrase_norm or val == phrase_norm:
                    return {
                        "column": entry.get("column"),
                        "value": phrase_norm,  # Return the number, not "112.0"
                        "operator": "=",
                        "confidence": 0.98,
                        "role": "salesperson",
                        "match_type": "salesperson_id_numeric",
                        "source": "schema_value_numeric_match",
                    }

    # Reject legal-only customer phrases immediately
    if role_hint == "customer" and _is_legal_only_customer_phrase(phrase_norm):
        return None

    # Even without role_hint, skip legal-only phrases for customer fuzzy/phrase matching
    is_legal_only = _is_legal_only_customer_phrase(phrase_norm)

    best_match: Optional[dict] = None
    best_score = 0.0

    # ── FAST-PATH: O(1) exact match via hash lookup (avoid O(n) loop) ──
    # These lookups are pre-built in resolve_entity_values and passed in
    if _norm_lookup is not None and phrase_norm in _norm_lookup:
        for entry in _norm_lookup[phrase_norm]:
            best_score = 0.98
            best_match = _make_match(candidate, entry, "=", 0.98, "exact", "schema_value_exact_match")
            break  # Take first match for exact

    if _compact_lookup is not None and phrase_compact and phrase_compact in _compact_lookup:
        if best_score < 0.97:
            for entry in _compact_lookup[phrase_compact]:
                best_score = 0.97
                best_match = _make_match(candidate, entry, "=", 0.97, "compact_exact", "schema_value_compact_match")
                break

    # Early exit if we have a very high confidence match (no need for fuzzy)
    if best_score >= 0.95:
        return best_match

    # Extract strong tokens for product validation
    user_strong_tokens: list[str] = []
    if role_hint == "product" and user_question_norm:
        user_strong_tokens = extract_product_strong_tokens(user_question_norm)

    # Track if we already have a "good enough" match to skip expensive fuzzy
    _skip_fuzzy = best_score >= 0.88

    for entry in schema_index:
        norm_val = entry.get("norm_value", "")
        compact_val = entry.get("compact_value", "")
        role = entry.get("role", "unknown")
        entry_source = entry.get("source", "unknown")

        if not norm_val:
            continue

        # Skip entries already matched via fast-path (exact norm match)
        if norm_val == phrase_norm:
            continue  # Already handled by fast-path

        # ── 3. Compact contains ──
        #    - customer role (too loose, matches wrong customers)
        #    - legal-only phrases
        #    - role is salesperson (email addresses match compact fragments)
        if not (role_hint == "customer" or is_legal_only or role == "salesperson"):
            if phrase_compact and compact_val:
                if len(phrase_compact) >= 2 and len(compact_val) >= 2:
                    if phrase_compact in compact_val or compact_val in phrase_compact:
                        # Single-token compact_contains is loose — give lower score
                        # Multi-word phrase (>= 2 tokens) compact_contains gets higher score
                        if len(phrase_norm.split()) >= 2:
                            score = 0.88
                        else:
                            score = 0.80
                        if score > best_score:
                            best_score = score
                            best_match = _make_match(candidate, entry, "LIKE", score, "compact_contains", "schema_value_compact_match")

        # 4. Single token exact for brand/code/id
        if is_single and phrase_norm == norm_val.lower():
            if role in ("brand", "product_code", "customer_id"):
                score = 0.95
                if score > best_score:
                    best_score = score
                    best_match = _make_match(candidate, entry, "=", score, "exact_case_insensitive", "schema_value_exact_match")

        # 5. Phrase in schema value
        if phrase_norm in norm_val:
            single_word_schema = len(norm_val.split()) == 1
            if not single_word_schema:
                score = 0.88
                if score > best_score:
                    best_score = score
                    best_match = _make_match(candidate, entry, "LIKE", score, "phrase_in_value", "schema_value_phrase_match")

        # 6. Schema value in phrase
        if norm_val in phrase_norm and len(norm_val) >= 4:
            single_word_schema = len(norm_val.split()) == 1
            if not single_word_schema and len(phrase_norm) <= len(norm_val) + 3:
                score = 0.85
                if score > best_score:
                    best_score = score
                    best_match = _make_match(candidate, entry, "LIKE", score, "value_in_phrase", "schema_value_phrase_match")

        # ── EARLY EXIT: Skip expensive fuzzy matching if we already have a good match ──
        # Fuzzy matching is O(n) with rapidfuzz and is the main performance bottleneck.
        # If we already have score >= 0.88 (phrase_in_value), that's usually sufficient.
        if best_score >= 0.88:
            return best_match

        # 7. Fuzzy for long phrases (with strong token validation for product)
        # Only run if no good match yet (score < 0.88)
        phrase_words = phrase_norm.split()
        # Skip fuzzy for:
        # - legal-only customer phrases (never fuzzy-match "cong ty tnhh")
        # - category questions (product tokens from "danh muc X" should not fuzzy-match X as product)
        if not (is_legal_only and role_hint == "customer") and role_hint != "category":
            if len(phrase_words) >= 3 and len(phrase_norm) >= 10:
                ratio = fuzz.ratio(phrase_norm, norm_val) / 100.0
                partial = fuzz.partial_ratio(phrase_norm, norm_val) / 100.0
                best_fuzzy = max(ratio, partial)
                if best_fuzzy >= 0.90 and best_fuzzy > best_score:
                    # For product fuzzy, additionally validate strong tokens
                    if role_hint == "product" and user_strong_tokens:
                        strong_score = _match_product_with_strong_tokens(user_strong_tokens, norm_val)
                        if strong_score == 0.0:
                            continue
                        # Downgrade score if strong token overlap is low
                        adjusted_score = best_fuzzy * (0.5 + 0.5 * strong_score)
                        best_score = adjusted_score
                        best_match = _make_match(
                            candidate, entry,
                            "LIKE" if adjusted_score < 0.95 else "=",
                            adjusted_score, "fuzzy_strong", "schema_value_fuzzy_match"
                        )
                    else:
                        best_score = best_fuzzy
                        best_match = _make_match(
                            candidate, entry,
                            "LIKE" if best_fuzzy < 0.95 else "=",
                            best_fuzzy, "fuzzy", "schema_value_fuzzy_match"
                        )

    return best_match


def _match_customer_distinctive(
    phrase_norm: str,
    schema_index: list[dict],
) -> Optional[dict]:
    """Match a customer phrase using distinctive phrase extraction.

    Only matches if:
    1. distinctive phrase is found in the schema value
    2. distinctive phrase is >= 2 tokens or >= 6 chars
    3. distinctive phrase is NOT purely legal/org stopwords
    """
    distinctive = _extract_distinctive_phrase(phrase_norm)
    if len(distinctive) < 3:
        return None

    # Reject if distinctive is purely legal-only
    if _is_legal_only_customer_phrase(distinctive):
        return None

    # Check if distinctive is substantial enough
    dist_tokens = distinctive.split()
    if len(dist_tokens) == 1 and len(distinctive) < 6:
        return None

    best_match: Optional[dict] = None
    best_score = 0.0

    for entry in schema_index:
        if entry.get("role") != "customer":
            continue
        norm_val = entry["norm_value"]
        if not norm_val:
            continue

        # Check if distinctive phrase is in the schema value
        if distinctive in norm_val:
            score = 0.96
            if score > best_score:
                best_score = score
                best_match = _make_match(
                    {"norm": distinctive, "compact": compact_for_search(distinctive), "is_single": False},
                    entry, "LIKE", score, "distinctive_phrase", "customer_distinctive_match"
                )
            continue

        # Check if distinctive matches compact
        dist_compact = compact_for_search(distinctive)
        entry_compact = entry.get("compact_value", "")
        if dist_compact and entry_compact:
            if dist_compact == entry_compact:
                score = 0.95
                if score > best_score:
                    best_score = score
                    best_match = _make_match(
                        {"norm": distinctive, "compact": dist_compact, "is_single": False},
                        entry, "=", score, "distinctive_compact", "customer_distinctive_match"
                    )

    return best_match


def _make_match(
    candidate: dict,
    entry: dict,
    operator: str,
    score: float,
    match_type: str,
    source: str,
) -> dict:
    """Create a resolved filter dict from a match.

    Uses norm_column and compact_column from entity_value_index when available,
    falling back to original column + _norm/_compact naming convention.
    """
    col = entry.get("column", "")
    # Use explicit norm_column if available (from entity_value_index)
    norm_col = entry.get("norm_column") or f"{col}_norm"
    compact_col = entry.get("compact_column") or f"{col}_compact"

    return {
        "raw_text": candidate["norm"],
        "column": col,
        "norm_column": norm_col,
        "compact_column": compact_col,
        "value": entry.get("value", ""),
        "norm_value": entry.get("norm_value", ""),
        "operator": operator,
        "confidence": score,
        "role": entry.get("role", "unknown"),
        "match_type": match_type,
        "source": source,
        "freq": entry.get("freq", 0),
        "freq_percent": entry.get("freq_percent", 0),
    }


def _post_filter_results(results: list[dict], role_hint: str | None = None) -> list[dict]:
    """Filter out false-positive resolved filters."""
    filtered: list[dict] = []

    for r in results:
        raw = r.get("raw_text", "")
        role = r.get("role", "")
        confidence = r.get("confidence", 0)
        match_type = r.get("match_type", "")
        is_single = " " not in raw

        if _is_stop_word(raw):
            continue

        # Reject legal-only customer phrases
        if role in ("customer",) and _is_legal_only_customer_phrase(raw):
            continue

        if is_single and role in ("category",):
            continue
        if is_single and role in ("product", "customer"):
            if match_type not in ("exact", "exact_case_insensitive", "compact_exact", "compact_contains", "distinctive_phrase"):
                continue
        if confidence < 0.75:
            continue
        if is_single and len(raw) < 2:
            continue
        if match_type == "fuzzy" and len(raw) < 6:
            continue

        # For customer role: require distinctive phrase, not just legal tokens
        if role == "customer":
            distinctive = _extract_distinctive_phrase(_normalize(raw))
            if _is_legal_only_customer_phrase(distinctive):
                continue

        # For product role: reject if only weak tokens matched
        if role == "product" and role_hint == "product":
            user_tokens = extract_product_strong_tokens(raw)

        # Keep the _adjusted_score if present
        filtered.append(r)

    return filtered


def _get_sqlite_fallback_values(
    table_name: str,
    column: str,
    limit: int = 100,
) -> list[str]:
    """Get distinct values from SQLite for a column as a fallback."""
    try:
        from app.db_engine import get_db
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute(f"SELECT DISTINCT {column} FROM \"{table_name}\" WHERE {column} IS NOT NULL LIMIT ?", (limit,))
        return [str(row[0]) for row in cursor.fetchall()]
    except Exception as e:
        logger.warning(f"SQLite fallback failed for {column}: {e}")
        return []


def _score_candidate_with_role_bonus(
    match: dict,
    candidate: dict,
) -> tuple[float, str]:
    """Apply role-based scoring bonus/penalty to a match.

    Bonuses:
    - Exact single-value match from entity_value_index: +0.02
    - Category role match (exact/compact): +0.05 bonus over product
    - Brand role match (exact/compact): +0.03 bonus over product
    - Customer role match (exact/compact): +0.03 bonus
    - CATEGORY EXACT MATCH vs PRODUCT PARTIAL: +0.10 bonus (CRITICAL)
      This ensures "Con Đội" in leaf_category_name beats "Con Đội" in part_description.

    Penalties:
    - Product match when question is NOT about product detail: -0.05
    - Part_description match when same value exists in category: -0.20
      (This handles the case where exact match IS in category but we found partial in product too)

    Returns (adjusted_score, reason).
    """
    base_score = match.get("confidence", 0.0)
    role = match.get("role", "unknown")
    column = match.get("column", "")
    entry_source = match.get("source", "unknown")
    match_type = match.get("match_type", "")
    raw_text = match.get("raw_text", "")

    adjusted = base_score
    reasons: list[str] = []

    # Bonus: exact single-value match from entity_value_index
    if entry_source == "entity_value_index" and match_type in ("exact", "compact_exact"):
        adjusted += 0.02
        reasons.append("exact_value_from_index")

    # Bonus: category role (category matches beat product matches)
    if role == "category":
        adjusted += 0.05
        reasons.append("category_priority")
        # CRITICAL: if this is an exact match in category column AND
        # the same phrase might also match product column,
        # add extra bonus so category wins.
        if match_type in ("exact", "compact_exact"):
            adjusted += 0.05
            reasons.append("category_exact_override")
    elif role == "brand":
        # Bonus: only for high-quality matches
        if match_type in ("exact", "compact_exact", "phrase_in_value", "exact_case_insensitive"):
            adjusted += 0.03
            reasons.append("brand_priority")
        # Penalty: brand match is almost certainly wrong if raw_text is much longer than matched value
        # e.g. "top nhieu don nhat" -> "TOP" (17 chars vs 3 chars) is NOT a brand filter
        matched_val = match.get("value", "")
        if matched_val and len(raw_text) > len(matched_val) * 2.5:
            adjusted -= 0.30
            reasons.append("brand_mismatch_penalty")
    elif role == "customer":
        adjusted += 0.03
        reasons.append("customer_priority")

    # Penalty: product match when question is NOT about product detail
    if role == "product" and column == "part_description":
        # Only penalize if not a strong technical token match
        user_tokens = extract_product_strong_tokens(raw_text)
        if not user_tokens:
            adjusted -= 0.05
            reasons.append("product_partial_penalty")

    return adjusted, "; ".join(reasons)


def _get_role_priority(role: str) -> int:
    """Return numeric priority for a semantic role (lower = higher priority).

    Used as tiebreaker when scores are close:
    - category/brand/customer/salesperson are preferred over product
    - Exact/compact matches in category/brand/customer beat loose matches elsewhere
    """
    priorities = {
        "category": 1,
        "brand": 2,
        "customer": 3,
        "salesperson": 4,
        "order": 5,
        "product": 6,
        "unknown": 7,
    }
    return priorities.get(role, 99)


def _classify_phrase_type(
    user_phrase: str,
    matched_value: str,
    matched_column: str,
    schema_index: list[dict],
) -> str:
    """Classify phrase type: CATEGORY_PHRASE or FULL_PRODUCT_PHRASE.

    Rules:
    - CATEGORY_PHRASE: Exact match in category columns AND no strong product tokens.
      Examples: "Con Đội", "Siết Cổ Dê Inox 201"
    - FULL_PRODUCT_PHRASE: Has strong product tokens (model codes, ton specs, sizes).
      Examples: "Con Đội 8 Tấn SATA 97804A", "Bulong Inox 304 DIN933 M8x20"
    """
    # Check if matched column is a category column
    category_columns = {
        "leaf_category_name", "level1_category_name", "level2_category_name",
        "level3_category_name", "category_name", "category",
    }
    is_category_column = matched_column.lower() in category_columns

    # Extract strong tokens from user phrase
    norm_phrase = _normalize(user_phrase)
    strong_tokens = extract_product_strong_tokens(norm_phrase)

    # Also check for model code patterns directly (e.g., 97804A, 97802A)
    has_model_code = bool(re.search(r"\d+[a-zA-Z]", norm_phrase))

    # Check for ton specs
    has_ton_spec = bool(re.search(r"\d+\s*(tan|tấn|t)\b", user_phrase, re.IGNORECASE))

    # Check for strong technical tokens
    has_strong_tokens = len(strong_tokens) > 0

    # FULL_PRODUCT_PHRASE if:
    # 1. Has model code (e.g., 97804A)
    # 2. Has ton spec (e.g., "8 tấn")
    # 3. Has many strong tokens (DIN + size + grade + product noun)
    # 4. Matched column is part_description/part_number (it's a product)
    is_product_column = matched_column.lower() in {
        "part_description", "part_number", "product_description",
        "product_name", "item_description",
    }

    if is_product_column:
        return "FULL_PRODUCT_PHRASE"

    if has_model_code:
        return "FULL_PRODUCT_PHRASE"

    if has_ton_spec:
        return "FULL_PRODUCT_PHRASE"

    if has_strong_tokens and len(strong_tokens) >= 2:
        # Multiple strong tokens = likely a specific product
        # Check if any token is a model code or ton spec
        for tok in strong_tokens:
            if re.match(r"^\d+[a-zA-Z]+$", tok):  # model code like 97804a
                return "FULL_PRODUCT_PHRASE"
            if re.match(r"^\d+tan$", tok, re.IGNORECASE):  # ton spec like "8tan"
                return "FULL_PRODUCT_PHRASE"
            if re.match(r"^\d{4,}[a-zA-Z]*$", tok):  # long numeric code
                return "FULL_PRODUCT_PHRASE"

    # If matched in category column and no strong tokens = CATEGORY_PHRASE
    if is_category_column and not has_strong_tokens:
        return "CATEGORY_PHRASE"

    # If matched in category column but has only weak tokens = still CATEGORY_PHRASE
    if is_category_column:
        return "CATEGORY_PHRASE"

    # Default: check schema index for category match
    for entry in schema_index:
        if entry.get("norm_value") == _normalize(user_phrase):
            col = entry.get("column", "").lower()
            if col in category_columns:
                return "CATEGORY_PHRASE"

    # Check if user phrase exactly matches a known category value
    for entry in schema_index:
        col = entry.get("column", "").lower()
        if col in category_columns:
            norm_val = entry.get("norm_value", "")
            if norm_val == _normalize(user_phrase):
                return "CATEGORY_PHRASE"

    return "FULL_PRODUCT_PHRASE"


def _validate_strong_token_match(
    user_phrase: str,
    candidate_value: str,
) -> tuple[bool, str]:
    """Validate that candidate product matches user's strong tokens.

    Returns (is_valid, error_reason).
    If user phrase has strong tokens (model, ton, size, DIN),
    candidate must contain ALL of them. Otherwise returns False.

    Examples:
      User: "Con Đội 8 Tấn SATA 97804A" -> strong_tokens = ["8", "tan", "97804a"]
      Candidate: "Con Đội 4 Tấn SATA 97802A" -> NOT valid (missing 8, 97804a)
      Candidate: "Con Đội 8 Tấn SATA 97804A" -> VALID
    """
    user_norm = _normalize(user_phrase)
    cand_norm = _normalize(candidate_value)

    user_tokens = extract_product_strong_tokens(user_norm)
    cand_tokens = extract_product_strong_tokens(cand_norm)

    if not user_tokens:
        return True, ""

    user_set = set(user_tokens)
    cand_set = set(cand_tokens)

    # Find missing strong tokens
    missing_tokens = []
    mismatch_reasons = []

    # Critical tokens: model codes (e.g., 97804a, 97802a)
    user_models = {t for t in user_set if re.match(r"^\d+[a-zA-Z]+$", t)}
    cand_models = {t for t in cand_set if re.match(r"^\d+[a-zA-Z]+$", t)}

    # If user has model codes, candidate MUST have exact match
    if user_models:
        if not cand_models:
            missing_tokens.extend(user_models)
            mismatch_reasons.append(f"model code(s) {user_models} missing in candidate")
        else:
            # Check for exact match
            missing_models = user_models - cand_models
            if missing_models:
                missing_tokens.extend(missing_models)
                mismatch_reasons.append(f"model code(s) {missing_models} do not match candidate models {cand_models}")

    # Critical tokens: ton specs (e.g., "8tan", "4tan")
    user_tons = {t for t in user_set if re.match(r"^\d+tan$", t, re.IGNORECASE)}
    cand_tons = {t for t in cand_set if re.match(r"^\d+tan$", t, re.IGNORECASE)}

    if user_tons:
        if not cand_tons:
            missing_tokens.extend(user_tons)
            mismatch_reasons.append(f"ton spec(s) {user_tons} missing in candidate")
        else:
            missing_tons = user_tons - cand_tons
            if missing_tons:
                missing_tokens.extend(missing_tons)
                mismatch_reasons.append(f"ton spec(s) {missing_tons} do not match candidate ton specs {cand_tons}")

    # Critical tokens: DIN codes
    user_din = {t for t in user_set if t.startswith("din") and re.match(r"^din\d+$", t)}
    cand_din = {t for t in cand_set if t.startswith("din") and re.match(r"^din\d+$", t)}

    if user_din and cand_din and user_din != cand_din:
        missing_tokens.extend(user_din - cand_din)
        mismatch_reasons.append(f"DIN mismatch: user has {user_din}, candidate has {cand_din}")

    # Critical tokens: sizes (m8, m12)
    user_sizes = {t for t in user_set if re.match(r"^m\d+", t)}
    cand_sizes = {t for t in cand_set if re.match(r"^m\d+", t)}

    if user_sizes and cand_sizes and user_sizes != cand_sizes:
        missing_tokens.extend(user_sizes - cand_sizes)
        mismatch_reasons.append(f"size mismatch: user has {user_sizes}, candidate has {cand_sizes}")

    # Critical tokens: product nouns (bulong vs tan)
    user_nouns = user_set & _PRODUCT_NOUNS
    cand_nouns = cand_set & _PRODUCT_NOUNS

    if user_nouns and cand_nouns and user_nouns != cand_nouns:
        missing_tokens.extend(user_nouns - cand_nouns)
        mismatch_reasons.append(f"product noun mismatch: user has {user_nouns}, candidate has {cand_nouns}")

    if missing_tokens or mismatch_reasons:
        error_msg = f"ENTITY_RESOLUTION_MISMATCH: User phrase '{user_phrase}' has strong tokens {list(user_set)}, but candidate value '{candidate_value}' has {list(cand_set)}. Missing/mismatched: {mismatch_reasons or missing_tokens}. Strong tokens must match exactly. Do not fuzzy match different model codes or ton specs."
        return False, error_msg

    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# ID Lookup support — maps numeric IDs to entity names
# ─────────────────────────────────────────────────────────────────────────────

def _match_id_lookup(
    question: str,
    schema: dict,
) -> Optional[dict]:
    """Check if question is an ID lookup and match to entity.

    Detects patterns like:
    - "id này 36017 là của brand nào"
    - "brand id 36017 là gì"
    - "mã 36017 thuộc thương hiệu nào"

    Returns a resolved filter with:
    - entity role (brand/customer/product/salesperson/category/order)
    - id_column (e.g. brand_id)
    - id_value (e.g. "36017")
    - name columns for display
    """
    table_name = schema.get("table_name", "")
    if not table_name:
        return None

    norm_q = _normalize(question)
    flat = _no_accent(norm_q)

    # Extract numeric ID
    id_patterns = [
        r"\b(?:id|mã|ma|code)\s*(?:này|nay)?\s*[:=]*\s*(\d{1,})",
        r"\b(\d{1,})\s+là\s+id\b",
        r"\b(\d{4,5})\b",
    ]
    id_number = None
    for pat in id_patterns:
        m = re.search(pat, flat, re.IGNORECASE)
        if m:
            id_number = m.group(1)
            break

    if not id_number:
        return None

    # Determine expected entity type
    # Use ordered list to prioritize specific roles (salesperson before customer)
    entity_keywords_ordered = [
        # Specific phrases first (higher priority)
        ("salesperson", ["nhan vien sale", "nv sale", "sale name", "sale ten", "nhanvien sale", "sale nhanvien"]),
        ("brand", ["thuong hieu", "brand", "hang sx", "hang san xuat", "thuong hieu nao", "thuong hieu gi"]),
        ("product", ["san pham", "product", "mat hang", "san pham nao", "san pham gi"]),
        ("customer", ["khach hang", "customer", "khachhang", "cong ty nao", "cong ty gi", "org nao", "org gi"]),
        # General keywords (lower priority)
        ("salesperson", ["sale", "nhan vien", "nhanvien", "sale nao", "sale gi"]),
        ("category", ["danh muc", "category", "phan loai", "loai"]),
        ("order", ["order", "don hang", "đơn hàng", "hoa don"]),
    ]
    
    entity_role = None
    for role, kws in entity_keywords_ordered:
        if any(kw in flat for kw in kws):
            entity_role = role
            break

    # Load entity_pairs from index (uses in-memory cache for performance)
    evi_index = _get_cached_entity_index(table_name)
    if not evi_index:
        return None

    entity_pairs = evi_index.get("entity_pairs", {})
    if not entity_pairs:
        return None

    # Try to match: check entity_pairs for the ID
    # Normalize id_number for comparison (strip ".0" suffix for float IDs)
    id_number_normalized = id_number
    if id_number.endswith(".0"):
        id_number_normalized = id_number[:-2]
    
    roles_to_check = [entity_role] if entity_role else list(entity_pairs.keys())

    for role in roles_to_check:
        pairs = entity_pairs.get(role, [])
        for pair in pairs:
            pair_id_str = str(pair.get("id_value", ""))
            # Also normalize pair_id for comparison (strip ".0" suffix)
            pair_id_normalized = pair_id_str
            if pair_id_str.endswith(".0"):
                pair_id_normalized = pair_id_str[:-2]
            
            if pair_id_normalized == id_number_normalized:
                id_col = pair.get("id_column", "")
                display_cols = pair.get("display_columns", {})
                # Get the first display column name
                display_col_name = next(iter(display_cols.keys()), id_col)
                display_val = next(iter(display_cols.values()), id_number)

                return {
                    "raw_text": f"id {id_number}",
                    "column": id_col,
                    "norm_column": id_col,
                    "compact_column": id_col,
                    "value": id_number,
                    "norm_value": id_number,
                    "operator": "=",
                    "confidence": 0.99,
                    "role": role,
                    "match_type": "id_lookup",
                    "source": "entity_pairs",
                    "is_id_lookup": True,
                    "lookup_id": id_number,
                    "lookup_id_column": id_col,
                    "lookup_display_column": display_col_name,
                    "lookup_display_value": display_val,
                    "freq": pair.get("frequency", 0),
                    "freq_percent": 0,
                }

    return None


def _find_column_for_role(schema: dict, role: str) -> tuple[str, str, str]:
    """Find column, norm_column, and compact_column for a given semantic role."""
    sem = schema.get("semantic_roles", {})
    if role == "brand":
        brand_info = sem.get("brand", {})
        cols = brand_info.get("name_columns") or brand_info.get("columns")
        if cols:
            c = cols[0]
            return c, f"{c}_norm", f"{c}_compact"
        for col in schema.get("columns", []):
            name = col["name"]
            if "brand" in name.lower():
                return name, f"{name}_norm", f"{name}_compact"
    elif role == "category":
        cat_info = sem.get("category", {})
        cols = cat_info.get("name_columns") or cat_info.get("columns")
        if cols:
            c = cols[0]
            return c, f"{c}_norm", f"{c}_compact"
        for col in schema.get("columns", []):
            name = col["name"]
            if "category" in name.lower() or "danh_muc" in name.lower():
                return name, f"{name}_norm", f"{name}_compact"
    elif role == "model_code":
        prod_info = sem.get("product", {})
        cols = prod_info.get("code_columns")
        if cols:
            c = cols[0]
            return c, f"{c}_norm", f"{c}_compact"
        for col in schema.get("columns", []):
            name = col["name"]
            if "number" in name.lower() or "code" in name.lower() or "sku" in name.lower():
                return name, f"{name}_norm", f"{name}_compact"
    elif role == "product_spec":
        prod_info = sem.get("product", {})
        cols = prod_info.get("name_columns") or prod_info.get("columns")
        if cols:
            c = cols[0]
            return c, f"{c}_norm", f"{c}_compact"
        for col in schema.get("columns", []):
            name = col["name"]
            if "description" in name.lower() or "product_name" in name.lower() or "desc" in name.lower():
                return name, f"{name}_norm", f"{name}_compact"

    # Default fallback to description column
    desc_col = None
    for col in schema.get("columns", []):
        name = col["name"]
        if "description" in name.lower() or "desc" in name.lower():
            desc_col = name
            break
    if not desc_col:
        for col in schema.get("columns", []):
            name = col["name"]
            if "name" in name.lower():
                desc_col = name
                break
    if desc_col:
        return desc_col, f"{desc_col}_norm", f"{desc_col}_compact"
    return "part_description", "part_description_norm", "part_description_compact"


def extract_product_components(phrase: str, table_name: str) -> dict:
    """Extract category, brand, spec, and model terms from a product phrase."""
    index = _get_cached_entity_index(table_name)
    if not index:
        return {}

    # Get values for brand, category, part_number, part_description
    brand_vals = set()
    category_vals = set()
    part_number_vals = set()
    part_desc_vals = set()
    
    brand_val_to_col = {}
    category_val_to_col = {}
    part_number_val_to_col = {}
    part_desc_val_to_col = {}

    for col_name, col_idx in index.get("columns", {}).items():
        role = col_idx.get("semantic_role", "").lower()
        col_lower = col_name.lower()
        
        # Extract all normalized values
        vals = {val_entry["norm"] for val_entry in col_idx.get("values", [])}
        
        if role == "brand" or "brand" in col_lower:
            brand_vals.update(vals)
            for v in vals:
                if v not in brand_val_to_col or "name" in col_lower:
                    brand_val_to_col[v] = col_name
        elif role == "category" or "category" in col_lower:
            category_vals.update(vals)
            for v in vals:
                if v not in category_val_to_col or "leaf" in col_lower or "name" in col_lower:
                    category_val_to_col[v] = col_name
        elif "number" in col_lower or "code" in col_lower:
            part_number_vals.update(vals)
            for v in vals:
                part_number_val_to_col[v] = col_name
        elif "description" in col_lower:
            part_desc_vals.update(vals)
            for v in vals:
                part_desc_val_to_col[v] = col_name

    # Clean and normalize the input phrase
    norm_phrase = _normalize(phrase).strip()
    words = norm_phrase.split()

    category_terms = []
    brand_terms = []
    model_codes = []
    spec_terms = []
    product_name_terms = []
    
    term_to_col = {}
    used_indices = set()

    # 1. Look for Model Codes (letters+numbers or digits with len >= 4)
    model_pattern = re.compile(r"^(?:[a-z]+[0-9]+[a-z]*|[0-9]+[a-z]+|[0-9]{4,})$")
    
    # Check 1-grams, 2-grams for model codes
    for i in range(len(words)):
        if i in used_indices:
            continue
        w = words[i]
        # Check if it matches model code pattern or exists in part_number index
        if model_pattern.match(w) or w in part_number_vals:
            model_codes.append(w)
            used_indices.add(i)
            # Find matching column
            col = part_number_val_to_col.get(w)
            if not col:
                for c_val in part_number_vals:
                    if w in c_val:
                        col = part_number_val_to_col.get(c_val)
                        break
            if col:
                term_to_col[w] = col
            continue
            
        # Check if 2-gram matches a part number (like "sat 97802a")
        if i + 1 < len(words) and (i+1) not in used_indices:
            gram2 = f"{words[i]} {words[i+1]}"
            if gram2 in part_number_vals:
                model_codes.append(gram2)
                used_indices.add(i)
                used_indices.add(i+1)
                col = part_number_val_to_col.get(gram2)
                if col:
                    term_to_col[gram2] = col

    # 2. Look for Spec Terms (numbers + units, dimensions, m8, din933, etc.)
    spec_pattern = re.compile(r"^(\d+(?:-\d+)?\s*(?:tan|tấn|mm|cm|m|kg|din|t|g)|m\d+|din\d+|304|316)$", re.IGNORECASE)
    
    i = 0
    while i < len(words):
        if i in used_indices:
            i += 1
            continue
        w = words[i]
        
        # Check M-size or grade
        if re.match(r"^(m\d+|din\d+|304|316)$", w, re.IGNORECASE):
            term = _normalize(w)
            spec_terms.append(term)
            used_indices.add(i)
            term_to_col[term] = "part_description"
            i += 1
            continue
            
        # Check number + unit (e.g. "4" and "tan")
        if re.match(r"^\d+(?:-\d+)?$", w) and i + 1 < len(words) and (i+1) not in used_indices:
            next_w = words[i+1]
            if next_w in ("tan", "tan", "t", "mm", "cm", "m", "kg", "g"):
                term = f"{w} {next_w}"
                spec_terms.append(term)
                used_indices.add(i)
                used_indices.add(i+1)
                term_to_col[term] = "part_description"
                i += 2
                continue
                
        # Check if single token matches spec_pattern
        if spec_pattern.match(w):
            term = _normalize(w)
            spec_terms.append(term)
            used_indices.add(i)
            term_to_col[term] = "part_description"
            
        i += 1

    # 3. Look for Brand Names (n-grams matching brand_vals)
    for n in range(2, 0, -1):
        for i in range(len(words) - n + 1):
            if any(idx in used_indices for idx in range(i, i + n)):
                continue
            gram = " ".join(words[i:i + n])
            if gram in brand_vals:
                brand_terms.append(gram)
                col = brand_val_to_col.get(gram)
                if col:
                    term_to_col[gram] = col
                for idx in range(i, i + n):
                    used_indices.add(idx)

    # 4. Look for Category Names (n-grams matching category_vals or prefix of category_vals)
    for n in range(3, 0, -1):
        for i in range(len(words) - n + 1):
            if any(idx in used_indices for idx in range(i, i + n)):
                continue
            gram = " ".join(words[i:i + n])
            if gram.isdigit() and len(gram) <= 2:
                continue
            
            is_match = False
            matched_c_val = None
            for c_val in category_vals:
                if c_val == gram or c_val.startswith(gram + " "):
                    is_match = True
                    matched_c_val = c_val
                    break
            if is_match:
                category_terms.append(gram)
                col = category_val_to_col.get(gram) or category_val_to_col.get(matched_c_val)
                if col:
                    term_to_col[gram] = col
                for idx in range(i, i + n):
                    used_indices.add(idx)

    # 5. Remaining words are product name terms
    for i, w in enumerate(words):
        if i not in used_indices:
            if len(w) >= 2 and w not in ("inox", "ren", "xi", "ma"):
                product_name_terms.append(w)

    return {
        "category_terms": category_terms,
        "product_name_terms": product_name_terms,
        "spec_terms": spec_terms,
        "brand_terms": brand_terms,
        "model_codes": model_codes,
        "term_to_col": term_to_col,
        "raw_product_phrase": phrase,
    }


def resolve_entity_values(
    question: str,
    schema: dict,
    table_name: str,
) -> list[dict]:
    """Resolve user-entered entity values from a question against a schema.

    This function NEVER hard-codes values. It learns from entity_value_index
    (actual data from SQLite) or schema value_knowledge to match user input
    to actual database values.

    Resolution priority:
    1. ID lookup: if question asks "id X là brand/customer/product nào" -> ID lookup
    2. Exact value match in category/brand/customer columns (highest confidence)
    3. Exact value match in product columns (only when question has strong product tokens)
    4. Partial match in any entity column

    The resolver prioritizes:
    - Category matches over product matches for the same entity phrase
    - Exact matches in the correct column over partial matches
    - Brand/customer/salesperson over product for ambiguous phrases

    IMPORTANT: "Con Đội" must map to leaf_category_name (category), NOT part_description.
    This is enforced by exact match priority + role bonus.

    Customer matching requires a distinctive phrase — legal-only phrases like
    "cong ty tnhh" or "ky thuat cong nghe" are never resolved.

    Product matching validates strong tokens (DIN code, size, product noun) —
    weak matches based only on "inox" or "din" alone are rejected.

    Debug output includes full resolution trace for troubleshooting.
    """
    if not question or not schema:
        return []

    norm_question = _normalize(question)

    # ── Step 0: Check for ID lookup ──────────────────────────────────────
    id_lookup_result = _match_id_lookup(question, schema)
    if id_lookup_result:
        logger.info(
            f"[resolver] ID LOOKUP DETECTED: id={id_lookup_result.get('lookup_id')}, "
            f"entity={id_lookup_result.get('role')}, "
            f"id_col={id_lookup_result.get('lookup_id_column')}, "
            f"display_col={id_lookup_result.get('lookup_display_column')}, "
            f"display_val={id_lookup_result.get('lookup_display_value')}"
        )
        return [id_lookup_result]

    candidate_phrases = _extract_candidate_phrases(norm_question)

    if not candidate_phrases:
        return []

    schema_index = _build_schema_index(schema)
    if not schema_index:
        return []

    # ── Build per-column lookup for exact matches (entity_value_index) ────────
    # Maps (col_norm_value) -> entry for fast exact lookup
    full_exact = _match_full_question_exact(norm_question, schema_index)
    if full_exact:
        logger.info(
            f"[resolver] Full phrase exact match: {question[:80]} -> "
            f"{full_exact.get('column')}={full_exact.get('value')}"
        )
        return [full_exact]

    exact_match_map: dict[tuple[str, str], dict] = {}
    for entry in schema_index:
        key = (entry.get("column", ""), entry.get("norm_value", ""))
        if key not in exact_match_map:
            exact_match_map[key] = entry

    # Detect entity hint from question
    role_hint = None
    if any(kw in norm_question for kw in ["thuong hieu", "brand"]):
        role_hint = "brand"
    elif any(kw in norm_question for kw in ["khach hang", "customer", "cong ty"]):
        role_hint = "customer"
    elif any(kw in norm_question for kw in ["san pham", "product", "mat hang"]):
        role_hint = "product"
    elif any(kw in norm_question for kw in ["danh muc", "category", "phan loai"]):
        role_hint = "category"
    elif any(kw in norm_question for kw in ["sale", "nhan vien"]):
        role_hint = "salesperson"

    # Detect product hint from strong technical tokens (bulong, din933, m8, 304, etc.)
    if role_hint is None:
        if _has_product_technical_tokens(norm_question):
            role_hint = "product"
            logger.debug(f"[resolver] Auto-detected 'product' role from strong tokens in: {norm_question[:80]}")

    # Extract user strong tokens early (for both resolver AND fallback generation)
    user_strong_tokens: list[str] = []
    if role_hint == "product" and norm_question:
        user_strong_tokens = extract_product_strong_tokens(norm_question)

    # ── Step 0.5: Product component decomposition ──────────────────────────
    # Run generic product component decomposition if this is a product-hinted question
    decomposed_filters = []
    has_decomposed = False
    
    if (role_hint == "product" or user_strong_tokens) and table_name:
        components = extract_product_components(question, table_name)
        
        found_components_count = (
            (1 if components.get("category_terms") else 0) +
            (1 if components.get("brand_terms") else 0) +
            (1 if components.get("model_codes") else 0) +
            (1 if components.get("spec_terms") else 0)
        )
        
        if found_components_count >= 2:
            logger.info(f"[resolver] Decomposing product phrase: {components}")
            
            if components.get("category_terms"):
                for term in components["category_terms"]:
                    col = components.get("term_to_col", {}).get(term)
                    if not col:
                        col, _, _ = _find_column_for_role(schema, "category")
                    norm_col = f"{col}_norm"
                    compact_col = f"{col}_compact"
                    decomposed_filters.append({
                        "raw_text": term,
                        "column": col,
                        "norm_column": norm_col,
                        "compact_column": compact_col,
                        "value": term,
                        "norm_value": term,
                        "operator": "LIKE",
                        "confidence": 0.98,
                        "role": "category",
                        "match_type": "decomposed_category",
                        "source": "product_component_parsing",
                        "enforce": True,
                    })
                    
            if components.get("brand_terms"):
                for term in components["brand_terms"]:
                    col = components.get("term_to_col", {}).get(term)
                    if not col:
                        col, _, _ = _find_column_for_role(schema, "brand")
                    norm_col = f"{col}_norm"
                    compact_col = f"{col}_compact"
                    decomposed_filters.append({
                        "raw_text": term,
                        "column": col,
                        "norm_column": norm_col,
                        "compact_column": compact_col,
                        "value": term,
                        "norm_value": term,
                        "operator": "LIKE",
                        "confidence": 0.98,
                        "role": "brand",
                        "match_type": "decomposed_brand",
                        "source": "product_component_parsing",
                        "enforce": True,
                    })
                    
            if components.get("model_codes"):
                for term in components["model_codes"]:
                    col = components.get("term_to_col", {}).get(term)
                    if not col:
                        col, _, _ = _find_column_for_role(schema, "model_code")
                    norm_col = f"{col}_norm"
                    compact_col = f"{col}_compact"
                    decomposed_filters.append({
                        "raw_text": term,
                        "column": col,
                        "norm_column": norm_col,
                        "compact_column": compact_col,
                        "value": term,
                        "norm_value": term,
                        "operator": "LIKE",
                        "confidence": 0.98,
                        "role": "model_code",
                        "match_type": "decomposed_model",
                        "source": "product_component_parsing",
                        "enforce": True,
                    })
                    
            if components.get("spec_terms"):
                for term in components["spec_terms"]:
                    col = components.get("term_to_col", {}).get(term)
                    if not col:
                        col, _, _ = _find_column_for_role(schema, "product_spec")
                    norm_col = f"{col}_norm"
                    compact_col = f"{col}_compact"
                    decomposed_filters.append({
                        "raw_text": term,
                        "column": col,
                        "norm_column": norm_col,
                        "compact_column": compact_col,
                        "value": term,
                        "norm_value": term,
                        "operator": "LIKE",
                        "confidence": 0.98,
                        "role": "product_spec",
                        "match_type": "decomposed_spec",
                        "source": "product_component_parsing",
                        "enforce": True,
                    })
                    
            if decomposed_filters:
                has_decomposed = True


    # ── Debug tracking ──────────────────────────────────────────────────────
    debug_info: dict = {
        "original_question": question,
        "normalized_question": norm_question,
        "candidate_phrases": [c["norm"] for c in candidate_phrases[:10]],
        "columns_scanned": sorted(set(e.get("column", "") for e in schema_index)),
        "candidate_matches": [],
        "selected_column": None,
        "selected_role": None,
        "matched_value_raw": None,
        "confidence": None,
        "match_type": None,
        "source": None,
        "rejected_candidates": [],
        "final_filters": [],
        "enforce_level": "none",
    }

    results: list[dict] = []
    used_entries: set = set()

    # ── FAST-PATH: Build lookup dicts ONCE (avoid O(n) loop per candidate) ──
    # This converts O(candidates * entries) fuzzy matching to mostly O(1) hash lookups
    norm_lookup: dict[str, list[dict]] = {}
    compact_lookup: dict[str, list[dict]] = {}
    for entry in schema_index:
        norm_val = entry.get("norm_value", "")
        compact_val = entry.get("compact_value", "")
        if norm_val:
            if norm_val not in norm_lookup:
                norm_lookup[norm_val] = []
            norm_lookup[norm_val].append(entry)
        if compact_val:
            if compact_val not in compact_lookup:
                compact_lookup[compact_val] = []
            compact_lookup[compact_val].append(entry)

    # ── First pass: try distinctive phrase matching for customer ────────────
    if role_hint == "customer":
        dist_match = _match_customer_distinctive(norm_question, schema_index)
        if dist_match:
            col = dist_match["column"]
            val = dist_match["value"]
            entry_key = (col, val)
            if entry_key not in used_entries:
                # Mark as enforce for high-confidence customer distinctive matches
                dist_match["enforce"] = True
                results.append(dist_match)
                used_entries.add(entry_key)

    # ── Second pass: standard candidate matching ────────────────────────────
    has_product_strong = bool(user_strong_tokens)

    for candidate in candidate_phrases:
        # Skip legal-only customer phrases
        if role_hint == "customer" and _is_legal_only_customer_phrase(candidate["norm"]):
            continue

        match = _match_candidate_to_index(
            candidate, schema_index, role_hint, user_question_norm=norm_question,
            _norm_lookup=norm_lookup, _compact_lookup=compact_lookup
        )
        if not match:
            continue

        # Apply role-based bonus/penalty
        adjusted_score, score_reason = _score_candidate_with_role_bonus(match, candidate)
        match["_adjusted_score"] = adjusted_score
        match["_score_reason"] = score_reason

        score = adjusted_score
        col = match["column"]
        val = match["value"]
        entry_key = (col, val)
        entry_role = match.get("role", "")

        # ── Product strong token validation: reject mismatched candidates ──────
        if has_product_strong and user_strong_tokens:
            if entry_role == "product" or col.lower() in ("part_description", "part_number", "product_id"):
                cand_tokens = extract_product_strong_tokens(match.get("value", ""))
                strong_score = _score_product_strong_tokens(user_strong_tokens, cand_tokens)
                comparison = _get_strong_token_comparison(user_strong_tokens, cand_tokens)

                # Instead of REJECTING, reduce score for mismatches
                # This allows partial matches to still work
                if strong_score == 0.0:
                    debug_info["rejected_candidates"].append({
                        "candidate": candidate["norm"],
                        "matched_value": match.get("value", ""),
                        "matched_column": col,
                        "user_tokens": user_strong_tokens,
                        "cand_tokens": cand_tokens,
                        "mismatched": comparison["mismatched"],
                        "reason": "strong_token_mismatch",
                    })
                    # Instead of skipping, reduce confidence significantly
                    # This allows fallback to partial_filter_fallback
                    match["confidence"] = match.get("confidence", 0.6) * 0.3
                    match["_strong_mismatch"] = True

        # Track candidate matches for debug
        debug_info["candidate_matches"].append({
            "candidate": candidate["norm"],
            "column": col,
            "role": entry_role,
            "matched_value_raw": match.get("value", ""),
            "base_confidence": match.get("confidence", 0),
            "adjusted_score": adjusted_score,
            "match_type": match.get("match_type", ""),
            "score_reason": score_reason,
        })

        if entry_key in used_entries:
            existing = next((r for r in results if r["column"] == col and r.get("value") == val), None)
            if existing:
                existing_adjusted = existing.get("_adjusted_score", existing.get("confidence", 0))
                if adjusted_score > existing_adjusted:
                    results.remove(existing)
                else:
                    continue
        if score >= 0.75:
            # Mark high-confidence exact matches as enforced
            if score >= 0.95:
                match["enforce"] = True
            results.append(match)
            used_entries.add(entry_key)

    # ── Sort results by role priority then score ───────────────────────────
    results.sort(key=lambda r: (_get_role_priority(r.get("role", "unknown")), -(r.get("_adjusted_score", r.get("confidence", 0)))))

    filtered = _post_filter_results(results, role_hint=role_hint)

    # ── Post-processing: block order_system_type when question has product tokens ──
    _apply_order_system_type_guard(norm_question, filtered)

    # ── Partial filter fallback for product queries ────────────────────────
    if has_product_strong and user_strong_tokens:
        has_exact_product = any(
            r.get("role") == "product" and r.get("confidence", 0) >= 0.97
            for r in filtered
        )

        if not has_exact_product and user_strong_tokens:
            meaningful_tokens = [
                t for t in user_strong_tokens
                if t not in _PRODUCT_WEAK_TOKENS
                and not re.match(r"^din$", t)
            ]

            if meaningful_tokens:
                sem = schema.get("semantic_roles", {})
                prod = sem.get("product", {})
                product_name_cols = prod.get("name_columns", [])
                product_code_cols = prod.get("code_columns", [])
                product_all_cols = prod.get("columns", [])
                prod_col = next(
                    (c for c in product_name_cols if c),
                    next((c for c in product_code_cols if c), None)
                )
                if not prod_col:
                    prod_col = next((c for c in product_all_cols if c and "description" in c.lower()), None)
                if not prod_col:
                    prod_col = next((c for c in product_all_cols if c), None)

                if prod_col:
                    partial_filters = []
                    for tok in meaningful_tokens:
                        partial_filters.append({
                            "raw_text": tok,
                            "column": prod_col,
                            "norm_column": f"{prod_col}_norm",
                            "compact_column": f"{prod_col}_compact",
                            "value": tok,
                            "operator": "LIKE",
                            "confidence": 0.60,
                            "role": "product",
                            "match_type": "partial_strong_token",
                            "source": "partial_filter_fallback",
                            "user_token": tok,
                        })

                    has_any_entity = any(
                        r.get("role") in ("category", "brand", "customer", "salesperson")
                        and r.get("confidence", 0) >= 0.90
                        for r in filtered
                    )
                    if not has_any_entity:
                        for pf in partial_filters:
                            filtered.append(pf)

    # ── Log debug info with ENTITY_RESOLVER prefix ─────────────────────────
    # Extract candidate phrase from question for cleaner logging
    _norm_q = _normalize(question)
    _candidates = _extract_candidate_phrases(_norm_q)
    _best_candidate = _candidates[0]["norm"] if _candidates else ""

    if filtered:
        best = filtered[0]
        debug_info["selected_column"] = best.get("column")
        debug_info["selected_role"] = best.get("role")
        debug_info["matched_value_raw"] = best.get("value")
        debug_info["confidence"] = best.get("confidence")
        debug_info["match_type"] = best.get("match_type")
        debug_info["source"] = best.get("source")
        debug_info["norm_column"] = best.get("norm_column")
        debug_info["compact_column"] = best.get("compact_column")
        debug_info["norm_value"] = best.get("norm_value", "")
        debug_info["enforce"] = best.get("enforce", False)
        debug_info["candidate_phrase"] = _best_candidate

        # Classify phrase type
        phrase_type = _classify_phrase_type(
            best.get("raw_text", ""),
            best.get("value", ""),
            best.get("column", ""),
            schema_index,
        )
        debug_info["phrase_type"] = phrase_type
        debug_info["user_strong_tokens"] = extract_product_strong_tokens(_norm_q)

        # ── NEW: Check for wrong product matches and REJECT if mismatch ─────────
        wrong_match = None
        if debug_info.get("user_strong_tokens"):
            user_tokens = debug_info["user_strong_tokens"]
            to_remove = []
            for f in filtered:
                f_phrase_type = f.get("phrase_type") or _classify_phrase_type(
                    f.get("raw_text", ""),
                    f.get("value", ""),
                    f.get("column", ""),
                    schema_index,
                )
                if f_phrase_type == "FULL_PRODUCT_PHRASE" and f.get("role") == "product":
                    cand_val = f.get("value", "")
                    is_valid, error_msg = _validate_strong_token_match(question, cand_val)
                    if not is_valid:
                        logger.warning(
                            f"[ENTITY_RESOLVER_ERROR] Rejecting wrong product match:\n"
                            f"  user_phrase={question[:80]}\n"
                            f"  user_strong_tokens={user_tokens}\n"
                            f"  wrong_match={cand_val}\n"
                            f"  reason={error_msg}"
                        )
                        to_remove.append(f)
                        if not wrong_match:
                            wrong_match = {
                                "error": "ENTITY_RESOLUTION_MISMATCH",
                                "user_tokens": user_tokens,
                                "wrong_value": cand_val,
                                "reason": error_msg,
                            }
                            debug_info["wrong_match"] = wrong_match
            if to_remove:
                filtered = [f for f in filtered if f not in to_remove]
                if filtered:
                    best = filtered[0]
                else:
                    best = None

        if has_decomposed and decomposed_filters:
            # Suppress any broad product/FULL_PRODUCT_PHRASE filter
            filtered = [
                f for f in filtered 
                if not (f.get("role") == "product" and f.get("phrase_type") == "FULL_PRODUCT_PHRASE")
                and not (f.get("column") == "part_description" and f.get("phrase_type") == "FULL_PRODUCT_PHRASE")
            ]
            # Append the decomposed filters
            for df in decomposed_filters:
                if not any(f["column"] == df["column"] and f["value"] == df["value"] for f in filtered):
                    filtered.append(df)
            logger.info(f"[resolver] Replaced FULL_PRODUCT_PHRASE with decomposed filters: {decomposed_filters}")
            
            if filtered:
                best = filtered[0]
                phrase_type = _classify_phrase_type(
                    _best_candidate,
                    best.get("value", ""),
                    best.get("column", ""),
                    schema_index,
                )
            else:
                best = None

        # ── SUPPRESS SUB-COMPONENT FILTERS when FULL_PRODUCT_PHRASE exists ──────
        # When user says "Con Đội 8 Tấn SATA 97804A", resolver may produce:
        #   brand_name = "Sata"    (confidence 0.98)  <- sub-component, SUPPRESS
        #   order_id = "97804"     (confidence 0.88)  <- sub-component, SUPPRESS
        #   part_description = full product (confidence 0.88) <- KEEP
        # We MUST keep the full product filter and suppress sub-components.
        #
        # Key insight: use the ORIGINAL user question as reference for what to suppress,
        # NOT the matched filter's raw_text (which may be just a sub-phrase like "sata").
        # Rule: if FULL_PRODUCT_PHRASE exists with strong tokens, suppress any filter
        # whose raw_text is a sub-string of the original question.
        #
        # First: assign phrase_type to each filter (most don't have it yet)
        for f in filtered:
            if "phrase_type" not in f:
                f["phrase_type"] = _classify_phrase_type(
                    f.get("raw_text", ""),
                    f.get("value", ""),
                    f.get("column", ""),
                    schema_index,
                )

        full_product_filters = [
            f for f in filtered 
            if f.get("phrase_type") == "FULL_PRODUCT_PHRASE" 
            and f.get("role") == "product" 
            and f.get("column", "").lower() in ("part_description", "part_description_norm")
        ]
        if full_product_filters and debug_info.get("user_strong_tokens"):
            # Pick the FULL_PRODUCT_PHRASE filter with the longest norm_value (most complete)
            # This avoids picking a sub-component filter like brand "sata"
            full_filter = max(
                full_product_filters,
                key=lambda f: len(f.get("norm_value", "")),
            )
            # Use the ORIGINAL user question as reference (not the matched filter's raw_text)
            original_question_norm = norm_question
            suppressed: list[str] = []
            for f in list(filtered):
                if f is full_filter:
                    continue
                # Only suppress brand/order filters that are sub-components of the original question
                role = f.get("role", "")
                if role not in ("brand", "order"):
                    continue
                f_raw = f.get("raw_text", "")
                f_norm = f.get("norm_value", "")
                # Suppress if raw value appears in original question (sub-component)
                in_question = (
                    (f_norm and f_norm in original_question_norm)
                    or (f_raw and f_raw.lower() in original_question_norm.lower())
                )
                if in_question:
                    suppressed.append(f"col={f.get('column')}, val={f_raw}, role={role}")
                    filtered.remove(f)
            if suppressed:
                logger.info(f"[resolver] Suppressed sub-component filters for FULL_PRODUCT_PHRASE: {suppressed}")
                if filtered:
                    best = filtered[0]

        # Update best filter with phrase_type
        if best:
            best["phrase_type"] = phrase_type
            best["user_strong_tokens"] = debug_info["user_strong_tokens"]

        debug_info["final_filters"] = [
            {
                "column": f.get("column"),
                "norm_column": f.get("norm_column"),
                "value": f.get("value"),
                "norm_value": f.get("norm_value", ""),
                "confidence": f.get("confidence"),
                "enforce": f.get("enforce", False),
                "phrase_type": f.get("phrase_type", "unknown"),
                "user_strong_tokens": f.get("user_strong_tokens", []),
            }
            for f in filtered
        ]

        confidence = best.get("confidence", 0) if best else 0
        if confidence >= 0.95:
            debug_info["enforce_level"] = "must"
        elif confidence >= 0.60:
            debug_info["enforce_level"] = "suggested"
        else:
            debug_info["enforce_level"] = "none"

        # Build required_filter for logging
        _nc = best.get("norm_column", "") if best else ""
        _nv = best.get("norm_value", "") if best else ""
        _req_filter = f"{_nc} LIKE '%{_nv}%'" if _nc and _nv else ""

        # ── NEW: Classify phrase type for debug log ──────────────────────────
        _phrase_type = _classify_phrase_type(
            best.get("raw_text", ""),
            best.get("value", ""),
            best.get("column", ""),
            schema_index,
        )
        debug_info["phrase_type"] = _phrase_type
        debug_info["user_strong_tokens"] = extract_product_strong_tokens(_norm_q)

        # ── NEW: Check for wrong product match ───────────────────────────────
        _wrong_match = None
        if _phrase_type == "FULL_PRODUCT_PHRASE" and best.get("role") == "product" and debug_info.get("user_strong_tokens"):
            user_tokens = debug_info["user_strong_tokens"]
            cand_val = best.get("value", "")
            is_valid, error_msg = _validate_strong_token_match(
                question,
                cand_val,
            )
            if not is_valid:
                _wrong_match = {
                    "error": "ENTITY_RESOLUTION_MISMATCH",
                    "user_tokens": user_tokens,
                    "wrong_value": cand_val,
                    "reason": error_msg,
                }
                debug_info["wrong_match"] = _wrong_match

        logger.info(
            f"[ENTITY_RESOLVER]\n"
            f"  question={question[:80]}\n"
            f"  candidate_phrase={debug_info.get('candidate_phrase', '')}\n"
            f"  phrase_type={phrase_type}\n"
            f"  user_strong_tokens={debug_info.get('user_strong_tokens', [])}\n"
            f"  normalized_phrase={_normalize(debug_info.get('candidate_phrase', ''))}\n"
            f"  matched_column={debug_info.get('selected_column')}\n"
            f"  matched_norm_column={debug_info.get('norm_column')}\n"
            f"  matched_value={debug_info.get('matched_value_raw')}\n"
            f"  norm_value={debug_info.get('norm_value')}\n"
            f"  role={debug_info.get('selected_role')}\n"
            f"  match_type={debug_info.get('match_type')}\n"
            f"  confidence={debug_info.get('confidence')}\n"
            f"  source={debug_info.get('source')}\n"
            f"  enforce={debug_info.get('enforce', False)}\n"
            f"  enforce_level={debug_info.get('enforce_level')}\n"
            f"  required_filter={_req_filter}\n"
            f"  candidate_matches={len(debug_info.get('candidate_matches', []))} total, "
            f"top: {[(m['column'], round(m.get('adjusted_score', 0), 2)) for m in debug_info.get('candidate_matches', [])[:5]]}\n"
            f"  final_filters: {len(debug_info.get('final_filters', []))} filters"
        )

        # Log wrong match error if detected
        if wrong_match:
            logger.warning(
                f"[ENTITY_RESOLVER_ERROR]\n"
                f"  error={wrong_match.get('error')}\n"
                f"  user_phrase={question[:80]}\n"
                f"  user_strong_tokens={wrong_match.get('user_tokens')}\n"
                f"  wrong_match={wrong_match.get('wrong_value')}\n"
                f"  reason={wrong_match.get('reason', '')}"
            )
    else:
        logger.info(
            f"[ENTITY_RESOLVER] question={question[:80]} -> NO MATCHES"
        )

    return filtered


def _apply_order_system_type_guard(norm_question: str, filters: list[dict]) -> None:
    """Remove or annotate order_system_type filters based on question content.

    Mutates `filters` in-place.

    Rules:
    - If question has explicit "order system type" trigger -> allow resolution
    - If question has product technical tokens (DIN, M-sizes, bulong, 304...) ->
      REMOVE any order_system_type filters
    """
    has_explicit_trigger = _has_explicit_order_system_type_trigger(norm_question)
    has_product_tokens = _has_product_technical_tokens(norm_question)

    # Always allow if explicit trigger
    if has_explicit_trigger:
        return

    # If question has product technical tokens, reject ALL order_system_type filters
    if has_product_tokens:
        original_count = len(filters)
        for i in range(len(filters) - 1, -1, -1):
            if filters[i].get("column", "").lower() == "order_system_type":
                filters.pop(i)
        if original_count > len(filters):
            logger.debug(
                f"[order_system_type_guard] Removed {original_count - len(filters)} "
                f"order_system_type filters (question has product tokens but no explicit trigger)"
            )


def resolve_entity_values_structured(
    question: str,
    schema: dict,
    table_name: str,
) -> dict:
    """Resolve entity values and return structured result.

    Returns:
        {
            "question_intent": {...},
            "resolved_fields": [...],
            "resolved_filters": [...],
            "requested_output_fields": [...],
            "ambiguity_candidates": [...],
            "not_found": [...],
        }
    """
    filters = resolve_entity_values(question, schema, table_name)

    # Classify each resolved filter
    resolved_filters = []
    ambiguity_candidates = []
    not_found = []

    # Group by column
    by_col: dict = {}
    for f in filters:
        col = f["column"]
        if col not in by_col:
            by_col[col] = []
        by_col[col].append(f)

    for col, matches in by_col.items():
        if len(matches) == 1:
            resolved_filters.append(matches[0])
        else:
            # Multiple matches for same column — check confidence
            best = max(matches, key=lambda x: x["confidence"])
            if best["confidence"] >= 0.90:
                resolved_filters.append(best)
            else:
                ambiguity_candidates.append({"column": col, "matches": matches})

    return {
        "question_intent": _detect_question_intent(question),
        "resolved_fields": [],
        "resolved_filters": resolved_filters,
        "requested_output_fields": [],
        "ambiguity_candidates": ambiguity_candidates,
        "not_found": not_found,
    }


def _detect_question_intent(question: str) -> dict:
    """Detect the intent of the question."""
    flat = _normalize(question)

    intent_type = "unknown"
    metric = None
    time_grain = None
    group_by = []
    is_business_kpi = False

    # Time series detection — ONLY for explicit grouping phrases.
    # Single-period phrases like "tháng 3", "tháng 3/2026" are NOT time-series.
    # These phrases mean "count in that specific month", not "break down by month".
    # Strategy: if "thang/nam/quy" followed by whitespace+digits -> single period (skip).
    # Otherwise check for time-series patterns.
    import re as _re
    single_period = _re.compile(r"\b(thang|nam|quy|ngay)\s*\d", _re.IGNORECASE)
    if not single_period.search(flat):
        monthly_patterns = ["hang thang", "moi thang", "tung thang",
                           "qua cac thang", "qua tung thang", "theo tung thang"]
        if any(p in flat for p in monthly_patterns):
            time_grain = "monthly"
            group_by.append("time_bucket")
        elif any(p in flat for p in ["theo thang"]):
            time_grain = "monthly"
            group_by.append("time_bucket")
        quarterly_patterns = ["hang quy", "moi quy", "tung quy"]
        if any(p in flat for p in quarterly_patterns):
            time_grain = "quarterly"
            group_by.append("time_bucket")
        elif any(p in flat for p in ["theo quy"]):
            time_grain = "quarterly"
            group_by.append("time_bucket")
        yearly_patterns = ["hang nam"]
        if any(p in flat for p in yearly_patterns):
            time_grain = "yearly"
            group_by.append("time_bucket")
        elif any(p in flat for p in ["theo nam", "tung nam"]):
            time_grain = "yearly"
            group_by.append("time_bucket")

    # Metric detection
    if any(kw in flat for kw in ["doanh thu", "tong tien", "thanh tien", "gia tri"]):
        metric = "revenue"
        intent_type = "REVENUE"
        is_business_kpi = True
    elif any(kw in flat for kw in ["so luong", "so luong ban"]):
        metric = "quantity_sold"
        intent_type = "QUANTITY"
        is_business_kpi = True
    elif any(kw in flat for kw in ["so don", "tong don", "bao nhieu don", "co bao nhieu don"]):
        metric = "order_count"
        intent_type = "ORDER_COUNT"
        is_business_kpi = True
    elif any(kw in flat for kw in ["danh sach", "liet ke"]):
        intent_type = "LIST_ENTITY"
        is_business_kpi = False
    elif any(kw in flat for kw in ["top", "ban chay", "nhieu nhat", "cao nhat"]):
        intent_type = "RANKING"
        is_business_kpi = True
    elif any(kw in flat for kw in ["brand id", "ma san pham", "ma don", "id bao nhieu"]):
        intent_type = "LOOKUP_FIELD"
        is_business_kpi = False

    return {
        "intent_type": intent_type,
        "metric": metric,
        "time_grain": time_grain,
        "group_by": group_by,
        "is_business_kpi": is_business_kpi,
    }
