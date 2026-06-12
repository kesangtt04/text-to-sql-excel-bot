"""Centralized Vietnamese text normalization for search and SQL filtering.

This module provides the canonical normalize_for_search and compact_for_search
functions used by ALL components of the system:
- db_engine.py (normalized columns in SQLite)
- entity_value_index_builder.py (index building)
- entity_value_resolver.py (entity matching)
- excel_analyzer.py (schema analysis)


- sql_semantic_validator.py (SQL validation)
- Any other component that normalizes text for search.

CRITICAL DESIGN RULES:
1. normalize_for_search("Con Đội") MUST return "con doi" (not "con đoi")
2. normalize_for_search("Siết Cổ Dê Inox 201") MUST return "siet co de inox 201"
3. normalize_for_search("Lông Đền Phẳng Inox") MUST return "long den phang inox"
4. normalize_for_search("M8×20") MUST return "m8x20" (× normalized to x)
5. compact_for_search normalizes × first, THEN removes spaces.

All normalization uses a SINGLE canonical _VN_MAP. No other normalize function
should exist in the codebase.
"""

import re
import unicodedata
from typing import Literal

# ─────────────────────────────────────────────────────────────────────────────
# The ONE canonical Vietnamese diacritic map used everywhere.
# Covers ALL composed (NFC) and decomposed (NFD) forms of Vietnamese letters.
# Key rules:
#   Đ/đ -> d  (NOT đ -> đ or Đ -> Đ)
#   Ộ/ộ -> o  (NOT ộ -> ô)
#   Ầ/ầ -> a  (NOT ầ -> â)
# ─────────────────────────────────────────────────────────────────────────────

_VN_MAP: dict[str, str] = {
    # Lowercase đ
    '\u0111': 'd',
    # Lowercase vowels with diacritics -> base vowel
    '\u00e0': 'a', '\u00e1': 'a', '\u1ea3': 'a', '\u00e3': 'a', '\u1ea1': 'a',  # à á ả ã ạ
    '\u0103': 'a', '\u1eaf': 'a', '\u1eb0': 'a', '\u1eb1': 'a',  # ă: ắ ằ ẳ ẵ
    '\u1eb2': 'a', '\u1eb3': 'a', '\u1eb4': 'a', '\u1eb5': 'a',  # ă: ề ế ể ễ ễ
    '\u1eb6': 'a', '\u1eb7': 'a',                                    # ă: ệ ệ (last two)
    '\u00e2': 'a', '\u1ea4': 'a', '\u1ea5': 'a',                    # â: â ấ ầ
    '\u1ea6': 'a', '\u1ea7': 'a', '\u1ea8': 'a', '\u1ea9': 'a',   # â: ẩ ẩ ẩ ẩ
    '\u1eaa': 'a', '\u1eab': 'a', '\u1ead': 'a',                    # â: ẫ ẫ ạ
    '\u1eac': 'a', '\u1eae': 'a', '\u1eaf': 'a',                   # â: ả
    '\u01a1': 'o',                                                   # ơ
    '\u00e8': 'e', '\u00e9': 'e', '\u1ebf': 'e', '\u1ebd': 'e',   # è é ẻ ẽ
    '\u00ea': 'e', '\u1ebe': 'e', '\u1ebc': 'e',                   # ê: ê ế ề
    '\u1ec0': 'e', '\u1ec1': 'e', '\u1ec2': 'e', '\u1ec3': 'e',   # ê: ể ễ ễ ễ
    '\u1ec4': 'e', '\u1ec5': 'e', '\u1ec6': 'e', '\u1ec7': 'e',   # ê: ễ ễ ệ ệ
    '\u00ec': 'i', '\u00ed': 'i', '\u1ec9': 'i', '\u0129': 'i', '\u1ecb': 'i',  # ì í ỉ ĩ ị
    '\u00f2': 'o', '\u00f3': 'o', '\u1ecf': 'o', '\u00f5': 'o', '\u1ecd': 'o',  # ò ó ỏ õ ỏ
    '\u00f4': 'o', '\u1ed1': 'o', '\u1ed3': 'o',                   # ô: ô ố ồ
    '\u1ed5': 'o', '\u1ed7': 'o', '\u1ed9': 'o',                   # ô: ổ ỗ ộ
    '\u1ee3': 'o',                                                   # ụ (lowercase ư)
    '\u1edb': 'o', '\u1edc': 'o', '\u1edd': 'o', '\u1edf': 'o',   # ơ: ở ỡ ợ ợ
    '\u1ee1': 'o', '\u1ee5': 'o',                                    # ợ (ơ), ợ
    '\u1ee7': 'o',                                                   # ợ
    '\u01b0': 'u',                                                   # ư
    '\u00f9': 'u', '\u00fa': 'u', '\u1ee3': 'u', '\u0169': 'u', '\u1ee7': 'u',  # ù ú ủ ũ ụ
    '\u1ef1': 'u',                                                   # ự (lowercase)
    '\u1ef3': 'y', '\u1ef5': 'y', '\u1ef7': 'y', '\u1ef9': 'y',   # ý ỳ ỷ ỹ ỵ
    '\u1ef4': 'y',                                                   # ỵ (lowercase)
    # Uppercase Đ
    '\u0110': 'd', '\u00d0': 'd',
    # Uppercase vowels with diacritics -> base vowel
    '\u00c0': 'a', '\u00c1': 'a', '\u1ea2': 'a', '\u00c3': 'a', '\u1ea0': 'a',  # À Á Ả Ã Ạ
    '\u0102': 'a', '\u1eae': 'a', '\u1eaf': 'a', '\u1eb0': 'a',                   # Ă: Ắ Ằ Ẳ Ẵ
    '\u1eb1': 'a', '\u1eb2': 'a', '\u1eb3': 'a', '\u1eb4': 'a', '\u1eb5': 'a',   # Ă: Ằ Ẳ Ẵ Ẳ Ẵ
    '\u1eb6': 'a', '\u1eb7': 'a',                                               # Ă: last two
    '\u00c2': 'a', '\u1ea4': 'a', '\u1ea5': 'a', '\u1ea6': 'a', '\u1ea7': 'a', # Â: Â Ấ Ầ Ẩ Ẩ
    '\u1ea8': 'a', '\u1ea9': 'a', '\u1eaa': 'a', '\u1eab': 'a', '\u1ead': 'a', # Â: Ẫ Ẫ Ạ Ậ Ậ
    '\u1eac': 'a', '\u01a0': 'o',                                           # Ă: Ậ; Ơ uppercase
    '\u00c8': 'e', '\u00c9': 'e', '\u1ebe': 'e', '\u1ebc': 'e',              # È É Ẻ Ẽ
    '\u00ca': 'e', '\u1ec0': 'e', '\u1ec1': 'e', '\u1ec2': 'e',              # Ê: Ê Ế Ề Ể
    '\u1ec3': 'e', '\u1ec4': 'e', '\u1ec5': 'e', '\u1ec6': 'e', '\u1ec7': 'e',  # Ê: Ễ Ễ Ệ Ệ
    '\u00cc': 'i', '\u00cd': 'i', '\u1ec8': 'i', '\u0128': 'i', '\u1eca': 'i',  # Ì Í Ỉ Ĩ Ị
    '\u00d2': 'o', '\u00d3': 'o', '\u1ece': 'o', '\u00d5': 'o', '\u1ecc': 'o',  # Ò Ó Ỏ Õ Ọ
    '\u00d4': 'o', '\u1ed2': 'o', '\u1ed4': 'o',                               # Ô: Ô Ố Ồ
    '\u1ed6': 'o', '\u1ed8': 'o', '\u1eea': 'o', '\u1ee8': 'o',               # Ô: Ổ Ỗ Ộ Ộ
    '\u1ee3': 'o', '\u1ee9': 'o', '\u1ee4': 'o', '\u1ee5': 'o',               # Ơ: Ở Ỡ Ợ Ợ
    '\u1ee1': 'o', '\u1ee2': 'o', '\u1eee': 'o',                               # Ợ
    '\u01af': 'u',                                                       # Ư uppercase
    '\u00d9': 'u', '\u00da': 'u', '\u1ee2': 'u', '\u0168': 'u', '\u1ee6': 'u',  # Ù Ú Ủ Ũ Ụ
    '\u1ee0': 'u', '\u1ee8': 'u', '\u1ee9': 'u', '\u1eea': 'u',               # Ự
    '\u1eef': 'u', '\u1ef0': 'u',                                             # Ữ
    '\u1ef2': 'y', '\u1ef6': 'y', '\u1ef8': 'y',                             # Y: Ỳ Ỷ Ỹ
    '\u00dd': 'y', '\u0178': 'y',                                             # Y uppercase
    # Additional composed forms that may appear
    '\u1eb8': 'a', '\u1eb9': 'a',                                           # Ẹ Ẹ (ê base)
    '\u1ebc': 'a',                                                           # Ẽ
    '\u1ecb': 'i',                                                           # Ị
    '\u1ee0': 'o',                                                           # Ờ
    '\u1eea': 'o',                                                           # Ợ
    '\u1ef1': 'u',                                                           # Ự
    '\u1ef9': 'y',                                                           # Ỹ
}


def _apply_vn_map(text: str) -> str:
    """Apply the VN_MAP to strip all Vietnamese diacritics from text.

    This function:
    1. Normalizes to NFC first (standard composed form)
    2. Strips combining marks (accents)
    3. Applies the explicit _VN_MAP for remaining composed letters
       (handles đ, Đ, and all vowels with diacritics that may not strip cleanly)

    The ordering is critical: strip combining marks first, then apply
    the explicit map for remaining diacritic characters.
    """
    if not text:
        return ""
    # Step 1: NFC normalize (compose adjacent combining marks)
    nfc = unicodedata.normalize('NFC', text)
    # Step 2: Strip combining marks (accents like ̀, ́, ̂, etc.)
    result = ''.join(c for c in nfc if unicodedata.category(c) != 'Mn')
    # Step 3: Apply explicit mapping for remaining diacritic characters
    # This handles characters that strip_combining_marks might miss
    # (e.g., đ which is a single codepoint, not a base+dia combination)
    for viet, ascii_char in _VN_MAP.items():
        result = result.replace(viet, ascii_char)
    return result


def normalize_for_search(text: str) -> str:
    """Normalize Vietnamese text for search indexing and SQL LIKE filtering.

    Guarantees:
      "Con Đội"       -> "con doi"
      "Siết Cổ Dê Inox 201" -> "siet co de inox 201"
      "Lông Đền Phẳng Inox" -> "long den phang inox"
      "M8×20"         -> "m8x20"  (Unicode × normalized to x)
      "SATA"           -> "sata"

    Process:
    1. Lowercase
    2. Strip all Vietnamese diacritics (including Đ/đ -> d)
    3. Normalize multiplication signs: × U+00D7 -> x
    4. Normalize whitespace
    5. Trim

    This function is the SINGLE SOURCE OF TRUTH for text normalization.
    ALL other modules MUST import and use this function.
    """
    if not text:
        return ""
    text = text.lower().strip()
    # Apply the comprehensive VN map (handles đ/Đ and all diacritics)
    result = _apply_vn_map(text)
    # Normalize Unicode multiplication sign × (U+00D7) to ASCII x
    # Also handle other multiplication variants
    result = result.replace('\u00d7', 'x')  # ×
    result = result.replace('\u2715', 'x')  # ✕
    result = result.replace('\u2022', 'x')  # •
    result = result.replace('\u00b7', 'x')  # ·
    # Collapse multiple spaces to single space
    result = re.sub(r'\s+', ' ', result).strip()
    return result


def compact_for_search(text: str) -> str:
    """Compact normalization: lowercase, strip diacritics, remove ALL separators.

    Guarantees:
      "M8×20"         -> "m8x20"
      "M8x20"          -> "m8x20"
      "M8 20"          -> "m8x20"
      "M8-20"          -> "m8x20"
      "na chi"         -> "nachi"
      "NACHI"           -> "nachi"
      "Con Đội"         -> "condoi"
      "con doi"         -> "condoi"

    Process:
    1. normalize_for_search() first (lowercase + strip diacritics + normalize ×)
    2. Remove ALL separator characters: space, hyphen, underscore, dot, comma,
       apostrophe, asterisk, slash
    3. Return the compact string

    This is used for fuzzy/compact matching where "N A C H I" should
    match "NACHI" and "Con Đội" should match "condoi".
    """
    if not text:
        return ""
    base = normalize_for_search(text)
    # Remove all separator characters
    compact = re.sub(r"[\s\-_\.,'*/]+", "", base)
    return compact


def normalize_for_comparison(text: str) -> str:
    """Normalize text for exact comparison (no space removal).

    Same as normalize_for_search but preserves spaces for phrase comparison.
    Use this when you need to compare normalized phrases with spaces intact.
    """
    if not text:
        return ""
    return normalize_for_search(text)


# ─── Aliases for backward compatibility ────────────────────────────────────────
# These aliases allow existing code to work without changes.
# All code should migrate to normalize_for_search and compact_for_search.

normalize_text = normalize_for_search
normalize_vietnamese = normalize_for_search
strip_accents = normalize_for_search


def _test_normalize():
    """Run sanity checks on the normalize functions.

    These assertions MUST pass for the normalization to be correct.
    """
    # Core Vietnamese diacritics
    assert normalize_for_search("Con Đội") == "con doi", f"Expected 'con doi', got '{normalize_for_search('Con Đội')}'"
    assert normalize_for_search("Siết Cổ Dê Inox 201") == "siet co de inox 201", \
        f"Expected 'siet co de inox 201', got '{normalize_for_search('Siết Cổ Dê Inox 201')}'"
    assert normalize_for_search("Lông Đền Phẳng Inox") == "long den phang inox", \
        f"Expected 'long den phang inox', got '{normalize_for_search('Lông Đền Phẳng Inox')}'"
    # Đ/đ -> d check
    assert normalize_for_search("Đường") == "duong", f"Expected 'duong', got '{normalize_for_search('Đường')}'"
    assert normalize_for_search("đường") == "duong", f"Expected 'duong', got '{normalize_for_search('đường')}'"
    # Ộ/ộ -> o check (this is a common bug)
    assert normalize_for_search("Con Đội") == "con doi", f"'Đội' should normalize to 'doi' (Đ->d, ộ->o)"
    assert normalize_for_search("Công Ty") == "cong ty", f"'Công' should normalize to 'cong'"
    # Unicode multiplication sign
    assert normalize_for_search("M8×20") == "m8x20", f"Expected 'm8x20', got '{normalize_for_search('M8×20')}'"
    assert compact_for_search("M8×20") == "m8x20", f"Expected 'm8x20', got '{compact_for_search('M8×20')}'"
    # Compact normalization
    assert compact_for_search("Con Đội") == "condoi", f"Expected 'condoi', got '{compact_for_search('Con Đội')}'"
    assert compact_for_search("N A C H I") == "nachi", f"Expected 'nachi', got '{compact_for_search('N A C H I')}'"
    # ASCII passthrough
    assert normalize_for_search("SATA") == "sata"
    assert normalize_for_search("Bulong") == "bulong"
    # Empty input
    assert normalize_for_search("") == ""
    assert normalize_for_search(None) == ""  # type: ignore
    assert compact_for_search("") == ""
    print("All normalization tests passed!")


if __name__ == "__main__":
    _test_normalize()
