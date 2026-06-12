"""Query memory - fuzzy matching against saved query templates."""

import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from rapidfuzz import fuzz

from app.text_normalizer import normalize_text
from app.table_registry import get_all_tables, get_table_schema

logger = logging.getLogger(__name__)


def extract_top_n(text: str) -> int | None:
    """Extract the LIMIT number from a question."""
    normalized = normalize_text(text)

    # 1. "top N" pattern
    match = re.search(r"\btop\s*(\d+)\b", normalized)
    if match:
        return int(match.group(1))

    # 2. Number at the start followed by entity nouns
    match = re.search(r"^\s*(\d+)\s+(?:khach\s+hang|san\s+pham|don\s+hang|thuong\s+hieu|danh\s+muc|sale|nhan\s+vien)", normalized)
    if match:
        return int(match.group(1))

    # 3. Number anywhere, when the question has ranking keywords
    ranking_keywords = [
        "nhieu nhat", "it nhat", "ban nhieu nhat", "ban it nhat",
        "ban chay nhat", "doanh thu cao nhat", "doanh thu thap nhat",
        "mua nhieu nhat", "mua it nhat",
    ]
    if any(kw in normalized for kw in ranking_keywords):
        match = re.search(r"(?<!\w)(\d{1,3})(?!\d)", normalized)
        if match:
            return int(match.group(1))

    return None


def is_ranking_query(text: str) -> bool:
    """Check if the question is a ranking query (should have LIMIT)."""
    normalized = normalize_text(text)

    if re.search(r"\btop\s*\d", normalized):
        return True

    ranking_keywords = [
        "nhieu nhat", "it nhat", "ban nhieu", "ban it",
        "ban chay", "cao nhat", "thap nhat", "tot nhat",
        "mua nhieu", "mua it", "lon nhat", "nho nhat",
        "doanh thu cao", "doanh thu thap",
    ]
    if any(kw in normalized for kw in ranking_keywords):
        return True

    if re.search(r"^\s*\d+\s+(?:khach\s+hang|san\s+pham|don\s+hang|thuong\s+hieu|danh\s+muc|sale|nhan\s+vien)", normalized):
        return True

    return False


def rewrite_limit(sql: str, question: str) -> str:
    """Rewrite LIMIT in SQL to match the number requested in the question."""
    requested_n = extract_top_n(question)
    if requested_n is None:
        return sql

    import re
    limit_match = re.search(r"\bLIMIT\s+(\d+)\b", sql, re.IGNORECASE)
    if limit_match:
        template_n = int(limit_match.group(1))
        if template_n != requested_n:
            sql = re.sub(
                r"\bLIMIT\s+\d+\b",
                f"LIMIT {requested_n}",
                sql,
                flags=re.IGNORECASE,
            )
            logger.info(f"Rewrote LIMIT {template_n} -> {requested_n} for: {question}")
    return sql


def rewrite_time_filter(sql: str, question: str) -> str:
    """Rewrite month/year filter in SQL to match the time requested in the question.

    Extracts month and year from the question, then replaces any existing
    strftime('%Y-%m', ...) filter in the SQL with the correct value.
    """
    import re
    from app.question_intent import detect_question_intents

    intent = detect_question_intents(question)
    time_filter = intent.get("time_filter", {}) or {}
    month = time_filter.get("month")
    year = time_filter.get("year")

    if not month:
        return sql

    # Determine target year (use specified year, or infer from SQL/question)
    if not year:
        # Try to find year in the question text (4-digit only, not part of a bigger number)
        year_match = re.search(r"(?<!\d)(20\d{2})(?!\d)", question)
        if year_match:
            year = year_match.group(1)
        else:
            # Try to extract year from existing SQL filter — match '2026' from '2026-02'
            existing_year = re.search(r"strftime\s*\(\s*['\"]%Y-%m['\"]\s*,\s*\w+\s*\)\s*=\s*'(20\d{2})-", sql, re.IGNORECASE)
            if existing_year:
                year = existing_year.group(1)
            else:
                year = None

    # Format month — use str() to avoid f-string issues with nested {}
    month_int = int(month)
    if year:
        target_literal = f"'{year}-{month_int:02d}'"
    else:
        target_literal = f"'{month_int:02d}'"

    # Replace strftime('%Y-%m', col) = 'YYYY-MM' pattern
    # Note: m.group(1) refers to the column name captured in the replacement, not f-string format
    def replacer(m):
        # Use double braces {{}} to escape m.group(1) from f-string interpretation
        return f"strftime('%Y-%m', {m.group(1)}) = {target_literal}"

    sql, count = re.subn(
        r"strftime\s*\(\s*['\"]%Y-%m['\"]\s*,\s*(\w+)\s*\)\s*=\s*'[^']*'",
        replacer,
        sql,
        flags=re.IGNORECASE,
    )

    if count > 0:
        logger.info(f"Rewrote {count} time filter(s) to {target_literal} for: {question}")

    return sql

MEMORY_DIR = Path(__file__).parent.parent / "memory"
QUERY_TEMPLATES_PATH = MEMORY_DIR / "query_templates.json"
QUERY_HISTORY_PATH = MEMORY_DIR / "query_history.jsonl"
QUERY_CANDIDATES_PATH = MEMORY_DIR / "query_candidates.jsonl"

MATCH_SCORE_CERTAIN = 92
MATCH_SCORE_POSSIBLE = 80
RAG_DIRECT_MATCH_SCORE = 88
RAG_CONTEXT_MATCH_SCORE = 58

_QUESTION_STOPWORDS = {
    "la", "cua", "co", "voi", "va", "trong", "theo", "moi",
    "bao", "tinh", "chi", "het", "tat", "ca", "cho", "toi",
    "xem", "hay", "hoi", "ve",
}


def _ensure_memory_dir() -> None:
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)


def _migrate_add_table_name_to_templates() -> None:
    """Add table_name field to old templates that reference sales_order_lines in SQL.

    This migration is truly idempotent:
    - Only adds table_name to templates that don't have one AND SQL uses sales_order_lines.
    - Templates with existing table_name are never modified.
    - No file written if nothing changed.
    - Safe to call every time the module loads.
    """
    try:
        templates = load_templates()
    except Exception as e:
        logger.warning(f"Migration skipped — could not load templates: {e}")
        return

    updated = 0
    for t in templates:
        if isinstance(t, dict) and "table_name" not in t:
            sql_lower = t.get("sql", "").lower()
            if "from sales_order_lines" in sql_lower or "join sales_order_lines" in sql_lower:
                t["table_name"] = "sales_order_lines"
                updated += 1

    if updated > 0:
        try:
            save_templates(templates)
            logger.info(f"Migrated {updated} templates to add table_name='sales_order_lines'")
        except Exception as e:
            logger.error(f"Migration failed — could not save templates: {e}")


# load_templates and save_templates are defined after this; migration runs at the bottom of the file


def load_templates() -> list[dict]:
    _ensure_memory_dir()
    if not QUERY_TEMPLATES_PATH.exists():
        return []
    try:
        with open(QUERY_TEMPLATES_PATH, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                return json.loads("[]")
            return json.loads(content)
    except (json.JSONDecodeError, IOError) as e:
        logger.warning(f"Failed to load query templates: {e}")
        return []


def save_templates(templates: list[dict]) -> None:
    _ensure_memory_dir()
    with open(QUERY_TEMPLATES_PATH, "w", encoding="utf-8") as f:
        json.dump(templates, f, ensure_ascii=False, indent=2)


# Run migration after load_templates/save_templates are defined
_migrate_add_table_name_to_templates()


def _best_match_score(question: str, templates: list[dict], table_name: str | None = None, all_table_names: list[str] | None = None) -> tuple[float, dict | None, str | None]:
    """Internal matching logic with optional table_name filter.

    Args:
        question: The user's question.
        templates: Pre-loaded list of templates.
        table_name: Optional table name to filter templates. Only templates whose
            table_name matches, or whose SQL references the table, are considered.
            Templates from other tables are excluded.
        all_table_names: List of all registered table names. Used to decide how
            strict to be when filtering templates that hard-code sales_order_lines.
            - Only one table AND that table is sales_order_lines → allow legacy SOL templates.
            - Only one table AND it is NOT sales_order_lines → skip SOL templates.
            - Multiple tables → strict: skip SOL templates unless explicitly tagged.
    """
    if all_table_names is None:
        all_table_names = []
    normalized = normalize_text(question)
    words = set(normalized.split())

    # Detect if this is a "top N" / ranking query
    import re
    top_n_match = re.search(r"\btop\s*(\d+)\b", normalized)
    has_top_n = top_n_match is not None
    requested_top_n = int(top_n_match.group(1)) if top_n_match else None

    # Filter templates by table_name when provided
    if table_name is not None:
        table_name_lower = table_name.lower()
        filtered = []
        for tmpl in templates:
            tmpl_table = tmpl.get("table_name", "")
            # Include template if it has no table_name, OR matches the requested table
            if not tmpl_table:
                # No table_name: be strict — only include if SQL references this table
                sql_lower = tmpl.get("sql", "").lower()
                if f"from {table_name_lower}" in sql_lower or f"join {table_name_lower}" in sql_lower:
                    filtered.append(tmpl)
            elif tmpl_table.lower() == table_name_lower:
                filtered.append(tmpl)
        templates = filtered
    else:
        # No table specified: filter based on what tables exist in the system.
        filtered = []
        single_table = len(all_table_names) == 1
        only_table = all_table_names[0].lower() if single_table else None

        for tmpl in templates:
            tmpl_table = tmpl.get("table_name", "")
            sql_lower = tmpl.get("sql", "").lower()
            has_sol = "from sales_order_lines" in sql_lower or "join sales_order_lines" in sql_lower

            if has_sol and tmpl_table and tmpl_table.lower() != "sales_order_lines":
                # Template claims to belong to a different table but SQL uses sales_order_lines — skip.
                continue
            if has_sol and not tmpl_table:
                # Template has no table_name and SQL uses sales_order_lines.
                if single_table and only_table == "sales_order_lines":
                    # Single table IS sales_order_lines → allow legacy template.
                    pass
                elif single_table and only_table != "sales_order_lines":
                    # Single table is NOT sales_order_lines → skip SOL template.
                    continue
                else:
                    # Multiple tables → conservative: skip.
                    continue
            filtered.append(tmpl)
        templates = filtered

    if not templates:
        return 0.0, None, None

    best_score = 0.0
    best_template = None
    matched_pattern = None

    for tmpl in templates:
        # If this is a top-N query, skip templates that count totals (not rankings)
        if has_top_n:
            desc_lower = tmpl.get("description", "").lower()
            sql_lower = tmpl.get("sql", "").lower()
            is_count_template = (
                "tong so" in desc_lower
                or "bao nhieu" in desc_lower
                or re.search(r"\bcount\s*\(\s*\*\s*\)", sql_lower, re.IGNORECASE) is not None
                and "order by" not in sql_lower.lower()
                and "desc" not in sql_lower.lower()
                and "asc" not in sql_lower.lower()
            )
            if is_count_template:
                continue

        for pattern in tmpl.get("question_patterns", []):
            pattern_normalized = normalize_text(pattern)
            pattern_words = set(pattern_normalized.split())

            # Exact match (after normalization) - highest priority
            if normalized == pattern_normalized:
                pattern_top_match = re.search(r"\btop\s*(\d+)\b", pattern_normalized)
                if has_top_n and pattern_top_match:
                    pattern_n = int(pattern_top_match.group(1))
                    if pattern_n != requested_top_n:
                        score = 90.0
                    else:
                        score = 100.0
                else:
                    score = 100.0
            else:
                pattern_top_match = re.search(r"\btop\s*(\d+)\b", pattern_normalized)
                if has_top_n:
                    if pattern_top_match:
                        pattern_n = int(pattern_top_match.group(1))
                        if pattern_n != requested_top_n:
                            continue
                    else:
                        if re.search(r"\btop\s*\d", normalized):
                            continue

                # "thang" and "nam" are KEYWORDS (time filter) — must NOT be in stopwords
                stopwords = {"la", "cua", "co", "voi", "va", "trong", "theo",
                             "tong", "tung", "moi", "nhat", "nhieu", "so",
                             "bao", "tinh", "chi", "het", "tat", "ca"}
                key_words_q = words - stopwords
                key_words_p = pattern_words - stopwords
                common_words = key_words_q & key_words_p

                if len(common_words) < 2:
                    continue

                score_token = fuzz.token_sort_ratio(normalized, pattern_normalized)
                score_ratio = fuzz.ratio(normalized, pattern_normalized)
                score = (score_token * 0.7 + score_ratio * 0.3)

                if len(common_words) >= 3:
                    score = min(score * 1.1, 100.0)

            if score > best_score or (score == best_score and best_template is not None and len(pattern) > len(matched_pattern or "")):
                best_score = score
                best_template = tmpl
                matched_pattern = pattern

    return best_score, best_template, matched_pattern


def _template_matches_table(tmpl: dict, table_name: str | None, all_table_names: list[str]) -> bool:
    """Return whether a taught template can be used for the requested table scope."""
    tmpl_table = (tmpl.get("table_name") or "").lower()
    sql_lower = (tmpl.get("sql") or "").lower()

    if table_name:
        table_lower = table_name.lower()
        if tmpl_table:
            return tmpl_table == table_lower
        return f"from {table_lower}" in sql_lower or f"join {table_lower}" in sql_lower

    single_table = len(all_table_names) == 1
    only_table = all_table_names[0].lower() if single_table else None
    has_sales_order_lines = "from sales_order_lines" in sql_lower or "join sales_order_lines" in sql_lower

    if has_sales_order_lines and tmpl_table and tmpl_table != "sales_order_lines":
        return False
    if has_sales_order_lines and not tmpl_table:
        return bool(single_table and only_table == "sales_order_lines")
    return True


def _key_words(text: str) -> set[str]:
    return {w for w in normalize_text(text).split() if w and w not in _QUESTION_STOPWORDS}


def _is_template_parameter_compatible(question: str, pattern: str, sql: str) -> tuple[bool, list[str]]:
    """Check whether a fuzzy template can safely answer parameterized variants."""
    reasons: list[str] = []
    pattern_and_sql = f"{pattern}\n{sql}"

    if _has_time_filter(question) and not _has_time_filter(pattern_and_sql):
        reasons.append("question_has_time_filter_but_template_does_not")
    if _has_top_n(question) and not (_has_top_n(pattern_and_sql) or re.search(r"\blimit\s+\d+\b", sql, re.IGNORECASE)):
        reasons.append("question_has_top_n_but_template_does_not")

    return not reasons, reasons


def _template_quality_bonus(tmpl: dict) -> float:
    usage = max(int(tmpl.get("usage_count", 0) or 0), 0)
    try:
        rating = float(tmpl.get("rating", 1.0))
    except (TypeError, ValueError):
        rating = 1.0
    rating = max(0.0, min(rating, 1.0))
    verified_bonus = 4.0 if tmpl.get("verified", True) else -18.0
    usage_bonus = min(usage * 0.8, 5.0)
    rating_bonus = (rating - 0.5) * 8.0
    return verified_bonus + usage_bonus + rating_bonus


def retrieve_template_matches(
    question: str,
    table_name: str | None = None,
    top_k: int = 5,
    min_score: float = RAG_CONTEXT_MATCH_SCORE,
) -> list[dict]:
    """Retrieve top taught question templates for RAG-style SQL reuse."""
    templates = load_templates()
    if not templates:
        return []

    all_table_names = [t.get("table_name", "") for t in get_all_tables()]
    normalized = normalize_text(question)
    q_words = _key_words(question)
    matches: list[dict] = []

    for tmpl in templates:
        if not _template_matches_table(tmpl, table_name, all_table_names):
            continue

        sql = tmpl.get("sql", "")
        if not sql:
            continue

        for pattern in tmpl.get("question_patterns", []):
            pattern_norm = normalize_text(pattern)
            if not pattern_norm:
                continue

            exact = normalized == pattern_norm
            p_words = _key_words(pattern)
            common = q_words & p_words
            denom = max(min(len(q_words), len(p_words)), 1)
            overlap = len(common) / denom * 100.0

            token_set = fuzz.token_set_ratio(normalized, pattern_norm)
            token_sort = fuzz.token_sort_ratio(normalized, pattern_norm)
            ratio = fuzz.ratio(normalized, pattern_norm)
            partial = fuzz.partial_ratio(normalized, pattern_norm)
            lexical_score = max(token_set, token_sort * 0.96, ratio * 0.92, partial * 0.72)
            score = 100.0 if exact else (lexical_score * 0.72 + overlap * 0.28)

            if len(common) < 2 and not exact:
                score = min(score, 54.0)

            compatible, incompat_reasons = _is_template_parameter_compatible(question, pattern, sql)
            if not compatible:
                score = min(score, 82.0)

            score = max(0.0, min(100.0, score + _template_quality_bonus(tmpl)))
            if score < min_score:
                continue

            adapted_sql = rewrite_time_filter(rewrite_limit(sql, question), question)
            matches.append({
                "score": round(score, 2),
                "template": tmpl,
                "template_id": tmpl.get("id"),
                "description": tmpl.get("description"),
                "matched_pattern": pattern,
                "common_terms": sorted(common),
                "sql": adapted_sql,
                "raw_sql": sql,
                "can_direct": compatible and score >= RAG_DIRECT_MATCH_SCORE,
                "compatibility_warnings": incompat_reasons,
                "table_name": tmpl.get("table_name") or table_name,
            })

    matches.sort(key=lambda m: (m["score"], len(m.get("matched_pattern") or "")), reverse=True)
    return matches[:top_k]


def _has_time_filter(text: str) -> bool:
    """Check if the question contains a time filter (month or year number)."""
    import re, unicodedata
    nfd = unicodedata.normalize('NFD', text.lower())
    flat = ''.join(c for c in nfd if unicodedata.category(c) != 'Mn')
    # Match "thang" with optional space + digit, regardless of word boundary
    return bool(re.search(r"thang\s*\d|nam\s*\d{4}|20\d{2}\b", flat))


def _has_top_n(text: str) -> bool:
    """Check if the question contains a top-N / ranking keyword."""
    import re, unicodedata
    nfd = unicodedata.normalize('NFD', text.lower())
    flat = ''.join(c for c in nfd if unicodedata.category(c) != 'Mn')
    return bool(re.search(r"\btop\s*\d", flat))


def find_match(question: str, table_name: str | None = None) -> tuple[str | None, float, dict | None]:
    """Find the best matching query template for a question.

    Args:
        question: The user's question.
        table_name: Optional table name to filter templates.

    Returns:
        (sql, score, template) only if pattern is EXACT match after normalization.
        (None, 0, None) for everything else — time/top-N variants must go to LLM.
    """
    if not QUERY_TEMPLATES_PATH.exists():
        return None, 0.0, None

    templates = load_templates()
    if not templates:
        return None, 0.0, None

    all_table_names = [t.get("table_name", "") for t in get_all_tables()]
    normalized = normalize_text(question)

    # ── CRITICAL: Do NOT use fuzzy match for time-filtered or top-N questions ──
    # These must go to the LLM so the correct month/year/N is applied.
    # Only exact-normalized match is acceptable.
    if _has_time_filter(question) or _has_top_n(question):
        # Only accept exact-normalized match — no fuzzy fallback.
        for tmpl in templates:
            for pattern in tmpl.get("question_patterns", []):
                if normalize_text(pattern) == normalized:
                    sql = rewrite_limit(tmpl["sql"], question)
                    sql = rewrite_time_filter(sql, question)
                    return sql, 100.0, tmpl
        return None, 0.0, None

    # For generic questions (no time/top filter), allow exact match only
    score, template, _ = _best_match_score(question, templates, table_name, all_table_names)

    CERTAIN = 100   # only return saved SQL for exact normalized match
    if score >= CERTAIN:
        sql = rewrite_limit(template["sql"], question)
        sql = rewrite_time_filter(sql, question)
        return sql, score, template

    return None, 0.0, None


def find_match_rag(question: str, table_name: str | None = None) -> tuple[str | None, float, dict | None]:
    """Find the best taught query template for direct RAG reuse."""
    if not QUERY_TEMPLATES_PATH.exists():
        return None, 0.0, None

    matches = retrieve_template_matches(
        question,
        table_name=table_name,
        top_k=1,
        min_score=RAG_DIRECT_MATCH_SCORE,
    )
    if not matches:
        return None, 0.0, None

    best = matches[0]
    if best.get("can_direct"):
        template = dict(best["template"])
        template["_matched_pattern"] = best.get("matched_pattern")
        template["_rag_score"] = best.get("score")
        return best["sql"], float(best["score"]), template

    return None, 0.0, None


def increment_usage(template_id: str) -> None:
    templates = load_templates()
    for t in templates:
        if t.get("id") == template_id:
            t["usage_count"] = t.get("usage_count", 0) + 1
            t["updated_at"] = datetime.now(timezone.utc).isoformat()
            break
    save_templates(templates)


def add_template(
    description: str,
    question_patterns: list[str],
    sql: str,
    table_name: str | None = None,
    verified: bool = True,
    rating: float = 1.0,
) -> dict:
    template_id = description.lower().replace(" ", "_").replace("/", "_")[:40] + "_" + uuid.uuid4().hex[:8]

    new_template = {
        "id": template_id,
        "description": description,
        "question_patterns": question_patterns,
        "sql": sql,
        "usage_count": 0,
        "verified": verified,
        "rating": max(0.0, min(float(rating), 1.0)),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    if table_name:
        new_template["table_name"] = table_name

    templates = load_templates()
    templates.append(new_template)
    save_templates(templates)

    return new_template


def delete_template(template_id: str) -> bool:
    templates = load_templates()
    before = len(templates)
    templates = [t for t in templates if t.get("id") != template_id]
    if len(templates) < before:
        save_templates(templates)
        return True
    return False


def append_history(question: str, sql: str, source: str, safe: bool, table_name: str | None = None, source_detail: dict | None = None, source_label: str | None = None) -> None:
    _ensure_memory_dir()
    record = {
        "question": question,
        "normalized_question": normalize_text(question),
        "sql": sql,
        "source": source,
        "source_label": source_label,
        "source_detail": source_detail,
        "safe": safe,
        "table_name": table_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(QUERY_HISTORY_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_candidate(question: str, sql: str, source: str, safe: bool, table_name: str | None = None, source_detail: dict | None = None, source_label: str | None = None) -> None:
    _ensure_memory_dir()
    record = {
        "question": question,
        "normalized_question": normalize_text(question),
        "sql": sql,
        "source": source,
        "source_label": source_label,
        "source_detail": source_detail,
        "safe": safe,
        "table_name": table_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(QUERY_CANDIDATES_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_history(limit: int = 50) -> list[dict]:
    _ensure_memory_dir()
    if not QUERY_HISTORY_PATH.exists():
        return []
    try:
        with open(QUERY_HISTORY_PATH, "r", encoding="utf-8") as f:
            lines = f.readlines()
        records = []
        for line in reversed(lines[-limit:]):
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return list(reversed(records))
    except IOError:
        return []


def load_candidates() -> list[dict]:
    _ensure_memory_dir()
    if not QUERY_CANDIDATES_PATH.exists():
        return []
    try:
        with open(QUERY_CANDIDATES_PATH, "r", encoding="utf-8") as f:
            lines = f.readlines()
        records = []
        seen = set()
        for line in reversed(lines):
            line = line.strip()
            if line:
                try:
                    obj = json.loads(line)
                    key = obj.get("normalized_question", "")
                    if key not in seen:
                        seen.add(key)
                        records.append(obj)
                except json.JSONDecodeError:
                    continue
        return list(reversed(records))
    except IOError:
        return []


def remove_candidate(normalized_question: str) -> None:
    try:
        with open(QUERY_CANDIDATES_PATH, "r", encoding="utf-8") as f:
            lines = f.readlines()
        kept = []
        for line in lines:
            line = line.strip()
            if line:
                try:
                    obj = json.loads(line)
                    if obj.get("normalized_question") != normalized_question:
                        kept.append(line)
                except json.JSONDecodeError:
                    kept.append(line)
        with open(QUERY_CANDIDATES_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(kept) + "\n" if kept else "")
    except IOError:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Hybrid Search (Layer 1 of 2-Layer RAG)
# These functions bridge query_memory.json with the new rag_engine
# ─────────────────────────────────────────────────────────────────────────────

def hybrid_retrieve_top_k(
    question: str,
    table_name: str | None = None,
    top_k: int = 5,
    min_score: float = 0.2,
) -> list[dict]:
    """Retrieve top-K candidates using hybrid scoring.

    Combines fuzzy string matching with keyword overlap.
    Returns list of match dicts (compatible with existing template format).
    """
    templates = load_templates()
    if not templates:
        return []

    all_table_names = [t.get("table_name", "") for t in get_all_tables()]
    normalized = normalize_text(question)
    q_words = _key_words(question)

    matches: list[dict] = []

    for tmpl in templates:
        if not _template_matches_table(tmpl, table_name, all_table_names):
            continue

        sql = tmpl.get("sql", "")
        if not sql:
            continue

        for pattern in tmpl.get("question_patterns", []):
            pattern_norm = normalize_text(pattern)
            if not pattern_norm:
                continue

            p_words = _key_words(pattern)
            common = q_words & p_words
            denom = max(min(len(q_words), len(p_words)), 1)
            overlap = len(common) / denom * 100.0

            token_set = fuzz.token_set_ratio(normalized, pattern_norm)
            token_sort = fuzz.token_sort_ratio(normalized, pattern_norm)
            ratio = fuzz.ratio(normalized, pattern_norm)
            partial = fuzz.partial_ratio(normalized, pattern_norm)
            lexical_score = max(token_set, token_sort * 0.96, ratio * 0.92, partial * 0.72)
            fuzzy_score = 100.0 if normalized == pattern_norm else (lexical_score * 0.72 + overlap * 0.28)

            if len(common) < 2 and normalized != pattern_norm:
                fuzzy_score = min(fuzzy_score, 54.0)

            quality_bonus = _template_quality_bonus(tmpl)
            final_score = max(0.0, min(100.0, fuzzy_score + quality_bonus))

            if final_score < min_score * 100:
                continue

            adapted_sql = rewrite_time_filter(rewrite_limit(sql, question), question)
            matches.append({
                "score": round(final_score, 2),
                "template_id": tmpl.get("id"),
                "description": tmpl.get("description"),
                "matched_pattern": pattern,
                "common_terms": sorted(common),
                "sql": adapted_sql,
                "raw_sql": sql,
                "can_direct": final_score >= RAG_DIRECT_MATCH_SCORE,
                "table_name": tmpl.get("table_name") or table_name,
                "rating": tmpl.get("rating", 1.0),
                "verified": tmpl.get("verified", True),
                "usage_count": tmpl.get("usage_count", 0),
            })

    matches.sort(key=lambda m: m["score"], reverse=True)
    return matches[:top_k]
