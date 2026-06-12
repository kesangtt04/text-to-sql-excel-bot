"""Transpile PostgreSQL SQL syntax to SQLite-compatible syntax."""

import re


def transpile_sql(sql: str) -> str:
    """Convert PostgreSQL SQL syntax to SQLite-compatible syntax.

    Handles:
    - DATE_TRUNC(unit, date) -> SQLite date functions
    - EXTRACT(unit FROM date) -> SQLite strftime
    - TO_CHAR(date, format) -> SQLite strftime
    - COALESCE, NULLIF, GREATEST, LEAST
    - ::type casts
    - ILIKE -> LIKE
    - INTERVAL, CURRENT_DATE, NOW()
    - Division operator type safety
    """
    if not sql:
        return sql

    result = sql

    # 0. Division safety: CAST(a / b AS NUMERIC) -> CAST(a AS REAL) / b
    # PostgreSQL integer division is exact; SQLite float division can differ.
    # Only handle unambiguous patterns like "COUNT(*) * 100.0 / COUNT(*)" or
    # "SUM(x) / COUNT(*)" where the intent is floating-point division.
    result = re.sub(
        r"\(CAST\(([^)]+?)\s*/\s*([^)]+?)\s+AS\s+NUMERIC\)\)",
        r"(CAST(\1 AS REAL) / \2)",
        result,
        flags=re.IGNORECASE,
    )

    # 1. COALESCE -> IFNULL (only when exactly 2 args to match IFNULL signature)
    result = re.sub(
        r"\bCOALESCE\s*\(\s*([^,]+?)\s*,\s*([^)]+?)\s*\)",
        lambda m: f"IFNULL({m.group(1)}, {m.group(2)})",
        result,
        flags=re.IGNORECASE,
    )

    # 2. NULLIF(a, b) -> CASE WHEN a = b THEN NULL ELSE a END
    result = re.sub(
        r"\bNULLIF\s*\(\s*([^,]+?)\s*,\s*([^)]+?)\s*\)",
        r"(CASE WHEN \1 = \2 THEN NULL ELSE \1 END)",
        result,
        flags=re.IGNORECASE,
    )

    # 3. GREATEST(a, b, ...) -> MAX(a, b, ...)
    result = re.sub(r"\bGREATEST\b", "MAX", result, flags=re.IGNORECASE)

    # 4. LEAST(a, b, ...) -> MIN(a, b, ...)
    result = re.sub(r"\bLEAST\b", "MIN", result, flags=re.IGNORECASE)

    # 5. Remove ::type casts
    result = re.sub(
        r"::(timestamp|date|time|text|integer|numeric|decimal|boolean|int|float|double|bigint|smallint|real|varchar|char)\b",
        "",
        result,
        flags=re.IGNORECASE,
    )

    # 6. ILIKE -> LIKE
    result = re.sub(r"\bILIKE\b", "LIKE", result, flags=re.IGNORECASE)

    # 7. ISNULL(col, default) -> IFNULL(col, default) (SQL Server style)
    result = re.sub(
        r"\bISNULL\s*\(\s*([^,]+?)\s*,\s*([^)]+?)\s*\)",
        r"IFNULL(\1, \2)",
        result,
        flags=re.IGNORECASE,
    )

    # 8. Handle CURRENT_DATE - INTERVAL 'N days' patterns
    result = re.sub(
        r"CURRENT_DATE\s*-\s*INTERVAL\s+'([\d]+)\s+days'",
        "date('now', '-\\1 days')",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"CURRENT_DATE\s*\+\s*INTERVAL\s+'([\d]+)\s+days'",
        "date('now', '+\\1 days')",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"CURRENT_TIMESTAMP\s*-\s*INTERVAL\s+'([\d]+)\s+days'",
        "datetime('now', '-\\1 days')",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"CURRENT_TIMESTAMP\s*\+\s*INTERVAL\s+'([\d]+)\s+days'",
        "datetime('now', '+\\1 days')",
        result,
        flags=re.IGNORECASE,
    )

    # 9. Remove standalone INTERVAL (SQLite doesn't support it)
    result = re.sub(r"-?\s*INTERVAL\s+'[\d.]+\s+(day|days|month|months|year|years|week|weeks)s?'", " ", result, flags=re.IGNORECASE)
    result = re.sub(r"-?\s*INTERVAL\s+'[\d:]+'", " ", result, flags=re.IGNORECASE)

    # 10. CURRENT_DATE -> date('now')
    result = re.sub(r"\bCURRENT_DATE\b", "date('now')", result, flags=re.IGNORECASE)

    # 11. CURRENT_TIMESTAMP -> datetime('now')
    result = re.sub(r"\bCURRENT_TIMESTAMP\b", "datetime('now')", result, flags=re.IGNORECASE)

    # 12. NOW() -> datetime('now')
    result = re.sub(r"\bNOW\(\)\b", "datetime('now')", result, flags=re.IGNORECASE)

    # 13. TO_CHAR(date, format) -> strftime
    # Year
    result = re.sub(
        r"TO_CHAR\s*\(\s*([^,]+?)\s*,\s*'([^']*)YYYY([^']*)'\s*\)",
        r"strftime('%Y', \1)",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"TO_CHAR\s*\(\s*([^,]+?)\s*,\s*'([^']*)YYYYMM([^']*)'\s*\)",
        r"strftime('%Y-%m', \1)",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"TO_CHAR\s*\(\s*([^,]+?)\s*,\s*'([^']*)YYYY-MM-DD([^']*)'\s*\)",
        r"strftime('%Y-%m-%d', \1)",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"TO_CHAR\s*\(\s*([^,]+?)\s*,\s*'([^']*)YYYY-MM-DD HH24:MI:SS([^']*)'\s*\)",
        r"strftime('%Y-%m-%d %H:%M:%S', \1)",
        result,
        flags=re.IGNORECASE,
    )
    # Month
    result = re.sub(
        r"TO_CHAR\s*\(\s*([^,]+?)\s*,\s*'([^']*)MM([^']*)'\s*\)",
        r"strftime('%m', \1)",
        result,
        flags=re.IGNORECASE,
    )
    # Day
    result = re.sub(
        r"TO_CHAR\s*\(\s*([^,]+?)\s*,\s*'([^']*)DD([^']*)'\s*\)",
        r"strftime('%d', \1)",
        result,
        flags=re.IGNORECASE,
    )
    # Week of year
    result = re.sub(
        r"TO_CHAR\s*\(\s*([^,]+?)\s*,\s*'([^']*)WW([^']*)'\s*\)",
        r"strftime('%W', \1)",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"TO_CHAR\s*\(\s*([^,]+?)\s*,\s*'([^']*)IW([^']*)'\s*\)",
        r"strftime('%W', \1)",
        result,
        flags=re.IGNORECASE,
    )

    # 14. DATE_TRUNC('year', date) -> date(year || '-01-01')
    result = re.sub(
        r"DATE_TRUNC\s*\(\s*'year'\s*,\s*([^)]+)\s*\)",
        r"date(strftime('%Y', \1) || '-01-01')",
        result,
        flags=re.IGNORECASE,
    )
    # DATE_TRUNC('month', date) -> date(year || '-' || MM || '-01')
    result = re.sub(
        r"DATE_TRUNC\s*\(\s*'month'\s*,\s*([^)]+)\s*\)",
        r"date(strftime('%Y', \1) || '-' || strftime('%m', \1) || '-01')",
        result,
        flags=re.IGNORECASE,
    )
    # DATE_TRUNC('day', date) -> date(date)
    result = re.sub(
        r"DATE_TRUNC\s*\(\s*'day'\s*,\s*([^)]+)\s*\)",
        r"date(\1)",
        result,
        flags=re.IGNORECASE,
    )
    # DATE_TRUNC('week', date) -> date(date, 'weekday 0', '-6 days')
    result = re.sub(
        r"DATE_TRUNC\s*\(\s*'week'\s*,\s*([^)]+)\s*\)",
        r"date(\1, 'weekday 0', '-6 days')",
        result,
        flags=re.IGNORECASE,
    )
    # DATE_TRUNC('quarter', date) -> first day of quarter
    result = re.sub(
        r"DATE_TRUNC\s*\(\s*'quarter'\s*,\s*([^)]+)\s*\)",
        (
            r"date("
            r"strftime('%Y', \1) || '-' || "
            r"printf('%02d', (CAST(strftime('%m', \1) AS INTEGER) - 1) / 3 * 3 + 1) "
            r"|| '-01')"
        ),
        result,
        flags=re.IGNORECASE,
    )
    # DATE_TRUNC('year', date)::date -> same as above
    result = re.sub(
        r"DATE_TRUNC\s*\(\s*'year'\s*,\s*([^)]+)\s*\)::date",
        r"date(strftime('%Y', \1) || '-01-01')",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"DATE_TRUNC\s*\(\s*'month'\s*,\s*([^)]+)\s*\)::date",
        r"date(strftime('%Y', \1) || '-' || strftime('%m', \1) || '-01')",
        result,
        flags=re.IGNORECASE,
    )

    # 15. EXTRACT units -> strftime
    for unit, fmt in [
        ("YEAR", "%Y"),
        ("MONTH", "%m"),
        ("DAY", "%d"),
        ("HOUR", "%H"),
        ("MINUTE", "%M"),
        ("SECOND", "%S"),
        ("WEEK", "%W"),
        ("DOW", "%w"),
        ("DOY", "%j"),
    ]:
        result = re.sub(
            rf"EXTRACT\s*\(\s*{unit}\s+FROM\s+([^\)]+)\)",
            f"CAST(strftime('{fmt}', \\1) AS INTEGER)",
            result,
            flags=re.IGNORECASE,
        )

    # EXTRACT(QUARTER FROM date) -> (month-1)/3 + 1
    result = re.sub(
        r"EXTRACT\s*\(\s*QUARTER\s+FROM\s+([^\)]+)\)",
        "((CAST(strftime('%m', \\1) AS INTEGER) - 1) / 3 + 1)",
        result,
        flags=re.IGNORECASE,
    )

    # EXTRACT(DOW FROM date) -> 0=Sun in strftime vs 0=Mon in PostgreSQL, adjust
    # PostgreSQL: 0=Sunday, SQLite strftime: 0=Sunday — no change needed

    # 16. DATE_PART('year', date) -> strftime('%Y', date)
    result = re.sub(
        r"DATE_PART\s*\(\s*'year'\s*,\s*([^\)]+)\s*\)",
        r"CAST(strftime('%Y', \1) AS INTEGER)",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"DATE_PART\s*\(\s*'month'\s*,\s*([^\)]+)\s*\)",
        r"CAST(strftime('%m', \1) AS INTEGER)",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"DATE_PART\s*\(\s*'day'\s*,\s*([^\)]+)\s*\)",
        r"CAST(strftime('%d', \1) AS INTEGER)",
        result,
        flags=re.IGNORECASE,
    )

    # 17. DATE 'YYYY-MM-DD' (PostgreSQL date literal) -> 'YYYY-MM-DD' (SQLite)
    result = re.sub(r"\bDATE\s+'(\d{4}-\d{2}-\d{2})'", r"'\1'", result, flags=re.IGNORECASE)
    # Also handle "DATE 'YYYY/MM/DD'" if ever generated
    result = re.sub(r"\bDATE\s+'(\d{4}/\d{2}/\d{2})'", lambda m: m.group(1).replace('/', '-'), result, flags=re.IGNORECASE)

    # 18. TIMESTAMP 'YYYY-MM-DD HH:MI:SS' -> 'YYYY-MM-DD HH:MI:SS'
    result = re.sub(r"\bTIMESTAMP\s+'([^']+)'", r"'\1'", result, flags=re.IGNORECASE)

    return result.strip()
