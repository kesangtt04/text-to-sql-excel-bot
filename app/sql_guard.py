"""Validate model output SQL for safety and column correctness.

All semantic role rules (customer vs salesperson columns) are READ from
schema["business_rules"]["entity_definitions"] — NOT hardcoded.

Additionally validates:
- Text filters use normalized columns (_norm, _compact)
- Columns referenced exist in the actual schema
"""

import re

from app.table_registry import get_valid_columns, get_all_tables, table_exists

UNSAFE_KEYWORDS = [
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE",
    "CREATE", "GRANT", "REVOKE", "MERGE", "CALL", "EXEC", "EXECUTE",
    "COPY", "VACUUM", "BEGIN", "COMMIT", "ROLLBACK", "TRANSACTION",
    "IMPORT", "EXPORT", "LOAD", "BACKUP", "RESTORE",
]

COMMENT_PATTERNS = [r"--", r"/\*", r"\*/"]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_ctes(sql: str) -> dict[str, set[str]]:
    """Parse CTEs from a WITH clause."""
    ctes: dict[str, set[str]] = {}
    with_match = re.search(r"\bWITH\b", sql, re.IGNORECASE)
    if not with_match:
        return ctes
    raw = sql[with_match.end():]
    i = 0
    n = len(raw)
    cte_blocks: list[tuple[str, str]] = []

    while i < n:
        m = re.match(r"([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(\s*", raw[i:], re.IGNORECASE)
        if not m:
            i += 1
            continue
        cte_name = m.group(1).lower()
        body_start = i + m.end()
        depth = 1
        pos = body_start
        while pos < n and depth > 0:
            if raw[pos] == '(':
                depth += 1
            elif raw[pos] == ')':
                depth -= 1
            pos += 1
        cte_blocks.append((cte_name, raw[body_start:pos - 1]))
        i = pos

    if not cte_blocks:
        return ctes

    for cte_name, cte_body in cte_blocks:
        cols: set[str] = set()
        sel_m = re.search(r"\bSELECT\s+(.+?)\s+FROM\b", cte_body, re.IGNORECASE | re.DOTALL)
        if not sel_m:
            continue
        select_clause = sel_m.group(1)
        sql_keywords = {
            "as", "and", "or", "not", "in", "on", "by", "to", "from", "where", "join",
            "left", "right", "inner", "outer", "full", "cross", "null", "true", "false",
            "count", "sum", "avg", "min", "max", "total", "abs", "round",
            "coalesce", "nullif", "cast", "upper", "lower", "trim", "length",
            "strftime", "date", "datetime", "substr", "replace", "instr",
            "iif", "ifnull", "nvl", "null", "true", "false", "distinct",
            "case", "when", "then", "else", "end",
        }
        for alias_m in re.finditer(r"\bAS\s+([a-zA-Z_][a-zA-Z0-9_]*)", select_clause, re.IGNORECASE):
            cols.add(alias_m.group(1).lower())
        for col_m in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", select_clause):
            token = col_m.group(1).lower()
            if token not in sql_keywords:
                cols.add(token)
        ctes[cte_name] = cols

    return ctes


def _strip_cte_definitions(sql: str) -> str:
    """Remove CTE definitions so outer validation does not misread inner CTE SQL."""
    with_match = re.search(r"\bWITH\b", sql, re.IGNORECASE)
    if not with_match:
        return sql

    raw = sql[with_match.end():]
    i = 0
    n = len(raw)
    last_pos = 0

    while i < n:
        m = re.match(r"\s*([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(", raw[i:], re.IGNORECASE)
        if not m:
            break
        body_start = i + m.end()
        depth = 1
        pos = body_start
        while pos < n and depth > 0:
            if raw[pos] == '(':
                depth += 1
            elif raw[pos] == ')':
                depth -= 1
            pos += 1
        last_pos = pos
        remainder = raw[pos:]
        comma_match = re.match(r"\s*,", remainder)
        if comma_match:
            i = pos + comma_match.end()
            last_pos = i
            continue
        return raw[pos:].lstrip()

    return sql


def _extract_table_names(sql: str) -> list[str]:
    """Extract table names from SQL, skipping CTE names."""
    ctes = _parse_ctes(sql)
    cte_names: set[str] = set(ctes.keys())
    sql_outer = _strip_cte_definitions(sql)
    table_pattern = re.compile(
        r"\bFROM\s+(\w+)(?=\s|$|\)|WHERE|ORDER|GROUP|HAVING|LIMIT|OFFSET|AND|OR|UNION|JOIN)",
        re.IGNORECASE,
    )
    join_pattern = re.compile(r"\bJOIN\s+(\w+)\b", re.IGNORECASE)
    tables = []
    for m in table_pattern.findall(sql):
        if m.lower() not in cte_names:
            tables.append(m)
    for m in join_pattern.findall(sql):
        if m.lower() not in cte_names:
            tables.append(m)
    for m in table_pattern.findall(sql_outer):
        if m.lower() not in cte_names:
            tables.append(m)
    for m in join_pattern.findall(sql_outer):
        if m.lower() not in cte_names:
            tables.append(m)
    return list(set(tables))


def _parse_alias_map(sql: str) -> dict[str, str]:
    """Parse table aliases."""
    alias_map: dict[str, str] = {}
    for m in re.finditer(r"\bFROM\s+(\w+)\s+AS\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", sql, re.IGNORECASE):
        alias_map[m.group(2).lower()] = m.group(1).lower()
    for m in re.finditer(
        r"\bFROM\s+(\w+)\s+([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+WHERE|\s+ORDER|\s+GROUP|\s+LEFT|\s+RIGHT|\s+INNER|\s+OUTER|\s+JOIN|\s*$|\s+ON|\s+AND|\s+OR|\s*\))",
        sql, re.IGNORECASE
    ):
        alias_map[m.group(2).lower()] = m.group(1).lower()
    for m in re.finditer(r"\bJOIN\s+(\w+)\s+AS\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", sql, re.IGNORECASE):
        alias_map[m.group(2).lower()] = m.group(1).lower()
    for m in re.finditer(
        r"\bJOIN\s+(\w+)\s+([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+WHERE|\s+ORDER|\s+GROUP|\s+LEFT|\s+RIGHT|\s+INNER|\s+OUTER|\s+ON|\s+AND|\s+OR|\s*$|\s*\))",
        sql, re.IGNORECASE
    ):
        alias_map[m.group(2).lower()] = m.group(1).lower()
    return alias_map


def _parse_subquery_aliases(sql: str) -> set[str]:
    """Parse subquery aliases like (SELECT ...) alias."""
    aliases: set[str] = set()
    # Match: ) <alias> followed by WHERE/FROM/JOIN/ORDER/GROUP/HAVING/LIMIT/; or end
    pattern = re.compile(
        r"\)\s*([a-zA-Z_][a-zA-Z0-9_]*)\b(?=\s*(?:WHERE|ORDER|GROUP|HAVING|LIMIT|JOIN|AND|OR|FROM|UNION|;|$))",
        re.IGNORECASE
    )
    for m in pattern.finditer(sql):
        aliases.add(m.group(1).lower())
    return aliases


def _parse_subquery_outputs(sql: str) -> dict[str, set[str]]:
    """Parse columns exposed by inline subqueries used in FROM/JOIN clauses."""
    outputs: dict[str, set[str]] = {}
    pattern = re.compile(
        r"\b(?:FROM|JOIN)\s*\(\s*SELECT\s+(?P<select>.*?)\s+FROM\b(?P<body>.*?)\)\s+(?:AS\s+)?(?P<alias>[a-zA-Z_][a-zA-Z0-9_]*)",
        re.IGNORECASE | re.DOTALL,
    )
    sql_keywords = {
        "as", "and", "or", "not", "in", "on", "by", "to", "from", "where", "join",
        "left", "right", "inner", "outer", "full", "cross", "null", "true", "false",
        "count", "sum", "avg", "min", "max", "total", "abs", "round",
        "coalesce", "nullif", "cast", "upper", "lower", "trim", "length",
        "strftime", "date", "datetime", "substr", "replace", "instr",
        "iif", "ifnull", "nvl", "distinct", "case", "when", "then", "else", "end",
    }
    for match in pattern.finditer(sql):
        alias = match.group("alias").lower()
        select_clause = match.group("select")
        cols: set[str] = set()
        for alias_m in re.finditer(r"\bAS\s+([a-zA-Z_][a-zA-Z0-9_]*)", select_clause, re.IGNORECASE):
            cols.add(alias_m.group(1).lower())
        for col_m in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", select_clause):
            token = col_m.group(1).lower()
            if token not in sql_keywords:
                cols.add(token)
        outputs[alias] = cols
    return outputs


# ─────────────────────────────────────────────────────────────────────────────
# Schema-driven helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_entity_definitions(schema: dict) -> dict:
    """Get entity definitions from schema business_rules, or empty dict."""
    if not schema:
        return {}
    biz = schema.get("business_rules", {})
    return biz.get("entity_definitions", {})


def _get_entity_columns(schema: dict, entity: str, key: str = "id_columns") -> list[str]:
    """Get columns for a given entity from schema."""
    entities = _get_entity_definitions(schema)
    return entities.get(entity, {}).get(key, [])


# ─────────────────────────────────────────────────────────────────────────────
# Safety validation
# ─────────────────────────────────────────────────────────────────────────────

def validate_output(output: str) -> tuple[bool, str]:
    """Validate model output for safety."""
    if not output:
        return False, "ERROR: CANNOT_GENERATE_SQL"
    if output.startswith("ERROR:"):
        return True, ""
    upper_output = output.upper()
    for keyword in UNSAFE_KEYWORDS:
        if re.search(rf"\b{keyword}\b", upper_output):
            return False, "ERROR: UNSAFE_REQUEST"
    for comment in COMMENT_PATTERNS:
        if re.search(comment, output):
            return False, "ERROR: CANNOT_GENERATE_SQL"
    if ";" in output:
        parts = output.split(";")
        non_empty = [p.strip() for p in parts if p.strip()]
        if len(non_empty) > 1:
            return False, "ERROR: CANNOT_GENERATE_SQL"
    stripped = output.strip().upper()
    if not (stripped.startswith("SELECT") or stripped.startswith("WITH")):
        return False, "ERROR: CANNOT_GENERATE_SQL"
    table_names = _extract_table_names(output)
    unknown_tables = [t for t in table_names if not table_exists(t)]
    if unknown_tables:
        return False, f"ERROR: UNKNOWN_TABLE - Bang khong ton tai: {', '.join(unknown_tables)}. Cac bang hop le: {[t['table_name'] for t in get_all_tables()]}"
    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# Column validation
# ─────────────────────────────────────────────────────────────────────────────

def validate_columns(sql: str) -> tuple[bool, str, list[str]]:
    """Check if SQL uses only valid columns.

    Also validates that text filters use _norm or _compact columns when available.
    """
    table_names = _extract_table_names(sql)
    ctes = _parse_ctes(sql)
    sql_outer = _strip_cte_definitions(sql)

    if not table_names and not ctes:
        return True, "", []

    all_valid_columns: dict[str, set[str]] = {}
    alias_map = _parse_alias_map(sql)
    for tname in table_names:
        if table_exists(tname):
            cols = get_valid_columns(tname)
            all_valid_columns[tname] = {c.upper() for c in cols}
            # Also add _norm and _compact variants
            for c in cols:
                if not c.endswith("_norm") and not c.endswith("_compact"):
                    all_valid_columns[tname].add(f"{c}_norm".upper())
                    all_valid_columns[tname].add(f"{c}_compact".upper())
            for alias, real_table in alias_map.items():
                if real_table == tname.lower() and alias not in all_valid_columns:
                    all_valid_columns[alias] = {c.upper() for c in cols}

    for cte_name, cte_cols in ctes.items():
        all_valid_columns[cte_name] = {c.upper() for cte_col in cte_cols for c in [cte_col]}

    # Also parse subquery aliases like (SELECT ...) t
    subquery_aliases = _parse_subquery_aliases(sql)
    subquery_outputs = _parse_subquery_outputs(sql)
    for alias in subquery_aliases:
        all_valid_columns[alias] = {c.upper() for c in subquery_outputs.get(alias, set())}

    if not all_valid_columns:
        return True, "", []

    qualified_pattern = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)\b")

    SKIP_WORDS: set[str] = {
        "AS", "AND", "OR", "NOT", "IN", "ON", "BY", "TO", "FROM", "WHERE", "JOIN",
        "LEFT", "RIGHT", "INNER", "OUTER", "FULL", "CROSS", "NULL", "TRUE", "FALSE",
        "COUNT", "SUM", "AVG", "MIN", "MAX", "COALESCE", "NULLIF", "CAST", "EXTRACT",
        "DATE", "NOW", "CURRENT_DATE", "CURRENT_TIMESTAMP", "INTERVAL", "DAY", "MONTH", "YEAR",
        "STRFTIME", "JULIANDAY", "TIME", "TIMESTAMP",
        "GROUP", "ORDER", "HAVING", "LIMIT", "OFFSET", "UNION", "EXCEPT", "INTERSECT",
        "CASE", "WHEN", "THEN", "ELSE", "END", "OVER", "PARTITION", "BETWEEN", "LIKE",
        "ILIKE", "IS", "ASC", "DESC", "NULLS", "FIRST", "LAST", "WITH", "RECURSIVE",
    }

    # Build full skip list
    ALL_SKIP = SKIP_WORDS.copy()
    ALL_SKIP.update(c.upper() for c in SKIP_WORDS)

    # Build set of all valid column names (used in both branches)
    all_valid: set[str] = set()
    for cols in all_valid_columns.values():
        all_valid.update(cols)

    sql_for_scope_check = sql_outer if ctes else sql

    if len(table_names) > 1:
        bare_pattern = re.compile(
            r"(?<![a-zA-Z0-9_])([a-zA-Z_][a-zA-Z0-9_]*)(?=\s*[=,<>+\-/\)]|\s*\()"
        )
        qualified_positions = set()
        for m in qualified_pattern.finditer(sql_for_scope_check):
            qualified_positions.update(range(m.start(), m.end()))
        ambiguous = []
        unknown_bare = []
        real_table_names = {t for t in all_valid_columns if t not in alias_map}
        for m in bare_pattern.finditer(sql_for_scope_check):
            if m.start() in qualified_positions:
                continue
            col = m.group(1).upper()
            if col in ALL_SKIP:
                continue
            tables_with_col = [t for t, cols in all_valid_columns.items() if col in cols and t in real_table_names]
            if len(tables_with_col) > 1:
                ambiguous.append(f"'{col}' (hien dien trong {', '.join(tables_with_col)})")
            elif len(tables_with_col) == 0:
                unknown_bare.append(f"'{col}'")
        if unknown_bare:
            return False, f"ERROR: UNKNOWN_FIELD - Cot khong ton tai: {', '.join(unknown_bare)}.", unknown_bare
        if ambiguous:
            return False, f"ERROR: NEED_MORE_INFO - Cot bi nhieu nghia: {', '.join(ambiguous)}.", ambiguous

    if len(all_valid_columns) >= 1:
        bare_pattern = re.compile(
            r"(?<![a-zA-Z0-9_])([a-zA-Z_][a-zA-Z0-9_]*)(?=\s*(?:[=,<>+\-/\)]|\s*\(|,|\s+FROM|\s+WHERE|\s+AND|\s+OR|\s+ON|\s+IN|\s+GROUP|\s+ORDER|\s+HAVING|\s+AS|\s+LIMIT|$))"
        )
        sql_no_strings = re.sub(r"'(?:[^']|'')*'", "''", sql_for_scope_check)
        outer_from_subquery = bool(subquery_aliases)
        if outer_from_subquery:
            first_subquery_from = re.search(r"\bFROM\s*\(", sql_no_strings, re.IGNORECASE)
            outer_select_clause = sql_no_strings
            if first_subquery_from:
                outer_select_clause = sql_no_strings[:first_subquery_from.start()]
            outer_unknown = []
            for m in bare_pattern.finditer(outer_select_clause):
                col_name = m.group(1)
                col_upper = col_name.upper()
                if col_upper in ALL_SKIP:
                    continue
                if col_upper not in all_valid:
                    outer_unknown.append(f"'{col_name}'")
            if outer_unknown:
                exposed_cols = sorted({c for cols in subquery_outputs.values() for c in cols})
                return (
                    False,
                    "ERROR: OUTER_SCOPE_UNKNOWN_FIELD - Cot outer query khong ton tai: "
                    f"{', '.join(dict.fromkeys(outer_unknown))}. "
                    f"Subquery hien chi expose: {exposed_cols}. "
                    "Neu subquery co SUM(total) AS order_total thi outer query phai SUM(order_total), khong duoc SUM(total).",
                    list(dict.fromkeys(outer_unknown)),
                )
        select_aliases: set[str] = set()
        for m in re.finditer(r"\bAS\s+([a-zA-Z_][a-zA-Z0-9_]*)(?=\s*(?:,|\s+FROM|\s+WHERE|\s+AND|\s+OR|\s+GROUP|\s+ORDER|\s+HAVING|\s+LIMIT|$))", sql_for_scope_check, re.IGNORECASE):
            select_aliases.add(m.group(1).upper())
        sql_for_bare = re.sub(r"'(?:[^']|'')*'", "''", sql_for_scope_check)
        unknown_bare_all = []
        known_identifiers = all_valid | ALL_SKIP | select_aliases
        for tbl_cols in all_valid_columns.keys():
            known_identifiers.add(tbl_cols.upper())
            known_identifiers.add(tbl_cols.lower())
        for m in bare_pattern.finditer(sql_for_bare):
            col = m.group(1).upper()
            if col in known_identifiers:
                continue
            if col not in all_valid:
                unknown_bare_all.append(f"'{m.group(1)}'")
        if unknown_bare_all:
            return False, f"ERROR: UNKNOWN_FIELD - Cot khong ton tai: {', '.join(unknown_bare_all)}.", unknown_bare_all

    return True, "", []


def validate_normalized_columns(sql: str) -> tuple[bool, str]:
    """Check that text/entity filters use _norm or _compact columns when available.

    Returns (needs_warning, message) — warning only, does not block execution.
    """
    sql_lower = sql.lower()

    # Find entity columns used in LIKE/= filters
    entity_like_pattern = re.compile(
        r"(?:LOWER\s*\()?\s*([a-zA-Z_][a-zA-Z0-9_]*)(?:\s*\))?\s*(?:LIKE|=|ILIKE)\s*(?:LOWER\s*\()?\s*['\"]",
        re.IGNORECASE
    )

    warnings = []
    for m in entity_like_pattern.finditer(sql):
        col = m.group(1).lower()
        # Skip if already a _norm or _compact column
        if col.endswith("_norm") or col.endswith("_compact"):
            continue
        # Skip numeric columns
        if col in ("price", "quantity", "total", "cost", "amount", "revenue", "discount"):
            continue
        # Suggest _norm variant
        warnings.append(
            f"Text filter on '{col}' should use '{col}_norm' or '{col}_compact' for better matching. "
            f"Current: {m.group(0)}"
        )

    if warnings:
        return True, " | ".join(warnings)
    return False, ""


# ─────────────────────────────────────────────────────────────────────────────
# SQL JOIN validation using relationship metadata
# ─────────────────────────────────────────────────────────────────────────────

def _extract_join_pairs(sql: str) -> list[tuple[str, str, str, str]]:
    """Extract all (table_a, col_a, table_b, col_b) JOIN pairs from SQL.

    Handles:
      - INNER JOIN, LEFT JOIN, RIGHT JOIN, FULL JOIN
      - Explicit ON clauses
      - Implicit joins in WHERE
      - Table aliases
    """
    import re as _re

    # Get alias map
    alias_map: dict[str, str] = {}
    for m in _re.finditer(r"\bFROM\s+(\w+)\s+(?:AS\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\b", sql, _re.IGNORECASE):
        alias_map[m.group(2).lower()] = m.group(1).lower()
    for m in _re.finditer(r"\bJOIN\s+(\w+)\s+(?:AS\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\b", sql, _re.IGNORECASE):
        alias_map[m.group(2).lower()] = m.group(1).lower()

    def resolve_alias(tbl: str) -> str:
        return alias_map.get(tbl.lower(), tbl.lower())

    # Extract JOIN ON pairs
    join_pairs: list[tuple[str, str, str, str]] = []

    # Pattern: table_a.col_a = table_b.col_b (or the reverse)
    on_pattern = _re.compile(
        r"\bJOIN\s+(\w+)\b.*?"
        r"\bON\s+"
        r"(?:([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"
        r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*([a-zA-Z_][a-zA-Z0-9_]*)|"
        r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*([a-zA-Z_][a-zA-Z0-9_9_]*)\s*=\s*"
        r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*([a-zA-Z_][a-zA-Z0-9_]*))",
        _re.IGNORECASE | _re.DOTALL,
    )

    # Find the main FROM table
    from_match = _re.search(r"\bFROM\s+(\w+)\b", sql, _re.IGNORECASE)
    main_table = resolve_alias(from_match.group(1)) if from_match else ""

    # Better approach: find all table references in ON clauses
    join_sections = _re.finditer(
        r"\bJOIN\s+(\w+)\b(?:.*?\bON\s+([\w\.\s='`<>]+?))?(?=\s+JOIN|\s+WHERE|\s+ORDER|\s+GROUP|\s+HAVING|\s+LIMIT|\s*$|$)",
        sql, _re.IGNORECASE | _re.DOTALL
    )

    for join_sec in _re.finditer(
        r"\bJOIN\s+(\w+)\b\s+(?:AS\s+)?([a-zA-Z_][a-zA-Z0-9_]*)?.*?"
        r"(?:\bON\b\s+([\w\.\s='`<>=]+\d*))",
        sql, _re.IGNORECASE | _re.DOTALL
    ):
        joined_table = resolve_alias(join_sec.group(1))
        on_clause = join_sec.group(3) if len(join_sec.groups()) >= 3 else ""

        # Parse "a.col1 = b.col2" from ON clause
        eq_match = _re.search(
            r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*([a-zA-Z_][a-zA-Z0-9_]*)",
            on_clause, _re.IGNORECASE
        )
        if eq_match:
            t1 = resolve_alias(eq_match.group(1))
            c1 = eq_match.group(2)
            t2 = resolve_alias(eq_match.group(3))
            c2 = eq_match.group(4)
            if t1 != t2:
                join_pairs.append((t1, c1, t2, c2))

    # Also handle implicit joins in WHERE (table1.col = table2.col)
    implicit_pattern = _re.compile(
        r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"
        r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*([a-zA-Z_][a-zA-Z0-9_]*)",
        _re.IGNORECASE
    )

    # Find all table pairs in WHERE that look like JOIN conditions
    # Only count if they appear in a WHERE context between FROM and other clauses
    where_start = _re.search(r"\bWHERE\b", sql, _re.IGNORECASE)
    if where_start:
        where_region = sql[where_start.start():]
        for m in implicit_pattern.finditer(where_region):
            t1 = resolve_alias(m.group(1))
            c1 = m.group(2)
            t2 = resolve_alias(m.group(3))
            # Stop if we hit another clause
            if t1 != t2:
                # Check this pair is not already covered by explicit JOIN
                already_covered = any(
                    (ta == t1 and tb == t2) or (ta == t2 and tb == t1)
                    for ta, _, tb, _ in join_pairs
                )
                if not already_covered:
                    # Only add if it looks like a relationship (not a filter)
                    join_pairs.append((t1, c1, t2, c2))

    return join_pairs


def validate_sql_joins(sql: str) -> tuple[bool, str]:
    """Validate all JOIN pairs in SQL against relationship metadata.

    Returns (is_valid, message).
    - is_valid=True means all joins are in relationship metadata.
    - is_valid=False with warning message if joins are not in metadata or are suspicious.
    """
    try:
        from app.relationship_store import validate_join_pair
    except ImportError:
        return True, ""  # Fallback if relationship_store unavailable

    join_pairs = _extract_join_pairs(sql)

    if not join_pairs:
        return True, ""

    errors: list[str] = []
    warnings: list[str] = []

    for table_a, col_a, table_b, col_b in join_pairs:
        result = validate_join_pair(table_a, col_a, table_b, col_b)

        if not result["valid"]:
            errors.append(
                f"Khong co metadata quan he giua {table_a}.{col_a} va {table_b}.{col_b}. "
                f"Hay kiem tra lai SQL."
            )

        if result.get("warning"):
            warnings.append(result["warning"])

        if result.get("is_forbidden"):
            errors.append(
                f"CAP NHAT: Cot '{col_a}' hoac '{col_b}' la forbidden join key. "
                f"Chi JOIN khi day la quan he thuc su."
            )

    all_messages = []
    if errors:
        all_messages.extend(errors)
    if warnings:
        all_messages.append("CANH BAC: " + "; ".join(warnings))

    if all_messages:
        full_message = "\n".join(all_messages)
        return False, full_message

    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# Semantic role validation + retry prompt builder
# ─────────────────────────────────────────────────────────────────────────────

def _detect_question_role(question: str) -> str | None:
    """Detect the primary semantic role from the question."""
    q = question.lower()
    role_keywords = [
        ("customer",    ["khach hang", "customer", "client", "buyer", "cong ty", "nguoi mua"]),
        ("salesperson", ["sale", "nhan vien", "sale person", "salesperson", "seller", "nguoi ban"]),
        ("order",      ["don hang", "order", "hoa don"]),
        ("product",    ["san pham", "product", "item", "hang hoa"]),
        ("brand",      ["thuong hieu", "brand", "hang"]),
        ("category",   ["danh muc", "category", "phan loai"]),
        ("revenue",    ["doanh thu", "revenue", "tong tien", "gia tri"]),
    ]
    best_role, best_score = None, 0
    for role, keywords in role_keywords:
        score = sum(1 for kw in keywords if kw in q)
        if score > best_score:
            best_score = score
            best_role = role
    return best_role if best_score > 0 else None


def validate_sql_semantic_roles(
    question: str,
    sql: str,
    table_name: str | None = None,
    schema: dict | None = None,
) -> tuple[bool, str | None, str | None]:
    """Validate SQL semantic roles using schema entity_definitions."""
    if not sql or not sql.strip():
        return True, None, None

    question_role = _detect_question_role(question)
    if not question_role:
        return True, None, None

    # Use schema if provided; otherwise try to load from table_name
    if schema is None and table_name:
        try:
            from app.table_registry import get_table_schema
            schema = get_table_schema(table_name)
        except Exception:
            pass

    entities = _get_entity_definitions(schema)
    sql_up = sql.upper()
    sql_lower = sql.lower()

    # Check: customer question using salesperson columns
    if question_role == "customer":
        sale_cols = _get_entity_columns(schema, "salesperson", "id_columns") + \
                    _get_entity_columns(schema, "salesperson", "name_columns")
        used_sale = [c for c in sale_cols if c.upper() in sql_up]
        if used_sale:
            cust_cols = _get_entity_columns(schema, "customer", "id_columns") + \
                        _get_entity_columns(schema, "customer", "name_columns")
            return False, (
                f"ERROR: SEMANTIC_ROLE_CONFLICT - Khong dung cot sale: {', '.join(used_sale)}. "
                f"Dung cot customer: {cust_cols if cust_cols else 'organization_id, organization_name'}."
            ), None

    # Check: salesperson question using customer columns
    if question_role == "salesperson":
        cust_cols = _get_entity_columns(schema, "customer", "id_columns") + \
                    _get_entity_columns(schema, "customer", "name_columns")
        used_cust = [c for c in cust_cols if c.upper() in sql_up]
        if used_cust:
            sale_cols = _get_entity_columns(schema, "salesperson", "id_columns") + \
                        _get_entity_columns(schema, "salesperson", "name_columns")
            return False, (
                f"ERROR: SEMANTIC_ROLE_CONFLICT - Khong dung cot customer: {', '.join(used_cust)}. "
                f"Dung cot sale: {sale_cols if sale_cols else 'SO_Sale_ID, SO_Sale_Name'}."
            ), None

    # Check: revenue question using quantity
    if question_role == "revenue":
        if "quantity" in sql_lower and "total" not in sql_lower and "sum(quantity)" in sql_lower:
            metric_cols = entities.get("revenue", {}).get("metric_columns", [])
            rev_col = metric_cols[0] if metric_cols else "total"
            return False, (
                f"ERROR: SEMANTIC_ROLE_CONFLICT - Dung SUM(quantity) cho cau hoi doanh thu. "
                f"Dung SUM({rev_col})."
            ), None

    # Check: quantity question using revenue
    if question_role == "product":
        if "total" in sql_lower and "quantity" not in sql_lower:
            qty_cols = entities.get("quantity_sold", {}).get("metric_columns", [])
            qty_col = qty_cols[0] if qty_cols else "quantity"
            return False, (
                f"ERROR: SEMANTIC_ROLE_CONFLICT - Dung SUM(total) cho cau hoi so luong. "
                f"Dung SUM({qty_col})."
            ), None

    return True, None, None


def build_semantic_retry_prompt(
    question: str,
    sql: str,
    error_message: str,
    table_name: str | None = None,
    intent: dict | None = None,
    resolved_filters: list | None = None,
) -> str:
    """Build retry prompt with schema-driven feedback."""
    import unicodedata

    schema = None
    if table_name:
        try:
            from app.table_registry import get_table_schema
            schema = get_table_schema(table_name)
        except Exception:
            pass

    entities = _get_entity_definitions(schema)
    role = _detect_question_role(question) or "unknown"
    q_lower = question.lower()
    flat = unicodedata.normalize('NFD', q_lower)
    flat = ''.join(c for c in flat if unicodedata.category(c) != 'Mn')
    err_lower = error_message.lower()
    import re as _re

    # ── Zero-value order handling ─────────────────────────────────────────────
    is_zero_value_q = any(kw in flat for kw in ["don 0d", "don mien phi", "don qua tang", "don gia cong"])
    if any(kw in err_lower for kw in ["zero-value", "don 0d", "total=0", "loai tru don 0d"]) or \
       ("completed row filter" in err_lower and "da ban" in flat):

        if is_zero_value_q:
            return (
                f"\n=== LOI: DEM DON 0d / GIA CONG / QUA TANG ===\n"
                f"Cau hoi: \"{question}\"\n"
                f"Loi: {error_message}\n"
                f"\nTra SQL voi HAVING SUM(total) = 0, khong giai thich.\n"
            )
        else:
            # Infer the order id column from schema
            order_id_cols = _get_entity_columns(schema, "order", "id_columns")
            order_id = order_id_cols[0] if order_id_cols else "order_id"
            return (
                f"\n=== LOI: LOAI TRU DON 0d ===\n"
                f"Cau hoi: \"{question}\"\n"
                f"Loi: {error_message}\n"
                f"\nTra SQL voi:\n"
                f"  SELECT COUNT(*) FROM (SELECT {order_id} FROM [bang] "
                f"WHERE line_status = 294 GROUP BY {order_id} HAVING SUM(total) > 0) t;\n"
                f"Chi SQL, khong giai thich.\n"
            )

    # ── ENTITY_LIST_REQUIRES_DISTINCT ─────────────────────────────────────────────
    if "entity_list_requires_distinct" in err_lower or "danh sach entity" in err_lower:
        # Detect entity type
        entity_hint = ""
        flat_for_entity = flat
        entity_keywords = [
            ("customer",    ["khach hang", "customer", "buyer", "cong ty"]),
            ("product",     ["san pham", "product", "mat hang", "item"]),
            ("brand",       ["thuong hieu", "brand", "hang sx"]),
            ("salesperson", ["sale", "nhan vien", "seller"]),
            ("category",    ["danh muc", "category", "phan loai"]),
        ]
        for ent, kws in entity_keywords:
            if any(kw in flat_for_entity for kw in kws):
                if ent == "customer":
                    entity_hint = "Dung: SELECT DISTINCT organization_id, organization_name ... hoac GROUP BY organization_id, organization_name"
                elif ent == "product":
                    entity_hint = "Dung: SELECT DISTINCT part_id, part_number, part_description ... hoac GROUP BY part_id"
                elif ent == "brand":
                    entity_hint = "Dung: SELECT DISTINCT brand_id, brand_name ... hoac GROUP BY brand_id"
                elif ent == "salesperson":
                    entity_hint = "Dung: SELECT DISTINCT SO_Sale_ID, SO_Sale_Name ... hoac GROUP BY SO_Sale_ID"
                elif ent == "category":
                    entity_hint = "Dung: SELECT DISTINCT leaf_category_name ... hoac GROUP BY leaf_category_name"
                break

        return (
            f"\n=== LOI: DANH SACH ENTITY THIEU DISTINCT/GROUP BY ===\n"
            f"Cau hoi: \"{question}\"\n"
            f"Loi: {error_message}\n"
            f"\nSQL hien tai dang tra toan bo dong ban hang (khach hang bi lap nhieu lan theo nhieu don).\n"
            f"Hay sua thanh danh sach entity DUY NHAT:\n"
            f"  {entity_hint}\n"
            f"Khong them SUM, COUNT, ORDER BY cho cau hoi danh sach.\n"
            f"Chi tra SQL da sua, khong giai thich.\n"
        )

    # ── Status breakdown ──────────────────────────────────────────────────
    if "line_status" in err_lower or "theo trang thai" in err_lower:
        return (
            f"\n=== LOI: THONG KE THEO TRANG THAI ===\n"
            f"Cau hoi: \"{question}\"\n"
            f"Loi: {error_message}\n"
            f"\nDung GROUP BY trang_thai, KHONG WHERE trang_thai = gia tri. "
            f"Chi SQL, khong giai thich.\n"
        )

    # ── Ranking errors ───────────────────────────────────────────────────────
    if any(_re.search(p, flat) for p in [r"khach hang nao", r"san pham nao", r"ai nao"]):
        return (
            f"\n=== LOI: RANKING ===\n"
            f"Cau hoi: \"{question}\"\n"
            f"Loi: {error_message}\n"
            f"\nTra SQL voi LIMIT + GROUP BY entity + ORDER BY DESC, "
            f"chi SQL, khong giai thich.\n"
        )

    # ── CTE / outer-scope column errors ──────────────────────────────────
    if "cte" in err_lower or "no such column" in err_lower or "does not expose" in err_lower:
        return (
            f"\n=== LOI: COT NGOAI SCOPE / SUBQUERY ===\n"
            f"Cau hoi: \"{question}\"\n"
            f"SQL hien tai: {sql}\n"
            f"Loi: {error_message}\n"
            f"\nNeu query ngoai SELECT tu subquery/CTE thi CHI duoc dung cac cot ma subquery expose ra.\n"
            f"Vi du dung:\n"
            f"  SELECT strftime('%Y-%m', first_date) AS month, SUM(order_total) AS revenue\n"
            f"  FROM (\n"
            f"    SELECT order_id, MIN(order_date) AS first_date, SUM(total) AS order_total\n"
            f"    FROM \"{table_name or '[bang]'}\"\n"
            f"    WHERE line_status = 294\n"
            f"    GROUP BY order_id HAVING SUM(total) > 0\n"
            f"  ) t\n"
            f"  GROUP BY strftime('%Y-%m', first_date)\n"
            f"  ORDER BY month;\n"
            f"\nTUYET DOI KHONG dung SUM(total) o outer query neu outer scope chi co order_total.\n"
            f"Neu outer query dung first_date thi subquery phai expose MIN(order_date) AS first_date.\n"
            f"Chi tra SQL da sua, khong giai thich.\n"
        )

    # ── Resolved filters — LLM missed entity values ───────────────────────────
    if resolved_filters:
        filter_lines = []
        for f in resolved_filters:
            col = f.get("column", "?")
            val = f.get("value", "")
            role = f.get("role", "")
            raw_text = f.get("raw_text", "")
            if role in ("brand",):
                filter_lines.append(
                    f"  AND LOWER({col}) = LOWER('{val}')  -- from resolved value: {raw_text}"
                )
            elif role in ("customer",) and len(str(val)) > 15:
                filter_lines.append(
                    f"  AND LOWER({col}) LIKE LOWER('%{val}%')  -- from resolved value: {raw_text}"
                )
            elif role in ("product",):
                if len(str(val)) > 10:
                    filter_lines.append(
                        f"  AND LOWER({col}) LIKE LOWER('%{val}%')  -- from resolved value: {raw_text}"
                    )
                else:
                    filter_lines.append(
                        f"  AND LOWER({col}) = LOWER('{val}')  -- from resolved value: {raw_text}"
                    )
            else:
                filter_lines.append(
                    f"  AND LOWER({col}) = LOWER('{val}')  -- from resolved value: {raw_text}"
                )

        if filter_lines:
            filter_context = "\n".join(filter_lines)
            return (
                f"\n=== LOI: MISSING RESOLVED FILTER ===\n"
                f"Cau hoi: \"{question}\"\n"
                f"Loi: {error_message}\n"
                f"\nCac filter da duoc xac dinh tu cau hoi (PHAI su dung):\n"
                f"{filter_context}\n"
                f"\nHay them filter vao SQL hien tai. Chi SQL da sua, khong giai thich.\n"
            )

    # ── Generic fallback with schema entity info ──────────────────────────────
    entity_context = ""
    if entities:
        lines = []
        for ename, edefs in entities.items():
            id_c = edefs.get("id_columns", [])
            name_c = edefs.get("name_columns", [])
            if id_c or name_c:
                lines.append(f"  {ename} (id): {id_c}")
                lines.append(f"  {ename} (ten): {name_c}")
        if lines:
            entity_context = "\n\nCot theo schema:\n" + "\n".join(lines)

    return (
        f"\n=== LOI SEMANTIC ===\n"
        f"Cau hoi: \"{question}\"\n"
        f"Role: {role}\n"
        f"SQL cu: {sql}\n"
        f"Loi: {error_message}\n"
        f"{entity_context}\n"
        f"\nSua SQL dung cot theo semantic roles. Chi SQL, khong giai thich.\n"
    )


# ── Heuristic: auto-add line_status = 294 when brand/product filter present ──────
_ENTITY_FILTER_PATTERNS = [
    re.compile(r"brand_name_norm\s+LIKE", re.IGNORECASE),
    re.compile(r"brand_name_compact\s+LIKE", re.IGNORECASE),
    re.compile(r"part_description_norm\s+LIKE", re.IGNORECASE),
    re.compile(r"part_description_compact\s+LIKE", re.IGNORECASE),
    re.compile(r"part_number_norm\s+LIKE", re.IGNORECASE),
    re.compile(r"part_number_compact\s+LIKE", re.IGNORECASE),
    re.compile(r"leaf_category_name_norm\s+LIKE", re.IGNORECASE),
    re.compile(r"level1_category_name_norm\s+LIKE", re.IGNORECASE),
    re.compile(r"organization_name_norm\s+LIKE", re.IGNORECASE),
    re.compile(r"SO_Sale_Name_norm\s+LIKE", re.IGNORECASE),
]
_LINE_STATUS_PATTERN = re.compile(r"line_status\s*=\s*294", re.IGNORECASE)


def ensure_line_status_filter(sql: str) -> str:
    """Auto-add line_status = 294 if entity filter present but status missing.

    Simple strategy: find the first entity filter LIKE in the SQL, and insert
    'line_status = 294 AND ' right before it. This works for both CTEs
    (inner query WHERE) and simple queries.
    """
    has_entity_filter = any(p.search(sql) for p in _ENTITY_FILTER_PATTERNS)
    has_status_filter = bool(_LINE_STATUS_PATTERN.search(sql))

    if not has_entity_filter or has_status_filter:
        return sql

    # Find position of first entity filter pattern
    first_pos = None
    for p in _ENTITY_FILTER_PATTERNS:
        m = p.search(sql)
        if m:
            if first_pos is None or m.start() < first_pos:
                first_pos = m.start()

    if first_pos is None:
        return sql

    # Insert "line_status = 294 AND " right before the entity filter
    return sql[:first_pos] + "line_status = 294 AND " + sql[first_pos:]
