"""Clean model output - remove markdown, extra text, etc."""

import re


def clean_model_output(text: str) -> str:
    """Clean Gemini output to extract pure SQL or ERROR.

    Args:
        text: Raw output from Gemini model.

    Returns:
        Cleaned SQL or ERROR string.
    """
    if not text:
        return "ERROR: CANNOT_GENERATE_SQL"

    original = text
    text = text.strip()

    if text.startswith("ERROR:"):
        return text

    code_block_pattern = re.compile(r"```sql\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
    match = code_block_pattern.search(text)
    if match:
        return match.group(1).strip()

    code_block_pattern2 = re.compile(r"```\s*(.*?)\s*```", re.DOTALL)
    match2 = code_block_pattern2.search(text)
    if match2:
        candidate = match2.group(1).strip()
        if candidate.upper().startswith("SELECT") or candidate.upper().startswith("WITH"):
            return candidate

    lines = text.split("\n")
    sql_lines = []
    in_sql = False

    for line in lines:
        stripped = line.strip()
        if stripped.upper().startswith("SELECT") or stripped.upper().startswith("WITH"):
            in_sql = True
        if in_sql:
            sql_lines.append(line)

    if sql_lines:
        sql = "\n".join(sql_lines).strip()
        if sql.upper().startswith("SELECT") or sql.upper().startswith("WITH"):
            return sql

    if original.upper().startswith("SELECT") or original.upper().startswith("WITH"):
        return original.strip()

    return text.strip()
