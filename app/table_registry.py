"""Table registry - manage all registered tables in the system."""

import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
ANALYSIS_DIR = BASE_DIR / "analysis"
DATA_DIR = BASE_DIR / "data"
MEMORY_DIR = BASE_DIR / "memory"
RELATIONSHIPS_FILE = ANALYSIS_DIR / "relationships.json"


def _sanitize_table_name(name: str) -> str:
    """Convert a table name to a safe folder name.
    
    - Replace spaces, dashes, dots with underscores
    - Remove special characters
    - Lowercase everything
    """
    sanitized = name.strip().lower()
    sanitized = re.sub(r"[\s\-./\\]+", "_", sanitized)
    sanitized = re.sub(r"[^\w_]", "", sanitized)
    sanitized = sanitized.strip("_")
    if not sanitized:
        sanitized = "unnamed_table"
    return sanitized


def _get_table_dir(table_name: str) -> Path:
    """Get the analysis directory for a table."""
    safe_name = _sanitize_table_name(table_name)
    return ANALYSIS_DIR / safe_name


def get_all_tables() -> list[dict[str, Any]]:
    """Return list of all registered tables with their metadata."""
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    
    tables = []
    for table_dir in ANALYSIS_DIR.iterdir():
        if table_dir.is_dir() and table_dir.name != ".gitkeep":
            schema_file = table_dir / "schema.json"
            if schema_file.exists():
                try:
                    with open(schema_file, "r", encoding="utf-8") as f:
                        schema = json.load(f)
                    tables.append({
                        "table_name": schema.get("table_name"),
                        "display_name": schema.get("display_name"),
                        "filename": schema.get("filename"),
                        "num_rows": schema.get("num_rows"),
                        "num_cols": schema.get("num_cols"),
                        "folder": table_dir.name,
                    })
                except (json.JSONDecodeError, IOError) as e:
                    logger.warning(f"Failed to read schema for {table_dir.name}: {e}")
    return tables


def get_table_analysis_dir(table_name: str) -> Path:
    """Get the analysis directory for a table, creating if needed."""
    table_dir = _get_table_dir(table_name)
    table_dir.mkdir(parents=True, exist_ok=True)
    return table_dir


def get_table_schema(table_name: str) -> dict | None:
    """Load schema for a specific table.

    Also runs auto-migration to add business_rules, field_catalog, value_knowledge
    if they are missing from old schemas.
    """
    table_dir = _get_table_dir(table_name)
    schema_file = table_dir / "schema.json"

    if not schema_file.exists():
        return None

    try:
        with open(schema_file, "r", encoding="utf-8") as f:
            schema = json.load(f)

        schema = _migrate_business_rules(schema, table_name)
        return schema
    except (json.JSONDecodeError, IOError) as e:
        logger.warning(f"Failed to load schema for {table_name}: {e}")
        return None


def _migrate_business_rules(schema: dict, table_name: str) -> dict:
    """Auto-add business_rules, field_catalog, value_knowledge from semantic_roles if missing.

    Uses the new table-agnostic infer_business_rules() instead of hardcoding
    line_status = 294. Runs as a one-time migration when schema is loaded.
    """
    from app.business_rules_infer import infer_business_rules
    from app.excel_analyzer import _build_field_catalog, _build_value_knowledge

    changed = False

    if not schema.get("business_rules"):
        business_rules = infer_business_rules(schema)
        if business_rules:
            schema["business_rules"] = business_rules
            changed = True

    if not schema.get("field_catalog"):
        field_catalog = _build_field_catalog(schema)
        if field_catalog:
            schema["field_catalog"] = field_catalog
            changed = True

    if not schema.get("value_knowledge"):
        value_knowledge = _build_value_knowledge(schema)
        if value_knowledge:
            schema["value_knowledge"] = value_knowledge
            changed = True

    if changed:
        table_dir = _get_table_dir(table_name)
        schema_file = table_dir / "schema.json"
        with open(schema_file, "w", encoding="utf-8") as f:
            json.dump(schema, f, ensure_ascii=False, indent=2)
        logger.info(f"[migration] Added missing schema fields to '{table_name}'")

    return schema


def save_table_schema(table_name: str, schema: dict) -> Path:
    """Save schema for a table to its analysis folder."""
    table_dir = get_table_analysis_dir(table_name)
    schema_file = table_dir / "schema.json"
    
    schema["table_name"] = table_name
    schema["display_name"] = table_name.replace("_", " ").title()
    
    with open(schema_file, "w", encoding="utf-8") as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Saved schema for table '{table_name}' at {schema_file}")
    return schema_file


def save_table_summary(table_name: str, summary: str) -> Path:
    """Save LLM-generated summary for a table."""
    table_dir = get_table_analysis_dir(table_name)
    summary_file = table_dir / "summary.md"
    
    with open(summary_file, "w", encoding="utf-8") as f:
        f.write(summary)
    
    logger.info(f"Saved summary for table '{table_name}'")
    return summary_file


def save_table_sample_rows(table_name: str, sample_rows: list[dict]) -> Path:
    """Save sample rows for a table."""
    table_dir = get_table_analysis_dir(table_name)
    sample_file = table_dir / "sample_rows.json"
    
    with open(sample_file, "w", encoding="utf-8") as f:
        json.dump(sample_rows, f, ensure_ascii=False, indent=2)
    
    return sample_file


def save_suggested_queries(table_name: str, queries: list[dict]) -> Path:
    """Save suggested queries for a table."""
    table_dir = get_table_analysis_dir(table_name)
    queries_file = table_dir / "suggested_queries.json"
    
    with open(queries_file, "w", encoding="utf-8") as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)
    
    return queries_file


def table_exists(table_name: str) -> bool:
    """Check if a table has been analyzed and registered."""
    table_dir = _get_table_dir(table_name)
    schema_file = table_dir / "schema.json"
    return schema_file.exists()


def delete_table(table_name: str) -> bool:
    """Delete a table's analysis folder, all its relationships, and query templates."""
    from app.relationship_store import remove_all_relationships_for_table
    table_dir = _get_table_dir(table_name)

    if table_dir.exists() and table_dir.is_dir():
        shutil.rmtree(table_dir)
        logger.info(f"Deleted table analysis: {table_name}")

    remove_all_relationships_for_table(table_name)

    from app.query_memory import QUERY_TEMPLATES_PATH, load_templates, save_templates
    if QUERY_TEMPLATES_PATH.exists():
        templates = load_templates()
        new_templates = [t for t in templates if t.get("table_name") != table_name]
        if len(new_templates) < len(templates):
            save_templates(new_templates)
            logger.info(f"Removed {len(templates) - len(new_templates)} templates for deleted table '{table_name}'")

    return True


def get_valid_columns(table_name: str) -> list[str]:
    """Get list of valid column names for a table."""
    schema = get_table_schema(table_name)
    if not schema or "columns" not in schema:
        return []
    return [col["name"] for col in schema["columns"]]


def get_all_columns() -> dict[str, list[str]]:
    """Get columns for all registered tables."""
    all_cols = {}
    for table_info in get_all_tables():
        tname = table_info.get("table_name")
        if tname:
            all_cols[tname] = get_valid_columns(tname)
    return all_cols


def get_table_summary(table_name: str) -> str | None:
    """Get LLM-generated summary for a table."""
    table_dir = _get_table_dir(table_name)
    summary_file = table_dir / "summary.md"
    
    if not summary_file.exists():
        return None
    
    try:
        with open(summary_file, "r", encoding="utf-8") as f:
            return f.read()
    except IOError:
        return None


def get_table_info(table_name: str) -> dict[str, Any] | None:
    """Get complete information about a table."""
    schema = get_table_schema(table_name)
    if not schema:
        return None
    
    summary = get_table_summary(table_name)
    
    return {
        "schema": schema,
        "summary": summary,
        "table_name": table_name,
        "folder": _get_table_dir(table_name).name,
    }
