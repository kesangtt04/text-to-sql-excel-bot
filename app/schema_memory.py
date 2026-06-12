"""Schema memory management - backward compatibility wrapper.

This module provides backward compatibility for single-table operations
while delegating to the new multi-table table_registry.
"""

import json
import logging
from pathlib import Path

from app.table_registry import (
    delete_table,
    get_all_tables,
    get_table_schema,
    get_table_summary,
    save_table_schema,
    save_table_summary,
    table_exists,
)

logger = logging.getLogger(__name__)

MEMORY_DIR = Path(__file__).parent.parent / "memory"
SCHEMA_PROFILE_PATH = MEMORY_DIR / "schema_profile.json"
SCHEMA_DESCRIPTION_PATH = MEMORY_DIR / "schema_description.md"

_LEGACY_TABLE_NAME = "sales_order_lines"


def schema_profile_exists() -> bool:
    """Check if old single-table schema profile exists, or any table exists in new system."""
    if SCHEMA_PROFILE_PATH.exists() and SCHEMA_PROFILE_PATH.stat().st_size > 0:
        return True
    return len(get_all_tables()) > 0


def schema_description_exists() -> bool:
    """Check if old single-table schema description exists, or any table has summary."""
    if SCHEMA_DESCRIPTION_PATH.exists() and SCHEMA_DESCRIPTION_PATH.stat().st_size > 0:
        return True
    for table_info in get_all_tables():
        tname = table_info.get("table_name")
        if tname and get_table_summary(tname):
            return True
    return False


def load_schema_profile() -> dict | None:
    """Load schema profile (tries new system first, falls back to legacy)."""
    new_tables = get_all_tables()
    if new_tables:
        primary = new_tables[0]
        tname = primary.get("table_name")
        if tname:
            schema = get_table_schema(tname)
            if schema:
                return schema

    if SCHEMA_PROFILE_PATH.exists() and SCHEMA_PROFILE_PATH.stat().st_size > 0:
        try:
            with open(SCHEMA_PROFILE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to load legacy schema profile: {e}")
            return None
    return None


def save_schema_profile(profile: dict) -> None:
    """Save schema profile (saves to new system + legacy for backward compat)."""
    table_name = profile.get("table_name", _LEGACY_TABLE_NAME)

    save_table_schema(table_name, profile)

    SCHEMA_PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SCHEMA_PROFILE_PATH, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)


def load_schema_description() -> str | None:
    """Load schema description (tries new system first, falls back to legacy)."""
    for table_info in get_all_tables():
        tname = table_info.get("table_name")
        if tname:
            summary = get_table_summary(tname)
            if summary:
                return summary

    if SCHEMA_DESCRIPTION_PATH.exists() and SCHEMA_DESCRIPTION_PATH.stat().st_size > 0:
        try:
            with open(SCHEMA_DESCRIPTION_PATH, "r", encoding="utf-8") as f:
                return f.read()
        except IOError as e:
            logger.warning(f"Failed to load legacy schema description: {e}")
            return None
    return None


def save_schema_description(description: str, table_name: str | None = None) -> None:
    """Save schema description to new system and legacy for backward compat."""
    target_table = table_name or _LEGACY_TABLE_NAME

    save_table_summary(target_table, description)

    SCHEMA_DESCRIPTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SCHEMA_DESCRIPTION_PATH, "w", encoding="utf-8") as f:
        f.write(description)


def reset_schema_memory(table_name: str | None = None) -> None:
    """Reset schema memory for a specific table or all tables."""
    if table_name:
        delete_table(table_name)
        logger.info(f"Reset schema memory for table: {table_name}")
    else:
        for table_info in get_all_tables():
            tname = table_info.get("table_name")
            if tname:
                delete_table(tname)

        if SCHEMA_PROFILE_PATH.exists():
            SCHEMA_PROFILE_PATH.unlink()
        if SCHEMA_DESCRIPTION_PATH.exists():
            SCHEMA_DESCRIPTION_PATH.unlink()
        logger.info("Reset all schema memory (legacy + new system)")


def get_valid_columns(table_name: str | None = None) -> list[str]:
    """Get list of valid column names for a table."""
    target = table_name or _LEGACY_TABLE_NAME
    from app.table_registry import get_valid_columns as _get_valid_columns
    return _get_valid_columns(target)


def get_table_name() -> str | None:
    """Get the primary table name (backward compat - returns first registered table)."""
    tables = get_all_tables()
    if tables:
        return tables[0].get("table_name")

    profile = load_schema_profile()
    if profile:
        return profile.get("table_name")

    return None


def is_table_in_system(table_name: str) -> bool:
    """Check if a table is registered in the system."""
    return table_exists(table_name)


def get_system_table_count() -> int:
    """Get the number of tables in the system."""
    return len(get_all_tables())
