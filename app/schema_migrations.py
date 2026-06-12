"""Schema migrations — ensures schemas have required business rules.

Run on app startup to auto-migrate schemas that are missing critical rules.
"""
import logging
from app.table_registry import get_all_tables, get_table_schema

logger = logging.getLogger(__name__)


def ensure_business_rules(table_name: str) -> bool:
    """Ensure a table's schema has required business rules.

    - Adds completed_order_status rule if missing.
    - Adds exclude_zero_value_orders field if existing rule lacks it.

    Returns True if schema was migrated, False otherwise.
    """
    from app.table_registry import save_table_schema

    schema = get_table_schema(table_name)
    if not schema:
        return False

    if "business_rules" not in schema:
        schema["business_rules"] = {}

    rule = schema["business_rules"].setdefault("completed_order_status", {})
    rule["status_column"] = "line_status"
    rule["completed_values"] = [294]
    rule.setdefault("description", (
        "Only line_status = 294 means completed order line. "
        "Business metrics must filter completed lines only."
    ))

    schema_dirty = False
    if not rule.get("exclude_zero_value_orders"):
        rule["exclude_zero_value_orders"] = True
        rule["zero_value_description"] = (
            "Some completed orders (line_status = 294) have total = 0. "
            "These are free/gift/processing orders and must be EXCLUDED from: "
            "order count, completed order count, revenue, top customers by order count, "
            "statistics of completed orders. "
            "Exclude by: GROUP BY order_id HAVING SUM(total) > 0. "
            "Include zero-value orders ONLY when user explicitly asks about them "
            "(0d orders, free orders, gift orders, processing orders)."
        )
        schema_dirty = True

    try:
        if schema_dirty:
            save_table_schema(table_name, schema)
            logger.info(f"Migrated schema '{table_name}': added exclude_zero_value_orders rule")
            return True
        return False
    except Exception as e:
        logger.warning(f"Failed to save migrated schema '{table_name}': {e}")
        return False


def migrate_all() -> dict:
    """Run all schema migrations on all registered tables.

    Returns a dict with migration results.
    """
    results = {"migrated": [], "skipped": [], "errors": []}
    tables = get_all_tables()

    for table_info in tables:
        tname = table_info.get("table_name")
        if not tname:
            continue
        try:
            migrated = ensure_business_rules(tname)
            if migrated:
                results["migrated"].append(tname)
            else:
                results["skipped"].append(tname)
        except Exception as e:
            logger.warning(f"Migration error for '{tname}': {e}")
            results["errors"].append(tname)

    if results["migrated"]:
        logger.info(f"Schema migrations complete: {results['migrated']} migrated, "
                   f"{len(results['skipped'])} skipped")
    return results
