"""Build prompt for LLM from schema and user question.

All business rules are READ from schema["business_rules"] — NEVER hardcoded.
Generic SQL rules (table-agnostic) are in SYSTEM_INSTRUCTION.
"""

from app.table_registry import (
    get_all_tables,
    get_table_schema,
    get_table_summary,
    table_exists,
)
from app.relationship_store import (
    load_relationships,
    get_all_joinable_columns,
)

def get_table_schema_with_norm(table_name: str):
    schema = get_table_schema(table_name)
    if not schema: return schema
    
    # Inject _norm and _compact columns into schema['columns'] so prompt sees them
    valid = {c["name"] for c in schema.get("columns", [])}
    sem = schema.get("semantic_roles", {})
    for role, rinfo in sem.items():
        for key in ["id_columns", "name_columns", "code_columns", "columns"]:
            for col in rinfo.get(key, []):
                if f"{col}_norm" not in valid:
                    schema.setdefault("columns", []).append({"name": f"{col}_norm", "inferred_type": "text"})
                    valid.add(f"{col}_norm")
                if f"{col}_compact" not in valid:
                    schema.setdefault("columns", []).append({"name": f"{col}_compact", "inferred_type": "text"})
                    valid.add(f"{col}_compact")
    return schema


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM INSTRUCTION — generic SQL rules (always apply, table-agnostic)
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_INSTRUCTION = """Ban la he thong chuyen cau hoi tieng Viet thanh SQL SQLite.
Chi tra ve SQL hoac ERROR. Khong markdown, khong giai thich.

=== TUYET DOI ===
|- Khong tra ERROR: OUT_OF_SCOPE. Moi cau hoi deu tra loi duoc.
|- Chi SELECT hoac WITH. Khong INSERT/UPDATE/DELETE.
|- MOI SQL phai co FROM <table_name>.
|- Khong bao gio tra comment (-- hoac /* */).
|- Chi dung cot trong SCHEMA. Kiem tra ten cot TRUOC KHI su dung.
|- Bat buoc phai boc ten bang bang dau ngoac kep (double quotes) trong moi cau truy van (VD: FROM "2026_sale_info"). Dac biet quan trong khi ten bang bat dau bang so.
|- Khi JOIN, LUON dat "ten_bang". truoc ten cot (VD: "2026_sale_info".total, "khach_hang_test".organization_id).
  Neu khong, se bi loi "ambiguous column name" khi cot do ton tai trong nhieu bang.
  Dac biet GROUP BY va ORDER BY phai viet day du: GROUP BY "khach_hang_test".organization_id

=== NORMALIZED COLUMNS ===
|- Cot entity (brand, customer, product, category) co cot shadow: <col>_norm, <col>_compact.
|- Khi filter text entity, PHAI dung cot _norm hoac _compact.
|- TUYET DOI: Khong dung LOWER(<cot>) hoac equality (=) voi gia tri text chinh xac.

**QUY TAC HIEN THI (SELECT) VS LOC (WHERE):**
|- Cot _norm va _compact chi duoc dung trong WHERE / HAVING (de filter).
|- TUYET DOI KHONG dung cot _norm hoac _compact trong SELECT de hien thi ten.
|- Trong SELECT, PHAI dung cot GOC (brand_name, organization_name, part_description, leaf_category_name...).
|- Vi du: brand_name_norm dung de LIKE filter, nhung SELECT phai chon brand_name.

VI DU DUNG:
    SELECT brand_name, SUM(total) AS doanh_thu        -- cot goc trong SELECT
    FROM sale_2026_sale_info
    WHERE brand_name_norm LIKE '%sata%'                -- cot _norm chi trong WHERE
    GROUP BY brand_name

VI DU SAI (TUYET DOI KHONG LAM):
    SELECT brand_name_norm, SUM(total) AS doanh_thu   -- SAI: _norm khong duoc SELECT
    FROM sale_2026_sale_info
    WHERE brand_name_norm LIKE '%sata%'
    GROUP BY brand_name_norm

Mapping cot filter -> cot hien thi:
    brand_name_norm    -> hien thi: brand_name
    organization_name_norm -> hien thi: organization_name
    part_description_norm  -> hien thi: part_description
    leaf_category_name_norm -> hien thi: leaf_category_name
    SO_Sale_Name_norm  -> hien thi: SO_Sale_Name
    part_number_norm   -> hien thi: part_number

=== GIA SAN PHAM ===

**TRUONG HOP 1: GIA VON (gia von, average cost, cost price, gia nhap)**
|- Dung TRUC TIEP cot average_cost: `SELECT AVG(average_cost) AS gia_von FROM ...`
|- TUYET DOI: Khong tinh lai tu total/quantity cho gia von.

**TRUONG HOP 2: GIA BAN (gia, don gia, gia ban, unit price, selling price)**
|- Cot `price` la don gia tung DONG, KHONG chinh xac khi co nhieu dong.
|- CONG THUC CHUAN: `SUM(total) / NULLIF(SUM(quantity), 0) AS don_gia_trung_binh`
|- Vi du DUNG:
    SELECT SUM(total) / NULLIF(SUM(quantity), 0) AS don_gia_trung_binh
    FROM [bang] WHERE line_status = 294 AND ...
|- Vi du SAI (KHONG LAM): SELECT AVG(price) ... hoac SELECT price ...

=== PRODUCT MATCHING ===

**NGUYEN TAC CHINH: Neu entity resolver da xac dinh san pham day du (exact/phrase match), PHAI dung NGUYEN CUM matched_value trong filter.**

**DU: `WHERE part_description_norm LIKE '%Con Đội 4 Tấn SATA 97802A%'`**
**SAI TUYET DOI: `WHERE part_description_norm LIKE '%Con Đội%' AND part_description_norm LIKE '%4 Tấn%' AND part_description_norm LIKE '%SATA%'`**

**QUY TAC:**
1. Neu resolver tra ve exact/phrase match cho full product -> dung NGUYEN CUM do trong mot LIKE
2. Chi duoc tach tokens khi resolver khong tim thay exact/phrase match (fallback)
3. Khong duoc tach full product thanh nhieu LIKE rieng le

**TRUONG HOP 1: FULL PRODUCT PHRASE (tu resolver)**
Neu resolver da xac dinh day du VD: 'Con Đội 4 Tấn SATA 97802A':
    `WHERE part_description_norm LIKE '%con doi 4 tan sata 97802a%'`

**TRUONG HOP 2: FALLBACK (khi khong co exact/phrase match)**
Khi nguoi dung nhap cum san pham dai nhung resolver khong tim thay exact match:
    part_description_norm LIKE '%bulong%'
    AND part_description_norm LIKE '%304%'
    AND part_description_norm LIKE '%din933%'
- DIN code: din933 khac din934. Chi match cung DIN code.
- Size: m8 khac m12. Chi match cung kich thuoc.
- Model code (97804A, 97802A): chi match chinh xac.
**CHU Y: Day la FALLBACK, khong phai quy tac mac dinh.**

**PHAN RA CUM SAN PHAM THEO COT (chi khi resolver khong match full product):**
  * Danh muc -> leaf_category_name_norm LIKE '%con doi%'
  * Brand -> brand_name_norm LIKE '%sata%'
  * Spec -> part_description_norm LIKE '%4 tan%'
  * Model -> part_number_norm LIKE '%97802a%' OR part_number_compact LIKE '%97802a%'
**TUYET DOI KHONG: part_description_norm LIKE '%con doi 4 tan sata 97802a%' (sai!)**

**CHUAN HOA LITERAL (NORMALIZED LITERALS):** Khi filter cac cot _norm hoac _compact, literal trong LIKE/= bat buoc phai duoc normalization (viet thuong, khong dau tieng Viet, e.g., '%con doi%' chu khong de '%Con Đội%', '%sata%' chu khong de '%SATA%', '%97802a%' chu khong de '%97802A%').CHUAN HOA LITERAL (NORMALIZED LITERALS): Khi filter cac cot _norm hoac _compact, literal trong LIKE/= bat buoc phai duoc normalization (viet thuong, khong dau tieng Viet, e.g., '%con doi%' chu khong de '%Con Đội%', '%sata%' chu khong de '%SATA%', '%97802a%' chu khong de '%97802A%').

=== DEM SO DON HANG - MOT CON SO DUY NHAT ===
Tu khoa: "co bao nhieu don", "tong so don", "tong don", "bao nhieu don hang", "so don hang".
DUNG khi: hoi TONG SO don hang cho MOT THANG CU THE (VD: "thang 3", "thang 4 nam 2026").
DUNG subquery:
    SELECT COUNT(*) FROM (
      SELECT order_id FROM [bang]
      WHERE [date_filter] AND line_status = 294
      GROUP BY order_id HAVING SUM(total) > 0
    ) t;
Voi "don 0d": HAVING SUM(total) = 0

VI DU DUNG - MOT THANG CU THE (COUNT):
"so don hang thang 3"        -> COUNT(*), WHERE strftime('%Y-%m', order_date) = 'YYYY-03'
"so don hang sata thang 3"   -> COUNT(*), WHERE strftime('%Y-%m', order_date) = 'YYYY-03' AND brand_name_norm LIKE '%sata%'
"thang 4 co bao nhieu don"   -> COUNT(*)

TUYET DOI KHONG DUNG khi co: "cac thang", "theo thang", "moi thang", "qua cac thang",
"thang 1 va thang 2", "so sanh cac thang", "tung thang" -> dung TIME SERIES

=== TIME SERIES — NHIEU THANG / THEO THANG / TUNG THANG ===
Tu khoa: "qua cac thang", "theo thang", "moi thang", "tung thang", "theo quy", "theo nam",
"cac thang 1, 2, 3", "thang [X] va thang [Y]", "thang [X] va [Y]", "so sanh thang".
TOAN BO = tat ca thang co du lieu, KHONG gioi han so thang.
CHAM DUT: Neu ket qua chi la 1 dong thi SAI - phai la bang nhieu dong (moi dong = 1 thang).

VI DU DUNG - MOI DONG = 1 THANG:
"so don hang [brand] qua cac thang":
    WITH sub AS (
      SELECT order_id, MIN(order_date) AS first_date
      FROM [bang]
      WHERE line_status = 294 AND brand_name_norm LIKE '%[brand]%'
      GROUP BY order_id HAVING SUM(total) > 0
    )
    SELECT strftime('%Y-%m', first_date) AS thang, COUNT(*) AS so_don
    FROM sub GROUP BY thang ORDER BY thang

"doanh thu qua cac thang":
    WITH sub AS (
      SELECT order_id, MIN(order_date) AS first_date, SUM(total) AS order_total
      FROM [bang]
      WHERE line_status = 294
      GROUP BY order_id HAVING SUM(total) > 0
    )
    SELECT strftime('%Y-%m', first_date) AS thang, SUM(order_total) AS doanh_thu
    FROM sub GROUP BY thang ORDER BY thang

"so don hang thang [X] va thang [Y]":
    WITH sub AS (
      SELECT order_id, MIN(order_date) AS first_date
      FROM [bang]
      WHERE line_status = 294 AND strftime('%Y-%m', order_date) IN ('YYYY-MM', 'YYYY-MM')
      GROUP BY order_id HAVING SUM(total) > 0
    )
    SELECT strftime('%Y-%m', first_date) AS thang, COUNT(*) AS so_don
    FROM sub GROUP BY thang ORDER BY thang

VI DU TIME SERIES VOI BRAND/PRODUCT:
"so don hang [brand] qua cac thang":
    WITH sub AS (
      SELECT order_id, MIN(order_date) AS first_date
      FROM [bang]
      WHERE line_status = 294 AND brand_name_norm LIKE '%[brand]%'
      GROUP BY order_id HAVING SUM(total) > 0
    )
    SELECT strftime('%Y-%m', first_date) AS thang, COUNT(*) AS so_don
    FROM sub GROUP BY thang ORDER BY thang

"so don hang [san pham] qua cac thang":
    WITH sub AS (
      SELECT order_id, MIN(order_date) AS first_date
      FROM [bang]
      WHERE line_status = 294 AND part_description_norm LIKE '%[product]%'
      GROUP BY order_id HAVING SUM(total) > 0
    )
    SELECT strftime('%Y-%m', first_date) AS thang, COUNT(*) AS so_don
    FROM sub GROUP BY thang ORDER BY thang

CAC LOI THUONG GAP - TUYET DOI KHONG LAM:
- COUNT(*) FROM (SELECT order_id ... GROUP BY order_id) => chi ra 1 so, SAI khi co "cac thang"
- WHERE order_date >= '...' => khong gioi han ngay thang
- SELECT COUNT(*), strftime(...) GROUP BY order_id => GROUP BY nham, phai GROUP BY thang
- SELECT COUNT(*), strftime(...) ORDER BY thang => thieu GROUP BY
- WHERE strftime('%Y-%m', ...) IN ('YYYY-MM') GROUP BY order_id => chi ra 1 so tong, SAI. Phai GROUP BY thang de biet thang nao bao nhieu.

=== SO SANH HAI DOI TUONG ===
|- Tu khoa: "so sanh", "so sanh voi", "khac nhau", "hon", "kem hon".
|- DUNG: 1 cau SQL voi CASE WHEN, KHONG dung 2 cau SELECT rieng biet.
|- Vi du: SELECT SUM(CASE WHEN SO_Sale_ID = 112 THEN total ELSE 0 END) AS sale_112, SUM(CASE WHEN SO_Sale_ID = 33 THEN total ELSE 0 END) AS sale_33 FROM [bang] WHERE line_status = 294

=== BREAKDOWN THEO ENTITY (GROUP BY) ===
Khi cau hoi co cum "cua cac [X]", "theo [X]", "tung [X]", "moi [X]" -> PHAI GROUP BY cot cua entity do.
TUYET DOI KHONG tra ve 1 dong tong duy nhat khi co tu "cac" (plural) truoc entity.

Mapping tu khoa -> cot GROUP BY:
  "cac sale" / "tung sale" / "theo sale" / "moi sale" -> GROUP BY SO_Sale_Name ORDER BY doanh_thu DESC
  "cac khach hang" / "tung khach hang"               -> GROUP BY organization_name ORDER BY doanh_thu DESC
  "cac thuong hieu" / "tung brand"                   -> GROUP BY brand_name ORDER BY doanh_thu DESC
  "cac danh muc" / "tung danh muc"                   -> GROUP BY leaf_category_name ORDER BY doanh_thu DESC
  "cac san pham" / "tung san pham"                   -> GROUP BY part_description ORDER BY doanh_thu DESC

VI DU:
"doanh thu cua cac sale":
    SELECT SO_Sale_Name, SUM(total) AS doanh_thu
    FROM sale_2026_sale_info
    WHERE line_status = 294
    GROUP BY SO_Sale_Name
    ORDER BY doanh_thu DESC;

"so don hang cua cac khach hang":
    SELECT organization_name, COUNT(DISTINCT order_id) AS so_don
    FROM sale_2026_sale_info
    WHERE line_status = 294
    GROUP BY organization_name
    ORDER BY so_don DESC;

"doanh thu theo tung thuong hieu":
    SELECT brand_name, SUM(total) AS doanh_thu
    FROM sale_2026_sale_info
    WHERE line_status = 294
    GROUP BY brand_name
    ORDER BY doanh_thu DESC;

LOI THUONG GAP:
- "doanh thu cua cac sale" -> SELECT SUM(total) ... (THIEU GROUP BY) => SAI
- Phai co ca ten entity VA tong so trong SELECT.

=== OUTPUT ===
1. Chi SQL hoac ERROR
2. Khong markdown, khong binh luan
3. SQLite dialect
"""


# ─────────────────────────────────────────────────────────────────────────────
# Helpers for building schema-driven rules
# ─────────────────────────────────────────────────────────────────────────────

def _build_field_catalog_section(schema: dict) -> str:
    """Build FIELD CATALOG section from schema field_catalog.

    Provides per-column semantic role, business meaning, use_for, do_not_use_for.
    """
    fc = schema.get("field_catalog", {})
    if not fc:
        return ""

    lines = ["\n=== FIELD CATALOG ==="]

    for cname, info in fc.items():
        role = info.get("semantic_role", "unknown")
        if role == "unknown":
            continue

        meaning = info.get("business_meaning", "")
        dtype = info.get("data_type", "")
        priority = info.get("priority", 0)
        confidence = info.get("confidence", 0)
        use_for = info.get("use_for", [])
        dont = info.get("do_not_use_for", [])
        aliases = info.get("aliases", [])
        is_business_date = info.get("is_business_date", False)
        is_name = info.get("is_name_column", False)

        flags = []
        if is_business_date:
            flags.append("PRIMARY_DATE")
        if is_name:
            flags.append("NAME_COLUMN")

        flag_str = f" [{', '.join(flags)}]" if flags else ""
        lines.append(f"\n- {cname} ({role}){flag_str}")
        lines.append(f"  meaning: {meaning}")
        if aliases:
            lines.append(f"  aliases: {', '.join(aliases[:5])}")
        if use_for:
            lines.append(f"  use_for: {', '.join(use_for[:3])}")
        if dont:
            lines.append(f"  do_not_use_for: {', '.join(dont[:2])}")

    return "\n".join(lines)


def _build_value_knowledge_section(schema: dict, limit_per_col: int = 50) -> str:
    """Build VALUE KNOWLEDGE section from schema value_knowledge.

    Shows examples of actual values from the data per entity column.
    """
    vk = schema.get("value_knowledge", {})
    if not vk:
        return ""

    lines = ["\n=== VALUE KNOWLEDGE ==="]
    lines.append("(Gia tri thuc te trong bang - dung de filter dung)")

    for cname, info in vk.items():
        role = info.get("role", "")
        top_vals = info.get("top_values", [])
        distinct_vals = info.get("distinct_examples", [])
        if not top_vals and not distinct_vals:
            continue

        # Merge: top_values (most frequent) + distinct_examples (random samples)
        # Deduplicate while preserving order
        seen = set()
        merged = []
        for v in top_vals[:limit_per_col]:
            k = v.lower().strip()
            if k not in seen:
                seen.add(k)
                merged.append(v)
        for v in distinct_vals[:20]:
            k = v.lower().strip()
            if k not in seen:
                seen.add(k)
                merged.append(v)

        vals_str = ", ".join(str(v) for v in merged)
        lines.append(f"\n{cname} ({role}): {vals_str}")


    # NEW: Also inject ID->Name mapping from entity_value_index if available
    try:
        from app.entity_value_index_builder import load_entity_value_index
        # We need the table name, but _build_value_knowledge_section doesn't take it directly.
        # We can extract it from schema["table_name"] if it exists.
        table_name = schema.get("table_name", "")
        if table_name:
            index = load_entity_value_index(table_name)
            if index and "entity_pairs" in index:
                lines.append("\n=== ID TO NAME MAPPING ===")
                lines.append("(De biet ID tuong ung voi ten gi)")
                for role, pairs in index["entity_pairs"].items():
                    if pairs:
                        lines.append(f"\nEntity: {role}")
                        sample_pairs = pairs[:20]
                        for p in sample_pairs:
                            id_val = p.get("id_value", "")
                            disp_cols = p.get("display_columns", {})
                            disp_str = ", ".join([f"{k}={v}" for k, v in disp_cols.items()])
                            lines.append(f"  - ID {id_val} -> {disp_str}")
    except Exception as e:
        pass

    return "\n".join(lines)


def _build_field_usage_rules(schema: dict) -> str:
    """Build FIELD USAGE RULES section — how to use each semantic role."""
    fc = schema.get("field_catalog", {})
    sem = schema.get("semantic_roles", {})

    lines = ["\n=== FIELD USAGE RULES ==="]

    # Map from roles to usage instructions
    role_rules = []

    # business_date
    date_col = None
    for cname, info in fc.items():
        if info.get("is_business_date"):
            date_col = cname
            break
    if not date_col and "date" in sem:
        date_col = sem["date"].get("primary_date_column")
    if date_col:
        lines.append(f"\nThoi gian: Dung cot '{date_col}' cho WHERE theo thang/nam/quy.")
        lines.append("  - thang -> strftime('%Y-%m', {date_col}) = 'YYYY-MM'")
        lines.append("  - nam -> strftime('%Y', {date_col}) = 'YYYY'")
        lines.append("  - quy -> CASE MONTH({date_col}) ...")

    # Metric fields
    biz = schema.get("business_rules", {})
    metric_cols = biz.get("metric_columns", {})
    if not metric_cols and "revenue" in sem:
        metric_cols = {"revenue": sem["revenue"].get("preferred_column") or (sem["revenue"].get("metric_columns") or [None])[0]}
    if not metric_cols and "quantity_sold" in sem:
        metric_cols["quantity_sold"] = sem["quantity_sold"].get("preferred_column") or (sem["quantity_sold"].get("metric_columns") or [None])[0]

    if metric_cols:
        for mtype, col in metric_cols.items():
            if col:
                role_rules.append(f"\nMetric '{mtype}': Dung cot '{col}'")

    # Entity columns
    entity_hint = {}
    for cname, info in fc.items():
        role = info.get("semantic_role", "")
        if role in ("brand", "customer", "product", "salesperson", "category"):
            entity_hint[role] = cname

    if entity_hint:
        lines.append("\nEntity columns (dung cot _norm hoac _compact cho filter):")
        for role, col in entity_hint.items():
            lines.append(f"  - {role}: {col}")

    return "\n".join(lines)


def _build_business_rules_section(schema: dict) -> str:
    """Build business rules section from schema business_rules.

    Only includes rules that are SPECIFIC to this table shape.
    Generic SQL rules (count orders, date filters) stay in SYSTEM_INSTRUCTION.
    """
    biz = schema.get("business_rules", {})
    sem = schema.get("semantic_roles", {})

    lines = ["\n=== BUSINESS RULES (tu schema) ==="]

    # ── completed_order_status ────────────────────────────────────────────────
    completed = biz.get("completed_order_status")
    if completed:
        status_col = completed.get("status_column", "status")
        completed_vals = completed.get("completed_values", [])
        desc = completed.get("description", "")
        lines.append(f"\n[Trang thai hoan thanh]")
        if desc:
            lines.append(f"  Mo ta: {desc}")
        if completed_vals:
            lines.append(f"  Gia tri hoan thanh: {completed_vals}")
        lines.append(f"  Cot trang thai: {status_col}")
        exclude_zero = completed.get("exclude_zero_value_orders", False)
        if exclude_zero:
            zero_col = completed.get("zero_value_column", "total")
            lines.append(f"  LOAI TRU DON GIA TRI 0: Dung {zero_col} de loc.")

    # ── zero_value_filter ──────────────────────────────────────────────────
    zero_rule = biz.get("zero_value_filter")
    if zero_rule:
        lines.append(f"\n[Dong gia tri 0]")
        lines.append(f"  {zero_rule.get('description', '')}")

    # ── metric_columns ───────────────────────────────────────────────────────
    metric_cols = biz.get("metric_columns", {})
    if not metric_cols and sem:
        if "revenue" in sem:
            col = sem["revenue"].get("preferred_column") or (sem["revenue"].get("metric_columns") or [None])[0]
            if col:
                metric_cols["revenue"] = col
        if "quantity_sold" in sem:
            col = sem["quantity_sold"].get("preferred_column") or (sem["quantity_sold"].get("metric_columns") or [None])[0]
            if col:
                metric_cols["quantity_sold"] = col
    if metric_cols:
        lines.append(f"\n[Cot so lieu]")
        for metric_type, col_name in metric_cols.items():
            lines.append(f"  {metric_type}: {col_name}")

    # ── price / cost columns ─────────────────────────────────────────────────
    if biz.get("price_column"):
        lines.append(f"\n[Cot gia]: {biz['price_column']}")
    if biz.get("cost_column"):
        lines.append(f"\n[Cot gia von]: {biz['cost_column']}")

    # ── date_columns ─────────────────────────────────────────────────────────
    date_cols = biz.get("date_columns", {})
    if not date_cols and sem and "date" in sem:
        primary = sem["date"].get("primary_date_column") or (sem["date"].get("date_columns") or [None])[0]
        if primary:
            date_cols = {"primary_date_column": primary}
    if date_cols:
        primary = date_cols.get("primary_date_column")
        if primary:
            lines.append(f"\n[Cot ngay chinh]: {primary}")
            lines.append(f"  Dung cot nay cho WHERE theo thoi gian.")

    # ── entity_definitions ──────────────────────────────────────────────────
    entity_defs = biz.get("entity_definitions", {})
    if not entity_defs and sem:
        entity_defs = {
            role: {
                "id_columns": info.get("id_columns", []),
                "name_columns": info.get("name_columns", []),
                "code_columns": info.get("code_columns", []),
                "all_columns": info.get("columns", []),
                "confidence": info.get("confidence", 0),
            }
            for role, info in sem.items()
            if info.get("id_columns") or info.get("name_columns")
        }
    if entity_defs:
        lines.append("\n[Cac entity trong bang]")
        for entity_name, defs in entity_defs.items():
            id_cols = defs.get("id_columns", [])
            name_cols = defs.get("name_columns", [])
            if id_cols:
                lines.append(f"  {entity_name} (id): {id_cols}")
            if name_cols:
                lines.append(f"  {entity_name} (ten): {name_cols}")

    # ── id_column ─────────────────────────────────────────────────────────────
    id_col = biz.get("id_column")
    if not id_col and sem:
        for role, info in sem.items():
            id_cols = info.get("id_columns", [])
            if id_cols:
                id_col = id_cols[0]
                break
    if id_col:
        lines.append(f"\n[Cot dinh danh chinh]: {id_col}")

    return "\n".join(lines)


def _build_schema_section() -> str:
    """Build schema section with all registered tables."""
    tables = get_all_tables()
    if not tables:
        return "CHUA CO BANG. Upload Excel truoc."

    lines = [f"\nSO BANG: {len(tables)}"]

    for i, tinfo in enumerate(tables, 1):
        tname = tinfo.get("table_name")
        schema = get_table_schema_with_norm(tname)
        if not schema:
            continue

        lines.append(f"\n--- BANG {i}: {tname} ---")
        lines.append(f"  Dong: {schema.get('num_rows', '?')}")

        cols = schema.get("columns", [])
        lines.append("  Cot:")
        for c in cols:
            cname = c.get("name", "")
            ctype = c.get("inferred_type", "?")
            null_pct = c.get("null_percent", 0)
            top_vals = c.get("top_values", [])
            s = f"    - {cname} ({ctype}) [null: {null_pct}%]"
            if top_vals:
                s += f" [top: {', '.join(str(v) for v in top_vals[:5])}]"
            else:
                samples = c.get("sample_values", [])[:2]
                if samples:
                    s += f" e.g. {samples[0]}"
            lines.append(s)

        date_range = schema.get("data_date_range")
        if date_range and date_range.get("min") and date_range.get("max"):
            lines.append(f"  KHOANG THOI GIAN: {date_range['min']} -> {date_range['max']}")

        sem_roles = schema.get("semantic_roles", {})
        if sem_roles:
            lines.append("  SEMANTIC ROLES:")
            for role, info in sem_roles.items():
                parts = [f"    - {role}:"]
                for key in ["id_columns", "name_columns", "metric_columns",
                             "preferred_column", "primary_date_column"]:
                    vals = info.get(key, [])
                    if vals:
                        label = key.replace("_columns", "")
                        parts.append(f"      {label}: {vals}")
                lines.append("\n".join(parts))

        biz_rules = schema.get("business_rules", {})
        if biz_rules:
            lines.append(_build_business_rules_section(schema))

    return "\n".join(lines)


def _build_relationship_section() -> str:
    """Build relationship section with confidence metadata."""
    rels = load_relationships()
    if not rels:
        return "\nCHUA CO QUAN HE GIUA CAC BANG."

    lines = [
        "\n=== QUAN HE ===",
        "\n**QUAN TRONG: Khi JOIN, LUON dat ten_bang. truoc cot:\n"
        "  DUNG: SELECT khach_hang_test.organization_id\n"
        "  SAI:  SELECT organization_id (se bi loi 'ambiguous column name' neu cot ton tai trong nhieu bang)\n"
        "  GROUP BY, ORDER BY cung phai viet day du ten_bang.cot",
    ]
    seen = set()
    for r in rels:
        key = (r["from_table"], r["to_table"])
        if key in seen:
            continue
        seen.add(key)

        conf = r.get("confidence", 0.0)
        level = r.get("confidence_level", "unknown")
        is_forbidden = r.get("is_forbidden", False)
        fk_cov = r.get("fk_coverage", 0.0)

        tags: list[str] = []
        if is_forbidden:
            tags.append("FORBIDDEN")
        if level == "confirmed":
            tags.append("CONFIRMED")
        elif level == "candidate":
            tags.append("CANDIDATE")
        elif level == "weak":
            tags.append("WEAK")

        tag_str = f" [{', '.join(tags)}]" if tags else ""
        cov_str = f" (fk_cov={fk_cov:.2f})" if fk_cov > 0 else ""

        lines.append(
            f"  {r['from_table']}.{r['from_column']} = {r['to_table']}.{r['to_column']} "
            f"(conf={conf:.2f}{tag_str}{cov_str})"
        )
    return "\n".join(lines)


def _build_join_guidance(tname: str) -> str:
    """Build join guidance for a table with confidence metadata."""
    joinable = get_all_joinable_columns(tname)
    if not joinable:
        return ""

    lines = ["\n=== JOIN VOI BANG KHAC ==="]

    # ── CRITICAL: Column qualification warning ──────────────────────────
    # When joining, always qualify column names with table alias/prefix.
    # Example: SELECT sale_2026_sale_info.total, khach_hang_test.organization_name
    # NEVER use bare column names that exist in multiple tables (e.g. organization_id, total).
    # SQLite raises "ambiguous column name" if you write GROUP BY organization_id
    # instead of GROUP BY khach_hang_test.organization_id
    lines.append(
        "\n  **QUAN TRONG: Khi JOIN, LUON dat ten_bang. truoc cot:\n"
        "  DUNG: SELECT khach_hang_test.organization_id, sale_2026_sale_info.total\n"
        "  SAI:  SELECT organization_id, total (se bi loi 'ambiguous column name')\n"
        "  Dac biet trong GROUP BY, ORDER BY, SELECT: phai viet day du ten_bang.cot"
    )

    for target, joins in joinable.items():
        for j in joins:
            rel_type = j.get("relationship_type", "unknown")
            conf = j.get("confidence", 0.0)
            level = j.get("confidence_level", "unknown")
            is_forbidden = j.get("is_forbidden", False)
            fk_cov = j.get("fk_coverage", 0.0)

            # Warning tags
            tags: list[str] = []
            if is_forbidden:
                tags.append("FORBIDDEN")
            if level == "confirmed":
                tags.append("CONFIRMED")
            elif level == "candidate":
                tags.append("CANDIDATE")
            elif level == "weak":
                tags.append("WEAK")

            tag_str = f" [{', '.join(tags)}]" if tags else ""
            cov_str = f" (fk_coverage={fk_cov:.2f})" if fk_cov > 0 else ""

            lines.append(
                f"  {tname}.{j['from_column']} = {target}.{j['to_column']} "
                f"({rel_type}, conf={conf:.2f}{tag_str}{cov_str})"
            )
    return "\n".join(lines)


def _build_table_section(table_name: str, schema: dict) -> list[str]:
    """Build the table section lines for a single table prompt."""
    lines = [
        f"\n=== BANG: {table_name} ===",
        f"Dong: {schema.get('num_rows', '?')}",
    ]

    date_range = schema.get("data_date_range")
    if date_range and date_range.get("min") and date_range.get("max"):
        lines.append(f"KHOANG THOI GIAN: {date_range['min']} -> {date_range['max']}")

    lines.append("COT:")
    for c in schema.get("columns", []):
        cname = c.get("name", "")
        ctype = c.get("inferred_type", "?")
        desc = c.get("description", "")
        top_vals = c.get("top_values", [])
        s = f"  - {cname} ({ctype})"
        if top_vals:
            s += f" [top: {', '.join(str(v) for v in top_vals[:5])}]"
        if desc:
            s += f" — {desc}"
        lines.append(s)

    # FIELD CATALOG
    fc_section = _build_field_catalog_section(schema)
    if fc_section:
        lines.append(fc_section)

    # VALUE KNOWLEDGE
    vk_section = _build_value_knowledge_section(schema)
    if vk_section:
        lines.append(vk_section)

    # FIELD USAGE RULES
    fur_section = _build_field_usage_rules(schema)
    if fur_section:
        lines.append(fur_section)

    sem = schema.get("semantic_roles", {})
    if sem:
        lines.append("\nSEMANTIC ROLES:")
        for role, info in sem.items():
            parts = [f"  {role}:"]
            for key in ["id_columns", "name_columns", "metric_columns",
                         "preferred_column", "primary_date_column"]:
                vals = info.get(key, [])
                if vals:
                    parts.append(f"    {key}: {vals}")
            lines.append("\n".join(parts))

    biz = schema.get("business_rules", {})
    if biz:
        lines.append(_build_business_rules_section(schema))

    valid = [c["name"] for c in schema.get("columns", [])]
    lines.append(f"\nBANG: {table_name}")
    lines.append("COT HOP LE: " + ", ".join(valid))

    return lines


def _find_best_table_for_entity(
    question: str,
    preferred_table: str | None,
    all_tables: list[dict],
    entity: str | None,
) -> str | None:
    """Find the best table for a given entity from the question."""
    import unicodedata

    def no_accent(text: str) -> str:
        nfd = unicodedata.normalize('NFD', text.lower())
        return ''.join(c for c in nfd if unicodedata.category(c) != 'Mn')

    flat = no_accent(question)

    entity_kws = {
        "product":     ["san pham", "sanpham", "product", "item", "mat hang"],
        "customer":    ["khach hang", "customer", "buyer", "cong ty"],
        "salesperson": ["sale", "nhan vien", "seller"],
        "brand":       ["thuong hieu", "brand"],
        "category":    ["danh muc", "category", "phan loai"],
        "order":       ["don hang", "order", "hoa don"],
    }

    if not entity:
        for e, kws in entity_kws.items():
            for kw in kws:
                if kw in flat:
                    entity = e
                    break
            if entity:
                break

    if not entity:
        return preferred_table

    entity_col_patterns = {
        "product":     ["part_id", "part_number", "part_description", "product_id", "item_id"],
        "customer":    ["organization_id", "organization_name", "customer_id"],
        "salesperson": ["so_sale_id", "so_sale_name", "sale_id", "sale_name"],
        "brand":       ["brand_id", "brand_name"],
        "category":    ["category_name", "leaf_category_name"],
        "order":       ["order_id", "order_number", "invoice_id"],
    }

    def table_has_entity(tname: str, patterns: list[str]) -> bool:
        schema = get_table_schema_with_norm(tname)
        if not schema:
            return False
        cols = {c["name"].lower() for c in schema.get("columns", [])}
        sem_roles = schema.get("semantic_roles", {})
        for role, info in sem_roles.items():
            if role == entity:
                return True
        for pat in patterns:
            if any(pat in col for col in cols):
                return True
        return False

    needed_patterns = entity_col_patterns.get(entity, [])

    if preferred_table and table_exists(preferred_table):
        if table_has_entity(preferred_table, needed_patterns):
            return preferred_table

    for tinfo in all_tables:
        tname = tinfo if isinstance(tinfo, str) else tinfo.get("table_name")
        if tname and tname != preferred_table:
            if table_has_entity(tname, needed_patterns):
                return tname

    return preferred_table


def _escape_sql_value(val: str) -> str:
    """Escape single quotes in SQL string values."""
    return str(val).replace("'", "''")


def _normalize_val(val: str) -> str:
    """Normalize a value for SQL LIKE matching."""
    import unicodedata
    if not val:
        return ""
    text = val.lower().strip()
    nfd = unicodedata.normalize('NFD', text)
    return ''.join(c for c in nfd if unicodedata.category(c) != 'Mn')


def _extract_strong_tokens_for_prompt(text: str) -> list[str]:
    """Extract strong tokens for display in prompt instructions."""
    from app.entity_value_resolver import extract_product_strong_tokens
    return extract_product_strong_tokens(_normalize_val(text))


def _build_resolved_values_section(
    question: str,
    table_name: str | None,
    schema: dict,
    resolved_filters: list[dict],
    all_tables: list | None = None,
) -> str:
    """Build the RESOLVED USER VALUES section for the prompt.

    Uses phrase_type to distinguish between CATEGORY_FILTER and EXACT PRODUCT FILTER:
    - CATEGORY_FILTER: Short category phrase (e.g., "Con Đội") -> leaf_category_name_norm
    - EXACT PRODUCT FILTER: Product phrase with strong tokens (e.g., "Con Đội 8 Tấn SATA 97804A") -> part_description_norm

    Only injects high-confidence, meaningful matches. Uses enforcement levels:
    - MUST (confidence >= 0.95): LLM MUST use this exact filter, no exceptions
    - SHOULD (confidence 0.60-0.94): LLM should use if question matches
    - none (confidence < 0.60): skip, don't inject

    Uses norm_column/compact_column from resolver (from entity_value_index when available).
    Does NOT generate meaningless filters like "AND norm_col = norm_col".
    Does NOT include SQL comments.
    """
    if not resolved_filters:
        return ""

    # Check if there's an ID lookup
    id_lookups = [f for f in resolved_filters if f.get("is_id_lookup") or f.get("match_type") == "id_lookup"]
    if id_lookups:
        # Build ID lookup section
        lines = ["\n=== ID LOOKUP Rule ==="]
        for f in id_lookups:
            role = f.get("role", "?")
            id_col = f.get("lookup_id_column", f.get("column", "?"))
            id_val = f.get("lookup_id", f.get("value", "?"))
            disp_col = f.get("lookup_display_column", "")
            disp_val = f.get("lookup_display_value", "")

            lines.append(f"User asks: lookup entity by ID.")
            lines.append(f"  - Entity type: {role}")
            lines.append(f"  - ID column: {id_col}")
            lines.append(f"  - ID value: {id_val}")
            if disp_col and disp_val:
                lines.append(f"  - Display column: {disp_col}")
                lines.append(f"  - Expected display value: {disp_val}")
            lines.append(f"\nSQL MUST use:")
            lines.append(f"  SELECT DISTINCT {id_col}, {disp_col}")
            lines.append(f"  FROM {table_name or '[bang]'}")
            lines.append(f"  WHERE {id_col} = {id_val}")
            lines.append(f"\nDo NOT use:")
            lines.append(f"  - line_status filter (this is metadata lookup)")
            lines.append(f"  - GROUP BY")
            lines.append(f"  - ORDER BY")
            lines.append(f"  - LIMIT (unless user asks for top N)")

        lines.append(f"\nThis is a LOOKUP question, not a ranking or KPI question.")
        return "\n".join(lines)

    lines = ["\n=== RESOLVED USER VALUES — MUST USE EXACTLY ==="]
    lines.append("(GIA TRI NAY TU DATABASE THUC TE, DUNG DUNG COT DA CHON)")
    lines.append("(User phrase da duoc resolve tu du lieu that — dung dung cot da chi dinh)")

    # ── Classify filters by enforcement level ───────────────────────────────
    must_filters: list[dict] = []
    should_filters: list[dict] = []

    for f in resolved_filters:
        conf = f.get("confidence", 0)
        raw = f.get("raw_text", "")
        role = f.get("role", "")
        col = f.get("column", "?")
        val = f.get("value", "")
        source = f.get("source", "")

        # Get norm_column/compact_column from resolver (may be None if not from entity_value_index)
        norm_col = f.get("norm_column") or f"{col}_norm"
        compact_col = f.get("compact_column") or f"{col}_compact"

        filter_entry = {
            **f,
            "norm_column": norm_col,
            "compact_column": compact_col,
        }

        # ── Cross-table detection: check if column exists in main table ──────────
        # If not, find which table has it and add JOIN guidance
        _main_table = table_name
        _main_cols: set[str] = set()
        if _main_table:
            try:
                from app.table_registry import get_table_schema
                _s = get_table_schema(_main_table)
                if _s:
                    _main_cols = {c["name"] for c in _s.get("columns", [])}
            except Exception:
                pass

        if _main_cols and col not in _main_cols:
            # Column is from another table — find it and add JOIN guidance
            from app.table_registry import table_exists, get_table_schema
            from app.relationship_store import get_all_joinable_columns

            source_table = None
            if all_tables:
                for tinfo in all_tables:
                    tname = tinfo.get("table_name", "")
                    if tname == _main_table or not tname:
                        continue
                    if not table_exists(tname):
                        continue
                    ts = get_table_schema(tname)
                    if ts:
                        tcols = {c["name"] for c in ts.get("columns", [])}
                        if col in tcols:
                            source_table = tname
                            break

            if source_table:
                # Find the join path
                join_info = ""
                if _main_table:
                    jc = get_all_joinable_columns(_main_table)
                    if source_table in jc:
                        for j in jc[source_table]:
                            if j.get("confidence_level") == "confirmed" or j.get("confidence", 0) >= 0.80:
                                fk_from = j.get("from_column", "?")
                                fk_to = j.get("to_column", "?")
                                join_info = (
                                    f"\n  **QUAN TRONG: Cot '{col}' KHONG ton tai trong '{_main_table}'. "
                                    f"No nam trong bang '{source_table}'.\n"
                                    f"  Phai JOIN '{source_table}' qua: "
                                    f"{_main_table}.{fk_from} = {source_table}.{fk_to}\n"
                                    f"  Su dung: SELECT ... FROM {_main_table} "
                                    f"JOIN {source_table} ON {_main_table}.{fk_from} = {source_table}.{fk_to}\n"
                                )
                                break

                if join_info:
                    lines.append(join_info)
                    filter_entry["_cross_table"] = source_table

        # MUST use if confidence >= 0.95 OR if source is entity_value_index with exact match
        if conf >= 0.95 and (source == "entity_value_index" or source.startswith("schema_value_") or source == "entity_pairs"):
            must_filters.append(filter_entry)
        elif conf >= 0.60:
            should_filters.append(filter_entry)
        # Skip filters with confidence < 0.60

    # ── MUST filters ───────────────────────────────────────────────────────
    if must_filters:
        lines.append("\nSQL PHAI bao gom cac filter nay (exact matches tu du lieu that):")
        for f in must_filters:
            col = f.get("column", "?")
            norm_col = f.get("norm_column")
            val = f.get("value", "")
            raw = f.get("raw_text", "")
            conf = f.get("confidence", 0)
            role = f.get("role", "")
            match_type = f.get("match_type", "")
            enforce = f.get("enforce", False)
            phrase_type = f.get("phrase_type", "")
            user_strong_tokens = f.get("user_strong_tokens", [])

            # Get the actual norm value from the match
            norm_val = f.get("norm_value", _normalize_val(val))

            # ── Role-based filter formatting (order matters! brand before product) ──
            if role == "brand":
                lines.append("\n=== BRAND FILTER — BAT BUOC ===")
                lines.append("User phrase matches a BRAND name from VALUE KNOWLEDGE below.")
                lines.append(f"\n  User phrase: \"{raw}\"")
                lines.append(f"  - Matched column: {col}")
                lines.append(f"  - Normalized column: {norm_col}")
                lines.append(f"  - Normalized value: {norm_val}")
                lines.append(f"  - Confidence: {conf:.2f}")
                lines.append(f"\n  VI DU DUNG:")
                lines.append(f"    line_status = 294 AND {norm_col} LIKE '%{norm_val}%'")
                lines.append(f"\n  TUYET DOI KHONG DUNG:")
                lines.append(f"    {norm_col} LIKE '%{norm_val}%' (thieu line_status = 294!)")
                lines.append(f"    part_description LIKE '%{norm_val}%' (sai cot!)")

            elif phrase_type == "CATEGORY_PHRASE" or role == "category":
                lines.append("\n=== CATEGORY FILTER — MUST USE ===")
                lines.append("User phrase exactly matches a category value from real table data.")
                lines.append(f"\n  User phrase: \"{raw}\"")
                lines.append(f"  - Matched column: {col}")
                lines.append(f"  - Normalized column: {norm_col}")
                lines.append(f"  - Normalized value: {norm_val}")
                lines.append(f"  - Confidence: {conf:.2f}")
                lines.append(f"  Required SQL filter:")
                lines.append(f"    {norm_col} LIKE '%{norm_val}%'")
                lines.append(f"\n  TUYET DOI Khong dung cac filter sau:")
                lines.append(f"    - part_description LIKE '%{raw}%'")
                lines.append(f"    - part_description_norm LIKE '%{norm_val}%'")
                lines.append(f"    - LOWER(part_description)")
                lines.append(f"    - {col} = '{norm_val}'")
                lines.append(f"\n  QUAN TRONG: Neu filter tren {col} da co, TUYET DOI KHONG them filter part_description cho cung phrase \"{raw}\".")
                lines.append(f"  Vi du SAI: {norm_col} LIKE '%{norm_val}%' AND part_description LIKE '%{raw}%'")
                lines.append(f"  Vi du DUNG: Chi {norm_col} LIKE '%{norm_val}%'")

            elif phrase_type == "FULL_PRODUCT_PHRASE" or role == "product":
                lines.append("\n=== EXACT PRODUCT FILTER — MUST USE ===")
                lines.append("User asked for a specific product/model with strong identifiers.")
                lines.append(f"\n  User phrase: \"{raw}\"")
                if user_strong_tokens:
                    lines.append(f"  Strong tokens that MUST be preserved: {user_strong_tokens}")
                lines.append(f"  - Matched column: {col}")
                lines.append(f"  - Normalized column: {norm_col}")
                lines.append(f"  - Normalized value: {norm_val}")
                lines.append(f"  - Confidence: {conf:.2f}")
                lines.append(f"  Required SQL filter:")
                lines.append(f"    {norm_col} LIKE '%{norm_val}%'")
                lines.append(f"\n  TUYET DOI Khong dung cac filter sau:")
                # Forbid category-only filter for full product phrases
                if col != "part_description":
                    lines.append(f"    - leaf_category_name_norm LIKE '%{norm_val}%' (too broad — user asked for specific product)")
                    lines.append(f"    - level1_category_name_norm LIKE '%{norm_val}%' (too broad)")
                lines.append(f"    - {col} LIKE '%{raw}%' with wrong model/code")
                lines.append(f"    - LOWER({col})")
                lines.append(f"\n  QUAN TRONG: User phrase co strong tokens ({user_strong_tokens or 'model/ton/size codes'}).")
                lines.append(f"  Phai giu nguyen TAT CA strong tokens trong filter.")
                lines.append(f"  Khong duoc fuzzy match sang san pham khac (model code khac, ton khac, size khac).")

            elif role == "model_code":
                lines.append("\n=== MODEL CODE FILTER — MUST USE ===")
                lines.append("User phrase specifies a model code or part number.")
                lines.append(f"\n  User phrase: \"{raw}\"")
                lines.append(f"  - Matched column: {col}")
                lines.append(f"  - Normalized column: {norm_col}")
                lines.append(f"  - Compact column: {compact_col}")
                lines.append(f"  - Normalized value: {norm_val}")
                lines.append(f"  - Confidence: {conf:.2f}")
                lines.append(f"  Required SQL filter (PHAI match ca norm va compact de tranh sot):")
                lines.append(f"    ({norm_col} LIKE '%{norm_val}%' OR {compact_col} LIKE '%{_compact_val(norm_val)}%')")
                lines.append(f"\n  TUYET DOI Khong dung part_description_norm cho model nay.")

            elif role == "product_spec":
                lines.append("\n=== PRODUCT SPECIFICATION FILTER — MUST USE ===")
                lines.append("User phrase specifies a technical specification or dimension.")
                lines.append(f"\n  User phrase: \"{raw}\"")
                lines.append(f"  - Matched column: {col}")
                lines.append(f"  - Normalized column: {norm_col}")
                lines.append(f"  - Normalized value: {norm_val}")
                lines.append(f"  - Confidence: {conf:.2f}")
                lines.append(f"  Required SQL filter:")
                lines.append(f"    {norm_col} LIKE '%{norm_val}%'")

            else:
                # Generic MUST filter (existing behavior)
                lines.append(f"\n  User phrase: \"{raw}\"")
                lines.append(f"  - Role: {role}")
                lines.append(f"  - Matched real column: {col}")
                lines.append(f"  - Normalized column: {norm_col}")
                lines.append(f"  - Normalized value: {norm_val}")
                lines.append(f"  - Confidence: {conf:.2f}")
                lines.append(f"  - Match type: {match_type}")
                lines.append(f"  - Enforce: {enforce}")
                lines.append(f"  Bat buoc dung filter:")
                lines.append(f"    {norm_col} LIKE '%{norm_val}%'")
                lines.append(f"  TUYET DOI Khong dung cac filter sau cho phrase nay:")

                # Dynamic forbidden patterns based on matched column
                forbidden_patterns = []
                if col in ("leaf_category_name", "level1_category_name", "level2_category_name", "level3_category_name"):
                    forbidden_patterns = [
                        f"part_description LIKE '%{raw}%'",
                        f"part_description_norm LIKE '%{norm_val}%'",
                        "LOWER(part_description)",
                        f"LIKE '%{raw}%' on part_description",
                    ]
                elif col == "brand_name":
                    forbidden_patterns = [
                        f"part_description LIKE '%{raw}%'",
                        f"part_description_norm LIKE '%{norm_val}%'",
                        "LOWER(part_description)",
                    ]
                elif col == "organization_name":
                    forbidden_patterns = [
                        f"part_description LIKE '%{raw}%'",
                        f"part_description_norm LIKE '%{norm_val}%'",
                        "LOWER(part_description)",
                    ]
                elif col == "part_description":
                    forbidden_patterns = [
                        f"{col} LIKE '%{raw}%' on other columns when resolver selected part_description",
                    ]
                else:
                    forbidden_patterns = [
                        f"part_description LIKE '%{raw}%'",
                        f"part_description_norm LIKE '%{norm_val}%'",
                        "LOWER(part_description)",
                        f"{col} = '{norm_val}'",
                    ]

                for fp in forbidden_patterns:
                    lines.append(f"    - {fp}")

                # Key rule: if resolver selected leaf_category_name, do NOT add extra part_description filter
                if col in ("leaf_category_name", "level1_category_name", "level2_category_name", "level3_category_name"):
                    lines.append(f"  QUAN TRONG: Neu filter tren {col} da co, TUYET DOI KHONG them filter part_description cho cung phrase \"{raw}\".")
                    lines.append(f"  Vi du SAI: {norm_col} LIKE '%{norm_val}%' AND part_description LIKE '%{raw}%'")
                    lines.append(f"  Vi du DUNG: Chi {norm_col} LIKE '%{norm_val}%'")

    # ── SHOULD filters ─────────────────────────────────────────────────────
    if should_filters:
        lines.append("\nSQL SHOULD use these suggested filters if they match the question:")
        for f in should_filters:
            col = f.get("column", "?")
            norm_col = f.get("norm_column")
            val = f.get("value", "")
            raw = f.get("raw_text", "")
            conf = f.get("confidence", 0)
            role = f.get("role", "")
            match_type = f.get("match_type", "")
            source = f.get("source", "")

            if source == "partial_filter_fallback":
                lines.append(f"  Product token \"{raw}\" (partial, conf={conf:.2f}, source=partial_filter_fallback)")
                lines.append(f"    Token-based filter: {norm_col} LIKE '%{_normalize_val(raw)}%'")
            else:
                norm_val = f.get("norm_value", _normalize_val(val))
                lines.append(f"  \"{raw}\" -> {col}: {norm_col} LIKE '%{norm_val}%'")
                lines.append(f"    (confidence={conf:.2f}, role={role}, match={match_type})")

    if not must_filters and not should_filters:
        return ""

    return "\n".join(lines)


def _normalize_val(val: str) -> str:
    """Normalize a value for SQL LIKE matching."""
    import unicodedata
    if not val:
        return ""
    text = val.lower().strip()
    nfd = unicodedata.normalize('NFD', text)
    return ''.join(c for c in nfd if unicodedata.category(c) != 'Mn')


def _compact_val(val: str) -> str:
    """Compact normalize a value for SQL matching."""
    import re
    import unicodedata
    if not val:
        return ""
    text = val.lower().strip()
    nfd = unicodedata.normalize('NFD', text)
    base = ''.join(c for c in nfd if unicodedata.category(c) != 'Mn')
    return re.sub(r"[\s\-_\.,'×x*./]+", "", base)


def build_prompt(question: str, preferred_table: str | None = None) -> str:
    """Build full prompt for LLM."""
    tables = get_all_tables()
    if not tables:
        raise RuntimeError("NO_TABLES_REGISTERED")

    # Step 1: Detect question intent
    intent_info = {"entity": None, "intent": None}
    try:
        from app.question_intent import detect_question_intents
        intent_info = detect_question_intents(question)
    except Exception:
        pass

    detected_entity = intent_info.get("entity")
    intent_type = intent_info.get("intent")

    # Step 2: Find best table
    actual_table = _find_best_table_for_entity(
        question, preferred_table, tables, detected_entity
    )

    parts = [
        SYSTEM_INSTRUCTION,
        _build_schema_section(),
    ]

    # Step 3: Resolve entity values from question against schema
    resolved_filters: list[dict] = []
    if actual_table and table_exists(actual_table):
        schema = get_table_schema_with_norm(actual_table)
        if schema:
            try:
                from app.entity_value_resolver import resolve_entity_values
                resolved_filters = resolve_entity_values(question, schema, actual_table)
                if resolved_filters:
                    parts.append(_build_resolved_values_section(question, actual_table, schema, resolved_filters, tables))
            except Exception:
                pass

    # Step 4: If no resolved filters but question has product tokens, add FALLBACK guidance
    if not resolved_filters and actual_table and table_exists(actual_table):
        from app.entity_value_resolver import extract_product_strong_tokens, normalize_for_search
        strong_tokens = extract_product_strong_tokens(normalize_for_search(question))
        if strong_tokens:
            # Add FALLBACK product filter guidance
            fallback_section = "\n=== PRODUCT FILTER FALLBACK — USE THESE TOKENS ==="
            fallback_section += "\n(User's product tokens could not be matched to exact database values, but these tokens are distinctive:)"
            fallback_section += f"\nStrong tokens from user: {strong_tokens}"
            fallback_section += "\n\nSQL MUST use part_description_norm for ALL product filters:"
            fallback_section += "\nUse OR between different tokens, AND for same token:"
            fallback_section += "\n\nExample CORRECT:"
            fallback_section += "\n  WHERE (part_description_norm LIKE '%con doi%' OR part_description_norm LIKE '%tan%')"
            fallback_section += "\n  AND part_description_norm LIKE '%sata%'"
            fallback_section += "\n  AND part_description_norm LIKE '%97804a%'"
            fallback_section += "\n\nExample WRONG (do NOT use):"
            fallback_section += "\n  WHERE part_description LIKE '%Con Đội 8 Tấn SATA 97804A%'"
            fallback_section += "\n  WHERE part_description_norm LIKE '%con doi%'"
            fallback_section += "\n    AND part_description_norm LIKE '%tan%'"  # Wrong: too restrictive
            parts.append(fallback_section)

    # Only show QUAN HE / JOIN guidance for multi-table queries (user mentioned entity from another table)
    if preferred_table and actual_table and preferred_table != actual_table:
        parts.append(_build_relationship_section())

    if actual_table and table_exists(actual_table):
        schema = get_table_schema_with_norm(actual_table)
        if schema:
            # Only show JOIN guidance when multi-table
            if preferred_table and actual_table and preferred_table != actual_table:
                parts.append(_build_join_guidance(actual_table))
            parts.append(f"\nBANG CHINH: {actual_table}")
            valid = [c["name"] for c in schema.get("columns", [])]
            parts.append("COT HOP LE: " + ", ".join(valid))
            if preferred_table and actual_table != preferred_table:
                parts.append(
                    f"\nLUU Y: Bang '{preferred_table}' khong co cot phu hop cho entity. "
                    f"Da chon bang '{actual_table}' vi cot can thiet."
                )

            sem = schema.get("semantic_roles", {})

            # Determine effective entity
            effective_entity = detected_entity
            if not effective_entity and sem:
                for _entity in ("product", "customer", "salesperson", "order"):
                    if _entity in sem:
                        effective_entity = _entity
                        break

            # Add FIELD CATALOG and VALUE KNOWLEDGE
            fc_section = _build_field_catalog_section(schema)
            if fc_section:
                parts.append(fc_section)

            vk_section = _build_value_knowledge_section(schema)
            if vk_section:
                parts.append(vk_section)

            fur_section = _build_field_usage_rules(schema)
            if fur_section:
                parts.append(fur_section)

            # Add entity-specific hints
            if effective_entity == "product":
                prod = sem.get("product", {})
                id_cols = prod.get("id_columns", [])
                code_cols = prod.get("code_columns", [])
                name_cols = prod.get("name_columns", [])
                all_product_cols = prod.get("columns", [])
                hint_parts = ["\n=== SAN PHAM — COT BAT BUOC ==="]
                if id_cols:
                    hint_parts.append(f"ID: {id_cols}")
                if code_cols:
                    hint_parts.append(f"MA/SO: {code_cols}")
                if name_cols:
                    hint_parts.append(f"MO TA/TEN: {name_cols}")
                if all_product_cols:
                    hint_parts.append(f"TAT CA COT SAN PHAM: {all_product_cols}")
                if id_cols or name_cols:
                    parts.append("\n".join(hint_parts))

            # Dynamic LIST ENTITY hint
            flat = question.lower()
            list_keywords = ["danh sach", "liet ke", "co nhung", "gom nhung",
                            "khach hang nao", "san pham nao", "thuong hieu nao",
                            "nhan vien nao", "danh muc nao", "sale nao"]
            is_list_question = (
                intent_type == "list" or
                any(kw in flat for kw in list_keywords)
            )
            if any(kw in flat for kw in ["doanh thu", "doanh so", "top", "ban chay",
                                          "nhieu nhat", "ban nhieu", "so luong",
                                          "tong tien", "loi nhuan"]):
                is_list_question = False

            if is_list_question and effective_entity in (
                "customer", "product", "brand", "salesperson", "category", "order"
            ):
                hint_lines = [
                    "\n=== LIST ENTITY RULE BAT BUOC ===",
                    "Cau hoi nay la cau hoi danh sach entity.",
                    "Phai tra cac dong DUY NHAT.",
                    "Bat buoc dung DISTINCT hoac GROUP BY.",
                    "Khong duoc tra toan bo dong giao dich/ban hang.",
                    "Khong them status filter neu user khong hoi KPI/doanh thu/don da ban.",
                ]

                # Customer-specific: must include name + ID columns
                if effective_entity == "customer":
                    sem_roles = sem or {}
                    cust_def = sem_roles.get("customer", {})
                    name_cols = cust_def.get("name_columns", [])
                    id_cols = cust_def.get("id_columns", [])
                    if not name_cols:
                        # Heuristic: look for name-like columns in schema
                        all_cols = [c["name"] for c in schema.get("columns", [])]
                        for pat in ["organization_name", "customer_name", "name", "ten"]:
                            for col in all_cols:
                                if pat.lower() in col.lower():
                                    name_cols = [col]
                                    break
                            if name_cols:
                                break
                    if not id_cols:
                        all_cols = [c["name"] for c in schema.get("columns", [])]
                        for pat in ["organization_id", "customer_id"]:
                            for col in all_cols:
                                if pat.lower() in col.lower():
                                    id_cols = [col]
                                    break
                            if id_cols:
                                break
                    if name_cols or id_cols:
                        hint_lines.append("\n  DAC BIET: Customer list phai tra ve:")
                        if id_cols:
                            hint_lines.append(f"    - ID: {id_cols[0]}")
                        if name_cols:
                            hint_lines.append(f"    - TEN: {name_cols[0]}")
                        hint_lines.append(f"  VD dung: SELECT DISTINCT {id_cols[0] if id_cols else '?'}, {name_cols[0] if name_cols else '?'} FROM ...")

                parts.append("\n".join(hint_lines))

    parts.extend([
        "\n\n=== CAU HOI ===",
        question,
        "\n\nSQL:",
    ])

    return "\n".join(parts)


def build_single_table_prompt(question: str, table_name: str) -> str:
    """Build prompt for single table query."""
    if not table_exists(table_name):
        raise RuntimeError(f"TABLE_NOT_FOUND: {table_name}")

    schema = get_table_schema_with_norm(table_name)
    if not schema:
        raise RuntimeError(f"TABLE_NOT_FOUND: {table_name}")

    lines = [
        SYSTEM_INSTRUCTION,
    ]

    # ── Schema RAG: retrieve only relevant schema context ─────────────────────
    try:
        from app.table_profile import build_prompt_section
        profile_section = build_prompt_section(table_name)
        if profile_section:
            lines.append(profile_section)
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Table profile prompt section failed: {e}")

    schema_ctx = None
    try:
        from app.schema_context_retriever import retrieve_schema_context
        schema_ctx = retrieve_schema_context(question, table_name)
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Schema RAG retrieval failed: {e}")

    if schema_ctx and not schema_ctx.rebuild_needed:
        lines.append(schema_ctx.build_prompt_section())
    else:
        if schema_ctx and schema_ctx.warning:
            lines.append(f"\n[!] {schema_ctx.warning}\n")
        lines.extend(_build_table_section(table_name, schema))

    # ── Entity resolution is NOT used to inject filters in main RAG flow ──────
    # Keep build_single_table_prompt schema-focused; entity evidence is handled
    # separately in /ask debug only.

    lines.extend([
        _build_join_guidance(table_name),
        "\n\n=== CAU HOI ===",
        question,
        "\n\nSQL:",
    ])

    return "\n".join(lines)


def get_required_tables(question: str) -> list[str]:
    """Analyze question to determine which tables are needed."""
    tables = get_all_tables()
    q_lower = question.lower()
    required = []

    for tinfo in tables:
        tname = tinfo.get("table_name", "")
        summary = get_table_summary(tname) or ""
        s_lower = summary.lower()

        keywords = ["khach hang", "customer", "san pham", "product",
                    "don hang", "order", "sale"]
        for kw in keywords:
            if kw in q_lower and kw in s_lower and tname not in required:
                required.append(tname)
                break

    if not required and tables:
        t = tables[0].get("table_name")
        if t:
            required.append(t)

    return required


def validate_input(question: str | None) -> tuple[bool, str]:
    """Validate user input."""
    if question is None or not question.strip():
        return False, "ERROR: QUESTION_EMPTY"
    return True, ""
