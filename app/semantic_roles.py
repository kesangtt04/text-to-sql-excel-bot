"""Semantic role inference for columns — maps column names to business roles.

This module provides table-agnostic semantic role detection. Given a schema profile,
it infers business roles (customer, salesperson, order, product, brand, etc.)
from column names, types, statistics, and relationships without any hardcoded table names.
"""

from typing import Any

from rapidfuzz import fuzz

# ─────────────────────────────────────────────────────────────────────────────
# Keyword dictionaries per role
# ─────────────────────────────────────────────────────────────────────────────

_ROLE_KEYWORDS: dict[str, list[str]] = {
    "customer": [
        # English
        "customer", "client", "buyer", "organization", "company", "account",
        "vendor", "supplier", "partner", "subscriber", "user", "account_name",
        # Vietnamese
        "khach_hang", "khachhang", "khach", "cong_ty", "congtty", "congty",
        "doanh_nghiep", "doanhnghiep", "nguoi_mua", "nguoimua", "tai_khoan",
        "nha_cung_cap", "nhacungcap", "dai_ly", "daily",
        # Common patterns
        "customer_id", "customer_name", "customer_code",
        "organization_id", "organization_name", "org_id", "org_name",
        "company_id", "company_name", "company_code",
        "client_id", "client_name", "buyer_id",
    ],
    "salesperson": [
        # English
        "sale", "salesperson", "sales_person", "seller", "agent", "rep",
        "employee", "staff", "associate", "consultant", "advisor",
        # Vietnamese
        "nhan_vien", "nhanvien", "nv", "sale_id", "sale_name", "sale_person",
        "sale_rep", "sales_rep", "salesman", "saleswoman",
        "nguoi_ban", "nguoiban", "nguoi_lien_he", "nguoilienhe",
        # Common patterns
        "sale_id", "sale_name", "sale_person_id", "sale_person_name",
        "salesperson_id", "salesperson_name", "sales_id", "sales_name",
        "employee_id", "employee_name", "staff_id", "staff_name",
        "seller_id", "seller_name", "agent_id", "agent_name",
        "so_sale_id", "so_sale_name", "salesperson_code", "sale_staff",
    ],
    "order": [
        # English
        "order", "invoice", "bill", "transaction", "document", "reference",
        "booking", "contract", "agreement", "po_number", "so_number",
        # Vietnamese
        "don_hang", "donhang", "hoa_don", "hoadon", "hd",
        "phieu", "phieu_xuat", "phieuxuat", "don", "don_hang_id",
        "ma_don", "madon", "so_don", "sodon", "chung_tu", "chungtu",
        # Common patterns
        "order_id", "order_number", "order_code", "order_no",
        "invoice_id", "invoice_number", "invoice_no", "inv_no",
        "bill_id", "bill_number", "transaction_id", "trans_id",
        "po_id", "po_number", "so_id", "so_number",
    ],
    "product": [
        # English
        "product", "item", "sku", "part", "goods", "merchandise", "commodity",
        "material", "component", "assembly", "service",
        # Vietnamese
        "san_pham", "sanpham", "sp", "mat_hang", "mathang", "mh",
        "hang_hoa", "hanghoa", "vattu", "vat_tu", "nguyen_lieu", "nguyenlieu",
        "chi_tiet", "chitiet", "bộ_phận", "bophan",
        # Common patterns
        "product_id", "product_name", "product_code", "product_sku",
        "item_id", "item_name", "item_code", "item_no",
        "sku_id", "sku_code", "sku_name",
        "part_id", "part_number", "part_description", "part_name", "part_code",
    ],
    "brand": [
        # English
        "brand", "manufacturer", "maker", "vendor_brand", "label",
        # Vietnamese
        "thuong_hieu", "thuonghieu", "th", "nhan_hieu", "nhanhieu",
        "hang_san_xuat", "hangsanxuat", "hsx", "nsx",
        "xuat_xu", "xuatxu", "origin", "made_in",
        # Common patterns
        "brand_id", "brand_name", "brand_code",
        "manufacturer_id", "manufacturer_name", "manufacturer_code",
        "maker_id", "maker_name", "vendor_brand_name",
    ],
    "category": [
        # English
        "category", "class", "classification", "segment", "family",
        "department", "group", "type", "department",
        # Vietnamese
        "danh_muc", "danhmuc", "dm", "phan_loai", "phanloai", "pl",
        "loai", "loại", "nhom", "nhóm", "chu_de", "chude",
        "cấp_1", "cap_1", "cấp_2", "cap_2", "cấp_3", "cap_3",
        "level_category", "leaf_category", "root_category",
        "level1_category", "level2_category", "level3_category",
        # Common patterns
        "category_id", "category_name", "category_code",
        "category_level_1", "category_level_2", "category_level_3",
        "leaf_category_name", "root_category_name",
        "level1_category_name", "level2_category_name",
        "class_id", "class_name", "segment_id", "segment_name",
        "department_id", "department_name", "group_id", "group_name",
        "product_category", "item_category",
    ],
    "revenue": [
        # English
        "revenue", "sales_amount", "sales_total", "turnover", "income",
        "total_amount", "amount", "gross", "net_revenue", "sales_value",
        "order_value", "transaction_value", "billing",
        # Vietnamese
        "doanh_thu", "doanhthu", "dt", "tong_tien", "tongtien",
        "tong_thu", "tongthu", "tong_gia_tri", "tonggiatri",
        "gia_tri", "giatri", "gia_tri_don_hang", "giatridonhang",
        "thanh_tien", "thanhtien", "so_tien", "sotien",
        # Common patterns
        "total", "total_amount", "total_revenue", "total_sales",
        "revenue_total", "sales_total", "order_total",
        "gross_amount", "net_amount", "amount_total",
        "invoice_total", "bill_total", "subtotal", "grand_total",
        "revenue_amount", "sales_amount", "turnover_amount",
    ],
    "quantity_sold": [
        # English
        "quantity", "qty", "units", "unit_count", "count", "pieces",
        "volume", "weight", "lots", "boxes", "packs", "sets",
        # Vietnamese
        "so_luong", "soluong", "sl", "soluongban", "sl_ban",
        "so_luong_ban", "soluongban", "soluong_ban", "slban",
        "so_luong_xuat", "soluongxuat", "sl_xuat",
        "so_luong_mua", "soluongmua", "sl_mua",
        "don_vi_tinh", "donvitinh", "dvt",
        # Common patterns — ONLY explicit quantity columns, NOT status
        "quantity_sold", "qty_sold", "quantity_sales",
        "units_sold", "unit_sold", "pieces_sold",
        "quantity_ordered", "qty_ordered", "quantity_purchased",
        "order_quantity", "sales_quantity", "sold_quantity",
    ],
    "date": [
        # English
        "date", "day", "time", "timestamp", "datetime",
        "created_at", "updated_at", "modified_at", "posted_at",
        # Vietnamese
        "ngay", "thoi_gian", "thoigian", "tg", "ngay_tao", "ngaytao",
        "ngay_sua", "ngaysua", "ngay_cap_nhat", "ngaycapnhat",
        "ngay_mua", "ngaymua", "ngay_ban", "ngayban",
        # Common patterns
        "order_date", "sale_date", "sales_date", "transaction_date",
        "invoice_date", "bill_date", "post_date", "posting_date",
        "ship_date", "delivery_date", "due_date", "expire_date",
        "created_date", "updated_date", "modified_date",
        "effective_date", "start_date", "end_date",
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# Date column priority (higher = more likely a business date for revenue queries)
# ─────────────────────────────────────────────────────────────────────────────

_DATE_PRIORITY = [
    # Highest priority: explicitly transaction/sales/order dates
    "order_date", "sale_date", "sales_date", "transaction_date",
    "invoice_date", "bill_date", "post_date", "posting_date",
    "ship_date", "delivery_date", "order_create_date", "order_created_date",
    # Medium priority: generic transaction dates
    "sell_date", "sale_dt", "sales_dt", "trans_date", "trans_dt",
    "doc_date", "document_date", "business_date",
    # Lower priority: system metadata dates
    "created_date", "created_at", "created", "entry_date",
    "updated_date", "updated_at", "modified_date",
    "last_modified", "last_updated", "change_date",
    # Lowest priority: generic dates
    "date", "datetime", "timestamp", "day", "time",
    "effective_date", "start_date", "active_date",
]

# ─────────────────────────────────────────────────────────────────────────────
# Role-to-column type expectations
# ─────────────────────────────────────────────────────────────────────────────

_ROLE_NUMERIC_SUFFIXES = {
    "revenue": ["total", "amount", "revenue", "sales", "value", "sum", "gross", "net"],
    "quantity_sold": ["quantity", "qty", "qty_sold", "units", "count", "volume", "pieces"],
    "price": ["price", "unit_price", "cost", "rate", "fee", "charge"],
    "cost": ["cost", "avg_cost", "average_cost", "unit_cost", "purchase_price"],
}


def _matches_keywords(col_name: str, keywords: list[str]) -> float:
    """Return 0.0-1.0 score for how well col_name matches keywords.

    Uses fuzzy matching with word-boundary awareness: exact match = 1.0,
    keyword as prefix/suffix of compound name = 0.9,
    keyword contained at word boundary = 0.85,
    fuzzy ratio >= 80 = 0.7.
    """
    import re as _re
    name_lower = col_name.lower()

    for kw in keywords:
        if name_lower == kw.lower():
            return 1.0

    for kw in keywords:
        kw_l = kw.lower()
        if len(kw_l) < 3:
            continue
        # Match at word boundary: preceded by _ or start, followed by _ or end
        pattern = r'(?:^|[_])(%s)(?:[_]|$)' % _re.escape(kw_l)
        if _re.search(pattern, name_lower):
            return 0.9

    for kw in keywords:
        kw_l = kw.lower()
        if len(kw_l) < 3:
            continue
        if kw_l in name_lower:
            return 0.85

    for kw in keywords:
        if len(kw) < 3:
            continue
        ratio = fuzz.ratio(name_lower, kw.lower()) / 100.0
        if ratio >= 0.80:
            return 0.7

    return 0.0


def _score_column_for_role(col: dict[str, Any], role: str, all_cols: list[dict[str, Any]]) -> float:
    """Score how well a column matches a semantic role.

    Combines keyword matching with statistical signals.
    """
    cname = col.get("name", "")
    dtype = col.get("inferred_type", "text")
    unique_count = col.get("unique_count", 0)
    null_percent = col.get("null_percent", 0)
    num_rows = col.get("_num_rows", 0)  # May be set by caller

    keywords = _ROLE_KEYWORDS.get(role, [])
    if not keywords:
        return 0.0

    keyword_score = _matches_keywords(cname, keywords)

    bonus = 0.0
    evidence: list[str] = []

    # ── customer role ──────────────────────────────────────────────────────
    if role == "customer":
        # organization_id / organization_name pair
        if "_id" in cname.lower() or "_name" in cname.lower():
            for other in all_cols:
                oname = other.get("name", "").lower()
                prefix = cname.lower().replace("_id", "").replace("_name", "")
                oprefix = oname.replace("_id", "").replace("_name", "")
                if prefix and oprefix == prefix:
                    if ("_id" in oname and "_name" in cname.lower()) or \
                       ("_name" in oname and "_id" in cname.lower()):
                        bonus += 0.15
                        evidence.append(f"paired with {oname}")

        # High cardinality numeric (IDs typically have >50 unique values)
        if dtype in ("integer", "numeric") and unique_count > 50:
            bonus += 0.1
            evidence.append(f"high cardinality ({unique_count})")

        # Low null preferred
        if null_percent < 5:
            bonus += 0.05
            evidence.append("low null")

        # Sample values look like company names
        samples = col.get("sample_values", [])
        if samples:
            for sv in samples[:3]:
                sv_lower = sv.lower()
                if any(w in sv_lower for w in ["cong ty", "cty", "co.,", "ltd", "jsc", "ctcp", "cntt", "tm"]):
                    bonus += 0.1
                    evidence.append("company name patterns")
                    break

    # ── salesperson role ───────────────────────────────────────────────────
    elif role == "salesperson":
        # email pattern in text column = salesperson
        if dtype == "text":
            samples = col.get("sample_values", [])
            for sv in samples[:5]:
                if "@" in sv and "." in sv:
                    bonus += 0.2
                    evidence.append("email pattern")
                    break

        # SO_Sale_ID / SO_Sale_Name pair
        if "_id" in cname.lower() or "_name" in cname.lower():
            bonus += 0.1
            for other in all_cols:
                oname = other.get("name", "").lower()
                prefix = cname.lower().replace("_id", "").replace("_name", "").replace("so_", "")
                if prefix and prefix in oname and oname != cname.lower():
                    bonus += 0.1
                    evidence.append(f"paired with {oname}")

        # Low cardinality compared to rows = likely staff list
        if dtype in ("integer", "numeric") and num_rows > 0:
            ratio = unique_count / num_rows
            if ratio < 0.01:  # < 1% unique = staff list
                bonus += 0.15
                evidence.append(f"low cardinality ratio ({ratio:.3f})")

    # ── order role ────────────────────────────────────────────────────────
    elif role == "order":
        # order_id / order_number pattern
        if "_id" in cname.lower() or "_number" in cname.lower() or "_no" in cname.lower():
            bonus += 0.15
            evidence.append("id/number pattern")

        if dtype in ("integer", "numeric") and unique_count > 100:
            bonus += 0.1
            evidence.append(f"unique orders ({unique_count})")

        # numeric IDs with medium cardinality
        if dtype in ("integer", "numeric") and 100 < unique_count < 100000:
            bonus += 0.1

    # ── product role ──────────────────────────────────────────────────────
    elif role == "product":
        cname_lower = cname.lower()

        # part_description / product_name / item_name / description — these are the
        # human-readable name/label of a product and MUST be in name_columns
        _description_name_patterns = [
            "description", "desc", "_name", "_name", "product_name",
            "item_name", "part_name", "goods_name", "sku_name",
        ]
        for pat in _description_name_patterns:
            if pat in cname_lower:
                bonus += 0.3
                evidence.append(f"description/name pattern '{pat}'")
                break

        # part_id / part_number / part_code — these are identifier columns
        _id_code_patterns = [
            "part_id", "product_id", "item_id", "sku_id",
            "part_number", "product_number", "item_number", "sku",
            "part_code", "product_code", "item_code",
        ]
        for pat in _id_code_patterns:
            if pat in cname_lower:
                bonus += 0.1
                evidence.append(f"id/code pattern '{pat}'")
                break

        # prefix patterns
        if any(p in cname_lower for p in ["part_", "_part", "product_", "item_", "_item"]):
            bonus += 0.2
            evidence.append("product prefix pattern")

        # high cardinality = product
        if unique_count > 1000:
            bonus += 0.1
            evidence.append(f"high cardinality ({unique_count})")

    # ── brand role ────────────────────────────────────────────────────────
    elif role == "brand":
        # brand_name contains brand keyword
        if "brand" in cname.lower():
            bonus += 0.2
            evidence.append("contains 'brand'")

        # medium cardinality (not as many brands as products)
        if 5 < unique_count < 500:
            bonus += 0.1
            evidence.append(f"medium cardinality ({unique_count})")

        # high null percent often means brand is optional
        if 30 < null_percent < 90:
            bonus += 0.05
            evidence.append(f"partial null ({null_percent}%)")

    # ── category role ─────────────────────────────────────────────────────
    elif role == "category":
        # category hierarchy patterns
        if any(p in cname.lower() for p in ["category", "level", "_lvl", "leaf", "root", "danhmuc", "phanloai"]):
            bonus += 0.25
            evidence.append("category keyword")

        # low-medium cardinality = category (not too few, not too many)
        if 3 < unique_count < 2000:
            bonus += 0.1
            evidence.append(f"category cardinality ({unique_count})")

        # level1/level2 pattern
        import re
        if re.search(r"level[_\s]?[123]", cname.lower()):
            bonus += 0.2
            evidence.append("level pattern")

    # ── revenue role ──────────────────────────────────────────────────────
    elif role == "revenue":
        if dtype not in ("numeric", "float", "integer"):
            return 0.0  # Revenue must be numeric

        bonus += 0.15
        # High values (not unit prices)
        max_val = col.get("max", 0)
        if max_val and float(max_val) > 10000:
            bonus += 0.1
            evidence.append(f"large max value ({max_val})")

        # suffix matching
        name_lower = cname.lower()
        for suffix in _ROLE_NUMERIC_SUFFIXES.get("revenue", []):
            if suffix in name_lower:
                bonus += 0.1
                evidence.append(f"matches '{suffix}'")
                break

    # ── quantity_sold role ────────────────────────────────────────────────
    elif role == "quantity_sold":
        # NEVER score status-like columns as quantity
        cname_lower = cname.lower()
        _status_indicators = [
            "status", "_status", "line_status", "trang_thai",
            "docstatus", "state", "_state", "flag", "is_",
        ]
        if any(ind in cname_lower for ind in _status_indicators):
            return 0.0  # Status columns are NOT quantities

        if dtype not in ("numeric", "float", "integer"):
            return 0.0

        bonus += 0.1

        # suffix matching
        name_lower = cname.lower()
        for suffix in _ROLE_NUMERIC_SUFFIXES.get("quantity_sold", []):
            if suffix in name_lower:
                bonus += 0.1
                evidence.append(f"matches '{suffix}'")
                break

        # positive values only
        min_val = col.get("min", 0)
        if min_val is not None and float(min_val) >= 0:
            bonus += 0.05

        # reasonable range (not too small like price, not too large like total)
        max_val = col.get("max", 0)
        if max_val:
            mv = float(max_val)
            if 1 <= mv <= 1000000:  # quantity typically in this range
                bonus += 0.1
                evidence.append("quantity range")

    # ── date role ──────────────────────────────────────────────────────────
    elif role == "date":
        if dtype != "timestamp":
            # Check if name suggests date
            name_lower = cname.lower()
            has_date_keyword = any(kw in name_lower for kw in _ROLE_KEYWORDS["date"])
            if not has_date_keyword:
                return 0.0
            bonus += 0.2  # text column that looks like date
        else:
            bonus += 0.3
            evidence.append("timestamp type")

    final_score = min(1.0, keyword_score + bonus)
    return final_score


def infer_semantic_roles(profile: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Infer semantic roles for all columns in a schema profile.

    This is table-agnostic — it uses only column names, types, and statistics
    to determine business roles without any hardcoded table-specific logic.

    Args:
        profile: Schema profile dict from excel_analyzer (must contain 'columns'
                 and 'num_rows'). May optionally contain 'semantic_roles' already.
        force: If True, re-infer even if semantic_roles already exist.
               Use for schema migrations / re-analysis.

    Returns:
        Dict mapping role names to role definitions:
        {
            "customer": {
                "id_columns": [...],
                "name_columns": [...],
                "confidence": 0.0-1.0,
                "evidence": [...]
            },
            ...
        }
    """
    # Skip if already inferred (unless force=True)
    if profile.get("semantic_roles") and not force:
        return profile["semantic_roles"]

    columns = profile.get("columns", [])
    num_rows = profile.get("num_rows", 0)

    # Inject num_rows into columns for scoring
    for col in columns:
        col["_num_rows"] = num_rows

    # Score each column against each role
    role_scores: dict[str, list[tuple[str, float]]] = {role: [] for role in _ROLE_KEYWORDS}

    for col in columns:
        cname = col.get("name", "")
        for role in _ROLE_KEYWORDS:
            score = _score_column_for_role(col, role, columns)
            if score > 0.1:
                role_scores[role].append((cname, score))

    # ── Resolve disputed columns: each column -> ONE best role ─────────────────
    # Step 1: Find best score per (column, role) pair
    col_best_role: dict[str, tuple[str, float]] = {}
    for role, candidates in role_scores.items():
        for cname, score in candidates:
            if cname not in col_best_role or score > col_best_role[cname][1]:
                col_best_role[cname] = (role, score)

    # Step 2: Re-build role_scores so each column appears only in its best role
    resolved_scores: dict[str, list[tuple[str, float]]] = {role: [] for role in _ROLE_KEYWORDS}
    for cname, (best_role, best_score) in col_best_role.items():
        resolved_scores[best_role].append((cname, best_score))

    role_scores = resolved_scores

    # Build result per role
    result: dict[str, Any] = {}
    all_inferred_columns: set[str] = set()

    for role, candidates in role_scores.items():
        if not candidates:
            continue

        # Sort by score descending
        candidates.sort(key=lambda x: x[1], reverse=True)
        top_score = candidates[0][1]

        # Only include if confident enough
        if top_score < 0.3:
            continue

        # Separate id vs name columns
        id_cols = []
        name_cols = []
        code_cols = []
        metric_cols = []
        date_cols = []
        other_cols = []

        for cname, score in candidates:
            cname_lower = cname.lower()
            if role in ("customer", "salesperson", "product", "brand", "order"):
                if "_id" in cname_lower and "_name" not in cname_lower and "_code" not in cname_lower:
                    id_cols.append(cname)
                elif "_code" in cname_lower or "_no" in cname_lower:
                    code_cols.append(cname)
                elif "_name" in cname_lower:
                    name_cols.append(cname)
                elif role == "product" and any(
                    p in cname_lower for p in ["_desc", "description", "product_name", "item_name", "part_name"]
                ):
                    name_cols.append(cname)
                else:
                    other_cols.append(cname)
            elif role in ("revenue", "quantity_sold"):
                metric_cols.append(cname)
            elif role == "date":
                date_cols.append(cname)
            else:
                other_cols.append(cname)

            all_inferred_columns.add(cname)

        result[role] = {
            "id_columns": id_cols[:3],        # Top 3 id columns
            "name_columns": name_cols[:3],     # Top 3 name columns
            "code_columns": code_cols[:3],     # Top 3 code columns
            "metric_columns": metric_cols[:3],# Top 3 metric columns
            "date_columns": date_cols[:3],     # Top 3 date columns
            "columns": [c[0] for c in candidates[:5]],  # All matched columns
            "confidence": round(top_score, 3),
            "evidence": [],
        }

    # ── Resolve date priority ────────────────────────────────────────────
    if "date" in result:
        date_cols_all = result["date"].get("date_columns", [])
        if date_cols_all:
            # Pick the highest priority date column
            best_date = None
            best_priority = -1
            for dc in date_cols_all:
                dc_lower = dc.lower()
                for i, pattern in enumerate(_DATE_PRIORITY):
                    if pattern in dc_lower:
                        if i < best_priority or best_date is None:
                            best_priority = i
                            best_date = dc
                        break

            if best_date:
                result["date"]["primary_date_column"] = best_date
                result["date"]["date_priority"] = best_priority

    # ── Cross-role disambiguation: pick one revenue column ──────────────
    if "revenue" in result:
        metric_cols = result["revenue"].get("metric_columns", [])
        if len(metric_cols) > 1:
            # Prefer "total" column
            for mc in metric_cols:
                if "total" in mc.lower():
                    result["revenue"]["preferred_column"] = mc
                    break
            if "preferred_column" not in result["revenue"]:
                # Pick the one with highest max value
                best = None
                best_max = 0
                for col in columns:
                    if col.get("name") in metric_cols:
                        mv = col.get("max", 0) or 0
                        if float(mv) > best_max:
                            best_max = float(mv)
                            best = col.get("name")
                if best:
                    result["revenue"]["preferred_column"] = best

    # ── Cross-role disambiguation: pick one quantity column ─────────────
    if "quantity_sold" in result:
        metric_cols = result["quantity_sold"].get("metric_columns", [])
        if len(metric_cols) > 1:
            # Prefer "quantity" column
            for mc in metric_cols:
                if "quantity" in mc.lower() or mc.lower() == "qty":
                    result["quantity_sold"]["preferred_column"] = mc
                    break
            if "preferred_column" not in result["quantity_sold"]:
                result["quantity_sold"]["preferred_column"] = metric_cols[0]

    return result


def get_role_for_question(question: str) -> str | None:
    """Map a question keyword to the most likely semantic role.

    Returns the role name (e.g. 'customer', 'revenue') or None if unclear.
    """
    q = question.lower()

    # customer
    if any(kw in q for kw in [
        "khách hàng", "khach hang", "customer", "client", "buyer",
        "công ty", "cong ty", "organization", "company",
        "người mua", "nguoi mua", "doanh nghiệp", "doanh nghiep",
    ]):
        return "customer"

    # salesperson
    if any(kw in q for kw in [
        "sale", "nhân viên", "nhan vien", "sale person", "salesperson",
        "người bán", "nguoi ban", "seller", "employee", "staff",
        "sale rep", "sales rep", "nv bán hàng", "nvbh",
    ]):
        return "salesperson"

    # order
    if any(kw in q for kw in [
        "đơn hàng", "don hang", "order", "invoice", "hóa đơn", "hoa don",
    ]):
        return "order"

    # product
    if any(kw in q for kw in [
        "sản phẩm", "san pham", "product", "item", "hàng hóa", "hang hoa",
        "vật tư", "vat tu", "mat hàng", "mat hang",
    ]):
        return "product"

    # brand
    if any(kw in q for kw in [
        "thương hiệu", "thuong hieu", "brand", "hãng", "hang",
    ]):
        return "brand"

    # category
    if any(kw in q for kw in [
        "danh mục", "danh muc", "category", "loại", "loai", "phân loại", "phan loai",
        "nhóm", "nhom", "cấp", "cap",
    ]):
        return "category"

    # revenue
    if any(kw in q for kw in [
        "doanh thu", "doanh thu", "revenue", "tổng tiền", "tong tien",
        "giá trị", "gia tri", "thành tiền", "thanh tien", "thu nhập",
    ]):
        return "revenue"

    # quantity
    if any(kw in q for kw in [
        "số lượng", "so luong", "quantity", "qty", "bán ra", "ban ra",
        "xuất kho", "xuat kho", "mua vào", "mua vao",
    ]):
        return "quantity_sold"

    return None
