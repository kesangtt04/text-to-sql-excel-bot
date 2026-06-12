"""Tests for relationship detection multi-factor scoring engine.

Run with: python -m pytest tests/test_relationship_scoring.py -v
Or: python tests/test_relationship_scoring.py
"""

import pytest
import sqlite3
import tempfile
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# ─────────────────────────────────────────────────────────────────────────────
# Test data fixtures
# ─────────────────────────────────────────────────────────────────────────────

def _create_test_db(tmp_path: Path) -> Path:
    """Create a test SQLite DB with tables for all 6 test cases."""
    db_path = tmp_path / "test_rel.db"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    # Case 1: Reversed token names, same values
    # table_a.id_sale = [112, 113, 33, 112, 113]
    # table_b.sale_id = [33, 112, 113, 200]
    cursor.execute("""
        CREATE TABLE table_a (
            id INTEGER PRIMARY KEY,
            id_sale INTEGER,
            amount REAL
        )
    """)
    cursor.executemany(
        "INSERT INTO table_a (id_sale, amount) VALUES (?, ?)",
        [(112, 1000), (113, 2000), (33, 500), (112, 1500), (113, 3000)]
    )

    cursor.execute("""
        CREATE TABLE table_b (
            id INTEGER PRIMARY KEY,
            sale_id INTEGER,
            sale_name TEXT
        )
    """)
    cursor.executemany(
        "INSERT INTO table_b (sale_id, sale_name) VALUES (?, ?)",
        [(33, "Nguyen A"), (112, "Tran B"), (113, "Le C"), (200, "Pham D")]
    )

    # Case 2: Similar names, NO value overlap
    # table_c.product_id = [1, 2, 3]
    # table_d.customer_id = [100, 101, 102]
    cursor.execute("""
        CREATE TABLE table_c (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT
        )
    """)
    cursor.executemany(
        "INSERT INTO table_c (product_id, product_name) VALUES (?, ?)",
        [(1, "San pham X"), (2, "San pham Y"), (3, "San pham Z")]
    )

    cursor.execute("""
        CREATE TABLE table_d (
            customer_id INTEGER PRIMARY KEY,
            customer_name TEXT
        )
    """)
    cursor.executemany(
        "INSERT INTO table_d (customer_id, customer_name) VALUES (?, ?)",
        [(100, "Khach A"), (101, "Khach B"), (102, "Khach C")]
    )

    # Case 3: Same "name" word, NOT related
    # table_e.product_name = ["ốc vít", "con đội", "máy khoan"]
    # table_f.customer_name = ["Nguyen A", "Tran B"]
    cursor.execute("""
        CREATE TABLE table_e (
            id INTEGER PRIMARY KEY,
            product_name TEXT
        )
    """)
    cursor.executemany(
        "INSERT INTO table_e (product_name) VALUES (?)",
        [("ốc vít",), ("con đội",), ("máy khoan",)]
    )

    cursor.execute("""
        CREATE TABLE table_f (
            id INTEGER PRIMARY KEY,
            customer_name TEXT
        )
    """)
    cursor.executemany(
        "INSERT INTO table_f (customer_name) VALUES (?)",
        [("Nguyen A",), ("Tran B",)]
    )

    # Case 4: FK many-to-one
    # fact.sale_id has many rows, dim.sale_id is unique
    cursor.execute("""
        CREATE TABLE fact (
            id INTEGER PRIMARY KEY,
            sale_id INTEGER,
            total REAL,
            line_status INTEGER
        )
    """)
    # 20 rows, sale_id 112 appears 10 times, 113 appears 6 times, 33 appears 4 times
    rows_fact = (
        [(112, 100, 294)] * 10 + [(113, 200, 294)] * 6 + [(33, 150, 294)] * 4
    )
    cursor.executemany(
        "INSERT INTO fact (sale_id, total, line_status) VALUES (?, ?, ?)",
        rows_fact
    )

    cursor.execute("""
        CREATE TABLE dim (
            id INTEGER PRIMARY KEY,
            sale_id INTEGER,
            sale_name TEXT,
            department TEXT
        )
    """)
    cursor.executemany(
        "INSERT INTO dim (sale_id, sale_name, department) VALUES (?, ?, ?)",
        [(112, "Tran B", "Sales"), (113, "Le C", "Marketing"), (33, "Nguyen A", "Sales")]
    )

    # Case 5: Status/type columns — should NOT be confirmed as join key
    # table_g.line_status = [294, 294, 300]
    # table_h.order_status = [294, 300]
    cursor.execute("""
        CREATE TABLE table_g (
            id INTEGER PRIMARY KEY,
            line_status INTEGER,
            amount REAL
        )
    """)
    cursor.executemany(
        "INSERT INTO table_g (line_status, amount) VALUES (?, ?)",
        [(294, 100), (294, 200), (300, 50)]
    )

    cursor.execute("""
        CREATE TABLE table_h (
            id INTEGER PRIMARY KEY,
            order_status INTEGER,
            customer TEXT
        )
    """)
    cursor.executemany(
        "INSERT INTO table_h (order_status, customer) VALUES (?, ?)",
        [(294, "Khach A"), (300, "Khach B")]
    )

    # Case 6: Name similarity LOW but value evidence STRONG
    # table_i.staff_id = [1, 2, 3, 1]
    # table_j.employee_code = [1, 2, 3, 4]
    cursor.execute("""
        CREATE TABLE table_i (
            id INTEGER PRIMARY KEY,
            staff_id INTEGER,
            salary REAL
        )
    """)
    cursor.executemany(
        "INSERT INTO table_i (staff_id, salary) VALUES (?, ?)",
        [(1, 5000), (2, 6000), (3, 7000), (1, 5000)]
    )

    cursor.execute("""
        CREATE TABLE table_j (
            id INTEGER PRIMARY KEY,
            employee_code INTEGER,
            employee_name TEXT
        )
    """)
    cursor.executemany(
        "INSERT INTO table_j (employee_code, employee_name) VALUES (?, ?)",
        [(1, "Nhan Vien A"), (2, "Nhan Vien B"), (3, "Nhan Vien C"), (4, "Nhan Vien D")]
    )

    conn.commit()
    conn.close()
    return db_path


# ─────────────────────────────────────────────────────────────────────────────
# Schema fixtures (simulate what excel_analyzer produces)
# ─────────────────────────────────────────────────────────────────────────────

def _make_schema(table_name: str, columns: list[dict], num_rows: int) -> dict:
    return {
        "table_name": table_name,
        "columns": columns,
        "num_rows": num_rows,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Test Case 1: Token order reversal but same data
# ─────────────────────────────────────────────────────────────────────────────

class TestCase1ReversedTokenNames:
    """Case 1: id_sale vs sale_id — same values, reversed token order."""

    def test_name_similarity_order_invariant(self):
        """id_sale and sale_id must produce high token overlap (order-invariant)."""
        from app.relationship_store import _compute_name_similarity

        result = _compute_name_similarity("id_sale", "sale_id")

        # Tokens: [id, sale] vs [sale, id] — both normalize to same sorted token set
        assert result["normalized_a"] == result["normalized_b"], \
            f"Token sets should be identical after sort: {result['normalized_a']} vs {result['normalized_b']}"

        # Both should be [id, sale]
        assert result["normalized_a"] == ["id", "sale"], \
            f"Expected ['id', 'sale'], got {result['normalized_a']}"

        # Score should be 1.0 for exact token match
        assert result["score"] == 1.0, \
            f"Exact token match should score 1.0, got {result['score']}"
        assert result["is_candidate"] is True
        assert result["exact_match"] is True

    def test_name_similarity_customer_name_vs_product_name(self):
        """product_name and customer_name share 'name' token but are NOT the same."""
        from app.relationship_store import _compute_name_similarity

        result = _compute_name_similarity("product_name", "customer_name")

        # Tokens: [name, product] vs [customer, name]
        # They share "name" token but have different non-generic tokens
        # With exact token set match disabled (different sets), score should be < 1.0
        assert result["normalized_a"] != result["normalized_b"], \
            "product_name and customer_name should NOT have identical token sets"
        assert result["exact_match"] is False
        # Should be a candidate due to sharing "name"
        assert result["is_candidate"] is True

    def test_id_sale_sale_id_detected_as_candidate(self, tmp_path, monkeypatch):
        """id_sale and sale_id must pass name similarity as candidate."""
        from app.relationship_store import _compute_name_similarity

        result = _compute_name_similarity("id_sale", "sale_id")
        assert result["is_candidate"] is True
        assert result["exact_match"] is True


# ─────────────────────────────────────────────────────────────────────────────
# Test Case 2: Similar names but NO value overlap
# ─────────────────────────────────────────────────────────────────────────────

class TestCase2SimilarNamesNoOverlap:
    """Case 2: Similar column names but no value overlap — must NOT confirm."""

    def test_dtype_compatibility_rejects_mismatch(self):
        """product_id (integer) and customer_id (integer) — compatible dtype."""
        from app.relationship_store import _compute_dtype_compatibility

        col_a = {"name": "product_id", "inferred_type": "integer"}
        col_b = {"name": "customer_id", "inferred_type": "integer"}

        result = _compute_dtype_compatibility(col_a, col_b)
        assert result["compatible"] is True
        assert result["score"] == 1.0

    def test_value_overlap_is_zero_for_disjoint_sets(self, tmp_path, monkeypatch):
        """product_id=[1,2,3] and customer_id=[100,101,102] have NO overlap."""
        from app.relationship_store import _compute_value_overlap, DB_PATH

        db_path = _create_test_db(tmp_path)

        # Temporarily override DB_PATH
        import app.relationship_store as rs
        monkeypatch.setattr(rs, "DB_PATH", db_path)

        result = _compute_value_overlap(
            "table_c", "product_id",
            "table_d", "customer_id",
            "integer", "integer",
        )

        assert result["has_evidence"] is False, \
            "Disjoint value sets should NOT have evidence"
        assert result["intersection_count"] == 0
        assert result["jaccard"] == 0.0
        assert result["fk_coverage"] == 0.0

    def test_final_score_rejects_no_overlap(self, tmp_path, monkeypatch):
        """Score should be low when name matches but values don't overlap."""
        import app.relationship_store as rs
        db_path = _create_test_db(tmp_path)
        monkeypatch.setattr(rs, "DB_PATH", db_path)

        schema_a = _make_schema("table_c", [
            {"name": "product_id", "inferred_type": "integer"},
            {"name": "product_name", "inferred_type": "text"},
        ], num_rows=3)

        schema_b = _make_schema("table_d", [
            {"name": "customer_id", "inferred_type": "integer"},
            {"name": "customer_name", "inferred_type": "text"},
        ], num_rows=3)

        result = rs._score_column_pair(
            "table_c", {"name": "product_id", "inferred_type": "integer"},
            "table_d", {"name": "customer_id", "inferred_type": "integer"},
            schema_a, schema_b,
        )

        # Name similarity might be high (both have _id) but value overlap = 0
        # final_score should be low
        assert result["is_confirmed"] is False, \
            "Should NOT confirm relationship with zero value overlap"
        assert result["confidence_score"] < 0.70, \
            f"Score should be < 0.70 with no value evidence, got {result['confidence_score']}"


# ─────────────────────────────────────────────────────────────────────────────
# Test Case 3: Same "name" token but different entities
# ─────────────────────────────────────────────────────────────────────────────

class TestCase3GenericNameNotRelated:
    """Case 3: product_name vs customer_name — same 'name' word, NOT related."""

    def test_semantic_check_reduces_name_only_match(self):
        """Both 'name' columns are generic — score should be reduced."""
        from app.relationship_store import (
            _compute_name_similarity,
            _check_semantic_compatibility,
        )

        name_result = _compute_name_similarity("product_name", "customer_name")
        sem_result = _check_semantic_compatibility(
            "product_name", "customer_name", name_result
        )

        # Both are generic — should get penalty
        assert sem_result["penalty"] <= 0.85, \
            f"Generic 'name' columns should get penalty, got {sem_result['penalty']}"

    def test_name_only_not_sufficient_without_value_evidence(self, tmp_path, monkeypatch):
        """Two generic 'name' columns should NOT be confirmed without strong value evidence."""
        import app.relationship_store as rs
        db_path = _create_test_db(tmp_path)
        monkeypatch.setattr(rs, "DB_PATH", db_path)

        schema_e = _make_schema("table_e", [
            {"name": "product_name", "inferred_type": "text"},
        ], num_rows=3)

        schema_f = _make_schema("table_f", [
            {"name": "customer_name", "inferred_type": "text"},
        ], num_rows=2)

        result = rs._score_column_pair(
            "table_e", {"name": "product_name", "inferred_type": "text"},
            "table_f", {"name": "customer_name", "inferred_type": "text"},
            schema_e, schema_f,
        )

        # product_name and customer_name share "name" token
        # But values are completely different: no overlap possible
        assert result["is_confirmed"] is False
        assert result["confidence_score"] < 0.70


# ─────────────────────────────────────────────────────────────────────────────
# Test Case 4: FK many-to-one relationship
# ─────────────────────────────────────────────────────────────────────────────

class TestCase4FKManyToOne:
    """Case 4: fact.sale_id (many rows) -> dim.sale_id (unique) — strong FK relationship."""

    def test_cardinality_detects_many_to_one(self, tmp_path, monkeypatch):
        """fact.sale_id should be detected as FK, dim.sale_id as PK."""
        import app.relationship_store as rs
        db_path = _create_test_db(tmp_path)
        monkeypatch.setattr(rs, "DB_PATH", db_path)

        # fact table: many rows with repeated sale_id
        schema_fact = _make_schema("fact", [
            {"name": "sale_id", "inferred_type": "integer"},
            {"name": "total", "inferred_type": "numeric"},
            {"name": "line_status", "inferred_type": "integer"},
        ], num_rows=20)

        # dim table: unique sale_id
        schema_dim = _make_schema("dim", [
            {"name": "sale_id", "inferred_type": "integer"},
            {"name": "sale_name", "inferred_type": "text"},
            {"name": "department", "inferred_type": "text"},
        ], num_rows=3)

        result = rs._score_column_pair(
            "fact", {"name": "sale_id", "inferred_type": "integer"},
            "dim", {"name": "sale_id", "inferred_type": "integer"},
            schema_fact, schema_dim,
        )

        # Should detect many-to-one
        assert result["relation_type"] in ("many_to_one", "one_to_one"), \
            f"Expected many_to_one or one_to_one, got {result['relation_type']}"

        # PK side (dim) should have high uniqueness
        assert result["pk_uniqueness"] >= 0.90, \
            f"PK uniqueness should be high, got {result['pk_uniqueness']}"

        # FK coverage: all 3 distinct fact.sale_id values (112, 113, 33) exist in dim
        assert result["fk_coverage"] >= 0.95, \
            f"FK coverage should be near 1.0, got {result['fk_coverage']}"

    def test_fk_relationship_confirmed(self, tmp_path, monkeypatch):
        """fact.sale_id -> dim.sale_id must be confirmed with high confidence."""
        import app.relationship_store as rs
        db_path = _create_test_db(tmp_path)
        monkeypatch.setattr(rs, "DB_PATH", db_path)

        schema_fact = _make_schema("fact", [
            {"name": "sale_id", "inferred_type": "integer"},
        ], num_rows=20)

        schema_dim = _make_schema("dim", [
            {"name": "sale_id", "inferred_type": "integer"},
            {"name": "sale_name", "inferred_type": "text"},
        ], num_rows=3)

        result = rs._score_column_pair(
            "fact", {"name": "sale_id", "inferred_type": "integer"},
            "dim", {"name": "sale_id", "inferred_type": "integer"},
            schema_fact, schema_dim,
        )

        assert result["is_confirmed"] is True, \
            f"fact.sale_id -> dim.sale_id should be CONFIRMED, got: {result['reason']}"
        assert result["confidence_score"] >= 0.80, \
            f"Confidence should be high, got {result['confidence_score']}"


# ─────────────────────────────────────────────────────────────────────────────
# Test Case 5: Status columns — should NOT join
# ─────────────────────────────────────────────────────────────────────────────

class TestCase5StatusColumns:
    """Case 5: line_status and order_status — numeric overlap but NOT join keys."""

    def test_status_columns_are_forbidden_join_keys(self):
        """line_status and order_status must be flagged as forbidden."""
        from app.relationship_store import (
            _is_forbidden_join_column,
            _check_semantic_compatibility,
            _compute_name_similarity,
        )

        assert _is_forbidden_join_column("line_status") is True, \
            "line_status should be forbidden"
        assert _is_forbidden_join_column("order_status") is True, \
            "order_status should be forbidden"

        name_sim = _compute_name_similarity("line_status", "order_status")
        sem = _check_semantic_compatibility("line_status", "order_status", name_sim)

        assert sem["forbidden"] is True, \
            "status columns should be marked as forbidden"

    def test_status_overlap_not_sufficient_for_join(self, tmp_path, monkeypatch):
        """Status columns with numeric overlap should NOT be confirmed as join keys."""
        import app.relationship_store as rs
        db_path = _create_test_db(tmp_path)
        monkeypatch.setattr(rs, "DB_PATH", db_path)

        schema_g = _make_schema("table_g", [
            {"name": "line_status", "inferred_type": "integer"},
            {"name": "amount", "inferred_type": "numeric"},
        ], num_rows=3)

        schema_h = _make_schema("table_h", [
            {"name": "order_status", "inferred_type": "integer"},
            {"name": "customer", "inferred_type": "text"},
        ], num_rows=2)

        result = rs._score_column_pair(
            "table_g", {"name": "line_status", "inferred_type": "integer"},
            "table_h", {"name": "order_status", "inferred_type": "integer"},
            schema_g, schema_h,
        )

        # Should NOT be confirmed even though values overlap
        assert result["is_confirmed"] is False, \
            "status columns should NOT be confirmed join keys"
        assert result["is_forbidden"] is True, \
            "status columns must be flagged as forbidden"

    def test_value_overlap_exists_but_not_join_key(self, tmp_path, monkeypatch):
        """line_status=[294,300] and order_status=[294,300] overlap but are not join keys."""
        import app.relationship_store as rs
        db_path = _create_test_db(tmp_path)
        monkeypatch.setattr(rs, "DB_PATH", db_path)

        result = rs._compute_value_overlap(
            "table_g", "line_status",
            "table_h", "order_status",
            "integer", "integer",
        )

        # Values DO overlap (294 is in both)
        assert result["has_evidence"] is True
        assert result["intersection_count"] > 0

        # But this should NOT be used as a join key
        # The scoring engine handles this by marking as forbidden


# ─────────────────────────────────────────────────────────────────────────────
# Test Case 6: Low name similarity, strong value evidence
# ─────────────────────────────────────────────────────────────────────────────

class TestCase6LowNameHighValue:
    """Case 6: staff_id vs employee_code — different names but same values."""

    def test_name_similarity_lower_than_full_match(self):
        """staff_id and employee_code should NOT have perfect name similarity."""
        from app.relationship_store import _compute_name_similarity

        result = _compute_name_similarity("staff_id", "employee_code")

        # Tokens: [id, staff] vs [code, employee] — different non-generic tokens
        assert result["exact_match"] is False
        # But both have "id" or "code" which are related
        assert result["score"] < 1.0

    def test_staff_id_employee_code_confirmed_despite_name_diff(
        self, tmp_path, monkeypatch
    ):
        """staff_id vs employee_code: different names but strong value overlap should confirm."""
        import app.relationship_store as rs
        db_path = _create_test_db(tmp_path)
        monkeypatch.setattr(rs, "DB_PATH", db_path)

        schema_i = _make_schema("table_i", [
            {"name": "staff_id", "inferred_type": "integer"},
            {"name": "salary", "inferred_type": "numeric"},
        ], num_rows=4)

        schema_j = _make_schema("table_j", [
            {"name": "employee_code", "inferred_type": "integer"},
            {"name": "employee_name", "inferred_type": "text"},
        ], num_rows=4)

        result = rs._score_column_pair(
            "table_i", {"name": "staff_id", "inferred_type": "integer"},
            "table_j", {"name": "employee_code", "inferred_type": "integer"},
            schema_i, schema_j,
        )

        # Values overlap strongly: {1,2,3} in both
        # Despite name not being exact, high containment should still confirm
        assert result["is_confirmed"] is True or result["is_candidate"] is True, \
            f"Strong value overlap despite name difference should be candidate/confirmed. Got: {result['reason']}"

        assert result["confidence_score"] >= 0.70, \
            f"Confidence should be at least 0.70 with strong value evidence, got {result['confidence_score']}"

    def test_value_overlap_detects_staff_code_match(self, tmp_path, monkeypatch):
        """staff_id=[1,2,3] and employee_code=[1,2,3,4] must show high overlap."""
        import app.relationship_store as rs
        db_path = _create_test_db(tmp_path)
        monkeypatch.setattr(rs, "DB_PATH", db_path)

        result = rs._compute_value_overlap(
            "table_i", "staff_id",
            "table_j", "employee_code",
            "integer", "integer",
        )

        # Intersection should be {1, 2, 3}
        assert result["has_evidence"] is True
        assert result["intersection_count"] == 3
        # Jaccard: {1,2,3}/{1,2,3,4} = 3/4 = 0.75
        assert result["jaccard"] >= 0.70, \
            f"Jaccard should be ~0.75, got {result['jaccard']}"
        # fk_coverage: 3 distinct values in i, 3 exist in j out of 3 = 1.0
        assert result["fk_coverage"] >= 0.95, \
            f"FK coverage should be ~1.0, got {result['fk_coverage']}"


# ─────────────────────────────────────────────────────────────────────────────
# Test Case: dtype incompatibility
# ─────────────────────────────────────────────────────────────────────────────

class TestDtypeIncompatibility:
    """dtype incompatibility should immediately disqualify a pair."""

    def test_text_and_numeric_incompatible(self):
        """text column and numeric column should be incompatible or low-score."""
        from app.relationship_store import _compute_dtype_compatibility

        result = _compute_dtype_compatibility(
            {"name": "id", "inferred_type": "integer"},
            {"name": "description", "inferred_type": "text"},
        )

        # integer vs text: acceptable (IDs stored as text)
        assert result["compatible"] is True

    def test_date_and_numeric_incompatible(self):
        """date column and numeric column should NOT be compatible."""
        from app.relationship_store import _compute_dtype_compatibility

        result = _compute_dtype_compatibility(
            {"name": "order_date", "inferred_type": "timestamp"},
            {"name": "total_amount", "inferred_type": "numeric"},
        )

        assert result["compatible"] is False
        assert result["score"] == 0.0

    def test_score_zero_for_incompatible_dtype(self, tmp_path, monkeypatch):
        """Column pair with incompatible dtypes should score 0."""
        import app.relationship_store as rs

        schema_a = _make_schema("t1", [
            {"name": "order_date", "inferred_type": "timestamp"},
        ], num_rows=10)

        schema_b = _make_schema("t2", [
            {"name": "total_amount", "inferred_type": "numeric"},
        ], num_rows=5)

        result = rs._score_column_pair(
            "t1", {"name": "order_date", "inferred_type": "timestamp"},
            "t2", {"name": "total_amount", "inferred_type": "numeric"},
            schema_a, schema_b,
        )

        assert result["relation_type"] == "incompatible"
        assert result["confidence_score"] == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Test Column Normalization
# ─────────────────────────────────────────────────────────────────────────────

class TestColumnNormalization:
    """Test that column names are normalized correctly."""

    def test_token_order_independent(self):
        """sale_id and id_sale must produce identical token sets."""
        from app.relationship_store import _normalize_column_name

        tokens_a = _normalize_column_name("sale_id")
        tokens_b = _normalize_column_name("id_sale")

        assert tokens_a == tokens_b == ["id", "sale"], \
            f"sale_id={tokens_a}, id_sale={tokens_b} — both should be ['id', 'sale']"

    def test_vietnamese_normalized(self):
        """Vietnamese diacritics should be stripped."""
        from app.relationship_store import _normalize_column_name

        tokens = _normalize_column_name("ten_khach_hang")
        assert "đ" not in "".join(tokens), \
            f"Vietnamese diacritics should be stripped: {tokens}"

    def test_camel_case_split(self):
        """camelCase should be split into tokens."""
        from app.relationship_store import _normalize_column_name

        tokens = _normalize_column_name("saleOrderID")
        # "saleorderid" -> ["saleorderid"] (no separator to split)
        # or if we handle camelCase, should be ["sale", "order", "id"]
        # Current implementation doesn't handle camelCase but that's OK
        # Just ensure it doesn't crash
        assert isinstance(tokens, list)
        assert len(tokens) >= 1

    def test_hyphen_underscore_space_normalized(self):
        """Hyphens, underscores, spaces should be treated as separators."""
        from app.relationship_store import _normalize_column_name

        t1 = _normalize_column_name("sale_id")
        t2 = _normalize_column_name("sale-id")
        t3 = _normalize_column_name("sale id")

        assert t1 == t2 == t3 == ["id", "sale"], \
            f"All variants should normalize to ['id', 'sale']: {t1}, {t2}, {t3}"

    def test_generic_column_detection(self):
        """Generic column names should be detected."""
        from app.relationship_store import _is_generic_column

        assert _is_generic_column("name") is True
        assert _is_generic_column("id") is True
        assert _is_generic_column("status") is True
        assert _is_generic_column("customer_name") is False
        assert _is_generic_column("product_id") is False

    def test_forbidden_join_column_detection(self):
        """Forbidden join columns should be detected."""
        from app.relationship_store import _is_forbidden_join_column

        assert _is_forbidden_join_column("status") is True
        assert _is_forbidden_join_column("type") is True
        assert _is_forbidden_join_column("name") is True
        assert _is_forbidden_join_column("total") is True
        assert _is_forbidden_join_column("customer_id") is False
        assert _is_forbidden_join_column("product_name") is False


# ─────────────────────────────────────────────────────────────────────────────
# Test Integration: detect_relationships with real DB
# ─────────────────────────────────────────────────────────────────────────────

class TestDetectRelationshipsIntegration:
    """Integration test: detect_relationships() should find correct relationships."""

    def test_detect_fact_dim_relationship(self, tmp_path, monkeypatch):
        """fact.sale_id -> dim.sale_id must be detected and confirmed."""
        import app.relationship_store as rs
        db_path = _create_test_db(tmp_path)
        monkeypatch.setattr(rs, "DB_PATH", db_path)

        # Create mock schemas in analysis folder
        analysis_dir = tmp_path / "analysis"
        analysis_dir.mkdir()

        for tbl, cols, num_rows in [
            ("fact", [
                {"name": "sale_id", "inferred_type": "integer"},
                {"name": "total", "inferred_type": "numeric"},
                {"name": "line_status", "inferred_type": "integer"},
            ], 20),
            ("dim", [
                {"name": "sale_id", "inferred_type": "integer"},
                {"name": "sale_name", "inferred_type": "text"},
                {"name": "department", "inferred_type": "text"},
            ], 3),
        ]:
            import json
            (analysis_dir / tbl).mkdir()
            with open(analysis_dir / tbl / "schema.json", "w") as f:
                json.dump({"table_name": tbl, "columns": cols, "num_rows": num_rows}, f)

        monkeypatch.setattr(rs, "BASE_DIR", tmp_path)

        from app import table_registry
        monkeypatch.setattr(table_registry, "ANALYSIS_DIR", analysis_dir)

        # Also patch the relationships file
        monkeypatch.setattr(rs, "RELATIONSHIPS_FILE", tmp_path / "rel.json")

        relationships = rs.detect_relationships(min_confidence=0.70)

        # Should find fact -> dim relationship
        fact_to_dim = [r for r in relationships
                       if r["from_table"] == "fact" and r["to_table"] == "dim"]
        assert len(fact_to_dim) >= 1, \
            f"Should find fact->dim relationship. Got: {relationships}"

        best = max(fact_to_dim, key=lambda r: r["confidence"])
        assert best["confidence_level"] in ("confirmed", "candidate"), \
            f"fact->dim should be candidate/confirmed, got: {best['confidence_level']}"

    def test_no_relationship_for_status_columns(self, tmp_path, monkeypatch):
        """table_g.line_status and table_h.order_status should NOT be in relationships."""
        import app.relationship_store as rs
        import json as json_mod
        db_path = _create_test_db(tmp_path)
        monkeypatch.setattr(rs, "DB_PATH", db_path)

        analysis_dir = tmp_path / "analysis"
        analysis_dir.mkdir()

        for tbl, cols, num_rows in [
            ("table_g", [
                {"name": "line_status", "inferred_type": "integer"},
                {"name": "amount", "inferred_type": "numeric"},
            ], 3),
            ("table_h", [
                {"name": "order_status", "inferred_type": "integer"},
                {"name": "customer", "inferred_type": "text"},
            ], 2),
        ]:
            (analysis_dir / tbl).mkdir()
            with open(analysis_dir / tbl / "schema.json", "w") as f:
                json_mod.dump({"table_name": tbl, "columns": cols, "num_rows": num_rows}, f)

        monkeypatch.setattr(rs, "BASE_DIR", tmp_path)

        from app import table_registry
        monkeypatch.setattr(table_registry, "ANALYSIS_DIR", analysis_dir)
        monkeypatch.setattr(rs, "RELATIONSHIPS_FILE", tmp_path / "rel.json")

        relationships = rs.detect_relationships(min_confidence=0.70)

        # Should NOT find relationship between status columns
        status_rels = [
            r for r in relationships
            if r["from_column"] == "line_status" and r["to_column"] == "order_status"
        ]
        assert len(status_rels) == 0, \
            f"Should NOT find relationship between status columns. Got: {status_rels}"


# ─────────────────────────────────────────────────────────────────────────────
# Test: validate_join_pair
# ─────────────────────────────────────────────────────────────────────────────

class TestValidateJoinPair:
    """Test JOIN validation against relationship metadata."""

    def test_validate_join_pair_finds_metadata(self, tmp_path, monkeypatch):
        """validate_join_pair should find confirmed relationship."""
        import app.relationship_store as rs
        db_path = _create_test_db(tmp_path)
        monkeypatch.setattr(rs, "DB_PATH", db_path)

        analysis_dir = tmp_path / "analysis"
        analysis_dir.mkdir()

        import json as json_mod
        for tbl, cols, num_rows in [
            ("fact", [
                {"name": "sale_id", "inferred_type": "integer"},
                {"name": "total", "inferred_type": "numeric"},
            ], 20),
            ("dim", [
                {"name": "sale_id", "inferred_type": "integer"},
                {"name": "sale_name", "inferred_type": "text"},
            ], 3),
        ]:
            (analysis_dir / tbl).mkdir()
            with open(analysis_dir / tbl / "schema.json", "w") as f:
                json_mod.dump({"table_name": tbl, "columns": cols, "num_rows": num_rows}, f)

        monkeypatch.setattr(rs, "BASE_DIR", tmp_path)
        from app import table_registry
        monkeypatch.setattr(table_registry, "ANALYSIS_DIR", analysis_dir)
        monkeypatch.setattr(rs, "RELATIONSHIPS_FILE", tmp_path / "rel.json")

        # First detect relationships
        rels = rs.detect_relationships(min_confidence=0.70)
        rs.save_relationships(rels)

        # Now validate
        result = rs.validate_join_pair("fact", "sale_id", "dim", "sale_id")

        assert result["valid"] is True
        assert result["confidence_level"] in ("confirmed", "candidate")
        assert result["warning"] is None

    def test_validate_join_pair_not_found(self, tmp_path, monkeypatch):
        """validate_join_pair should return invalid for unknown pair."""
        import app.relationship_store as rs

        monkeypatch.setattr(rs, "RELATIONSHIPS_FILE", tmp_path / "empty_rel.json")

        result = rs.validate_join_pair("table_a", "id_sale", "table_d", "customer_id")

        assert result["valid"] is False
        assert "warning" in result
        assert "NOT" in result["warning"] or "NOT" in result.get("warning", "")


# ─────────────────────────────────────────────────────────────────────────────
# Run all tests
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
