import os
import sys

os.environ.setdefault("USE_OPENAI_EMBEDDINGS", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from fastapi.testclient import TestClient

TABLE = "2026_sale_info"


def _main_app():
    import app.teach_db as teach_db

    teach_db._USE_OPENAI_EMBEDDINGS = False
    import app.main as main

    return main


def test_prompt_uses_original_vietnamese_question_and_top5_without_entity_injection(monkeypatch):
    main = _main_app()
    prompts: list[str] = []

    class StubClient:
        model = "stub-model"

        def generate_sql(self, prompt: str) -> str:
            prompts.append(prompt)
            return (
                'WITH sub AS ('
                ' SELECT order_id, MIN(order_date) AS first_date, SUM(total) AS order_total'
                f' FROM "{TABLE}"'
                ' WHERE line_status = 294'
                ' GROUP BY order_id HAVING SUM(total) > 0'
                ' )'
                " SELECT strftime('%Y-%m', first_date) AS thang, SUM(order_total) AS doanh_thu"
                ' FROM sub GROUP BY thang ORDER BY thang;'
            )

    monkeypatch.setattr(main, "get_llm_client", lambda: StubClient())
    client = TestClient(main.app)

    res = client.post(
        "/ask",
        json={"question": "doanh thu qua các tháng", "table": TABLE, "debug": True},
    )
    data = res.json()

    assert res.status_code == 200
    assert data["success"] is True
    assert prompts
    prompt = prompts[0]
    assert "=== CÂU HỎI GỐC TIẾNG VIỆT ===" in prompt
    assert "doanh thu qua các tháng" in prompt
    assert "=== TOP 5 Q&A EXAMPLES (FOR REFERENCE ONLY) ===" in prompt
    assert "Ví dụ 5" in prompt
    assert "Câu hỏi đã dạy:" in prompt
    assert "SQL đã lưu:" in prompt
    assert "MUST USE EXACTLY" not in prompt
    assert "RESOLVED USER VALUES" not in prompt
    assert "organization_name_norm LIKE '%cao thang%'" not in prompt
    assert data["debug"]["prompt_context_summary"]["has_original_question"] is True
    assert data["debug"]["prompt_context_summary"]["entity_resolver_injected_filters"] is False


def test_ask_monthly_revenue_has_no_wrong_entity_filter():
    main = _main_app()
    client = TestClient(main.app)

    res = client.post(
        "/ask",
        json={"question": "doanh thu qua các tháng", "table": TABLE, "debug": True},
    )
    data = res.json()
    sql = data["sql"].lower()

    assert res.status_code == 200
    assert data["success"] is True
    assert data["error"] is None
    assert "organization_name_norm" not in sql
    assert "cao thang" not in sql
    assert "brand_name_norm" not in sql
    assert "leaf_category_name_norm" not in sql
    assert "part_description_norm" not in sql
    assert "strftime('%Y-%m', first_date)" in data["sql"] or "strftime('%Y-%m', order_date)" in data["sql"]
    assert "group by" in sql
    assert data["results"] is not None
    assert data["results"]["row_count"] > 0


def test_ask_monthly_order_count_has_no_wrong_entity_filter():
    main = _main_app()
    client = TestClient(main.app)

    res = client.post(
        "/ask",
        json={"question": "số đơn hàng qua các tháng", "table": TABLE, "debug": True},
    )
    data = res.json()
    sql = data["sql"].lower()

    assert res.status_code == 200
    assert data["success"] is True
    assert data["error"] is None
    assert "organization_name_norm" not in sql
    assert "cao thang" not in sql
    assert "brand_name_norm" not in sql
    assert "leaf_category_name_norm" not in sql
    assert "part_description_norm" not in sql
    assert "group by" in sql
    assert data["results"] is not None
    assert data["results"]["row_count"] > 0


def test_ask_brand_entity_keeps_brand_filter_only(monkeypatch):
    main = _main_app()
    prompts = []

    class StubClient:
        model = "stub-model"

        def generate_sql(self, prompt: str) -> str:
            prompts.append(prompt)
            return (
                'WITH sub AS ('
                ' SELECT order_id, MIN(order_date) AS first_date, SUM(total) AS order_total'
                f' FROM "{TABLE}"'
                ' WHERE line_status = 294'
                ' GROUP BY order_id HAVING SUM(total) > 0'
                ' )'
                " SELECT strftime('%Y-%m', first_date) AS thang, SUM(order_total) AS doanh_thu"
                " FROM sub GROUP BY thang ORDER BY thang;"
            )

    monkeypatch.setattr(main, "get_llm_client", lambda: StubClient())
    client = TestClient(main.app)

    res = client.post(
        "/ask",
        json={"question": "doanh thu SATA qua các tháng", "table": TABLE, "debug": True},
    )
    data = res.json()
    sql = data["sql"].lower()

    assert res.status_code == 200
    assert data["success"] is True
    assert prompts
    prompt = prompts[0]
    assert "sata" in prompt.lower() or "brand" in prompt.lower()
    assert "RESOLVED USER VALUES" not in prompt
    assert "MUST USE EXACTLY" not in prompt
    assert "organization_name_norm" not in sql
    assert "cao thang" not in sql


def test_ask_category_entity_keeps_category_filter_only():
    main = _main_app()
    client = TestClient(main.app)

    res = client.post(
        "/ask",
        json={"question": "số đơn hàng Con Đội qua các tháng", "table": TABLE, "debug": True},
    )
    data = res.json()
    sql = data["sql"].lower()
    prompt = (data.get("debug", {}) or {}).get("llm_prompt", "").lower()

    assert res.status_code == 200
    assert data["success"] is True
    assert "organization_name_norm" not in sql
    assert "cao thang" not in sql
    if "leaf_category_name" in sql:
        assert "con doi" in sql or "con đội" in sql
    else:
        assert "con đội" in prompt or "con doi" in prompt


def test_entity_resolver_is_debug_only_structure(monkeypatch):
    main = _main_app()

    class StubClient:
        model = "stub-model"

        def generate_sql(self, prompt: str) -> str:
            return f'SELECT COUNT(*) AS so_dong FROM "{TABLE}" WHERE line_status = 294;'

    monkeypatch.setattr(main, "get_llm_client", lambda: StubClient())
    client = TestClient(main.app)

    res = client.post(
        "/ask",
        json={"question": "doanh thu qua các tháng", "table": TABLE, "debug": True},
    )
    data = res.json()

    assert res.status_code == 200
    entity_debug = data["debug"]["entity_resolver"]
    assert "entity_candidates" in entity_debug
    assert "accepted_entities" in entity_debug
    assert "rejected_entities" in entity_debug
    assert entity_debug["accepted_entities"] == []
    assert entity_debug["note"] == "Only for debug. Do not auto-inject filters."
