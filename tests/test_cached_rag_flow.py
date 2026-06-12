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


def test_ask_exact_taught_qa_does_not_call_analyze_excel(monkeypatch):
    main = _main_app()

    def fail_analyze(*args, **kwargs):
        raise AssertionError("/ask must not call analyze_excel()")

    monkeypatch.setattr(main, "analyze_excel", fail_analyze)
    client = TestClient(main.app)

    res = client.post(
        "/ask",
        json={"question": "danh sách khách hàng", "table": TABLE, "debug": True},
    )
    data = res.json()

    assert res.status_code == 200
    assert data["success"] is True
    assert data["source"] == "taught_qa"
    assert data["debug"]["ask_did_not_call_analyze_excel"] is True


def test_ask_reads_saved_table_profile(monkeypatch):
    main = _main_app()
    client = TestClient(main.app)

    res = client.post(
        "/ask",
        json={"question": "danh sách khách hàng", "table": TABLE, "debug": True},
    )
    data = res.json()

    assert data["debug"]["used_cached_analysis"] is True
    assert data["debug"]["table_profile_loaded"] is True
    assert data["debug"]["table_profile_path"].endswith("table_profile.json")


def test_entity_resolver_uses_index_and_expected_columns():
    from app.entity_value_resolver import clear_entity_index_cache, resolve_entity_values
    from app.table_registry import get_table_schema

    clear_entity_index_cache(TABLE)
    schema = get_table_schema(TABLE)

    cases = [
        ("SATA", "brand_name"),
        ("Con Đội", "leaf_category_name"),
        ("Siết Cổ Dê Inox 201", "leaf_category_name"),
        ("Con Đội 4 Tấn SATA 97802A", "part_description"),
    ]
    for question, expected_column in cases:
        matches = resolve_entity_values(question, schema, TABLE)
        assert matches, question
        assert matches[0]["column"] == expected_column
        assert "index" in matches[0].get("source", "") or matches[0]["source"].startswith("schema_value")


def test_qa_rag_returns_top5_and_reranks_metric():
    import app.teach_db as teach_db

    teach_db._USE_OPENAI_EMBEDDINGS = False
    from app.rag_engine import layer1_retrieve

    candidates = layer1_retrieve("danh sách khách hàng", table_name=TABLE, top_k=5)

    assert len(candidates) == 5
    assert candidates[0].metric == "distinct_values"
    assert candidates[0].intent == "distinct_list"
    assert candidates[0].metric != "sum_revenue"
    assert "metric_score" in candidates[0].score_breakdown


def test_llm_prompt_debug_contains_required_sections(monkeypatch):
    main = _main_app()
    prompts = []

    class StubClient:
        model = "stub-model"

        def generate_sql(self, prompt: str) -> str:
            prompts.append(prompt)
            return (
                'SELECT DISTINCT organization_id, organization_name '
                f'FROM "{TABLE}" '
                "WHERE organization_name IS NOT NULL "
                "AND TRIM(organization_name) <> '' "
                "ORDER BY organization_name;"
            )

    monkeypatch.setattr(main, "get_llm_client", lambda: StubClient())
    client = TestClient(main.app)

    res = client.post(
        "/ask",
        json={"question": "liệt kê khách hàng", "table": TABLE, "debug": True},
    )
    data = res.json()

    assert res.status_code == 200
    assert data["debug"]["prompt_context_summary"]["has_table_profile"] is True
    assert data["debug"]["prompt_context_summary"]["has_entity_matches"] is False
    assert data["debug"]["prompt_context_summary"]["has_top_5_qa"] is True
    assert prompts
    assert "TABLE PROFILE" in prompts[0]
    assert "TOP 5 Q&A" in prompts[0]


def test_final_sql_validates_before_execute(monkeypatch):
    main = _main_app()

    class StubClient:
        model = "stub-model"

        def generate_sql(self, prompt: str) -> str:
            return f'SELECT COUNT(DISTINCT order_id) AS so_don FROM "{TABLE}" WHERE line_status = 294;'

    monkeypatch.setattr(main, "get_llm_client", lambda: StubClient())
    client = TestClient(main.app)

    res = client.post(
        "/ask",
        json={"question": "có bao nhiêu đơn hàng", "table": TABLE, "debug": True},
    )
    data = res.json()

    steps = [step["step"] for step in data["debug"]["validation_steps"]]
    assert "final_safety" in steps
    assert "execute" in steps
    assert steps.index("final_safety") < steps.index("execute")


def test_retrieval_revenue_prefers_same_metric_examples(monkeypatch):
    import app.teach_db as teach_db
    from app.rag_engine import layer1_retrieve

    teach_db._USE_OPENAI_EMBEDDINGS = False

    candidates = layer1_retrieve("doanh thu qua các tháng", table_name=TABLE, top_k=5)
    questions = [c.question.lower() for c in candidates]
    question_norms = [c.question_norm for c in candidates]

    assert any("doanh thu tháng 1" in q for q in questions)
    assert any("doanh thu tháng 3" in q for q in questions)
    revenue_positions = [i for i, c in enumerate(candidates) if c.metric == "sum_revenue"]
    assert revenue_positions
    assert min(revenue_positions) <= 1
    assert candidates[0].metric == "sum_revenue"
    assert len(question_norms) == len(set(question_norms))


def test_retrieval_order_count_prefers_order_metric(monkeypatch):
    import app.teach_db as teach_db
    from app.rag_engine import layer1_retrieve

    teach_db._USE_OPENAI_EMBEDDINGS = False

    candidates = layer1_retrieve("số đơn hàng qua các tháng", table_name=TABLE, top_k=5)

    assert candidates
    assert candidates[0].metric == "count_orders"
    assert candidates[0].intent in {"order_count", "breakdown"}
    assert candidates[0].score_breakdown["metric_score"] >= 0.85


def test_ask_prompt_contains_five_qa_examples(monkeypatch):
    main = _main_app()
    prompts = []

    class StubClient:
        model = "stub-model"

        def generate_sql(self, prompt: str) -> str:
            prompts.append(prompt)
            return f'SELECT strftime(\'%Y-%m\', order_date) AS thang, SUM(total) AS doanh_thu FROM "{TABLE}" WHERE line_status = 294 GROUP BY thang ORDER BY thang;'

    monkeypatch.setattr(main, "get_llm_client", lambda: StubClient())
    client = TestClient(main.app)

    res = client.post(
        "/ask",
        json={"question": "doanh thu qua các tháng", "table": TABLE, "debug": True},
    )
    assert res.status_code == 200
    assert prompts
    prompt = prompts[0]
    assert "Ví dụ 5" in prompt or "Vi du 5" in prompt
    assert "Khong copy nguyen SQL" in prompt or "KHONG copy nguyen SQL" in prompt


def test_retrieval_debug_contains_raw_and_final_scores():
    import app.teach_db as teach_db
    from app.rag_engine import retrieve_qa_examples

    teach_db._USE_OPENAI_EMBEDDINGS = False
    result = retrieve_qa_examples("doanh thu qua các tháng", table_name=TABLE, top_k=5, run_layer2=False)

    debug = result.get("retrieval_debug")
    assert debug is not None
    assert "initial_pool_raw_top5" in debug
    assert "final_top5" in debug
    assert "dedup" in debug
    assert debug["final_top5"]
    assert "score_breakdown" in debug["final_top5"][0]
    assert "debug_reason" in debug["final_top5"][0]
    assert "dropped_duplicate_count" in debug["dedup"]


def test_edit_question_auto_reindexes_embedding_and_metadata():
    import app.teach_db as teach_db
    from app.teach_db import get_taught_qa_by_id
    import app.teach_api as teach_api

    teach_db._USE_OPENAI_EMBEDDINGS = False

    qa = teach_db.save_taught_qa(
        question="abc",
        sql=f'SELECT SUM(total) AS doanh_thu FROM "{TABLE}" WHERE line_status = 294',
        table_name=TABLE,
    )

    class Req:
        question = "doanh thu tháng 3"
        sql = None
        table_name = TABLE
        description = None

    import asyncio
    updated_resp = asyncio.run(teach_api.edit_qa(qa.id, Req()))
    updated = get_taught_qa_by_id(qa.id)

    assert updated_resp["success"] is True
    assert updated is not None
    assert updated.question == "doanh thu tháng 3"
    assert updated.metric == "sum_revenue"
    assert updated.has_month_filter is True
    assert updated.embedding is not None
    assert len(updated.embedding) > 0


def test_bulk_reindex_endpoint_returns_summary():
    import app.teach_api as teach_api
    import asyncio

    result = asyncio.run(teach_api.bulk_reindex_qa(force_embedding=False, force_metadata=True))
    assert result["success"] is True
    assert "updated" in result
    assert "metadata_updated" in result
