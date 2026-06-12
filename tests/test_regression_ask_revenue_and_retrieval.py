import os
import sys
from typing import Callable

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


def _make_monthly_revenue_sql(table_name: str = TABLE) -> str:
    return (
        'SELECT strftime(\'%Y-%m\', first_date) AS month, '
        'SUM(order_total) AS revenue '
        'FROM ('
        'SELECT order_id, MIN(order_date) AS first_date, SUM(total) AS order_total '
        f'FROM "{table_name}" '
        'WHERE line_status = 294 '
        'GROUP BY order_id '
        'HAVING SUM(total) > 0'
        ') t '
        'GROUP BY strftime(\'%Y-%m\', first_date) '
        'ORDER BY month;'
    )


def test_time_series_revenue_prompt_rule_uses_order_total_alias():
    from app.prompt_builder import SYSTEM_INSTRUCTION

    assert 'SUM(order_total) AS doanh_thu' in SYSTEM_INSTRUCTION
    assert 'SUM(total) AS doanh_thu' not in SYSTEM_INSTRUCTION.split('"doanh thu qua cac thang":', 1)[1].split('"so don hang thang [X] va thang [Y]":', 1)[0]


def test_validate_columns_rejects_outer_scope_total_reference():
    from app.main import validate_sql_post_generation

    bad_sql = (
        'SELECT strftime(\'%Y-%m\', first_date) AS month, SUM(total) AS revenue '
        'FROM ('
        'SELECT order_id, MIN(order_date) AS first_date, SUM(total) AS order_total '
        f'FROM "{TABLE}" '
        'WHERE line_status = 294 '
        'GROUP BY order_id '
        'HAVING SUM(total) > 0'
        ') t '
        'GROUP BY strftime(\'%Y-%m\', first_date) '
        'ORDER BY month;'
    )

    needs_retry, feedback = validate_sql_post_generation(
        bad_sql,
        'doanh thu qua các tháng',
        None,
        TABLE,
        [{'table_name': TABLE}],
    )
    assert needs_retry is True
    assert feedback is not None
    assert 'order_total' in feedback
    assert 'SUM(order_total)' in feedback


def test_validate_columns_accepts_valid_monthly_revenue_scope_sql():
    from app.sql_guard import validate_columns

    ok, msg, unknown = validate_columns(_make_monthly_revenue_sql())
    assert ok is True
    assert msg == ''
    assert unknown == []


def test_post_generation_validator_reports_subquery_scope_aliases():
    main = _main_app()

    bad_sql = (
        'SELECT strftime(\'%Y-%m\', first_date) AS month, SUM(total) AS revenue '
        'FROM ('
        'SELECT order_id, MIN(order_date) AS first_date, SUM(total) AS order_total '
        f'FROM "{TABLE}" '
        'WHERE line_status = 294 '
        'GROUP BY order_id '
        'HAVING SUM(total) > 0'
        ') t '
        'GROUP BY strftime(\'%Y-%m\', first_date) '
        'ORDER BY month;'
    )

    needs_retry, feedback = main.validate_sql_post_generation(
        bad_sql,
        'doanh thu qua các tháng',
        None,
        TABLE,
        [{'table_name': TABLE}],
    )

    assert needs_retry is True
    assert feedback is not None
    assert 'order_total' in feedback
    assert 'SUM(order_total)' in feedback
    assert 'SUM(total)' in feedback


def test_ask_monthly_revenue_retries_after_no_such_column():
    main = _main_app()
    prompts: list[str] = []

    class StubClient:
        model = 'stub-model'

        def __init__(self):
            self.calls = 0

        def generate_sql(self, prompt: str) -> str:
            prompts.append(prompt)
            self.calls += 1
            if self.calls == 1:
                return (
                    'SELECT strftime(\'%Y-%m\', first_date) AS month, SUM(total) AS revenue '
                    'FROM ('
                    'SELECT order_id, MIN(order_date) AS first_date, SUM(total) AS order_total '
                    f'FROM "{TABLE}" '
                    'WHERE line_status = 294 '
                    'GROUP BY order_id '
                    'HAVING SUM(total) > 0'
                    ') t '
                    'GROUP BY strftime(\'%Y-%m\', first_date) '
                    'ORDER BY month;'
                )
            return _make_monthly_revenue_sql()

    monkeypatch = None
    main.get_llm_client = lambda: StubClient()
    client = TestClient(main.app)

    res = client.post('/ask', json={'question': 'doanh thu qua các tháng', 'table': TABLE, 'debug': True})
    data = res.json()

    assert res.status_code == 200
    assert data['success'] is True
    assert data['error'] is None
    assert data['sql'] == _make_monthly_revenue_sql()
    assert 'no such column: total' not in (data.get('error') or '').lower()
    assert 'SUM(order_total)' in data['sql']
    assert 'line_status = 294' in data['sql']
    assert 'HAVING SUM(total) > 0' in data['sql']
    assert len(prompts) >= 2
    assert any('order_total' in p and 'SUM(total)' in p for p in prompts[1:])


def test_ask_prompt_contains_five_deduped_examples(monkeypatch):
    main = _main_app()
    prompts: list[str] = []

    class StubClient:
        model = 'stub-model'

        def generate_sql(self, prompt: str) -> str:
            prompts.append(prompt)
            return _make_monthly_revenue_sql()

    monkeypatch.setattr(main, 'get_llm_client', lambda: StubClient())
    client = TestClient(main.app)

    res = client.post('/ask', json={'question': 'doanh thu qua các tháng', 'table': TABLE, 'debug': True})
    assert res.status_code == 200
    assert prompts
    prompt = prompts[0]
    assert '=== TOP 5 Q&A EXAMPLES (FOR REFERENCE ONLY) ===' in prompt
    assert "Ví dụ 5" in prompt or "Vi du 5" in prompt
    assert prompt.count('Cau hoi: doanh thu tháng 3') <= 1
    assert 'business rules' in prompt.lower() or 'BUSINESS RULES' in prompt
    assert 'top Q&A tuong tu nhat sau retrieval + rerank' in prompt


def test_retrieval_dedup_debug_and_top5_unique_question_norms():
    import app.teach_db as teach_db
    from app.rag_engine import retrieve_qa_examples

    teach_db._USE_OPENAI_EMBEDDINGS = False
    result = retrieve_qa_examples('doanh thu qua các tháng', table_name=TABLE, top_k=5, run_layer2=False)

    final_top5 = result['retrieval_debug']['final_top5']
    question_norms = [item['question_norm'] for item in final_top5]
    assert len(question_norms) == len(set(question_norms))
    assert result['retrieval_debug']['dedup']['dropped_duplicate_count'] >= 1


def test_layer1_fallback_without_embeddings_uses_fuzzy_and_metadata(monkeypatch):
    import app.teach_db as teach_db
    from app.rag_engine import layer1_retrieve

    teach_db._USE_OPENAI_EMBEDDINGS = False
    candidates = layer1_retrieve('doanh thu qua các tháng', table_name=TABLE, top_k=5)

    assert candidates
    assert all(c.embedding_score == 0.0 for c in candidates)
    assert any(c.fuzzy_score > 0 for c in candidates)
    assert any(c.metric_score > 0 for c in candidates)


def test_layer1_with_mock_embeddings_computes_nonzero_cosine(monkeypatch):
    import app.rag_engine as rag_engine
    import app.teach_db as teach_db

    class QA:
        def __init__(self, qa_id: str, question: str, question_norm: str, sql: str, embedding: list[float], metric: str):
            self.id = qa_id
            self.question = question
            self.question_norm = question_norm
            self.sql = sql
            self.table_name = TABLE
            self.rating = 1.0
            self.verified = True
            self.usage_count = 2
            self.embedding = embedding
            self.keywords = []
            self.intent = 'revenue'
            self.metric = metric
            self.entity_values = []
            self.entity_columns = []
            self.entity_roles = []
            self.time_grain = 'month'
            self.time_pattern = 'monthly_series'
            self.has_month_filter = False
            self.has_year_filter = False
            self.top_n = None
            self.sql_pattern = 'timeseries'
            self.used_columns = ['order_id', 'order_date', 'total', 'line_status']
            self.business_rules = ['line_status = 294', 'HAVING SUM(total) > 0']

        def quality_score(self):
            return 0.9

    def fake_get_all_taught_qa(table_name=None):
        return [
            QA('qa-1', 'doanh thu qua các tháng', 'doanh thu qua các tháng', _make_monthly_revenue_sql(), [1.0] * 1536, 'sum_revenue'),
            QA('qa-2', 'số đơn hàng qua các tháng', 'so don hang qua cac thang', 'SELECT 1', [0.1] * 1536, 'count_orders'),
        ]

    monkeypatch.setattr(teach_db, '_USE_OPENAI_EMBEDDINGS', True)
    monkeypatch.setattr(teach_db, 'compute_embedding', lambda text: [1.0] * 1536)
    monkeypatch.setattr(teach_db, 'get_all_taught_qa', fake_get_all_taught_qa)
    monkeypatch.setattr(teach_db, 'infer_teach_metadata', lambda question, sql, table_name: {
        'intent': 'revenue',
        'metric': 'sum_revenue',
        'entity_values': [],
        'entity_columns': [],
        'entity_roles': [],
        'time_grain': 'month',
        'time_pattern': 'monthly_series',
        'has_month_filter': False,
        'has_year_filter': False,
        'sql_pattern': 'timeseries',
    })

    candidates = rag_engine.layer1_retrieve('doanh thu qua các tháng', table_name=TABLE, top_k=2)

    assert candidates
    assert candidates[0].embedding_score > 0.0
    assert candidates[0].score_breakdown['embedding_score'] > 0.0


def test_smoke_ask_four_questions_all_success(monkeypatch):
    main = _main_app()

    class StubClient:
        model = 'stub-model'

        def generate_sql(self, prompt: str) -> str:
            if 'doanh thu qua các tháng' in prompt:
                return _make_monthly_revenue_sql()
            if 'số đơn hàng qua các tháng' in prompt:
                return (
                    'SELECT strftime(\'%Y-%m\', first_date) AS month, COUNT(*) AS order_count '
                    'FROM ('
                    'SELECT order_id, MIN(order_date) AS first_date '
                    f'FROM "{TABLE}" '
                    'WHERE line_status = 294 '
                    'GROUP BY order_id '
                    'HAVING SUM(total) > 0'
                    ') t '
                    'GROUP BY strftime(\'%Y-%m\', first_date) '
                    'ORDER BY month;'
                )
            if 'doanh thu tháng 3' in prompt:
                return (
                    f'SELECT SUM(total) AS revenue FROM "{TABLE}" '
                    "WHERE line_status = 294 AND strftime('%Y-%m', order_date) = '2026-03';"
                )
            return (
                f'SELECT leaf_category_name, SUM(quantity) AS total_quantity FROM "{TABLE}" '
                'WHERE line_status = 294 '
                "GROUP BY leaf_category_name, strftime('%Y-%m', order_date) "
                'ORDER BY total_quantity DESC LIMIT 10;'
            )

    monkeypatch.setattr(main, 'get_llm_client', lambda: StubClient())
    client = TestClient(main.app)

    questions = [
        'doanh thu qua các tháng',
        'số đơn hàng qua các tháng',
        'doanh thu tháng 3',
        'sản phẩm bán chạy theo tháng',
    ]

    for question in questions:
        res = client.post('/ask', json={'question': question, 'table': TABLE, 'debug': True})
        data = res.json()
        assert res.status_code == 200
        assert data['success'] is True
        assert data['error'] is None
        assert data['results'] is not None
        assert isinstance(data['results']['rows'], list)
        assert 'final_sql' in data['debug']
        assert 'validation_steps' in data['debug']
