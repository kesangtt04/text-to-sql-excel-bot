const BASE = ''  // Vite proxies all paths to backend at 8001

export interface TaughtQA {
  id: string
  question: string
  question_norm: string
  sql: string
  table_name: string | null
  rating: number
  verified: boolean
  usage_count: number
  created_at: string
  updated_at: string
}

export interface QAListResponse {
  success: boolean
  items: TaughtQA[]
  total: number
}

export interface SaveQARequest {
  question: string
  sql: string
  table_name?: string
  description?: string
}

export interface TestResult {
  success: boolean
  question: string
  sql: string
  error: string | null
  source: string | null
  source_label: string | null
  source_detail: {
    confidence: number
    reasoning: string
    qa_id: string | null
    matched_question: string | null
    fallback: boolean
  } | null
  match_score: number | null
  results: {
    columns: string[]
    rows: any[][]
    row_count: number
  } | null
}

export interface Layer1Candidate {
  qa_id: string
  question: string
  question_norm: string
  sql: string
  table_name: string | null
  rating: number
  verified: boolean
  usage_count: number
  embedding_score: number
  fuzzy_score: number
  hybrid_score: number
  final_score: number
  score_breakdown: Record<string, number>
  matched_keywords: string[]
  metadata: {
    intent: string
    metric: string
    entity_values: string[]
    entity_columns: string[]
    entity_roles: string[]
    time_grain: string
    time_pattern: string
    has_month_filter: boolean
    has_year_filter: boolean
    top_n: number | null
    sql_pattern: string
    used_columns: string[]
    business_rules: string[]
  }
}

export interface RetrieveResponse {
  success: boolean
  question: string
  table_name: string
  candidates: Layer1Candidate[]
}

export interface Layer2Result {
  selected_qa_id: string | null
  selected_question: string | null
  confidence: number
  reasoning: string
  adapted_sql: string | null
  fallback_to_llm: boolean
}

export interface TestResponse {
  success: boolean
  question: string
  candidates: Layer1Candidate[]
  layer2: Layer2Result | null
  test_result: TestResult | null
}

export interface TableInfo {
  table_name: string
  display_name: string | null
  filename: string | null
  num_rows: number | null
  num_cols: number | null
  folder: string
}

// ─── API calls ───────────────────────────────────────────────────────────────

export async function listQA(tableName?: string): Promise<QAListResponse> {
  const url = tableName
    ? `${BASE}/teach/qa?table_name=${encodeURIComponent(tableName)}`
    : `${BASE}/teach/qa`
  const r = await fetch(url)
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function saveQA(data: SaveQARequest): Promise<{ success: boolean; item: TaughtQA }> {
  const r = await fetch(`${BASE}/teach/qa`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function updateQA(
  id: string,
  data: Partial<SaveQARequest>
): Promise<{ success: boolean; item: TaughtQA }> {
  const r = await fetch(`${BASE}/teach/qa/${id}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function deleteQA(id: string): Promise<{ success: boolean }> {
  const r = await fetch(`${BASE}/teach/qa/${id}`, { method: 'DELETE' })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function getTables(): Promise<{ success: boolean; tables: TableInfo[] }> {
  const r = await fetch(`${BASE}/tables`)
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function testQuestion(
  question: string,
  tableName?: string
): Promise<TestResponse> {
  const body: any = { question }
  if (tableName) body.table_name = tableName
  const r = await fetch(`${BASE}/teach/test`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function retrieveCandidates(
  question: string,
  tableName?: string
): Promise<RetrieveResponse> {
  const body: any = { question }
  if (tableName) body.table_name = tableName
  const r = await fetch(`${BASE}/teach/retrieve`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function executeSQL(sql: string): Promise<{
  success: boolean
  columns: string[]
  rows: any[][]
  row_count: number
  error: string | null
}> {
  const r = await fetch(`${BASE}/teach/execute`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sql }),
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}
