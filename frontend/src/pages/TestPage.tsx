import { useState, useEffect, useCallback } from 'react'
import { listQA, testQuestion, type TaughtQA, type Layer1Candidate, type Layer2Result, type TestResult } from '../api/client'

// ─── Score bar ────────────────────────────────────────────────────────────────

function ScoreBar({ label, value, cls }: { label: string; value: number; cls: string }) {
  return (
    <div className="score-bar">
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 2 }}>
        <span style={{ fontSize: 10, color: 'var(--text-muted)' }}>{label}</span>
        <span style={{ fontSize: 10, fontWeight: 600 }}>{(value * 100).toFixed(1)}%</span>
      </div>
      <div className="score-bar-inner">
        <div className={`score-bar-fill ${cls}`} style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} />
      </div>
    </div>
  )
}

// ─── Candidate Card ────────────────────────────────────────────────────────────

function CandidateCard({ cand, rank, selected }: {
  cand: Layer1Candidate
  rank: number
  selected: boolean
}) {
  return (
    <div className={`candidate-card${selected ? ' selected' : ''}`}>
      <div className="cand-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <div className={`cand-rank rank-${rank}`}>{rank}</div>
          <div>
            <div className="cand-question">{cand.question}</div>
            <div className="cand-meta">
              {cand.verified
                ? <span className="badge badge-success">Xac nhan</span>
                : <span className="badge badge-warning">Chua xac nhan</span>
              }
              <span>Su dung: {cand.usage_count}x</span>
              <span>Diem: {cand.rating.toFixed(1)}</span>
            </div>
          </div>
        </div>
      </div>

      <div className="cand-sql">{cand.sql}</div>

      <div className="cand-meta" style={{ marginTop: 8 }}>
        <div style={{ width: 120, flexShrink: 0, fontWeight: 600, fontSize: 11, paddingTop: 2 }}>
          Do khop:
        </div>
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 4 }}>
          <ScoreBar label="Hybrid" value={cand.hybrid_score} cls="score-fill-hybrid" />
          <ScoreBar label="Embedding" value={cand.embedding_score} cls="score-fill-embed" />
          <ScoreBar label="Fuzzy" value={cand.fuzzy_score} cls="score-fill-fuzzy" />
        </div>
      </div>

      {cand.matched_keywords.length > 0 && (
        <div className="cand-meta" style={{ marginTop: 6 }}>
          <span style={{ fontWeight: 600, fontSize: 11 }}>Keywords:</span>
          {cand.matched_keywords.map(kw => (
            <span key={kw} className="badge badge-info" style={{ marginLeft: 4 }}>{kw}</span>
          ))}
        </div>
      )}
    </div>
  )
}

// ─── Think Bubble ─────────────────────────────────────────────────────────────

function ThinkBubble({ reasoning, confidence }: { reasoning: string; confidence: number }) {
  return (
    <div className="think-bubble">
      <div className="think-label">
        🤔 LLM suy nghi
        <span style={{ marginLeft: 8, fontSize: 10, fontWeight: 400, opacity: 0.7 }}>
          confidence: {(confidence * 100).toFixed(1)}%
        </span>
      </div>
      {reasoning}
    </div>
  )
}

// ─── Sorry Box ────────────────────────────────────────────────────────────────

function SorryBox() {
  return (
    <div className="sorry-box">
      <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" style={{ marginBottom: 12 }}>
        <circle cx="12" cy="12" r="10"/><path d="M12 8v4M12 16h.01"/>
      </svg>
      <h3>Xin loi, chung toi khong biet cau nay</h3>
      <p> cau hoi nay chua duoc day hoac khong tuong tu voi bat ky cau nao da day.<br/>
      Vui long them cau hoi nay vao trang Teach de day cho he thong.</p>
    </div>
  )
}

// ─── Copy Button ─────────────────────────────────────────────────────────────

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    } catch {
      console.error('Copy failed')
    }
  }

  return (
    <button className="copy-btn" onClick={handleCopy} title="Copy SQL">
      {copied ? (
        <>
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="20 6 9 17 4 12"/></svg>
          Da copy!
        </>
      ) : (
        <>
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
          Copy
        </>
      )}
    </button>
  )
}

// ─── Response Box ─────────────────────────────────────────────────────────────

function ResponseBox({ result }: { result: TestResult }) {
  if (!result.success && !result.sql) {
    return (
      <div className="response-box">
        <div className="resp-header">
          <span style={{ color: 'var(--danger)' }}>Loi</span>
        </div>
        <div className="resp-body">
          <div className="alert alert-error">{result.error}</div>
        </div>
      </div>
    )
  }

  return (
    <div className="response-box">
      <div className="resp-header">
        <span style={{ color: 'var(--success)' }}>
          ✓ Thanh cong
        </span>
        <span className="badge badge-info">{result.source_label}</span>
      </div>
      <div className="resp-body">
        {result.sql && (
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
              <div style={{ fontWeight: 600, fontSize: 12, color: 'var(--text-muted)' }}>SQL</div>
              <CopyButton text={result.sql} />
            </div>
            <div className="resp-sql">{result.sql}</div>
          </div>
        )}
        {result.results && result.results.row_count > 0 ? (
          <div style={{ marginTop: 16 }}>
            <div style={{ fontWeight: 600, fontSize: 12, color: 'var(--text-muted)', marginBottom: 8 }}>
              Ket qua ({result.results.row_count} dong)
            </div>
            <div className="resp-results">
              <table>
                <thead>
                  <tr>
                    {result.results.columns.map((col, i) => (
                      <th key={i}>{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {result.results.rows.map((row, i) => (
                    <tr key={i}>
                      {row.map((cell, j) => (
                        <td key={j}>{cell === null ? <em style={{ color: 'var(--text-muted)' }}>NULL</em> : String(cell)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <div className="resp-no-data">
            Khong co du lieu tra ve
          </div>
        )}
      </div>
    </div>
  )
}

// ─── Main TestPage ─────────────────────────────────────────────────────────────

export default function TestPage() {
  const [question, setQuestion] = useState('')
  const [loading, setLoading] = useState(false)
  const [candidates, setCandidates] = useState<Layer1Candidate[]>([])
  const [layer2, setLayer2] = useState<Layer2Result | null>(null)
  const [testResult, setTestResult] = useState<TestResult | null>(null)
  const [qas, setQas] = useState<TaughtQA[]>([])
  const [selectedQa, setSelectedQa] = useState<string | null>(null)

  const loadQas = useCallback(async () => {
    try {
      const data = await listQA()
      setQas(data.items)
    } catch { /* ignore */ }
  }, [])

  useEffect(() => { loadQas() }, [loadQas])

  const handleTest = async () => {
    if (!question.trim()) return
    setLoading(true)
    setCandidates([])
    setLayer2(null)
    setTestResult(null)
    try {
      const result = await testQuestion(question.trim())
      setCandidates(result.candidates)
      setLayer2(result.layer2)
      setTestResult(result.test_result)
      if (result.candidates.length > 0) {
        setSelectedQa(result.layer2?.selected_qa_id || result.candidates[0]?.qa_id || null)
      }
    } catch (e) {
      console.error(e)
    } finally {
      setLoading(false)
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      handleTest()
    }
  }

  const selectedCand = candidates.find(c => c.qa_id === selectedQa)

  return (
    <>
      <div className="page-header">
        <div>
          <h1>Test</h1>
          <p>Nhap cau hoi de kiem tra RAG — xem Top 5 candidates, suy nghi LLM, va ket qua</p>
        </div>
      </div>

      <div className="test-layout">
        {/* Left: QA list */}
        <div className="qa-list-panel card">
          <div className="card-header">
            <h2>Cau hoi da day ({qas.length})</h2>
          </div>
          <div style={{ padding: 8 }}>
            <div className="search-input-wrap" style={{ marginBottom: 8 }}>
              <span className="search-icon">🔍</span>
              <input type="text" placeholder="Loc cau hoi..." />
            </div>
          </div>
          <div>
            {qas.length === 0 ? (
              <div className="empty-state" style={{ padding: 24 }}>
                <p className="text-muted text-sm">Chua co cau hoi nao duoc day.</p>
              </div>
            ) : (
              qas.map(qa => (
                <div
                  key={qa.id}
                  className={`qa-list-item${selectedQa === qa.id ? ' active' : ''}`}
                  onClick={() => {
                    setSelectedQa(qa.id)
                    setQuestion(qa.question)
                  }}
                >
                  <div className="qa-q">{qa.question}</div>
                  <div className="qa-meta">
                    {qa.verified
                      ? <span className="badge badge-success">✓</span>
                      : <span className="badge badge-warning">?</span>
                    }
                    <span>{qa.usage_count}x</span>
                    <span>{qa.table_name || ''}</span>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Right: test area */}
        <div className="test-main">
          {/* Input */}
          <div className="card">
            <div className="card-body">
              <div className="form-group" style={{ marginBottom: 12 }}>
                <label>Nhap cau hoi</label>
                <textarea
                  className="form-control"
                  rows={2}
                  placeholder="VD: Doanh thu Sata thang 3 nam 2026"
                  value={question}
                  onChange={e => setQuestion(e.target.value)}
                  onKeyDown={handleKeyDown}
                />
              </div>
              <div className="flex justify-between items-center">
                <span className="text-muted text-sm">
                  Ctrl+Enter de gui
                </span>
                <button
                  className="btn btn-primary"
                  onClick={handleTest}
                  disabled={loading || !question.trim()}
                >
                  {loading ? (
                    <>
                      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" style={{ animation: 'spin 1s linear infinite' }}>
                        <path d="M21 12a9 9 0 1 1-6.219-8.56"/>
                      </svg>
                      Dang xu ly...
                    </>
                  ) : (
                    <>
                      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polygon points="5 3 19 12 5 21 5 3"/></svg>
                      Test
                    </>
                  )}
                </button>
              </div>
            </div>
          </div>

          {/* Layer 1: Candidates */}
          {candidates.length > 0 && (
            <div className="card">
              <div className="card-header">
                <h2>Layer 1 — Top {candidates.length} Candidates</h2>
                <span className="badge badge-info">Hybrid search</span>
              </div>
              <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                {candidates.map((cand, i) => (
                  <CandidateCard
                    key={cand.qa_id}
                    cand={cand}
                    rank={i + 1}
                    selected={layer2?.selected_qa_id === cand.qa_id}
                  />
                ))}
              </div>
            </div>
          )}

          {/* Layer 2: LLM reasoning */}
          {layer2 && (
            <div className="card">
              <div className="card-header">
                <h2>Layer 2 — LLM suy nghi</h2>
                <span className={`badge ${layer2.fallback_to_llm ? 'badge-warning' : 'badge-success'}`}>
                  {layer2.fallback_to_llm ? 'Fallback' : 'Match found'}
                </span>
              </div>
              <div className="card-body">
                <ThinkBubble reasoning={layer2.reasoning} confidence={layer2.confidence} />
                {layer2.adapted_sql && (
                  <div style={{ marginTop: 12 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                      <div style={{ fontWeight: 600, fontSize: 12, color: 'var(--text-muted)' }}>SQL da dieu chinh</div>
                      <CopyButton text={layer2.adapted_sql} />
                    </div>
                    <div className="resp-sql">{layer2.adapted_sql}</div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Final Result */}
          {testResult && (
            <div className="card">
              <div className="card-header">
                <h2>Ket qua</h2>
                {testResult.source && (
                  <span className={`badge ${testResult.success ? 'badge-success' : 'badge-danger'}`}>
                    {testResult.source}
                  </span>
                )}
              </div>
              <div className="card-body">
                {testResult.success ? (
                  <ResponseBox result={testResult} />
                ) : layer2?.fallback_to_llm && !testResult.success ? (
                  <SorryBox />
                ) : (
                  <ResponseBox result={testResult} />
                )}
              </div>
            </div>
          )}

          {/* Empty state */}
          {!loading && candidates.length === 0 && testResult === null && (
            <div className="empty-state card" style={{ padding: 48 }}>
              <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
              </svg>
              <h3>Nhap cau hoi va nhan Test</h3>
              <p>He thong se tra ve Top 5 RAG candidates, suy nghi LLM, va ket qua SQL</p>
            </div>
          )}
        </div>
      </div>
    </>
  )
}
