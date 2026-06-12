import { useState, useEffect, useCallback } from 'react'
import { listQA, saveQA, updateQA, deleteQA, getTables, retrieveCandidates, type TaughtQA, type TableInfo, type Layer1Candidate } from '../api/client'

const getErrorMessage = (error: unknown, fallback: string) => {
  if (error instanceof Error && error.message) return error.message
  return fallback
}

// ─── Modal ────────────────────────────────────────────────────────────────────

function Modal({ open, onClose, title, children }: {
  open: boolean
  onClose: () => void
  title: string
  children: React.ReactNode
}) {
  if (!open) return null
  return (
    <div className="modal-overlay" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal">
        <div className="modal-header">
          <h3>{title}</h3>
          <button className="btn btn-secondary btn-sm" onClick={onClose}>✕</button>
        </div>
        {children}
      </div>
    </div>
  )
}

// ─── Stats Row ────────────────────────────────────────────────────────────────

function StatsRow({ items }: { items: TaughtQA[] }) {
  const total = items.length
  const verified = items.filter(q => q.verified).length
  const avgRating = total > 0 ? (items.reduce((s, q) => s + q.rating, 0) / total).toFixed(2) : '0.00'
  const totalUsage = items.reduce((s, q) => s + q.usage_count, 0)

  return (
    <div className="stats-row">
      <div className="stat-card">
        <div className="stat-value">{total}</div>
        <div className="stat-label">Tong cau hoi da day</div>
      </div>
      <div className="stat-card">
        <div className="stat-value">{verified}</div>
        <div className="stat-label">Da xac nhan</div>
      </div>
      <div className="stat-card">
        <div className="stat-value">{avgRating}</div>
        <div className="stat-label">Diem trung binh</div>
      </div>
      <div className="stat-card">
        <div className="stat-value">{totalUsage}</div>
        <div className="stat-label">Lan su dung</div>
      </div>
    </div>
  )
}

// ─── QA Form ──────────────────────────────────────────────────────────────────

function QAForm({
  initial,
  tables,
  onSubmit,
  onCancel,
  loading,
}: {
  initial?: Partial<TaughtQA>
  tables: TableInfo[]
  onSubmit: (data: { question: string; sql: string; table_name?: string }) => void
  onCancel: () => void
  loading: boolean
}) {
  const [question, setQuestion] = useState(initial?.question || '')
  const [sql, setSql] = useState(initial?.sql || '')
  const [tableName, setTableName] = useState(initial?.table_name || (tables[0]?.table_name || ''))
  const hasTables = tables.length > 0

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (!question.trim() || !sql.trim()) return
    onSubmit({ question: question.trim(), sql: sql.trim(), table_name: tableName || undefined })
  }

  return (
    <form onSubmit={handleSubmit}>
      <div className="modal-body">
        <div className="form-group">
          <label>Câu hỏi</label>
          <input
            className="form-control"
            placeholder="VD: Doanh thu Sata thang 3 nam 2026"
            value={question}
            onChange={e => setQuestion(e.target.value)}
            required
          />
        </div>
        <div className="form-group">
          <label>SQL</label>
          <textarea
            className="form-control"
            placeholder="SELECT ..."
            rows={5}
            value={sql}
            onChange={e => setSql(e.target.value)}
            required
          />
        </div>
        <div className="form-group">
          <label>Bảng</label>
          <select className="form-control" value={tableName} onChange={e => setTableName(e.target.value)} disabled={!hasTables}>
            {hasTables ? tables.map(t => (
              <option key={t.table_name} value={t.table_name}>{t.table_name}</option>
            )) : (
              <option value="">Khong tai duoc danh sach bang</option>
            )}
          </select>
        </div>
      </div>
      <div className="modal-footer">
        <button type="button" className="btn btn-secondary" onClick={onCancel}>Huy</button>
        <button type="submit" className="btn btn-success" disabled={loading || !question.trim() || !sql.trim() || !hasTables}>
          {loading ? 'Dang luu...' : 'Luu'}
        </button>
      </div>
    </form>
  )
}

// ─── Main TeachPage ───────────────────────────────────────────────────────────

export default function TeachPage() {
  const [items, setItems] = useState<TaughtQA[]>([])
  const [tables, setTables] = useState<TableInfo[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  const [showAdd, setShowAdd] = useState(false)
  const [editItem, setEditItem] = useState<TaughtQA | null>(null)
  const [deleteItem, setDeleteItem] = useState<TaughtQA | null>(null)
  const [saving, setSaving] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)

  // Test retrieval state
  const [testQuestion, setTestQuestion] = useState('')
  const [testLoading, setTestLoading] = useState(false)
  const [testResults, setTestResults] = useState<Layer1Candidate[]>([])
  const [testError, setTestError] = useState<string | null>(null)

  const loadQA = useCallback(async () => {
    try {
      setLoading(true)
      setError(null)
      const qaData = await listQA()
      setItems(qaData.items)
    } catch (error: unknown) {
      setError(getErrorMessage(error, 'Tai danh sach cau hoi that bai'))
    } finally {
      setLoading(false)
    }
  }, [])

  const loadTables = useCallback(async () => {
    try {
      const tableData = await getTables()
      setTables(tableData.tables)
    } catch (error: unknown) {
      console.error('Khong tai duoc danh sach bang:', error)
    }
  }, [])

  useEffect(() => {
    loadQA()
    loadTables()
  }, [loadQA, loadTables])

  const showMsg = (text: string) => {
    setMsg(text)
    setTimeout(() => setMsg(null), 3000)
  }

  const handleSave = async (data: { question: string; sql: string; table_name?: string }) => {
    setSaving(true)
    try {
      const response = await saveQA(data)
      setItems(prev => [response.item, ...prev])
      setShowAdd(false)
      setError(null)
      showMsg('Da them cau hoi thanh cong!')
      void loadQA()
    } catch (error: unknown) {
      setError(getErrorMessage(error, 'Luu that bai'))
    } finally {
      setSaving(false)
    }
  }

  const handleUpdate = async (data: { question: string; sql: string; table_name?: string }) => {
    if (!editItem) return
    setSaving(true)
    try {
      const response = await updateQA(editItem.id, data)
      setItems(prev => prev.map(item => item.id === editItem.id ? response.item : item))
      setEditItem(null)
      setError(null)
      showMsg('Da cap nhat cau hoi!')
      void loadQA()
    } catch (error: unknown) {
      setError(getErrorMessage(error, 'Cap nhat that bai'))
    } finally {
      setSaving(false)
    }
  }

  const handleDelete = async () => {
    if (!deleteItem) return
    try {
      await deleteQA(deleteItem.id)
      setItems(prev => prev.filter(item => item.id !== deleteItem.id))
      setDeleteItem(null)
      setError(null)
      showMsg('Da xoa cau hoi!')
      void loadQA()
    } catch (error: unknown) {
      setError(getErrorMessage(error, 'Xoa that bai'))
    }
  }

  const handleTest = async () => {
    if (!testQuestion.trim()) return
    setTestLoading(true)
    setTestError(null)
    setTestResults([])
    try {
      const res = await retrieveCandidates(testQuestion.trim(), tables[0]?.table_name)
      setTestResults(res.candidates)
    } catch (error: unknown) {
      setTestError(getErrorMessage(error, 'Test that bai'))
    } finally {
      setTestLoading(false)
    }
  }

  const filtered = items.filter(item =>
    item.question.toLowerCase().includes(search.toLowerCase()) ||
    item.sql.toLowerCase().includes(search.toLowerCase())
  )

  const fmtDate = (s: string) => {
    try { return new Date(s).toLocaleString('vi-VN') } catch { return s }
  }

  return (
    <>
      <div className="page-header">
        <div>
          <h1>Day Q&amp;A</h1>
          <p>Them, sua, xoa cac cap cau hoi-SQL da day he thong</p>
        </div>
        <button className="btn btn-primary" onClick={() => setShowAdd(true)}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M12 5v14M5 12h14"/></svg>
          Them cau hoi
        </button>
      </div>

      {msg && <div className="alert alert-success">{msg}</div>}
      {error && (
        <div className="alert alert-error">
          {error}
          <button className="btn btn-sm btn-secondary" style={{ marginLeft: 8 }} onClick={() => setError(null)}>Bo qua</button>
        </div>
      )}

      <StatsRow items={items} />

      {/* ── Test Retrieval ── */}
      <div className="card" style={{ marginBottom: 20 }}>
        <div className="card-header">
          <h2>Test Retrieval — Top 5 cau hoi tuong tu</h2>
        </div>
        <div className="card-body">
          <div style={{ display: 'flex', gap: 8, marginBottom: 16 }}>
            <input
              className="form-control"
              placeholder="Nhap cau hoi de tim cau hoi tuong tu..."
              value={testQuestion}
              onChange={e => setTestQuestion(e.target.value)}
              onKeyDown={e => { if (e.key === 'Enter') void handleTest() }}
              style={{ flex: 1 }}
            />
            <button
              className="btn btn-primary"
              onClick={() => void handleTest()}
              disabled={testLoading || !testQuestion.trim()}
            >
              {testLoading ? 'Dang tim...' : 'Tim top 5'}
            </button>
          </div>

          {testError && (
            <div className="alert alert-error" style={{ marginBottom: 12 }}>{testError}</div>
          )}

          {testResults.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              {testResults.map((c, i) => (
                <div key={c.qa_id} style={{
                  border: '1px solid var(--border)',
                  borderRadius: 8,
                  padding: '12px 14px',
                  background: i === 0 ? '#eff6ff' : 'var(--surface)',
                  borderColor: i === 0 ? 'var(--primary)' : 'var(--border)',
                }}>
                  <div style={{ display: 'flex', alignItems: 'flex-start', gap: 10, marginBottom: 6 }}>
                    <div style={{
                      width: 24, height: 24, borderRadius: '50%',
                      background: i === 0 ? '#f59e0b' : i === 1 ? '#6b7280' : i === 2 ? '#92400e' : 'var(--primary)',
                      color: '#fff', display: 'flex', alignItems: 'center', justifyContent: 'center',
                      fontSize: 12, fontWeight: 700, flexShrink: 0,
                    }}>
                      {i + 1}
                    </div>
                    <div style={{ flex: 1 }}>
                      <div style={{ fontWeight: 500, fontSize: 13, marginBottom: 2 }}>
                        {c.question}
                      </div>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, fontSize: 11, color: 'var(--text-muted)' }}>
                        <span style={{ fontWeight: 600 }}>Final:</span>
                        <span>{(c.final_score * 100).toFixed(1)}%</span>
                        <span style={{ fontWeight: 600 }}>Hybrid:</span>
                        <span>{(c.hybrid_score * 100).toFixed(1)}%</span>
                        {c.score_breakdown?.cross_encoder_score != null && (
                          <>
                            <span style={{ fontWeight: 600 }}>Cross:</span>
                            <span>{(c.score_breakdown.cross_encoder_score * 100).toFixed(1)}%</span>
                          </>
                        )}
                        {c.score_breakdown?.bi_encoder_score != null && (
                          <>
                            <span style={{ fontWeight: 600 }}>BiEnc:</span>
                            <span>{(c.score_breakdown.bi_encoder_score * 100).toFixed(1)}%</span>
                          </>
                        )}
                        {c.score_breakdown?.bm25_score != null && (
                          <>
                            <span style={{ fontWeight: 600 }}>BM25:</span>
                            <span>{(c.score_breakdown.bm25_score * 100).toFixed(1)}%</span>
                          </>
                        )}
                        <span style={{ fontWeight: 600 }}>Fuzzy:</span>
                        <span>{(c.fuzzy_score * 100).toFixed(1)}%</span>
                      </div>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, fontSize: 11, color: 'var(--text-muted)', marginTop: 3 }}>
                        <span style={{ fontWeight: 600 }}>Intent:</span>
                        <span>{c.metadata?.intent || 'unknown'}</span>
                        <span style={{ fontWeight: 600 }}>Metric:</span>
                        <span>{c.metadata?.metric || 'unknown'}</span>
                        <span style={{ fontWeight: 600 }}>Time:</span>
                        <span>{c.metadata?.time_grain || 'none'}</span>
                        <span style={{ fontWeight: 600 }}>Pattern:</span>
                        <span>{c.metadata?.sql_pattern || 'unknown'}</span>
                      </div>
                    </div>
                  </div>
                  <div style={{
                    fontFamily: "'Courier New', monospace",
                    fontSize: 11,
                    background: 'var(--bg)',
                    padding: '6px 10px',
                    borderRadius: 6,
                    whiteSpace: 'pre-wrap',
                    wordBreak: 'break-all',
                    color: 'var(--text-muted)',
                    maxHeight: 60,
                    overflow: 'hidden',
                  }}>
                    {c.sql}
                  </div>
                </div>
              ))}
            </div>
          )}

          {!testLoading && testResults.length === 0 && !testError && !testQuestion && (
            <div style={{ textAlign: 'center', padding: '20px', color: 'var(--text-muted)', fontSize: 13 }}>
              Nhap cau hoi va nhan "Tim top 5" de xem cac cau hoi tuong tu nhat
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h2>Danh sach cau hoi ({filtered.length})</h2>
          <div className="search-input-wrap">
            <span className="search-icon">🔍</span>
            <input
              type="text"
              placeholder="Tim kiem cau hoi hoac SQL..."
              value={search}
              onChange={e => setSearch(e.target.value)}
            />
          </div>
        </div>
        <div className="card-body" style={{ padding: 0 }}>
          {loading ? (
            <div className="empty-state">
              <p>Dang tai...</p>
            </div>
          ) : filtered.length === 0 ? (
            <div className="empty-state">
              <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><path d="M12 17h.01"/></svg>
              <h3>Chua co cau hoi nao</h3>
              <p>Nhan "Them cau hoi" de bat dau day Q&amp;A</p>
            </div>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Cau hoi</th>
                  <th>SQL</th>
                  <th>Bang</th>
                  <th>Diem</th>
                  <th>Su dung</th>
                  <th>Trang thai</th>
                  <th>Tao luc</th>
                  <th className="col-actions">Thao tac</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((item, i) => (
                  <tr key={item.id}>
                    <td style={{ color: 'var(--text-muted)', width: 32 }}>{i + 1}</td>
                    <td style={{ maxWidth: 240 }}>
                      <div style={{ fontWeight: 500 }}>{item.question}</div>
                      <div className="text-muted text-sm">{item.question_norm.slice(0, 40)}...</div>
                    </td>
                    <td style={{ maxWidth: 280 }}>
                      <div className="font-mono" style={{
                        whiteSpace: 'pre-wrap',
                        wordBreak: 'break-all',
                        maxHeight: 60,
                        overflow: 'hidden',
                      }}>{item.sql}</div>
                    </td>
                    <td style={{ whiteSpace: 'nowrap' }}>{item.table_name || '-'}</td>
                    <td>
                      <span className="badge badge-info">{item.rating.toFixed(1)}</span>
                    </td>
                    <td style={{ color: 'var(--text-muted)' }}>{item.usage_count}</td>
                    <td>
                      {item.verified
                        ? <span className="badge badge-success">Xac nhan</span>
                        : <span className="badge badge-warning">Chua xac nhan</span>
                      }
                    </td>
                    <td style={{ color: 'var(--text-muted)', fontSize: 11, whiteSpace: 'nowrap' }}>
                      {fmtDate(item.created_at)}
                    </td>
                    <td>
                      <div className="flex gap-2" style={{ justifyContent: 'flex-end' }}>
                        <button
                          className="btn btn-secondary btn-sm"
                          title="Sua"
                          onClick={() => setEditItem(item)}
                        >Sua</button>
                        <button
                          className="btn btn-danger btn-sm"
                          title="Xoa"
                          onClick={() => setDeleteItem(item)}
                        >Xoa</button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>

      {/* Add Modal */}
      <Modal open={showAdd} onClose={() => setShowAdd(false)} title="Them cau hoi moi">
        <QAForm
          tables={tables}
          onSubmit={handleSave}
          onCancel={() => setShowAdd(false)}
          loading={saving}
        />
      </Modal>

      {/* Edit Modal */}
      <Modal open={!!editItem} onClose={() => setEditItem(null)} title="Sua cau hoi">
        {editItem && (
          <QAForm
            initial={editItem}
            tables={tables}
            onSubmit={handleUpdate}
            onCancel={() => setEditItem(null)}
            loading={saving}
          />
        )}
      </Modal>

      {/* Delete Confirm */}
      <Modal open={!!deleteItem} onClose={() => setDeleteItem(null)} title="Xac nhan xoa">
        <div className="modal-body">
          <p>Xoa cau hoi: <strong>"{deleteItem?.question}"</strong>?</p>
          <p className="text-muted mt-4">Han dong nay se xoa vinh vien khoi he thong day va khong the hoan tac.</p>
        </div>
        <div className="modal-footer">
          <button className="btn btn-secondary" onClick={() => setDeleteItem(null)}>Huy</button>
          <button className="btn btn-danger" onClick={handleDelete}>Xac nhan xoa</button>
        </div>
      </Modal>
    </>
  )
}
