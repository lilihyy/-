import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import {
  ChevronLeft,
  ChevronRight,
  Clock,
  Download,
  Eye,
  History,
  Image as ImageIcon,
  RefreshCw,
  Search,
  Server,
  Trash2,
} from 'lucide-react'
import { assetUrl, clearRecords, getRecord, getRecords } from '../api'
import DetectionList from '../components/DetectionList'
import { EmptyState, LoadingBlock, Modal, Notice, PageHeader, Spinner } from '../components/Ui'
import { formatDateTime, formatMs, totalOf } from '../utils'

const PAGE_SIZE = 8

export default function Records({ online }) {
  const location = useLocation()
  const [records, setRecords] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [search, setSearch] = useState('')
  const [page, setPage] = useState(1)
  const [selected, setSelected] = useState(null)
  const [confirmOpen, setConfirmOpen] = useState(false)
  const [clearing, setClearing] = useState(false)

  const load = useCallback(
    async (silent = false) => {
      if (!online) {
        setLoading(false)
        return
      }
      if (!silent) setLoading(true)
      try {
        const data = await getRecords(120)
        setRecords(Array.isArray(data) ? data : [])
        setError('')
      } catch (err) {
        setError(err.message || '加载检测记录失败')
      } finally {
        if (!silent) setLoading(false)
      }
    },
    [online],
  )

  useEffect(() => {
    load()
  }, [load])

  useEffect(() => {
    const openId = location.state?.openId
    if (!openId || !online) return undefined
    let alive = true
    getRecord(openId)
      .then((data) => {
        if (alive) setSelected(data)
      })
      .catch((err) => {
        if (alive) setError(err.message || '加载记录详情失败')
      })
    return () => {
      alive = false
    }
  }, [location.state, online])

  const filtered = useMemo(() => {
    const keyword = search.trim().toLowerCase()
    if (!keyword) return records
    return records.filter((record) => {
      const haystack = `${record.filename || ''} ${record.id || ''} ${record.device || ''}`.toLowerCase()
      return haystack.includes(keyword)
    })
  }, [records, search])

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE))
  const currentPage = Math.min(page, totalPages)
  const pageRecords = filtered.slice((currentPage - 1) * PAGE_SIZE, currentPage * PAGE_SIZE)

  const onClear = async () => {
    if (clearing) return
    setClearing(true)
    try {
      await clearRecords()
      setRecords([])
      setSelected(null)
      setConfirmOpen(false)
      setPage(1)
      setError('')
    } catch (err) {
      setError(err.message || '清空记录失败')
    } finally {
      setClearing(false)
    }
  }

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="DETECTION HISTORY"
        title="检测记录"
        description="每一次图片检测都会自动保存：带框结果、目标数量、置信度与耗时均可回看。"
        actions={
          <>
            <button type="button" className="btn btn-secondary btn-small" onClick={() => load()} disabled={!online || loading}>
              {loading ? <Spinner size={14} /> : <RefreshCw size={14} />} 刷新
            </button>
            <button
              type="button"
              className="btn btn-danger-ghost btn-small"
              onClick={() => setConfirmOpen(true)}
              disabled={!records.length || !online}
            >
              <Trash2 size={14} /> 清空记录
            </button>
          </>
        }
      />

      {error && online && (
        <Notice type="error" onRetry={() => load()}>
          {error}
        </Notice>
      )}

      <section className="panel records-panel">
        <div className="records-toolbar">
          <div className="search-box">
            <Search size={16} />
            <input
              type="search"
              value={search}
              onChange={(event) => {
                setSearch(event.target.value)
                setPage(1)
              }}
              placeholder="搜索文件名、设备或记录 ID…"
              aria-label="搜索检测记录"
            />
          </div>
          <div className="records-count">
            <History size={15} />
            共 <strong>{filtered.length}</strong> 条记录
            {search && <span>（全部 {records.length} 条）</span>}
          </div>
        </div>

        {loading ? (
          <LoadingBlock label="正在加载检测记录…" />
        ) : !online ? (
          <EmptyState
            icon={Server}
            title="Flask 服务尚未连接"
            description="请先启动 Web 后端，检测记录会自动出现在这里。"
          />
        ) : records.length === 0 ? (
          <EmptyState
            icon={History}
            title="还没有检测记录"
            description="上传一张现场照片完成检测，结果会自动保存在这里。"
            action={
              <Link className="btn btn-primary btn-small" to="/detect">
                <ImageIcon size={15} /> 去图片检测
              </Link>
            }
          />
        ) : filtered.length === 0 ? (
          <EmptyState
            icon={Search}
            title="没有匹配的记录"
            description={`没有找到包含“${search}”的检测记录，换个关键词试试。`}
            action={
              <button type="button" className="btn btn-secondary btn-small" onClick={() => setSearch('')}>
                清空搜索
              </button>
            }
          />
        ) : (
          <>
            <div className="table-scroll">
              <table className="records-table">
                <thead>
                  <tr>
                    <th>检测画面</th>
                    <th>文件 / 记录</th>
                    <th>识别结果</th>
                    <th>推理耗时</th>
                    <th>检测时间</th>
                    <th aria-label="操作" />
                  </tr>
                </thead>
                <tbody>
                  {pageRecords.map((record) => (
                    <tr key={record.id} onClick={() => setSelected(record)} tabIndex={0} onKeyDown={(event) => event.key === 'Enter' && setSelected(record)}>
                      <td>
                        <img
                          className="record-thumb"
                          src={assetUrl(record.result_image_url || record.image_url)}
                          alt={record.filename || '检测结果'}
                          loading="lazy"
                        />
                      </td>
                      <td>
                        <div className="record-file">
                          <strong title={record.filename}>{record.filename || '未命名图片'}</strong>
                          <span>#{String(record.id || '').slice(0, 8)}</span>
                        </div>
                      </td>
                      <td>
                        <div className="record-result">
                          <span className={`result-count${totalOf(record) === 0 ? ' zero' : ''}`}>
                            {totalOf(record)} <small>个烟头</small>
                          </span>
                          <small>{record.device || '—'}</small>
                        </div>
                      </td>
                      <td>
                        <span className="ms-chip">{formatMs(record.inference_ms)}</span>
                      </td>
                      <td>
                        <span className="time-cell">
                          <Clock size={14} /> {formatDateTime(record.created_at)}
                        </span>
                      </td>
                      <td>
                        <button
                          type="button"
                          className="icon-btn row-view"
                          onClick={(event) => {
                            event.stopPropagation()
                            setSelected(record)
                          }}
                          aria-label="查看记录详情"
                        >
                          <Eye size={18} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="pagination">
              <span>
                第 {currentPage} / {totalPages} 页 · 每页 {PAGE_SIZE} 条
              </span>
              <div className="pagination-buttons">
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => setPage((value) => Math.max(1, value - 1))}
                  disabled={currentPage <= 1}
                  aria-label="上一页"
                >
                  <ChevronLeft size={18} />
                </button>
                {Array.from({ length: totalPages }, (_, index) => index + 1).map((number) => (
                  <button
                    type="button"
                    key={number}
                    className={`page-number${number === currentPage ? ' active' : ''}`}
                    onClick={() => setPage(number)}
                  >
                    {number}
                  </button>
                ))}
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => setPage((value) => Math.min(totalPages, value + 1))}
                  disabled={currentPage >= totalPages}
                  aria-label="下一页"
                >
                  <ChevronRight size={18} />
                </button>
              </div>
            </div>
          </>
        )}
      </section>

      <Modal
        open={Boolean(selected)}
        onClose={() => setSelected(null)}
        title={selected?.filename || '检测详情'}
        subtitle={
          selected
            ? `记录 #${String(selected.id || '').slice(0, 8)} · ${formatDateTime(selected.created_at)} · ${selected.device || '—'}`
            : ''
        }
        footer={
          <>
            {selected && (
              <a
                className="btn btn-secondary btn-small"
                href={assetUrl(selected.result_image_url)}
                target="_blank"
                rel="noreferrer"
                download
              >
                <Download size={15} /> 下载结果图
              </a>
            )}
            <button type="button" className="btn btn-primary btn-small" onClick={() => setSelected(null)}>
              关闭
            </button>
          </>
        }
      >
        {selected && (
          <div className="record-detail">
            <div className="record-detail-image">
              <img src={assetUrl(selected.result_image_url || selected.image_url)} alt="检测结果大图" />
            </div>
            <div className="record-detail-side">
              <div className="detail-stats">
                <div>
                  <span>识别烟头</span>
                  <strong>
                    {totalOf(selected)}
                    <small>个</small>
                  </strong>
                </div>
                <div>
                  <span>推理耗时</span>
                  <strong>{formatMs(selected.inference_ms)}</strong>
                </div>
                <div>
                  <span>置信度</span>
                  <strong>{Number(selected.conf ?? 0.25).toFixed(2)}</strong>
                </div>
                <div>
                  <span>IoU</span>
                  <strong>{Number(selected.iou ?? 0.45).toFixed(2)}</strong>
                </div>
              </div>
              <div className="subhead detail-subhead">
                <div>
                  <span>目标明细</span>
                  <small>DETECTIONS</small>
                </div>
                <strong>{selected.detections?.length || 0}</strong>
              </div>
              <DetectionList detections={selected.detections || []} compact />
            </div>
          </div>
        )}
      </Modal>

      <Modal
        open={confirmOpen}
        onClose={() => !clearing && setConfirmOpen(false)}
        title="清空全部检测记录？"
        subtitle="该操作只会删除 SQLite 历史记录，不会删除已经保存的结果图；操作不可恢复。"
        size="sm"
        footer={
          <>
            <button type="button" className="btn btn-secondary btn-small" onClick={() => setConfirmOpen(false)} disabled={clearing}>
              取消
            </button>
            <button type="button" className="btn btn-danger btn-small" onClick={onClear} disabled={clearing}>
              {clearing ? <Spinner size={14} /> : <Trash2 size={14} />} 确认清空
            </button>
          </>
        }
      >
        <p className="confirm-copy">确认后将移除 {records.length} 条检测记录，看板统计数据也会随之清空。</p>
      </Modal>
    </div>
  )
}
