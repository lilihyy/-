import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowUpRight,
  Camera,
  Clock,
  Cpu,
  Gauge,
  History,
  Image as ImageIcon,
  RefreshCw,
  ScanLine,
  Server,
  Sparkles,
  Target,
} from 'lucide-react'
import { assetUrl, getRecords, getStats } from '../api'
import { EmptyState, LoadingBlock, Notice } from '../components/Ui'
import { formatChartDay, formatDateTime, formatMs, formatNumber, totalOf } from '../utils'

const EMPTY_DAILY = Array.from({ length: 7 }, (_, index) => ({
  date: '',
  records: 0,
  detections: 0,
  index,
}))

export default function Dashboard({ health, healthState, online, refreshHealth }) {
  const [stats, setStats] = useState(null)
  const [records, setRecords] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const load = useCallback(
    async (silent = false) => {
      if (!online) {
        setLoading(false)
        return
      }
      if (!silent) setLoading(true)
      try {
        const [statsData, recordsData] = await Promise.all([getStats(), getRecords(6)])
        setStats(statsData)
        setRecords(Array.isArray(recordsData) ? recordsData : [])
        setError('')
      } catch (err) {
        setError(err.message || '加载运行数据失败')
      } finally {
        if (!silent) setLoading(false)
      }
    },
    [online],
  )

  useEffect(() => {
    load()
    const timer = window.setInterval(() => load(true), 30000)
    return () => window.clearInterval(timer)
  }, [load])

  const model = health?.model
  const daily = stats?.daily?.length ? stats.daily : EMPTY_DAILY
  const maxDetections = useMemo(
    () => Math.max(1, ...daily.map((item) => Number(item.detections) || 0)),
    [daily],
  )

  const statCards = [
    {
      label: '累计图片检测',
      value: stats ? formatNumber(stats.total_records) : '—',
      unit: '次',
      hint: stats ? `今日新增 ${stats.today_records} 次` : '连接服务后统计',
      icon: ScanLine,
      tone: 'orange',
    },
    {
      label: '累计识别烟头',
      value: stats ? formatNumber(stats.total_detections) : '—',
      unit: '个',
      hint: '所有已保存检测的检出总数',
      icon: Target,
      tone: 'green',
    },
    {
      label: '平均推理耗时',
      value: stats && stats.total_records > 0 ? formatMs(stats.avg_inference_ms) : '—',
      unit: '',
      hint: '包含图像预处理与后处理',
      icon: Gauge,
      tone: 'blue',
    },
    {
      label: '当前推理设备',
      value: online ? (String(health?.device || '').startsWith('GPU') ? 'GPU' : health?.device || '在线') : '—',
      unit: '',
      hint: model?.gpu?.name || model?.device || '等待模型连接',
      icon: Cpu,
      tone: 'violet',
    },
  ]

  return (
    <div className="page-stack">
      <section className="hero">
        <div className="hero-copy">
          <div className="hero-badge">
            <Sparkles size={14} /> YOLO26s · 单类别烟头检测
          </div>
          <h1>
            让散落的烟头，
            <br />
            <span>在镜头下无处遁形。</span>
          </h1>
          <p>
            上传现场照片，或打开摄像头实时扫描。YOLO26 模型会在毫秒间锁定目标，
            将每一次识别沉淀为可追溯的检测记录。
          </p>
          <div className="hero-actions">
            <Link className="btn btn-primary" to="/detect">
              <ImageIcon size={17} /> 开始图片检测 <ArrowUpRight size={16} />
            </Link>
            <Link className="btn btn-hero-ghost" to="/camera">
              <Camera size={17} /> 打开实时摄像头
            </Link>
          </div>
        </div>
        <div className="hero-visual" aria-hidden="true">
          <div className="radar">
            <span className="radar-ring ring-one" />
            <span className="radar-ring ring-two" />
            <span className="radar-ring ring-three" />
            <span className="radar-axis axis-x" />
            <span className="radar-axis axis-y" />
            <span className="radar-sweep" />
            <span className="radar-core">
              <Target size={34} strokeWidth={1.7} />
            </span>
            <span className="radar-blip blip-one" />
            <span className="radar-blip blip-two" />
            <span className="radar-blip blip-three" />
          </div>
          <div className="radar-note note-top">
            <span>MODEL</span>
            <strong>YOLO26s</strong>
          </div>
          <div className="radar-note note-bottom">
            <span>CLASS</span>
            <strong>cig_butt</strong>
          </div>
        </div>
      </section>

      {error && online && (
        <Notice type="error" onRetry={() => load()}>
          {error}
        </Notice>
      )}

      <section className="stats-grid" aria-label="关键指标">
        {statCards.map((card) => {
          const Icon = card.icon
          return (
            <article className={`stat-card tone-${card.tone}`} key={card.label}>
              <div className="stat-top">
                <span>{card.label}</span>
                <span className="stat-icon">
                  <Icon size={19} />
                </span>
              </div>
              <div className="stat-value">
                <strong>{card.value}</strong>
                {card.unit && <span>{card.unit}</span>}
              </div>
              <div className="stat-hint">{card.hint}</div>
            </article>
          )
        })}
      </section>

      <section className="dash-grid">
        <article className="panel trend-panel">
          <div className="panel-head">
            <div>
              <div className="panel-kicker">7-DAY ACTIVITY</div>
              <h2>近 7 天检测趋势</h2>
            </div>
            <span className="panel-badge">
              <Clock size={14} /> 按自然日统计
            </span>
          </div>
          <div className="trend-summary">
            <div>
              <span>近 7 天图片检测</span>
              <strong>{stats ? formatNumber(daily.reduce((sum, item) => sum + Number(item.records || 0), 0)) : '—'}</strong>
            </div>
            <div>
              <span>近 7 天识别烟头</span>
              <strong>{stats ? formatNumber(daily.reduce((sum, item) => sum + Number(item.detections || 0), 0)) : '—'}</strong>
            </div>
          </div>
          <div className="chart-bars" role="img" aria-label="近 7 天识别烟头数量柱状图">
            {daily.map((item, index) => {
              const count = Number(item.detections) || 0
              const height = count > 0 ? Math.max(8, Math.round((count / maxDetections) * 100)) : 3
              return (
                <div
                  className={`bar-col${count === 0 ? ' is-zero' : ''}`}
                  key={`${item.date || 'empty'}-${index}`}
                  title={item.date ? `${item.date}：${item.records} 次检测，识别 ${item.detections} 个烟头` : '暂无数据'}
                >
                  <span className="bar-value">{count > 0 ? count : ''}</span>
                  <div className="bar-track">
                    <span className="bar-fill" style={{ height: `${height}%` }} />
                  </div>
                  <span className="bar-label">{item.date ? formatChartDay(item.date) : '—'}</span>
                </div>
              )
            })}
          </div>
        </article>

        <article className="panel recent-panel">
          <div className="panel-head">
            <div>
              <div className="panel-kicker">RECENT RECORDS</div>
              <h2>最近检测</h2>
            </div>
            <Link className="text-link" to="/records">
              全部记录 <ArrowUpRight size={15} />
            </Link>
          </div>
          {loading ? (
            <LoadingBlock label="正在加载最近检测…" />
          ) : !online ? (
            <EmptyState
              icon={Server}
              title="等待 Flask 服务"
              description="启动后端后，这里会出现最新的检测结果。"
              action={
                <button type="button" className="btn btn-secondary btn-small" onClick={refreshHealth}>
                  <RefreshCw size={14} /> 检查连接
                </button>
              }
            />
          ) : records.length === 0 ? (
            <EmptyState
              icon={History}
              title="还没有检测记录"
              description="上传一张现场照片，开始第一次烟头识别。"
              action={
                <Link className="btn btn-secondary btn-small" to="/detect">
                  <ImageIcon size={14} /> 去检测
                </Link>
              }
            />
          ) : (
            <div className="recent-list">
              {records.map((record) => (
                <Link className="recent-row" to="/records" state={{ openId: record.id }} key={record.id}>
                  <img
                    className="recent-thumb"
                    src={assetUrl(record.result_image_url || record.image_url)}
                    alt={record.filename || '检测结果'}
                    loading="lazy"
                  />
                  <div className="recent-main">
                    <strong title={record.filename}>{record.filename || '未命名图片'}</strong>
                    <span>{formatDateTime(record.created_at)}</span>
                  </div>
                  <div className="recent-side">
                    <span className="count-chip">{totalOf(record)} 个烟头</span>
                    <small>{formatMs(record.inference_ms)}</small>
                  </div>
                </Link>
              ))}
            </div>
          )}
        </article>
      </section>

      <section className="system-strip">
        <div className="system-cell">
          <span className="system-icon">
            <Cpu size={19} />
          </span>
          <div>
            <span>模型权重</span>
            <strong title={model?.weights_path}>{model?.weights_name || '未连接'}</strong>
          </div>
        </div>
        <div className="system-cell">
          <span className="system-icon">
            <ScanLine size={19} />
          </span>
          <div>
            <span>识别类别</span>
            <strong>1 类 · 烟头（cig_butt）</strong>
          </div>
        </div>
        <div className="system-cell">
          <span className="system-icon">
            <Server size={19} />
          </span>
          <div>
            <span>Web 服务</span>
            <strong>Flask API · {healthState === 'online' ? '在线' : healthState === 'degraded' ? '模型未就绪' : '离线'}</strong>
          </div>
        </div>
      </section>
    </div>
  )
}
