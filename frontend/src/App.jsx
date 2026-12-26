import { useCallback, useEffect, useRef, useState } from 'react'
import { NavLink, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import {
  Activity,
  Camera,
  Cpu,
  History,
  Image as ImageIcon,
  LayoutDashboard,
  Menu,
  RefreshCw,
  ScanLine,
  ShieldCheck,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react'
import { API_BASE_URL, getHealth } from './api'
import CameraLive from './pages/CameraLive'
import Dashboard from './pages/Dashboard'
import ImageDetect from './pages/ImageDetect'
import Records from './pages/Records'

const NAV_ITEMS = [
  { to: '/', label: '运行总览', hint: 'OVERVIEW', icon: LayoutDashboard, end: true },
  { to: '/detect', label: '图片检测', hint: 'IMAGE SCAN', icon: ImageIcon },
  { to: '/camera', label: '实时摄像头', hint: 'LIVE CAMERA', icon: Camera },
  { to: '/records', label: '检测记录', hint: 'HISTORY', icon: History },
]

const PAGE_META = {
  '/': { title: '运行总览', subtitle: 'Overview' },
  '/detect': { title: '图片检测', subtitle: 'Image Detection' },
  '/camera': { title: '实时摄像头', subtitle: 'Live Camera' },
  '/records': { title: '检测记录', subtitle: 'Records' },
}

const STATUS_COPY = {
  checking: '正在连接',
  online: '服务运行正常',
  degraded: '模型未就绪',
  offline: 'Flask 服务离线',
}

function HealthIcon({ state }) {
  if (state === 'online') return <Wifi size={14} />
  if (state === 'offline') return <WifiOff size={14} />
  return <RefreshCw size={14} className={state === 'checking' ? 'spin' : ''} />
}

export default function App() {
  const location = useLocation()
  const [health, setHealth] = useState(null)
  const [healthState, setHealthState] = useState('checking')
  const [lastChecked, setLastChecked] = useState(null)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [clock, setClock] = useState(new Date())
  const inFlightRef = useRef(false)

  const refreshHealth = useCallback(async () => {
    if (inFlightRef.current) return
    inFlightRef.current = true
    try {
      const data = await getHealth()
      setHealth(data)
      setHealthState(data?.model_loaded === false ? 'degraded' : 'online')
    } catch {
      setHealth(null)
      setHealthState('offline')
    } finally {
      setLastChecked(new Date())
      inFlightRef.current = false
    }
  }, [])

  useEffect(() => {
    refreshHealth()
    const timer = window.setInterval(refreshHealth, 10000)
    return () => window.clearInterval(timer)
  }, [refreshHealth])

  useEffect(() => {
    const timer = window.setInterval(() => setClock(new Date()), 1000)
    return () => window.clearInterval(timer)
  }, [])

  useEffect(() => {
    setSidebarOpen(false)
  }, [location.pathname])

  useEffect(() => {
    const meta = PAGE_META[location.pathname] || PAGE_META['/']
    document.title = `${meta.title} · 烟头检测`
  }, [location.pathname])

  const meta = PAGE_META[location.pathname] || PAGE_META['/']
  const online = healthState === 'online'
  const backendReachable = healthState === 'online' || healthState === 'degraded'
  const model = health?.model

  return (
    <div className="app-shell">
      <aside className={`sidebar${sidebarOpen ? ' is-open' : ''}`}>
        <div className="brand">
          <div className="brand-mark">
            <ScanLine size={25} strokeWidth={2.1} />
          </div>
          <div className="brand-copy">
            <div className="brand-title">
              CIGBUTT<span>VISION</span>
            </div>
            <div className="brand-sub">烟头智能检测平台</div>
          </div>
          <button type="button" className="sidebar-close" onClick={() => setSidebarOpen(false)} aria-label="关闭导航">
            <X size={18} />
          </button>
        </div>

        <div className="nav-caption">工作台 / WORKSPACE</div>
        <nav className="nav-list" aria-label="主导航">
          {NAV_ITEMS.map((item, index) => {
            const Icon = item.icon
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}
              >
                <span className="nav-icon">
                  <Icon size={18} />
                </span>
                <span className="nav-copy">
                  <strong>{item.label}</strong>
                  <small>{item.hint}</small>
                </span>
                <span className="nav-step">0{index + 1}</span>
              </NavLink>
            )
          })}
        </nav>

        <div className="sidebar-spacer" />
        <div className="model-card">
          <div className="model-card-icon">
            <Cpu size={20} />
          </div>
          <div>
            <span className="model-card-label">INFERENCE ENGINE</span>
            <strong>YOLO26s</strong>
            <small>{model?.weights_name || '等待模型连接'}</small>
          </div>
        </div>
        <div className="sidebar-footer">
          <div className={`status-line ${healthState}`}>
            <span className="status-dot" />
            <span>{STATUS_COPY[healthState]}</span>
          </div>
          <span className="sidebar-version">V1.0 · SMOKE DETECTION</span>
        </div>
      </aside>

      <div
        className={`sidebar-scrim${sidebarOpen ? ' show' : ''}`}
        role="presentation"
        onClick={() => setSidebarOpen(false)}
      />

      <div className="workspace">
        <header className="topbar">
          <div className="topbar-left">
            <button type="button" className="icon-btn menu-btn" onClick={() => setSidebarOpen(true)} aria-label="打开导航">
              <Menu size={21} />
            </button>
            <div className="topbar-heading">
              <div className="topbar-path">
                烟头检测 <span>/</span> {meta.subtitle}
              </div>
              <h2>{meta.title}</h2>
            </div>
          </div>
          <div className="topbar-right">
            <div className="clock-block">
              <span>LOCAL TIME</span>
              <strong>{clock.toLocaleTimeString('zh-CN', { hour12: false })}</strong>
            </div>
            <button
              type="button"
              className={`api-pill ${healthState}`}
              onClick={refreshHealth}
              title={lastChecked ? `最后检查：${lastChecked.toLocaleTimeString('zh-CN', { hour12: false })}，点击重新检查` : '点击重新检查'}
            >
              <HealthIcon state={healthState} />
              <span>{STATUS_COPY[healthState]}</span>
            </button>
          </div>
        </header>

        <main className="main-content">
          <div className="content-wrap">
            {healthState === 'offline' && (
              <div className="connection-banner" role="status">
                <div className="connection-icon">
                  <WifiOff size={19} />
                </div>
                <div>
                  <strong>尚未连接到 Flask 后端</strong>
                  <span>
                    请先在项目目录运行 <code>run_web.bat</code>，或执行{' '}
                    <code>C:\Users\imlgq\.conda\envs\dl_320\python.exe backend\app.py</code>。当前 API：{API_BASE_URL}
                  </span>
                </div>
                <button type="button" className="btn btn-ghost btn-small" onClick={refreshHealth}>
                  <RefreshCw size={14} /> 重新连接
                </button>
              </div>
            )}
            {healthState === 'degraded' && (
              <div className="connection-banner warning" role="alert">
                <div className="connection-icon">
                  <ShieldCheck size={19} />
                </div>
                <div>
                  <strong>后端已连接，但模型还没有准备好</strong>
                  <span>{health?.model_error || '请先完成模型训练，并确认 runs/train 下存在 best.pt。'}</span>
                </div>
                <button type="button" className="btn btn-ghost btn-small" onClick={refreshHealth}>
                  <RefreshCw size={14} /> 重试
                </button>
              </div>
            )}

            <Routes>
              <Route
                path="/"
                element={<Dashboard health={health} healthState={healthState} online={online} refreshHealth={refreshHealth} />}
              />
              <Route
                path="/detect"
                element={<ImageDetect online={online} healthState={healthState} refreshHealth={refreshHealth} />}
              />
              <Route path="/camera" element={<CameraLive online={online} health={health} />} />
              <Route path="/records" element={<Records online={online} />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </div>

          <footer className="app-footer">
            <span>CIGBUTT VISION · YOLO26 智能视觉检测平台</span>
            <span className="footer-right">
              <Activity size={13} /> {backendReachable ? model?.device || '推理服务在线' : '等待推理服务'}
            </span>
          </footer>
        </main>
      </div>
    </div>
  )
}

