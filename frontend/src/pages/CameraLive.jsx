import { useCallback, useEffect, useRef, useState } from 'react'
import { Camera, Check, Copy, Download, Gauge, ScanLine, Share2, Square, Target, Video, Zap } from 'lucide-react'
import { predictFrame } from '../api'
import { Notice, PageHeader, Spinner } from '../components/Ui'
import { detectionBBox, downloadBlob, formatMs } from '../utils'

const CAPTURE_WIDTH = 640
const FRAME_IMGSZ = 640

function roundedRect(ctx, x, y, width, height, radius) {
  const r = Math.min(radius, width / 2, height / 2)
  ctx.beginPath()
  ctx.moveTo(x + r, y)
  ctx.lineTo(x + width - r, y)
  ctx.quadraticCurveTo(x + width, y, x + width, y + r)
  ctx.lineTo(x + width, y + height - r)
  ctx.quadraticCurveTo(x + width, y + height, x + width - r, y + height)
  ctx.lineTo(x + r, y + height)
  ctx.quadraticCurveTo(x, y + height, x, y + height - r)
  ctx.lineTo(x, y + r)
  ctx.quadraticCurveTo(x, y, x + r, y)
  ctx.closePath()
}

function paintBoxes(ctx, detections, width, height, clear = true) {
  if (clear) ctx.clearRect(0, 0, width, height)
  if (!detections?.length) return
  const lineWidth = Math.max(2, width / 300)
  const fontSize = Math.max(13, Math.round(width / 42))
  detections.forEach((detection) => {
    const [rawX1, rawY1, rawX2, rawY2] = detectionBBox(detection).map(Number)
    const x1 = Math.max(0, Math.min(width, rawX1))
    const y1 = Math.max(0, Math.min(height, rawY1))
    const x2 = Math.max(0, Math.min(width, rawX2))
    const y2 = Math.max(0, Math.min(height, rawY2))
    if (x2 <= x1 || y2 <= y1) return

    ctx.save()
    ctx.lineWidth = lineWidth
    ctx.strokeStyle = '#ff8a3d'
    ctx.shadowColor = 'rgba(0, 0, 0, 0.55)'
    ctx.shadowBlur = 7
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)
    ctx.shadowBlur = 0

    const label = `烟头 ${Math.round((Number(detection.confidence) || 0) * 100)}%`
    ctx.font = `700 ${fontSize}px "Segoe UI", "Microsoft YaHei", sans-serif`
    ctx.textBaseline = 'middle'
    const labelWidth = ctx.measureText(label).width + 16
    const labelHeight = fontSize + 10
    const labelY = y1 - labelHeight >= 0 ? y1 - labelHeight : Math.min(height - labelHeight, y1)
    const labelX = Math.min(x1, Math.max(0, width - labelWidth))
    roundedRect(ctx, labelX, labelY, labelWidth, labelHeight, 6)
    ctx.fillStyle = '#ff8a3d'
    ctx.fill()
    ctx.fillStyle = '#111b26'
    ctx.fillText(label, labelX + 8, labelY + labelHeight / 2 + 0.5)
    ctx.restore()
  })
}

function cameraErrorText(error) {
  const name = error?.name
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return '浏览器拒绝了摄像头权限。请点击地址栏左侧的摄像头/权限图标，允许访问后重试。'
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return '没有检测到可用摄像头，请检查设备连接或摄像头驱动。'
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return '摄像头被其他程序占用，或系统暂时无法读取。请关闭占用摄像头的程序后重试。'
  }
  return `无法打开摄像头：${error?.message || '未知错误'}`
}

export default function CameraLive({ online, health }) {
  const [active, setActive] = useState(false)
  const [starting, setStarting] = useState(false)
  const [boxes, setBoxes] = useState([])
  const [latest, setLatest] = useState(null)
  const [fps, setFps] = useState(0)
  const [frameCount, setFrameCount] = useState(0)
  const [error, setError] = useState('')
  const [conf, setConf] = useState(0.25)
  const [iou, setIou] = useState(0.45)
  const [intervalMs, setIntervalMs] = useState(200)
  const [aspect, setAspect] = useState('16 / 9')
  const [copiedUrl, setCopiedUrl] = useState('')

  const videoRef = useRef(null)
  const overlayRef = useRef(null)
  const captureRef = useRef(null)
  const streamRef = useRef(null)
  const scheduleRef = useRef(null)
  const runIdRef = useRef(0)
  const activeRef = useRef(false)
  const failureRef = useRef(0)
  const frameTimesRef = useRef([])
  const confRef = useRef(conf)
  const iouRef = useRef(iou)
  const intervalRef = useRef(intervalMs)

  confRef.current = conf
  iouRef.current = iou
  intervalRef.current = intervalMs

  const stopCamera = useCallback(() => {
    runIdRef.current += 1
    if (scheduleRef.current) {
      window.clearTimeout(scheduleRef.current)
      scheduleRef.current = null
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.pause()
      videoRef.current.srcObject = null
    }
    activeRef.current = false
    failureRef.current = 0
    frameTimesRef.current = []
    setActive(false)
    setStarting(false)
    setBoxes([])
    setLatest(null)
    setFps(0)
    setFrameCount(0)
    const canvas = overlayRef.current
    const ctx = canvas?.getContext('2d')
    if (canvas && ctx) ctx.clearRect(0, 0, canvas.width, canvas.height)
  }, [])

  useEffect(() => () => stopCamera(), [stopCamera])

  useEffect(() => {
    const canvas = overlayRef.current
    const video = videoRef.current
    if (!canvas) return
    if (video?.videoWidth && (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight)) {
      canvas.width = video.videoWidth
      canvas.height = video.videoHeight
    }
    const ctx = canvas.getContext('2d')
    if (ctx) paintBoxes(ctx, active ? boxes : [], canvas.width, canvas.height)
  }, [boxes, active, aspect])

  function scheduleNext(runId, delay) {
    if (runId !== runIdRef.current) return
    scheduleRef.current = window.setTimeout(() => {
      runLoop(runId)
    }, Math.max(0, delay))
  }

  async function runLoop(runId) {
    if (runId !== runIdRef.current || !activeRef.current) return
    const video = videoRef.current
    if (!video || video.readyState < 2 || !video.videoWidth) {
      scheduleNext(runId, 160)
      return
    }
    const startedAt = performance.now()
    try {
      const capture = captureRef.current || document.createElement('canvas')
      captureRef.current = capture
      const scale = Math.min(1, CAPTURE_WIDTH / video.videoWidth)
      capture.width = Math.max(1, Math.round(video.videoWidth * scale))
      capture.height = Math.max(1, Math.round(video.videoHeight * scale))
      const captureCtx = capture.getContext('2d')
      captureCtx.drawImage(video, 0, 0, capture.width, capture.height)
      const blob = await new Promise((resolve) => capture.toBlob(resolve, 'image/jpeg', 0.72))
      if (runId !== runIdRef.current) return
      if (!blob) throw new Error('无法捕获摄像头画面')

      const data = await predictFrame(blob, { conf: confRef.current, iou: iouRef.current, imgsz: FRAME_IMGSZ })
      if (runId !== runIdRef.current) return
      const finishedAt = performance.now()
      failureRef.current = 0
      setBoxes(Array.isArray(data.detections) ? data.detections : [])
      setLatest(data)
      setFrameCount((count) => count + 1)
      const times = frameTimesRef.current
      times.push(finishedAt)
      while (times.length > 1 && finishedAt - times[0] > 2200) times.shift()
      setFps(times.length > 1 ? ((times.length - 1) * 1000) / (times[times.length - 1] - times[0]) : 0)
      setError('')
      scheduleNext(runId, Math.max(0, intervalRef.current - (finishedAt - startedAt)))
    } catch (err) {
      if (runId !== runIdRef.current) return
      failureRef.current += 1
      if (failureRef.current >= 3) {
        setError(`实时检测连续失败：${err.message || '请检查 Flask 后端'}。已停止摄像头。`)
        stopCamera()
        return
      }
      scheduleNext(runId, Math.min(1200, intervalRef.current + 200))
    }
  }

  async function startCamera() {
    if (activeRef.current || starting) return
    if (!online) {
      setError('Flask 模型服务离线，无法开始实时检测。请先运行 run_web.bat。')
      return
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('当前浏览器不支持摄像头访问。请使用最新版 Chrome 或 Edge，并通过 http://127.0.0.1 或 localhost 打开。')
      return
    }
    setStarting(true)
    setError('')
    const runId = runIdRef.current + 1
    runIdRef.current = runId
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'environment' },
      })
      if (runId !== runIdRef.current) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }
      streamRef.current = stream
      const video = videoRef.current
      if (!video) throw new Error('摄像头组件尚未准备好')
      video.srcObject = stream
      await video.play()
      if (!video.videoWidth) {
        await new Promise((resolve) => {
          const done = () => resolve()
          video.addEventListener('loadedmetadata', done, { once: true })
          window.setTimeout(done, 1200)
        })
      }
      if (runId !== runIdRef.current) return
      if (video.videoWidth && video.videoHeight) setAspect(`${video.videoWidth} / ${video.videoHeight}`)
      frameTimesRef.current = []
      failureRef.current = 0
      setBoxes([])
      setLatest(null)
      setFps(0)
      setFrameCount(0)
      activeRef.current = true
      setActive(true)
      setStarting(false)
      runLoop(runId)
    } catch (err) {
      if (runId === runIdRef.current) {
        stopCamera()
        setError(cameraErrorText(err))
        setStarting(false)
      }
    }
  }

  const saveSnapshot = () => {
    const video = videoRef.current
    if (!video?.videoWidth) return
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const ctx = canvas.getContext('2d')
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    paintBoxes(ctx, boxes, canvas.width, canvas.height, false)
    canvas.toBlob((blob) => {
      if (blob) downloadBlob(blob, `烟头实时抓拍_${Date.now()}.jpg`)
    }, 'image/jpeg', 0.92)
  }

  const lanUrls = health?.access?.lan_urls || []

  const copyLanUrl = async (url) => {
    try {
      await navigator.clipboard.writeText(url)
      setCopiedUrl(url)
      window.setTimeout(() => setCopiedUrl(''), 1800)
    } catch {
      window.prompt('复制下面的局域网访问地址：', url)
    }
  }

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="LIVE CAMERA"
        title="实时摄像头"
        description="浏览器逐帧捕获摄像头画面，Flask 调用 YOLO26s 推理并返回检测框，实现低延迟的实时烟头检测。"
        actions={
          <div className={`head-chip${active ? ' live' : ''}`}>
            <span className="live-dot" /> {active ? 'LIVE · 实时检测中' : 'CAMERA · 待机'}
          </div>
        }
      />

      {lanUrls.length > 0 && (
        <section className="lan-access" aria-label="局域网共享访问">
          <span className="lan-access-icon">
            <Share2 size={21} />
          </span>
          <div className="lan-access-main">
            <div className="lan-access-head">
              <strong>其他电脑也能用：让同一 Wi-Fi/局域网的人打开下面的地址</strong>
              <span>每个访问者使用的是自己电脑的摄像头，画面会发送到本机 Flask 做实时检测。</span>
            </div>
            <div className="lan-url-list">
              {lanUrls.map((url) => (
                <button type="button" key={url} onClick={() => copyLanUrl(url)} title="点击复制访问地址">
                  <code>{url}</code>
                  {copiedUrl === url ? <Check size={14} /> : <Copy size={14} />}
                </button>
              ))}
            </div>
            <p>
              首次打开会提示“连接不是私人连接”：点击 <b>高级 → 继续前往</b>（自签名证书），再点击“允许”使用摄像头。其他人的电脑必须与本机在同一局域网，Windows 防火墙需允许 Python 访问专用网络。
            </p>
          </div>
        </section>
      )}

      {error && <Notice type="error">{error}</Notice>}

      <div className="camera-layout">
        <article className="panel camera-panel">
          <div className="panel-head compact-head">
            <div>
              <div className="panel-kicker">CAMERA VIEW</div>
              <h2>实时画面</h2>
            </div>
            <div className="camera-head-meta">
              <span className={active ? 'is-live' : ''}>
                <span className="live-dot" /> {active ? 'LIVE' : 'OFFLINE'}
              </span>
              <strong>{active ? `${fps.toFixed(1)} FPS` : '— FPS'}</strong>
            </div>
          </div>

          <div className="camera-stage" style={{ aspectRatio: aspect }}>
            <video ref={videoRef} className="camera-video" autoPlay muted playsInline />
            <canvas ref={overlayRef} className="camera-overlay" width="1280" height="720" />
            {active && <span className="scan-beam" />}

            <div className="camera-hud hud-top">
              <span className={`hud-badge${active ? ' live' : ''}`}>
                <span className="live-dot" /> {active ? 'REC · AI LIVE' : 'STANDBY'}
              </span>
              {active && <span className="hud-badge subtle">{latest?.device || health?.device || 'GPU'}</span>}
            </div>

            {!active && (
              <div className="camera-placeholder">
                <span className="camera-orb">
                  <Camera size={34} />
                </span>
                <h3>{starting ? '正在请求摄像头…' : '摄像头尚未开启'}</h3>
                <p>{starting ? '请在浏览器弹窗中允许访问摄像头。' : '点击右侧“开启摄像头”，允许浏览器使用摄像头后即可开始实时检测。'}</p>
              </div>
            )}

            {active && (
              <div className="camera-hud hud-bottom">
                <span className="hud-count">
                  <Target size={16} /> 当前画面 <strong>{boxes.length}</strong> 个烟头
                </span>
                <button type="button" className="hud-button" onClick={saveSnapshot} disabled={!boxes.length}>
                  <Download size={15} /> 抓拍当前画面
                </button>
              </div>
            )}
          </div>

          <div className="camera-footnote">
            <ScanLine size={15} />
            <span>检测框直接叠加在浏览器画面上；原始视频不会上传保存，只有压缩后的临时帧会发送给 Flask 推理。</span>
          </div>
        </article>

        <aside className="panel camera-side">
          <div className="panel-head compact-head">
            <div>
              <div className="panel-kicker">CONTROL PANEL</div>
              <h2>实时控制</h2>
            </div>
            <span className="panel-icon">
              <Video size={18} />
            </span>
          </div>

          <div className="camera-toggle">
            {active ? (
              <button type="button" className="btn btn-stop btn-block" onClick={stopCamera}>
                <Square size={16} fill="currentColor" /> 停止摄像头
              </button>
            ) : (
              <button type="button" className="btn btn-primary btn-block" onClick={startCamera} disabled={!online || starting}>
                {starting ? <Spinner size={17} /> : <Video size={18} />}
                {starting ? '正在开启…' : '开启摄像头'}
              </button>
            )}
          </div>
          {!online && <p className="control-tip">Flask 模型服务离线，请先启动 run_web.bat。</p>}

          <div className="control-stack camera-controls">
            <label className="field">
              <div className="field-head">
                <span>置信度 <em>CONF</em></span>
                <strong>{conf.toFixed(2)}</strong>
              </div>
              <input
                type="range"
                min="0.05"
                max="0.9"
                step="0.05"
                value={conf}
                onChange={(event) => setConf(Number(event.target.value))}
                style={{ '--range-progress': `${((conf - 0.05) / 0.85) * 100}%` }}
              />
            </label>
            <label className="field">
              <div className="field-head">
                <span>NMS IoU <em>IOU</em></span>
                <strong>{iou.toFixed(2)}</strong>
              </div>
              <input
                type="range"
                min="0.1"
                max="0.9"
                step="0.05"
                value={iou}
                onChange={(event) => setIou(Number(event.target.value))}
                style={{ '--range-progress': `${((iou - 0.1) / 0.8) * 100}%` }}
              />
            </label>
            <label className="field">
              <div className="field-head">
                <span>刷新间隔 <em>INTERVAL</em></span>
                <strong>{intervalMs} ms</strong>
              </div>
              <input
                type="range"
                min="100"
                max="800"
                step="50"
                value={intervalMs}
                onChange={(event) => setIntervalMs(Number(event.target.value))}
                style={{ '--range-progress': `${((intervalMs - 100) / 700) * 100}%` }}
              />
              <div className="field-foot">
                <span>更快响应</span>
                <span>更低占用</span>
              </div>
            </label>
          </div>

          <div className="camera-metrics-grid">
            <div className="camera-metric">
              <span>
                <Target size={15} /> 当前目标
              </span>
              <strong>{boxes.length}</strong>
            </div>
            <div className="camera-metric">
              <span>
                <Gauge size={15} /> 推理耗时
              </span>
              <strong>{latest ? formatMs(latest.inference_ms, 0) : '—'}</strong>
            </div>
            <div className="camera-metric">
              <span>
                <Zap size={15} /> 实时帧率
              </span>
              <strong>{fps > 0 ? `${fps.toFixed(1)} fps` : '—'}</strong>
            </div>
            <div className="camera-metric">
              <span>
                <ScanLine size={15} /> 累计处理
              </span>
              <strong>{frameCount} 帧</strong>
            </div>
          </div>

          <div className="camera-tip">
            <strong>实时检测说明</strong>
            <p>浏览器会自动缩放并压缩每一帧后上传到 Flask；实时帧只返回检测结果，不会写入历史记录。需要保存照片时，使用“抓拍当前画面”或“图片检测”。</p>
          </div>
        </aside>
      </div>
    </div>
  )
}
