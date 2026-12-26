import { useEffect, useRef, useState } from 'react'
import {
  CheckCircle2,
  Download,
  Image as ImageIcon,
  RefreshCw,
  ScanLine,
  SlidersHorizontal,
  UploadCloud,
} from 'lucide-react'
import { assetUrl, predictImage } from '../api'
import DetectionList from '../components/DetectionList'
import { Notice, PageHeader, Spinner } from '../components/Ui'
import { formatMs, percent } from '../utils'

const MAX_FILE_BYTES = 16 * 1024 * 1024
const IMG_SIZES = [320, 640, 960]

export default function ImageDetect({ online, healthState, refreshHealth }) {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [dragging, setDragging] = useState(false)
  const [conf, setConf] = useState(0.25)
  const [iou, setIou] = useState(0.45)
  const [imgsz, setImgsz] = useState(640)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState('')
  const inputRef = useRef(null)

  useEffect(() => {
    if (!preview) return undefined
    return () => URL.revokeObjectURL(preview)
  }, [preview])

  const chooseFile = (nextFile) => {
    if (!nextFile) return
    if (!nextFile.type.startsWith('image/')) {
      setError('请选择图片文件（JPG、PNG、BMP 或 WEBP）。')
      return
    }
    if (nextFile.size > MAX_FILE_BYTES) {
      setError('图片文件不能超过 16 MB，请压缩后重试。')
      return
    }
    setError('')
    setFile(nextFile)
    setPreview(URL.createObjectURL(nextFile))
    setResult(null)
    setProgress(0)
  }

  const onDrop = (event) => {
    event.preventDefault()
    setDragging(false)
    const dropped = event.dataTransfer?.files?.[0]
    chooseFile(dropped)
  }

  const runDetection = async () => {
    if (!file || loading) return
    if (!online) {
      setError('尚未连接到可用的 Flask 模型服务，请先启动 run_web.bat。')
      return
    }
    setLoading(true)
    setError('')
    setProgress(0)
    setResult(null)
    try {
      const data = await predictImage(file, { conf, iou, imgsz }, setProgress)
      setResult(data)
      refreshHealth?.()
    } catch (err) {
      setError(err.message || '检测失败，请稍后重试。')
    } finally {
      setLoading(false)
    }
  }

  const averageConfidence = result?.detections?.length
    ? result.detections.reduce((sum, item) => sum + Number(item.confidence || 0), 0) / result.detections.length
    : null

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="IMAGE DETECTION"
        title="图片检测"
        description="上传一张现场照片，YOLO26s 会标出每一个烟头，并记录置信度、位置与推理耗时。"
        actions={
          <div className="head-chip">
            <ScanLine size={15} /> 单类别 · 烟头
          </div>
        }
      />

      {error && <Notice type="error">{error}</Notice>}

      <div className="detect-grid">
        <article className="panel upload-panel">
          <div className="panel-head compact-head">
            <div>
              <div className="panel-kicker">INPUT IMAGE</div>
              <h2>待检测图片</h2>
            </div>
            {preview && (
              <button type="button" className="text-btn" onClick={() => inputRef.current?.click()}>
                <RefreshCw size={14} /> 更换图片
              </button>
            )}
          </div>

          <input
            ref={inputRef}
            className="visually-hidden"
            type="file"
            accept="image/jpeg,image/png,image/webp,image/bmp"
            onChange={(event) => {
              chooseFile(event.target.files?.[0])
              event.target.value = ''
            }}
          />

          <div
            className={`dropzone${dragging ? ' is-dragging' : ''}${preview ? ' has-preview' : ''}`}
            role="button"
            tabIndex={0}
            onClick={() => inputRef.current?.click()}
            onKeyDown={(event) => {
              if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault()
                inputRef.current?.click()
              }
            }}
            onDragOver={(event) => {
              event.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
          >
            {preview ? (
              <>
                <img className="preview-image" src={preview} alt="待检测图片预览" />
                <span className="preview-hint">
                  <UploadCloud size={15} /> 点击或拖拽可更换图片
                </span>
              </>
            ) : (
              <div className="dropzone-empty">
                <span className="upload-orb">
                  <UploadCloud size={30} />
                </span>
                <h3>拖拽图片到这里</h3>
                <p>或者点击选择本地图片</p>
                <span className="dropzone-tags">JPG · PNG · WEBP · BMP / 最大 16 MB</span>
              </div>
            )}
          </div>

          {file && (
            <div className="file-meta">
              <ImageIcon size={16} />
              <span title={file.name}>{file.name}</span>
              <small>{(file.size / 1024).toFixed(1)} KB</small>
            </div>
          )}
        </article>

        <aside className="panel settings-panel">
          <div className="panel-head compact-head">
            <div>
              <div className="panel-kicker">DETECTION SETTINGS</div>
              <h2>检测参数</h2>
            </div>
            <span className="panel-icon">
              <SlidersHorizontal size={18} />
            </span>
          </div>

          <div className="control-stack">
            <label className="field">
              <div className="field-head">
                <span>
                  置信度阈值 <em>CONF</em>
                </span>
                <strong>{conf.toFixed(2)}</strong>
              </div>
              <input
                type="range"
                min="0.05"
                max="0.95"
                step="0.05"
                value={conf}
                onChange={(event) => setConf(Number(event.target.value))}
                style={{ '--range-progress': `${((conf - 0.05) / 0.9) * 100}%` }}
              />
              <div className="field-foot">
                <span>更严格</span>
                <span>更灵敏</span>
              </div>
            </label>

            <label className="field">
              <div className="field-head">
                <span>
                  NMS IoU 阈值 <em>IOU</em>
                </span>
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
              <div className="field-foot">
                <span>减少重复框</span>
                <span>保留更多邻近框</span>
              </div>
            </label>

            <div className="field">
              <div className="field-head">
                <span>
                  推理尺寸 <em>IMGSZ</em>
                </span>
              </div>
              <div className="segmented" role="group" aria-label="推理输入尺寸">
                {IMG_SIZES.map((size) => (
                  <button
                    type="button"
                    key={size}
                    className={imgsz === size ? 'active' : ''}
                    onClick={() => setImgsz(size)}
                  >
                    {size}
                    <small>px</small>
                  </button>
                ))}
              </div>
            </div>
          </div>

          <button
            type="button"
            className="btn btn-primary detect-submit"
            disabled={!file || loading || !online}
            onClick={runDetection}
          >
            {loading ? <Spinner size={17} /> : <ScanLine size={18} />}
            {loading ? '正在识别…' : '开始检测'}
          </button>
          {loading && (
            <div className="progress-block">
              <div className="progress-line">
                <span>{progress < 100 ? '正在上传图片' : '模型推理中'}</span>
                <strong>{progress}%</strong>
              </div>
              <div className="progress-track">
                <span style={{ width: `${Math.max(4, progress)}%` }} />
              </div>
            </div>
          )}
          {!online && healthState !== 'checking' && (
            <p className="control-tip">Flask 模型服务离线，暂时无法开始检测。</p>
          )}
          {file && online && !loading && (
            <p className="control-tip">检测完成后，带框结果和明细会保存到历史记录。</p>
          )}
        </aside>
      </div>

      {result && (
        <section className="panel result-panel">
          <div className="result-head">
            <div>
              <div className="panel-kicker">DETECTION RESULT</div>
              <h2>检测结果</h2>
            </div>
            <div className="result-actions">
              <span className="success-chip">
                <CheckCircle2 size={15} /> 检测完成
              </span>
              <a
                className="btn btn-secondary btn-small"
                href={assetUrl(result.result_image_url)}
                target="_blank"
                rel="noreferrer"
                download
              >
                <Download size={15} /> 下载结果图
              </a>
            </div>
          </div>

          <div className="result-summary">
            <div className="summary-tile accent">
              <span>识别烟头</span>
              <strong>
                {result.total_detections}
                <small>个</small>
              </strong>
            </div>
            <div className="summary-tile">
              <span>推理耗时</span>
              <strong>{formatMs(result.inference_ms, 1)}</strong>
            </div>
            <div className="summary-tile">
              <span>平均置信度</span>
              <strong>{averageConfidence === null ? '—' : percent(averageConfidence, 1)}</strong>
            </div>
            <div className="summary-tile wide">
              <span>计算设备</span>
              <strong>{result.device || '—'}</strong>
            </div>
          </div>

          <div className="result-grid">
            <div className="result-image-wrap">
              <img src={assetUrl(result.result_image_url)} alt="烟头检测结果图" />
              <span className="result-stamp">YOLO26s · {result.imgsz || imgsz}px</span>
            </div>
            <div className="detections-panel">
              <div className="subhead">
                <div>
                  <span>目标明细</span>
                  <small>DETECTIONS</small>
                </div>
                <strong>{result.detections?.length || 0}</strong>
              </div>
              <DetectionList detections={result.detections || []} />
            </div>
          </div>
        </section>
      )}
    </div>
  )
}

