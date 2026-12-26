import { Crosshair } from 'lucide-react'
import { classLabel, detectionBBox, percent } from '../utils'

export default function DetectionList({ detections = [], compact = false }) {
  if (!detections.length) {
    return (
      <div className="detection-empty">
        <Crosshair size={22} />
        <div>
          <strong>未发现烟头</strong>
          <span>当前参数下没有检测到目标，可尝试调低置信度阈值。</span>
        </div>
      </div>
    )
  }

  return (
    <div className={`detection-list${compact ? ' compact' : ''}`}>
      {detections.map((detection, index) => {
        const confidence = Number(detection.confidence) || 0
        const box = detectionBBox(detection)
        return (
          <article className="detection-item" key={`${detection.class_id}-${index}`}>
            <div className="detection-index">{String(index + 1).padStart(2, '0')}</div>
            <div className="detection-main">
              <div className="detection-line">
                <div className="detection-label">
                  <span className="detection-dot" />
                  <strong>{classLabel(detection.class_name)}</strong>
                  <span className="detection-code">{detection.class_name || 'target'}</span>
                </div>
                <strong className="detection-score">{percent(confidence, 1)}</strong>
              </div>
              <div className="confidence-track">
                <span style={{ width: `${Math.max(3, Math.min(100, confidence * 100))}%` }} />
              </div>
              {!compact && (
                <div className="detection-box">
                  BBOX&nbsp; {box.map((value) => Number(value).toFixed(1)).join(' · ')}
                </div>
              )}
            </div>
          </article>
        )
      })}
    </div>
  )
}

