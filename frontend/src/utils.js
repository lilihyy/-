export function formatMs(value, digits = 1) {
  const number = Number(value)
  if (!Number.isFinite(number)) return '—'
  return `${number.toFixed(digits)} ms`
}

export function formatNumber(value) {
  const number = Number(value)
  return Number.isFinite(number) ? number.toLocaleString('zh-CN') : '0'
}

export function percent(value, digits = 0) {
  const number = Number(value)
  if (!Number.isFinite(number)) return '—'
  return `${(number * 100).toFixed(digits)}%`
}

export function formatDateTime(value) {
  if (!value) return '—'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return String(value)
  return date.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  })
}

export function formatChartDay(value) {
  if (!value) return ''
  const [year, month, day] = value.split('-')
  const date = new Date(Number(year), Number(month) - 1, Number(day))
  return `${String(Number(month)).padStart(2, '0')}/${String(Number(day)).padStart(2, '0')}`
}

export function formatBytes(value) {
  const number = Number(value)
  if (!Number.isFinite(number)) return '—'
  if (number < 1024 * 1024) return `${(number / 1024).toFixed(1)} KB`
  return `${(number / 1024 / 1024).toFixed(1)} MB`
}

export function classLabel(name) {
  return name === 'cig_butt' ? '烟头' : name || '目标'
}

export function totalOf(record) {
  return Number(record?.total_detections ?? record?.total_defects ?? 0)
}

export function detectionBBox(detection) {
  return detection?.bbox || detection?.bbox_xyxy || [0, 0, 0, 0]
}

export function shortId(value = '') {
  return value.length > 10 ? value.slice(0, 8) : value
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1500)
}

