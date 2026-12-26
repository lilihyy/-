import axios from 'axios'

const rawBase = (import.meta.env.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '')

export const API_BASE_URL = rawBase || '当前站点'

const http = axios.create({
  baseURL: rawBase,
  timeout: 30000,
})

function unwrap(payload) {
  if (payload && typeof payload === 'object' && 'code' in payload) {
    if (Number(payload.code) !== 200) {
      throw new Error(payload.message || '请求失败')
    }
    return payload.data
  }
  return payload
}

async function request(config) {
  try {
    const response = await http.request(config)
    return unwrap(response.data)
  } catch (error) {
    if (error?.code === 'ECONNABORTED') {
      throw new Error('请求超时，请检查 Flask 后端是否正在运行')
    }
    const message = error?.response?.data?.message || error?.message || '请求失败，请检查 Flask 后端'
    const wrapped = new Error(message)
    wrapped.status = error?.response?.status
    throw wrapped
  }
}

export function getHealth() {
  return request({ url: '/api/health', method: 'GET', timeout: 5000 })
}

export function getStats() {
  return request({ url: '/api/stats', method: 'GET' })
}

export function getRecords(limit = 100) {
  return request({ url: '/api/records', method: 'GET', params: { limit } })
}

export function getRecord(recordId) {
  return request({ url: `/api/detection/result/${recordId}`, method: 'GET' })
}

export function clearRecords() {
  return request({ url: '/api/records', method: 'DELETE' })
}

export function predictImage(file, { conf = 0.25, iou = 0.45, imgsz = 640 } = {}, onProgress) {
  const form = new FormData()
  form.append('image', file)
  form.append('conf', String(conf))
  form.append('iou', String(iou))
  form.append('imgsz', String(imgsz))
  return request({
    url: '/api/detection/predict',
    method: 'POST',
    data: form,
    timeout: 180000,
    onUploadProgress: (event) => {
      if (onProgress && event.total) onProgress(Math.round((event.loaded / event.total) * 100))
    },
  })
}

export function predictFrame(blob, { conf = 0.25, iou = 0.45, imgsz = 640 } = {}) {
  const form = new FormData()
  form.append('image', blob, 'camera-frame.jpg')
  form.append('conf', String(conf))
  form.append('iou', String(iou))
  form.append('imgsz', String(imgsz))
  return request({
    url: '/api/detection/frame',
    method: 'POST',
    data: form,
    timeout: 20000,
  })
}

export function assetUrl(path) {
  if (!path) return ''
  if (/^(https?:|data:|blob:)/i.test(path)) return path
  return `${rawBase}${path.startsWith('/') ? '' : '/'}${path}`
}

