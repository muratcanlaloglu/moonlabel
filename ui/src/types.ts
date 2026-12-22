export interface Detection {
  id: string
  label: string
  x_center: number
  y_center: number
  width: number
  height: number
}

export interface ImageResult {
  id: string
  file: File
  previewUrl: string
  detections: Detection[]
  error?: string | null
  isRetrying?: boolean
}

export interface CaptionItem {
  id: string
  file: File
  previewUrl: string
  caption: string
  error?: string | null
  isRetrying?: boolean
}

export type EnvKeyMap = Record<string, boolean>

export function createId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID()
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
}
