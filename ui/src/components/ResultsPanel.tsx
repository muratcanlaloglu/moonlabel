import { useState, useEffect, useCallback, useRef } from 'react'
import {
  AlertCircle,
  ChevronLeft,
  ChevronRight,
  Download,
  Eye,
  EyeOff,
  Loader2,
  Maximize2,
  Pencil,
  PlusSquare,
  RefreshCw,
  Trash2,
  X,
} from 'lucide-react'
import { type Detection, type ImageResult, createId } from '../types'
import { assignUniqueExportNames, downloadBlob, parseApiError } from '../utils/download'

interface ResultsPanelProps {
  results: ImageResult[]
  onDeleteDetection: (imageId: string, detectionId: string) => void
  onUpdateDetectionLabel: (imageId: string, detectionId: string, newLabel: string) => void
  onAddDetection: (imageId: string, detection: Detection) => void
  onRemoveImage: (imageId: string) => void
  onRetryImage: (imageId: string) => void
  onClearAll: () => void
}

const CLASS_COLORS = [
  '#ef4444',
  '#3b82f6',
  '#10b981',
  '#f59e0b',
  '#8b5cf6',
  '#ec4899',
  '#06b6d4',
  '#f97316',
  '#14b8a6',
  '#6366f1',
  '#84cc16',
  '#059669',
  '#a855f7',
  '#d946ef',
  '#f43f5e',
  '#0ea5e9',
]

interface DraftBox {
  startX: number
  startY: number
  currX: number
  currY: number
}

export default function ResultsPanel({
  results,
  onDeleteDetection,
  onUpdateDetectionLabel,
  onAddDetection,
  onRemoveImage,
  onRetryImage,
  onClearAll,
}: ResultsPanelProps) {
  const [selectedImageId, setSelectedImageId] = useState<string | null>(null)
  const [exportFormat, setExportFormat] = useState<'yolo' | 'voc' | 'coco'>('yolo')
  const [valSplit, setValSplit] = useState<number>(0)
  const [isExporting, setIsExporting] = useState(false)
  const [exportError, setExportError] = useState<string | null>(null)
  const [hiddenLabels, setHiddenLabels] = useState<Set<string>>(new Set())
  const [hoveredDetId, setHoveredDetId] = useState<string | null>(null)
  const [isDrawMode, setIsDrawMode] = useState(false)
  const [drawLabel, setDrawLabel] = useState('')
  const [draftBox, setDraftBox] = useState<DraftBox | null>(null)
  const imageWrapRef = useRef<HTMLDivElement>(null)

  const selectedIndex = selectedImageId
    ? results.findIndex((r) => r.id === selectedImageId)
    : -1
  const selectedImage = selectedIndex >= 0 ? results[selectedIndex] : null

  const allDetections = results.flatMap((img) => img.detections)
  const failedCount = results.filter((img) => Boolean(img.error)).length

  const labelCounts = new Map<string, number>()
  for (const det of allDetections) {
    labelCounts.set(det.label, (labelCounts.get(det.label) ?? 0) + 1)
  }
  const uniqueLabels = Array.from(labelCounts.keys())
  const labelToIndex: Record<string, number> = Object.fromEntries(
    uniqueLabels.map((lbl, idx) => [lbl, idx]),
  )

  const getColorForLabel = (label: string) => {
    const idx = labelToIndex[label] ?? 0
    return CLASS_COLORS[idx % CLASS_COLORS.length]
  }

  // Keep drawLabel seeded with a sensible class name
  useEffect(() => {
    if (!drawLabel && uniqueLabels.length > 0) {
      setDrawLabel(uniqueLabels[0])
    }
  }, [drawLabel, uniqueLabels])

  const closeImageModal = useCallback(() => {
    setSelectedImageId(null)
    setHoveredDetId(null)
    setIsDrawMode(false)
    setDraftBox(null)
  }, [])

  const goToPrevious = useCallback(() => {
    if (results.length <= 1 || selectedIndex < 0) return
    const prevIdx = selectedIndex > 0 ? selectedIndex - 1 : results.length - 1
    setSelectedImageId(results[prevIdx].id)
    setHoveredDetId(null)
    setDraftBox(null)
  }, [results, selectedIndex])

  const goToNext = useCallback(() => {
    if (results.length <= 1 || selectedIndex < 0) return
    const nextIdx = selectedIndex < results.length - 1 ? selectedIndex + 1 : 0
    setSelectedImageId(results[nextIdx].id)
    setHoveredDetId(null)
    setDraftBox(null)
  }, [results, selectedIndex])

  useEffect(() => {
    if (!selectedImage) return

    const handleKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const isTyping =
        target &&
        (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)

      if (e.key === 'Escape') {
        if (isDrawMode) {
          setIsDrawMode(false)
          setDraftBox(null)
        } else {
          closeImageModal()
        }
        return
      }
      if (isTyping) return
      if (e.key === 'ArrowLeft') {
        e.preventDefault()
        goToPrevious()
      } else if (e.key === 'ArrowRight') {
        e.preventDefault()
        goToNext()
      }
    }

    document.addEventListener('keydown', handleKeyDown)
    document.body.style.overflow = 'hidden'
    return () => {
      document.removeEventListener('keydown', handleKeyDown)
      document.body.style.overflow = ''
    }
  }, [selectedImage, isDrawMode, closeImageModal, goToPrevious, goToNext])

  const toggleLabelVisibility = (label: string) => {
    setHiddenLabels((prev) => {
      const next = new Set(prev)
      if (next.has(label)) next.delete(label)
      else next.add(label)
      return next
    })
  }

  const getNormalizedPointerPos = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = imageWrapRef.current?.getBoundingClientRect()
    if (!rect || rect.width === 0 || rect.height === 0) return null
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height))
    return { x, y }
  }

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDrawMode || !selectedImage) return
    const pos = getNormalizedPointerPos(e)
    if (!pos) return
    e.currentTarget.setPointerCapture(e.pointerId)
    setDraftBox({ startX: pos.x, startY: pos.y, currX: pos.x, currY: pos.y })
  }

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draftBox) return
    const pos = getNormalizedPointerPos(e)
    if (!pos) return
    setDraftBox((prev) => (prev ? { ...prev, currX: pos.x, currY: pos.y } : null))
  }

  const handlePointerUp = () => {
    if (!draftBox || !selectedImage) return
    const xMin = Math.min(draftBox.startX, draftBox.currX)
    const yMin = Math.min(draftBox.startY, draftBox.currY)
    const width = Math.abs(draftBox.currX - draftBox.startX)
    const height = Math.abs(draftBox.currY - draftBox.startY)
    setDraftBox(null)

    if (width >= 0.01 && height >= 0.01) {
      const label = drawLabel.trim() || uniqueLabels[0] || 'object'
      onAddDetection(selectedImage.id, {
        id: createId(),
        label,
        x_center: xMin + width / 2,
        y_center: yMin + height / 2,
        width,
        height,
      })
    }
  }

  const downloadDataset = async () => {
    if (results.length === 0 || isExporting) return
    setIsExporting(true)
    setExportError(null)
    try {
      const form = new FormData()
      form.append('export_format', exportFormat)

      type ExportAnn = {
        label: string
        x_center: number
        y_center: number
        width: number
        height: number
      }
      const annMap: Record<string, ExportAnn[]> = {}
      const named = assignUniqueExportNames(results)

      for (const { item, exportName } of named) {
        annMap[exportName] = item.detections.map((det) => ({
          label: det.label,
          x_center: det.x_center,
          y_center: det.y_center,
          width: det.width,
          height: det.height,
        }))
        form.append('images', item.file, exportName)
      }

      form.append('annotations', JSON.stringify(annMap))
      form.append('classes', JSON.stringify(uniqueLabels))
      if (valSplit > 0) {
        form.append('val_split', String(valSplit))
      }

      const res = await fetch('/api/export', { method: 'POST', body: form })
      if (!res.ok) {
        throw new Error(await parseApiError(res, 'Export failed'))
      }
      const blob = await res.blob()
      downloadBlob(blob, `moonlabel-${exportFormat}.zip`)
    } catch (err) {
      setExportError(err instanceof Error ? err.message : 'Export failed. Please try again.')
    } finally {
      setIsExporting(false)
    }
  }

  return (
    <section className="mt-6 space-y-5">
      {/* Summary & Export Bar */}
      <div className="bg-white dark:bg-slate-900 rounded-xl p-5 border border-slate-200 dark:border-slate-800 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-slate-900 dark:text-white">
              Detection Results
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Click any image to inspect, rename, delete, or draw bounding boxes.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onClearAll}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:text-rose-600 dark:hover:text-rose-400 hover:border-rose-300 dark:hover:border-rose-500/40 transition-colors cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear All
            </button>

            <label htmlFor="export-format-select" className="sr-only">
              Export format
            </label>
            <select
              id="export-format-select"
              value={exportFormat}
              onChange={(e) => setExportFormat(e.target.value as 'yolo' | 'voc' | 'coco')}
              className="px-3 py-2 rounded-lg text-sm font-medium bg-slate-50 dark:bg-slate-800 border border-slate-300 dark:border-slate-700 text-slate-800 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500/40"
              title="Export format"
            >
              <option value="yolo">YOLO (.txt + data.yaml)</option>
              <option value="coco">COCO (instances.json)</option>
              <option value="voc">Pascal VOC (.xml)</option>
            </select>

            <label htmlFor="export-split-select" className="sr-only">
              Train/Validation split
            </label>
            <select
              id="export-split-select"
              value={valSplit}
              onChange={(e) => setValSplit(Number(e.target.value))}
              className="px-2.5 py-2 rounded-lg text-sm font-medium bg-slate-50 dark:bg-slate-800 border border-slate-300 dark:border-slate-700 text-slate-800 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500/40"
              title="Optional train/val split"
            >
              <option value={0}>No split</option>
              <option value={0.1}>90 / 10 split</option>
              <option value={0.15}>85 / 15 split</option>
              <option value={0.2}>80 / 20 split</option>
            </select>

            <button
              type="button"
              onClick={downloadDataset}
              disabled={isExporting || results.length === 0}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium bg-emerald-600 hover:bg-emerald-500 text-white disabled:opacity-50 disabled:cursor-not-allowed transition-colors cursor-pointer"
            >
              {isExporting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Download className="w-4 h-4" />}
              {isExporting ? 'Exporting...' : `Export ${exportFormat.toUpperCase()}`}
            </button>
          </div>
        </div>

        {/* Stats */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div className="rounded-lg px-4 py-3 bg-slate-50 dark:bg-slate-800/60 border border-slate-200/80 dark:border-slate-800">
            <div className="text-xl font-bold text-slate-900 dark:text-white">{results.length}</div>
            <div className="text-xs text-slate-500 dark:text-slate-400">Images</div>
          </div>
          <div className="rounded-lg px-4 py-3 bg-slate-50 dark:bg-slate-800/60 border border-slate-200/80 dark:border-slate-800">
            <div className="text-xl font-bold text-indigo-600 dark:text-indigo-400">{allDetections.length}</div>
            <div className="text-xs text-slate-500 dark:text-slate-400">Detections</div>
          </div>
          <div className="rounded-lg px-4 py-3 bg-slate-50 dark:bg-slate-800/60 border border-slate-200/80 dark:border-slate-800">
            <div className="text-xl font-bold text-emerald-600 dark:text-emerald-400">{uniqueLabels.length}</div>
            <div className="text-xs text-slate-500 dark:text-slate-400">Classes</div>
          </div>
          <div className="rounded-lg px-4 py-3 bg-slate-50 dark:bg-slate-800/60 border border-slate-200/80 dark:border-slate-800">
            <div
              className={`text-xl font-bold ${
                failedCount > 0 ? 'text-rose-600 dark:text-rose-400' : 'text-slate-400 dark:text-slate-500'
              }`}
            >
              {failedCount}
            </div>
            <div className="text-xs text-slate-500 dark:text-slate-400">Failed</div>
          </div>
        </div>

        {/* Class legend & filter */}
        {uniqueLabels.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 pt-1">
            <span className="text-xs font-medium text-slate-500 dark:text-slate-400 mr-1">Classes:</span>
            {uniqueLabels.map((label) => {
              const color = getColorForLabel(label)
              const isHidden = hiddenLabels.has(label)
              return (
                <button
                  key={label}
                  type="button"
                  onClick={() => toggleLabelVisibility(label)}
                  aria-pressed={!isHidden}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border transition-all cursor-pointer ${
                    isHidden
                      ? 'border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800/40 text-slate-400 line-through opacity-70'
                      : 'border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-800 dark:text-slate-200 hover:border-slate-300 dark:hover:border-slate-600'
                  }`}
                >
                  <span
                    className="w-2.5 h-2.5 rounded-full shrink-0"
                    style={{ backgroundColor: color, opacity: isHidden ? 0.35 : 1 }}
                  />
                  <span>{label}</span>
                  <span className="text-[11px] text-slate-400 dark:text-slate-500">
                    {labelCounts.get(label)}
                  </span>
                  {isHidden ? <EyeOff className="w-3 h-3" /> : <Eye className="w-3 h-3 opacity-50" />}
                </button>
              )
            })}
            {hiddenLabels.size > 0 && (
              <button
                type="button"
                onClick={() => setHiddenLabels(new Set())}
                className="text-xs font-medium text-indigo-600 dark:text-indigo-400 hover:underline ml-1 cursor-pointer"
              >
                Show all
              </button>
            )}
          </div>
        )}

        {exportError && (
          <div className="flex items-center justify-between gap-2 p-3 rounded-lg bg-rose-50 dark:bg-rose-500/10 border border-rose-200 dark:border-rose-500/30 text-xs text-rose-800 dark:text-rose-200">
            <div className="flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{exportError}</span>
            </div>
            <button
              type="button"
              onClick={() => setExportError(null)}
              aria-label="Dismiss export error"
              className="p-0.5 hover:opacity-75 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
      </div>

      {/* Responsive CSS Grid of Image Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5 items-start">
        {results.map((img) => {
          const visibleDetections = img.detections.filter((d) => !hiddenLabels.has(d.label))
          return (
            <article
              key={img.id}
              className={`bg-white dark:bg-slate-900 rounded-xl border overflow-hidden shadow-xs flex flex-col ${
                img.error
                  ? 'border-rose-300 dark:border-rose-500/40'
                  : 'border-slate-200 dark:border-slate-800'
              }`}
            >
              {/* Image preview with layered boxes */}
              <button
                type="button"
                onClick={() => setSelectedImageId(img.id)}
                aria-label={`Inspect ${img.file.name} (${img.detections.length} detections)`}
                className="group relative w-full text-left bg-slate-100 dark:bg-slate-950/60 cursor-pointer focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-indigo-500 outline-none"
              >
                <div className="relative w-full">
                  <img
                    src={img.previewUrl}
                    alt={img.file.name}
                    className="block w-full h-auto"
                  />

                  <div className="absolute inset-0 pointer-events-none">
                    {visibleDetections.map((det) => {
                      const left = (det.x_center - det.width / 2) * 100
                      const top = (det.y_center - det.height / 2) * 100
                      const width = det.width * 100
                      const height = det.height * 100
                      const color = getColorForLabel(det.label)
                      return (
                        <div
                          key={det.id}
                          className="absolute border-2 rounded-[2px]"
                          style={{
                            left: `${left}%`,
                            top: `${top}%`,
                            width: `${width}%`,
                            height: `${height}%`,
                            borderColor: color,
                          }}
                        >
                          <span
                            className="absolute -top-px -left-px px-1.5 py-0.5 text-[10px] leading-tight font-semibold text-white rounded-br-[3px] shadow-xs max-w-full truncate"
                            style={{ backgroundColor: color }}
                          >
                            {det.label}
                          </span>
                        </div>
                      )
                    })}
                  </div>
                </div>

                <span className="absolute bottom-2 right-2 inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium bg-slate-950/75 text-white opacity-0 group-hover:opacity-100 transition-opacity">
                  <Maximize2 className="w-3 h-3" />
                  Inspect &amp; Edit
                </span>
              </button>

              {/* Per-image error banner */}
              {img.error && (
                <div className="px-3 py-2 bg-rose-50 dark:bg-rose-500/10 border-t border-rose-200 dark:border-rose-500/30 flex items-start gap-2 text-xs text-rose-800 dark:text-rose-200">
                  <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                  <span className="line-clamp-2 break-words">{img.error}</span>
                </div>
              )}

              {/* Card footer */}
              <div className="px-3.5 py-2.5 border-t border-slate-200 dark:border-slate-800 flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <p className="text-xs font-medium text-slate-800 dark:text-slate-100 truncate" title={img.file.name}>
                    {img.file.name}
                  </p>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">
                    {img.detections.length} object{img.detections.length !== 1 ? 's' : ''}
                  </p>
                </div>

                <div className="flex items-center gap-1 shrink-0">
                  <button
                    type="button"
                    onClick={() => onRetryImage(img.id)}
                    disabled={img.isRetrying}
                    title={img.error ? 'Retry detection' : 'Re-run detection'}
                    aria-label={`Re-run detection on ${img.file.name}`}
                    className="p-1.5 rounded-md text-slate-500 hover:text-indigo-600 dark:text-slate-400 dark:hover:text-indigo-400 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-50 transition-colors cursor-pointer"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${img.isRetrying ? 'animate-spin' : ''}`} />
                  </button>
                  <button
                    type="button"
                    onClick={() => onRemoveImage(img.id)}
                    title="Remove image"
                    aria-label={`Remove ${img.file.name}`}
                    className="p-1.5 rounded-md text-slate-500 hover:text-rose-600 dark:text-slate-400 dark:hover:text-rose-400 hover:bg-rose-50 dark:hover:bg-rose-500/10 transition-colors cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            </article>
          )
        })}
      </div>

      {/* Interactive Inspector & Annotation Editor Modal */}
      {selectedImage && (
        <div
          className="fixed inset-0 z-50 bg-black/90 flex items-center justify-center p-3 sm:p-6"
          role="dialog"
          aria-modal="true"
          aria-label={`Inspector for ${selectedImage.file.name}`}
          onClick={closeImageModal}
        >
          <div
            className="w-full max-w-6xl max-h-[92vh] bg-slate-950 border border-slate-800 rounded-2xl overflow-hidden shadow-2xl flex flex-col"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Modal Toolbar */}
            <div className="px-4 py-3 border-b border-slate-800 flex flex-wrap items-center justify-between gap-3 bg-slate-900/90">
              <div className="flex items-center gap-3 min-w-0">
                {results.length > 1 && (
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={goToPrevious}
                      aria-label="Previous image"
                      className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 transition-colors cursor-pointer"
                    >
                      <ChevronLeft className="w-4 h-4" />
                    </button>
                    <button
                      type="button"
                      onClick={goToNext}
                      aria-label="Next image"
                      className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 transition-colors cursor-pointer"
                    >
                      <ChevronRight className="w-4 h-4" />
                    </button>
                  </div>
                )}
                <div className="min-w-0">
                  <p className="text-sm font-medium text-white truncate">{selectedImage.file.name}</p>
                  <p className="text-xs text-slate-400">
                    {selectedIndex + 1} of {results.length} · {selectedImage.detections.length} detection
                    {selectedImage.detections.length !== 1 ? 's' : ''}
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {/* Draw new box controls */}
                <button
                  type="button"
                  onClick={() => setIsDrawMode((v) => !v)}
                  aria-pressed={isDrawMode}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors cursor-pointer ${
                    isDrawMode
                      ? 'bg-indigo-600 border-indigo-500 text-white'
                      : 'bg-slate-800 border-slate-700 text-slate-200 hover:bg-slate-700'
                  }`}
                >
                  <PlusSquare className="w-3.5 h-3.5" />
                  {isDrawMode ? 'Drawing Box (drag on image)' : 'Draw Box'}
                </button>

                {isDrawMode && (
                  <input
                    type="text"
                    value={drawLabel}
                    onChange={(e) => setDrawLabel(e.target.value)}
                    placeholder="Class label..."
                    aria-label="Label for new bounding box"
                    className="w-32 px-2.5 py-1.5 rounded-lg text-xs bg-slate-800 border border-slate-700 text-white placeholder:text-slate-400 focus:outline-none focus:border-indigo-500"
                  />
                )}

                <button
                  type="button"
                  onClick={closeImageModal}
                  aria-label="Close inspector"
                  className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>
            </div>

            {/* Modal Content: Canvas + Sidebar */}
            <div className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
              {/* Image stage — wrapper tightly matches rendered image dimensions 1:1 */}
              <div className="flex-1 min-h-[260px] flex items-center justify-center p-4 bg-slate-950 overflow-auto">
                <div
                  ref={imageWrapRef}
                  onPointerDown={handlePointerDown}
                  onPointerMove={handlePointerMove}
                  onPointerUp={handlePointerUp}
                  className={`relative inline-block leading-none select-none ${
                    isDrawMode ? 'cursor-crosshair touch-none' : ''
                  }`}
                >
                  <img
                    src={selectedImage.previewUrl}
                    alt={selectedImage.file.name}
                    draggable={false}
                    className="block max-h-[72vh] max-w-full w-auto h-auto rounded"
                  />

                  {/* Existing boxes */}
                  {selectedImage.detections
                    .filter((d) => !hiddenLabels.has(d.label))
                    .map((det) => {
                      const left = (det.x_center - det.width / 2) * 100
                      const top = (det.y_center - det.height / 2) * 100
                      const width = det.width * 100
                      const height = det.height * 100
                      const color = getColorForLabel(det.label)
                      const isHighlighted = hoveredDetId === det.id
                      return (
                        <div
                          key={det.id}
                          className="absolute pointer-events-none transition-all"
                          style={{
                            left: `${left}%`,
                            top: `${top}%`,
                            width: `${width}%`,
                            height: `${height}%`,
                            border: `${isHighlighted ? 3 : 2}px solid ${color}`,
                            backgroundColor: isHighlighted ? `${color}28` : 'transparent',
                          }}
                        >
                          <span
                            className="absolute -top-px -left-px px-1.5 py-0.5 text-[11px] leading-tight font-semibold text-white rounded-br-[3px] shadow-sm whitespace-nowrap"
                            style={{ backgroundColor: color }}
                          >
                            {det.label}
                          </span>
                        </div>
                      )
                    })}

                  {/* In-progress drawn box */}
                  {draftBox && (
                    <div
                      className="absolute border-2 border-dashed border-indigo-400 bg-indigo-500/20 pointer-events-none"
                      style={{
                        left: `${Math.min(draftBox.startX, draftBox.currX) * 100}%`,
                        top: `${Math.min(draftBox.startY, draftBox.currY) * 100}%`,
                        width: `${Math.abs(draftBox.currX - draftBox.startX) * 100}%`,
                        height: `${Math.abs(draftBox.currY - draftBox.startY) * 100}%`,
                      }}
                    />
                  )}
                </div>
              </div>

              {/* Annotation editor sidebar */}
              <aside className="w-full lg:w-76 border-t lg:border-t-0 lg:border-l border-slate-800 bg-slate-900 flex flex-col max-h-64 lg:max-h-none">
                <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Annotations ({selectedImage.detections.length})
                  </span>
                  <span className="text-[11px] text-slate-500 inline-flex items-center gap-1">
                    <Pencil className="w-3 h-3" />
                    Inline edit
                  </span>
                </div>

                <div className="flex-1 overflow-y-auto p-3 space-y-2">
                  {selectedImage.detections.length === 0 ? (
                    <p className="text-xs text-slate-500 text-center py-6">
                      No bounding boxes on this image. Toggle <strong>Draw Box</strong> above to add one.
                    </p>
                  ) : (
                    selectedImage.detections.map((det) => {
                      const color = getColorForLabel(det.label)
                      return (
                        <div
                          key={det.id}
                          onMouseEnter={() => setHoveredDetId(det.id)}
                          onMouseLeave={() => setHoveredDetId(null)}
                          className={`flex items-center gap-2 p-2 rounded-lg border transition-colors ${
                            hoveredDetId === det.id
                              ? 'border-indigo-500/60 bg-slate-800'
                              : 'border-slate-800 bg-slate-950/50'
                          }`}
                        >
                          <span
                            className="w-2.5 h-2.5 rounded-full shrink-0"
                            style={{ backgroundColor: color }}
                          />
                          <input
                            type="text"
                            value={det.label}
                            onChange={(e) =>
                              onUpdateDetectionLabel(selectedImage.id, det.id, e.target.value)
                            }
                            aria-label="Edit detection label"
                            className="flex-1 min-w-0 bg-transparent text-xs font-medium text-slate-100 focus:outline-none focus:bg-slate-800 px-1.5 py-0.5 rounded"
                          />
                          <button
                            type="button"
                            onClick={() => onDeleteDetection(selectedImage.id, det.id)}
                            aria-label={`Delete ${det.label} box`}
                            className="p-1 rounded text-slate-400 hover:text-rose-400 hover:bg-rose-500/10 transition-colors cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      )
                    })
                  )}
                </div>

                <div className="p-3 border-t border-slate-800 flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => onRetryImage(selectedImage.id)}
                    disabled={selectedImage.isRetrying}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium text-slate-300 hover:bg-slate-800 disabled:opacity-50 transition-colors cursor-pointer"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${selectedImage.isRetrying ? 'animate-spin' : ''}`} />
                    Re-run
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const idToRemove = selectedImage.id
                      closeImageModal()
                      onRemoveImage(idToRemove)
                    }}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium text-rose-400 hover:bg-rose-500/10 transition-colors cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    Remove image
                  </button>
                </div>
              </aside>
            </div>
          </div>
        </div>
      )}
    </section>
  )
}
