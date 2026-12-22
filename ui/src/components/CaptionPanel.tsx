import { useState, useEffect } from 'react'
import {
  AlertCircle,
  Download,
  Loader2,
  Maximize2,
  RefreshCw,
  Trash2,
  X,
} from 'lucide-react'
import type { CaptionItem } from '../types'
import { type BackendConfig, appendBackendFormData } from '../utils/backendConfig'
import { assignUniqueExportNames, downloadBlob, parseApiError } from '../utils/download'

interface CaptionPanelProps {
  items: CaptionItem[]
  captionLength: 'short' | 'normal' | 'long'
  captionPrompt: string
  config: BackendConfig
  onUpdateCaption: (id: string, caption: string) => void
  onRetryItem: (id: string) => void
  onRemoveItem: (id: string) => void
  onClearAll: () => void
}

export default function CaptionPanel({
  items,
  captionLength,
  captionPrompt,
  config,
  onUpdateCaption,
  onRetryItem,
  onRemoveItem,
  onClearAll,
}: CaptionPanelProps) {
  const [isExporting, setIsExporting] = useState(false)
  const [exportError, setExportError] = useState<string | null>(null)
  const [lightboxItem, setLightboxItem] = useState<CaptionItem | null>(null)

  useEffect(() => {
    if (!lightboxItem) return
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setLightboxItem(null)
    }
    document.addEventListener('keydown', handleKey)
    document.body.style.overflow = 'hidden'
    return () => {
      document.removeEventListener('keydown', handleKey)
      document.body.style.overflow = ''
    }
  }, [lightboxItem])

  const failedCount = items.filter((it) => Boolean(it.error)).length
  const readyCount = items.filter((it) => !it.error && it.caption.trim().length > 0).length

  const handleExport = async () => {
    if (items.length === 0 || isExporting) return
    setIsExporting(true)
    setExportError(null)
    try {
      const form = new FormData()
      form.append('export_format', 'caption')
      form.append('caption_length', captionLength)
      if (captionPrompt.trim()) {
        form.append('caption_prompt', captionPrompt.trim())
      }
      appendBackendFormData(form, config)
      form.append('annotations', JSON.stringify({}))

      const precomputed: Record<string, string> = {}
      const named = assignUniqueExportNames(items)
      for (const { item, exportName } of named) {
        precomputed[exportName] = item.caption
        form.append('images', item.file, exportName)
      }
      form.append('captions', JSON.stringify(precomputed))

      const res = await fetch('/api/export', { method: 'POST', body: form })
      if (!res.ok) {
        throw new Error(await parseApiError(res, 'Export failed'))
      }
      const blob = await res.blob()
      downloadBlob(blob, 'moonlabel-captions.zip')
    } catch (err) {
      setExportError(err instanceof Error ? err.message : 'Export failed. Please try again.')
    } finally {
      setIsExporting(false)
    }
  }

  return (
    <section className="mt-6 space-y-5">
      {/* Summary & Export bar */}
      <div className="bg-white dark:bg-slate-900 rounded-xl p-5 border border-slate-200 dark:border-slate-800 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-slate-900 dark:text-white">
              Caption Results
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Edit any caption directly before exporting to <code className="font-mono">captions.jsonl</code>.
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

            <button
              type="button"
              onClick={handleExport}
              disabled={isExporting || items.length === 0}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium bg-emerald-600 hover:bg-emerald-500 text-white disabled:opacity-50 disabled:cursor-not-allowed transition-colors cursor-pointer"
            >
              {isExporting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Download className="w-4 h-4" />}
              {isExporting ? 'Exporting...' : 'Download Captions ZIP'}
            </button>
          </div>
        </div>

        {/* Stats */}
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
          <div className="rounded-lg px-4 py-3 bg-slate-50 dark:bg-slate-800/60 border border-slate-200/80 dark:border-slate-800">
            <div className="text-xl font-bold text-slate-900 dark:text-white">{items.length}</div>
            <div className="text-xs text-slate-500 dark:text-slate-400">Total Images</div>
          </div>
          <div className="rounded-lg px-4 py-3 bg-slate-50 dark:bg-slate-800/60 border border-slate-200/80 dark:border-slate-800">
            <div className="text-xl font-bold text-emerald-600 dark:text-emerald-400">{readyCount}</div>
            <div className="text-xs text-slate-500 dark:text-slate-400">Captioned</div>
          </div>
          <div className="rounded-lg px-4 py-3 bg-slate-50 dark:bg-slate-800/60 border border-slate-200/80 dark:border-slate-800 col-span-2 sm:col-span-1">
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

      {/* Caption cards */}
      <div className="space-y-3">
        {items.map((it) => {
          const wordCount = it.caption.trim() ? it.caption.trim().split(/\s+/).length : 0
          return (
            <div
              key={it.id}
              className={`bg-white dark:bg-slate-900 rounded-xl border p-4 shadow-xs flex flex-col md:flex-row gap-4 ${
                it.error
                  ? 'border-rose-300 dark:border-rose-500/40'
                  : 'border-slate-200 dark:border-slate-800'
              }`}
            >
              {/* Thumbnail */}
              <button
                type="button"
                onClick={() => setLightboxItem(it)}
                aria-label={`Preview ${it.file.name}`}
                className="group relative w-full md:w-52 h-40 shrink-0 rounded-lg overflow-hidden bg-slate-100 dark:bg-slate-800 cursor-pointer focus-visible:ring-2 focus-visible:ring-indigo-500 outline-none"
              >
                <img
                  src={it.previewUrl}
                  alt={it.file.name}
                  className="w-full h-full object-cover"
                />
                <span className="absolute bottom-2 right-2 p-1.5 rounded-md bg-slate-950/70 text-white opacity-0 group-hover:opacity-100 transition-opacity">
                  <Maximize2 className="w-3.5 h-3.5" />
                </span>
              </button>

              {/* Editable content */}
              <div className="flex-1 min-w-0 flex flex-col gap-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="text-sm font-medium text-slate-900 dark:text-white truncate" title={it.file.name}>
                      {it.file.name}
                    </span>
                    <span className="text-[11px] text-slate-500 dark:text-slate-400 shrink-0">
                      {wordCount} word{wordCount !== 1 ? 's' : ''}
                    </span>
                  </div>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => onRetryItem(it.id)}
                      disabled={it.isRetrying}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-50 transition-colors cursor-pointer"
                    >
                      <RefreshCw className={`w-3.5 h-3.5 ${it.isRetrying ? 'animate-spin' : ''}`} />
                      {it.error ? 'Retry' : 'Regenerate'}
                    </button>
                    <button
                      type="button"
                      onClick={() => onRemoveItem(it.id)}
                      aria-label={`Remove ${it.file.name}`}
                      className="p-1.5 rounded-md text-slate-400 hover:text-rose-600 dark:hover:text-rose-400 hover:bg-rose-50 dark:hover:bg-rose-500/10 transition-colors cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>

                {it.error && (
                  <div className="flex items-start gap-2 p-2.5 rounded-lg bg-rose-50 dark:bg-rose-500/10 border border-rose-200 dark:border-rose-500/30 text-xs text-rose-800 dark:text-rose-200">
                    <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                    <span className="break-words">{it.error}</span>
                  </div>
                )}

                <label htmlFor={`caption-textarea-${it.id}`} className="sr-only">
                  Caption for {it.file.name}
                </label>
                <textarea
                  id={`caption-textarea-${it.id}`}
                  rows={3}
                  value={it.caption}
                  onChange={(e) => onUpdateCaption(it.id, e.target.value)}
                  placeholder={it.error ? 'Enter caption manually or click Retry...' : 'Enter or edit caption...'}
                  className="w-full flex-1 px-3 py-2 rounded-lg text-sm bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700 text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus:border-indigo-500 resize-y"
                />
              </div>
            </div>
          )
        })}
      </div>

      {/* Simple image lightbox */}
      {lightboxItem && (
        <div
          className="fixed inset-0 z-50 bg-black/90 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
          aria-label={lightboxItem.file.name}
          onClick={() => setLightboxItem(null)}
        >
          <button
            type="button"
            onClick={() => setLightboxItem(null)}
            aria-label="Close preview"
            className="absolute top-4 right-4 p-2 rounded-lg bg-white/10 hover:bg-white/20 text-white transition-colors cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
          <img
            src={lightboxItem.previewUrl}
            alt={lightboxItem.file.name}
            onClick={(e) => e.stopPropagation()}
            className="max-h-[85vh] max-w-[90vw] object-contain rounded-lg shadow-2xl"
          />
        </div>
      )}
    </section>
  )
}
