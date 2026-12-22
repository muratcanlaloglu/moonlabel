import { useState, useRef, useCallback, useEffect } from 'react'
import type { ReactNode } from 'react'
import {
  AlertTriangle,
  Bot,
  ChevronDown,
  ChevronUp,
  ImagePlus,
  Loader2,
  Play,
  Plus,
  Settings2,
  Square,
  Trash2,
  Upload,
  X,
} from 'lucide-react'
import type { EnvKeyMap } from '../types'
import {
  type BackendConfig,
  PROVIDER_PRESETS,
  hasEnvApiKey,
  isBackendConfigValid,
} from '../utils/backendConfig'

interface SelectedFileItem {
  key: string
  file: File
  previewUrl: string
}

interface UploadAreaProps {
  variant: 'detect' | 'caption'
  config: BackendConfig
  envKeys: EnvKeyMap
  onOpenSettings: () => void
  isProcessing: boolean
  progress: { processed: number; total: number; currentFile: string }
  onRunBatch: (files: File[], options: { objects: string[]; detectPrompt: string }) => void
  onCancelBatch: () => void
  actionLabel?: string
  extraControls?: ReactNode
}

function fileKey(file: File): string {
  return `${file.name}::${file.size}::${file.lastModified}`
}

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`
}

export default function UploadArea({
  variant,
  config,
  envKeys,
  onOpenSettings,
  isProcessing,
  progress,
  onRunBatch,
  onCancelBatch,
  actionLabel,
  extraControls,
}: UploadAreaProps) {
  const [isDragOver, setIsDragOver] = useState(false)
  const [selectedFiles, setSelectedFiles] = useState<SelectedFileItem[]>([])
  const [objects, setObjects] = useState<string>('person')
  const [detectPrompt, setDetectPrompt] = useState<string>('')
  const [showAdvancedDetect, setShowAdvancedDetect] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const selectedFilesRef = useRef<SelectedFileItem[]>([])

  selectedFilesRef.current = selectedFiles

  // Revoke any remaining preview object URLs on unmount
  useEffect(() => {
    return () => {
      for (const item of selectedFilesRef.current) {
        URL.revokeObjectURL(item.previewUrl)
      }
    }
  }, [])

  const preset = PROVIDER_PRESETS[config.mode]
  const configValid = isBackendConfigValid(config, envKeys)
  const usingEnvKey = hasEnvApiKey(config.mode, envKeys) && !config.apiKey.trim()

  const addFiles = useCallback((incoming: File[]) => {
    const imageFiles = incoming.filter((f) => f.type.startsWith('image/'))
    if (imageFiles.length === 0) return

    setSelectedFiles((prev) => {
      const existing = new Set(prev.map((item) => item.key))
      const additions: SelectedFileItem[] = []
      for (const file of imageFiles) {
        const key = fileKey(file)
        if (!existing.has(key)) {
          existing.add(key)
          additions.push({
            key,
            file,
            previewUrl: URL.createObjectURL(file),
          })
        }
      }
      return additions.length > 0 ? [...prev, ...additions] : prev
    })
  }, [])

  const removeFile = useCallback((key: string) => {
    setSelectedFiles((prev) => {
      const target = prev.find((item) => item.key === key)
      if (target) URL.revokeObjectURL(target.previewUrl)
      return prev.filter((item) => item.key !== key)
    })
  }, [])

  const clearSelection = useCallback(() => {
    setSelectedFiles((prev) => {
      for (const item of prev) URL.revokeObjectURL(item.previewUrl)
      return []
    })
    if (fileInputRef.current) {
      fileInputRef.current.value = ''
    }
  }, [])

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setIsDragOver(true)
  }, [])

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setIsDragOver(false)
  }, [])

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault()
      setIsDragOver(false)
      addFiles(Array.from(e.dataTransfer.files))
    },
    [addFiles],
  )

  const handleFileSelect = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      if (e.target.files) {
        addFiles(Array.from(e.target.files))
        // Reset input value so selecting the same file again triggers onChange
        e.target.value = ''
      }
    },
    [addFiles],
  )

  const handleBrowseClick = () => {
    if (isProcessing) return
    fileInputRef.current?.click()
  }

  const parsedObjects = objects
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)

  const handleStart = () => {
    if (selectedFiles.length === 0 || !configValid || isProcessing) return
    onRunBatch(
      selectedFiles.map((item) => item.file),
      {
        objects: parsedObjects.length > 0 ? parsedObjects : ['object'],
        detectPrompt: detectPrompt.trim(),
      },
    )
  }

  const totalSize = selectedFiles.reduce((acc, item) => acc + item.file.size, 0)
  const progressPercent = progress.total > 0 ? Math.round((progress.processed / progress.total) * 100) : 0

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      {/* Left: Image Upload & Queue */}
      <section className="lg:col-span-7 bg-white dark:bg-slate-900 rounded-xl p-5 border border-slate-200 dark:border-slate-800 shadow-xs">
        <div className="flex items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-2">
            <Upload className="w-4 h-4 text-indigo-600 dark:text-indigo-400" />
            <h2 className="text-base font-semibold text-slate-900 dark:text-white">Images</h2>
            {selectedFiles.length > 0 && (
              <span className="text-xs px-2 py-0.5 rounded-full bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 font-medium">
                {selectedFiles.length} file{selectedFiles.length !== 1 ? 's' : ''} · {formatBytes(totalSize)}
              </span>
            )}
          </div>
          {selectedFiles.length > 0 && (
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleBrowseClick}
                disabled={isProcessing}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium text-indigo-600 dark:text-indigo-400 hover:bg-indigo-50 dark:hover:bg-indigo-500/10 disabled:opacity-50 transition-colors cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
                Add more
              </button>
              <button
                type="button"
                onClick={clearSelection}
                disabled={isProcessing}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium text-slate-500 hover:text-rose-600 dark:text-slate-400 dark:hover:text-rose-400 hover:bg-rose-50 dark:hover:bg-rose-500/10 disabled:opacity-50 transition-colors cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Clear
              </button>
            </div>
          )}
        </div>

        {/* Dropzone */}
        <div
          role="button"
          tabIndex={isProcessing ? -1 : 0}
          aria-label="Upload images by clicking or dragging and dropping files"
          onClick={handleBrowseClick}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault()
              handleBrowseClick()
            }
          }}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`group rounded-xl border-2 border-dashed transition-all outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
            isProcessing ? 'cursor-not-allowed opacity-70' : 'cursor-pointer'
          } ${
            isDragOver
              ? 'border-indigo-500 bg-indigo-50/70 dark:bg-indigo-500/10'
              : selectedFiles.length > 0
                ? 'border-slate-300 dark:border-slate-700 bg-slate-50/60 dark:bg-slate-800/30 hover:border-indigo-400 dark:hover:border-indigo-500/60'
                : 'border-slate-300 dark:border-slate-700 bg-slate-50/60 dark:bg-slate-800/30 hover:border-indigo-400 dark:hover:border-indigo-500/60'
          } ${selectedFiles.length > 0 ? 'p-4' : 'p-10 text-center'}`}
        >
          {selectedFiles.length === 0 ? (
            <div className="flex flex-col items-center gap-3">
              <div className="w-12 h-12 rounded-xl bg-indigo-50 dark:bg-indigo-500/15 text-indigo-600 dark:text-indigo-400 flex items-center justify-center group-hover:scale-105 transition-transform">
                <ImagePlus className="w-6 h-6" />
              </div>
              <div>
                <p className="text-sm font-medium text-slate-900 dark:text-white">
                  Drag &amp; drop images here, or <span className="text-indigo-600 dark:text-indigo-400">browse files</span>
                </p>
                <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
                  Supports JPG, PNG, WebP, GIF · Multiple files allowed
                </p>
              </div>
            </div>
          ) : (
            <div className="space-y-3">
              <div
                className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2.5 max-h-60 overflow-y-auto pr-1"
                onClick={(e) => e.stopPropagation()}
              >
                {selectedFiles.map((item) => (
                  <div
                    key={item.key}
                    className="group/thumb relative rounded-lg overflow-hidden border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900"
                  >
                    <img
                      src={item.previewUrl}
                      alt={item.file.name}
                      className="w-full h-20 object-cover"
                    />
                    <div className="px-2 py-1">
                      <p className="text-[11px] font-medium text-slate-800 dark:text-slate-200 truncate" title={item.file.name}>
                        {item.file.name}
                      </p>
                      <p className="text-[10px] text-slate-500 dark:text-slate-400">{formatBytes(item.file.size)}</p>
                    </div>
                    {!isProcessing && (
                      <button
                        type="button"
                        onClick={() => removeFile(item.key)}
                        aria-label={`Remove ${item.file.name}`}
                        className="absolute top-1 right-1 p-1 rounded-md bg-slate-950/70 text-white opacity-90 sm:opacity-0 sm:group-hover/thumb:opacity-100 focus:opacity-100 hover:bg-rose-600 transition-all cursor-pointer"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                ))}
              </div>
              <p className="text-xs text-center text-slate-500 dark:text-slate-400">
                Drop more images anywhere here or click to add to queue
              </p>
            </div>
          )}
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          onChange={handleFileSelect}
          className="hidden"
          multiple
        />
      </section>

      {/* Right: Run Configuration & Controls */}
      <section className="lg:col-span-5 bg-white dark:bg-slate-900 rounded-xl p-5 border border-slate-200 dark:border-slate-800 shadow-xs space-y-4">
        <h2 className="text-base font-semibold text-slate-900 dark:text-white">
          {variant === 'detect' ? 'Detection Setup' : 'Caption Setup'}
        </h2>

        {variant === 'detect' && (
          <div className="space-y-3">
            <div>
              <label
                htmlFor="detect-objects-input"
                className="block text-sm font-medium text-slate-700 dark:text-slate-200 mb-1.5"
              >
                Target classes <span className="text-xs font-normal text-slate-500 dark:text-slate-400">(comma-separated)</span>
              </label>
              <input
                id="detect-objects-input"
                type="text"
                value={objects}
                onChange={(e) => setObjects(e.target.value)}
                disabled={isProcessing}
                placeholder="person, car, dog"
                className="w-full px-3 py-2 rounded-lg text-sm bg-slate-50 dark:bg-slate-800/80 border border-slate-300 dark:border-slate-700 text-slate-900 dark:text-white placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus:border-indigo-500 disabled:opacity-60"
              />
              {parsedObjects.length > 0 && (
                <div className="flex flex-wrap gap-1.5 mt-2">
                  {parsedObjects.map((cls, i) => (
                    <span
                      key={`${cls}-${i}`}
                      className="inline-flex items-center px-2 py-0.5 rounded-md text-xs font-medium bg-indigo-50 dark:bg-indigo-500/15 text-indigo-700 dark:text-indigo-300 border border-indigo-200/70 dark:border-indigo-500/25"
                    >
                      {cls}
                    </span>
                  ))}
                </div>
              )}
            </div>

            <div>
              <button
                type="button"
                onClick={() => setShowAdvancedDetect((v) => !v)}
                className="inline-flex items-center gap-1 text-xs font-medium text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200 cursor-pointer"
              >
                {showAdvancedDetect ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                Custom detection prompt (optional)
              </button>
              {showAdvancedDetect && (
                <div className="mt-2">
                  <label htmlFor="detect-prompt-input" className="sr-only">
                    Custom detection prompt
                  </label>
                  <textarea
                    id="detect-prompt-input"
                    rows={2}
                    value={detectPrompt}
                    onChange={(e) => setDetectPrompt(e.target.value)}
                    disabled={isProcessing}
                    placeholder="Optional instruction override for multimodal LLM detection..."
                    className="w-full px-3 py-2 rounded-lg text-sm bg-slate-50 dark:bg-slate-800/80 border border-slate-300 dark:border-slate-700 text-slate-900 dark:text-white placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus:border-indigo-500 resize-none disabled:opacity-60"
                  />
                </div>
              )}
            </div>
          </div>
        )}

        {extraControls}

        {/* Active backend status */}
        {!configValid ? (
          <div className="rounded-lg p-3.5 bg-amber-50 dark:bg-amber-500/10 border border-amber-200 dark:border-amber-500/30 flex items-start justify-between gap-3">
            <div className="flex items-start gap-2.5 text-xs text-amber-900 dark:text-amber-200">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
              <p>
                <strong>{preset.label}</strong> needs credentials or a model ID before running.
              </p>
            </div>
            <button
              type="button"
              onClick={onOpenSettings}
              className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-semibold bg-amber-600 hover:bg-amber-500 text-white transition-colors cursor-pointer"
            >
              <Settings2 className="w-3.5 h-3.5" />
              Configure
            </button>
          </div>
        ) : (
          <div className="rounded-lg px-3.5 py-2.5 bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700/80 flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0 text-xs text-slate-700 dark:text-slate-200">
              <Bot className="w-4 h-4 shrink-0 text-indigo-600 dark:text-indigo-400" />
              <div className="truncate">
                <span className="font-semibold">{preset.label}</span>
                {config.model && preset.supportsModel && (
                  <span className="text-slate-500 dark:text-slate-400">
                    {' '}
                    · <code className="font-mono text-[11px]">{config.model}</code>
                  </span>
                )}
                {config.mode === 'station' && config.stationEndpoint && (
                  <span className="text-slate-500 dark:text-slate-400">
                    {' '}
                    · <code className="font-mono text-[11px]">{config.stationEndpoint}</code>
                  </span>
                )}
                {usingEnvKey && (
                  <span className="ml-1.5 text-[10px] font-medium px-1.5 py-0.5 rounded bg-emerald-100 dark:bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                    env key
                  </span>
                )}
              </div>
            </div>
            <button
              type="button"
              onClick={onOpenSettings}
              className="shrink-0 text-xs font-medium text-indigo-600 dark:text-indigo-400 hover:underline cursor-pointer"
            >
              Change
            </button>
          </div>
        )}

        {/* Action & Cancel controls */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleStart}
            disabled={selectedFiles.length === 0 || !configValid || isProcessing}
            className="flex-1 py-2.5 px-4 rounded-lg text-sm font-semibold transition-colors flex items-center justify-center gap-2 bg-indigo-600 hover:bg-indigo-500 text-white disabled:bg-slate-200 dark:disabled:bg-slate-800 disabled:text-slate-400 dark:disabled:text-slate-500 disabled:cursor-not-allowed cursor-pointer"
          >
            {isProcessing ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Processing {progress.processed}/{progress.total}
              </>
            ) : (
              <>
                <Play className="w-4 h-4" />
                {actionLabel || (variant === 'detect' ? 'Detect Objects' : 'Generate Captions')}
              </>
            )}
          </button>

          {isProcessing && (
            <button
              type="button"
              onClick={onCancelBatch}
              className="inline-flex items-center gap-1.5 py-2.5 px-3.5 rounded-lg text-sm font-medium border border-rose-300 dark:border-rose-500/40 bg-rose-50 dark:bg-rose-500/10 text-rose-700 dark:text-rose-300 hover:bg-rose-100 dark:hover:bg-rose-500/20 transition-colors cursor-pointer"
            >
              <Square className="w-3.5 h-3.5 fill-current" />
              Cancel
            </button>
          )}
        </div>

        {/* Progress Bar */}
        {isProcessing && (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
              <span className="truncate max-w-[75%]" title={progress.currentFile}>
                {progress.currentFile ? `Working on ${progress.currentFile}...` : 'Starting...'}
              </span>
              <span className="font-mono font-medium">{progressPercent}%</span>
            </div>
            <div className="w-full bg-slate-200 dark:bg-slate-800 rounded-full h-2 overflow-hidden">
              <div
                className="bg-indigo-600 dark:bg-indigo-500 h-full transition-all duration-300"
                style={{ width: `${progressPercent}%` }}
              />
            </div>
          </div>
        )}
      </section>
    </div>
  )
}
