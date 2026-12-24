import { useState, useEffect, useRef, useCallback } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import {
  AlertCircle,
  CheckCircle2,
  FileText,
  FolderUp,
  Loader2,
  Moon,
  Scan,
  Settings2,
  Sun,
  X,
} from 'lucide-react'
import { useTheme } from '../contexts/useTheme'
import UploadArea from './UploadArea'
import ResultsPanel from './ResultsPanel'
import CaptionPanel from './CaptionPanel'
import SettingsDrawer from './SettingsDrawer'
import logo from '../assets/moonlabellogo.svg'
import {
  type CaptionItem,
  type Detection,
  type EnvKeyMap,
  type ImageResult,
  createId,
} from '../types'
import {
  type BackendConfig,
  PROVIDER_PRESETS,
  appendBackendFormData,
  isBackendConfigValid,
  isMultimodalLLMMode,
  loadBackendConfig,
} from '../utils/backendConfig'
import { parseApiError } from '../utils/download'

interface ImportedDatasetPayload {
  mode: 'detect' | 'caption' | null
  format?: string | null
  items: Array<{
    filename: string
    mime: string
    image_b64: string
    detections?: Array<Omit<Detection, 'id'>>
    caption?: string
  }>
}

function base64ToFile(b64: string, filename: string, mime: string): File {
  const binary = atob(b64)
  const len = binary.length
  const bytes = new Uint8Array(len)
  for (let i = 0; i < len; i++) {
    bytes[i] = binary.charCodeAt(i)
  }
  return new File([bytes], filename, { type: mime || 'image/jpeg' })
}

export default function Home() {
  const location = useLocation()
  const navigate = useNavigate()
  const { theme, toggleTheme } = useTheme()

  const [datasetType, setDatasetType] = useState<'detect' | 'caption'>('detect')
  const [config, setConfig] = useState<BackendConfig>(() => loadBackendConfig())
  const [envKeys, setEnvKeys] = useState<EnvKeyMap>({})
  const [settingsOpen, setSettingsOpen] = useState<boolean>(() => location.pathname === '/settings')

  // Processing & cancellation state
  const [isProcessing, setIsProcessing] = useState(false)
  const [isImporting, setIsImporting] = useState(false)
  const [progress, setProgress] = useState({ processed: 0, total: 0, currentFile: '' })
  const [bannerError, setBannerError] = useState<string | null>(null)
  const [bannerInfo, setBannerInfo] = useState<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const importInputRef = useRef<HTMLInputElement | null>(null)

  // Detection state
  const [results, setResults] = useState<ImageResult[]>([])
  const lastDetectOptionsRef = useRef<{ objects: string[]; detectPrompt: string }>({
    objects: ['person'],
    detectPrompt: '',
  })

  // Caption state
  const [captionItems, setCaptionItems] = useState<CaptionItem[]>([])
  const [captionLength, setCaptionLength] = useState<'short' | 'normal' | 'long'>('short')
  const [captionPrompt, setCaptionPrompt] = useState<string>('')

  // Keep refs for safe unmount cleanup of object URLs
  const resultsRef = useRef<ImageResult[]>([])
  const captionsRef = useRef<CaptionItem[]>([])
  resultsRef.current = results
  captionsRef.current = captionItems

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
      for (const r of resultsRef.current) URL.revokeObjectURL(r.previewUrl)
      for (const c of captionsRef.current) URL.revokeObjectURL(c.previewUrl)
    }
  }, [])

  // Sync /settings URL with drawer
  useEffect(() => {
    if (location.pathname === '/settings') {
      setSettingsOpen(true)
    }
  }, [location.pathname])

  const applyImportedDataset = useCallback((payload: ImportedDatasetPayload, sourceLabel: string) => {
    if (!payload.mode || !Array.isArray(payload.items) || payload.items.length === 0) return

    if (payload.mode === 'detect') {
      const nextResults: ImageResult[] = payload.items.map((item) => {
        const file = base64ToFile(item.image_b64, item.filename, item.mime)
        const previewUrl = URL.createObjectURL(file)
        const detections: Detection[] = (item.detections || []).map((det) => ({
          ...det,
          id: createId(),
        }))
        return { id: createId(), file, previewUrl, detections, error: null }
      })
      setResults((prev) => [...prev, ...nextResults])
      setDatasetType('detect')
      const fmt = (payload.format || 'dataset').toUpperCase()
      setBannerInfo(`Imported ${nextResults.length} image${nextResults.length !== 1 ? 's' : ''} (${fmt}) from ${sourceLabel}.`)
    } else {
      const nextCaptions: CaptionItem[] = payload.items.map((item) => {
        const file = base64ToFile(item.image_b64, item.filename, item.mime)
        const previewUrl = URL.createObjectURL(file)
        return { id: createId(), file, previewUrl, caption: item.caption || '', error: null }
      })
      setCaptionItems((prev) => [...prev, ...nextCaptions])
      setDatasetType('caption')
      setBannerInfo(`Imported ${nextCaptions.length} captioned image${nextCaptions.length !== 1 ? 's' : ''} from ${sourceLabel}.`)
    }
  }, [])

  // Fetch server-side provider env-key status & optional initial dataset (--dataset)
  useEffect(() => {
    let active = true
    fetch('/api/providers')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (active && data && data.env_keys && typeof data.env_keys === 'object') {
          setEnvKeys(data.env_keys as EnvKeyMap)
        }
      })
      .catch(() => {
        // Offline or dev server without API — gracefully ignore
      })

    fetch('/api/initial-dataset')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (active && data && data.mode && Array.isArray(data.items) && data.items.length > 0) {
          applyImportedDataset(data as ImportedDatasetPayload, 'local dataset folder')
        }
      })
      .catch(() => {
        // Ignore when no initial dataset is configured
      })

    return () => {
      active = false
    }
  }, [applyImportedDataset])

  const handleImportZip = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return

    setIsImporting(true)
    setBannerError(null)
    setBannerInfo(null)
    try {
      const form = new FormData()
      form.append('archive', file)
      const res = await fetch('/api/import', { method: 'POST', body: form })
      if (!res.ok) {
        throw new Error(await parseApiError(res, 'Import failed'))
      }
      const data = (await res.json()) as ImportedDatasetPayload
      applyImportedDataset(data, file.name)
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Failed to import dataset ZIP')
    } finally {
      setIsImporting(false)
    }
  }

  const openSettings = () => setSettingsOpen(true)
  const closeSettings = () => {
    setSettingsOpen(false)
    if (location.pathname === '/settings') {
      navigate('/', { replace: true })
    }
  }

  const runSingleDetection = useCallback(
    async (
      file: File,
      objects: string[],
      detectPrompt: string,
      activeConfig: BackendConfig,
      signal?: AbortSignal,
    ): Promise<Detection[]> => {
      const targetObjects = objects.length > 0 ? objects : ['object']
      const rawDetections: Array<Omit<Detection, 'id'>> = []

      if (isMultimodalLLMMode(activeConfig.mode)) {
        const formData = new FormData()
        formData.append('image', file)
        for (const label of targetObjects) {
          formData.append('objects', label)
        }
        if (detectPrompt) {
          formData.append('detect_prompt', detectPrompt)
        }
        appendBackendFormData(formData, activeConfig)

        const response = await fetch('/api/detect', { method: 'POST', body: formData, signal })
        if (!response.ok) {
          throw new Error(await parseApiError(response, 'Detection failed'))
        }
        const data = await response.json()
        rawDetections.push(...(data.detections || []))
      } else {
        for (const label of targetObjects) {
          const formData = new FormData()
          formData.append('image', file)
          formData.append('objects', label)
          if (detectPrompt) {
            formData.append('detect_prompt', detectPrompt)
          }
          appendBackendFormData(formData, activeConfig)

          const response = await fetch('/api/detect', { method: 'POST', body: formData, signal })
          if (!response.ok) {
            throw new Error(await parseApiError(response, 'Detection failed'))
          }
          const data = await response.json()
          rawDetections.push(...(data.detections || []))
        }
      }

      return rawDetections.map((det) => ({ ...det, id: createId() }))
    },
    [],
  )

  const runSingleCaption = useCallback(
    async (
      file: File,
      length: 'short' | 'normal' | 'long',
      prompt: string,
      activeConfig: BackendConfig,
      signal?: AbortSignal,
    ): Promise<string> => {
      const form = new FormData()
      form.append('image', file)
      form.append('caption_length', length)
      if (prompt.trim()) {
        form.append('caption_prompt', prompt.trim())
      }
      appendBackendFormData(form, activeConfig)

      const res = await fetch('/api/caption', { method: 'POST', body: form, signal })
      if (!res.ok) {
        throw new Error(await parseApiError(res, 'Caption failed'))
      }
      const data = await res.json()
      return data.caption || ''
    },
    [],
  )

  const handleRunBatch = async (
    files: File[],
    options: { objects: string[]; detectPrompt: string },
  ) => {
    if (files.length === 0 || isProcessing) return

    const activeConfig = loadBackendConfig()
    setConfig(activeConfig)
    lastDetectOptionsRef.current = options

    const controller = new AbortController()
    abortRef.current = controller
    setIsProcessing(true)
    setBannerError(null)
    setProgress({ processed: 0, total: files.length, currentFile: files[0]?.name || '' })

    let failures = 0
    const modeAtStart = datasetType

    try {
      for (const [idx, file] of files.entries()) {
        if (controller.signal.aborted) break
        setProgress({ processed: idx, total: files.length, currentFile: file.name })

        const previewUrl = URL.createObjectURL(file)
        try {
          if (modeAtStart === 'detect') {
            const detections = await runSingleDetection(
              file,
              options.objects,
              options.detectPrompt,
              activeConfig,
              controller.signal,
            )
            setResults((prev) => [
              ...prev,
              { id: createId(), file, previewUrl, detections, error: null },
            ])
          } else {
            const caption = await runSingleCaption(
              file,
              captionLength,
              captionPrompt,
              activeConfig,
              controller.signal,
            )
            setCaptionItems((prev) => [
              ...prev,
              { id: createId(), file, previewUrl, caption, error: null },
            ])
          }
        } catch (err) {
          if (err instanceof DOMException && err.name === 'AbortError') {
            URL.revokeObjectURL(previewUrl)
            break
          }
          failures += 1
          const message = err instanceof Error ? err.message : 'Request failed'
          if (modeAtStart === 'detect') {
            setResults((prev) => [
              ...prev,
              { id: createId(), file, previewUrl, detections: [], error: message },
            ])
          } else {
            setCaptionItems((prev) => [
              ...prev,
              { id: createId(), file, previewUrl, caption: '', error: message },
            ])
          }
        } finally {
          setProgress({ processed: idx + 1, total: files.length, currentFile: file.name })
        }
      }

      if (failures > 0) {
        setBannerError(
          `${failures} of ${files.length} image${files.length !== 1 ? 's' : ''} failed. Inspect the highlighted card${failures !== 1 ? 's' : ''} below to see details or retry.`,
        )
      }
    } finally {
      abortRef.current = null
      setIsProcessing(false)
      setProgress({ processed: 0, total: 0, currentFile: '' })
    }
  }

  const handleCancelBatch = () => {
    abortRef.current?.abort()
  }

  // Detection editing & retry handlers
  const handleDeleteDetection = (imageId: string, detectionId: string) => {
    setResults((prev) =>
      prev.map((img) =>
        img.id === imageId
          ? { ...img, detections: img.detections.filter((d) => d.id !== detectionId) }
          : img,
      ),
    )
  }

  const handleUpdateDetectionLabel = (imageId: string, detectionId: string, newLabel: string) => {
    setResults((prev) =>
      prev.map((img) =>
        img.id === imageId
          ? {
              ...img,
              detections: img.detections.map((d) =>
                d.id === detectionId ? { ...d, label: newLabel } : d,
              ),
            }
          : img,
      ),
    )
  }

  const handleAddDetection = (imageId: string, detection: Detection) => {
    setResults((prev) =>
      prev.map((img) =>
        img.id === imageId ? { ...img, detections: [...img.detections, detection] } : img,
      ),
    )
  }

  const handleRemoveDetectionImage = (imageId: string) => {
    setResults((prev) => {
      const target = prev.find((r) => r.id === imageId)
      if (target) URL.revokeObjectURL(target.previewUrl)
      return prev.filter((r) => r.id !== imageId)
    })
  }

  const handleRetryDetectionImage = async (imageId: string) => {
    const target = results.find((r) => r.id === imageId)
    if (!target) return
    const activeConfig = loadBackendConfig()
    setResults((prev) =>
      prev.map((img) => (img.id === imageId ? { ...img, isRetrying: true, error: null } : img)),
    )
    try {
      const detections = await runSingleDetection(
        target.file,
        lastDetectOptionsRef.current.objects,
        lastDetectOptionsRef.current.detectPrompt,
        activeConfig,
      )
      setResults((prev) =>
        prev.map((img) =>
          img.id === imageId ? { ...img, detections, error: null, isRetrying: false } : img,
        ),
      )
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Detection failed'
      setResults((prev) =>
        prev.map((img) =>
          img.id === imageId ? { ...img, error: message, isRetrying: false } : img,
        ),
      )
    }
  }

  const handleClearDetections = () => {
    setResults((prev) => {
      for (const r of prev) URL.revokeObjectURL(r.previewUrl)
      return []
    })
    setBannerError(null)
  }

  // Caption editing & retry handlers
  const handleUpdateCaption = (id: string, caption: string) => {
    setCaptionItems((prev) => prev.map((it) => (it.id === id ? { ...it, caption } : it)))
  }

  const handleRemoveCaptionItem = (id: string) => {
    setCaptionItems((prev) => {
      const target = prev.find((it) => it.id === id)
      if (target) URL.revokeObjectURL(target.previewUrl)
      return prev.filter((it) => it.id !== id)
    })
  }

  const handleRetryCaptionItem = async (id: string) => {
    const target = captionItems.find((it) => it.id === id)
    if (!target) return
    const activeConfig = loadBackendConfig()
    setCaptionItems((prev) =>
      prev.map((it) => (it.id === id ? { ...it, isRetrying: true, error: null } : it)),
    )
    try {
      const caption = await runSingleCaption(target.file, captionLength, captionPrompt, activeConfig)
      setCaptionItems((prev) =>
        prev.map((it) => (it.id === id ? { ...it, caption, error: null, isRetrying: false } : it)),
      )
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Caption failed'
      setCaptionItems((prev) =>
        prev.map((it) => (it.id === id ? { ...it, error: message, isRetrying: false } : it)),
      )
    }
  }

  const handleClearCaptions = () => {
    setCaptionItems((prev) => {
      for (const c of prev) URL.revokeObjectURL(c.previewUrl)
      return []
    })
    setBannerError(null)
  }

  const preset = PROVIDER_PRESETS[config.mode]
  const configReady = isBackendConfigValid(config, envKeys)

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 transition-colors">
      {/* Compact Sticky Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 dark:border-slate-800/80 bg-white/85 dark:bg-slate-950/85 backdrop-blur-md">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          {/* Brand */}
          <div className="flex items-center gap-2.5">
            <img src={logo} alt="MoonLabel logo" className="w-9 h-9 shrink-0" />
            <div>
              <h1 className="text-lg font-bold tracking-tight text-slate-900 dark:text-white leading-none">
                MoonLabel
              </h1>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5 hidden sm:block">
                Object Detection &amp; Image Caption Studio
              </p>
            </div>
          </div>

          {/* Right Controls */}
          <div className="flex flex-wrap items-center gap-2 sm:gap-3">
            {/* Mode Switcher */}
            <div
              role="tablist"
              aria-label="Dataset mode"
              className="inline-flex items-center p-0.5 rounded-lg bg-slate-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800"
            >
              <button
                type="button"
                role="tab"
                aria-selected={datasetType === 'detect'}
                disabled={isProcessing}
                onClick={() => setDatasetType('detect')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition-all cursor-pointer disabled:cursor-not-allowed ${
                  datasetType === 'detect'
                    ? 'bg-white dark:bg-slate-800 text-indigo-600 dark:text-indigo-400 shadow-xs'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                <Scan className="w-3.5 h-3.5" />
                Detection
                {results.length > 0 && (
                  <span className="px-1.5 py-0.2 rounded-full text-[10px] bg-indigo-100 dark:bg-indigo-500/20 text-indigo-700 dark:text-indigo-300">
                    {results.length}
                  </span>
                )}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={datasetType === 'caption'}
                disabled={isProcessing}
                onClick={() => setDatasetType('caption')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition-all cursor-pointer disabled:cursor-not-allowed ${
                  datasetType === 'caption'
                    ? 'bg-white dark:bg-slate-800 text-indigo-600 dark:text-indigo-400 shadow-xs'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                <FileText className="w-3.5 h-3.5" />
                Caption
                {captionItems.length > 0 && (
                  <span className="px-1.5 py-0.2 rounded-full text-[10px] bg-indigo-100 dark:bg-indigo-500/20 text-indigo-700 dark:text-indigo-300">
                    {captionItems.length}
                  </span>
                )}
              </button>
            </div>

            {/* Import existing dataset ZIP */}
            <input
              ref={importInputRef}
              type="file"
              accept=".zip,application/zip"
              onChange={handleImportZip}
              className="hidden"
            />
            <button
              type="button"
              disabled={isProcessing || isImporting}
              onClick={() => importInputRef.current?.click()}
              title="Import existing YOLO, COCO, VOC, or Caption ZIP for review"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-200 disabled:opacity-50 transition-colors cursor-pointer"
            >
              {isImporting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FolderUp className="w-3.5 h-3.5" />}
              <span className="hidden sm:inline">Import ZIP</span>
            </button>

            {/* Settings button with status dot */}
            <button
              type="button"
              onClick={openSettings}
              className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-medium border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-200 transition-colors cursor-pointer"
            >
              <span
                className={`w-2 h-2 rounded-full ${configReady ? 'bg-emerald-500' : 'bg-amber-500'}`}
                aria-hidden="true"
              />
              <Settings2 className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">{preset.shortLabel}</span>
              <span className="sm:hidden">Settings</span>
            </button>

            {/* Theme toggle */}
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
              className="p-2 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-300 transition-colors cursor-pointer"
            >
              {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </div>
      </header>

      {/* Main Workspace */}
      <main className="max-w-6xl mx-auto px-4 sm:px-6 py-6">
        <UploadArea
          variant={datasetType}
          config={config}
          envKeys={envKeys}
          onOpenSettings={openSettings}
          isProcessing={isProcessing}
          progress={progress}
          onRunBatch={handleRunBatch}
          onCancelBatch={handleCancelBatch}
          actionLabel={datasetType === 'detect' ? 'Detect Objects' : 'Generate Captions'}
          extraControls={
            datasetType === 'caption' ? (
              <div className="space-y-3">
                <div>
                  <label
                    htmlFor="caption-length-select"
                    className="block text-sm font-medium text-slate-700 dark:text-slate-200 mb-1.5"
                  >
                    Caption Length
                  </label>
                  <select
                    id="caption-length-select"
                    value={captionLength}
                    disabled={isProcessing}
                    onChange={(e) => setCaptionLength(e.target.value as 'short' | 'normal' | 'long')}
                    className="w-full px-3 py-2 rounded-lg text-sm bg-slate-50 dark:bg-slate-800/80 border border-slate-300 dark:border-slate-700 text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus:border-indigo-500 disabled:opacity-60"
                  >
                    <option value="short">Short (concise 1 sentence)</option>
                    <option value="normal">Normal (balanced description)</option>
                    <option value="long">Long (detailed scene description)</option>
                  </select>
                </div>
                <div>
                  <label
                    htmlFor="caption-prompt-input"
                    className="block text-sm font-medium text-slate-700 dark:text-slate-200 mb-1.5"
                  >
                    Custom Prompt <span className="text-xs font-normal text-slate-500 dark:text-slate-400">(optional)</span>
                  </label>
                  <textarea
                    id="caption-prompt-input"
                    rows={2}
                    value={captionPrompt}
                    disabled={isProcessing}
                    onChange={(e) => setCaptionPrompt(e.target.value)}
                    placeholder="Leave empty to use length preset, or specify a custom instruction..."
                    className="w-full px-3 py-2 rounded-lg text-sm bg-slate-50 dark:bg-slate-800/80 border border-slate-300 dark:border-slate-700 text-slate-900 dark:text-white placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus:border-indigo-500 resize-none disabled:opacity-60"
                  />
                </div>
              </div>
            ) : undefined
          }
        />

        {/* Info Banner (e.g. dataset imported) */}
        {bannerInfo && (
          <div className="mt-5 flex items-center justify-between gap-3 p-3.5 rounded-xl bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/30 text-sm text-emerald-800 dark:text-emerald-200">
            <div className="flex items-center gap-2.5">
              <CheckCircle2 className="w-4 h-4 shrink-0" />
              <span>{bannerInfo}</span>
            </div>
            <button
              type="button"
              onClick={() => setBannerInfo(null)}
              aria-label="Dismiss notification"
              className="p-1 rounded hover:bg-emerald-100 dark:hover:bg-emerald-500/20 cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        )}

        {/* Batch Summary Alert */}
        {bannerError && (
          <div className="mt-5 flex items-center justify-between gap-3 p-3.5 rounded-xl bg-rose-50 dark:bg-rose-500/10 border border-rose-200 dark:border-rose-500/30 text-sm text-rose-800 dark:text-rose-200">
            <div className="flex items-center gap-2.5">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{bannerError}</span>
            </div>
            <button
              type="button"
              onClick={() => setBannerError(null)}
              aria-label="Dismiss error"
              className="p-1 rounded hover:bg-rose-100 dark:hover:bg-rose-500/20 cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        )}

        {/* Active Mode Results */}
        {datasetType === 'detect' ? (
          results.length > 0 && (
            <ResultsPanel
              results={results}
              onDeleteDetection={handleDeleteDetection}
              onUpdateDetectionLabel={handleUpdateDetectionLabel}
              onAddDetection={handleAddDetection}
              onRemoveImage={handleRemoveDetectionImage}
              onRetryImage={handleRetryDetectionImage}
              onClearAll={handleClearDetections}
            />
          )
        ) : (
          captionItems.length > 0 && (
            <CaptionPanel
              items={captionItems}
              captionLength={captionLength}
              captionPrompt={captionPrompt}
              config={config}
              onUpdateCaption={handleUpdateCaption}
              onRetryItem={handleRetryCaptionItem}
              onRemoveItem={handleRemoveCaptionItem}
              onClearAll={handleClearCaptions}
            />
          )
        )}
      </main>

      {/* Slide-over Settings Drawer (preserves Home state!) */}
      <SettingsDrawer
        open={settingsOpen}
        onClose={closeSettings}
        envKeys={envKeys}
        onConfigSaved={(saved) => setConfig(saved)}
      />
    </div>
  )
}
