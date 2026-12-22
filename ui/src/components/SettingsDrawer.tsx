import { useState, useEffect, useCallback } from 'react'
import {
  Check,
  CheckCircle2,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  PlugZap,
  RotateCcw,
  Save,
  ShieldAlert,
  Trash2,
  X,
  XCircle,
} from 'lucide-react'
import type { EnvKeyMap } from '../types'
import {
  type BackendConfig,
  type BackendMode,
  DEFAULT_STATION_ENDPOINT,
  PROVIDER_PRESETS,
  appendBackendFormData,
  clearProviderApiKey,
  hasEnvApiKey,
  isBackendConfigValid,
  isModeConfigured,
  loadBackendConfig,
  saveBackendConfig,
} from '../utils/backendConfig'
import { parseApiError } from '../utils/download'

const LLM_MODES: BackendMode[] = [
  'openai',
  'gemini',
  'anthropic',
  'ollama',
  'openrouter',
  'openai-compatible',
]
const MOONDREAM_MODES: BackendMode[] = ['cloud', 'station', 'local']

interface SettingsDrawerProps {
  open: boolean
  onClose: () => void
  envKeys: EnvKeyMap
  onConfigSaved: (config: BackendConfig) => void
}

type TestState =
  | { status: 'idle' }
  | { status: 'testing' }
  | { status: 'success'; message: string }
  | { status: 'error'; message: string }

export default function SettingsDrawer({
  open,
  onClose,
  envKeys,
  onConfigSaved,
}: SettingsDrawerProps) {
  const [mode, setMode] = useState<BackendMode>('cloud')
  const [apiKey, setApiKey] = useState('')
  const [stationEndpoint, setStationEndpoint] = useState(DEFAULT_STATION_ENDPOINT)
  const [model, setModel] = useState('')
  const [baseUrl, setBaseUrl] = useState('')
  const [showApiKey, setShowApiKey] = useState(false)
  const [isSaved, setIsSaved] = useState(false)
  const [isDirty, setIsDirty] = useState(false)
  const [testState, setTestState] = useState<TestState>({ status: 'idle' })
  // Track drafts per mode while drawer is open so switching tabs doesn't lose typed input
  const [drafts, setDrafts] = useState<Partial<Record<BackendMode, BackendConfig>>>({})

  const syncFromStorage = useCallback(() => {
    const cfg = loadBackendConfig()
    setMode(cfg.mode)
    setApiKey(cfg.apiKey)
    setStationEndpoint(cfg.stationEndpoint)
    setModel(cfg.model)
    setBaseUrl(cfg.baseUrl)
    setDrafts({})
    setIsSaved(false)
    setIsDirty(false)
    setTestState({ status: 'idle' })
    setShowApiKey(false)
  }, [])

  useEffect(() => {
    if (open) {
      syncFromStorage()
    }
  }, [open, syncFromStorage])

  useEffect(() => {
    if (!open) return
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    document.addEventListener('keydown', handleKeyDown)
    document.body.style.overflow = 'hidden'
    return () => {
      document.removeEventListener('keydown', handleKeyDown)
      document.body.style.overflow = ''
    }
  }, [open, onClose])

  if (!open) return null

  const currentConfig: BackendConfig = { mode, apiKey, stationEndpoint, model, baseUrl }
  const preset = PROVIDER_PRESETS[mode]
  const envAvailable = hasEnvApiKey(mode, envKeys)
  const canSave = isBackendConfigValid(currentConfig, envKeys)

  const handleSelectMode = (nextMode: BackendMode) => {
    if (nextMode === mode) return
    // Preserve unsaved edits for the mode we're leaving
    const nextDrafts = { ...drafts, [mode]: currentConfig }
    setDrafts(nextDrafts)

    const existingDraft = nextDrafts[nextMode]
    const nextCfg = existingDraft ?? loadBackendConfig(nextMode)
    setMode(nextMode)
    setApiKey(nextCfg.apiKey)
    setStationEndpoint(nextCfg.stationEndpoint)
    setModel(nextCfg.model)
    setBaseUrl(nextCfg.baseUrl)
    setIsSaved(false)
    setIsDirty(true)
    setTestState({ status: 'idle' })
    setShowApiKey(false)
  }

  const updateField = <K extends keyof BackendConfig>(field: K, value: BackendConfig[K]) => {
    setIsDirty(true)
    setIsSaved(false)
    setTestState({ status: 'idle' })
    if (field === 'apiKey') setApiKey(value as string)
    if (field === 'stationEndpoint') setStationEndpoint(value as string)
    if (field === 'model') setModel(value as string)
    if (field === 'baseUrl') setBaseUrl(value as string)
  }

  const handleSave = () => {
    if (!canSave) return
    const normalized: BackendConfig = {
      mode,
      apiKey: apiKey.trim(),
      stationEndpoint: stationEndpoint.trim() || DEFAULT_STATION_ENDPOINT,
      model: model.trim(),
      baseUrl: baseUrl.trim(),
    }
    saveBackendConfig(normalized)
    onConfigSaved(normalized)
    setIsSaved(true)
    setIsDirty(false)
    setDrafts((prev) => {
      const copy = { ...prev }
      delete copy[mode]
      return copy
    })
  }

  const handleClearApiKey = () => {
    setApiKey('')
    clearProviderApiKey(mode)
    setIsDirty(true)
    setIsSaved(false)
    setTestState({ status: 'idle' })
    onConfigSaved(loadBackendConfig())
  }

  const handleResetStationEndpoint = () => {
    setStationEndpoint(DEFAULT_STATION_ENDPOINT)
    localStorage.removeItem('moondream_station_endpoint')
    setIsDirty(true)
    setIsSaved(false)
    setTestState({ status: 'idle' })
  }

  const handleTestConnection = async () => {
    setTestState({ status: 'testing' })
    try {
      const form = new FormData()
      appendBackendFormData(form, currentConfig)
      const res = await fetch('/api/test-connection', { method: 'POST', body: form })
      if (!res.ok) {
        throw new Error(await parseApiError(res, 'Connection test failed'))
      }
      const data = await res.json()
      setTestState({
        status: 'success',
        message: data.message || 'Connection verified successfully.',
      })
    } catch (err) {
      setTestState({
        status: 'error',
        message: err instanceof Error ? err.message : 'Connection test failed',
      })
    }
  }

  const renderProviderButton = (m: BackendMode) => {
    const p = PROVIDER_PRESETS[m]
    const active = mode === m
    const configured = active
      ? isBackendConfigValid(currentConfig, envKeys)
      : drafts[m]
        ? isBackendConfigValid(drafts[m]!, envKeys)
        : isModeConfigured(m, envKeys)

    return (
      <button
        key={m}
        type="button"
        onClick={() => handleSelectMode(m)}
        aria-pressed={active}
        className={`relative flex items-center justify-between gap-2 px-3 py-2.5 rounded-lg border text-sm font-medium text-left transition-all cursor-pointer ${
          active
            ? 'border-indigo-500 bg-indigo-50 dark:bg-indigo-500/15 text-indigo-700 dark:text-indigo-200 ring-1 ring-indigo-500/40'
            : 'border-slate-200 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-800/60 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800'
        }`}
      >
        <span className="truncate">{p.label}</span>
        {configured && (
          <span
            className="shrink-0 inline-flex items-center justify-center w-2 h-2 rounded-full bg-emerald-500"
            title="Configured"
            aria-label="Configured"
          />
        )}
      </button>
    )
  }

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end"
      role="dialog"
      aria-modal="true"
      aria-labelledby="settings-drawer-title"
    >
      {/* Backdrop */}
      <div
        className="fixed inset-0 bg-slate-950/60 backdrop-blur-xs transition-opacity"
        onClick={onClose}
      />

      {/* Drawer panel */}
      <aside className="relative z-10 w-full max-w-xl bg-white dark:bg-slate-900 border-l border-slate-200 dark:border-slate-800 shadow-2xl flex flex-col h-full">
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-200 dark:border-slate-800 shrink-0">
          <div>
            <h2 id="settings-drawer-title" className="text-lg font-semibold text-slate-900 dark:text-white">
              Backend Settings
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Your current workspace results stay intact while you change providers.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close settings"
            className="p-2 rounded-lg text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-6">
          {/* Provider selection */}
          <div className="space-y-4">
            <div>
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Multimodal LLMs
                </span>
                <span className="inline-flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400">
                  <span className="w-2 h-2 rounded-full bg-emerald-500 inline-block" />
                  Ready
                </span>
              </div>
              <div className="grid grid-cols-2 gap-2">{LLM_MODES.map(renderProviderButton)}</div>
            </div>

            <div>
              <span className="block text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">
                Moondream VLM
              </span>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                {MOONDREAM_MODES.map(renderProviderButton)}
              </div>
            </div>
          </div>

          {/* Active provider config */}
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/40 p-4 space-y-4">
            <div>
              <h3 className="text-sm font-semibold text-slate-900 dark:text-white">{preset.label}</h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">{preset.description}</p>
            </div>

            {/* API Key */}
            {(preset.requiresApiKey || mode === 'ollama' || mode === 'openai-compatible') && (
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label htmlFor="settings-api-key" className="text-sm font-medium text-slate-700 dark:text-slate-200">
                    API Key{' '}
                    {(!preset.requiresApiKey || envAvailable) && (
                      <span className="text-xs font-normal text-slate-500 dark:text-slate-400">(optional)</span>
                    )}
                  </label>
                  {envAvailable && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-emerald-100 dark:bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                      <KeyRound className="w-3 h-3" />
                      Server env key detected
                    </span>
                  )}
                </div>
                <div className="relative">
                  <input
                    id="settings-api-key"
                    type={showApiKey ? 'text' : 'password'}
                    value={apiKey}
                    onChange={(e) => updateField('apiKey', e.target.value)}
                    placeholder={
                      envAvailable
                        ? 'Using server environment variable (leave empty or override)'
                        : preset.apiKeyPlaceholder || 'Enter your API key'
                    }
                    autoComplete="off"
                    className="w-full px-3 py-2 pr-10 rounded-lg text-sm bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 text-slate-900 dark:text-white placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus:border-indigo-500"
                  />
                  <button
                    type="button"
                    onClick={() => setShowApiKey((v) => !v)}
                    aria-label={showApiKey ? 'Hide API key' : 'Show API key'}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 cursor-pointer"
                  >
                    {showApiKey ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                  </button>
                </div>
                {apiKey && (
                  <button
                    type="button"
                    onClick={handleClearApiKey}
                    className="mt-1.5 inline-flex items-center gap-1 text-xs text-rose-600 dark:text-rose-400 hover:underline cursor-pointer"
                  >
                    <Trash2 className="w-3 h-3" />
                    Clear saved key
                  </button>
                )}
              </div>
            )}

            {/* Model */}
            {preset.supportsModel && (
              <div>
                <label htmlFor="settings-model" className="block text-sm font-medium text-slate-700 dark:text-slate-200 mb-1.5">
                  Model ID
                </label>
                <input
                  id="settings-model"
                  type="text"
                  value={model}
                  onChange={(e) => updateField('model', e.target.value)}
                  placeholder={preset.modelPlaceholder || 'Model id'}
                  className="w-full px-3 py-2 rounded-lg text-sm font-mono bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 text-slate-900 dark:text-white placeholder:font-sans placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus:border-indigo-500"
                />
              </div>
            )}

            {/* Base URL */}
            {preset.supportsBaseUrl && (
              <div>
                <label htmlFor="settings-base-url" className="block text-sm font-medium text-slate-700 dark:text-slate-200 mb-1.5">
                  Base URL{' '}
                  {mode !== 'openai-compatible' && (
                    <span className="text-xs font-normal text-slate-500 dark:text-slate-400">(optional override)</span>
                  )}
                </label>
                <input
                  id="settings-base-url"
                  type="url"
                  value={baseUrl}
                  onChange={(e) => updateField('baseUrl', e.target.value)}
                  placeholder={preset.defaultBaseUrl}
                  className="w-full px-3 py-2 rounded-lg text-sm font-mono bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 text-slate-900 dark:text-white placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus:border-indigo-500"
                />
              </div>
            )}

            {/* Station Endpoint */}
            {mode === 'station' && (
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label htmlFor="settings-station-endpoint" className="text-sm font-medium text-slate-700 dark:text-slate-200">
                    Station Endpoint
                  </label>
                  {stationEndpoint.trim() !== DEFAULT_STATION_ENDPOINT && (
                    <button
                      type="button"
                      onClick={handleResetStationEndpoint}
                      className="inline-flex items-center gap-1 text-xs text-slate-500 hover:text-slate-900 dark:hover:text-white cursor-pointer"
                    >
                      <RotateCcw className="w-3 h-3" />
                      Reset default
                    </button>
                  )}
                </div>
                <input
                  id="settings-station-endpoint"
                  type="url"
                  value={stationEndpoint}
                  onChange={(e) => updateField('stationEndpoint', e.target.value)}
                  placeholder={DEFAULT_STATION_ENDPOINT}
                  className="w-full px-3 py-2 rounded-lg text-sm font-mono bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 text-slate-900 dark:text-white placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 focus:border-indigo-500"
                />
                <p className="text-xs text-slate-500 dark:text-slate-400 mt-1.5">
                  Make sure Moondream Station is running locally on this URL.
                </p>
              </div>
            )}

            {/* Local HF info */}
            {mode === 'local' && (
              <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
                Runs <code className="px-1 py-0.5 rounded bg-slate-200 dark:bg-slate-700">vikhyatk/moondream2</code>{' '}
                offline via Hugging Face. Requires{' '}
                <code className="px-1 py-0.5 rounded bg-slate-200 dark:bg-slate-700">pip install "moonlabel[local]"</code>.
              </p>
            )}

            {/* Connection test result */}
            {testState.status === 'success' && (
              <div className="flex items-start gap-2 p-3 rounded-lg bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/30 text-xs text-emerald-800 dark:text-emerald-200">
                <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{testState.message}</span>
              </div>
            )}
            {testState.status === 'error' && (
              <div className="flex items-start gap-2 p-3 rounded-lg bg-rose-50 dark:bg-rose-500/10 border border-rose-200 dark:border-rose-500/30 text-xs text-rose-800 dark:text-rose-200">
                <XCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span className="break-words">{testState.message}</span>
              </div>
            )}
          </div>

          {/* Local storage security note */}
          <div className="flex items-start gap-2.5 px-3.5 py-3 rounded-lg bg-slate-100/80 dark:bg-slate-800/50 border border-slate-200/80 dark:border-slate-800 text-xs text-slate-600 dark:text-slate-400">
            <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5 text-slate-500 dark:text-slate-400" />
            <p>
              API keys entered here are stored in your browser&apos;s <code className="font-mono">localStorage</code>{' '}
              and sent only to your local MoonLabel server. You can also export provider environment variables before
              running <code className="font-mono">moonlabel-ui</code> to avoid storing keys in the browser.
            </p>
          </div>
        </div>

        {/* Footer actions */}
        <div className="px-6 py-4 border-t border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/90 flex flex-wrap items-center justify-between gap-3 shrink-0">
          <button
            type="button"
            onClick={handleTestConnection}
            disabled={!canSave || testState.status === 'testing'}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-sm font-medium border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors cursor-pointer"
          >
            {testState.status === 'testing' ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <PlugZap className="w-4 h-4" />
            )}
            Test Connection
          </button>

          <div className="flex items-center gap-3">
            {isSaved && !isDirty && (
              <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-600 dark:text-emerald-400">
                <Check className="w-4 h-4" />
                Saved
              </span>
            )}
            {isDirty && (
              <span className="text-xs text-amber-600 dark:text-amber-400 font-medium">Unsaved changes</span>
            )}
            <button
              type="button"
              onClick={handleSave}
              disabled={!canSave}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium bg-indigo-600 hover:bg-indigo-500 text-white disabled:opacity-50 disabled:cursor-not-allowed transition-colors cursor-pointer"
            >
              <Save className="w-4 h-4" />
              Save Settings
            </button>
          </div>
        </div>
      </aside>
    </div>
  )
}
