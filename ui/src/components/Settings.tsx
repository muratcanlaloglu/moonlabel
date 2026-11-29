import { useState, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import { useTheme } from '../contexts/useTheme'
import {
  type BackendMode,
  PROVIDER_PRESETS,
  isBackendConfigValid,
  loadBackendConfig,
  saveBackendConfig,
} from '../utils/backendConfig'

const MOONDREAM_MODES: BackendMode[] = ['cloud', 'station', 'local']
const LLM_MODES: BackendMode[] = ['openai', 'gemini', 'anthropic', 'ollama', 'openrouter', 'openai-compatible']

export default function Settings() {
  const navigate = useNavigate()
  const { theme, toggleTheme } = useTheme()
  const [mode, setMode] = useState<BackendMode>('cloud')
  const [apiKey, setApiKey] = useState('')
  const [stationEndpoint, setStationEndpoint] = useState('http://localhost:2020/v1')
  const [model, setModel] = useState('')
  const [baseUrl, setBaseUrl] = useState('')
  const [showApiKey, setShowApiKey] = useState(false)
  const [isSaved, setIsSaved] = useState(false)

  useEffect(() => {
    const cfg = loadBackendConfig()
    setMode(cfg.mode)
    setApiKey(cfg.apiKey)
    setStationEndpoint(cfg.stationEndpoint)
    setModel(cfg.model)
    setBaseUrl(cfg.baseUrl)
  }, [])

  const handleSelectMode = (nextMode: BackendMode) => {
    const cfg = loadBackendConfig(nextMode)
    setMode(nextMode)
    setApiKey(cfg.apiKey)
    setStationEndpoint(cfg.stationEndpoint)
    setModel(cfg.model)
    setBaseUrl(cfg.baseUrl)
    setIsSaved(false)
  }

  const preset = PROVIDER_PRESETS[mode]
  const currentConfig = { mode, apiKey, stationEndpoint, model, baseUrl }
  const canSave = isBackendConfigValid(currentConfig)

  const handleSave = () => {
    if (!canSave) return
    saveBackendConfig(currentConfig)
    setIsSaved(true)
    setTimeout(() => setIsSaved(false), 2000)
  }

  const handleClearApiKey = () => {
    setApiKey('')
    if (mode === 'cloud') {
      localStorage.removeItem('moondream_api_key')
    }
    saveBackendConfig({ ...currentConfig, apiKey: '' })
  }

  const handleResetStationEndpoint = () => {
    setStationEndpoint('http://localhost:2020/v1')
    localStorage.removeItem('moondream_station_endpoint')
  }

  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-900 text-gray-900 dark:text-white transition-colors">
      {/* Header */}
      <header className="flex justify-between items-center p-6 border-b border-gray-200 dark:border-gray-700">
        <div className="flex items-center gap-4">
          <button
            onClick={() => navigate('/')}
            className="flex items-center gap-2 p-2 rounded-lg bg-gray-200 dark:bg-gray-800 hover:bg-gray-300 dark:hover:bg-gray-700 transition-colors"
          >
            ← Back to Home
          </button>
          <div>
            <h1 className="text-2xl font-bold">Settings</h1>
            <p className="text-gray-600 dark:text-gray-400 text-sm">
              Configure Moondream or any Multimodal LLM provider
            </p>
          </div>
        </div>
        <button
          onClick={toggleTheme}
          className="p-2 rounded-lg bg-gray-200 dark:bg-gray-800 hover:bg-gray-300 dark:hover:bg-gray-700 transition-colors"
          title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
        >
          {theme === 'dark' ? '☀️' : '🌙'}
        </button>
      </header>

      {/* Main Content */}
      <main className="p-6">
        <div className="max-w-4xl mx-auto space-y-6">
          {/* AI Backend Configuration */}
          <div className="bg-white dark:bg-gray-800 rounded-lg p-6 border border-gray-200 dark:border-gray-700">
            <h2 className="text-xl font-semibold mb-2 flex items-center gap-2">
              🔗 AI Backend Configuration
            </h2>
            <p className="text-gray-600 dark:text-gray-400 mb-6">
              Select a Multimodal LLM provider or Moondream backend for object detection and image captioning.
            </p>

            {/* Multimodal LLM providers */}
            <div className="mb-4">
              <label className="block text-sm font-medium mb-2 text-gray-700 dark:text-gray-300">
                Multimodal LLMs
              </label>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {LLM_MODES.map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => handleSelectMode(m)}
                    className={`px-3 py-2 rounded-lg border text-sm font-medium text-left transition-colors ${
                      mode === m
                        ? 'border-blue-500 bg-blue-50 dark:bg-blue-900/30 text-blue-700 dark:text-blue-300'
                        : 'border-gray-300 dark:border-gray-600 bg-gray-50 dark:bg-gray-700/40 hover:bg-gray-100 dark:hover:bg-gray-700'
                    }`}
                  >
                    {PROVIDER_PRESETS[m].label}
                  </button>
                ))}
              </div>
            </div>

            {/* Moondream modes */}
            <div className="mb-6">
              <label className="block text-sm font-medium mb-2 text-gray-700 dark:text-gray-300">
                Moondream VLM
              </label>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                {MOONDREAM_MODES.map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => handleSelectMode(m)}
                    className={`px-3 py-2 rounded-lg border text-sm font-medium text-left transition-colors ${
                      mode === m
                        ? 'border-blue-500 bg-blue-50 dark:bg-blue-900/30 text-blue-700 dark:text-blue-300'
                        : 'border-gray-300 dark:border-gray-600 bg-gray-50 dark:bg-gray-700/40 hover:bg-gray-100 dark:hover:bg-gray-700'
                    }`}
                  >
                    {PROVIDER_PRESETS[m].label}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-4">
              {/* API Key field */}
              {(preset.requiresApiKey || mode === 'ollama' || mode === 'openai-compatible') && (
                <div>
                  <label className="block text-sm font-medium mb-2">
                    API Key {!preset.requiresApiKey && <span className="text-gray-500 font-normal">(optional)</span>}
                  </label>
                  <div className="relative">
                    <input
                      type={showApiKey ? 'text' : 'password'}
                      value={apiKey}
                      onChange={(e) => setApiKey(e.target.value)}
                      placeholder={preset.apiKeyPlaceholder || 'Enter your API key'}
                      className="w-full px-3 py-2 pr-12 bg-gray-100 dark:bg-gray-700 border border-gray-300 dark:border-gray-600 rounded-lg focus:outline-none focus:border-blue-400 text-gray-900 dark:text-white"
                    />
                    <button
                      type="button"
                      onClick={() => setShowApiKey(!showApiKey)}
                      className="absolute right-3 top-1/2 transform -translate-y-1/2 text-gray-500 dark:text-gray-400 hover:text-gray-700 dark:hover:text-white"
                    >
                      {showApiKey ? '🙈' : '👁️'}
                    </button>
                  </div>
                </div>
              )}

              {/* Model field */}
              {preset.supportsModel && (
                <div>
                  <label className="block text-sm font-medium mb-2">Model</label>
                  <input
                    type="text"
                    value={model}
                    onChange={(e) => setModel(e.target.value)}
                    placeholder={preset.modelPlaceholder || 'Enter model name'}
                    className="w-full px-3 py-2 bg-gray-100 dark:bg-gray-700 border border-gray-300 dark:border-gray-600 rounded-lg focus:outline-none focus:border-blue-400 text-gray-900 dark:text-white"
                  />
                  {preset.suggestedModels && preset.suggestedModels.length > 0 && (
                    <div className="flex flex-wrap gap-2 mt-2">
                      {preset.suggestedModels.map((suggested) => (
                        <button
                          key={suggested}
                          type="button"
                          onClick={() => setModel(suggested)}
                          className="text-xs px-2 py-1 rounded bg-gray-100 dark:bg-gray-700 hover:bg-gray-200 dark:hover:bg-gray-600 border border-gray-300 dark:border-gray-600"
                        >
                          {suggested}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* Base URL field */}
              {preset.supportsBaseUrl && (
                <div>
                  <label className="block text-sm font-medium mb-2">
                    Base URL{' '}
                    {mode !== 'openai-compatible' && (
                      <span className="text-gray-500 font-normal">(optional override)</span>
                    )}
                  </label>
                  <input
                    type="url"
                    value={baseUrl}
                    onChange={(e) => setBaseUrl(e.target.value)}
                    placeholder={preset.defaultBaseUrl}
                    className="w-full px-3 py-2 bg-gray-100 dark:bg-gray-700 border border-gray-300 dark:border-gray-600 rounded-lg focus:outline-none focus:border-blue-400 text-gray-900 dark:text-white"
                  />
                </div>
              )}

              {/* Station Endpoint */}
              {mode === 'station' && (
                <div>
                  <label className="block text-sm font-medium mb-2">Station Endpoint</label>
                  <input
                    type="url"
                    value={stationEndpoint}
                    onChange={(e) => setStationEndpoint(e.target.value)}
                    placeholder="http://localhost:2020/v1"
                    className="w-full px-3 py-2 bg-gray-100 dark:bg-gray-700 border border-gray-300 dark:border-gray-600 rounded-lg focus:outline-none focus:border-blue-400 text-gray-900 dark:text-white"
                  />
                  <p className="text-sm text-gray-500 dark:text-gray-400 mt-2">
                    Make sure your Moondream Station is running locally
                  </p>
                </div>
              )}

              <div className="flex flex-wrap gap-3 pt-2">
                <button
                  onClick={handleSave}
                  disabled={!canSave}
                  className={`px-4 py-2 rounded-lg font-medium transition-colors ${
                    canSave
                      ? 'bg-blue-600 hover:bg-blue-700 text-white'
                      : 'bg-gray-300 dark:bg-gray-600 text-gray-500 dark:text-gray-400 cursor-not-allowed'
                  }`}
                >
                  💾 Save Settings
                </button>

                {apiKey && (
                  <button
                    onClick={handleClearApiKey}
                    className="px-4 py-2 rounded-lg bg-red-600 hover:bg-red-700 text-white transition-colors"
                  >
                    Clear API Key
                  </button>
                )}

                {mode === 'station' && stationEndpoint && (
                  <button
                    onClick={handleResetStationEndpoint}
                    className="px-4 py-2 rounded-lg bg-red-600 hover:bg-red-700 text-white transition-colors"
                  >
                    Reset Endpoint
                  </button>
                )}

                {isSaved && (
                  <div className="flex items-center text-green-600 dark:text-green-400 text-sm">
                    ✅ Settings saved successfully!
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Supported AI Services */}
          <div className="bg-white dark:bg-gray-800 rounded-lg p-6 border border-gray-200 dark:border-gray-700">
            <h2 className="text-xl font-semibold mb-2">Supported AI Providers</h2>
            <p className="text-gray-600 dark:text-gray-400 mb-6">
              MoonLabel works with modern Multimodal LLMs as well as Moondream.
            </p>

            <div className="space-y-4">
              <div className="bg-gray-100 dark:bg-gray-700 rounded-lg p-4 border border-gray-200 dark:border-gray-600">
                <h3 className="font-semibold mb-2">Multimodal LLMs</h3>
                <ul className="text-sm text-gray-700 dark:text-gray-300 space-y-1.5 ml-4">
                  <li>
                    • <strong>Google Gemini</strong> — Uses Gemini&apos;s native 0–1000 <code>box_2d</code> grounding
                    (e.g. <code>gemini-2.5-flash</code>, <code>gemini-2.5-pro</code>).
                  </li>
                  <li>
                    • <strong>OpenAI</strong> — GPT-4o / GPT-4.1 vision models with structured JSON outputs.
                  </li>
                  <li>
                    • <strong>Anthropic Claude</strong> — Claude Sonnet / Haiku vision via the Messages API.
                  </li>
                  <li>
                    • <strong>Ollama</strong> — Run local multimodal models (<code>qwen2.5vl</code>,{' '}
                    <code>llama3.2-vision</code>, <code>gemma3</code>) completely offline.
                  </li>
                  <li>
                    • <strong>OpenRouter &amp; OpenAI-Compatible</strong> — Connect to OpenRouter, vLLM, LM Studio,
                    Groq, Together, or any OpenAI-compatible vision endpoint.
                  </li>
                </ul>
              </div>

              <div className="bg-gray-100 dark:bg-gray-700 rounded-lg p-4 border border-gray-200 dark:border-gray-600">
                <h3 className="font-semibold mb-2">Moondream Vision API</h3>
                <ul className="text-sm text-gray-700 dark:text-gray-300 space-y-1.5 ml-4">
                  <li>
                    • <strong>Cloud</strong> — Hosted Moondream API (<a href="https://moondream.ai" target="_blank" rel="noopener noreferrer" className="text-blue-600 dark:text-blue-400 underline">moondream.ai</a>).
                  </li>
                  <li>
                    • <strong>Station</strong> — Native on-device inference at <code>http://localhost:2020/v1</code>.
                  </li>
                  <li>
                    • <strong>Local (Hugging Face)</strong> — Offline <code>vikhyatk/moondream2</code> with CUDA / MPS / CPU support.
                  </li>
                </ul>
              </div>
            </div>
          </div>
        </div>
      </main>
    </div>
  )
}
