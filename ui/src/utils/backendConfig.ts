import type { EnvKeyMap } from '../types'

export type BackendMode =
  | 'cloud'
  | 'station'
  | 'local'
  | 'openai'
  | 'gemini'
  | 'anthropic'
  | 'ollama'
  | 'openrouter'
  | 'openai-compatible'

export interface BackendConfig {
  mode: BackendMode
  apiKey: string
  stationEndpoint: string
  model: string
  baseUrl: string
}

export interface ProviderPreset {
  mode: BackendMode
  provider: string
  label: string
  shortLabel: string
  group: 'moondream' | 'llm'
  defaultModel: string
  defaultBaseUrl: string
  requiresApiKey: boolean
  supportsBaseUrl: boolean
  supportsModel: boolean
  apiKeyPlaceholder?: string
  modelPlaceholder?: string
  description: string
}

export const DEFAULT_STATION_ENDPOINT = 'http://localhost:2020/v1'

export const PROVIDER_PRESETS: Record<BackendMode, ProviderPreset> = {
  cloud: {
    mode: 'cloud',
    provider: 'moondream',
    label: 'Moondream Cloud',
    shortLabel: 'Moondream Cloud',
    group: 'moondream',
    defaultModel: '',
    defaultBaseUrl: '',
    requiresApiKey: true,
    supportsBaseUrl: false,
    supportsModel: false,
    apiKeyPlaceholder: 'Enter your Moondream API key',
    description: 'Hosted Moondream Vision API at moondream.ai.',
  },
  station: {
    mode: 'station',
    provider: 'moondream',
    label: 'Moondream Station',
    shortLabel: 'Station',
    group: 'moondream',
    defaultModel: '',
    defaultBaseUrl: DEFAULT_STATION_ENDPOINT,
    requiresApiKey: false,
    supportsBaseUrl: false,
    supportsModel: false,
    description: 'Native on-device inference via Moondream Station.',
  },
  local: {
    mode: 'local',
    provider: 'moondream',
    label: 'Moondream Local (HF)',
    shortLabel: 'Local HF',
    group: 'moondream',
    defaultModel: 'vikhyatk/moondream2',
    defaultBaseUrl: '',
    requiresApiKey: false,
    supportsBaseUrl: false,
    supportsModel: false,
    description: 'Fully offline Hugging Face weights (CUDA / MPS / CPU).',
  },
  openai: {
    mode: 'openai',
    provider: 'openai',
    label: 'OpenAI',
    shortLabel: 'OpenAI',
    group: 'llm',
    defaultModel: '',
    defaultBaseUrl: 'https://api.openai.com/v1',
    requiresApiKey: true,
    supportsBaseUrl: true,
    supportsModel: true,
    apiKeyPlaceholder: 'sk-...',
    modelPlaceholder: 'Enter OpenAI model id',
    description: 'OpenAI vision API (single-pass multi-class detection).',
  },
  gemini: {
    mode: 'gemini',
    provider: 'gemini',
    label: 'Google Gemini',
    shortLabel: 'Gemini',
    group: 'llm',
    defaultModel: '',
    defaultBaseUrl: 'https://generativelanguage.googleapis.com/v1beta',
    requiresApiKey: true,
    supportsBaseUrl: true,
    supportsModel: true,
    apiKeyPlaceholder: 'AIza...',
    modelPlaceholder: 'Enter Gemini model id',
    description: 'Google Gemini API with structured bounding boxes.',
  },
  anthropic: {
    mode: 'anthropic',
    provider: 'anthropic',
    label: 'Anthropic Claude',
    shortLabel: 'Claude',
    group: 'llm',
    defaultModel: '',
    defaultBaseUrl: 'https://api.anthropic.com/v1',
    requiresApiKey: true,
    supportsBaseUrl: true,
    supportsModel: true,
    apiKeyPlaceholder: 'sk-ant-...',
    modelPlaceholder: 'Enter Anthropic model id',
    description: 'Anthropic Messages API with vision support.',
  },
  ollama: {
    mode: 'ollama',
    provider: 'ollama',
    label: 'Ollama (Local VLM)',
    shortLabel: 'Ollama',
    group: 'llm',
    defaultModel: '',
    defaultBaseUrl: 'http://localhost:11434/v1',
    requiresApiKey: false,
    supportsBaseUrl: true,
    supportsModel: true,
    modelPlaceholder: 'Enter Ollama model id',
    description: 'Local Ollama OpenAI-compatible vision endpoint.',
  },
  openrouter: {
    mode: 'openrouter',
    provider: 'openrouter',
    label: 'OpenRouter',
    shortLabel: 'OpenRouter',
    group: 'llm',
    defaultModel: '',
    defaultBaseUrl: 'https://openrouter.ai/api/v1',
    requiresApiKey: true,
    supportsBaseUrl: true,
    supportsModel: true,
    apiKeyPlaceholder: 'sk-or-...',
    modelPlaceholder: 'Enter OpenRouter model id',
    description: 'Unified OpenRouter API across vision models.',
  },
  'openai-compatible': {
    mode: 'openai-compatible',
    provider: 'openai-compatible',
    label: 'OpenAI-Compatible',
    shortLabel: 'OpenAI-Compat',
    group: 'llm',
    defaultModel: '',
    defaultBaseUrl: 'http://localhost:8000/v1',
    requiresApiKey: false,
    supportsBaseUrl: true,
    supportsModel: true,
    apiKeyPlaceholder: 'Optional API key',
    modelPlaceholder: 'Enter served model id',
    description: 'vLLM, LM Studio, Groq, Together, or any custom endpoint.',
  },
}

const VALID_MODES = Object.keys(PROVIDER_PRESETS) as BackendMode[]
const PROVIDER_STORE_KEY = 'moonlabel_provider_store'

type StoredPerProvider = Partial<Record<BackendMode, { apiKey?: string; model?: string; baseUrl?: string }>>

function readProviderStore(): StoredPerProvider {
  try {
    const raw = localStorage.getItem(PROVIDER_STORE_KEY)
    if (!raw) return {}
    const parsed = JSON.parse(raw)
    return typeof parsed === 'object' && parsed !== null ? parsed : {}
  } catch {
    return {}
  }
}

export function loadBackendConfig(modeOverride?: BackendMode): BackendConfig {
  const savedMode = (localStorage.getItem('moondream_mode') || 'cloud') as BackendMode
  const mode: BackendMode =
    modeOverride && VALID_MODES.includes(modeOverride)
      ? modeOverride
      : VALID_MODES.includes(savedMode)
        ? savedMode
        : 'cloud'

  const preset = PROVIDER_PRESETS[mode]
  const store = readProviderStore()
  const entry = store[mode] || {}

  const stationEndpoint = localStorage.getItem('moondream_station_endpoint') || DEFAULT_STATION_ENDPOINT
  const apiKey =
    mode === 'cloud'
      ? entry.apiKey ?? localStorage.getItem('moondream_api_key') ?? ''
      : entry.apiKey ?? ''
  const model = entry.model ?? preset.defaultModel
  const baseUrl = entry.baseUrl ?? preset.defaultBaseUrl

  return { mode, apiKey, stationEndpoint, model, baseUrl }
}

export function saveBackendConfig(config: BackendConfig): void {
  localStorage.setItem('moondream_mode', config.mode)

  if (config.mode === 'cloud') {
    const trimmedKey = config.apiKey.trim()
    if (trimmedKey) {
      localStorage.setItem('moondream_api_key', trimmedKey)
    } else {
      localStorage.removeItem('moondream_api_key')
    }
  } else if (config.mode === 'station') {
    const trimmedEndpoint = config.stationEndpoint.trim()
    if (trimmedEndpoint && trimmedEndpoint !== DEFAULT_STATION_ENDPOINT) {
      localStorage.setItem('moondream_station_endpoint', trimmedEndpoint)
    } else {
      localStorage.removeItem('moondream_station_endpoint')
    }
  }

  const store = readProviderStore()
  store[config.mode] = {
    apiKey: config.apiKey.trim(),
    model: config.model.trim(),
    baseUrl: config.baseUrl.trim(),
  }
  localStorage.setItem(PROVIDER_STORE_KEY, JSON.stringify(store))
}

export function clearProviderApiKey(mode: BackendMode): void {
  if (mode === 'cloud') {
    localStorage.removeItem('moondream_api_key')
  }
  const store = readProviderStore()
  if (store[mode]) {
    store[mode] = { ...store[mode], apiKey: '' }
    localStorage.setItem(PROVIDER_STORE_KEY, JSON.stringify(store))
  }
}

export function hasEnvApiKey(mode: BackendMode, envKeys?: EnvKeyMap): boolean {
  if (!envKeys) return false
  const preset = PROVIDER_PRESETS[mode]
  return Boolean(envKeys[preset.provider])
}

export function isBackendConfigValid(config: BackendConfig, envKeys?: EnvKeyMap): boolean {
  const preset = PROVIDER_PRESETS[config.mode]
  if (config.mode === 'station') {
    return Boolean(config.stationEndpoint.trim())
  }
  const envAvailable = hasEnvApiKey(config.mode, envKeys)
  if (preset.requiresApiKey && !config.apiKey.trim() && !envAvailable) {
    return false
  }
  if (config.mode === 'openai-compatible') {
    return Boolean(config.baseUrl.trim() && config.model.trim())
  }
  if (preset.supportsModel && !config.model.trim()) {
    return false
  }
  return true
}

export function isModeConfigured(mode: BackendMode, envKeys?: EnvKeyMap): boolean {
  return isBackendConfigValid(loadBackendConfig(mode), envKeys)
}

export function isMultimodalLLMMode(mode: BackendMode): boolean {
  return PROVIDER_PRESETS[mode].group === 'llm'
}

export function appendBackendFormData(form: FormData, config: BackendConfig): void {
  const preset = PROVIDER_PRESETS[config.mode]
  form.append('provider', preset.provider)
  form.append('mode', config.mode)

  if (config.mode === 'cloud') {
    if (config.apiKey.trim()) form.append('api_key', config.apiKey.trim())
  } else if (config.mode === 'station') {
    if (config.stationEndpoint.trim()) form.append('station_endpoint', config.stationEndpoint.trim())
  } else if (config.mode === 'local') {
    // No key/endpoint needed for local Moondream HF
  } else {
    if (config.apiKey.trim()) form.append('api_key', config.apiKey.trim())
    if (config.model.trim()) form.append('model', config.model.trim())
    if (config.baseUrl.trim()) form.append('base_url', config.baseUrl.trim())
  }
}
