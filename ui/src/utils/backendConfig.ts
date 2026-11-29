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
  group: 'moondream' | 'llm'
  defaultModel: string
  defaultBaseUrl: string
  requiresApiKey: boolean
  supportsBaseUrl: boolean
  supportsModel: boolean
  apiKeyPlaceholder?: string
  modelPlaceholder?: string
  suggestedModels?: string[]
}

export const PROVIDER_PRESETS: Record<BackendMode, ProviderPreset> = {
  cloud: {
    mode: 'cloud',
    provider: 'moondream',
    label: 'Moondream Cloud',
    group: 'moondream',
    defaultModel: '',
    defaultBaseUrl: '',
    requiresApiKey: true,
    supportsBaseUrl: false,
    supportsModel: false,
    apiKeyPlaceholder: 'Enter your Moondream API key',
  },
  station: {
    mode: 'station',
    provider: 'moondream',
    label: 'Moondream Station',
    group: 'moondream',
    defaultModel: '',
    defaultBaseUrl: 'http://localhost:2020/v1',
    requiresApiKey: false,
    supportsBaseUrl: false,
    supportsModel: false,
  },
  local: {
    mode: 'local',
    provider: 'moondream',
    label: 'Moondream Local (HF)',
    group: 'moondream',
    defaultModel: 'vikhyatk/moondream2',
    defaultBaseUrl: '',
    requiresApiKey: false,
    supportsBaseUrl: false,
    supportsModel: false,
  },
  openai: {
    mode: 'openai',
    provider: 'openai',
    label: 'OpenAI',
    group: 'llm',
    defaultModel: 'gpt-4o-mini',
    defaultBaseUrl: 'https://api.openai.com/v1',
    requiresApiKey: true,
    supportsBaseUrl: true,
    supportsModel: true,
    apiKeyPlaceholder: 'sk-...',
    modelPlaceholder: 'gpt-4o-mini',
    suggestedModels: ['gpt-4o-mini', 'gpt-4o', 'gpt-4.1-mini', 'gpt-4.1'],
  },
  gemini: {
    mode: 'gemini',
    provider: 'gemini',
    label: 'Google Gemini',
    group: 'llm',
    defaultModel: 'gemini-2.5-flash',
    defaultBaseUrl: 'https://generativelanguage.googleapis.com/v1beta',
    requiresApiKey: true,
    supportsBaseUrl: true,
    supportsModel: true,
    apiKeyPlaceholder: 'AIza...',
    modelPlaceholder: 'gemini-2.5-flash',
    suggestedModels: ['gemini-2.5-flash', 'gemini-2.5-pro', 'gemini-2.0-flash'],
  },
  anthropic: {
    mode: 'anthropic',
    provider: 'anthropic',
    label: 'Anthropic Claude',
    group: 'llm',
    defaultModel: 'claude-sonnet-4-20250514',
    defaultBaseUrl: 'https://api.anthropic.com/v1',
    requiresApiKey: true,
    supportsBaseUrl: true,
    supportsModel: true,
    apiKeyPlaceholder: 'sk-ant-...',
    modelPlaceholder: 'claude-sonnet-4-20250514',
    suggestedModels: ['claude-sonnet-4-20250514', 'claude-3-5-haiku-latest'],
  },
  ollama: {
    mode: 'ollama',
    provider: 'ollama',
    label: 'Ollama (Local VLM)',
    group: 'llm',
    defaultModel: 'qwen2.5vl',
    defaultBaseUrl: 'http://localhost:11434/v1',
    requiresApiKey: false,
    supportsBaseUrl: true,
    supportsModel: true,
    modelPlaceholder: 'qwen2.5vl',
    suggestedModels: ['qwen2.5vl', 'llama3.2-vision', 'gemma3', 'llava'],
  },
  openrouter: {
    mode: 'openrouter',
    provider: 'openrouter',
    label: 'OpenRouter',
    group: 'llm',
    defaultModel: 'google/gemini-2.5-flash',
    defaultBaseUrl: 'https://openrouter.ai/api/v1',
    requiresApiKey: true,
    supportsBaseUrl: true,
    supportsModel: true,
    apiKeyPlaceholder: 'sk-or-...',
    modelPlaceholder: 'google/gemini-2.5-flash',
    suggestedModels: ['google/gemini-2.5-flash', 'openai/gpt-4o-mini', 'qwen/qwen2.5-vl-72b-instruct'],
  },
  'openai-compatible': {
    mode: 'openai-compatible',
    provider: 'openai-compatible',
    label: 'OpenAI-Compatible',
    group: 'llm',
    defaultModel: '',
    defaultBaseUrl: 'http://localhost:8000/v1',
    requiresApiKey: false,
    supportsBaseUrl: true,
    supportsModel: true,
    apiKeyPlaceholder: 'Optional API key',
    modelPlaceholder: 'Qwen/Qwen2.5-VL-7B-Instruct',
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
  const mode: BackendMode = modeOverride && VALID_MODES.includes(modeOverride)
    ? modeOverride
    : VALID_MODES.includes(savedMode)
      ? savedMode
      : 'cloud'

  const preset = PROVIDER_PRESETS[mode]
  const store = readProviderStore()
  const entry = store[mode] || {}

  const stationEndpoint = localStorage.getItem('moondream_station_endpoint') || 'http://localhost:2020/v1'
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
    localStorage.setItem('moondream_api_key', config.apiKey.trim())
  } else if (config.mode === 'station') {
    localStorage.setItem('moondream_station_endpoint', config.stationEndpoint.trim())
  }

  const store = readProviderStore()
  store[config.mode] = {
    apiKey: config.apiKey.trim(),
    model: config.model.trim(),
    baseUrl: config.baseUrl.trim(),
  }
  localStorage.setItem(PROVIDER_STORE_KEY, JSON.stringify(store))
}

export function isBackendConfigValid(config: BackendConfig): boolean {
  const preset = PROVIDER_PRESETS[config.mode]
  if (config.mode === 'station') {
    return Boolean(config.stationEndpoint.trim())
  }
  if (preset.requiresApiKey && !config.apiKey.trim()) {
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

export function isMultimodalLLMMode(mode: BackendMode): boolean {
  return PROVIDER_PRESETS[mode].group === 'llm'
}

export function appendBackendFormData(form: FormData, config: BackendConfig): void {
  const preset = PROVIDER_PRESETS[config.mode]
  form.append('provider', preset.provider)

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
