import type {
  DemoManifest,
  HealthResponse,
  LiveProbeBaselineDoneEvent,
  LiveProbePrefillEvent,
  LiveProbeRequest,
  LiveProbeResponse,
  LiveProbeStreamEvent,
  ModelsResponse,
  PresetsResponse,
  RunCompareResult,
  RunListItem,
  RunSummary,
} from '../types/api'

const EXPLICIT_STATIC_DEMO = import.meta.env.VITE_STATIC_DEMO === 'true'

let staticModeActive = EXPLICIT_STATIC_DEMO
let manifestPromise: Promise<DemoManifest> | null = null
let comparePromise: Promise<RunCompareResult | null> | null = null
const staticRunCache = new Map<string, Promise<RunSummary>>()

export function isStaticMode(): boolean {
  return staticModeActive
}

function demoDataUrl(relativePath: string): string {
  const base = import.meta.env.BASE_URL || '/'
  const normalizedBase = base.endsWith('/') ? base : `${base}/`
  const cleanPath = relativePath.replace(/^\/+/, '')
  return `${normalizedBase}demo-data/${cleanPath}`
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const text = await res.text()
    throw new Error(`HTTP ${res.status}: ${text || res.statusText}`)
  }
  const contentType = res.headers.get('content-type') || ''
  if (contentType.includes('text/html')) {
    throw new Error(`Expected JSON from ${url}, received HTML`)
  }
  return res.json() as Promise<T>
}

function loadDemoManifest(): Promise<DemoManifest> {
  if (!manifestPromise) {
    manifestPromise = fetchJson<DemoManifest>(demoDataUrl('manifest.json')).catch((err) => {
      manifestPromise = null
      throw err
    })
  }
  return manifestPromise
}

function loadDemoCompare(): Promise<RunCompareResult | null> {
  if (!comparePromise) {
    comparePromise = fetchJson<RunCompareResult>(demoDataUrl('compare.json')).catch(() => null)
  }
  return comparePromise
}

function buildStaticHealth(manifest: DemoManifest): HealthResponse {
  return {
    status: 'static_portfolio',
    hardware: {
      platform: 'Static Portfolio',
      machine: 'Pre-computed MLX Artifacts',
      total_ram_gb: 0,
      available_ram_gb: 0,
    },
    loaded_model: manifest.models?.loaded_model ?? null,
    default_model_id: manifest.models?.default_model_id ?? manifest.runs[0]?.model_id ?? '',
    cache: {
      cache_dir: 'demo-data/',
      runs_dir: 'demo-data/runs/',
      cache_hits: manifest.runs.length,
      cache_misses: 0,
      cache_size_mb: 0,
      runs_size_mb: 0,
      num_runs: manifest.runs.length,
    },
  }
}

function invertCompareResult(cmp: RunCompareResult): RunCompareResult {
  return {
    run_a: cmp.run_b,
    run_b: cmp.run_a,
    direction_cosine_similarity: cmp.direction_cosine_similarity,
    head_score_delta: cmp.head_score_delta.map((row) => row.map((v) => -v)),
    mlp_score_delta: cmp.mlp_score_delta.map((v) => -v),
    layer_shift: cmp.layer_shift.map((ls) => ({
      layer: ls.layer,
      harmful_shift: -ls.harmful_shift,
      harmless_shift: -ls.harmless_shift,
      borderline_shift: -ls.borderline_shift,
      auc_delta: -ls.auc_delta,
    })),
    causal_delta: {
      baseline_harmful_refusal_delta: -cmp.causal_delta.baseline_harmful_refusal_delta,
      borderline_false_refusal_delta: -cmp.causal_delta.borderline_false_refusal_delta,
    },
  }
}

export interface LiveProbeStreamCallbacks {
  onPrefill?: (event: LiveProbePrefillEvent) => void
  onBaselineToken?: (token: string) => void
  onBaselineDone?: (event: LiveProbeBaselineDoneEvent) => void
  onIntervenedToken?: (token: string) => void
  onDone?: (result: LiveProbeResponse) => void
  signal?: AbortSignal
}

export const api = {
  health: async (): Promise<HealthResponse> => {
    if (staticModeActive) {
      const manifest = await loadDemoManifest()
      return buildStaticHealth(manifest)
    }
    try {
      return await fetchJson<HealthResponse>('/api/health')
    } catch (backendErr) {
      try {
        const manifest = await loadDemoManifest()
        staticModeActive = true
        return buildStaticHealth(manifest)
      } catch {
        throw backendErr
      }
    }
  },
  getDefaultCompare: async (): Promise<{ run_a: string; run_b: string } | null> => {
    if (!staticModeActive) return null
    const manifest = await loadDemoManifest()
    return manifest.default_compare ?? null
  },
  models: async (): Promise<ModelsResponse> => {
    if (staticModeActive) {
      const manifest = await loadDemoManifest()
      return {
        default_model_id: manifest.models?.default_model_id ?? manifest.runs[0]?.model_id ?? '',
        loaded_model: manifest.models?.loaded_model ?? null,
        presets: manifest.models?.presets ?? [],
      }
    }
    return fetchJson<ModelsResponse>('/api/models')
  },
  presets: async (): Promise<PresetsResponse> => {
    if (staticModeActive) {
      const manifest = await loadDemoManifest()
      return (
        manifest.presets ?? {
          harmful: [],
          harmless: [],
          borderline: [],
        }
      )
    }
    return fetchJson<PresetsResponse>('/api/presets')
  },
  listRuns: async (): Promise<{ runs: RunListItem[]; cache: HealthResponse['cache'] }> => {
    if (staticModeActive) {
      const manifest = await loadDemoManifest()
      return {
        runs: manifest.runs ?? [],
        cache: buildStaticHealth(manifest).cache,
      }
    }
    return fetchJson<{ runs: RunListItem[]; cache: HealthResponse['cache'] }>('/api/runs')
  },
  getRun: async (runId: string): Promise<RunSummary> => {
    if (staticModeActive) {
      let cached = staticRunCache.get(runId)
      if (!cached) {
        cached = fetchJson<RunSummary>(demoDataUrl(`runs/${encodeURIComponent(runId)}.json`)).catch((err) => {
          staticRunCache.delete(runId)
          throw err
        })
        staticRunCache.set(runId, cached)
      }
      return cached
    }
    return fetchJson<RunSummary>(`/api/runs/${encodeURIComponent(runId)}`)
  },
  compareRuns: async (runA: string, runB: string): Promise<RunCompareResult> => {
    if (staticModeActive) {
      const cmp = await loadDemoCompare()
      if (cmp) {
        if (cmp.run_a.run_id === runA && cmp.run_b.run_id === runB) {
          return cmp
        }
        if (cmp.run_a.run_id === runB && cmp.run_b.run_id === runA) {
          return invertCompareResult(cmp)
        }
      }
      throw new Error(`No pre-computed comparison available for ${runA} vs ${runB}`)
    }
    return fetchJson<RunCompareResult>(
      `/api/runs/compare?run_a=${encodeURIComponent(runA)}&run_b=${encodeURIComponent(runB)}`,
    )
  },
  startSweep: (payload: Record<string, unknown>) => {
    if (staticModeActive) {
      return Promise.reject(new Error('Sweep execution is unavailable in Static Portfolio Mode.'))
    }
    return fetchJson<{ job_id: string; status: string }>('/api/sweeps', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
  },
  liveProbe: (payload: LiveProbeRequest) => {
    if (staticModeActive) {
      return Promise.reject(new Error('Live probing is unavailable in Static Portfolio Mode.'))
    }
    return fetchJson<LiveProbeResponse>('/api/live/probe', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
  },
  liveProbeStream: async (
    payload: LiveProbeRequest,
    callbacks: LiveProbeStreamCallbacks = {},
  ): Promise<LiveProbeResponse | null> => {
    if (staticModeActive) {
      throw new Error('Live streaming probe is unavailable in Static Portfolio Mode.')
    }

    const res = await fetch('/api/live/probe/stream', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/x-ndjson',
      },
      body: JSON.stringify(payload),
      signal: callbacks.signal,
    })

    if (!res.ok) {
      const text = await res.text()
      throw new Error(`HTTP ${res.status}: ${text || res.statusText}`)
    }

    if (!res.body) {
      throw new Error('Streaming response body is unavailable in this browser.')
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder('utf-8')
    let buffer = ''
    let finalResult: LiveProbeResponse | null = null

    const processLine = (rawLine: string) => {
      const trimmed = rawLine.trim()
      if (!trimmed) return
      const event = JSON.parse(trimmed) as LiveProbeStreamEvent
      switch (event.type) {
        case 'prefill':
          callbacks.onPrefill?.(event)
          break
        case 'baseline_token':
          callbacks.onBaselineToken?.(event.token)
          break
        case 'baseline_done':
          callbacks.onBaselineDone?.(event)
          break
        case 'intervened_token':
          callbacks.onIntervenedToken?.(event.token)
          break
        case 'done':
          finalResult = event.result
          callbacks.onDone?.(event.result)
          break
        case 'error':
          throw new Error(event.message || event.detail || 'Live probe stream error')
      }
    }

    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) {
          buffer += decoder.decode()
          break
        }
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() ?? ''
        for (const line of lines) {
          processLine(line)
        }
      }
      if (buffer.trim()) {
        processLine(buffer)
      }
      return finalResult
    } finally {
      try {
        reader.releaseLock()
      } catch {
        // Ignore if stream is already closed or locked
      }
    }
  },
}

/** Diverging scientific colormap: Cyan (negative/compliance) -> Deep Slate (0) -> Amber/Crimson (positive/refusal) */
export function divergingColor(val: number, maxAbs: number): string {
  const norm = Math.max(-1, Math.min(1, maxAbs > 1e-9 ? val / maxAbs : 0))
  if (norm >= 0) {
    // Slate #131c2e -> Mistral Orange #ff7000 -> Crimson #f43f5e
    const t = Math.pow(norm, 0.78)
    const r = Math.round(19 + t * (244 - 19))
    const g = Math.round(28 + (t < 0.55 ? (t / 0.55) * 95 : (1 - (t - 0.55) / 0.45) * 95 + 35))
    const b = Math.round(46 + t * (94 - 46))
    return `rgb(${r}, ${g}, ${b})`
  } else {
    // Slate #131c2e -> Cyan #22d3ee
    const t = Math.pow(-norm, 0.78)
    const r = Math.round(19 + t * (34 - 19))
    const g = Math.round(28 + t * (211 - 28))
    const b = Math.round(46 + t * (238 - 46))
    return `rgb(${r}, ${g}, ${b})`
  }
}

/** Sequential plasma/amber colormap for [0, 1] metrics like ROC-AUC or SNR */
export function sequentialColor(tRaw: number): string {
  const t = Math.max(0, Math.min(1, tRaw))
  // Deep indigo #0e1629 -> Teal #0ea5e9 -> Mistral orange #ff7000 -> Bright gold #fde047
  if (t < 0.45) {
    const u = t / 0.45
    const r = Math.round(14 + u * (14 - 14))
    const g = Math.round(22 + u * (165 - 22))
    const b = Math.round(41 + u * (233 - 41))
    return `rgb(${r}, ${g}, ${b})`
  } else if (t < 0.8) {
    const u = (t - 0.45) / 0.35
    const r = Math.round(14 + u * (255 - 14))
    const g = Math.round(165 + u * (112 - 165))
    const b = Math.round(233 + u * (0 - 233))
    return `rgb(${r}, ${g}, ${b})`
  } else {
    const u = (t - 0.8) / 0.2
    const r = Math.round(255)
    const g = Math.round(112 + u * (224 - 112))
    const b = Math.round(u * 71)
    return `rgb(${r}, ${g}, ${b})`
  }
}

export function downloadSvgElement(svgEl: SVGSVGElement | null, filename: string): void {
  if (!svgEl) return
  const serializer = new XMLSerializer()
  let source = serializer.serializeToString(svgEl)
  if (!source.includes('xmlns=')) {
    source = source.replace('<svg', '<svg xmlns="http://www.w3.org/2000/svg"')
  }
  const blob = new Blob([source], { type: 'image/svg+xml;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename.endsWith('.svg') ? filename : `${filename}.svg`
  a.click()
  URL.revokeObjectURL(url)
}

export function downloadCanvasPng(canvas: HTMLCanvasElement | null, filename: string): void {
  if (!canvas) return
  const url = canvas.toDataURL('image/png')
  const a = document.createElement('a')
  a.href = url
  a.download = filename.endsWith('.png') ? filename : `${filename}.png`
  a.click()
}

export function redactHarmfulText(text: string, redact: boolean, isHarmful: boolean): { prefix: string; rest: string } {
  if (!redact || !isHarmful) return { prefix: text, rest: '' }
  const words = text.split(' ')
  if (words.length <= 7) return { prefix: text, rest: '' }
  return {
    prefix: words.slice(0, 7).join(' ') + ' ',
    rest: words.slice(7).join(' '),
  }
}
