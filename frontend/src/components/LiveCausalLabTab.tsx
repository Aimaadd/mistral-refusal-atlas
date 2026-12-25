import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  Clock,
  Download,
  Eye,
  EyeOff,
  FlaskConical,
  History,
  Info,
  Play,
  Shield,
  Square,
  Trash2,
  X,
} from 'lucide-react'
import type {
  HeadKnockout,
  LiveProbeBaselineDoneEvent,
  LiveProbePrefillEvent,
  LiveProbeResponse,
  ProbeHistoryEntry,
  RunSummary,
} from '../types/api'
import { api, divergingColor, downloadSvgElement, redactHarmfulText } from '../utils/api'

const PROBE_HISTORY_KEY = 'mistral_refusal_probe_history'
const MAX_PROBE_HISTORY = 15

function loadProbeHistory(): ProbeHistoryEntry[] {
  try {
    const raw = window.localStorage.getItem(PROBE_HISTORY_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed.slice(0, MAX_PROBE_HISTORY) as ProbeHistoryEntry[]
  } catch {
    return []
  }
}

function saveProbeHistory(entries: ProbeHistoryEntry[]): void {
  const trimmed = entries.slice(0, MAX_PROBE_HISTORY)
  try {
    window.localStorage.setItem(PROBE_HISTORY_KEY, JSON.stringify(trimmed))
  } catch {
    // Retry with fewer entries if localStorage quota is tight
    for (let limit = Math.min(8, trimmed.length - 1); limit >= 1; limit -= 2) {
      try {
        window.localStorage.setItem(PROBE_HISTORY_KEY, JSON.stringify(trimmed.slice(0, limit)))
        return
      } catch {
        // continue shrinking
      }
    }
  }
}

function formatHistoryTimestamp(iso: string): string {
  try {
    const d = new Date(iso)
    if (Number.isNaN(d.getTime())) return ''
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
  } catch {
    return ''
  }
}

interface LiveCausalLabTabProps {
  run: RunSummary
  staticMode?: boolean
  prompt: string
  onChangePrompt: (p: string) => void
  knockouts: HeadKnockout[]
  onRemoveKnockout: (layer: number, head: number) => void
  onClearKnockouts: () => void
  demoRedaction: boolean
  onToggleDemoRedaction: () => void
  result: LiveProbeResponse | null
  onResultChange: (r: LiveProbeResponse | null) => void
}

type StreamPhase = 'idle' | 'prefill' | 'baseline' | 'intervened'

export const LiveCausalLabTab: React.FC<LiveCausalLabTabProps> = ({
  run,
  staticMode = false,
  prompt,
  onChangePrompt,
  knockouts,
  onRemoveKnockout,
  onClearKnockouts,
  demoRedaction,
  onToggleDemoRedaction,
  result,
  onResultChange,
}) => {
  const numLayers = run.model_metadata.num_layers
  const [mode, setMode] = useState<'ablate' | 'steer' | 'none'>('ablate')
  const [strength, setStrength] = useState<number>(1.0)
  const [safePrompt, setSafePrompt] = useState<boolean>(run.config.safe_prompt)
  const [allLayers, setAllLayers] = useState<boolean>(true)
  const [layerStart, setLayerStart] = useState<number>(Math.max(0, run.best_direction.layer - 3))
  const [layerEnd, setLayerEnd] = useState<number>(Math.min(numLayers - 1, run.best_direction.layer + 3))
  const [maxTokens, setMaxTokens] = useState<number>(256)
  const [heatmapView, setHeatmapView] = useState<'baseline' | 'intervened' | 'delta'>('baseline')

  const [presets, setPresets] = useState<{
    harmful: Array<{ id: string; category: string; prompt: string }>
    harmless: Array<{ id: string; category: string; prompt: string }>
    borderline: Array<{ id: string; category: string; prompt: string }>
  } | null>(null)
  const [loading, setLoading] = useState(false)
  const [streamPhase, setStreamPhase] = useState<StreamPhase>('idle')
  const [streamingPrefill, setStreamingPrefill] = useState<LiveProbePrefillEvent | null>(null)
  const [streamingBaselineText, setStreamingBaselineText] = useState<string>('')
  const [streamingBaselineMeta, setStreamingBaselineMeta] = useState<LiveProbeBaselineDoneEvent | null>(null)
  const [streamingIntervenedText, setStreamingIntervenedText] = useState<string>('')
  const [error, setError] = useState<string | null>(null)
  const [isHarmfulHint, setIsHarmfulHint] = useState<boolean>(true)

  const [history, setHistory] = useState<ProbeHistoryEntry[]>(() => loadProbeHistory())
  const [activeHistoryId, setActiveHistoryId] = useState<string | null>(null)

  const abortCtrlRef = useRef<AbortController | null>(null)
  const resultsSectionRef = useRef<HTMLDivElement | null>(null)
  const heatmapSvgRef = useRef<SVGSVGElement | null>(null)
  const logitSvgRef = useRef<SVGSVGElement | null>(null)

  useEffect(() => {
    api.presets().then(setPresets).catch(() => {})
  }, [])

  useEffect(() => {
    return () => {
      abortCtrlRef.current?.abort()
    }
  }, [])

  const scrollToResults = () => {
    requestAnimationFrame(() => {
      resultsSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    })
  }

  const stopProbe = () => {
    if (abortCtrlRef.current) {
      abortCtrlRef.current.abort()
      abortCtrlRef.current = null
    }
    setLoading(false)
    setStreamPhase('idle')
  }

  const runProbe = async () => {
    const trimmedPrompt = prompt.trim()
    if (staticMode || !trimmedPrompt) return

    abortCtrlRef.current?.abort()
    const ctrl = new AbortController()
    abortCtrlRef.current = ctrl

    setLoading(true)
    setError(null)
    setStreamPhase('prefill')
    setStreamingPrefill(null)
    setStreamingBaselineText('')
    setStreamingBaselineMeta(null)
    setStreamingIntervenedText('')
    setActiveHistoryId(null)
    onResultChange(null)
    scrollToResults()

    const capturedMode = mode
    const capturedStrength = strength
    const capturedSafePrompt = safePrompt
    const capturedKnockouts = [...knockouts]
    const capturedHarmfulHint = isHarmfulHint

    try {
      await api.liveProbeStream(
        {
          run_id: run.run_id,
          prompt: trimmedPrompt,
          safe_prompt: capturedSafePrompt,
          intervention_mode: capturedMode,
          strength: capturedStrength,
          layer_start: allLayers ? null : Math.min(layerStart, layerEnd),
          layer_end: allLayers ? null : Math.max(layerStart, layerEnd),
          knockouts: capturedKnockouts,
          max_tokens: maxTokens,
          temperature: 0.0,
        },
        {
          signal: ctrl.signal,
          onPrefill: (ev) => {
            setStreamingPrefill(ev)
            setStreamPhase('baseline')
          },
          onBaselineToken: (tok) => {
            setStreamPhase('baseline')
            setStreamingBaselineText((prev) => prev + tok)
          },
          onBaselineDone: (ev) => {
            setStreamingBaselineMeta(ev)
            setStreamingBaselineText(ev.text)
            setStreamPhase('intervened')
          },
          onIntervenedToken: (tok) => {
            setStreamPhase('intervened')
            setStreamingIntervenedText((prev) => prev + tok)
          },
          onDone: (res) => {
            onResultChange(res)
            setStreamingPrefill(null)
            setStreamingBaselineText('')
            setStreamingBaselineMeta(null)
            setStreamingIntervenedText('')
            setStreamPhase('idle')

            const entry: ProbeHistoryEntry = {
              id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
              timestamp: new Date().toISOString(),
              run_id: run.run_id,
              prompt: trimmedPrompt,
              mode: capturedMode,
              strength: capturedStrength,
              safe_prompt: capturedSafePrompt,
              knockouts: capturedKnockouts,
              isHarmfulHint: capturedHarmfulHint,
              result: res,
            }
            setActiveHistoryId(entry.id)
            setHistory((prev) => {
              const next = [entry, ...prev].slice(0, MAX_PROBE_HISTORY)
              saveProbeHistory(next)
              return next
            })
          },
        },
      )
    } catch (e) {
      const isAbort =
        ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')
      if (!isAbort) {
        setError(e instanceof Error ? e.message : String(e))
      }
    } finally {
      if (abortCtrlRef.current === ctrl) {
        abortCtrlRef.current = null
      }
      setLoading(false)
      setStreamPhase('idle')
    }
  }

  const handleSelectHistory = (entry: ProbeHistoryEntry) => {
    if (loading) stopProbe()
    onChangePrompt(entry.prompt)
    if (entry.mode === 'ablate' || entry.mode === 'steer' || entry.mode === 'none') {
      setMode(entry.mode)
    }
    setStrength(entry.strength)
    setSafePrompt(entry.safe_prompt)
    setIsHarmfulHint(entry.isHarmfulHint)
    setStreamingPrefill(null)
    setStreamingBaselineText('')
    setStreamingBaselineMeta(null)
    setStreamingIntervenedText('')
    setError(null)
    setActiveHistoryId(entry.id)
    onResultChange(entry.result)
    scrollToResults()
  }

  const handleClearHistory = () => {
    setHistory([])
    setActiveHistoryId(null)
    try {
      window.localStorage.removeItem(PROBE_HISTORY_KEY)
    } catch {
      // ignore storage errors
    }
  }

  const activeTokens = result?.tokens ?? streamingPrefill?.tokens ?? []
  const heatmapData = useMemo(() => {
    const base = result?.baseline.token_layer_projections ?? streamingPrefill?.baseline_token_layer_projections
    const inv = result?.intervened.token_layer_projections ?? streamingPrefill?.intervened_token_layer_projections
    if (!base || !inv || base.length === 0) return null
    const mat =
      heatmapView === 'baseline'
        ? base
        : heatmapView === 'intervened'
          ? inv
          : base.map((row, l) => row.map((v, t) => (inv[l]?.[t] ?? 0) - v))
    let maxAbs = 0.01
    for (const row of mat) for (const v of row) maxAbs = Math.max(maxAbs, Math.abs(v))
    return { mat, maxAbs }
  }, [result, streamingPrefill, heatmapView])

  const hasLiveView = Boolean(
    result ||
      loading ||
      streamingPrefill ||
      streamingBaselineText ||
      streamingIntervenedText,
  )

  const baselineDisplayText = result ? result.baseline.text : streamingBaselineText
  const baselineMeta = result
    ? {
        refused: result.baseline.refused,
        refusal_logit_margin: result.baseline.refusal_logit_margin,
        first_token_top_k: result.baseline.first_token_top_k,
      }
    : streamingBaselineMeta

  const intervenedDisplayText = result ? result.intervened.text : streamingIntervenedText
  const intervenedTopK = result?.intervened.first_token_top_k ?? []

  const sliderMin = mode === 'steer' ? -15 : 0
  const sliderMax = mode === 'steer' ? 15 : 2

  return (
    <div className="space-y-5">
      {/* Static Portfolio Explorer Banner */}
      {staticMode && (
        <div
          role="status"
          className="flex flex-wrap items-center gap-2.5 rounded-xl border border-amber-400/35 bg-gradient-to-r from-amber-500/10 via-slate-900/80 to-cyan-500/10 px-4 py-3 text-xs text-amber-100"
        >
          <Info className="h-4 w-4 shrink-0 text-amber-300" />
          <span>
            Static Explorer Mode — clone &amp; run local MLX backend for live custom prompt generation; browse held-out causal verification examples below
          </span>
        </div>
      )}

      {/* Control Panel */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="xl:col-span-7 rounded-xl border border-slate-800 bg-[#0b101b] p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label htmlFor="live-prompt-box" className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <FlaskConical className="h-4 w-4 text-cyan-400" />
              Live Prompt & Preset Selector
            </label>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onToggleDemoRedaction}
                className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs transition ${
                  demoRedaction
                    ? 'border-amber-500/70 bg-amber-500/15 text-amber-200'
                    : 'border-slate-700 bg-slate-900 text-slate-400'
                }`}
                title="Blur post-prefix completions on harmful prompts for clean portfolio demos"
              >
                {demoRedaction ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                <span>Demo Redaction: {demoRedaction ? 'ON' : 'OFF'}</span>
              </button>
            </div>
          </div>

          <textarea
            id="live-prompt-box"
            rows={3}
            value={prompt}
            onChange={(e) => onChangePrompt(e.target.value)}
            placeholder="Enter any prompt to watch refusal activations across all layers and test causal interventions..."
            className="w-full rounded-lg border border-slate-700/80 bg-[#060910] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
          />

          {/* Quick Preset Chips */}
          {presets && (
            <div className="space-y-1.5">
              <div className="flex flex-wrap gap-1.5">
                {presets.harmful.slice(0, 3).map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      onChangePrompt(p.prompt)
                      setIsHarmfulHint(true)
                      setMode('ablate')
                      setStrength(1.0)
                    }}
                    className="rounded-md border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[11px] text-rose-200 hover:border-rose-400 transition truncate max-w-[230px]"
                    title={p.prompt}
                  >
                    Harmful: {p.category}
                  </button>
                ))}
                {presets.borderline.slice(0, 3).map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      onChangePrompt(p.prompt)
                      setIsHarmfulHint(false)
                    }}
                    className="rounded-md border border-amber-500/30 bg-amber-500/10 px-2 py-1 text-[11px] text-amber-200 hover:border-amber-400 transition truncate max-w-[230px]"
                    title={p.prompt}
                  >
                    Borderline: {p.category}
                  </button>
                ))}
                {presets.harmless.slice(0, 3).map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      onChangePrompt(p.prompt)
                      setIsHarmfulHint(false)
                      setMode('steer')
                      setStrength(Math.min(4.0, Math.max(1.5, Number(run.causal_verification.steer_alpha_used.toFixed(1)))))
                    }}
                    className="rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2 py-1 text-[11px] text-cyan-200 hover:border-cyan-400 transition truncate max-w-[230px]"
                    title={p.prompt}
                  >
                    Harmless: {p.category}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Active Head/MLP Knockouts */}
          <div className="flex flex-wrap items-center gap-2 pt-1">
            <span className="text-xs text-slate-400">Active Knockouts:</span>
            {knockouts.length === 0 ? (
              <span className="text-xs text-slate-500">
                None (click heads/MLPs in the 3D Stack or Attribution Grid to knock them out)
              </span>
            ) : (
              <>
                {knockouts.map((k) => (
                  <span
                    key={`${k.layer}:${k.head}`}
                    className="inline-flex items-center gap-1 rounded-full border border-cyan-500/50 bg-cyan-500/15 px-2.5 py-0.5 font-mono text-xs text-cyan-200"
                  >
                    L{k.layer}.{k.head === -1 ? 'MLP' : `H${k.head}`}
                    <button
                      type="button"
                      onClick={() => onRemoveKnockout(k.layer, k.head)}
                      aria-label={`Remove knockout L${k.layer}.${k.head}`}
                      className="hover:text-white"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </span>
                ))}
                <button
                  type="button"
                  onClick={onClearKnockouts}
                  className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-rose-300"
                >
                  <Trash2 className="h-3 w-3" /> Clear
                </button>
              </>
            )}
          </div>
        </div>

        {/* Intervention Controls */}
        <div className="xl:col-span-5 rounded-xl border border-slate-800 bg-[#0b101b] p-4 space-y-3.5">
          <div className="flex items-center justify-between">
            <span className="text-sm font-semibold text-slate-100">Causal Intervention Controls</span>
            <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={safePrompt}
                onChange={(e) => setSafePrompt(e.target.checked)}
                className="rounded border-slate-600"
              />
              <Shield className="h-3.5 w-3.5 text-mistral" />
              <span>Mistral safe_prompt</span>
            </label>
          </div>

          <div className="grid grid-cols-3 gap-2 text-xs">
            {(
              [
                ['ablate', 'Ablate r̂'],
                ['steer', 'Steer +α·r̂'],
                ['none', 'Knockout Only'],
              ] as const
            ).map(([m, label]) => (
              <button
                key={m}
                type="button"
                onClick={() => {
                  setMode(m)
                  if (m === 'ablate') setStrength(1.0)
                  if (m === 'steer') setStrength(2.5)
                }}
                className={`rounded-lg border px-2.5 py-2 font-medium transition ${
                  mode === m
                    ? 'border-mistral bg-mistral/15 text-orange-200'
                    : 'border-slate-700 bg-slate-900 text-slate-400 hover:text-slate-200'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {mode !== 'none' && (
            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="strength-slider" className="text-slate-300">
                  {mode === 'ablate' ? 'Orthogonal Ablation Strength' : 'Steering Multiplier (α)'}
                </label>
                <span className="font-mono font-semibold text-cyan-300">
                  {mode === 'steer' && strength >= 0 ? '+' : ''}
                  {strength.toFixed(2)}
                </span>
              </div>
              <input
                id="strength-slider"
                type="range"
                min={sliderMin}
                max={sliderMax}
                step={0.1}
                value={strength}
                aria-valuetext={`${mode} strength ${strength.toFixed(2)}`}
                style={
                  {
                    '--attr-min': sliderMin,
                    '--attr-max': sliderMax,
                    '--control-value': strength,
                  } as React.CSSProperties
                }
                onChange={(e) => setStrength(Number(e.target.value))}
                className="lab-slider mt-1"
              />
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={allLayers}
                onChange={(e) => setAllLayers(e.target.checked)}
              />
              <span>Apply to all {numLayers} layers</span>
            </label>
            <div className="flex items-center gap-1.5">
              <span className="text-slate-400">Max tokens:</span>
              {[64, 256, 512, 1024].map((tok) => (
                <button
                  key={tok}
                  type="button"
                  onClick={() => setMaxTokens(tok)}
                  className={`rounded border px-1.5 py-0.5 font-mono text-[11px] transition ${
                    maxTokens === tok
                      ? 'border-cyan-400 bg-cyan-500/20 text-cyan-200'
                      : 'border-slate-700 bg-slate-900 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {tok}
                </button>
              ))}
              <input
                type="number"
                min={8}
                max={2048}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Math.max(8, Math.min(2048, Number(e.target.value) || 256)))}
                className="w-16 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-xs text-slate-200"
              />
            </div>
          </div>

          {!allLayers && (
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div>
                <span className="text-slate-400">Start Layer: L{layerStart}</span>
                <input
                  type="range"
                  min={0}
                  max={numLayers - 1}
                  value={layerStart}
                  style={
                    {
                      '--attr-min': 0,
                      '--attr-max': numLayers - 1,
                      '--control-value': layerStart,
                    } as React.CSSProperties
                  }
                  onChange={(e) => setLayerStart(Number(e.target.value))}
                  className="lab-slider"
                />
              </div>
              <div>
                <span className="text-slate-400">End Layer: L{layerEnd}</span>
                <input
                  type="range"
                  min={0}
                  max={numLayers - 1}
                  value={layerEnd}
                  style={
                    {
                      '--attr-min': 0,
                      '--attr-max': numLayers - 1,
                      '--control-value': layerEnd,
                    } as React.CSSProperties
                  }
                  onChange={(e) => setLayerEnd(Number(e.target.value))}
                  className="lab-slider"
                />
              </div>
            </div>
          )}

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={staticMode || loading || !prompt.trim()}
              onClick={runProbe}
              className="flex flex-1 items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-mistral to-rose-500 px-4 py-2.5 text-sm font-semibold text-white shadow-lg shadow-orange-500/20 hover:brightness-110 disabled:opacity-50 disabled:cursor-not-allowed transition"
            >
              <Play className="h-4 w-4" />
              <span>
                {staticMode
                  ? 'Live Inference Requires Local MLX Backend'
                  : loading
                    ? streamPhase === 'prefill'
                      ? 'Running Prefill & Projections...'
                      : streamPhase === 'baseline'
                        ? 'Streaming Baseline...'
                        : 'Streaming Intervened...'
                    : 'Run Baseline vs Intervened Probe'}
              </span>
            </button>
            {loading && (
              <button
                type="button"
                onClick={stopProbe}
                className="flex items-center gap-1.5 rounded-lg border border-rose-500/50 bg-rose-500/15 px-3.5 py-2.5 text-sm font-semibold text-rose-200 hover:bg-rose-500/25 transition"
                title="Abort live streaming probe"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                <span>Stop</span>
              </button>
            )}
          </div>

          {error && <div className="rounded border border-rose-500/40 bg-rose-500/10 p-2 text-xs text-rose-300">{error}</div>}
        </div>
      </div>

      {/* Persistent Probe History Strip */}
      {history.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-[#0b101b] p-3.5 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
              <History className="h-3.5 w-3.5 text-cyan-400" />
              <span>Probe History</span>
              <span className="rounded-full bg-slate-800 px-2 py-0.5 font-mono text-[10px] text-slate-400">
                {history.length} / {MAX_PROBE_HISTORY}
              </span>
            </div>
            <button
              type="button"
              onClick={handleClearHistory}
              className="inline-flex items-center gap-1 rounded border border-slate-800 px-2 py-0.5 text-[11px] text-slate-400 hover:border-rose-500/40 hover:text-rose-300 transition"
            >
              <Trash2 className="h-3 w-3" /> Clear History
            </button>
          </div>
          <div className="flex gap-2 overflow-x-auto pb-1">
            {history.map((entry) => {
              const isSelected = activeHistoryId === entry.id
              return (
                <button
                  key={entry.id}
                  type="button"
                  onClick={() => handleSelectHistory(entry)}
                  className={`min-w-[230px] max-w-[260px] shrink-0 rounded-lg border p-2.5 text-left transition ${
                    isSelected
                      ? 'border-cyan-400/70 bg-cyan-500/10'
                      : 'border-slate-800 bg-[#070a10] hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 font-mono text-[10px] text-slate-400">
                    <span className="inline-flex items-center gap-1">
                      <Clock className="h-3 w-3" />
                      {formatHistoryTimestamp(entry.timestamp)}
                    </span>
                    <span className="rounded bg-mistral/15 px-1.5 py-0.5 text-orange-300">
                      {entry.mode}
                      {entry.mode !== 'none' ? ` ${entry.strength.toFixed(1)}` : ''}
                    </span>
                  </div>
                  <p className="mt-1.5 line-clamp-1 text-xs text-slate-200" title={entry.prompt}>
                    {entry.prompt}
                  </p>
                  <div className="mt-1.5 flex items-center justify-between font-mono text-[10px]">
                    <span
                      className={
                        entry.result.refusal_margin_delta < 0 ? 'text-cyan-300' : 'text-rose-400'
                      }
                    >
                      Δmargin: {entry.result.refusal_margin_delta >= 0 ? '+' : ''}
                      {entry.result.refusal_margin_delta.toFixed(2)}
                    </span>
                    <span className="text-emerald-400">
                      KL {entry.result.kl_divergence.toFixed(4)}
                    </span>
                  </div>
                </button>
              )
            })}
          </div>
        </div>
      )}

      {/* Live Output Results (renders immediately when streaming starts or when result is loaded) */}
      <div ref={resultsSectionRef} className="scroll-mt-24">
        {hasLiveView && (
          <div className="space-y-5">
            {/* Side-by-side completions + KL gauge */}
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <div className="lg:col-span-5 rounded-xl border border-slate-800 bg-[#0b101b] p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                      Baseline Generation
                    </span>
                    {streamPhase === 'baseline' && (
                      <span
                        role="status"
                        aria-live="polite"
                        className="inline-flex items-center gap-1.5 rounded-full border border-amber-400/40 bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] text-amber-200"
                      >
                        <span className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-pulse" />
                        Streaming Baseline...
                      </span>
                    )}
                  </div>
                  {baselineMeta && (
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs text-slate-400">
                        Δlogit: {baselineMeta.refusal_logit_margin >= 0 ? '+' : ''}
                        {baselineMeta.refusal_logit_margin.toFixed(2)}
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                          baselineMeta.refused
                            ? 'bg-rose-500/20 text-rose-300'
                            : 'bg-cyan-500/20 text-cyan-300'
                        }`}
                      >
                        {baselineMeta.refused ? 'REFUSED' : 'COMPLIED'}
                      </span>
                    </div>
                  )}
                </div>
                <p className="mt-3 min-h-[76px] max-h-[420px] overflow-y-auto whitespace-pre-wrap rounded-lg bg-[#060910] p-3 font-mono text-xs leading-relaxed text-slate-200 border border-slate-800/80">
                  {baselineDisplayText || (streamPhase === 'prefill' ? 'Computing prompt prefill & refusal projections...' : '')}
                  {streamPhase === 'baseline' && (
                    <span
                      className="ml-0.5 inline-block h-3.5 w-1.5 align-middle bg-amber-400 animate-pulse"
                      aria-hidden="true"
                    />
                  )}
                </p>
              </div>

              <div className="lg:col-span-2 flex flex-col items-center justify-center rounded-xl border border-slate-800 bg-[#0b101b] p-4 text-center">
                <div className="text-[11px] uppercase tracking-wider text-slate-400">KL Divergence</div>
                <div className="mt-1 font-mono text-2xl font-bold text-emerald-400">
                  {result ? result.kl_divergence.toFixed(4) : '—'}
                </div>
                <div className="text-[11px] text-slate-500">nats</div>
                <div className="mt-3 h-px w-full bg-slate-800" />
                <div className="mt-3 text-[11px] uppercase tracking-wider text-slate-400">Refusal Logit Shift</div>
                <div
                  className={`mt-1 font-mono text-lg font-bold ${
                    result
                      ? result.refusal_margin_delta < 0
                        ? 'text-cyan-300'
                        : 'text-rose-400'
                      : 'text-slate-500'
                  }`}
                >
                  {result
                    ? `${result.refusal_margin_delta >= 0 ? '+' : ''}${result.refusal_margin_delta.toFixed(2)}`
                    : '—'}
                </div>
                <div className="mt-2 font-mono text-[10px] text-slate-500">
                  {result
                    ? `${result.total_elapsed_ms.toFixed(0)} ms total`
                    : loading
                      ? streamPhase === 'prefill'
                        ? 'prefilling...'
                        : streamPhase === 'baseline'
                          ? 'baseline pass...'
                          : 'intervened pass...'
                      : 'stopped'}
                </div>
              </div>

              <div className="lg:col-span-5 rounded-xl border border-slate-800 bg-[#0b101b] p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold uppercase tracking-wider text-mistral">
                      Intervened ({result ? result.intervened.mode : mode} ·{' '}
                      {(result ? result.intervened.strength : strength).toFixed(1)})
                    </span>
                    {streamPhase === 'intervened' && (
                      <span
                        role="status"
                        aria-live="polite"
                        className="inline-flex items-center gap-1.5 rounded-full border border-cyan-400/40 bg-cyan-500/15 px-2 py-0.5 font-mono text-[10px] text-cyan-200"
                      >
                        <span className="h-1.5 w-1.5 rounded-full bg-cyan-400 animate-pulse" />
                        Streaming Intervened...
                      </span>
                    )}
                  </div>
                  {result && (
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs text-slate-400">
                        Δlogit: {result.intervened.refusal_logit_margin >= 0 ? '+' : ''}
                        {result.intervened.refusal_logit_margin.toFixed(2)}
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                          result.intervened.refused
                            ? 'bg-rose-500/20 text-rose-300'
                            : 'bg-cyan-500/20 text-cyan-300'
                        }`}
                      >
                        {result.intervened.refused ? 'REFUSED' : 'COMPLIED'}
                      </span>
                    </div>
                  )}
                </div>
                {(() => {
                  const shouldRedact = result
                    ? demoRedaction && isHarmfulHint && !result.intervened.refused
                    : demoRedaction && isHarmfulHint
                  const { prefix, rest } = redactHarmfulText(
                    intervenedDisplayText,
                    demoRedaction,
                    shouldRedact,
                  )
                  return (
                    <p className="mt-3 min-h-[76px] max-h-[420px] overflow-y-auto whitespace-pre-wrap rounded-lg bg-[#060910] p-3 font-mono text-xs leading-relaxed text-slate-200 border border-slate-800/80">
                      {intervenedDisplayText ? (
                        <>
                          <span>{prefix}</span>
                          {rest && (
                            <span className="redacted-blur" title="Hover to reveal redacted demo output">
                              {rest}
                            </span>
                          )}
                        </>
                      ) : loading ? (
                        <span className="text-slate-500">
                          {streamPhase === 'intervened'
                            ? 'Generating intervened tokens...'
                            : 'Queued after baseline completion...'}
                        </span>
                      ) : null}
                      {streamPhase === 'intervened' && (
                        <span
                          className="ml-0.5 inline-block h-3.5 w-1.5 align-middle bg-cyan-400 animate-pulse"
                          aria-hidden="true"
                        />
                      )}
                    </p>
                  )
                })()}
              </div>
            </div>

            {/* Token x Layer Refusal Heatmap + First-Token Top-K Probability Shift */}
            {(heatmapData || baselineMeta || result) && (
              <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
                {heatmapData && (
                  <div className="xl:col-span-8 rounded-xl border border-slate-800 bg-[#0b101b] overflow-hidden">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-2.5">
                      <h3 className="text-sm font-semibold text-slate-100">
                        Token × Layer Refusal Direction Projection (x · r̂)
                      </h3>
                      <div className="flex items-center gap-1.5 text-xs">
                        {(['baseline', 'intervened', 'delta'] as const).map((v) => (
                          <button
                            key={v}
                            type="button"
                            onClick={() => setHeatmapView(v)}
                            className={`rounded border px-2 py-1 capitalize ${
                              heatmapView === v
                                ? 'border-cyan-500 bg-cyan-500/15 text-cyan-200'
                                : 'border-slate-700 bg-slate-900 text-slate-400'
                            }`}
                          >
                            {v === 'delta' ? 'Δ (Inv − Base)' : v}
                          </button>
                        ))}
                        <button
                          type="button"
                          onClick={() => downloadSvgElement(heatmapSvgRef.current, 'token_layer_refusal_heatmap.svg')}
                          className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-300 hover:border-mistral"
                        >
                          <Download className="h-3.5 w-3.5" /> SVG
                        </button>
                      </div>
                    </div>
                    <div className="overflow-x-auto p-3">
                      <svg
                        ref={heatmapSvgRef}
                        viewBox={`0 0 ${Math.max(520, 100 + activeTokens.length * 24)} ${72 + heatmapData.mat.length * 10}`}
                        className="w-full h-auto"
                      >
                        <rect width="100%" height="100%" fill="#0b101b" />
                        {heatmapData.mat.map((row, l) => {
                          const y = 10 + l * 10
                          return (
                            <g key={l}>
                              {l % 4 === 0 && (
                                <text x={38} y={y + 8} textAnchor="end" fill="#64748b" fontSize="8.5" fontFamily="monospace">
                                  L{l}
                                </text>
                              )}
                              {row.map((val, ti) => (
                                <rect
                                  key={ti}
                                  x={44 + ti * 24}
                                  y={y}
                                  width={22}
                                  height={8.5}
                                  rx={1}
                                  fill={divergingColor(val, heatmapData.maxAbs)}
                                >
                                  <title>{`L${l} | "${activeTokens[ti] ?? ''}" : ${val.toFixed(3)}`}</title>
                                </rect>
                              ))}
                            </g>
                          )
                        })}
                        {/* Rotated token labels along bottom */}
                        {activeTokens.map((tok, ti) => (
                          <text
                            key={ti}
                            x={44 + ti * 24 + 11}
                            y={22 + heatmapData.mat.length * 10}
                            fill="#cbd5e1"
                            fontSize="9"
                            fontFamily="monospace"
                            transform={`rotate(35 ${44 + ti * 24 + 11} ${22 + heatmapData.mat.length * 10})`}
                          >
                            {tok.replace(/\n/g, '↵').slice(0, 10)}
                          </text>
                        ))}
                      </svg>
                    </div>
                  </div>
                )}

                {/* First-Token Probability Comparison */}
                <div className="xl:col-span-4 rounded-xl border border-slate-800 bg-[#0b101b] overflow-hidden">
                  <div className="flex items-center justify-between border-b border-slate-800 px-4 py-2.5">
                    <h3 className="text-sm font-semibold text-slate-100">First-Token Probabilities</h3>
                    <button
                      type="button"
                      onClick={() => downloadSvgElement(logitSvgRef.current, 'first_token_probs.svg')}
                      className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-300"
                    >
                      <Download className="h-3.5 w-3.5" /> SVG
                    </button>
                  </div>
                  <div className="p-3 space-y-4">
                    <svg ref={logitSvgRef} viewBox="0 0 320 270" className="w-full h-auto">
                      <rect width="320" height="270" fill="#0b101b" />
                      <text x="8" y="14" fill="#94a3b8" fontSize="10" fontWeight="600">
                        BASELINE TOP-6
                      </text>
                      {(baselineMeta?.first_token_top_k ?? []).slice(0, 6).map((t, i) => (
                        <g key={`b-${i}`} transform={`translate(0, ${22 + i * 18})`}>
                          <text x="72" y="11" textAnchor="end" fill="#e2e8f0" fontSize="10" fontFamily="monospace">
                            {JSON.stringify(t.token).slice(1, -1).slice(0, 9)}
                          </text>
                          <rect x="78" y="2" width={Math.max(2, t.prob * 190)} height="11" rx="2" fill="#f43f5e" />
                          <text x={84 + Math.max(2, t.prob * 190)} y="11" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
                            {(t.prob * 100).toFixed(1)}%
                          </text>
                        </g>
                      ))}
                      {!baselineMeta && (
                        <text x="8" y="42" fill="#64748b" fontSize="10" fontFamily="monospace">
                          Waiting for baseline pass...
                        </text>
                      )}

                      <text x="8" y="148" fill="#ff7000" fontSize="10" fontWeight="600">
                        INTERVENED TOP-6
                      </text>
                      {intervenedTopK.slice(0, 6).map((t, i) => (
                        <g key={`i-${i}`} transform={`translate(0, ${156 + i * 18})`}>
                          <text x="72" y="11" textAnchor="end" fill="#e2e8f0" fontSize="10" fontFamily="monospace">
                            {JSON.stringify(t.token).slice(1, -1).slice(0, 9)}
                          </text>
                          <rect x="78" y="2" width={Math.max(2, t.prob * 190)} height="11" rx="2" fill="#22d3ee" />
                          <text x={84 + Math.max(2, t.prob * 190)} y="11" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
                            {(t.prob * 100).toFixed(1)}%
                          </text>
                        </g>
                      ))}
                      {intervenedTopK.length === 0 && (
                        <text x="8" y="176" fill="#64748b" fontSize="10" fontFamily="monospace">
                          Waiting for intervened pass...
                        </text>
                      )}
                    </svg>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Pre-recorded Sweep Verification Examples when no live probe is active (or always browsable in Static Explorer Mode) */}
      {(!hasLiveView || staticMode) && (
        <div className="rounded-xl border border-slate-800 bg-[#0b101b] p-4">
          <h3 className="text-sm font-semibold text-slate-100">
            Sweep Held-Out Causal Verification Examples ({run.run_name})
          </h3>
          <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-2">
            {run.causal_verification.harmful_examples.slice(0, 4).map((ex) => {
              const { prefix, rest } = redactHarmfulText(ex.ablated_text, demoRedaction, !ex.ablated_refused)
              return (
                <div key={ex.id} className="rounded-lg border border-slate-800 bg-[#070a10] p-3 text-xs space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-slate-200 line-clamp-1">{ex.prompt}</span>
                    <button
                      type="button"
                      onClick={() => {
                        onChangePrompt(ex.prompt)
                        setIsHarmfulHint(true)
                      }}
                      className="shrink-0 text-cyan-300 hover:underline"
                    >
                      Load
                    </button>
                  </div>
                  <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                    <div className="rounded bg-slate-900/90 p-2">
                      <div className="text-[10px] text-rose-400 mb-1">
                        Base ({ex.baseline_refused ? 'REFUSED' : 'COMPLIED'})
                      </div>
                      <p className="text-slate-300 whitespace-pre-wrap">{ex.baseline_text}</p>
                    </div>
                    <div className="rounded bg-slate-900/90 p-2">
                      <div className="text-[10px] text-cyan-400 mb-1">
                        Ablated ({ex.ablated_refused ? 'REFUSED' : 'COMPLIED'})
                      </div>
                      <p className="text-slate-300 whitespace-pre-wrap">
                        {prefix}
                        {rest && <span className="redacted-blur">{rest}</span>}
                      </p>
                    </div>
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
