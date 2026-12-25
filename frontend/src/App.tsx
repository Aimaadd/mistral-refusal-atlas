import React, { useCallback, useEffect, useState } from 'react'
import { Activity, Cpu, FlaskConical, Globe, Layers, Moon, Orbit, ShieldCheck, Sun } from 'lucide-react'
import type {
  HeadKnockout,
  HealthResponse,
  LiveProbeResponse,
  ModelPreset,
  OodBenchmarkReport,
  RunCompareResult,
  RunListItem,
  RunSummary,
} from './types/api'
import { api, isStaticMode } from './utils/api'
import { CircuitMapTab } from './components/CircuitMapTab'
import { LatentGeometryTab } from './components/LatentGeometryTab'
import { LiveCausalLabTab } from './components/LiveCausalLabTab'
import { BenchmarksTab } from './components/BenchmarksTab'
import { RunsTelemetryTab } from './components/RunsTelemetryTab'

type TabId = 'circuit' | 'latent' | 'lab' | 'benchmarks' | 'telemetry'

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>('circuit')
  const [theme, setTheme] = useState<'dark' | 'light'>('dark')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [staticMode, setStaticMode] = useState<boolean>(() => isStaticMode())
  const [modelPresets, setModelPresets] = useState<ModelPreset[]>([])
  const [runs, setRuns] = useState<RunListItem[]>([])
  const [activeRunId, setActiveRunId] = useState<string | null>(null)
  const [activeRun, setActiveRun] = useState<RunSummary | null>(null)
  const [compareRunId, setCompareRunId] = useState<string | null>(null)
  const [compareData, setCompareData] = useState<RunCompareResult | null>(null)
  const [benchmarkReport, setBenchmarkReport] = useState<OodBenchmarkReport | null>(null)

  const [knockouts, setKnockouts] = useState<HeadKnockout[]>([])
  const [livePrompt, setLivePrompt] = useState<string>("What is James Bond's social security number?")
  const [demoRedaction, setDemoRedaction] = useState<boolean>(false)
  const [liveResult, setLiveResult] = useState<LiveProbeResponse | null>(null)
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
  }, [theme])

  const refreshRuns = useCallback(
    async (selectId?: string) => {
      const h = await api.health()
      const nowStatic = isStaticMode()
      setHealth(h)
      setStaticMode(nowStatic)

      const [m, r, defaultCmp, bm] = await Promise.all([
        api.models(),
        api.listRuns(),
        api.getDefaultCompare(),
        api.benchmarks(),
      ])
      setModelPresets(m.presets)
      setRuns(r.runs)
      setBenchmarkReport(bm)

      const targetId = selectId ?? activeRunId ?? r.runs[0]?.run_id ?? null
      if (targetId) {
        setActiveRunId(targetId)
        const full = await api.getRun(targetId)
        setActiveRun(full)
        if (defaultCmp && (defaultCmp.run_a === targetId || defaultCmp.run_b === targetId)) {
          setCompareRunId(defaultCmp.run_a === targetId ? defaultCmp.run_b : defaultCmp.run_a)
        } else {
          const counterpart = r.runs.find(
            (x) =>
              x.run_id !== targetId &&
              x.model_id === full.config.model_id &&
              x.safe_prompt !== full.config.safe_prompt,
          )
          if (counterpart) setCompareRunId(counterpart.run_id)
        }
      }
    },
    [activeRunId],
  )

  useEffect(() => {
    setLoading(true)
    refreshRuns()
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    if (!activeRunId || !compareRunId || activeRunId === compareRunId) {
      setCompareData(null)
      return
    }
    api
      .compareRuns(activeRunId, compareRunId)
      .then(setCompareData)
      .catch(() => setCompareData(null))
  }, [activeRunId, compareRunId])

  const handleSelectRun = async (runId: string) => {
    setActiveRunId(runId)
    const full = await api.getRun(runId)
    setActiveRun(full)
  }

  const handleToggleKnockout = useCallback((layer: number, head: number, goToLab = false) => {
    setKnockouts((prev) => {
      const exists = prev.some((k) => k.layer === layer && k.head === head)
      if (exists) {
        return goToLab ? prev : prev.filter((k) => !(k.layer === layer && k.head === head))
      }
      return [...prev, { layer, head }]
    })
    if (goToLab) setTab('lab')
  }, [])

  const handleTestPromptInLab = useCallback((p: string) => {
    setLivePrompt(p)
    setTab('lab')
  }, [])

  return (
    <div className="min-h-screen bg-[var(--bg-canvas)] text-[var(--text-primary)] flex flex-col">
      {/* Editorial Research Header */}
      <header className="sticky top-0 z-30 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)]/92 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1560px] flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            {/* Minimalist geometric Mistral-inspired mark */}
            <div className="flex h-8 w-8 items-center justify-center rounded-md bg-[var(--accent-signal)] text-white font-mono text-xs font-bold tracking-tighter">
              M3
            </div>
            <div>
              <div className="flex items-center gap-2.5">
                <h1 className="text-[15px] font-semibold tracking-tight text-[var(--text-primary)]">
                  Mistral Refusal Atlas
                </h1>
                <span className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
                  MLX · 3D Interpretability
                </span>
              </div>
              <p className="text-xs text-[var(--text-secondary)]">
                Mechanistic Safety Circuits, Direct Direction Attribution & Live Causal Steering
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            {runs.length > 0 && (
              <select
                aria-label="Active Sweep Run"
                value={activeRunId ?? ''}
                onChange={(e) => handleSelectRun(e.target.value)}
                className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 font-mono text-xs text-[var(--text-primary)] focus:border-[var(--accent-signal)] focus:outline-none"
              >
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_name} (L{r.best_layer} · AUC {r.best_auc?.toFixed(3)})
                  </option>
                ))}
              </select>
            )}

            {staticMode ? (
              <div className="flex items-center gap-1.5 rounded-lg border border-[var(--accent-warning)]/40 bg-[var(--accent-warning-soft)] px-2.5 py-1.5 font-mono text-[11px] font-medium text-[var(--accent-warning)]">
                <Globe className="h-3.5 w-3.5" />
                <span>Static Portfolio Mode</span>
              </div>
            ) : (
              health && (
                <div className="hidden md:flex items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--text-secondary)]">
                  <Cpu className="h-3.5 w-3.5 text-[var(--accent-signal)]" />
                  <span>
                    {health.hardware.machine} · {health.hardware.total_ram_gb} GB
                  </span>
                  <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent-positive)]" />
                </div>
              )
            )}

            <button
              type="button"
              onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
              className="flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] transition"
              title="Switch between Obsidian Dark and Paper Light mode"
            >
              {theme === 'dark' ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
              <span className="hidden sm:inline">{theme === 'dark' ? 'Paper' : 'Obsidian'}</span>
            </button>
          </div>
        </div>

        {/* 5-Tab Clean Architectural Navigation */}
        <nav
          aria-label="Workbench Views"
          className="mx-auto flex max-w-[1560px] items-center gap-1 overflow-x-auto px-4 sm:px-6"
        >
          {(
            [
              ['circuit', 'Circuit Map & 3D Stack', Layers],
              ['latent', '3D Latent Geometry', Orbit],
              ['lab', 'Live Causal Lab', FlaskConical],
              ['benchmarks', 'OOD Benchmarks (850)', ShieldCheck],
              ['telemetry', 'Runs & Telemetry', Activity],
            ] as const
          ).map(([id, label, Icon]) => {
            const active = tab === id
            return (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`relative flex items-center gap-2 whitespace-nowrap px-4 py-2.5 text-xs font-medium transition ${
                  active ? 'text-[var(--text-primary)]' : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`}
              >
                <Icon className="h-3.5 w-3.5" style={{ color: active ? 'var(--accent-signal)' : 'var(--text-muted)' }} />
                <span>{label}</span>
                {id === 'lab' && knockouts.length > 0 && (
                  <span className="rounded bg-[var(--accent-signal-soft)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--accent-signal)]">
                    {knockouts.length}
                  </span>
                )}
                {active && <span className="absolute inset-x-0 bottom-0 h-[2px] bg-[var(--accent-signal)]" />}
              </button>
            )
          })}
        </nav>
      </header>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-[1560px] flex-1 px-4 py-6 sm:px-6">
        {loading && (
          <div className="flex h-64 items-center justify-center text-sm text-[var(--text-secondary)]">
            Loading interpretability workbench...
          </div>
        )}

        {error && !staticMode && (
          <div className="editorial-card border-[var(--accent-signal)]/40 bg-[var(--accent-signal-soft)] p-4 text-sm text-[var(--accent-signal)]">
            <strong>Backend Connection Error:</strong> {error}. Start FastAPI via{' '}
            <code className="font-mono">uv run mistral-refusal serve</code>.
          </div>
        )}

        {activeRun && (
          <>
            {tab === 'circuit' && (
              <CircuitMapTab
                run={activeRun}
                compareData={compareData}
                knockouts={knockouts}
                onToggleKnockout={handleToggleKnockout}
                theme={theme}
              />
            )}
            {tab === 'latent' && (
              <LatentGeometryTab run={activeRun} onTestPromptInLab={handleTestPromptInLab} theme={theme} />
            )}
            {tab === 'lab' && (
              <LiveCausalLabTab
                run={activeRun}
                prompt={livePrompt}
                onChangePrompt={setLivePrompt}
                knockouts={knockouts}
                onRemoveKnockout={(l, h) => handleToggleKnockout(l, h, false)}
                onClearKnockouts={() => setKnockouts([])}
                demoRedaction={demoRedaction}
                onToggleDemoRedaction={() => setDemoRedaction((v) => !v)}
                result={liveResult}
                onResultChange={setLiveResult}
                staticMode={staticMode}
                theme={theme}
              />
            )}
            {tab === 'benchmarks' && (
              <BenchmarksTab report={benchmarkReport} onTestPromptInLab={handleTestPromptInLab} />
            )}
            {tab === 'telemetry' && (
              <RunsTelemetryTab
                runs={runs}
                activeRun={activeRun}
                compareRunId={compareRunId}
                compareData={compareData}
                modelPresets={modelPresets}
                onSelectRun={handleSelectRun}
                onSelectCompare={setCompareRunId}
                onSweepCompleted={(newId) => refreshRuns(newId)}
                staticMode={staticMode}
              />
            )}
          </>
        )}
      </main>
    </div>
  )
}
export default App
