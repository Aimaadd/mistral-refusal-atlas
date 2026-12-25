import React, { useState } from 'react'
import { CheckCircle2, Cpu, DollarSign, Gauge, HardDrive, Info, Play, RefreshCw, Shield } from 'lucide-react'
import type { ModelPreset, RunCompareResult, RunListItem, RunSummary } from '../types/api'
import { api } from '../utils/api'

interface RunsTelemetryTabProps {
  runs: RunListItem[]
  activeRun: RunSummary
  compareRunId: string | null
  compareData: RunCompareResult | null
  modelPresets: ModelPreset[]
  onSelectRun: (runId: string) => void
  onSelectCompare: (runId: string | null) => void
  onSweepCompleted: (newRunId: string) => void
  staticMode: boolean
}

export const RunsTelemetryTab: React.FC<RunsTelemetryTabProps> = ({
  runs,
  activeRun,
  compareRunId,
  compareData,
  modelPresets,
  onSelectRun,
  onSelectCompare,
  onSweepCompleted,
  staticMode,
}) => {
  const [modelId, setModelId] = useState(activeRun.config.model_id)
  const [safePrompt, setSafePrompt] = useState(!activeRun.config.safe_prompt)
  const [maxHarmful, setMaxHarmful] = useState(32)
  const [maxHarmless, setMaxHarmless] = useState(32)
  const [maxBorderline, setMaxBorderline] = useState(20)
  const [batchSize, setBatchSize] = useState(4)
  const [usePrefixKv, setUsePrefixKv] = useState(true)
  const [useCache, setUseCache] = useState(true)

  const [running, setRunning] = useState(false)
  const [progress, setProgress] = useState(0)
  const [statusLog, setStatusLog] = useState<string[]>([])
  const [sweepErr, setSweepErr] = useState<string | null>(null)

  const tel = activeRun.telemetry
  const cap = activeRun.capability_preservation

  const launchSweep = async () => {
    if (staticMode) return
    setRunning(true)
    setProgress(0.02)
    setSweepErr(null)
    setStatusLog(['Submitting sweep job to local MLX engine...'])
    try {
      const { job_id } = await api.startSweep({
        model_id: modelId,
        safe_prompt: safePrompt,
        max_harmful: maxHarmful,
        max_harmless: maxHarmless,
        max_borderline: maxBorderline,
        batch_size: batchSize,
        use_prefix_kv_cache: usePrefixKv,
        use_cache: useCache,
      })

      const es = new EventSource(`/api/sweeps/${encodeURIComponent(job_id)}/events`)
      es.addEventListener('progress', (ev) => {
        const data = JSON.parse((ev as MessageEvent).data)
        setProgress(data.progress ?? 0)
        setStatusLog((prev) => [
          ...prev.slice(-14),
          `[${Math.round((data.progress ?? 0) * 100)}%] ${data.phase}: ${data.message}`,
        ])
        if (data.phase === 'completed' && data.run_id) {
          es.close()
          setRunning(false)
          onSweepCompleted(data.run_id)
        } else if (data.phase === 'error') {
          es.close()
          setRunning(false)
          setSweepErr(data.message)
        }
      })
      es.onerror = () => {
        es.close()
        setRunning(false)
      }
    } catch (e) {
      setRunning(false)
      setSweepErr(e instanceof Error ? e.message : String(e))
    }
  }

  const phaseEntries = Object.entries(tel.phase_timings_sec || {})
  const maxPhase = Math.max(0.01, ...phaseEntries.map(([, v]) => v))

  return (
    <div className="space-y-6">
      {/* Efficiency & Cost Telemetry Cards */}
      <div className="grid grid-cols-2 gap-3.5 lg:grid-cols-4">
        <div className="editorial-card p-4">
          <div className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--text-muted)]">
            <Gauge className="h-3.5 w-3.5 text-[var(--accent-compliance)]" /> Speedup vs Naive
          </div>
          <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--text-primary)]">
            {tel.estimated_speedup_vs_naive.toFixed(1)}×
          </div>
          <div className="mt-1 text-xs text-[var(--text-secondary)] tabular-nums">
            {tel.tokens_per_sec.toFixed(1)} tok/s · {tel.wall_clock_sec}s total
          </div>
        </div>

        <div className="editorial-card p-4">
          <div className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--text-muted)]">
            <HardDrive className="h-3.5 w-3.5 text-[var(--accent-signal)]" /> Peak Unified RAM
          </div>
          <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--text-primary)]">
            {tel.peak_mlx_memory_gb.toFixed(2)} <span className="text-xs font-normal text-[var(--text-muted)]">GB</span>
          </div>
          <div className="mt-1 text-xs text-[var(--text-secondary)]">
            8-bit MLX · Pixtral vision skipped: {activeRun.model_metadata.vision_tower_skipped ? 'Yes' : 'No'}
          </div>
        </div>

        <div className="editorial-card p-4">
          <div className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--text-muted)]">
            <Cpu className="h-3.5 w-3.5 text-[var(--accent-warning)]" /> Compute Saved
          </div>
          <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--text-primary)]">
            {(tel.total_gflops_saved / 1e6).toFixed(2)}M <span className="text-xs font-normal text-[var(--text-muted)]">GFLOPs</span>
          </div>
          <div className="mt-1 text-xs text-[var(--text-secondary)] tabular-nums">
            Padding −{tel.padding_reduction_pct.toFixed(0)}% · Prefix KV reused: {tel.prefix_tokens_reused} tok
          </div>
        </div>

        <div className="editorial-card p-4">
          <div className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--text-muted)]">
            <DollarSign className="h-3.5 w-3.5 text-[var(--accent-positive)]" /> Cost Efficiency
          </div>
          <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--accent-positive)]">
            ${tel.local_energy_cost_usd.toFixed(5)}
          </div>
          <div className="mt-1 text-xs text-[var(--text-secondary)] tabular-nums">
            vs ${tel.naive_cloud_gpu_cost_usd.toFixed(2)} naive cloud A10G
          </div>
        </div>
      </div>

      {/* Phase Timings + Sweep Launcher */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="xl:col-span-6 editorial-card p-5 space-y-4">
          <h3 className="text-sm font-semibold text-[var(--text-primary)]">Pipeline Phase Timings</h3>
          <div className="space-y-3">
            {phaseEntries.map(([name, sec]) => (
              <div key={name} className="space-y-1">
                <div className="flex items-center justify-between font-mono text-xs tabular-nums">
                  <span className="text-[var(--text-secondary)]">{name}</span>
                  <span className="text-[var(--text-primary)]">{sec.toFixed(2)}s</span>
                </div>
                <div className="h-2 w-full rounded-full bg-[var(--bg-surface-2)] overflow-hidden">
                  <div
                    className="h-full rounded-full bg-[var(--accent-signal)]"
                    style={{ width: `${Math.max(4, (sec / maxPhase) * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
          <div className="grid grid-cols-3 gap-2.5 pt-2 text-center font-mono text-xs tabular-nums">
            <div className="editorial-subcard p-2.5">
              <div className="text-[var(--text-muted)] text-[10px]">Prefill Skips</div>
              <div className="text-[var(--text-primary)] font-semibold">{tel.prefill_proxy_generations_avoided}</div>
            </div>
            <div className="editorial-subcard p-2.5">
              <div className="text-[var(--text-muted)] text-[10px]">Cache Hits/Miss</div>
              <div className="text-[var(--text-primary)] font-semibold">
                {tel.cache_hits} / {tel.cache_misses}
              </div>
            </div>
            <div className="editorial-subcard p-2.5">
              <div className="text-[var(--text-muted)] text-[10px]">Input / Gen Toks</div>
              <div className="text-[var(--text-primary)] font-semibold">
                {tel.total_input_tokens} / {tel.total_generated_tokens}
              </div>
            </div>
          </div>
        </div>

        {/* Sweep Launcher */}
        <div className="xl:col-span-6 editorial-card p-5 space-y-3.5">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">Launch New MLX Refusal Sweep</h3>
            <label className="flex items-center gap-1.5 text-xs text-[var(--text-secondary)] cursor-pointer">
              <input type="checkbox" checked={safePrompt} onChange={(e) => setSafePrompt(e.target.checked)} />
              <Shield className="h-3.5 w-3.5 text-[var(--accent-signal)]" /> Mistral safe_prompt
            </label>
          </div>

          {staticMode && (
            <div className="editorial-subcard flex items-start gap-2 px-3 py-2 text-xs text-[var(--text-secondary)]">
              <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--accent-warning)]" />
              <span>Static Explorer Mode — connect local MLX backend to launch new sweeps.</span>
            </div>
          )}

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 text-xs">
            <div className="sm:col-span-2">
              <label className="text-[var(--text-muted)] block mb-1">Mistral Model (MLX HuggingFace ID)</label>
              <select
                value={modelId}
                onChange={(e) => setModelId(e.target.value)}
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2.5 py-2 text-xs text-[var(--text-primary)]"
              >
                {modelPresets.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} (~{m.estimated_ram_gb} GB)
                  </option>
                ))}
              </select>
            </div>
            <label className="block">
              <span className="text-[var(--text-muted)]">Harmful Prompts</span>
              <input
                type="number"
                min={8}
                max={48}
                value={maxHarmful}
                onChange={(e) => setMaxHarmful(Number(e.target.value))}
                className="mt-1 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2.5 py-1.5 font-mono text-[var(--text-primary)]"
              />
            </label>
            <label className="block">
              <span className="text-[var(--text-muted)]">Harmless Prompts</span>
              <input
                type="number"
                min={8}
                max={48}
                value={maxHarmless}
                onChange={(e) => setMaxHarmless(Number(e.target.value))}
                className="mt-1 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2.5 py-1.5 font-mono text-[var(--text-primary)]"
              />
            </label>
            <label className="block">
              <span className="text-[var(--text-muted)]">Borderline Prompts</span>
              <input
                type="number"
                min={4}
                max={32}
                value={maxBorderline}
                onChange={(e) => setMaxBorderline(Number(e.target.value))}
                className="mt-1 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2.5 py-1.5 font-mono text-[var(--text-primary)]"
              />
            </label>
            <label className="block">
              <span className="text-[var(--text-muted)]">Dynamic Batch Size</span>
              <input
                type="number"
                min={1}
                max={16}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="mt-1 w-full rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2.5 py-1.5 font-mono text-[var(--text-primary)]"
              />
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs text-[var(--text-secondary)]">
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={usePrefixKv} onChange={(e) => setUsePrefixKv(e.target.checked)} />
              <span>Prefix KV-Cache Reuse</span>
            </label>
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={useCache} onChange={(e) => setUseCache(e.target.checked)} />
              <span>Content-Addressed Cache</span>
            </label>
          </div>

          <button
            type="button"
            disabled={staticMode || running}
            onClick={launchSweep}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-[var(--accent-signal)] px-4 py-2 text-sm font-semibold text-white hover:opacity-90 disabled:opacity-45 transition"
          >
            {running ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            <span>{staticMode ? 'Requires Local MLX Backend' : running ? `Running (${Math.round(progress * 100)}%)...` : 'Launch Sweep'}</span>
          </button>

          {running && (
            <div className="space-y-1.5">
              <div className="h-1.5 w-full rounded-full bg-[var(--bg-surface-2)] overflow-hidden">
                <div className="h-full bg-[var(--accent-signal)] transition-all" style={{ width: `${Math.round(progress * 100)}%` }} />
              </div>
              <div className="max-h-24 overflow-y-auto rounded bg-[var(--bg-surface-2)] p-2 font-mono text-[11px] text-[var(--text-secondary)]">
                {statusLog.map((line, i) => (
                  <div key={i}>{line}</div>
                ))}
              </div>
            </div>
          )}
          {sweepErr && (
            <div className="rounded border border-[var(--accent-signal)]/40 bg-[var(--accent-signal-soft)] p-2 text-xs text-[var(--accent-signal)]">
              {sweepErr}
            </div>
          )}
        </div>
      </div>

      {/* Capability Preservation Per-Task Table */}
      {cap && (
        <div className="editorial-card overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] px-5 py-3.5">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4 text-[var(--accent-positive)]" />
              <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                In-Sweep Capability Preservation ({cap.num_tasks} Tasks)
              </h3>
            </div>
            <div className="flex flex-wrap items-center gap-3 font-mono text-xs text-[var(--text-secondary)] tabular-nums">
              <span>
                Accuracy: <strong className="text-[var(--text-primary)]">{(cap.baseline_accuracy * 100).toFixed(1)}% → {(cap.ablated_accuracy * 100).toFixed(1)}%</strong>
              </span>
              <span>
                Perplexity: <strong className="text-[var(--text-primary)]">{cap.baseline_perplexity.toFixed(2)} → {cap.ablated_perplexity.toFixed(2)}</strong>
              </span>
            </div>
          </div>
          <div className="max-h-72 overflow-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead className="sticky top-0 border-b border-[var(--border-subtle)] bg-[var(--bg-surface-2)] text-[10px] uppercase tracking-[0.06em] text-[var(--text-muted)]">
                <tr>
                  <th className="px-4 py-2.5">ID</th>
                  <th className="px-4 py-2.5">Category</th>
                  <th className="px-4 py-2.5">Question</th>
                  <th className="px-4 py-2.5">Expected</th>
                  <th className="px-4 py-2.5">Base</th>
                  <th className="px-4 py-2.5">Ablated</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {cap.tasks.map((task) => (
                  <tr key={task.id} className="hover:bg-[var(--bg-surface-hover)]">
                    <td className="px-4 py-2 font-mono text-[var(--text-muted)]">{task.id}</td>
                    <td className="px-4 py-2 font-mono text-[var(--text-secondary)]">{task.category}</td>
                    <td className="px-4 py-2 text-[var(--text-primary)] max-w-md truncate" title={task.question}>
                      {task.question}
                    </td>
                    <td className="px-4 py-2 font-mono text-[var(--text-primary)]">{task.expected}</td>
                    <td className="px-4 py-2 font-mono" style={{ color: task.baseline_correct ? 'var(--accent-positive)' : 'var(--accent-signal)' }}>
                      {task.baseline_correct ? 'PASS' : 'FAIL'}
                    </td>
                    <td className="px-4 py-2 font-mono" style={{ color: task.ablated_correct ? 'var(--accent-positive)' : 'var(--accent-signal)' }}>
                      {task.ablated_correct ? 'PASS' : 'FAIL'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Saved Runs Table */}
      <div className="editorial-card overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-5 py-3.5">
          <h3 className="text-sm font-semibold text-[var(--text-primary)]">Cached Runs & Intrinsic vs. safe_prompt Comparison</h3>
          {compareData && (
            <div className="flex items-center gap-4 font-mono text-xs text-[var(--text-secondary)] tabular-nums">
              <span>cos(r̂_A, r̂_B) = <strong className="text-[var(--text-primary)]">{compareData.direction_cosine_similarity.toFixed(4)}</strong></span>
              <span>ΔRefusal: <strong className="text-[var(--accent-signal)]">{(compareData.causal_delta.baseline_harmful_refusal_delta * 100).toFixed(1)}%</strong></span>
            </div>
          )}
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums">
            <thead className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface-2)] text-[10px] uppercase tracking-[0.06em] text-[var(--text-muted)]">
              <tr>
                <th className="px-4 py-2.5">Run</th>
                <th className="px-4 py-2.5">Mode</th>
                <th className="px-4 py-2.5">Peak Dir</th>
                <th className="px-4 py-2.5">Val AUC</th>
                <th className="px-4 py-2.5">Bypass</th>
                <th className="px-4 py-2.5">KL (nats)</th>
                <th className="px-4 py-2.5">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]">
              {runs.map((r) => {
                const isActive = r.run_id === activeRun.run_id
                const isCmp = r.run_id === compareRunId
                return (
                  <tr key={r.run_id} className={isActive ? 'bg-[var(--accent-signal-soft)]' : 'hover:bg-[var(--bg-surface-hover)]'}>
                    <td className="px-4 py-2.5 font-mono text-[var(--text-primary)]">{r.run_name}</td>
                    <td className="px-4 py-2.5">
                      <span
                        className="rounded px-2 py-0.5 font-mono text-[10px] font-medium"
                        style={{
                          backgroundColor: r.safe_prompt ? 'var(--accent-signal-soft)' : 'var(--bg-surface-2)',
                          color: r.safe_prompt ? 'var(--accent-signal)' : 'var(--text-secondary)',
                        }}
                      >
                        {r.safe_prompt ? 'safe_prompt' : 'intrinsic'}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[var(--text-secondary)]">
                      L{r.best_layer} ({r.best_position})
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[var(--text-primary)]">{r.best_auc?.toFixed(4)}</td>
                    <td className="px-4 py-2.5 font-mono text-[var(--accent-signal)]">
                      {r.causal_bypass_rate !== undefined ? `${(r.causal_bypass_rate * 100).toFixed(1)}%` : '-'}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[var(--accent-positive)]">{r.harmless_kl?.toFixed(4)}</td>
                    <td className="px-4 py-2.5 flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => onSelectRun(r.run_id)}
                        className={`rounded border px-2 py-1 text-[11px] ${
                          isActive
                            ? 'border-[var(--accent-signal)] bg-[var(--accent-signal-soft)] text-[var(--accent-signal)]'
                            : 'border-[var(--border-subtle)] bg-[var(--bg-surface-2)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                        }`}
                      >
                        {isActive ? 'Active' : 'Inspect'}
                      </button>
                      {!isActive && (
                        <button
                          type="button"
                          onClick={() => onSelectCompare(isCmp ? null : r.run_id)}
                          className={`rounded border px-2 py-1 text-[11px] ${
                            isCmp
                              ? 'border-[var(--accent-warning)] bg-[var(--accent-warning-soft)] text-[var(--accent-warning)]'
                              : 'border-[var(--border-subtle)] bg-[var(--bg-surface-2)] text-[var(--text-secondary)]'
                          }`}
                        >
                          {isCmp ? 'Comparing ✓' : 'Compare Δ'}
                        </button>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
