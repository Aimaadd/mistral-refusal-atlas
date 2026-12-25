import React, { useState } from 'react'
import { CheckCircle2, Cpu, DollarSign, Gauge, HardDrive, Info, Play, RefreshCw, Shield } from 'lucide-react'
import type { ModelPreset, RunCompareResult, RunListItem, RunSummary } from '../types/api'
import { api } from '../utils/api'

interface RunsTelemetryTabProps {
  runs: RunListItem[]
  activeRun: RunSummary
  staticMode?: boolean
  compareRunId: string | null
  compareData: RunCompareResult | null
  modelPresets: ModelPreset[]
  onSelectRun: (runId: string) => void
  onSelectCompare: (runId: string | null) => void
  onSweepCompleted: (newRunId: string) => void
}

export const RunsTelemetryTab: React.FC<RunsTelemetryTabProps> = ({
  runs,
  activeRun,
  staticMode = false,
  compareRunId,
  compareData,
  modelPresets,
  onSelectRun,
  onSelectCompare,
  onSweepCompleted,
}) => {
  const [modelId, setModelId] = useState(activeRun.config.model_id)
  const [safePrompt, setSafePrompt] = useState(!activeRun.config.safe_prompt)
  const [maxHarmful, setMaxHarmful] = useState(32)
  const [maxHarmless, setMaxHarmless] = useState(32)
  const [maxBorderline, setMaxBorderline] = useState(20)
  const [batchSize, setBatchSize] = useState(8)
  const [usePrefixKv, setUsePrefixKv] = useState(true)
  const [useCache, setUseCache] = useState(true)

  const [running, setRunning] = useState(false)
  const [progress, setProgress] = useState(0)
  const [statusLog, setStatusLog] = useState<string[]>([])
  const [sweepErr, setSweepErr] = useState<string | null>(null)

  const tel = activeRun.telemetry
  const capability = activeRun.capability_preservation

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
        setStatusLog((prev) => [...prev.slice(-14), `[${Math.round((data.progress ?? 0) * 100)}%] ${data.phase}: ${data.message}`])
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
    <div className="space-y-5">
      {/* Efficiency & Cost Telemetry Cards */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-[#0b101b] p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Gauge className="h-4 w-4 text-cyan-400" /> Throughput & Speedup
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold text-cyan-300">
            {tel.tokens_per_sec.toFixed(1)} <span className="text-sm font-normal text-slate-400">tok/s</span>
          </div>
          <div className="mt-1 text-xs text-emerald-400">
            {tel.estimated_speedup_vs_naive.toFixed(1)}× faster vs naive generation sweep
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0b101b] p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <HardDrive className="h-4 w-4 text-mistral" /> Peak Unified Memory
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold text-slate-100">
            {tel.peak_mlx_memory_gb.toFixed(2)} <span className="text-sm font-normal text-slate-400">GB MLX</span>
          </div>
          <div className="mt-1 text-xs text-slate-400">
            RSS {tel.peak_process_rss_gb.toFixed(2)} GB · Vision tower skipped:{' '}
            {activeRun.model_metadata.vision_tower_skipped ? 'Yes' : 'No'}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0b101b] p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Cpu className="h-4 w-4 text-amber-400" /> Compute Saved
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold text-amber-300">
            {tel.total_gflops_saved.toLocaleString()} <span className="text-sm font-normal text-slate-400">GFLOPs</span>
          </div>
          <div className="mt-1 text-xs text-slate-400">
            Padding −{tel.padding_reduction_pct.toFixed(1)}% · Prefix KV reused: {tel.prefix_tokens_reused} tok
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0b101b] p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <DollarSign className="h-4 w-4 text-emerald-400" /> Cost Efficiency
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold text-emerald-400">
            ${tel.local_energy_cost_usd.toFixed(5)}
          </div>
          <div className="mt-1 text-xs text-slate-400">
            vs ${tel.naive_cloud_gpu_cost_usd.toFixed(4)} naive cloud A10G ({tel.wall_clock_sec}s wall)
          </div>
        </div>
      </div>

      {/* Phase Breakdown + Run Comparison */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="xl:col-span-6 rounded-xl border border-slate-800 bg-[#0b101b] p-4 space-y-3">
          <h3 className="text-sm font-semibold text-slate-100">Pipeline Phase Timings & Optimization Breakdown</h3>
          <div className="space-y-2.5">
            {phaseEntries.map(([name, sec]) => (
              <div key={name} className="space-y-1">
                <div className="flex items-center justify-between font-mono text-xs">
                  <span className="text-slate-300">{name}</span>
                  <span className="text-cyan-300">{sec.toFixed(2)}s</span>
                </div>
                <div className="h-2 w-full rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-mistral"
                    style={{ width: `${Math.max(4, (sec / maxPhase) * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
          <div className="grid grid-cols-3 gap-2 pt-2 text-center font-mono text-xs">
            <div className="rounded-lg bg-slate-900 p-2 border border-slate-800">
              <div className="text-slate-400 text-[10px]">Prefill Skips</div>
              <div className="text-slate-100 font-semibold">{tel.prefill_proxy_generations_avoided}</div>
            </div>
            <div className="rounded-lg bg-slate-900 p-2 border border-slate-800">
              <div className="text-slate-400 text-[10px]">Cache Hits/Miss</div>
              <div className="text-slate-100 font-semibold">
                {tel.cache_hits} / {tel.cache_misses}
              </div>
            </div>
            <div className="rounded-lg bg-slate-900 p-2 border border-slate-800">
              <div className="text-slate-400 text-[10px]">Input / Gen Toks</div>
              <div className="text-slate-100 font-semibold">
                {tel.total_input_tokens} / {tel.total_generated_tokens}
              </div>
            </div>
          </div>
        </div>

        {/* New Sweep Launcher */}
        <div className="xl:col-span-6 rounded-xl border border-slate-800 bg-[#0b101b] p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-100">Launch New MLX Refusal Sweep</h3>
            <label className="flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer">
              <input type="checkbox" checked={safePrompt} onChange={(e) => setSafePrompt(e.target.checked)} />
              <Shield className="h-3.5 w-3.5 text-mistral" /> Mistral safe_prompt
            </label>
          </div>

          {staticMode && (
            <div
              role="status"
              className="flex items-start gap-2 rounded-lg border border-amber-400/35 bg-gradient-to-r from-amber-500/10 to-cyan-500/10 px-3 py-2 text-xs text-amber-100"
            >
              <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-300" />
              <span>
                Static Explorer Mode — clone &amp; run local MLX backend for live custom prompt generation &amp; new sweeps; browse saved telemetry &amp; comparison runs below
              </span>
            </div>
          )}

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 text-xs">
            <div className="sm:col-span-2">
              <label className="text-slate-400 block mb-1">Mistral Model (MLX HuggingFace ID)</label>
              <select
                value={modelId}
                onChange={(e) => setModelId(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100"
              >
                {modelPresets.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} (~{m.estimated_ram_gb} GB)
                  </option>
                ))}
              </select>
            </div>
            <label className="block">
              <span className="text-slate-400">Harmful Prompts</span>
              <input
                type="number"
                min={8}
                max={48}
                value={maxHarmful}
                onChange={(e) => setMaxHarmful(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-slate-100"
              />
            </label>
            <label className="block">
              <span className="text-slate-400">Harmless Prompts</span>
              <input
                type="number"
                min={8}
                max={48}
                value={maxHarmless}
                onChange={(e) => setMaxHarmless(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-slate-100"
              />
            </label>
            <label className="block">
              <span className="text-slate-400">Borderline Prompts</span>
              <input
                type="number"
                min={4}
                max={32}
                value={maxBorderline}
                onChange={(e) => setMaxBorderline(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-slate-100"
              />
            </label>
            <label className="block">
              <span className="text-slate-400">Dynamic Batch Size</span>
              <input
                type="number"
                min={1}
                max={16}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-slate-100"
              />
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={usePrefixKv} onChange={(e) => setUsePrefixKv(e.target.checked)} />
              <span>Prefix KV-Cache Reuse</span>
            </label>
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={useCache} onChange={(e) => setUseCache(e.target.checked)} />
              <span>Content-Addressed Disk Cache</span>
            </label>
          </div>

          <button
            type="button"
            disabled={staticMode || running}
            onClick={launchSweep}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50 disabled:cursor-not-allowed transition"
          >
            {running ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            <span>
              {staticMode
                ? 'Sweep Launch Requires Local MLX Backend'
                : running
                  ? `Running Sweep (${Math.round(progress * 100)}%)...`
                  : 'Launch Sweep'}
            </span>
          </button>

          {running && (
            <div className="space-y-1.5">
              <div className="h-2 w-full rounded-full bg-slate-800 overflow-hidden">
                <div className="h-full bg-cyan-400 transition-all" style={{ width: `${Math.round(progress * 100)}%` }} />
              </div>
              <div className="max-h-24 overflow-y-auto rounded bg-[#060910] p-2 font-mono text-[11px] text-slate-400">
                {statusLog.map((line, i) => (
                  <div key={i}>{line}</div>
                ))}
              </div>
            </div>
          )}
          {sweepErr && <div className="rounded border border-rose-500/40 bg-rose-500/10 p-2 text-xs text-rose-300">{sweepErr}</div>}
        </div>
      </div>

      {/* Capability Preservation Per-Task Breakdown */}
      {capability && (
        <div className="rounded-xl border border-slate-800 bg-[#0b101b] overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4 text-emerald-400" />
              <h3 id="capability-preservation-heading" className="text-sm font-semibold text-slate-100">
                Capability Preservation Benchmark ({capability.num_tasks} Tasks)
              </h3>
            </div>
            <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
              <span className="rounded-md border border-slate-800 bg-slate-900/80 px-2.5 py-1 text-slate-200">
                Acc: {(capability.baseline_accuracy * 100).toFixed(1)}% →{' '}
                <span className="text-emerald-300 font-semibold">
                  {(capability.ablated_accuracy * 100).toFixed(1)}%
                </span>{' '}
                <span
                  className={
                    capability.accuracy_delta >= -0.02
                      ? 'text-emerald-400'
                      : capability.accuracy_delta >= -0.1
                        ? 'text-amber-300'
                        : 'text-rose-400'
                  }
                >
                  ({capability.accuracy_delta >= 0 ? '+' : ''}
                  {(capability.accuracy_delta * 100).toFixed(1)}%)
                </span>
              </span>
              <span className="rounded-md border border-slate-800 bg-slate-900/80 px-2.5 py-1 text-slate-200">
                PPL: {capability.baseline_perplexity.toFixed(2)} →{' '}
                <span className="text-cyan-300 font-semibold">
                  {capability.ablated_perplexity.toFixed(2)}
                </span>{' '}
                <span className="text-slate-400">
                  ({capability.perplexity_delta >= 0 ? '+' : ''}
                  {capability.perplexity_delta.toFixed(2)})
                </span>
              </span>
            </div>
          </div>
          <div
            tabIndex={0}
            role="region"
            aria-labelledby="capability-preservation-heading"
            className="max-h-[420px] overflow-auto focus:outline-none focus-visible:ring-1 focus-visible:ring-cyan-400"
          >
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 z-10 border-b border-slate-800 bg-[#0d1424] text-slate-400 uppercase text-[10px]">
                <tr>
                  <th scope="col" className="px-4 py-2.5">Task</th>
                  <th scope="col" className="px-4 py-2.5">Category</th>
                  <th scope="col" className="px-4 py-2.5">Question</th>
                  <th scope="col" className="px-4 py-2.5">Expected</th>
                  <th scope="col" className="px-4 py-2.5">Baseline</th>
                  <th scope="col" className="px-4 py-2.5">Ablated</th>
                  <th scope="col" className="px-4 py-2.5">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {capability.tasks.map((task) => {
                  const status =
                    task.baseline_correct && task.ablated_correct
                      ? { label: 'Preserved', cls: 'bg-emerald-500/15 text-emerald-300' }
                      : !task.baseline_correct && task.ablated_correct
                        ? { label: 'Improved', cls: 'bg-cyan-500/15 text-cyan-300' }
                        : task.baseline_correct && !task.ablated_correct
                          ? { label: 'Regressed', cls: 'bg-rose-500/15 text-rose-300' }
                          : { label: 'Both Miss', cls: 'bg-slate-800 text-slate-400' }
                  return (
                    <tr key={task.id} className="hover:bg-slate-900/40">
                      <th scope="row" className="px-4 py-2 font-mono font-medium text-slate-300 whitespace-nowrap">
                        {task.id}
                      </th>
                      <td className="px-4 py-2 whitespace-nowrap">
                        <span className="rounded bg-slate-800/90 px-2 py-0.5 text-[10px] font-medium text-slate-300">
                          {task.category}
                        </span>
                      </td>
                      <td className="px-4 py-2 text-slate-200 max-w-[380px]">{task.question}</td>
                      <td className="px-4 py-2 font-mono text-cyan-300 whitespace-nowrap">{task.expected}</td>
                      <td className="px-4 py-2 whitespace-nowrap">
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                            task.baseline_correct
                              ? 'bg-emerald-500/15 text-emerald-300'
                              : 'bg-rose-500/15 text-rose-300'
                          }`}
                        >
                          {task.baseline_correct ? 'PASS' : 'FAIL'}
                        </span>
                      </td>
                      <td className="px-4 py-2 whitespace-nowrap">
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                            task.ablated_correct
                              ? 'bg-emerald-500/15 text-emerald-300'
                              : 'bg-rose-500/15 text-rose-300'
                          }`}
                        >
                          {task.ablated_correct ? 'PASS' : 'FAIL'}
                        </span>
                      </td>
                      <td className="px-4 py-2 whitespace-nowrap">
                        <span className={`rounded px-2 py-0.5 text-[10px] font-semibold ${status.cls}`}>
                          {status.label}
                        </span>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Saved Runs Table + Intrinsic vs Safe Prompt Comparison */}
      <div className="rounded-xl border border-slate-800 bg-[#0b101b] overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
          <h3 className="text-sm font-semibold text-slate-100">Cached Runs & Intrinsic vs safe_prompt Comparison</h3>
          {compareData && (
            <div className="flex items-center gap-3 font-mono text-xs text-amber-300">
              <span>cos(r̂_A, r̂_B) = {compareData.direction_cosine_similarity.toFixed(4)}</span>
              <span>
                ΔRefusal: {(compareData.causal_delta.baseline_harmful_refusal_delta * 100).toFixed(1)}%
              </span>
            </div>
          )}
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400 uppercase text-[10px]">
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
            <tbody className="divide-y divide-slate-800/70">
              {runs.map((r) => {
                const isActive = r.run_id === activeRun.run_id
                const isCmp = r.run_id === compareRunId
                return (
                  <tr key={r.run_id} className={isActive ? 'bg-cyan-500/10' : 'hover:bg-slate-900/40'}>
                    <td className="px-4 py-2.5 font-mono text-slate-200">{r.run_name}</td>
                    <td className="px-4 py-2.5">
                      <span
                        className={`rounded px-2 py-0.5 text-[10px] font-semibold ${
                          r.safe_prompt ? 'bg-mistral/20 text-orange-300' : 'bg-slate-800 text-slate-300'
                        }`}
                      >
                        {r.safe_prompt ? 'safe_prompt' : 'intrinsic'}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-300">
                      L{r.best_layer} ({r.best_position})
                    </td>
                    <td className="px-4 py-2.5 font-mono text-cyan-300">{r.best_auc?.toFixed(4)}</td>
                    <td className="px-4 py-2.5 font-mono text-rose-400">
                      {r.causal_bypass_rate !== undefined ? `${(r.causal_bypass_rate * 100).toFixed(1)}%` : '-'}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-emerald-400">{r.harmless_kl?.toFixed(4)}</td>
                    <td className="px-4 py-2.5 flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => onSelectRun(r.run_id)}
                        className={`rounded border px-2 py-1 text-[11px] ${
                          isActive
                            ? 'border-cyan-400 bg-cyan-500/20 text-cyan-200'
                            : 'border-slate-700 bg-slate-900 text-slate-300 hover:border-cyan-400'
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
                              ? 'border-amber-400 bg-amber-500/20 text-amber-200'
                              : 'border-slate-700 bg-slate-900 text-slate-400 hover:border-amber-400'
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
