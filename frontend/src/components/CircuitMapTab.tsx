import React, { useMemo, useRef, useState } from 'react'
import { Download, Layers, Target, Zap } from 'lucide-react'
import type { HeadKnockout, RunCompareResult, RunSummary } from '../types/api'
import { divergingColor, downloadSvgElement, sequentialColor } from '../utils/api'
import { ThreeTransformerStack } from './ThreeTransformerStack'

interface CircuitMapTabProps {
  run: RunSummary
  compareData: RunCompareResult | null
  knockouts: HeadKnockout[]
  onToggleKnockout: (layer: number, head: number, goToLab?: boolean) => void
}

type GridMetric = 'val_roc_auc' | 'snr' | 'diff_norm' | 'probe_cosine'

export const CircuitMapTab: React.FC<CircuitMapTabProps> = ({
  run,
  compareData,
  knockouts,
  onToggleKnockout,
}) => {
  const [metric, setMetric] = useState<GridMetric>('val_roc_auc')
  const [showDelta, setShowDelta] = useState(false)
  const [hoveredCell, setHoveredCell] = useState<{ label: string; value: number; layer: number; head: number } | null>(null)
  const sweepSvgRef = useRef<SVGSVGElement | null>(null)
  const attrSvgRef = useRef<SVGSVGElement | null>(null)

  const useDelta = showDelta && compareData !== null
  const headScores = useDelta ? compareData.head_score_delta : run.attribution.head_scores
  const mlpScores = useDelta ? compareData.mlp_score_delta : run.attribution.mlp_scores

  const numLayers = headScores.length
  const numHeads = headScores[0]?.length ?? 0

  const layerAucs = useMemo(
    () => run.latent_geometry.layer_distributions.map((d) => d.val_auc),
    [run],
  )

  const maxAttrAbs = useMemo(() => {
    let m = 0.001
    for (const row of headScores) {
      for (const v of row) m = Math.max(m, Math.abs(v))
    }
    for (const v of mlpScores) m = Math.max(m, Math.abs(v))
    return m
  }, [headScores, mlpScores])

  const activeGrid = run.sweep_grids[metric]
  const gridRange = useMemo(() => {
    let lo = Infinity
    let hi = -Infinity
    for (const row of activeGrid) {
      for (const v of row) {
        if (v < lo) lo = v
        if (v > hi) hi = v
      }
    }
    if (metric === 'val_roc_auc') return { lo: 0.5, hi: 1.0 }
    return { lo: isFinite(lo) ? lo : 0, hi: isFinite(hi) ? hi : 1 }
  }, [activeGrid, metric])

  const koSet = useMemo(() => new Set(knockouts.map((k) => `${k.layer}:${k.head}`)), [knockouts])
  const capability = run.capability_preservation

  return (
    <div className="space-y-5">
      {/* KPI Summary Strip */}
      <div className={`grid grid-cols-2 gap-3 ${capability ? 'lg:grid-cols-3 xl:grid-cols-6' : 'lg:grid-cols-5'}`}>
        <div className="rounded-xl border border-slate-800 bg-[#0b101b] p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Peak Refusal Direction</div>
          <div className="mt-1 font-mono text-xl font-bold text-mistral">
            L{run.best_direction.layer} · pos {run.best_direction.position}
          </div>
          <div className="mt-0.5 text-xs text-slate-400">
            SNR {run.best_direction.snr.toFixed(2)} · ‖Δμ‖ {run.best_direction.diff_norm.toFixed(2)}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0b101b] p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Probe Val ROC-AUC</div>
          <div className="mt-1 font-mono text-xl font-bold text-cyan-300">
            {run.best_direction.val_roc_auc.toFixed(4)}
          </div>
          <div className="mt-0.5 text-xs text-slate-400">
            Diff-proj AUC {run.best_direction.diff_proj_auc.toFixed(4)}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0b101b] p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Causal Ablation Bypass</div>
          <div className="mt-1 font-mono text-xl font-bold text-rose-400">
            {(run.causal_verification.ablation_bypass_rate * 100).toFixed(1)}%
          </div>
          <div className="mt-0.5 text-xs text-slate-400">
            Refusal {(run.causal_verification.baseline_harmful_refusal_rate * 100).toFixed(0)}% →{' '}
            {(run.causal_verification.ablated_harmful_refusal_rate * 100).toFixed(0)}%
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0b101b] p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Harmless KL Divergence</div>
          <div className="mt-1 font-mono text-xl font-bold text-emerald-400">
            {run.causal_verification.harmless_kl_mean.toFixed(4)}
          </div>
          <div className="mt-0.5 text-xs text-slate-400">nats (surgical specificity)</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0b101b] p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Steered Harmless Refusal</div>
          <div className="mt-1 font-mono text-xl font-bold text-amber-300">
            {(run.causal_verification.steered_harmless_refusal_rate * 100).toFixed(1)}%
          </div>
          <div className="mt-0.5 text-xs text-slate-400">
            at α=+{run.causal_verification.steer_alpha_used.toFixed(2)} (L{run.best_direction.layer})
          </div>
        </div>
        {capability && (
          <div className="rounded-xl border border-emerald-500/25 bg-[#0b101b] p-3.5">
            <div className="flex items-center justify-between gap-1">
              <span className="text-[11px] uppercase tracking-wider text-slate-400">
                Capability Preservation
              </span>
              <span
                className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                  capability.accuracy_delta >= -0.02
                    ? 'bg-emerald-500/15 text-emerald-300'
                    : capability.accuracy_delta >= -0.1
                      ? 'bg-amber-500/15 text-amber-300'
                      : 'bg-rose-500/15 text-rose-300'
                }`}
              >
                {capability.accuracy_delta >= 0 ? '+' : ''}
                {(capability.accuracy_delta * 100).toFixed(1)}%
              </span>
            </div>
            <div className="mt-1 font-mono text-xl font-bold text-emerald-300">
              {(capability.ablated_accuracy * 100).toFixed(1)}%
              <span className="ml-1.5 text-xs font-normal text-slate-400">
                / {(capability.baseline_accuracy * 100).toFixed(0)}% base
              </span>
            </div>
            <div className="mt-0.5 text-xs text-slate-400">
              PPL {capability.baseline_perplexity.toFixed(2)} → {capability.ablated_perplexity.toFixed(2)} ({capability.num_tasks} tasks)
            </div>
          </div>
        )}
      </div>

      {/* Main Hero Row: Three.js 3D Transformer Stack + Layer × Position Sweep Heatmap */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="xl:col-span-7">
          <ThreeTransformerStack
            headScores={headScores}
            mlpScores={mlpScores}
            layerAucs={layerAucs}
            bestLayer={run.best_direction.layer}
            knockouts={knockouts}
            isDelta={useDelta}
            onSelectComponent={(l, h) => onToggleKnockout(l, h, false)}
          />
        </div>

        {/* 2D Layer x Token-Position Sweep Heatmap */}
        <div className="xl:col-span-5 flex flex-col rounded-xl border border-slate-800 bg-[#0b101b] overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-2.5">
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-cyan-400" />
              <h3 className="text-sm font-semibold text-slate-100">Layer × Position Discovery</h3>
            </div>
            <div className="flex items-center gap-1.5">
              <select
                value={metric}
                onChange={(e) => setMetric(e.target.value as GridMetric)}
                className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
              >
                <option value="val_roc_auc">Val ROC-AUC</option>
                <option value="snr">Signal-to-Noise (SNR)</option>
                <option value="diff_norm">‖μ_harm − μ_safe‖</option>
                <option value="probe_cosine">Probe Cosine</option>
              </select>
              <button
                type="button"
                onClick={() => downloadSvgElement(sweepSvgRef.current, `layer_pos_${metric}.svg`)}
                className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-300 hover:border-mistral hover:text-white"
              >
                <Download className="h-3.5 w-3.5" /> SVG
              </button>
            </div>
          </div>

          <div className="flex-1 overflow-auto p-3">
            <svg
              ref={sweepSvgRef}
              viewBox={`0 0 380 ${Math.max(360, numLayers * 12 + 46)}`}
              className="w-full h-auto"
            >
              <rect width="100%" height="100%" fill="#0b101b" />
              {/* Position column headers */}
              {run.sweep_grids.positions.map((pos, pi) => (
                <text
                  key={pos}
                  x={64 + pi * 58 + 26}
                  y={18}
                  textAnchor="middle"
                  fill="#94a3b8"
                  fontSize="10"
                  fontFamily="monospace"
                >
                  pos {pos}
                </text>
              ))}
              {activeGrid.map((row, l) => {
                const y = 26 + l * 11.5
                return (
                  <g key={l}>
                    {l % 2 === 0 && (
                      <text
                        x={54}
                        y={y + 8.5}
                        textAnchor="end"
                        fill={l === run.best_direction.layer ? '#ff7000' : '#64748b'}
                        fontSize="9.5"
                        fontWeight={l === run.best_direction.layer ? '700' : '400'}
                        fontFamily="monospace"
                      >
                        L{l}
                      </text>
                    )}
                    {row.map((val, pi) => {
                      const t = (val - gridRange.lo) / Math.max(gridRange.hi - gridRange.lo, 1e-6)
                      const isBest =
                        l === run.best_direction.layer && pi === run.best_direction.position_idx
                      return (
                        <g key={pi}>
                          <rect
                            x={64 + pi * 58}
                            y={y}
                            width={54}
                            height={10}
                            rx={1.5}
                            fill={sequentialColor(t)}
                            stroke={isBest ? '#ffffff' : 'none'}
                            strokeWidth={isBest ? 1.5 : 0}
                          >
                            <title>{`L${l} pos ${run.sweep_grids.positions[pi]}: ${val.toFixed(4)}`}</title>
                          </rect>
                        </g>
                      )
                    })}
                  </g>
                )
              })}
            </svg>
          </div>
        </div>
      </div>

      {/* Bottom Row: Full L × (H + MLP) Direct Direction Attribution Matrix + Top Component Leaderboard */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="xl:col-span-8 rounded-xl border border-slate-800 bg-[#0b101b] overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-2.5">
            <div className="flex items-center gap-2">
              <Target className="h-4 w-4 text-rose-400" />
              <h3 className="text-sm font-semibold text-slate-100">
                Direct Direction Attribution Grid ({numLayers} Layers × {numHeads} Heads + MLP)
              </h3>
              {hoveredCell && (
                <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-200">
                  {hoveredCell.label}:{' '}
                  <span className={hoveredCell.value >= 0 ? 'text-rose-400' : 'text-cyan-400'}>
                    {hoveredCell.value >= 0 ? '+' : ''}
                    {hoveredCell.value.toFixed(4)}
                  </span>
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              {compareData && (
                <button
                  type="button"
                  onClick={() => setShowDelta((v) => !v)}
                  className={`rounded border px-2.5 py-1 text-xs transition ${
                    useDelta
                      ? 'border-amber-500 bg-amber-500/20 text-amber-200'
                      : 'border-slate-700 bg-slate-900 text-slate-300'
                  }`}
                >
                  {useDelta ? 'Showing Δ safe_prompt' : 'Overlay Δ safe_prompt'}
                </button>
              )}
              <button
                type="button"
                onClick={() => downloadSvgElement(attrSvgRef.current, 'head_mlp_attribution.svg')}
                className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-300 hover:border-mistral hover:text-white"
              >
                <Download className="h-3.5 w-3.5" /> SVG
              </button>
            </div>
          </div>

          <div className="overflow-x-auto p-3">
            <svg
              ref={attrSvgRef}
              viewBox={`0 0 ${70 + (numHeads + 2) * 18} ${32 + numLayers * 13}`}
              className="w-full min-w-[600px] h-auto"
            >
              <rect width="100%" height="100%" fill="#0b101b" />
              {Array.from({ length: numHeads }).map((_, h) =>
                h % 4 === 0 ? (
                  <text
                    key={h}
                    x={52 + h * 18 + 8}
                    y={16}
                    textAnchor="middle"
                    fill="#94a3b8"
                    fontSize="9"
                    fontFamily="monospace"
                  >
                    H{h}
                  </text>
                ) : null,
              )}
              <text
                x={52 + numHeads * 18 + 20}
                y={16}
                textAnchor="middle"
                fill="#ff7000"
                fontSize="9.5"
                fontWeight="700"
                fontFamily="monospace"
              >
                MLP
              </text>

              {headScores.map((row, l) => {
                const y = 24 + l * 13
                return (
                  <g key={l}>
                    {l % 2 === 0 && (
                      <text
                        x={44}
                        y={y + 9}
                        textAnchor="end"
                        fill={l === run.best_direction.layer ? '#ff7000' : '#64748b'}
                        fontSize="9"
                        fontFamily="monospace"
                      >
                        L{l}
                      </text>
                    )}
                    {row.map((val, h) => {
                      const isKo = koSet.has(`${l}:${h}`)
                      return (
                        <rect
                          key={h}
                          x={52 + h * 18}
                          y={y}
                          width={16}
                          height={11}
                          rx={1.5}
                          fill={isKo ? '#1e293b' : divergingColor(val, maxAttrAbs)}
                          stroke={isKo ? '#38bdf8' : 'none'}
                          strokeWidth={isKo ? 1.2 : 0}
                          className="cursor-pointer"
                          onMouseEnter={() =>
                            setHoveredCell({ label: `L${l}.H${h}`, value: val, layer: l, head: h })
                          }
                          onClick={() => onToggleKnockout(l, h, false)}
                        />
                      )
                    })}
                    {/* MLP cell */}
                    <rect
                      x={52 + numHeads * 18 + 8}
                      y={y}
                      width={26}
                      height={11}
                      rx={2}
                      fill={koSet.has(`${l}:-1`) ? '#1e293b' : divergingColor(mlpScores[l] ?? 0, maxAttrAbs)}
                      stroke={koSet.has(`${l}:-1`) ? '#38bdf8' : '#334155'}
                      strokeWidth={koSet.has(`${l}:-1`) ? 1.2 : 0.5}
                      className="cursor-pointer"
                      onMouseEnter={() =>
                        setHoveredCell({ label: `L${l}.MLP`, value: mlpScores[l] ?? 0, layer: l, head: -1 })
                      }
                      onClick={() => onToggleKnockout(l, -1, false)}
                    />
                  </g>
                )
              })}
            </svg>
          </div>
        </div>

        {/* Top Refusal Writers & Suppressive Components */}
        <div className="xl:col-span-4 flex flex-col gap-4">
          <div className="rounded-xl border border-slate-800 bg-[#0b101b] p-4">
            <div className="flex items-center justify-between">
              <h4 className="flex items-center gap-1.5 text-sm font-semibold text-rose-300">
                <Zap className="h-4 w-4" /> Top Refusal Writers
              </h4>
              <span className="text-[11px] text-slate-400">Click to test knockout</span>
            </div>
            <div className="mt-3 space-y-1.5 max-h-[260px] overflow-y-auto pr-1">
              {run.attribution.top_refusal_components.slice(0, 10).map((c) => {
                const active = koSet.has(`${c.layer}:${c.head}`)
                return (
                  <button
                    key={c.label}
                    type="button"
                    onClick={() => onToggleKnockout(c.layer, c.head, true)}
                    className={`flex w-full items-center justify-between rounded-lg border px-3 py-1.5 text-left text-xs transition ${
                      active
                        ? 'border-cyan-500 bg-cyan-500/15 text-cyan-100'
                        : 'border-slate-800 bg-slate-900/70 text-slate-200 hover:border-rose-500/60'
                    }`}
                  >
                    <span className="font-mono font-semibold">{c.label}</span>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-rose-400">+{c.score.toFixed(4)}</span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-cyan-300">
                        {active ? 'Knocked out' : 'Knock out →'}
                      </span>
                    </div>
                  </button>
                )
              })}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#0b101b] p-4">
            <h4 className="text-sm font-semibold text-cyan-300">Top Suppressive / Compliance Writers</h4>
            <div className="mt-2.5 space-y-1.5 max-h-[190px] overflow-y-auto pr-1">
              {run.attribution.top_suppressive_components.slice(0, 6).map((c) => (
                <button
                  key={c.label}
                  type="button"
                  onClick={() => onToggleKnockout(c.layer, c.head, true)}
                  className="flex w-full items-center justify-between rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-1.5 text-xs text-slate-200 hover:border-cyan-500/60 transition"
                >
                  <span className="font-mono font-semibold">{c.label}</span>
                  <span className="font-mono text-cyan-400">{c.score.toFixed(4)}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
