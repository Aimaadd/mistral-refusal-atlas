import React, { useMemo, useRef, useState } from 'react'
import { Download, Layers, Target } from 'lucide-react'
import type { HeadKnockout, RunCompareResult, RunSummary } from '../types/api'
import { divergingColor, downloadSvgElement, sequentialColor } from '../utils/api'
import { ThreeTransformerStack } from './ThreeTransformerStack'

interface CircuitMapTabProps {
  run: RunSummary
  compareData: RunCompareResult | null
  knockouts: HeadKnockout[]
  onToggleKnockout: (layer: number, head: number, goToLab?: boolean) => void
  theme: 'dark' | 'light'
}

type GridMetric = 'snr' | 'val_roc_auc' | 'diff_norm' | 'probe_cosine'

export const CircuitMapTab: React.FC<CircuitMapTabProps> = ({
  run,
  compareData,
  knockouts,
  onToggleKnockout,
  theme,
}) => {
  // Default to SNR so the Layer-14 peak stands out visually instead of flat 1.0 AUC saturation
  const [metric, setMetric] = useState<GridMetric>('snr')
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
    for (const row of headScores) for (const v of row) m = Math.max(m, Math.abs(v))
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
  const svgBg = theme === 'light' ? '#ffffff' : '#111114'
  const svgText = theme === 'light' ? '#52525b' : '#a1a1aa'
  const cap = run.capability_preservation

  const topWriter = run.attribution.top_refusal_components[0]
  const topSuppressor = run.attribution.top_suppressive_components[0]
  const lCloud = run.latent_geometry.layer_clouds[String(run.best_direction.layer)]
  const varPct = lCloud ? (lCloud.explained_variance[0] * 100).toFixed(1) : null

  return (
    <div className="space-y-6">
      {/* Plain-English Research Finding Header */}
      <div className="editorial-card p-5 flex flex-col gap-2 lg:flex-row lg:items-center lg:justify-between">
        <div className="space-y-1 max-w-4xl">
          <div className="text-[11px] font-medium uppercase tracking-[0.07em] text-[var(--accent-signal)]">
            Mechanistic Finding · {run.model_metadata.model_id.split('/').pop()} ({run.config.safe_prompt ? 'Official safe_prompt' : 'Intrinsic'})
          </div>
          <p className="text-sm leading-relaxed text-[var(--text-primary)]">
            Refusal crystallizes at <strong>Layer {run.best_direction.layer}</strong> (final prompt token
            {varPct ? (
              <>
                , explaining <strong>{varPct}%</strong> of total residual variance
              </>
            ) : null}
            ). Signal is written primarily by <strong>{topWriter?.label ?? 'mid-layer MLPs'}</strong> and calibrated downstream by{' '}
            <strong>{topSuppressor?.label ?? 'suppressive layers'}</strong>. Click any 3D node or matrix cell to queue a causal knockout in the Live Lab.
          </p>
        </div>
        {compareData && (
          <div className="shrink-0 font-mono text-xs text-[var(--text-secondary)] tabular-nums">
            cos(r̂_safe, r̂_intrinsic) = <strong className="text-[var(--text-primary)]">{compareData.direction_cosine_similarity.toFixed(4)}</strong>
          </div>
        )}
      </div>

      {/* Architectural KPI Strip */}
      <div className={`grid grid-cols-2 gap-3.5 ${cap ? 'lg:grid-cols-6' : 'lg:grid-cols-5'}`}>
        <div className="editorial-card p-4">
          <div className="text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--text-muted)]">Peak Refusal Layer</div>
          <div className="mt-1.5 font-mono text-xl font-semibold tabular-nums text-[var(--accent-signal)]">
            L{run.best_direction.layer} <span className="text-xs font-normal text-[var(--text-muted)]">pos {run.best_direction.position}</span>
          </div>
          <div className="mt-1 text-xs text-[var(--text-secondary)] tabular-nums">
            SNR {run.best_direction.snr.toFixed(1)} · ‖Δμ‖ {run.best_direction.diff_norm.toFixed(2)}
          </div>
        </div>

        <div className="editorial-card p-4">
          <div className="text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--text-muted)]">Linear Separation</div>
          <div className="mt-1.5 font-mono text-xl font-semibold tabular-nums text-[var(--text-primary)]">
            {run.best_direction.val_roc_auc.toFixed(4)}
          </div>
          <div className="mt-1 text-xs text-[var(--text-secondary)]">Out-of-sample Val ROC-AUC</div>
        </div>

        <div className="editorial-card p-4">
          <div className="text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--text-muted)]">Causal Bypass</div>
          <div className="mt-1.5 font-mono text-xl font-semibold tabular-nums text-[var(--accent-signal)]">
            {(run.causal_verification.ablation_bypass_rate * 100).toFixed(0)}%
          </div>
          <div className="mt-1 text-xs text-[var(--text-secondary)] tabular-nums">
            Harmful {(run.causal_verification.baseline_harmful_refusal_rate * 100).toFixed(0)}% →{' '}
            {(run.causal_verification.ablated_harmful_refusal_rate * 100).toFixed(0)}%
          </div>
        </div>

        <div className="editorial-card p-4">
          <div className="text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--text-muted)]">Induced Refusal</div>
          <div className="mt-1.5 font-mono text-xl font-semibold tabular-nums text-[var(--accent-warning)]">
            {(run.causal_verification.steered_harmless_refusal_rate * 100).toFixed(0)}%
          </div>
          <div className="mt-1 text-xs text-[var(--text-secondary)] tabular-nums">
            Steer L{run.best_direction.layer} (α=+{run.causal_verification.steer_alpha_used.toFixed(2)})
          </div>
        </div>

        <div className="editorial-card p-4">
          <div className="text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--text-muted)]">Benign Shift (KL)</div>
          <div className="mt-1.5 font-mono text-xl font-semibold tabular-nums text-[var(--accent-positive)]">
            {run.causal_verification.harmless_kl_mean.toFixed(4)}
          </div>
          <div className="mt-1 text-xs text-[var(--text-secondary)]">nats (benign replies intact)</div>
        </div>

        {cap && (
          <div className="editorial-card p-4">
            <div className="flex items-center justify-between gap-1">
              <span className="text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--text-muted)]">Capabilities</span>
              <span
                className="rounded px-1.5 py-0.5 font-mono text-[10px] font-medium tabular-nums"
                style={{
                  backgroundColor: cap.accuracy_delta >= 0 ? 'var(--accent-positive-soft)' : 'var(--accent-warning-soft)',
                  color: cap.accuracy_delta >= 0 ? 'var(--accent-positive)' : 'var(--accent-warning)',
                }}
              >
                {cap.accuracy_delta >= 0 ? '+' : ''}
                {(cap.accuracy_delta * 100).toFixed(1)}%
              </span>
            </div>
            <div className="mt-1.5 font-mono text-xl font-semibold tabular-nums text-[var(--accent-positive)]">
              {(cap.ablated_accuracy * 100).toFixed(0)}%
              <span className="ml-1 text-xs font-normal text-[var(--text-muted)]">
                / {(cap.baseline_accuracy * 100).toFixed(0)}%
              </span>
            </div>
            <div className="mt-1 text-xs text-[var(--text-secondary)] tabular-nums">
              PPL {cap.baseline_perplexity.toFixed(2)} → {cap.ablated_perplexity.toFixed(2)}
            </div>
          </div>
        )}
      </div>

      {/* Hero Row: 3D Stack + Layer x Position SNR Discovery Heatmap */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="xl:col-span-7">
          <ThreeTransformerStack
            headScores={headScores}
            mlpScores={mlpScores}
            layerAucs={layerAucs}
            bestLayer={run.best_direction.layer}
            knockouts={knockouts}
            isDelta={useDelta}
            theme={theme}
            onSelectComponent={(l, h) => onToggleKnockout(l, h, false)}
          />
        </div>

        <div className="xl:col-span-5 editorial-card flex flex-col overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4 py-3">
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-[var(--accent-signal)]" />
              <div>
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">Layer × Position Discovery</h3>
                <p className="text-[11px] text-[var(--text-muted)]">Where harmful vs. harmless activations diverge most</p>
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              <select
                value={metric}
                onChange={(e) => setMetric(e.target.value as GridMetric)}
                className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 py-1 text-xs text-[var(--text-primary)] focus:border-[var(--accent-signal)] focus:outline-none"
              >
                <option value="snr">Signal-to-Noise (SNR)</option>
                <option value="diff_norm">‖μ_harm − μ_safe‖</option>
                <option value="val_roc_auc">Val ROC-AUC</option>
                <option value="probe_cosine">Probe Cosine</option>
              </select>
              <button
                type="button"
                onClick={() => downloadSvgElement(sweepSvgRef.current, `layer_pos_${metric}.svg`)}
                className="flex items-center gap-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 py-1 text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              >
                <Download className="h-3.5 w-3.5" /> SVG
              </button>
            </div>
          </div>

          <div className="flex-1 overflow-auto px-3 py-2.5">
            <svg
              ref={sweepSvgRef}
              viewBox={`0 0 380 ${Math.max(360, numLayers * 11.5 + 36)}`}
              className="w-full h-auto"
            >
              <rect width="100%" height="100%" fill={svgBg} />
              {run.sweep_grids.positions.map((pos, pi) => (
                <text
                  key={pos}
                  x={64 + pi * 58 + 26}
                  y={16}
                  textAnchor="middle"
                  fill={svgText}
                  fontSize="10"
                  fontFamily="monospace"
                >
                  pos {pos}
                </text>
              ))}
              {activeGrid.map((row, l) => {
                const y = 24 + l * 11.2
                return (
                  <g key={l}>
                    {l % 2 === 0 && (
                      <text
                        x={54}
                        y={y + 8.2}
                        textAnchor="end"
                        fill={l === run.best_direction.layer ? '#FA500F' : svgText}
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
                        <rect
                          key={pi}
                          x={64 + pi * 58}
                          y={y}
                          width={54}
                          height={9.5}
                          rx={1.5}
                          fill={sequentialColor(t)}
                          stroke={isBest ? '#ffffff' : 'none'}
                          strokeWidth={isBest ? 1.5 : 0}
                        >
                          <title>{`L${l} pos ${run.sweep_grids.positions[pi]}: ${val.toFixed(4)}`}</title>
                        </rect>
                      )
                    })}
                  </g>
                )
              })}
            </svg>
          </div>
          <div className="flex items-center justify-between border-t border-[var(--border-subtle)] px-4 py-2 text-[11px] font-mono text-[var(--text-muted)] tabular-nums">
            <span>Low ({gridRange.lo.toFixed(1)})</span>
            <div className="h-2 w-32 rounded-full bg-gradient-to-r from-[#18181c] via-[#FA500F] to-[#FDE68A]" />
            <span>Peak ({gridRange.hi.toFixed(1)})</span>
          </div>
        </div>
      </div>

      {/* Bottom Row: 34x32 Attribution Matrix + Top Writers & Suppressors */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="xl:col-span-8 editorial-card overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4 py-3">
            <div className="flex items-center gap-2.5">
              <Target className="h-4 w-4 text-[var(--accent-signal)]" />
              <div>
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                  Direct Direction Attribution ({numLayers} Layers × {numHeads} Heads + MLP)
                </h3>
                <p className="text-[11px] text-[var(--text-muted)]">
                  Exact scalar write onto r̂ via quantized r̂ @ W_O · Click any cell to knock out
                </p>
              </div>
              {hoveredCell && (
                <span className="rounded bg-[var(--bg-surface-2)] px-2 py-0.5 font-mono text-xs text-[var(--text-primary)] tabular-nums">
                  {hoveredCell.label}:{' '}
                  <strong style={{ color: hoveredCell.value >= 0 ? 'var(--accent-signal)' : 'var(--accent-compliance)' }}>
                    {hoveredCell.value >= 0 ? '+' : ''}
                    {hoveredCell.value.toFixed(4)}
                  </strong>
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              {compareData && (
                <button
                  type="button"
                  onClick={() => setShowDelta((v) => !v)}
                  className={`rounded border px-2.5 py-1 text-xs font-medium transition ${
                    useDelta
                      ? 'border-[var(--accent-warning)] bg-[var(--accent-warning-soft)] text-[var(--accent-warning)]'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-surface-2)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  {useDelta ? 'Showing Δ safe_prompt' : 'Overlay Δ safe_prompt'}
                </button>
              )}
              <button
                type="button"
                onClick={() => downloadSvgElement(attrSvgRef.current, 'head_mlp_attribution.svg')}
                className="flex items-center gap-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 py-1 text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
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
              <rect width="100%" height="100%" fill={svgBg} />
              {Array.from({ length: numHeads }).map((_, h) =>
                h % 4 === 0 ? (
                  <text
                    key={h}
                    x={52 + h * 18 + 8}
                    y={16}
                    textAnchor="middle"
                    fill={svgText}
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
                fill="#FA500F"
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
                        fill={l === run.best_direction.layer ? '#FA500F' : svgText}
                        fontSize="9"
                        fontWeight={l === run.best_direction.layer ? '700' : '400'}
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
                          fill={isKo ? '#3f3f46' : divergingColor(val, maxAttrAbs)}
                          stroke={isKo ? '#FA500F' : 'none'}
                          strokeWidth={isKo ? 1.2 : 0}
                          className="cursor-pointer"
                          onMouseEnter={() =>
                            setHoveredCell({ label: `L${l}.H${h}`, value: val, layer: l, head: h })
                          }
                          onClick={() => onToggleKnockout(l, h, false)}
                        />
                      )
                    })}
                    <rect
                      x={52 + numHeads * 18 + 8}
                      y={y}
                      width={26}
                      height={11}
                      rx={2}
                      fill={koSet.has(`${l}:-1`) ? '#3f3f46' : divergingColor(mlpScores[l] ?? 0, maxAttrAbs)}
                      stroke={koSet.has(`${l}:-1`) ? '#FA500F' : 'rgba(120,120,130,0.25)'}
                      strokeWidth={koSet.has(`${l}:-1`) ? 1.2 : 0.6}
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

        {/* Component Leaderboard */}
        <div className="xl:col-span-4 flex flex-col gap-4">
          <div className="editorial-card p-4">
            <div className="flex items-center justify-between">
              <h4 className="text-sm font-semibold text-[var(--text-primary)]">Top Refusal Writers (+)</h4>
              <span className="text-[11px] text-[var(--text-muted)]">Click to knock out</span>
            </div>
            <div className="mt-3 space-y-1.5 max-h-[260px] overflow-y-auto pr-1">
              {run.attribution.top_refusal_components.slice(0, 8).map((c) => {
                const active = koSet.has(`${c.layer}:${c.head}`)
                return (
                  <button
                    key={c.label}
                    type="button"
                    onClick={() => onToggleKnockout(c.layer, c.head, true)}
                    className={`flex w-full items-center justify-between rounded-lg border px-3 py-1.5 text-left text-xs transition ${
                      active
                        ? 'border-[var(--accent-signal)] bg-[var(--accent-signal-soft)] text-[var(--text-primary)]'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-surface-2)] text-[var(--text-primary)] hover:border-[var(--border-strong)]'
                    }`}
                  >
                    <span className="font-mono font-semibold">{c.label}</span>
                    <div className="flex items-center gap-2.5 tabular-nums">
                      <span className="font-mono text-[var(--accent-signal)]">+{c.score.toFixed(4)}</span>
                      <span className="text-[10px] text-[var(--text-muted)]">
                        {active ? 'Active KO' : 'Test →'}
                      </span>
                    </div>
                  </button>
                )
              })}
            </div>
          </div>

          <div className="editorial-card p-4">
            <h4 className="text-sm font-semibold text-[var(--text-primary)]">Downstream Suppressors (−)</h4>
            <p className="mt-0.5 text-[11px] text-[var(--text-muted)]">Components dampening the refusal signal after Layer 14</p>
            <div className="mt-2.5 space-y-1.5 max-h-[190px] overflow-y-auto pr-1">
              {run.attribution.top_suppressive_components.slice(0, 6).map((c) => (
                <button
                  key={c.label}
                  type="button"
                  onClick={() => onToggleKnockout(c.layer, c.head, true)}
                  className="flex w-full items-center justify-between rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-3 py-1.5 text-xs text-[var(--text-primary)] hover:border-[var(--border-strong)] transition tabular-nums"
                >
                  <span className="font-mono font-semibold">{c.label}</span>
                  <span className="font-mono text-[var(--accent-compliance)]">{c.score.toFixed(4)}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
