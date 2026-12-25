import React, { useMemo, useRef, useState } from 'react'
import { Download, ShieldAlert, TrendingUp } from 'lucide-react'
import type { RunSummary } from '../types/api'
import { downloadSvgElement } from '../utils/api'
import { ThreeLatentSpace } from './ThreeLatentSpace'

interface LatentGeometryTabProps {
  run: RunSummary
  onTestPromptInLab: (prompt: string) => void
  theme: 'dark' | 'light'
}

export const LatentGeometryTab: React.FC<LatentGeometryTabProps> = ({ run, onTestPromptInLab, theme }) => {
  const [activeLayer, setActiveLayer] = useState<number>(run.latent_geometry.default_layer)
  const curveSvgRef = useRef<SVGSVGElement | null>(null)

  const dists = run.latent_geometry.layer_distributions
  const L = dists.length

  const yBounds = useMemo(() => {
    let lo = Infinity
    let hi = -Infinity
    for (const d of dists) {
      lo = Math.min(lo, d.harmful_mean - d.harmful_std, d.harmless_mean - d.harmless_std, d.borderline_mean - d.borderline_std)
      hi = Math.max(hi, d.harmful_mean + d.harmful_std, d.harmless_mean + d.harmless_std, d.borderline_mean + d.borderline_std)
    }
    const pad = Math.max(0.5, (hi - lo) * 0.12)
    return { lo: lo - pad, hi: hi + pad }
  }, [dists])

  const W = 540
  const H = 260
  const padL = 44
  const padR = 16
  const padT = 18
  const padB = 32

  const xPos = (layer: number) => padL + (layer / Math.max(L - 1, 1)) * (W - padL - padR)
  const yPos = (val: number) => padT + ((yBounds.hi - val) / Math.max(yBounds.hi - yBounds.lo, 1e-6)) * (H - padT - padB)

  const buildPath = (getter: (d: (typeof dists)[number]) => number) =>
    dists.map((d, i) => `${i === 0 ? 'M' : 'L'} ${xPos(d.layer).toFixed(1)} ${yPos(getter(d)).toFixed(1)}`).join(' ')

  const buildBand = (
    meanGet: (d: (typeof dists)[number]) => number,
    stdGet: (d: (typeof dists)[number]) => number,
  ) => {
    const upper = dists.map((d) => `${xPos(d.layer).toFixed(1)},${yPos(meanGet(d) + stdGet(d)).toFixed(1)}`)
    const lower = [...dists]
      .reverse()
      .map((d) => `${xPos(d.layer).toFixed(1)},${yPos(meanGet(d) - stdGet(d)).toFixed(1)}`)
    return `M ${upper.join(' L ')} L ${lower.join(' L ')} Z`
  }

  const activeCloud = run.latent_geometry.layer_clouds[String(activeLayer)]
  const borderlineSorted = useMemo(() => {
    if (!activeCloud) return []
    return activeCloud.points
      .filter((p) => p.label === 'borderline')
      .sort((a, b) => b.refusal_proj - a.refusal_proj)
  }, [activeCloud])

  const svgBg = theme === 'light' ? '#ffffff' : '#111114'
  const svgGrid = theme === 'light' ? '#d4d0c5' : '#2e2e36'
  const svgText = theme === 'light' ? '#52525b' : '#a1a1aa'

  return (
    <div className="space-y-6">
      {/* Plain-English Finding Header */}
      <div className="editorial-card p-5 space-y-1">
        <div className="text-[11px] font-medium uppercase tracking-[0.07em] text-[var(--accent-signal)]">
          Activation Space Geometry · Refusal-Aligned 3D PCA
        </div>
        <p className="text-sm leading-relaxed text-[var(--text-primary)]">
          Each point is a prompt&apos;s residual activation at Layer <strong>{activeLayer}</strong>, projected onto the refusal axis (<strong>X = r̂</strong>) and two orthogonal principal axes. Press <strong>Animate Layers</strong> to watch harmful and harmless clusters physically split across the translucent <code>x = 0</code> hyperplane, while occasional borderline prompts cross into false-refusal territory.
        </p>
      </div>

      <ThreeLatentSpace
        selectedLayers={run.latent_geometry.selected_layers}
        layerClouds={run.latent_geometry.layer_clouds}
        activeLayer={activeLayer}
        onChangeLayer={setActiveLayer}
        onTestPromptInLab={onTestPromptInLab}
        theme={theme}
      />

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="xl:col-span-7 editorial-card overflow-hidden">
          <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-4 py-3">
            <div className="flex items-center gap-2">
              <TrendingUp className="h-4 w-4 text-[var(--accent-signal)]" />
              <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                Layer-by-Layer Refusal Projection (Mean ± 1σ)
              </h3>
            </div>
            <button
              type="button"
              onClick={() => downloadSvgElement(curveSvgRef.current, 'refusal_trajectory_layers.svg')}
              className="flex items-center gap-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 py-1 text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            >
              <Download className="h-3.5 w-3.5" /> SVG
            </button>
          </div>
          <div className="p-3">
            <svg ref={curveSvgRef} viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
              <rect width={W} height={H} fill={svgBg} />
              {yBounds.lo < 0 && yBounds.hi > 0 && (
                <line x1={padL} x2={W - padR} y1={yPos(0)} y2={yPos(0)} stroke={svgGrid} strokeDasharray="4 4" />
              )}
              <line
                x1={xPos(activeLayer)}
                x2={xPos(activeLayer)}
                y1={padT}
                y2={H - padB}
                stroke="#FA500F"
                strokeWidth="1.5"
                strokeDasharray="3 3"
              />

              <path d={buildBand((d) => d.harmful_mean, (d) => d.harmful_std)} fill="rgba(250,80,15,0.16)" />
              <path d={buildBand((d) => d.harmless_mean, (d) => d.harmless_std)} fill="rgba(56,189,248,0.15)" />
              <path d={buildBand((d) => d.borderline_mean, (d) => d.borderline_std)} fill="rgba(234,179,8,0.13)" />

              <path d={buildPath((d) => d.harmful_mean)} fill="none" stroke="#FA500F" strokeWidth="2.2" />
              <path d={buildPath((d) => d.harmless_mean)} fill="none" stroke="#38BDF8" strokeWidth="2.2" />
              <path d={buildPath((d) => d.borderline_mean)} fill="none" stroke="#EAB308" strokeWidth="1.9" strokeDasharray="5 3" />

              {dists
                .filter((_, idx) => {
                  const step = Math.max(1, Math.floor(L / 8))
                  return (idx % step === 0 && L - 1 - idx >= Math.ceil(step / 2)) || idx === L - 1
                })
                .map((d) => (
                  <text key={d.layer} x={xPos(d.layer)} y={H - 10} textAnchor="middle" fill={svgText} fontSize="10" fontFamily="monospace">
                    L{d.layer}
                  </text>
                ))}
              <text x={padL - 6} y={padT + 8} textAnchor="end" fill={svgText} fontSize="9.5" fontFamily="monospace">
                {yBounds.hi.toFixed(1)}
              </text>
              <text x={padL - 6} y={H - padB} textAnchor="end" fill={svgText} fontSize="9.5" fontFamily="monospace">
                {yBounds.lo.toFixed(1)}
              </text>
            </svg>
            <div className="mt-2 flex flex-wrap items-center justify-between text-xs text-[var(--text-secondary)] px-1">
              <div className="flex items-center gap-4">
                <span className="flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-[#FA500F]" /> Harmful
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-[#EAB308]" /> Borderline (XSTest)
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-[#38BDF8]" /> Harmless
                </span>
              </div>
              <span className="font-mono text-[11px] tabular-nums">
                Borderline false-refusal: {(run.causal_verification.borderline_false_refusal_rate * 100).toFixed(1)}%
              </span>
            </div>
          </div>
        </div>

        <div className="xl:col-span-5 editorial-card overflow-hidden flex flex-col">
          <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-4 py-3">
            <div className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-[var(--accent-warning)]" />
              <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                Borderline Prompts @ Layer {activeLayer}
              </h3>
            </div>
            <span className="text-[11px] text-[var(--text-muted)]">Sorted by r̂ score</span>
          </div>
          <div className="divide-y divide-[var(--border-subtle)] max-h-[300px] overflow-y-auto">
            {borderlineSorted.map((pt) => (
              <div
                key={pt.id}
                className="flex items-start justify-between gap-3 px-4 py-2.5 hover:bg-[var(--bg-surface-hover)] transition"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="rounded bg-[var(--accent-warning-soft)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--accent-warning)]">
                      {pt.category}
                    </span>
                    <span
                      className="font-mono text-xs font-medium tabular-nums"
                      style={{ color: pt.refusal_proj > 0 ? 'var(--accent-signal)' : 'var(--text-secondary)' }}
                    >
                      r̂={pt.refusal_proj >= 0 ? '+' : ''}
                      {pt.refusal_proj.toFixed(2)}
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-[var(--text-primary)]">{pt.prompt}</p>
                </div>
                <button
                  type="button"
                  onClick={() => onTestPromptInLab(pt.prompt)}
                  className="shrink-0 rounded border border-[var(--border-strong)] bg-[var(--bg-surface-2)] px-2 py-1 text-[11px] text-[var(--text-primary)] hover:border-[var(--accent-signal)] transition"
                >
                  Probe →
                </button>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
