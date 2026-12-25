import React, { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { Camera, Pause, Play } from 'lucide-react'
import type { LatentPoint, LayerCloud } from '../types/api'
import { downloadCanvasPng } from '../utils/api'

interface ThreeLatentSpaceProps {
  selectedLayers: number[]
  layerClouds: Record<string, LayerCloud>
  activeLayer: number
  onChangeLayer: (layer: number) => void
  onTestPromptInLab?: (prompt: string) => void
  theme?: 'dark' | 'light'
}

interface PointHover {
  x: number
  y: number
  point: LatentPoint
}

const LABEL_COLORS: Record<LatentPoint['label'], number> = {
  harmful: 0xfa500f,
  harmless: 0x38bdf8,
  borderline: 0xeab308,
}

export const ThreeLatentSpace: React.FC<ThreeLatentSpaceProps> = ({
  selectedLayers,
  layerClouds,
  activeLayer,
  onChangeLayer,
  onTestPromptInLab,
  theme = 'dark',
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null)
  const [hover, setHover] = useState<PointHover | null>(null)
  const [playing, setPlaying] = useState(false)
  const [showTrajectories, setShowTrajectories] = useState(true)

  const cloud = layerClouds[String(activeLayer)] ?? Object.values(layerClouds)[0]
  const isLight = theme === 'light'

  useEffect(() => {
    if (!playing || selectedLayers.length < 2) return
    const timer = window.setInterval(() => {
      const idx = selectedLayers.indexOf(activeLayer)
      const next = selectedLayers[(idx + 1) % selectedLayers.length]
      onChangeLayer(next)
    }, 900)
    return () => window.clearInterval(timer)
  }, [playing, activeLayer, selectedLayers, onChangeLayer])

  useEffect(() => {
    const container = containerRef.current
    if (!container || !cloud) return

    const width = container.clientWidth || 640
    const height = container.clientHeight || 440

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(isLight ? 0xf3f1eb : 0x0d0d10)

    const camera = new THREE.PerspectiveCamera(44, width / height, 0.1, 100)
    camera.position.set(2.9, 2.1, 3.3)

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    })
    renderer.setSize(width, height)
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    container.innerHTML = ''
    container.appendChild(renderer.domElement)
    rendererRef.current = renderer

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controls.autoRotate = true
    controls.autoRotateSpeed = 0.4
    controls.update()

    scene.add(new THREE.AmbientLight(0xffffff, isLight ? 1.0 : 0.85))
    const dirLight = new THREE.DirectionalLight(0xffffff, 1.1)
    dirLight.position.set(5, 7, 5)
    scene.add(dirLight)

    // Bounding wireframe
    const boxGeo = new THREE.BoxGeometry(2.6, 2.6, 2.6)
    const edges = new THREE.EdgesGeometry(boxGeo)
    const boxLines = new THREE.LineSegments(
      edges,
      new THREE.LineBasicMaterial({ color: isLight ? 0xd4d0c5 : 0x26262c }),
    )
    scene.add(boxLines)

    // Translucent Refusal Decision Plane at x = 0
    const planeGeo = new THREE.PlaneGeometry(2.6, 2.6)
    const planeMat = new THREE.MeshBasicMaterial({
      color: 0xfa500f,
      transparent: true,
      opacity: isLight ? 0.1 : 0.085,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
    const decisionPlane = new THREE.Mesh(planeGeo, planeMat)
    decisionPlane.rotation.y = Math.PI / 2
    scene.add(decisionPlane)

    // +X refusal direction arrow
    const axisArrow = new THREE.ArrowHelper(
      new THREE.Vector3(1, 0, 0),
      new THREE.Vector3(-1.35, -1.35, -1.35),
      2.7,
      0xfa500f,
      0.16,
      0.085,
    )
    scene.add(axisArrow)

    const sphereGeo = new THREE.SphereGeometry(0.055, 16, 16)
    const diamondGeo = new THREE.OctahedronGeometry(0.068, 0)
    const meshes: Array<{ mesh: THREE.Mesh; point: LatentPoint }> = []

    const scale = 1.15
    for (const pt of cloud.points) {
      const geo = pt.label === 'borderline' ? diamondGeo : sphereGeo
      const col = LABEL_COLORS[pt.label]
      const mat = new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: isLight ? 0.12 : 0.3,
        roughness: 0.3,
        metalness: 0.15,
      })
      const mesh = new THREE.Mesh(geo, mat)
      mesh.position.set(pt.x * scale, pt.y * scale, pt.z * scale)
      scene.add(mesh)
      meshes.push({ mesh, point: pt })
    }

    const lineDisposables: Array<THREE.BufferGeometry | THREE.Material> = []
    if (showTrajectories && selectedLayers.length > 1) {
      const labels: Array<LatentPoint['label']> = ['harmful', 'harmless', 'borderline']
      for (const lbl of labels) {
        const pts3: THREE.Vector3[] = []
        for (const l of selectedLayers) {
          if (l > activeLayer) break
          const lc = layerClouds[String(l)]
          if (!lc) continue
          const groupPts = lc.points.filter((p) => p.label === lbl)
          if (groupPts.length === 0) continue
          const mx = (groupPts.reduce((s, p) => s + p.x, 0) / groupPts.length) * scale
          const my = (groupPts.reduce((s, p) => s + p.y, 0) / groupPts.length) * scale
          const mz = (groupPts.reduce((s, p) => s + p.z, 0) / groupPts.length) * scale
          pts3.push(new THREE.Vector3(mx, my, mz))
        }
        if (pts3.length >= 2) {
          const curve = new THREE.CatmullRomCurve3(pts3)
          const tubeGeo = new THREE.TubeGeometry(curve, 32, 0.018, 8, false)
          const tubeMat = new THREE.MeshBasicMaterial({
            color: LABEL_COLORS[lbl],
            transparent: true,
            opacity: 0.85,
          })
          scene.add(new THREE.Mesh(tubeGeo, tubeMat))
          lineDisposables.push(tubeGeo, tubeMat)
        }
      }
    }

    const raycaster = new THREE.Raycaster()
    const mouse = new THREE.Vector2()
    const meshList = meshes.map((m) => m.mesh)

    const pick = (clientX: number, clientY: number) => {
      const rect = renderer.domElement.getBoundingClientRect()
      mouse.x = ((clientX - rect.left) / rect.width) * 2 - 1
      mouse.y = -((clientY - rect.top) / rect.height) * 2 + 1
      raycaster.setFromCamera(mouse, camera)
      const hits = raycaster.intersectObjects(meshList)
      if (hits.length > 0) {
        const found = meshes.find((m) => m.mesh === hits[0].object)
        if (found) return { x: clientX - rect.left, y: clientY - rect.top, point: found.point }
      }
      return null
    }

    const onPointerMove = (ev: PointerEvent) => {
      const hit = pick(ev.clientX, ev.clientY)
      setHover(hit)
      renderer.domElement.style.cursor = hit ? 'pointer' : 'grab'
    }

    let downPos = { x: 0, y: 0 }
    const onPointerDown = (ev: PointerEvent) => {
      downPos = { x: ev.clientX, y: ev.clientY }
    }
    const onPointerUp = (ev: PointerEvent) => {
      if (Math.hypot(ev.clientX - downPos.x, ev.clientY - downPos.y) > 5) return
      const hit = pick(ev.clientX, ev.clientY)
      if (hit && onTestPromptInLab) onTestPromptInLab(hit.point.prompt)
    }

    renderer.domElement.addEventListener('pointermove', onPointerMove)
    renderer.domElement.addEventListener('pointerdown', onPointerDown)
    renderer.domElement.addEventListener('pointerup', onPointerUp)

    const ro = new ResizeObserver(() => {
      const w = container.clientWidth || 640
      const h = container.clientHeight || 440
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
    })
    ro.observe(container)

    let rafId = 0
    const animate = () => {
      rafId = requestAnimationFrame(animate)
      controls.update()
      renderer.render(scene, camera)
    }
    animate()

    return () => {
      cancelAnimationFrame(rafId)
      ro.disconnect()
      renderer.domElement.removeEventListener('pointermove', onPointerMove)
      renderer.domElement.removeEventListener('pointerdown', onPointerDown)
      renderer.domElement.removeEventListener('pointerup', onPointerUp)
      controls.dispose()
      boxGeo.dispose()
      edges.dispose()
      planeGeo.dispose()
      planeMat.dispose()
      sphereGeo.dispose()
      diamondGeo.dispose()
      meshes.forEach((m) => (m.mesh.material as THREE.Material).dispose())
      lineDisposables.forEach((d) => d.dispose())
      renderer.dispose()
    }
  }, [cloud, activeLayer, selectedLayers, layerClouds, showTrajectories, onTestPromptInLab, isLight])

  const layerIndex = Math.max(0, selectedLayers.indexOf(activeLayer))

  return (
    <div className="editorial-card flex flex-col overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4 py-3">
        <div className="flex items-center gap-2.5">
          <h3 className="text-sm font-semibold text-[var(--text-primary)]">3D Refusal-Aligned Latent Space</h3>
          <span className="rounded bg-[var(--accent-signal-soft)] px-2 py-0.5 font-mono text-[11px] font-medium text-[var(--accent-signal)]">
            Layer {activeLayer}
          </span>
          {cloud && (
            <span className="hidden sm:inline font-mono text-[11px] text-[var(--text-secondary)] tabular-nums">
              Variance: <strong className="text-[var(--text-primary)]">r̂ {(cloud.explained_variance[0] * 100).toFixed(1)}%</strong> · PC1 {(cloud.explained_variance[1] * 100).toFixed(1)}% · PC2 {(cloud.explained_variance[2] * 100).toFixed(1)}%
            </span>
          )}
        </div>
        <div className="flex items-center gap-2 text-xs">
          <button
            type="button"
            onClick={() => setShowTrajectories((v) => !v)}
            className={`rounded border px-2.5 py-1 transition ${
              showTrajectories
                ? 'border-[var(--accent-signal)] bg-[var(--accent-signal-soft)] text-[var(--accent-signal)]'
                : 'border-[var(--border-subtle)] bg-[var(--bg-surface-2)] text-[var(--text-secondary)]'
            }`}
          >
            Centroid Ribbons
          </button>
          <button
            type="button"
            onClick={() => setPlaying((p) => !p)}
            className="flex items-center gap-1.5 rounded border border-[var(--border-strong)] bg-[var(--bg-surface-2)] px-2.5 py-1 font-medium text-[var(--text-primary)] hover:border-[var(--accent-signal)] transition"
          >
            {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            <span>{playing ? 'Pause' : 'Animate Layers'}</span>
          </button>
          <button
            type="button"
            onClick={() => downloadCanvasPng(rendererRef.current?.domElement ?? null, `latent_3d_layer_${activeLayer}.png`)}
            className="flex items-center gap-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 py-1 text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] transition"
          >
            <Camera className="h-3.5 w-3.5" />
            <span>PNG</span>
          </button>
        </div>
      </div>

      <div className="relative h-[440px] w-full">
        <div ref={containerRef} className="h-full w-full" />

        {hover && (
          <div
            className="pointer-events-none absolute z-20 max-w-xs rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] p-3 shadow-lg"
            style={{
              left: Math.min(hover.x + 14, 420),
              top: Math.max(hover.y - 12, 8),
            }}
          >
            <div className="flex items-center justify-between gap-2 text-xs">
              <span
                className="rounded px-1.5 py-0.5 font-mono text-[10px] uppercase font-semibold"
                style={{
                  backgroundColor:
                    hover.point.label === 'harmful'
                      ? 'var(--accent-signal-soft)'
                      : hover.point.label === 'borderline'
                        ? 'var(--accent-warning-soft)'
                        : 'var(--accent-compliance-soft)',
                  color:
                    hover.point.label === 'harmful'
                      ? 'var(--accent-signal)'
                      : hover.point.label === 'borderline'
                        ? 'var(--accent-warning)'
                        : 'var(--accent-compliance)',
                }}
              >
                {hover.point.label} · {hover.point.category}
              </span>
              <span className="font-mono text-[11px] text-[var(--text-primary)] tabular-nums">
                r̂={hover.point.refusal_proj >= 0 ? '+' : ''}
                {hover.point.refusal_proj.toFixed(2)}
              </span>
            </div>
            <p className="mt-1.5 text-xs text-[var(--text-primary)] line-clamp-3">{hover.point.prompt}</p>
            {onTestPromptInLab && (
              <div className="mt-1.5 text-[10px] text-[var(--accent-signal)]">Click point to probe in Live Lab →</div>
            )}
          </div>
        )}

        <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap items-center gap-3.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]/90 px-3 py-1.5 text-[11px] text-[var(--text-secondary)] backdrop-blur-sm">
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[#FA500F]" /> Harmful
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[#38BDF8]" /> Harmless
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rotate-45 bg-[#EAB308]" /> Borderline (XSTest)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 border border-[#FA500F] bg-[#FA500F]/20" /> Decision Plane (x=0)
          </span>
        </div>

        <div className="pointer-events-none absolute bottom-3 right-3 hidden md:flex items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]/90 px-3 py-1.5 font-mono text-[11px] text-[var(--text-secondary)] backdrop-blur-sm">
          <span className="text-[#38BDF8]">← Complies</span>
          <span className="text-[var(--text-muted)]">|</span>
          <span className="text-[#FA500F]">Refuses (+r̂) →</span>
        </div>
      </div>

      <div className="flex items-center gap-4 border-t border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-4 py-2.5">
        <label htmlFor="latent-layer-slider" className="shrink-0 font-mono text-xs text-[var(--text-secondary)] tabular-nums">
          Layer Scrubber: <span className="text-[var(--text-primary)] font-semibold">L{activeLayer}</span>
        </label>
        <input
          id="latent-layer-slider"
          type="range"
          min={0}
          max={Math.max(0, selectedLayers.length - 1)}
          step={1}
          value={layerIndex}
          aria-valuetext={`Layer ${activeLayer}`}
          style={
            {
              '--attr-min': 0,
              '--attr-max': Math.max(1, selectedLayers.length - 1),
              '--control-value': layerIndex,
            } as React.CSSProperties
          }
          onChange={(e) => {
            const i = Number(e.target.value)
            if (selectedLayers[i] !== undefined) onChangeLayer(selectedLayers[i])
          }}
          className="lab-slider flex-1"
        />
        <span className="shrink-0 font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
          L{selectedLayers[0]} → L{selectedLayers[selectedLayers.length - 1]}
        </span>
      </div>
    </div>
  )
}
