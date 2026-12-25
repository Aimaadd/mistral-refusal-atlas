import React, { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { Camera, RotateCcw } from 'lucide-react'
import type { HeadKnockout } from '../types/api'
import { downloadCanvasPng } from '../utils/api'

interface ThreeTransformerStackProps {
  headScores: number[][] // [L, H]
  mlpScores: number[] // [L]
  layerAucs: number[] // [L]
  bestLayer: number
  knockouts: HeadKnockout[]
  onSelectComponent: (layer: number, head: number) => void
  title?: string
  isDelta?: boolean
  theme?: 'dark' | 'light'
}

interface HoverInfo {
  x: number
  y: number
  label: string
  score: number
  layer: number
  head: number
  auc: number
}

function scoreToThreeColor(val: number, maxAbs: number, isLight: boolean): THREE.Color {
  const norm = Math.max(-1, Math.min(1, maxAbs > 1e-8 ? val / maxAbs : 0))
  const c = new THREE.Color()
  const base = isLight ? [0.76, 0.75, 0.72] : [0.16, 0.16, 0.19]
  if (norm >= 0) {
    // Neutral -> Mistral Vermilion #FA500F
    const t = Math.pow(norm, 0.7)
    c.setRGB(
      base[0] + t * (0.98 - base[0]),
      base[1] + t * (0.31 - base[1]),
      base[2] + t * (0.06 - base[2]),
    )
  } else {
    // Neutral -> Glacial Steel #38BDF8
    const t = Math.pow(-norm, 0.7)
    c.setRGB(
      base[0] + t * (0.22 - base[0]),
      base[1] + t * (0.74 - base[1]),
      base[2] + t * (0.97 - base[2]),
    )
  }
  return c
}

export const ThreeTransformerStack: React.FC<ThreeTransformerStackProps> = ({
  headScores,
  mlpScores,
  layerAucs,
  bestLayer,
  knockouts,
  onSelectComponent,
  title = '3D Transformer Circuit Architecture',
  isDelta = false,
  theme = 'dark',
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null)
  const controlsRef = useRef<OrbitControls | null>(null)
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null)
  const [hover, setHover] = useState<HoverInfo | null>(null)
  const [autoRotate, setAutoRotate] = useState(true)
  const autoRotateRef = useRef(autoRotate)
  autoRotateRef.current = autoRotate

  const numLayers = headScores.length
  const numHeads = headScores[0]?.length ?? 0
  const isLight = theme === 'light'

  const setCameraPreset = (preset: 'iso' | 'peak' | 'top' | 'side') => {
    const cam = cameraRef.current
    const ctrl = controlsRef.current
    if (!cam || !ctrl) return
    const layerSpacing = 0.52
    const totalH = numLayers * layerSpacing
    const midY = totalH / 2
    const peakY = bestLayer * layerSpacing
    if (preset === 'iso') {
      cam.position.set(14.5, midY + 4, 15.5)
      ctrl.target.set(0, midY, 0)
    } else if (preset === 'peak') {
      cam.position.set(8.8, peakY + 1.8, 8.8)
      ctrl.target.set(0, peakY, 0)
    } else if (preset === 'top') {
      cam.position.set(0, totalH + 14, 0.1)
      ctrl.target.set(0, midY, 0)
    } else if (preset === 'side') {
      cam.position.set(0, midY, 19.5)
      ctrl.target.set(0, midY, 0)
    }
    ctrl.update()
  }

  useEffect(() => {
    const container = containerRef.current
    if (!container || numLayers === 0 || numHeads === 0) return

    const width = container.clientWidth || 640
    const height = container.clientHeight || 480

    const bgHex = isLight ? 0xf3f1eb : 0x0d0d10
    const scene = new THREE.Scene()
    scene.background = new THREE.Color(bgHex)
    scene.fog = new THREE.FogExp2(bgHex, 0.014)

    const layerSpacing = 0.52
    const totalHeight = numLayers * layerSpacing
    const midY = totalHeight / 2

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 200)
    camera.position.set(14.5, midY + 4, 15.5)
    cameraRef.current = camera

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    })
    renderer.setSize(width, height)
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = isLight ? 1.05 : 1.1
    container.innerHTML = ''
    container.appendChild(renderer.domElement)
    rendererRef.current = renderer

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.07
    controls.target.set(0, midY, 0)
    controls.minDistance = 5
    controls.maxDistance = 42
    controls.update()
    controlsRef.current = controls

    // Clean architectural studio lighting
    scene.add(new THREE.AmbientLight(0xffffff, isLight ? 0.95 : 0.65))
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.15)
    keyLight.position.set(12, totalHeight + 10, 14)
    scene.add(keyLight)
    const rimSteel = new THREE.PointLight(0x38bdf8, isLight ? 0.45 : 0.95, 45)
    rimSteel.position.set(-14, midY, -10)
    scene.add(rimSteel)
    const rimMistral = new THREE.PointLight(0xfa500f, isLight ? 0.65 : 1.25, 45)
    rimMistral.position.set(14, bestLayer * layerSpacing, 8)
    scene.add(rimMistral)

    // Subtle ground grid
    const grid = new THREE.GridHelper(
      24,
      24,
      isLight ? 0xd6d3c9 : 0x26262c,
      isLight ? 0xe5e2d9 : 0x17171c,
    )
    grid.position.y = -0.6
    scene.add(grid)

    let maxHeadAbs = 0.001
    for (let l = 0; l < numLayers; l++) {
      for (let h = 0; h < numHeads; h++) {
        maxHeadAbs = Math.max(maxHeadAbs, Math.abs(headScores[l][h]))
      }
    }
    const maxMlpAbs = Math.max(0.001, ...mlpScores.map((v) => Math.abs(v)))
    const koSet = new Set(knockouts.map((k) => `${k.layer}:${k.head}`))

    // 1. Attention Heads (GPU-instanced ring per layer)
    const totalHeads = numLayers * numHeads
    const headGeo = new THREE.BoxGeometry(0.24, 0.16, 0.34)
    const headMat = new THREE.MeshStandardMaterial({ roughness: 0.35, metalness: 0.2 })
    const headInstanced = new THREE.InstancedMesh(headGeo, headMat, totalHeads)
    const headMeta: Array<{ layer: number; head: number; score: number }> = []

    const dummy = new THREE.Object3D()
    const radius = 3.6
    let idx = 0
    for (let l = 0; l < numLayers; l++) {
      const y = l * layerSpacing
      for (let h = 0; h < numHeads; h++) {
        const angle = -Math.PI * 0.78 + (h / Math.max(numHeads - 1, 1)) * (Math.PI * 1.56)
        const val = headScores[l][h]
        const intensity = Math.min(1, Math.abs(val) / maxHeadAbs)
        const isKo = koSet.has(`${l}:${h}`)

        const rOff = radius + (isKo ? -0.35 : intensity * 0.55)
        dummy.position.set(Math.cos(angle) * rOff, y, Math.sin(angle) * rOff)
        dummy.rotation.set(0, -angle, 0)
        dummy.scale.set(
          isKo ? 0.45 : 0.72 + intensity * 1.15,
          isKo ? 0.35 : 0.68 + intensity * 1.35,
          isKo ? 0.45 : 0.75 + intensity * 0.85,
        )
        dummy.updateMatrix()
        headInstanced.setMatrixAt(idx, dummy.matrix)
        headInstanced.setColorAt(
          idx,
          isKo ? new THREE.Color(0x52525b) : scoreToThreeColor(val, maxHeadAbs, isLight),
        )
        headMeta.push({ layer: l, head: h, score: val })
        idx++
      }
    }
    headInstanced.instanceMatrix.needsUpdate = true
    if (headInstanced.instanceColor) headInstanced.instanceColor.needsUpdate = true
    scene.add(headInstanced)

    // 2. MLP Blocks along the back spine
    const mlpGeo = new THREE.BoxGeometry(1.15, 0.22, 0.85)
    const mlpMat = new THREE.MeshStandardMaterial({ roughness: 0.32, metalness: 0.25 })
    const mlpInstanced = new THREE.InstancedMesh(mlpGeo, mlpMat, numLayers)
    for (let l = 0; l < numLayers; l++) {
      const y = l * layerSpacing
      const val = mlpScores[l] ?? 0
      const intensity = Math.min(1, Math.abs(val) / maxMlpAbs)
      const isKo = koSet.has(`${l}:-1`)
      dummy.position.set(-radius - 0.55 - intensity * 0.4, y, 0)
      dummy.rotation.set(0, 0, 0)
      dummy.scale.set(isKo ? 0.5 : 0.85 + intensity * 0.9, isKo ? 0.4 : 0.8 + intensity * 0.9, 1)
      dummy.updateMatrix()
      mlpInstanced.setMatrixAt(l, dummy.matrix)
      mlpInstanced.setColorAt(
        l,
        isKo ? new THREE.Color(0x52525b) : scoreToThreeColor(val, maxMlpAbs, isLight),
      )
    }
    mlpInstanced.instanceMatrix.needsUpdate = true
    if (mlpInstanced.instanceColor) mlpInstanced.instanceColor.needsUpdate = true
    scene.add(mlpInstanced)

    // 3. Central Residual Stream Column
    const coreGroup = new THREE.Group()
    const baseCoreCol = new THREE.Color(isLight ? 0xd4d0c5 : 0x27272a)
    const peakCoreCol = new THREE.Color(0xfa500f)
    for (let l = 0; l < numLayers; l++) {
      const auc = layerAucs[l] ?? 0.5
      const sep = Math.max(0, Math.min(1, (auc - 0.5) * 2))
      const segGeo = new THREE.CylinderGeometry(0.24 + sep * 0.34, 0.24 + sep * 0.34, layerSpacing * 0.8, 16)
      const col = new THREE.Color().lerpColors(baseCoreCol, peakCoreCol, sep)
      const segMat = new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: isLight ? 0.08 + sep * 0.25 : 0.1 + sep * 0.5,
        transparent: true,
        opacity: 0.55 + sep * 0.35,
        roughness: 0.28,
      })
      const mesh = new THREE.Mesh(segGeo, segMat)
      mesh.position.y = l * layerSpacing
      coreGroup.add(mesh)
    }
    scene.add(coreGroup)

    // 4. Peak Refusal Layer Halo Ring
    const haloGeo = new THREE.TorusGeometry(radius + 1.15, 0.05, 16, 80)
    const haloMat = new THREE.MeshBasicMaterial({ color: 0xfa500f, transparent: true, opacity: 0.9 })
    const halo = new THREE.Mesh(haloGeo, haloMat)
    halo.rotation.x = Math.PI / 2
    halo.position.y = bestLayer * layerSpacing
    scene.add(halo)

    // 5. Subtle rising signal particles
    const particleCount = 90
    const pPositions = new Float32Array(particleCount * 3)
    const pSpeeds = new Float32Array(particleCount)
    for (let i = 0; i < particleCount; i++) {
      const a = Math.random() * Math.PI * 2
      const r = 0.4 + Math.random() * 1.3
      pPositions[i * 3] = Math.cos(a) * r
      pPositions[i * 3 + 1] = Math.random() * totalHeight
      pPositions[i * 3 + 2] = Math.sin(a) * r
      pSpeeds[i] = 0.025 + Math.random() * 0.04
    }
    const pGeo = new THREE.BufferGeometry()
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPositions, 3))
    const pMat = new THREE.PointsMaterial({
      color: 0xfa500f,
      size: 0.13,
      transparent: true,
      opacity: isLight ? 0.55 : 0.7,
      depthWrite: false,
    })
    const particles = new THREE.Points(pGeo, pMat)
    scene.add(particles)

    const raycaster = new THREE.Raycaster()
    const mouse = new THREE.Vector2()

    const pick = (clientX: number, clientY: number) => {
      const rect = renderer.domElement.getBoundingClientRect()
      mouse.x = ((clientX - rect.left) / rect.width) * 2 - 1
      mouse.y = -((clientY - rect.top) / rect.height) * 2 + 1
      raycaster.setFromCamera(mouse, camera)

      const headHits = raycaster.intersectObject(headInstanced)
      if (headHits.length > 0 && headHits[0].instanceId !== undefined) {
        const m = headMeta[headHits[0].instanceId]
        return {
          x: clientX - rect.left,
          y: clientY - rect.top,
          label: `L${m.layer}.H${m.head}`,
          score: m.score,
          layer: m.layer,
          head: m.head,
          auc: layerAucs[m.layer] ?? 0,
        }
      }
      const mlpHits = raycaster.intersectObject(mlpInstanced)
      if (mlpHits.length > 0 && mlpHits[0].instanceId !== undefined) {
        const l = mlpHits[0].instanceId
        return {
          x: clientX - rect.left,
          y: clientY - rect.top,
          label: `L${l}.MLP`,
          score: mlpScores[l] ?? 0,
          layer: l,
          head: -1,
          auc: layerAucs[l] ?? 0,
        }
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
      if (hit) onSelectComponent(hit.layer, hit.head)
    }

    renderer.domElement.addEventListener('pointermove', onPointerMove)
    renderer.domElement.addEventListener('pointerdown', onPointerDown)
    renderer.domElement.addEventListener('pointerup', onPointerUp)

    const ro = new ResizeObserver(() => {
      const w = container.clientWidth || 640
      const h = container.clientHeight || 480
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
    })
    ro.observe(container)

    let rafId = 0
    let tick = 0
    const animate = () => {
      rafId = requestAnimationFrame(animate)
      tick += 0.016
      controls.autoRotate = autoRotateRef.current
      controls.autoRotateSpeed = 0.55
      controls.update()
      halo.scale.setScalar(1 + Math.sin(tick * 2.2) * 0.02)

      const attr = pGeo.getAttribute('position') as THREE.BufferAttribute
      for (let i = 0; i < particleCount; i++) {
        let py = attr.getY(i) + pSpeeds[i]
        if (py > totalHeight) py = 0
        attr.setY(i, py)
      }
      attr.needsUpdate = true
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
      headGeo.dispose()
      headMat.dispose()
      mlpGeo.dispose()
      mlpMat.dispose()
      haloGeo.dispose()
      haloMat.dispose()
      pGeo.dispose()
      pMat.dispose()
      renderer.dispose()
    }
  }, [headScores, mlpScores, layerAucs, bestLayer, knockouts, numLayers, numHeads, onSelectComponent, isLight])

  return (
    <div className="editorial-card flex flex-col overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4 py-3">
        <div className="flex items-center gap-2.5">
          <h3 className="text-sm font-semibold text-[var(--text-primary)]">{title}</h3>
          <span className="rounded bg-[var(--bg-surface-2)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
            {numLayers}L × {numHeads}H + MLP
          </span>
          {isDelta && (
            <span className="rounded px-2 py-0.5 font-mono text-[11px] bg-[var(--accent-warning-soft)] text-[var(--accent-warning)]">
              Δ safe_prompt − intrinsic
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5 text-xs">
          {(['iso', 'peak', 'side', 'top'] as const).map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => setCameraPreset(p)}
              className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2.5 py-1 text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] transition"
            >
              {p === 'iso' ? 'Iso' : p === 'peak' ? `Peak L${bestLayer}` : p === 'side' ? 'Side' : 'Top'}
            </button>
          ))}
          <button
            type="button"
            onClick={() => setAutoRotate((v) => !v)}
            className={`rounded border px-2 py-1 transition ${
              autoRotate
                ? 'border-[var(--accent-signal)] bg-[var(--accent-signal-soft)] text-[var(--accent-signal)]'
                : 'border-[var(--border-subtle)] bg-[var(--bg-surface-2)] text-[var(--text-muted)]'
            }`}
            title="Toggle orbit auto-rotation"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => downloadCanvasPng(rendererRef.current?.domElement ?? null, 'mistral_3d_refusal_stack.png')}
            className="flex items-center gap-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-2 py-1 text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] transition"
            title="Export 3D WebGL view as PNG"
          >
            <Camera className="h-3.5 w-3.5" />
            <span>PNG</span>
          </button>
        </div>
      </div>

      <div className="relative h-[470px] w-full">
        <div ref={containerRef} className="h-full w-full" />

        {hover && (
          <div
            className="pointer-events-none absolute z-20 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 shadow-lg"
            style={{
              left: Math.min(hover.x + 14, 420),
              top: Math.max(hover.y - 12, 8),
            }}
          >
            <div className="flex items-center gap-2 font-mono text-xs font-semibold text-[var(--text-primary)] tabular-nums">
              <span>{hover.label}</span>
              <span style={{ color: hover.score >= 0 ? 'var(--accent-signal)' : 'var(--accent-compliance)' }}>
                {hover.score >= 0 ? '+' : ''}
                {hover.score.toFixed(4)}
              </span>
            </div>
            <div className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
              Layer ROC-AUC: <span className="font-mono text-[var(--text-primary)]">{hover.auc.toFixed(3)}</span>
            </div>
            <div className="mt-1 text-[10px] text-[var(--text-muted)]">Click node to toggle Live Lab knockout</div>
          </div>
        )}

        <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap items-center gap-3.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]/90 px-3 py-1.5 text-[11px] text-[var(--text-secondary)] backdrop-blur-sm">
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-[#FA500F]" /> Writes Refusal (+)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-[#38BDF8]" /> Suppresses Refusal (−)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full border border-[#FA500F]" /> Peak Layer (L{bestLayer})
          </span>
          <span className="hidden sm:inline text-[var(--text-muted)]">Drag to orbit · Scroll to zoom</span>
        </div>
      </div>
    </div>
  )
}
