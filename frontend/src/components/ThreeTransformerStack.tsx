import React, { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { Camera, RotateCcw, Sparkles } from 'lucide-react'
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

function scoreToThreeColor(val: number, maxAbs: number): THREE.Color {
  const norm = Math.max(-1, Math.min(1, maxAbs > 1e-8 ? val / maxAbs : 0))
  const c = new THREE.Color()
  if (norm >= 0) {
    // Deep slate -> Mistral Orange -> Refusal Crimson
    const t = Math.pow(norm, 0.72)
    c.setRGB(0.08 + t * 0.89, 0.12 + (t < 0.5 ? t * 0.75 : (1 - t) * 0.55), 0.2 + t * 0.16)
  } else {
    // Deep slate -> Compliance Cyan
    const t = Math.pow(-norm, 0.72)
    c.setRGB(0.08 + t * 0.06, 0.12 + t * 0.73, 0.2 + t * 0.75)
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
  title = '3D Transformer Refusal Stack',
  isDelta = false,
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

  const setCameraPreset = (preset: 'iso' | 'peak' | 'top' | 'side') => {
    const cam = cameraRef.current
    const ctrl = controlsRef.current
    if (!cam || !ctrl) return
    const layerSpacing = 0.52
    const totalH = numLayers * layerSpacing
    const midY = totalH / 2
    const peakY = bestLayer * layerSpacing
    if (preset === 'iso') {
      cam.position.set(14, midY + 4, 15)
      ctrl.target.set(0, midY, 0)
    } else if (preset === 'peak') {
      cam.position.set(8.5, peakY + 1.8, 8.5)
      ctrl.target.set(0, peakY, 0)
    } else if (preset === 'top') {
      cam.position.set(0, totalH + 14, 0.1)
      ctrl.target.set(0, midY, 0)
    } else if (preset === 'side') {
      cam.position.set(0, midY, 19)
      ctrl.target.set(0, midY, 0)
    }
    ctrl.update()
  }

  useEffect(() => {
    const container = containerRef.current
    if (!container || numLayers === 0 || numHeads === 0) return

    const width = container.clientWidth || 640
    const height = container.clientHeight || 480

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0x060910)
    scene.fog = new THREE.FogExp2(0x060910, 0.016)

    const layerSpacing = 0.52
    const totalHeight = numLayers * layerSpacing
    const midY = totalHeight / 2

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 200)
    camera.position.set(14, midY + 4, 15)
    cameraRef.current = camera

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    })
    renderer.setSize(width, height)
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.15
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

    // Lighting
    scene.add(new THREE.AmbientLight(0x94a3b8, 0.7))
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.3)
    keyLight.position.set(12, totalHeight + 10, 14)
    scene.add(keyLight)
    const rimCyan = new THREE.PointLight(0x22d3ee, 1.5, 45)
    rimCyan.position.set(-14, midY, -10)
    scene.add(rimCyan)
    const rimOrange = new THREE.PointLight(0xff7000, 1.8, 45)
    rimOrange.position.set(14, bestLayer * layerSpacing, 8)
    scene.add(rimOrange)

    // Subtle ground grid
    const grid = new THREE.GridHelper(24, 24, 0x1e293b, 0x0f172a)
    grid.position.y = -0.6
    scene.add(grid)

    // Compute normalization scale
    let maxHeadAbs = 0.001
    for (let l = 0; l < numLayers; l++) {
      for (let h = 0; h < numHeads; h++) {
        maxHeadAbs = Math.max(maxHeadAbs, Math.abs(headScores[l][h]))
      }
    }
    const maxMlpAbs = Math.max(0.001, ...mlpScores.map((v) => Math.abs(v)))

    const koSet = new Set(knockouts.map((k) => `${k.layer}:${k.head}`))

    // 1. Attention Head InstancedMesh arranged in an open 270-degree ring per layer
    const totalHeads = numLayers * numHeads
    const headGeo = new THREE.BoxGeometry(0.24, 0.16, 0.34)
    const headMat = new THREE.MeshStandardMaterial({
      roughness: 0.25,
      metalness: 0.35,
    })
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
        const sx = isKo ? 0.45 : 0.7 + intensity * 1.25
        const sy = isKo ? 0.35 : 0.65 + intensity * 1.4
        const sz = isKo ? 0.45 : 0.75 + intensity * 0.9
        dummy.scale.set(sx, sy, sz)
        dummy.updateMatrix()
        headInstanced.setMatrixAt(idx, dummy.matrix)

        const color = isKo ? new THREE.Color(0x334155) : scoreToThreeColor(val, maxHeadAbs)
        headInstanced.setColorAt(idx, color)
        headMeta.push({ layer: l, head: h, score: val })
        idx++
      }
    }
    headInstanced.instanceMatrix.needsUpdate = true
    if (headInstanced.instanceColor) headInstanced.instanceColor.needsUpdate = true
    scene.add(headInstanced)

    // 2. MLP Blocks along the back spine (+X = -radius opening at angle = Math.PI)
    const mlpGeo = new THREE.BoxGeometry(1.15, 0.22, 0.85)
    const mlpMat = new THREE.MeshStandardMaterial({ roughness: 0.3, metalness: 0.4 })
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
      mlpInstanced.setColorAt(l, isKo ? new THREE.Color(0x334155) : scoreToThreeColor(val, maxMlpAbs))
    }
    mlpInstanced.instanceMatrix.needsUpdate = true
    if (mlpInstanced.instanceColor) mlpInstanced.instanceColor.needsUpdate = true
    scene.add(mlpInstanced)

    // 3. Central Residual Stream Highway Segments (glowing core proportional to layer AUC)
    const coreGroup = new THREE.Group()
    for (let l = 0; l < numLayers; l++) {
      const auc = layerAucs[l] ?? 0.5
      const sep = Math.max(0, Math.min(1, (auc - 0.5) * 2))
      const segGeo = new THREE.CylinderGeometry(0.28 + sep * 0.36, 0.28 + sep * 0.36, layerSpacing * 0.82, 16)
      const col = new THREE.Color().lerpColors(new THREE.Color(0x1e293b), new THREE.Color(0xff7000), sep)
      const segMat = new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: 0.15 + sep * 0.75,
        transparent: true,
        opacity: 0.55 + sep * 0.38,
        roughness: 0.2,
      })
      const mesh = new THREE.Mesh(segGeo, segMat)
      mesh.position.y = l * layerSpacing
      coreGroup.add(mesh)
    }
    scene.add(coreGroup)

    // 4. Peak Refusal Layer Halo Ring
    const haloGeo = new THREE.TorusGeometry(radius + 1.15, 0.055, 16, 80)
    const haloMat = new THREE.MeshBasicMaterial({ color: 0xff7000, transparent: true, opacity: 0.9 })
    const halo = new THREE.Mesh(haloGeo, haloMat)
    halo.rotation.x = Math.PI / 2
    halo.position.y = bestLayer * layerSpacing
    scene.add(halo)

    // 5. Animated Refusal Signal Particles rising through the residual highway
    const particleCount = 120
    const pPositions = new Float32Array(particleCount * 3)
    const pSpeeds = new Float32Array(particleCount)
    for (let i = 0; i < particleCount; i++) {
      const a = Math.random() * Math.PI * 2
      const r = 0.4 + Math.random() * 1.4
      pPositions[i * 3] = Math.cos(a) * r
      pPositions[i * 3 + 1] = Math.random() * totalHeight
      pPositions[i * 3 + 2] = Math.sin(a) * r
      pSpeeds[i] = 0.03 + Math.random() * 0.05
    }
    const pGeo = new THREE.BufferGeometry()
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPositions, 3))
    const pMat = new THREE.PointsMaterial({
      color: 0xf43f5e,
      size: 0.16,
      transparent: true,
      opacity: 0.78,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
    const particles = new THREE.Points(pGeo, pMat)
    scene.add(particles)

    // Raycaster for hover + click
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
      const dx = ev.clientX - downPos.x
      const dy = ev.clientY - downPos.y
      if (Math.hypot(dx, dy) > 5) return // drag, not click
      const hit = pick(ev.clientX, ev.clientY)
      if (hit) {
        onSelectComponent(hit.layer, hit.head)
      }
    }

    renderer.domElement.addEventListener('pointermove', onPointerMove)
    renderer.domElement.addEventListener('pointerdown', onPointerDown)
    renderer.domElement.addEventListener('pointerup', onPointerUp)

    const onResize = () => {
      if (!container) return
      const w = container.clientWidth || 640
      const h = container.clientHeight || 480
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
    }
    const ro = new ResizeObserver(onResize)
    ro.observe(container)

    let rafId = 0
    let tick = 0
    const animate = () => {
      rafId = requestAnimationFrame(animate)
      tick += 0.016
      if (autoRotateRef.current) {
        controls.autoRotate = true
        controls.autoRotateSpeed = 0.65
      } else {
        controls.autoRotate = false
      }
      controls.update()

      // Pulse peak ring
      halo.scale.setScalar(1 + Math.sin(tick * 2.4) * 0.025)

      // Rise particles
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
  }, [headScores, mlpScores, layerAucs, bestLayer, knockouts, numLayers, numHeads, onSelectComponent])

  return (
    <div className="relative flex flex-col rounded-xl border border-slate-800 bg-[#080c14] overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-4 py-2.5 bg-[#0b101b]">
        <div className="flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-mistral" />
          <h3 className="text-sm font-semibold text-slate-100">{title}</h3>
          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-300">
            {numLayers}L × {numHeads}H + MLP
          </span>
          {isDelta && (
            <span className="rounded bg-amber-500/20 px-1.5 py-0.5 font-mono text-[11px] text-amber-300">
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
              className="rounded border border-slate-700/80 bg-slate-900 px-2 py-1 text-slate-300 hover:border-cyan-500/60 hover:text-cyan-200 transition"
            >
              {p === 'iso' ? 'Iso' : p === 'peak' ? `Peak L${bestLayer}` : p === 'side' ? 'Side' : 'Top'}
            </button>
          ))}
          <button
            type="button"
            onClick={() => setAutoRotate((v) => !v)}
            className={`rounded border px-2 py-1 transition ${
              autoRotate
                ? 'border-cyan-500/60 bg-cyan-500/15 text-cyan-200'
                : 'border-slate-700 bg-slate-900 text-slate-400'
            }`}
            title="Toggle orbit auto-rotation"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => downloadCanvasPng(rendererRef.current?.domElement ?? null, 'mistral_3d_refusal_stack.png')}
            className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-300 hover:border-mistral hover:text-white transition"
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
            className="pointer-events-none absolute z-20 rounded-lg border border-slate-700 bg-slate-950/95 px-3 py-2 shadow-xl backdrop-blur"
            style={{
              left: Math.min(hover.x + 14, 420),
              top: Math.max(hover.y - 12, 8),
            }}
          >
            <div className="flex items-center gap-2 font-mono text-xs font-semibold text-white">
              <span>{hover.label}</span>
              <span
                className={
                  hover.score >= 0 ? 'text-rose-400' : 'text-cyan-400'
                }
              >
                {hover.score >= 0 ? '+' : ''}
                {hover.score.toFixed(4)}
              </span>
            </div>
            <div className="mt-0.5 text-[11px] text-slate-400">
              Layer ROC-AUC: <span className="font-mono text-slate-200">{hover.auc.toFixed(3)}</span>
            </div>
            <div className="mt-1 text-[10px] text-cyan-300">Click node to toggle Live Lab knockout</div>
          </div>
        )}

        <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap items-center gap-3 rounded-lg border border-slate-800/90 bg-slate-950/80 px-3 py-1.5 text-[11px] text-slate-300 backdrop-blur">
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-rose-500" /> Refusal-writing (+)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-cyan-400" /> Suppressive (−)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full border border-mistral" /> Peak Layer (L{bestLayer})
          </span>
          <span className="text-slate-500">Drag to orbit · Scroll to zoom · Click head/MLP</span>
        </div>
      </div>
    </div>
  )
}
