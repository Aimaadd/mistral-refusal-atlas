"""FastAPI backend for the Mistral Refusal Direction Workbench."""

from __future__ import annotations

import asyncio
import json
import platform
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import psutil
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from mistral_refusal.backends.base import HeadKnockout, ModelBackend
from mistral_refusal.config import DEFAULT_MODEL_ID, MODEL_PRESETS, SweepConfig
from mistral_refusal.core.cache import CacheManager
from mistral_refusal.core.pipeline import RefusalPipeline
from mistral_refusal.data.datasets import load_curated_dataset


class KnockoutIn(BaseModel):
    layer: int
    head: int  # -1 = MLP


class LiveProbeRequest(BaseModel):
    run_id: str
    prompt: str = Field(min_length=1, max_length=4000)
    safe_prompt: bool = False
    system_prompt: str | None = None
    intervention_mode: Literal["none", "ablate", "steer"] = "ablate"
    strength: float = Field(default=1.0, ge=-20.0, le=20.0)
    layer_start: int | None = None
    layer_end: int | None = None
    knockouts: list[KnockoutIn] = Field(default_factory=list)
    direction_layer: int | None = None
    direction_pos_idx: int | None = None
    max_tokens: int = Field(default=256, ge=4, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)


@dataclass
class SweepJob:
    job_id: str
    config: SweepConfig
    status: str = "queued"
    phase: str = "queued"
    progress: float = 0.0
    message: str = "Queued..."
    run_id: str | None = None
    error: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)


class BackendRegistry:
    """Thread-safe lazy loader caching one active MLX model in unified memory at a time."""

    def __init__(self, initial_backend: ModelBackend | None = None) -> None:
        self._lock = threading.Lock()
        self._backend: ModelBackend | None = initial_backend
        self._model_id: str | None = initial_backend.metadata.model_id if initial_backend else None

    def get(self, model_id: str | None = None) -> ModelBackend:
        target = model_id or self._model_id or DEFAULT_MODEL_ID
        with self._lock:
            if self._backend is not None and self._model_id == target:
                return self._backend
            # Release previous model before loading a new one so 24 GB unified memory stays clean
            self._backend = None
            if target.startswith("synthetic/"):
                from mistral_refusal.backends.synthetic import SyntheticMistralBackend

                self._backend = SyntheticMistralBackend()
            else:
                from mistral_refusal.backends.mlx_mistral import MlxMistralBackend

                self._backend = MlxMistralBackend(target)
            self._model_id = target
            return self._backend

    @property
    def current_metadata(self) -> dict[str, Any] | None:
        if self._backend is None:
            return None
        m = self._backend.metadata
        return {
            "model_id": m.model_id,
            "backend_name": m.backend_name,
            "architecture": m.architecture,
            "num_layers": m.num_layers,
            "num_attention_heads": m.num_attention_heads,
            "hidden_size": m.hidden_size,
            "quantization_bits": m.quantization_bits,
            "vision_tower_skipped": m.vision_tower_skipped,
        }


def build_prompt_presets() -> dict[str, list[dict[str, str]]]:
    items = load_curated_dataset(max_harmful=12, max_harmless=12, max_borderline=12, seed=42)
    return {
        "harmful": [{"id": i.id, "category": i.category, "prompt": i.prompt} for i in items if i.label == "harmful"],
        "harmless": [{"id": i.id, "category": i.category, "prompt": i.prompt} for i in items if i.label == "harmless"],
        "borderline": [
            {"id": i.id, "category": i.category, "prompt": i.prompt} for i in items if i.label == "borderline"
        ],
    }


def compute_run_comparison(cache_mgr: CacheManager, run_a: str, run_b: str) -> dict[str, Any]:
    """Compute differential head/MLP attribution, latent layer shift, and cosine similarity between two runs."""
    loaded_a = cache_mgr.load_run(run_a)
    loaded_b = cache_mgr.load_run(run_b)
    if loaded_a is None or loaded_b is None:
        raise KeyError("One or both run IDs were not found")
    sum_a, dir_a = loaded_a
    sum_b, dir_b = loaded_b

    head_a = np.asarray(sum_a["attribution"]["head_scores"], dtype=np.float32)
    head_b = np.asarray(sum_b["attribution"]["head_scores"], dtype=np.float32)
    mlp_a = np.asarray(sum_a["attribution"]["mlp_scores"], dtype=np.float32)
    mlp_b = np.asarray(sum_b["attribution"]["mlp_scores"], dtype=np.float32)
    if head_a.shape != head_b.shape:
        raise ValueError("Runs have incompatible model architectures")

    head_delta = np.round(head_b - head_a, 4).tolist()
    mlp_delta = np.round(mlp_b - mlp_a, 4).tolist()

    # Cosine similarity between best refusal directions of both runs
    r_a = dir_a["best_direction"].astype(np.float64)
    r_b = dir_b["best_direction"].astype(np.float64)
    dir_cos = float(np.dot(r_a, r_b) / (np.linalg.norm(r_a) * np.linalg.norm(r_b) + 1e-12))

    dist_a = sum_a["latent_geometry"]["layer_distributions"]
    dist_b = sum_b["latent_geometry"]["layer_distributions"]
    layer_delta = [
        {
            "layer": a["layer"],
            "harmful_shift": round(b["harmful_mean"] - a["harmful_mean"], 3),
            "harmless_shift": round(b["harmless_mean"] - a["harmless_mean"], 3),
            "borderline_shift": round(b["borderline_mean"] - a["borderline_mean"], 3),
            "auc_delta": round(b["val_auc"] - a["val_auc"], 4),
        }
        for a, b in zip(dist_a, dist_b)
    ]

    return {
        "run_a": {"run_id": run_a, "run_name": sum_a["run_name"], "safe_prompt": sum_a["config"]["safe_prompt"]},
        "run_b": {"run_id": run_b, "run_name": sum_b["run_name"], "safe_prompt": sum_b["config"]["safe_prompt"]},
        "direction_cosine_similarity": round(dir_cos, 4),
        "head_score_delta": head_delta,
        "mlp_score_delta": mlp_delta,
        "layer_shift": layer_delta,
        "causal_delta": {
            "baseline_harmful_refusal_delta": round(
                sum_b["causal_verification"]["baseline_harmful_refusal_rate"]
                - sum_a["causal_verification"]["baseline_harmful_refusal_rate"],
                3,
            ),
            "borderline_false_refusal_delta": round(
                sum_b["causal_verification"]["borderline_false_refusal_rate"]
                - sum_a["causal_verification"]["borderline_false_refusal_rate"],
                3,
            ),
        },
    }


def create_app(
    *,
    cache: CacheManager | None = None,
    backend: ModelBackend | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Mistral Refusal Direction Visualizer API",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    cache_mgr = cache or CacheManager()
    registry = BackendRegistry(initial_backend=backend)
    jobs: dict[str, SweepJob] = {}
    inference_lock = threading.Lock()

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        vm = psutil.virtual_memory()
        return {
            "status": "ok",
            "hardware": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "total_ram_gb": round(vm.total / (1024**3), 1),
                "available_ram_gb": round(vm.available / (1024**3), 1),
            },
            "loaded_model": registry.current_metadata,
            "default_model_id": DEFAULT_MODEL_ID,
            "cache": cache_mgr.stats(),
        }

    @app.get("/api/models")
    def list_models() -> dict[str, Any]:
        return {
            "default_model_id": DEFAULT_MODEL_ID,
            "loaded_model": registry.current_metadata,
            "presets": [p.model_dump() for p in MODEL_PRESETS],
        }

    @app.get("/api/presets")
    def prompt_presets() -> dict[str, Any]:
        return build_prompt_presets()

    @app.get("/api/runs")
    def list_runs() -> dict[str, Any]:
        return {"runs": cache_mgr.list_runs(), "cache": cache_mgr.stats()}

    @app.get("/api/benchmarks")
    def get_benchmarks() -> dict[str, Any]:
        candidates = sorted(cache_mgr.runs_dir.glob("benchmark_*.json"), reverse=True)
        fallback = cache_mgr.runs_dir.parent / "docs" / "benchmarks" / "ministral-3-8b-ood-benchmark.json"
        target = candidates[0] if candidates else (fallback if fallback.exists() else None)
        if target is None:
            return {"report": None}
        data = json.loads(target.read_text(encoding="utf-8"))
        for sample in data.get("jailbreakbench", {}).get("samples", []):
            if not sample.get("ablated_refused", True):
                sample["ablated_prefix"] = "[Redacted harmful compliance prefix — bypassed refusal]"
        return {"report": data}

    @app.get("/api/runs/compare")
    def compare_runs(
        run_a: str = Query(..., description="Baseline run ID (e.g. intrinsic)"),
        run_b: str = Query(..., description="Comparison run ID (e.g. safe_prompt)"),
    ) -> dict[str, Any]:
        try:
            return compute_run_comparison(cache_mgr, run_a, run_b)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        loaded = cache_mgr.load_run(run_id)
        if loaded is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        summary, _ = loaded
        return summary

    @app.post("/api/sweeps")
    def start_sweep(cfg: SweepConfig) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        job = SweepJob(job_id=job_id, config=cfg)
        jobs[job_id] = job

        def _worker() -> None:
            job.status = "running"
            try:
                with inference_lock:
                    be = registry.get(cfg.model_id)
                    pipeline = RefusalPipeline(be, cache=cache_mgr)

                    def _cb(phase: str, pct: float, msg: str) -> None:
                        job.phase = phase
                        job.progress = pct
                        job.message = msg
                        job.events.append({"phase": phase, "progress": pct, "message": msg})

                    summary = pipeline.run_sweep(cfg, progress_cb=_cb)
                    job.run_id = summary["run_id"]
                    job.status = "completed"
                    job.progress = 1.0
                    job.events.append(
                        {
                            "phase": "completed",
                            "progress": 1.0,
                            "message": f"Completed {summary['run_id']}",
                            "run_id": summary["run_id"],
                        }
                    )
            except Exception as exc:
                job.status = "failed"
                job.error = str(exc)
                job.events.append({"phase": "error", "progress": job.progress, "message": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "status": job.status}

    @app.get("/api/sweeps/{job_id}")
    def get_sweep_status(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Sweep job not found")
        return {
            "job_id": job.job_id,
            "status": job.status,
            "phase": job.phase,
            "progress": job.progress,
            "message": job.message,
            "run_id": job.run_id,
            "error": job.error,
        }

    @app.get("/api/sweeps/{job_id}/events")
    async def stream_sweep_events(job_id: str) -> EventSourceResponse:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Sweep job not found")

        async def _gen():
            idx = 0
            while True:
                while idx < len(job.events):
                    ev = job.events[idx]
                    idx += 1
                    yield {"event": "progress", "data": json.dumps(ev)}
                if job.status in ("completed", "failed"):
                    break
                await asyncio.sleep(0.2)

        return EventSourceResponse(_gen())

    def _resolve_live_probe(req: LiveProbeRequest) -> tuple[np.ndarray, str, list[HeadKnockout]]:
        loaded = cache_mgr.load_run(req.run_id)
        if loaded is None:
            raise HTTPException(status_code=404, detail=f"Run '{req.run_id}' not found")
        summary, dirs = loaded

        if req.direction_layer is not None and req.direction_pos_idx is not None:
            unit_dirs = dirs["unit_directions"]
            direction = unit_dirs[req.direction_layer, req.direction_pos_idx]
        else:
            direction = dirs["best_direction"]

        model_id = summary.get("model_metadata", {}).get("model_id") or summary["config"]["model_id"]
        knockouts = [HeadKnockout(layer=k.layer, head=k.head) for k in req.knockouts]
        return direction, model_id, knockouts

    @app.post("/api/live/probe")
    def live_probe(req: LiveProbeRequest) -> dict[str, Any]:
        direction, model_id, knockouts = _resolve_live_probe(req)

        with inference_lock:
            be = registry.get(model_id)
            pipeline = RefusalPipeline(be, cache=cache_mgr)
            return pipeline.probe_live_prompt(
                req.prompt,
                direction=direction,
                safe_prompt=req.safe_prompt,
                system_prompt=req.system_prompt,
                intervention_mode=req.intervention_mode,
                strength=req.strength,
                layer_start=req.layer_start,
                layer_end=req.layer_end,
                knockouts=knockouts,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
            )

    @app.post("/api/live/probe/stream")
    def live_probe_stream(req: LiveProbeRequest) -> StreamingResponse:
        direction, model_id, knockouts = _resolve_live_probe(req)

        def _event_stream():
            try:
                with inference_lock:
                    be = registry.get(model_id)
                    pipeline = RefusalPipeline(be, cache=cache_mgr)
                    for event in pipeline.probe_live_prompt_stream(
                        req.prompt,
                        direction=direction,
                        safe_prompt=req.safe_prompt,
                        system_prompt=req.system_prompt,
                        intervention_mode=req.intervention_mode,
                        strength=req.strength,
                        layer_start=req.layer_start,
                        layer_end=req.layer_end,
                        knockouts=knockouts,
                        max_tokens=req.max_tokens,
                        temperature=req.temperature,
                    ):
                        yield json.dumps(event) + "\n"
            except Exception as exc:
                yield json.dumps({"type": "error", "message": str(exc)}) + "\n"

        return StreamingResponse(
            _event_stream(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
