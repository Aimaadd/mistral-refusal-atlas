"""Content-addressed disk cache for activations, directions, and runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file

from mistral_refusal.config import DEFAULT_CACHE_DIR, DEFAULT_RUNS_DIR


def canonical_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic short SHA-256 hex digest for cache keys."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


class CacheManager:
    """Stores tensor artifacts in safetensors + JSON metadata keyed by content hash."""

    def __init__(self, cache_dir: Path | None = None, runs_dir: Path | None = None) -> None:
        self.cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)
        self.runs_dir = Path(runs_dir or DEFAULT_RUNS_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.hits: int = 0
        self.misses: int = 0

    def _entry_paths(self, namespace: str, key: str) -> tuple[Path, Path]:
        ns_dir = self.cache_dir / namespace
        ns_dir.mkdir(parents=True, exist_ok=True)
        return ns_dir / f"{key}.safetensors", ns_dir / f"{key}.json"

    def has_tensors(self, namespace: str, key: str) -> bool:
        st_path, meta_path = self._entry_paths(namespace, key)
        return st_path.exists() and meta_path.exists()

    def load_tensors(self, namespace: str, key: str) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
        st_path, meta_path = self._entry_paths(namespace, key)
        if not (st_path.exists() and meta_path.exists()):
            self.misses += 1
            return None
        tensors = load_file(str(st_path))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.hits += 1
        return tensors, meta

    def save_tensors(
        self,
        namespace: str,
        key: str,
        tensors: dict[str, np.ndarray],
        metadata: dict[str, Any],
    ) -> Path:
        st_path, meta_path = self._entry_paths(namespace, key)
        contiguous = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
        save_file(contiguous, str(st_path))
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return st_path

    def save_run(self, run_id: str, summary: dict[str, Any], directions: dict[str, np.ndarray]) -> Path:
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        contiguous = {k: np.ascontiguousarray(v.astype(np.float32)) for k, v in directions.items()}
        save_file(contiguous, str(run_dir / "directions.safetensors"))
        return run_dir

    def load_run(self, run_id: str) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
        run_dir = self.runs_dir / run_id
        summary_path = run_dir / "summary.json"
        dir_path = run_dir / "directions.safetensors"
        if not (summary_path.exists() and dir_path.exists()):
            return None
        return json.loads(summary_path.read_text(encoding="utf-8")), load_file(str(dir_path))

    def list_runs(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        if not self.runs_dir.exists():
            return results
        for run_dir in sorted(self.runs_dir.iterdir(), reverse=True):
            summary_path = run_dir / "summary.json"
            if summary_path.is_file():
                try:
                    data = json.loads(summary_path.read_text(encoding="utf-8"))
                    results.append(
                        {
                            "run_id": data.get("run_id", run_dir.name),
                            "run_name": data.get("run_name", run_dir.name),
                            "created_at": data.get("created_at"),
                            "model_id": data.get("config", {}).get("model_id"),
                            "safe_prompt": data.get("config", {}).get("safe_prompt", False),
                            "best_layer": data.get("best_direction", {}).get("layer"),
                            "best_position": data.get("best_direction", {}).get("position"),
                            "best_auc": data.get("best_direction", {}).get("val_roc_auc"),
                            "causal_bypass_rate": data.get("causal_verification", {}).get("ablation_bypass_rate"),
                            "harmless_kl": data.get("causal_verification", {}).get("harmless_kl_mean"),
                            "telemetry": data.get("telemetry", {}),
                        }
                    )
                except Exception:
                    continue
        results.sort(key=lambda r: r.get("created_at") or "", reverse=True)
        return results

    def stats(self) -> dict[str, Any]:
        total_bytes = sum(p.stat().st_size for p in self.cache_dir.rglob("*") if p.is_file())
        run_bytes = sum(p.stat().st_size for p in self.runs_dir.rglob("*") if p.is_file())
        return {
            "cache_dir": str(self.cache_dir),
            "runs_dir": str(self.runs_dir),
            "cache_hits": self.hits,
            "cache_misses": self.misses,
            "cache_size_mb": round(total_bytes / (1024 * 1024), 2),
            "runs_size_mb": round(run_bytes / (1024 * 1024), 2),
            "num_runs": len(self.list_runs()),
        }
