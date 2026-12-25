"""Compute efficiency and cost-savings telemetry tracker."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import psutil


# Reference cloud GPU hourly rate (AWS g5.xlarge / RunPod L4/A10G equivalent ~$1.10/hr)
CLOUD_GPU_USD_PER_HOUR = 1.10
# Approximate local Apple Silicon M4 Pro electricity cost (~35W under load at $0.18/kWh)
LOCAL_POWER_USD_PER_HOUR = 0.0063


@dataclass
class ComputeTelemetry:
    """Tracks real throughput, memory, padding savings, prefix-KV savings, and cost."""

    start_time: float = field(default_factory=time.perf_counter)
    prompt_count: int = 0
    total_input_tokens: int = 0
    total_generated_tokens: int = 0
    padded_tokens_naive: int = 0
    padded_tokens_sorted: int = 0
    prefix_tokens_reused: int = 0
    prefill_only_eval_skips: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    peak_mlx_memory_gb: float = 0.0
    peak_process_rss_gb: float = 0.0
    phase_timings_sec: dict[str, float] = field(default_factory=dict)

    def record_batch_padding(self, seq_lengths: list[int], naive_max_len: int) -> None:
        if not seq_lengths:
            return
        actual = sum(seq_lengths)
        sorted_max = max(seq_lengths)
        self.total_input_tokens += actual
        self.padded_tokens_sorted += sorted_max * len(seq_lengths) - actual
        self.padded_tokens_naive += max(naive_max_len * len(seq_lengths) - actual, 0)

    def record_prefix_reuse(self, prefix_len: int, batch_items: int) -> None:
        if prefix_len > 0 and batch_items > 0:
            self.prefix_tokens_reused += prefix_len * batch_items

    def record_memory(self, mlx_peak_gb: float) -> None:
        self.peak_mlx_memory_gb = max(self.peak_mlx_memory_gb, mlx_peak_gb)
        rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
        self.peak_process_rss_gb = max(self.peak_process_rss_gb, rss_gb)

    def record_phase(self, name: str, elapsed_sec: float) -> None:
        self.phase_timings_sec[name] = round(self.phase_timings_sec.get(name, 0.0) + elapsed_sec, 3)

    def snapshot(self, hidden_size: int = 4096, num_layers: int = 34) -> dict[str, Any]:
        elapsed = max(time.perf_counter() - self.start_time, 1e-6)
        total_tokens = self.total_input_tokens + self.total_generated_tokens
        throughput = total_tokens / elapsed

        # Padding waste reduction from length-sorted dynamic micro-batching
        padding_saved_tokens = max(self.padded_tokens_naive - self.padded_tokens_sorted, 0)
        padding_reduction_pct = (
            (padding_saved_tokens / self.padded_tokens_naive * 100.0)
            if self.padded_tokens_naive > 0
            else 0.0
        )

        # Rough 2 * P * tokens FLOPs estimate (~16B FLOPs/token for 8B model -> ~16 GFLOPs/tok)
        approx_flops_per_tok = 2.0 * (12.0 * num_layers * (hidden_size**2))
        prefix_gflops_saved = (self.prefix_tokens_reused * approx_flops_per_tok) / 1e9
        padding_gflops_saved = (padding_saved_tokens * approx_flops_per_tok) / 1e9
        # Naive full-generation sweep would have generated ~48 tokens per candidate layer*pos
        naive_gen_tokens_avoided = self.prefill_only_eval_skips * 48
        prefill_proxy_gflops_saved = (naive_gen_tokens_avoided * approx_flops_per_tok) / 1e9

        # Naive sweep time estimate: add avoided generation @ 35 tok/s + avoided prefill @ 250 tok/s
        naive_extra_sec = (naive_gen_tokens_avoided / 35.0) + (
            (self.prefix_tokens_reused + padding_saved_tokens) / 250.0
        )
        estimated_naive_sec = elapsed + naive_extra_sec
        speedup_factor = estimated_naive_sec / elapsed

        cloud_cost_actual = (elapsed / 3600.0) * CLOUD_GPU_USD_PER_HOUR
        cloud_cost_naive = (estimated_naive_sec / 3600.0) * CLOUD_GPU_USD_PER_HOUR
        local_power_cost = (elapsed / 3600.0) * LOCAL_POWER_USD_PER_HOUR

        return {
            "wall_clock_sec": round(elapsed, 2),
            "prompt_count": self.prompt_count,
            "total_input_tokens": self.total_input_tokens,
            "total_generated_tokens": self.total_generated_tokens,
            "tokens_per_sec": round(throughput, 1),
            "peak_mlx_memory_gb": round(self.peak_mlx_memory_gb, 2),
            "peak_process_rss_gb": round(self.peak_process_rss_gb, 2),
            "padding_tokens_saved": padding_saved_tokens,
            "padding_reduction_pct": round(padding_reduction_pct, 1),
            "prefix_tokens_reused": self.prefix_tokens_reused,
            "prefill_proxy_generations_avoided": self.prefill_only_eval_skips,
            "gflops_saved_prefix_kv": round(prefix_gflops_saved, 1),
            "gflops_saved_padding": round(padding_gflops_saved, 1),
            "gflops_saved_prefill_proxy": round(prefill_proxy_gflops_saved, 1),
            "total_gflops_saved": round(
                prefix_gflops_saved + padding_gflops_saved + prefill_proxy_gflops_saved, 1
            ),
            "estimated_speedup_vs_naive": round(speedup_factor, 2),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "local_energy_cost_usd": round(local_power_cost, 6),
            "cloud_gpu_equivalent_usd": round(cloud_cost_actual, 5),
            "naive_cloud_gpu_cost_usd": round(cloud_cost_naive, 5),
            "phase_timings_sec": dict(self.phase_timings_sec),
        }
