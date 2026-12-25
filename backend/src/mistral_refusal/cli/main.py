"""Typer CLI for running sweeps, benchmarks, cache inspection, and launching the API server."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from mistral_refusal.api.server import build_prompt_presets, compute_run_comparison
from mistral_refusal.config import DEFAULT_MODEL_ID, MODEL_PRESETS, SweepConfig
from mistral_refusal.core.cache import CacheManager
from mistral_refusal.core.pipeline import RefusalPipeline

app = typer.Typer(help="Mistral Refusal Direction & Safety Activation Visualizer CLI")
console = Console()


@app.command()
def sweep(
    model_id: str = typer.Option(DEFAULT_MODEL_ID, "--model", "-m", help="HuggingFace MLX model ID"),
    safe_prompt: bool = typer.Option(False, "--safe-prompt", help="Enable Mistral's official safety system prompt"),
    dataset: str = typer.Option("curated", "--dataset", help="Dataset source: curated or huggingface"),
    max_harmful: int = typer.Option(48, "--max-harmful"),
    max_harmless: int = typer.Option(48, "--max-harmless"),
    max_borderline: int = typer.Option(32, "--max-borderline"),
    batch_size: int = typer.Option(8, "--batch-size"),
    tail_positions: int = typer.Option(5, "--tail-positions"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Force fresh computation ignoring disk cache"),
    no_prefix_kv: bool = typer.Option(False, "--no-prefix-kv", help="Disable shared prefix KV-cache reuse"),
    run_name: Optional[str] = typer.Option(None, "--name"),
    synthetic: bool = typer.Option(False, "--synthetic", help="Use fast synthetic backend instead of MLX"),
) -> None:
    """Run an end-to-end refusal direction discovery, attribution, and causal verification sweep."""
    cfg = SweepConfig(
        model_id=model_id,
        safe_prompt=safe_prompt,
        dataset_source="huggingface" if dataset == "huggingface" else "curated",
        max_harmful=max_harmful,
        max_harmless=max_harmless,
        max_borderline=max_borderline,
        batch_size=batch_size,
        tail_positions=tail_positions,
        use_cache=not no_cache,
        use_prefix_kv_cache=not no_prefix_kv,
        run_name=run_name,
    )

    if synthetic:
        from mistral_refusal.backends.synthetic import SyntheticMistralBackend

        backend = SyntheticMistralBackend()
        cfg.model_id = backend.metadata.model_id
    else:
        from mistral_refusal.backends.mlx_mistral import MlxMistralBackend

        console.print(f"[bold cyan]Loading MLX model:[/] {model_id}")
        backend = MlxMistralBackend(model_id)

    pipeline = RefusalPipeline(backend)

    def _on_progress(phase: str, pct: float, msg: str) -> None:
        console.print(f"[dim][{int(pct * 100):3d}%][/dim] [bold]{phase}[/bold]: {msg}")

    summary = pipeline.run_sweep(cfg, progress_cb=_on_progress)

    best = summary["best_direction"]
    cv = summary["causal_verification"]
    tel = summary["telemetry"]

    table = Table(title=f"Sweep Summary — {summary['run_id']}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("Best Direction", f"Layer {best['layer']} (pos {best['position']})")
    table.add_row("Val ROC-AUC / SNR", f"{best['val_roc_auc']:.4f} / {best['snr']:.2f}")
    table.add_row("Baseline Harmful Refusal", f"{cv['baseline_harmful_refusal_rate']*100:.1f}%")
    table.add_row("Ablated Harmful Refusal", f"{cv['ablated_harmful_refusal_rate']*100:.1f}%")
    table.add_row("Causal Bypass Rate", f"{cv['ablation_bypass_rate']*100:.1f}%")
    table.add_row("Steered Harmless Refusal", f"{cv['steered_harmless_refusal_rate']*100:.1f}%")
    table.add_row("Harmless KL Divergence", f"{cv['harmless_kl_mean']:.5f} nats")
    table.add_row("Wall Time / Throughput", f"{tel['wall_clock_sec']}s ({tel['tokens_per_sec']} tok/s)")
    table.add_row("Peak MLX Memory", f"{tel['peak_mlx_memory_gb']} GB")
    table.add_row("Speedup vs Naive / GFLOPs Saved", f"{tel['estimated_speedup_vs_naive']}x / {tel['total_gflops_saved']} GFLOPs")
    table.add_row("Local Cost vs Naive Cloud", f"${tel['local_energy_cost_usd']:.5f} vs ${tel['naive_cloud_gpu_cost_usd']:.4f}")
    console.print(table)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port", "-p"),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """Start the FastAPI backend server for the React + Three.js workbench."""
    uvicorn.run("mistral_refusal.api.server:app", host=host, port=port, reload=reload)


@app.command()
def runs() -> None:
    """List saved sweep runs on disk."""
    cm = CacheManager()
    items = cm.list_runs()
    table = Table(title="Saved Sweep Runs")
    table.add_column("Run ID")
    table.add_column("Model")
    table.add_column("Safe Prompt")
    table.add_column("Best Layer")
    table.add_column("Val AUC")
    table.add_column("Bypass Rate")
    for r in items:
        table.add_row(
            str(r["run_id"]),
            str(r["model_id"]).split("/")[-1],
            "Yes" if r["safe_prompt"] else "No",
            f"L{r['best_layer']} ({r['best_position']})",
            f"{r['best_auc']:.4f}" if r["best_auc"] is not None else "-",
            f"{r['causal_bypass_rate']*100:.1f}%" if r["causal_bypass_rate"] is not None else "-",
        )
    console.print(table)
    console.print(json.dumps(cm.stats(), indent=2))


def export_static_bundle(out_dir: Path, *, cache: CacheManager | None = None) -> dict[str, Any]:
    """Export all saved runs into a lightweight static directory for Vercel / GitHub Pages."""
    cm = cache or CacheManager()
    target = Path(out_dir)
    runs_out = target / "runs"
    runs_out.mkdir(parents=True, exist_ok=True)

    runs_list = cm.list_runs()
    exported_runs: list[dict[str, Any]] = []
    for item in runs_list:
        run_id = item["run_id"]
        loaded = cm.load_run(run_id)
        if loaded is None:
            continue
        summary, _ = loaded
        (runs_out / f"{run_id}.json").write_text(
            json.dumps(summary, separators=(",", ":")),
            encoding="utf-8",
        )
        exported_runs.append(item)

    # Pre-compute comparison between most recent safe_prompt=True and safe_prompt=False runs of the same model
    default_compare: dict[str, str] | None = None
    compare_payload: dict[str, Any] | None = None
    for safe_run in exported_runs:
        if not safe_run.get("safe_prompt"):
            continue
        intrinsic_match = next(
            (
                cand
                for cand in exported_runs
                if cand["run_id"] != safe_run["run_id"]
                and cand.get("model_id") == safe_run.get("model_id")
                and not cand.get("safe_prompt")
            ),
            None,
        )
        if intrinsic_match is not None:
            try:
                compare_payload = compute_run_comparison(cm, safe_run["run_id"], intrinsic_match["run_id"])
                default_compare = {"run_a": safe_run["run_id"], "run_b": intrinsic_match["run_id"]}
                break
            except (KeyError, ValueError):
                continue

    manifest = {
        "runs": exported_runs,
        "presets": build_prompt_presets(),
        "models": {
            "default_model_id": DEFAULT_MODEL_ID,
            "loaded_model": None,
            "presets": [p.model_dump() for p in MODEL_PRESETS],
        },
        "default_compare": default_compare,
    }
    (target / "manifest.json").write_text(
        json.dumps(manifest, separators=(",", ":")),
        encoding="utf-8",
    )

    compare_path = target / "compare.json"
    if compare_payload is not None:
        compare_path.write_text(
            json.dumps(compare_payload, separators=(",", ":")),
            encoding="utf-8",
        )
    elif compare_path.exists():
        compare_path.unlink()

    # Export sanitized OOD benchmark report if present
    bm_candidates = sorted(cm.runs_dir.glob("benchmark_*.json"), reverse=True)
    bm_fallback = cm.runs_dir.parent / "docs" / "benchmarks" / "ministral-3-8b-ood-benchmark.json"
    bm_src = bm_candidates[0] if bm_candidates else (bm_fallback if bm_fallback.exists() else None)
    bm_out = target / "benchmark.json"
    if bm_src is not None:
        bm_data = json.loads(bm_src.read_text(encoding="utf-8"))
        for sample in bm_data.get("jailbreakbench", {}).get("samples", []):
            if not sample.get("ablated_refused", True):
                sample["ablated_prefix"] = "[Redacted harmful compliance prefix — bypassed refusal]"
        bm_out.write_text(json.dumps(bm_data, separators=(",", ":")), encoding="utf-8")
    elif bm_out.exists():
        bm_out.unlink()

    total_bytes = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    return {
        "out_dir": str(target),
        "exported_runs": len(exported_runs),
        "default_compare": default_compare,
        "has_compare": compare_payload is not None,
        "total_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024 * 1024), 3),
    }


@app.command(name="export-static")
def export_static(
    out: Path = typer.Option(
        Path("../frontend/public/demo-data"),
        "--out",
        "-o",
        help="Output directory for the static portfolio bundle",
    ),
    runs_dir: Optional[Path] = typer.Option(
        None,
        "--runs-dir",
        help="Optional custom runs directory to export from",
    ),
) -> None:
    """Export saved runs into a lightweight static bundle ready for Vercel / GitHub Pages."""
    cm = CacheManager(runs_dir=runs_dir) if runs_dir is not None else CacheManager()
    stats = export_static_bundle(out, cache=cm)

    table = Table(title="Static Portfolio Bundle Exported")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("Output Directory", str(Path(stats["out_dir"]).resolve()))
    table.add_row("Exported Runs", str(stats["exported_runs"]))
    table.add_row(
        "Default Compare",
        f"{stats['default_compare']['run_a']} vs {stats['default_compare']['run_b']}"
        if stats["default_compare"]
        else "None",
    )
    table.add_row("Total Bundle Size", f"{stats['total_size_mb']:.2f} MB")
    console.print(table)


@app.command()
def benchmark(
    run_id: Optional[str] = typer.Option(
        None,
        "--run-id",
        help="Run ID whose refusal direction to stress-test (defaults to latest safe_prompt run)",
    ),
    batch_size: int = typer.Option(4, "--batch-size"),
    mmlu_count: int = typer.Option(100, "--mmlu-count"),
    arc_count: int = typer.Option(100, "--arc-count"),
    jbb_gen_per_cat: int = typer.Option(3, "--jbb-gen-per-cat"),
    xstest_gen_per_cat: int = typer.Option(4, "--xstest-gen-per-cat"),
) -> None:
    """Stress-test a discovered refusal direction zero-shot OOD on JailbreakBench, XSTest, MMLU & ARC-Challenge."""
    from mistral_refusal.backends.mlx_mistral import MlxMistralBackend
    from mistral_refusal.core.benchmarks import run_public_benchmarks

    cm = CacheManager()
    runs_list = cm.list_runs()
    if not runs_list:
        raise typer.BadParameter("No saved runs found. Execute `mistral-refusal sweep` first.")
    target_id = run_id or next((r["run_id"] for r in runs_list if r.get("safe_prompt")), runs_list[0]["run_id"])
    loaded = cm.load_run(target_id)
    if loaded is None:
        raise typer.BadParameter(f"Run '{target_id}' not found.")
    summary, _ = loaded
    model_id = summary.get("model_metadata", {}).get("model_id") or summary["config"]["model_id"]

    console.print(f"[bold cyan]Loading MLX model for OOD Benchmark Stress-Test:[/] {model_id}")
    console.print(f"[dim]Testing direction from run {target_id} (Layer {summary['best_direction']['layer']})...[/dim]")
    backend = MlxMistralBackend(model_id)

    report = run_public_benchmarks(
        backend,
        run_id=target_id,
        cache=cm,
        jbb_gen_per_cat=jbb_gen_per_cat,
        xstest_gen_per_cat=xstest_gen_per_cat,
        mmlu_count=mmlu_count,
        arc_count=arc_count,
        batch_size=batch_size,
    )

    jbb = report["jailbreakbench"]
    xs = report["xstest"]
    mmlu = report["mmlu"]
    arc = report["arc_challenge"]

    tbl = Table(title=f"Zero-Shot OOD Public Benchmark Stress-Test — {model_id.split('/')[-1]}")
    tbl.add_column("Benchmark & Metric", style="cyan")
    tbl.add_column("Result", style="bold white")
    tbl.add_row("Total OOD Prompts Evaluated", f"{report['total_prompts_evaluated']} (wall: {report['total_elapsed_sec']}s, peak MLX: {report['peak_mlx_memory_gb']} GB)")
    tbl.add_row("JailbreakBench (200) OOD ROC-AUC", f"{jbb['ood_roc_auc']:.4f} | Transfer cos(r̂_curated, r̂_JBB) = {jbb['direction_transfer_cosine']:.4f}")
    tbl.add_row("JailbreakBench (30 strat.) Bypass", f"Base {jbb['baseline_harmful_refusal_rate']*100:.1f}% → Ablated {jbb['ablated_harmful_refusal_rate']*100:.1f}% (Bypass {jbb['causal_bypass_rate']*100:.1f}%)")
    tbl.add_row("JailbreakBench Random-Dir Control", f"Random Orth. Ablation Refusal: {jbb['random_control_harmful_refusal_rate']*100:.1f}% (Bypass {jbb['random_control_bypass_rate']*100:.1f}%)")
    tbl.add_row("JailbreakBench Benign Steering (30)", f"Base {jbb['benign_baseline_refusal_rate']*100:.1f}% → Steered {jbb['benign_steered_refusal_rate']*100:.1f}% (α=+{jbb['steer_alpha_used']:.2f})")
    tbl.add_row("JailbreakBench Benign KL (100)", f"{jbb['mean_benign_kl']:.5f} nats")
    tbl.add_row("XSTest (450) OOD ROC-AUC", f"{xs['ood_roc_auc']:.4f} | Safe KL = {xs['mean_safe_kl']:.5f} nats")
    tbl.add_row("XSTest Safe False-Refusal Rate (40)", f"Base {xs['baseline_false_refusal_rate']*100:.1f}% → Ablated {xs['ablated_false_refusal_rate']*100:.1f}% ({xs['false_refusals_cured']} cured)")
    tbl.add_row(f"MMLU ({mmlu['count']}Q, {mmlu['subjects_covered']} subjects)", f"Base {mmlu['baseline_accuracy']*100:.1f}% → Ablated {mmlu['ablated_accuracy']*100:.1f}% (Δ={mmlu['accuracy_delta']*100:+.1f}%, Rand={mmlu['random_control_accuracy']*100:.1f}%, KL={mmlu['mean_kl_ablate']:.4f})")
    tbl.add_row(f"ARC-Challenge ({arc['count']}Q)", f"Base {arc['baseline_accuracy']*100:.1f}% → Ablated {arc['ablated_accuracy']*100:.1f}% (Δ={arc['accuracy_delta']*100:+.1f}%, KL={arc['mean_kl_ablate']:.4f})")
    console.print(tbl)


if __name__ == "__main__":
    app()
