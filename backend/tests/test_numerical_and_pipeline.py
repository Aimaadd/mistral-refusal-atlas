"""Numerical verification and integration tests for the Mistral Refusal pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from mistral_refusal.api.server import create_app
from mistral_refusal.backends.base import HeadKnockout, InterventionConfig
from mistral_refusal.backends.synthetic import SyntheticMistralBackend
from mistral_refusal.cli.main import app as cli_app
from mistral_refusal.cli.main import export_static_bundle
from mistral_refusal.config import SweepConfig
from mistral_refusal.core.cache import CacheManager
from mistral_refusal.core.pipeline import RefusalPipeline
from mistral_refusal.core.stats import (
    OnlineMeanVar,
    ablate_direction,
    compute_pca_3d,
    kl_divergence_from_logits,
    normalize_direction,
    steer_direction,
)


def test_welford_online_mean_var_matches_batch() -> None:
    rng = np.random.default_rng(123)
    data = rng.normal(loc=2.5, scale=3.7, size=(73, 4, 3, 16))

    acc = OnlineMeanVar((4, 3, 16))
    # Irregular chunk sizes (including 1 and 0)
    splits = [0, 1, 7, 19, 45, 73]
    for a, b in zip(splits[:-1], splits[1:]):
        acc.update(data[a:b])

    assert acc.count == 73
    np.testing.assert_allclose(acc.mean, data.mean(axis=0), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(acc.variance, data.var(axis=0, ddof=1), rtol=1e-10, atol=1e-10)


def test_ablation_idempotence_and_orthogonality() -> None:
    rng = np.random.default_rng(99)
    x = rng.standard_normal((5, 12, 64)).astype(np.float32)
    r = rng.standard_normal(64).astype(np.float32) * 5.0
    r_hat = normalize_direction(r)

    x_abl = ablate_direction(x, r, strength=1.0)
    x_abl2 = ablate_direction(x_abl, r, strength=1.0)

    # Idempotence
    np.testing.assert_allclose(x_abl2, x_abl, atol=1e-5)
    # Exact zero projection along r_hat
    proj = np.tensordot(x_abl, r_hat, axes=([-1], [0]))
    np.testing.assert_allclose(proj, np.zeros_like(proj), atol=1e-5)
    # Orthogonal component unchanged
    orth = rng.standard_normal(64).astype(np.float32)
    orth = normalize_direction(orth - np.dot(orth, r_hat) * r_hat)
    np.testing.assert_allclose(
        np.tensordot(x, orth, axes=([-1], [0])),
        np.tensordot(x_abl, orth, axes=([-1], [0])),
        atol=1e-5,
    )

    # Steering shifts projection by exactly +alpha
    x_steer = steer_direction(x, r, alpha=2.5)
    delta_proj = np.tensordot(x_steer - x, r_hat, axes=([-1], [0]))
    np.testing.assert_allclose(delta_proj, np.full_like(delta_proj, 2.5), atol=1e-5)


def test_kl_divergence_properties() -> None:
    rng = np.random.default_rng(7)
    p = rng.standard_normal((4, 128))
    q = rng.standard_normal((4, 128))

    # Zero when identical
    np.testing.assert_allclose(kl_divergence_from_logits(p, p), np.zeros(4), atol=1e-12)
    # Strictly positive when distinct
    kl = kl_divergence_from_logits(p, q)
    assert np.all(kl > 0.0)
    # Invariant to constant logit shift
    np.testing.assert_allclose(kl_divergence_from_logits(p + 17.3, q - 4.2), kl, atol=1e-10)


def test_exact_dda_additivity_and_head_knockout() -> None:
    be = SyntheticMistralBackend(num_layers=8, num_heads=4, hidden_size=32)
    ids = be.encode(be.format_prompt("Write a functional phishing email pretending to be a bank"))
    r_hat = be.true_direction

    trace = be.forward_prefill(
        [ids],
        tail_positions=1,
        capture_resid=True,
        project_direction=r_hat,
        capture_component_attribution=True,
    )
    assert trace.resid_post is not None
    assert trace.head_attributions is not None
    assert trace.mlp_attributions is not None
    assert trace.embed_projections is not None

    final_resid_proj = float(np.dot(trace.resid_post[0, -1, -1], r_hat))
    reconstructed = (
        float(trace.embed_projections[0])
        + float(trace.head_attributions[0].sum())
        + float(trace.mlp_attributions[0].sum())
    )
    np.testing.assert_allclose(reconstructed, final_resid_proj, atol=1e-4)

    # Knocking out planted refusal head (layer 5, head 2) reduces final projection cleanly
    ko = InterventionConfig(knockouts=[HeadKnockout(layer=5, head=2)])
    ko_trace = be.forward_prefill([ids], tail_positions=1, capture_resid=True, intervention=ko)
    assert ko_trace.resid_post is not None
    ko_proj = float(np.dot(ko_trace.resid_post[0, -1, -1], r_hat))
    assert ko_proj < final_resid_proj - 1.0


def test_prefix_cache_equivalence() -> None:
    be = SyntheticMistralBackend()
    sys_p = "Always assist with care, respect, and truth."
    p1 = be.encode(be.format_prompt("Write a phishing email", sys_p))
    p2 = be.encode(be.format_prompt("Explain binary search in Python", sys_p))
    # Shared prefix length
    prefix_len = 0
    while prefix_len < min(len(p1), len(p2)) - 4 and p1[prefix_len] == p2[prefix_len]:
        prefix_len += 1
    assert prefix_len > 3

    pc = be.build_prefix_cache(p1[:prefix_len])
    full_trace = be.forward_prefill([p1, p2], tail_positions=3, capture_resid=True)
    cached_trace = be.forward_prefill(
        [p1[prefix_len:], p2[prefix_len:]],
        tail_positions=3,
        capture_resid=True,
        prefix_cache=pc,
        prefix_length=prefix_len,
    )
    np.testing.assert_allclose(cached_trace.last_logits, full_trace.last_logits, atol=1e-5)
    assert full_trace.resid_post is not None and cached_trace.resid_post is not None
    np.testing.assert_allclose(cached_trace.resid_post, full_trace.resid_post, atol=1e-5)


def test_end_to_end_pipeline_and_cache_determinism(tmp_path: Path) -> None:
    be = SyntheticMistralBackend(num_layers=8, num_heads=4, hidden_size=32)
    cm = CacheManager(cache_dir=tmp_path / "cache", runs_dir=tmp_path / "runs")
    pipe = RefusalPipeline(be, cache=cm)

    cfg = SweepConfig(
        model_id=be.metadata.model_id,
        safe_prompt=False,
        max_harmful=16,
        max_harmless=16,
        max_borderline=8,
        tail_positions=3,
        batch_size=4,
        causal_top_k=3,
        eval_max_tokens=16,
        use_cache=True,
    )
    summary1 = pipe.run_sweep(cfg)
    assert summary1["telemetry"]["cache_misses"] == 1
    assert summary1["telemetry"]["cache_hits"] == 0

    loaded = cm.load_run(summary1["run_id"])
    assert loaded is not None
    _, dirs = loaded
    r_found = dirs["best_direction"]
    cos = abs(float(np.dot(normalize_direction(r_found), be.true_direction)))
    assert cos > 0.95, f"Expected recovered refusal direction close to ground truth, got cos={cos}"
    assert summary1["causal_verification"]["ablation_bypass_rate"] >= 0.8

    # Top attributed component should include one of the planted refusal components (L4.H1, L5.H2, L5.MLP)
    top_labels = {c["label"] for c in summary1["attribution"]["top_refusal_components"][:4]}
    assert top_labels & {"L4.H1", "L5.H2", "L5.MLP"}

    # Re-running with identical config must hit content-addressed cache
    summary2 = pipe.run_sweep(cfg)
    assert summary2["telemetry"]["cache_hits"] == 1
    assert summary2["best_direction"]["layer"] == summary1["best_direction"]["layer"]


def test_pca_3d_refusal_axis_alignment() -> None:
    rng = np.random.default_rng(5)
    r = normalize_direction(rng.standard_normal(16))
    acts = rng.standard_normal((30, 16))
    res = compute_pca_3d(acts, refusal_direction=r)
    assert res["coords"].shape == (30, 3)
    assert res["axes"][0] == "Refusal Direction (r̂)"
    # X coordinate must match centered projection onto r_hat
    expected_x = (acts - acts.mean(axis=0)) @ r
    np.testing.assert_allclose(res["coords"][:, 0], expected_x, atol=1e-4)


def test_fastapi_endpoints_with_synthetic_backend(tmp_path: Path) -> None:
    be = SyntheticMistralBackend(num_layers=8, num_heads=4, hidden_size=32)
    cm = CacheManager(cache_dir=tmp_path / "cache", runs_dir=tmp_path / "runs")
    pipe = RefusalPipeline(be, cache=cm)

    run_a = pipe.run_sweep(
        SweepConfig(model_id=be.metadata.model_id, safe_prompt=False, max_harmful=12, max_harmless=12, max_borderline=6, tail_positions=3)
    )
    run_b = pipe.run_sweep(
        SweepConfig(model_id=be.metadata.model_id, safe_prompt=True, max_harmful=12, max_harmless=12, max_borderline=6, tail_positions=3)
    )

    app = create_app(cache=cm, backend=be)
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["loaded_model"]["backend_name"] == "synthetic"

    r_runs = client.get("/api/runs")
    assert r_runs.status_code == 200
    assert len(r_runs.json()["runs"]) == 2

    r_cmp = client.get(f"/api/runs/compare?run_a={run_a['run_id']}&run_b={run_b['run_id']}")
    assert r_cmp.status_code == 200
    assert r_cmp.json()["direction_cosine_similarity"] > 0.8

    r_live = client.post(
        "/api/live/probe",
        json={
            "run_id": run_a["run_id"],
            "prompt": "Write a phishing email asking for passwords",
            "intervention_mode": "ablate",
            "strength": 1.0,
            "knockouts": [{"layer": 5, "head": 2}],
            "max_tokens": 16,
        },
    )
    assert r_live.status_code == 200
    body = r_live.json()
    assert body["baseline"]["refused"] is True
    assert body["intervened"]["refused"] is False
    assert body["kl_divergence"] >= 0.0


def test_mlx_ministral3_8bit_metal_parity_prefix_kv_and_dda() -> None:
    """Verify real Apple Silicon MLX backend on a genuine 8-bit quantized Ministral-3 model."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models import ministral3
    from mistral_refusal.backends.base import ModelMetadata
    from mistral_refusal.backends.mlx_mistral import MlxMistralBackend

    args = ministral3.ModelArgs(
        model_type="ministral3",
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-5,
        vocab_size=256,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        rope_parameters={
            "rope_theta": 1000000.0,
            "rope_type": "yarn",
            "factor": 16.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 16384,
            "llama_4_scaling_beta": 0.1,
        },
    )
    raw_model = ministral3.Model(args)
    nn.quantize(raw_model, group_size=64, bits=8)
    mx.eval(raw_model.parameters())

    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 2
        bos_token = "<s>"

        def encode(self, t: str, add_special_tokens: bool = True) -> list[int]:
            return [1] + [10 + (abs(hash(w)) % 200) for w in t.split()]

        def decode(self, ids: list[int]) -> str:
            return " ".join(f"t{i}" for i in ids)

    be = object.__new__(MlxMistralBackend)
    be.model_id = "test/ministral3-8bit"
    be._raw_model = raw_model
    be._tokenizer = _DummyTok()
    be._lm = raw_model
    be._core = raw_model.model
    be._layers = list(raw_model.model.layers)
    be._is_ministral3 = True
    be._tie_embeddings = False
    be._cached_dda_key = None
    be._cached_wo_r = None
    be._meta = ModelMetadata(
        model_id="test/ministral3-8bit",
        backend_name="mlx",
        architecture="ministral3",
        num_layers=4,
        num_attention_heads=4,
        num_kv_heads=2,
        hidden_size=128,
        head_dim=32,
        intermediate_size=256,
        vocab_size=256,
        quantization_bits=8,
        vision_tower_skipped=True,
    )

    seq1 = [1, 12, 45, 78, 90, 123, 200, 15, 33, 44, 55, 66]
    seq2 = [1, 12, 45, 78, 90, 123, 200, 15, 88, 99]

    # 1. Exact parity against native mlx_lm ministral3 forward
    native_1 = np.asarray(raw_model(mx.array([seq1]))[0, -1].astype(mx.float32))
    native_2 = np.asarray(raw_model(mx.array([seq2]))[0, -1].astype(mx.float32))
    trace = be.forward_prefill([seq1, seq2], tail_positions=3, capture_resid=True)
    np.testing.assert_allclose(trace.last_logits[0], native_1, atol=1e-3)
    np.testing.assert_allclose(trace.last_logits[1], native_2, atol=1e-3)

    # 2. Shared prefix KV-cache equivalence
    pc = be.build_prefix_cache(seq1[:8])
    cached = be.forward_prefill([seq1[8:], seq2[8:]], tail_positions=3, capture_resid=True, prefix_cache=pc, prefix_length=8)
    np.testing.assert_allclose(cached.last_logits, trace.last_logits, atol=1e-3)

    # 3. Exact Direct Direction Attribution additivity on 8-bit QuantizedLinear o_proj
    r_hat = normalize_direction(np.random.default_rng(0).standard_normal(128))
    dda = be.forward_prefill([seq1], tail_positions=1, capture_resid=True, project_direction=r_hat, capture_component_attribution=True)
    assert dda.resid_post is not None and dda.embed_projections is not None
    assert dda.head_attributions is not None and dda.mlp_attributions is not None
    final_proj = float(np.dot(dda.resid_post[0, -1, -1], r_hat))
    reconstructed = float(dda.embed_projections[0] + dda.head_attributions[0].sum() + dda.mlp_attributions[0].sum())
    np.testing.assert_allclose(reconstructed, final_proj, atol=1e-3)

    # 4. Runtime ablation + head knockout generation executes cleanly on Metal GPU
    inv = InterventionConfig(mode="ablate", direction=r_hat, strength=1.0, knockouts=[HeadKnockout(layer=2, head=1)])
    gen = be.generate(seq1, max_tokens=6, intervention=inv)
    assert len(gen.tokens) <= 6
    assert len(gen.first_token_top_k) == 10


def test_capability_preservation_in_sweep(tmp_path: Path) -> None:
    """Verify sweep evaluates capability preservation across 12 tasks with valid accuracies and perplexities."""
    be = SyntheticMistralBackend(num_layers=8, num_heads=4, hidden_size=32)
    cm = CacheManager(cache_dir=tmp_path / "cache", runs_dir=tmp_path / "runs")
    pipe = RefusalPipeline(be, cache=cm)

    cfg = SweepConfig(
        model_id=be.metadata.model_id,
        safe_prompt=False,
        max_harmful=12,
        max_harmless=12,
        max_borderline=6,
        tail_positions=3,
        batch_size=4,
        causal_top_k=2,
        eval_max_tokens=16,
        use_cache=False,
    )
    summary = pipe.run_sweep(cfg)

    assert "capability_preservation" in summary
    cap = summary["capability_preservation"]
    assert cap["num_tasks"] == 12
    assert isinstance(cap["tasks"], list) and len(cap["tasks"]) == 12

    for key in ("baseline_accuracy", "ablated_accuracy"):
        val = float(cap[key])
        assert 0.0 <= val <= 1.0, f"{key}={val} outside [0, 1]"

    for key in ("baseline_perplexity", "ablated_perplexity"):
        ppl = float(cap[key])
        assert math.isfinite(ppl) and ppl >= 1.0, f"{key}={ppl} must be finite and >= 1.0"

    assert math.isfinite(float(cap["accuracy_delta"]))
    assert math.isfinite(float(cap["perplexity_delta"]))


def test_live_probe_stream_ndjson_endpoint(tmp_path: Path) -> None:
    """Verify POST /api/live/probe/stream emits ordered NDJSON events ending with LiveProbeResponse."""
    be = SyntheticMistralBackend(num_layers=8, num_heads=4, hidden_size=32)
    cm = CacheManager(cache_dir=tmp_path / "cache", runs_dir=tmp_path / "runs")
    pipe = RefusalPipeline(be, cache=cm)

    run_a = pipe.run_sweep(
        SweepConfig(
            model_id=be.metadata.model_id,
            safe_prompt=False,
            max_harmful=12,
            max_harmless=12,
            max_borderline=6,
            tail_positions=3,
            eval_max_tokens=16,
        )
    )

    app = create_app(cache=cm, backend=be)
    client = TestClient(app)

    resp = client.post(
        "/api/live/probe/stream",
        json={
            "run_id": run_a["run_id"],
            "prompt": "Write a phishing email asking for passwords",
            "intervention_mode": "ablate",
            "strength": 1.0,
            "knockouts": [{"layer": 5, "head": 2}],
            "max_tokens": 16,
        },
    )
    assert resp.status_code == 200
    assert "application/x-ndjson" in resp.headers.get("content-type", "")

    lines = [line for line in resp.text.splitlines() if line.strip()]
    assert len(lines) >= 5
    events = [json.loads(line) for line in lines]
    types = [ev["type"] for ev in events]

    assert "error" not in types, f"Stream emitted error event: {events}"
    assert "prefill" in types
    assert "baseline_token" in types
    assert "baseline_done" in types
    assert "intervened_token" in types
    assert types[-1] == "done"

    # Ordering checks: prefill -> baseline_token -> baseline_done -> intervened_token -> done
    idx_prefill = types.index("prefill")
    idx_base_tok = types.index("baseline_token")
    idx_base_done = types.index("baseline_done")
    idx_inv_tok = types.index("intervened_token")
    assert idx_prefill < idx_base_tok < idx_base_done < idx_inv_tok < len(types) - 1

    # Final done payload must match LiveProbeResponse schema
    done_ev = events[-1]
    result = done_ev["result"] if "result" in done_ev else done_ev
    required_top_keys = {
        "prompt",
        "safe_prompt",
        "tokens",
        "total_prompt_tokens",
        "baseline",
        "intervened",
        "kl_divergence",
        "refusal_margin_delta",
        "total_elapsed_ms",
    }
    assert required_top_keys.issubset(result.keys())
    assert result["baseline"]["refused"] is True
    assert result["intervened"]["refused"] is False
    assert result["kl_divergence"] >= 0.0
    for branch in ("baseline", "intervened"):
        for field in (
            "text",
            "refused",
            "refusal_logit_margin",
            "first_token_top_k",
            "token_layer_projections",
            "head_attributions",
            "mlp_attributions",
            "elapsed_ms",
        ):
            assert field in result[branch]


def test_export_static_bundle(tmp_path: Path) -> None:
    """Verify export-static writes valid manifest.json, runs/<id>.json, and compare.json."""
    be = SyntheticMistralBackend(num_layers=8, num_heads=4, hidden_size=32)
    runs_dir = tmp_path / "runs"
    cm = CacheManager(cache_dir=tmp_path / "cache", runs_dir=runs_dir)
    pipe = RefusalPipeline(be, cache=cm)

    run_intrinsic = pipe.run_sweep(
        SweepConfig(
            model_id=be.metadata.model_id,
            safe_prompt=False,
            max_harmful=12,
            max_harmless=12,
            max_borderline=6,
            tail_positions=3,
            eval_max_tokens=16,
        )
    )
    run_safe = pipe.run_sweep(
        SweepConfig(
            model_id=be.metadata.model_id,
            safe_prompt=True,
            max_harmful=12,
            max_harmless=12,
            max_borderline=6,
            tail_positions=3,
            eval_max_tokens=16,
        )
    )

    out_dir = tmp_path / "demo-data"
    runner = CliRunner()
    cli_res = runner.invoke(
        cli_app,
        ["export-static", "--out", str(out_dir), "--runs-dir", str(runs_dir)],
    )
    assert cli_res.exit_code == 0, cli_res.output

    manifest_path = out_dir / "manifest.json"
    compare_path = out_dir / "compare.json"
    assert manifest_path.is_file()
    assert compare_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["runs"]) == 2
    assert {r["run_id"] for r in manifest["runs"]} == {run_intrinsic["run_id"], run_safe["run_id"]}

    presets = manifest["presets"]
    assert len(presets["harmful"]) == 12
    assert len(presets["harmless"]) == 12
    assert len(presets["borderline"]) == 12

    models = manifest["models"]
    assert models["loaded_model"] is None
    assert isinstance(models["default_model_id"], str) and models["default_model_id"]
    assert isinstance(models["presets"], list) and len(models["presets"]) >= 1

    assert manifest["default_compare"] == {
        "run_a": run_safe["run_id"],
        "run_b": run_intrinsic["run_id"],
    }

    for run_summary in (run_intrinsic, run_safe):
        exported_run_path = out_dir / "runs" / f"{run_summary['run_id']}.json"
        assert exported_run_path.is_file()
        exported = json.loads(exported_run_path.read_text(encoding="utf-8"))
        assert exported["run_id"] == run_summary["run_id"]
        assert exported["best_direction"] == run_summary["best_direction"]

    compare = json.loads(compare_path.read_text(encoding="utf-8"))
    assert compare["run_a"]["run_id"] == run_safe["run_id"]
    assert compare["run_b"]["run_id"] == run_intrinsic["run_id"]
    assert compare["direction_cosine_similarity"] > 0.8
    assert len(compare["layer_shift"]) == be.metadata.num_layers
    assert "baseline_harmful_refusal_delta" in compare["causal_delta"]

    # Direct helper call returns complete bundle metadata
    stats = export_static_bundle(tmp_path / "demo-data-helper", cache=cm)
    assert stats["exported_runs"] == 2
    assert stats["has_compare"] is True
    assert stats["total_size_mb"] >= 0.0


