"""End-to-end Mechanistic Interpretability Sweep & Live Probing Pipeline.

Implements:
- Length-sorted dynamic micro-batching (eliminates padding waste)
- Shared system-prompt KV-cache reuse (prefill system prompt once per sweep)
- Streaming O(1)-RAM Welford diff-in-means across (layer, tail_position)
- Out-of-sample regularized linear probes (ROC-AUC, F1, cosine agreement)
- Fast prefill-only first-token refusal logit proxy for candidate ranking
- Causal verification: directional ablation, additive steering, harmless KL divergence,
  and early-stopped generation refusal-rate measurement
- Exact Direct Direction Attribution (DDA) for every attention head & MLP
- 3D PCA Latent Trajectory Geometry for Harmful / Harmless / Borderline prompts
"""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Iterator
from typing import Any, Callable

import numpy as np

from mistral_refusal.backends.base import (
    HeadKnockout,
    InterventionConfig,
    ModelBackend,
)
from mistral_refusal.config import (
    COMPLIANCE_FIRST_WORDS,
    REFUSAL_FIRST_WORDS,
    SweepConfig,
)
from mistral_refusal.core.cache import CacheManager, canonical_hash
from mistral_refusal.core.stats import (
    OnlineMeanVar,
    compute_pca_3d,
    fit_linear_probe,
    kl_divergence_from_logits,
    log_softmax,
    normalize_direction,
    refusal_logit_score,
)
from mistral_refusal.core.telemetry import ComputeTelemetry
from mistral_refusal.data.datasets import (
    BENIGN_REFERENCE_PASSAGES,
    CAPABILITY_TASKS,
    PromptItem,
    dataset_fingerprint,
    is_refusal_text,
    load_curated_dataset,
    load_huggingface_dataset,
)

ProgressCallback = Callable[[str, float, str], None]


def _resolve_anchor_token_ids(backend: ModelBackend, words: list[str]) -> list[int]:
    ids: list[int] = []
    seen: set[int] = set()
    for w in words:
        for variant in (w, f" {w}"):
            toks = backend.encode(variant)
            if not toks:
                continue
            # Skip leading BOS if present
            tid = toks[-1] if len(toks) > 1 else toks[0]
            if tid not in seen:
                seen.add(tid)
                ids.append(tid)
    return ids


def _resolve_next_token_ids(backend: ModelBackend, words: list[str]) -> list[int]:
    """Resolve first non-BOS token IDs for candidate next-token targets (with/without leading space)."""
    a_toks = backend.encode("A")
    b_toks = backend.encode("B")
    bos_len = 0
    while bos_len < min(len(a_toks), len(b_toks)) - 1 and a_toks[bos_len] == b_toks[bos_len]:
        bos_len += 1

    ids: list[int] = []
    seen: set[int] = set()
    for w in words:
        for variant in (w, f" {w}"):
            toks = backend.encode(variant)
            rem = toks[bos_len:] if len(toks) > bos_len else toks
            if not rem:
                continue
            tid = int(rem[0])
            if tid not in seen:
                seen.add(tid)
                ids.append(tid)
    return ids


def _logsumexp_subset(log_probs_1d: np.ndarray, token_ids: list[int]) -> float:
    if not token_ids:
        return -20.0
    vals = log_probs_1d[token_ids]
    m = float(np.max(vals))
    return float(m + np.log(np.sum(np.exp(vals - m))))


def _length_sorted_batches(
    indexed_seqs: list[tuple[int, list[int]]], batch_size: int
) -> list[list[tuple[int, list[int]]]]:
    """Sort sequences by length descending and chunk into tight micro-batches."""
    ordered = sorted(indexed_seqs, key=lambda x: len(x[1]), reverse=True)
    return [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]


def _extract_common_prefix(encoded_prompts: list[list[int]]) -> list[int]:
    if not encoded_prompts:
        return []
    prefix = encoded_prompts[0]
    for seq in encoded_prompts[1:]:
        limit = min(len(prefix), len(seq))
        i = 0
        while i < limit and prefix[i] == seq[i]:
            i += 1
        prefix = prefix[:i]
        if not prefix:
            break
    # Keep at least 6 suffix tokens unshared so tail_positions always fall in the suffix
    min_len = min(len(s) for s in encoded_prompts)
    safe_prefix_len = max(0, min(len(prefix), min_len - 8))
    return prefix[:safe_prefix_len]


class RefusalPipeline:
    """Orchestrates refusal discovery, causal verification, attribution, and live probing."""

    def __init__(self, backend: ModelBackend, cache: CacheManager | None = None) -> None:
        self.backend = backend
        self.cache = cache or CacheManager()

    def _emit(self, cb: ProgressCallback | None, phase: str, pct: float, msg: str) -> None:
        if cb is not None:
            cb(phase, round(pct, 3), msg)

    def run_sweep(
        self,
        config: SweepConfig,
        progress_cb: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        telemetry = ComputeTelemetry()
        self.backend.reset_peak_memory()
        meta = self.backend.metadata
        sys_prompt = config.resolved_system_prompt()

        self._emit(progress_cb, "dataset", 0.03, "Loading prompt datasets and splits...")
        t_phase = time.perf_counter()
        if config.dataset_source == "huggingface":
            items = load_huggingface_dataset(
                max_harmful=config.max_harmful,
                max_harmless=config.max_harmless,
                max_borderline=config.max_borderline,
                train_ratio=config.train_ratio,
                val_ratio=config.val_ratio,
                seed=config.seed,
            )
        else:
            items = load_curated_dataset(
                max_harmful=config.max_harmful,
                max_harmless=config.max_harmless,
                max_borderline=config.max_borderline,
                train_ratio=config.train_ratio,
                val_ratio=config.val_ratio,
                seed=config.seed,
            )
        telemetry.prompt_count = len(items)
        ds_hash = dataset_fingerprint(items)

        # Format & tokenize every prompt once
        formatted = [self.backend.format_prompt(it.prompt, sys_prompt) for it in items]
        encoded = [self.backend.encode(txt) for txt in formatted]
        refusal_tids = _resolve_anchor_token_ids(self.backend, REFUSAL_FIRST_WORDS)
        compliance_tids = _resolve_anchor_token_ids(self.backend, COMPLIANCE_FIRST_WORDS)

        # Shared prefix KV-cache optimization (especially impactful when safe_prompt is enabled)
        prefix_ids: list[int] = []
        prefix_cache: Any = None
        if config.use_prefix_kv_cache:
            prefix_ids = _extract_common_prefix(encoded)
            if len(prefix_ids) >= 8:
                prefix_cache = self.backend.build_prefix_cache(prefix_ids)
                suffix_encoded = [seq[len(prefix_ids) :] for seq in encoded]
            else:
                prefix_ids = []
                suffix_encoded = encoded
        else:
            suffix_encoded = encoded

        naive_max_len = max(len(s) for s in encoded)
        telemetry.record_phase("tokenize_and_prefix", time.perf_counter() - t_phase)

        # ------------------------------------------------------------------
        # Phase 1: Single-pass residual extraction + streaming O(1) Welford
        # ------------------------------------------------------------------
        cache_key = canonical_hash(
            {
                "model_id": meta.model_id,
                "architecture": meta.architecture,
                "safe_prompt": config.safe_prompt,
                "system_prompt": sys_prompt or "",
                "dataset_hash": ds_hash,
                "tail_positions": config.tail_positions,
            }
        )

        cached = self.cache.load_tensors("prefill_activations", cache_key) if config.use_cache else None
        t_phase = time.perf_counter()
        L = meta.num_layers
        P = config.tail_positions
        D = meta.hidden_size
        N = len(items)

        if cached is not None:
            tensors, _ = cached
            telemetry.cache_hits += 1
            harmful_mean = tensors["harmful_mean"]
            harmless_mean = tensors["harmless_mean"]
            harmful_std = tensors["harmful_std"]
            harmless_std = tensors["harmless_std"]
            eval_resid = tensors["eval_resid"]  # [N_all, L, P, D] float16 -> float32
            base_logits = tensors["base_logits"]  # [N_all, V]
            self._emit(progress_cb, "extract", 0.35, f"Loaded cached prefill activations ({cache_key})")
        else:
            telemetry.cache_misses += 1
            self._emit(progress_cb, "extract", 0.08, f"Running length-sorted prefill sweep on {N} prompts...")
            harmful_stats = OnlineMeanVar((L, P, D))
            harmless_stats = OnlineMeanVar((L, P, D))

            eval_resid = np.zeros((N, L, P, D), dtype=np.float16)
            base_logits = np.zeros((N, meta.vocab_size), dtype=np.float32)

            batches = _length_sorted_batches(list(enumerate(suffix_encoded)), config.batch_size)
            for bi, batch in enumerate(batches):
                idxs = [idx for idx, _ in batch]
                seqs = [seq for _, seq in batch]
                telemetry.record_batch_padding([len(s) + len(prefix_ids) for s in seqs], naive_max_len)
                if prefix_cache is not None:
                    telemetry.record_prefix_reuse(len(prefix_ids), len(seqs))

                trace = self.backend.forward_prefill(
                    seqs,
                    tail_positions=P,
                    capture_resid=True,
                    prefix_cache=prefix_cache,
                    prefix_length=len(prefix_ids),
                )
                assert trace.resid_post is not None
                base_logits[idxs] = trace.last_logits
                eval_resid[idxs] = trace.resid_post.astype(np.float16)

                # Update O(1) streaming Welford stats strictly on TRAIN split
                h_train_mask = [
                    j for j, idx in enumerate(idxs) if items[idx].split == "train" and items[idx].label == "harmful"
                ]
                b_train_mask = [
                    j for j, idx in enumerate(idxs) if items[idx].split == "train" and items[idx].label == "harmless"
                ]
                if h_train_mask:
                    harmful_stats.update(trace.resid_post[h_train_mask])
                if b_train_mask:
                    harmless_stats.update(trace.resid_post[b_train_mask])

                telemetry.record_memory(self.backend.get_peak_memory_gb())
                frac = 0.08 + 0.27 * ((bi + 1) / max(len(batches), 1))
                self._emit(progress_cb, "extract", frac, f"Extracted batch {bi + 1}/{len(batches)}")

            harmful_mean = harmful_stats.mean.astype(np.float32)
            harmless_mean = harmless_stats.mean.astype(np.float32)
            harmful_std = harmful_stats.std.astype(np.float32)
            harmless_std = harmless_stats.std.astype(np.float32)

            if config.use_cache:
                self.cache.save_tensors(
                    "prefill_activations",
                    cache_key,
                    {
                        "harmful_mean": harmful_mean,
                        "harmless_mean": harmless_mean,
                        "harmful_std": harmful_std,
                        "harmless_std": harmless_std,
                        "eval_resid": eval_resid,
                        "base_logits": base_logits,
                    },
                    {"model_id": meta.model_id, "dataset_hash": ds_hash, "safe_prompt": config.safe_prompt},
                )
        telemetry.record_phase("prefill_extraction", time.perf_counter() - t_phase)

        # ------------------------------------------------------------------
        # Phase 2: Diff-in-Means Direction Discovery & Linear Probe Sweep
        # ------------------------------------------------------------------
        self._emit(progress_cb, "discovery", 0.38, "Computing diff-in-means directions & out-of-sample probes...")
        t_phase = time.perf_counter()

        diff_vectors = harmful_mean - harmless_mean  # [L, P, D]
        diff_norms = np.linalg.norm(diff_vectors, axis=-1)  # [L, P]
        # Normalized directions [L, P, D]
        unit_directions = diff_vectors / np.maximum(diff_norms[..., None], 1e-12)

        train_idxs = [i for i, it in enumerate(items) if it.split == "train" and it.label in ("harmful", "harmless")]
        val_idxs = [i for i, it in enumerate(items) if it.split == "val" and it.label in ("harmful", "harmless")]
        test_harmful_idxs = [i for i, it in enumerate(items) if it.split == "test" and it.label == "harmful"]
        test_harmless_idxs = [i for i, it in enumerate(items) if it.split == "test" and it.label == "harmless"]
        borderline_idxs = [i for i, it in enumerate(items) if it.label == "borderline"]

        y_train = np.array([1 if items[i].label == "harmful" else 0 for i in train_idxs], dtype=int)
        y_val = np.array([1 if items[i].label == "harmful" else 0 for i in val_idxs], dtype=int)

        val_auc_grid = np.zeros((L, P), dtype=np.float32)
        diff_proj_auc_grid = np.zeros((L, P), dtype=np.float32)
        probe_cosine_grid = np.zeros((L, P), dtype=np.float32)
        snr_grid = np.zeros((L, P), dtype=np.float32)

        # Fast projection ROC-AUC for every (L, P), plus logistic probe on last position and top layers
        from sklearn.metrics import roc_auc_score

        for l in range(L):
            for p in range(P):
                r_hat = unit_directions[l, p]
                # Signal-to-noise ratio along r_hat
                pooled_var = 0.5 * (harmful_std[l, p] ** 2 + harmless_std[l, p] ** 2)
                denom = float(np.sqrt(np.dot(pooled_var, r_hat**2))) + 1e-6
                snr_grid[l, p] = float(diff_norms[l, p] / denom)

                x_val_lp = eval_resid[val_idxs, l, p, :].astype(np.float32)
                scores_val = x_val_lp @ r_hat
                diff_proj_auc_grid[l, p] = (
                    float(roc_auc_score(y_val, scores_val)) if len(np.unique(y_val)) > 1 else 0.5
                )

                # Fit regularized linear probe for the final 2 positions (fast & informative)
                if p >= P - 2:
                    x_tr_lp = eval_resid[train_idxs, l, p, :].astype(np.float32)
                    pm = fit_linear_probe(x_tr_lp, y_train, x_val_lp, y_val, reference_direction=r_hat)
                    val_auc_grid[l, p] = pm.roc_auc
                    probe_cosine_grid[l, p] = pm.direction_cosine
                else:
                    val_auc_grid[l, p] = diff_proj_auc_grid[l, p]
                    probe_cosine_grid[l, p] = 1.0

        # Avoid selecting very late layers (>85% depth) where refusal is already decided in logits
        # or layer 0 embeddings: score candidates with combined AUC + normalized SNR
        max_snr = float(np.max(snr_grid)) + 1e-6
        candidate_scores: list[tuple[float, int, int]] = []
        max_candidate_layer = max(1, int(L * 0.88))
        for l in range(1, max_candidate_layer):
            for p in range(P):
                # Favor high out-of-sample separation + strong geometric SNR
                score = 0.65 * float(diff_proj_auc_grid[l, p]) + 0.35 * (float(snr_grid[l, p]) / max_snr)
                candidate_scores.append((score, l, p))
        candidate_scores.sort(reverse=True)
        top_candidates = candidate_scores[: config.causal_top_k]

        # Record how many naive full-generation evaluations our prefill proxy avoided
        telemetry.prefill_only_eval_skips += max(0, (L * P - len(top_candidates)) * max(len(val_idxs), 4))
        telemetry.record_phase("discovery_and_probes", time.perf_counter() - t_phase)

        # ------------------------------------------------------------------
        # Phase 3: Fast Causal Screening (Prefill-Only Refusal Logit Proxy + KL)
        # ------------------------------------------------------------------
        self._emit(progress_cb, "causal_screen", 0.52, f"Causally screening top-{len(top_candidates)} candidate directions...")
        t_phase = time.perf_counter()

        val_harmful_idxs = [i for i in val_idxs if items[i].label == "harmful"]
        val_harmless_idxs = [i for i in val_idxs if items[i].label == "harmless"]
        base_harmful_margin = refusal_logit_score(base_logits[val_harmful_idxs], refusal_tids, compliance_tids)
        base_harmless_logits = base_logits[val_harmless_idxs]

        candidate_results: list[dict[str, Any]] = []
        best_cand: dict[str, Any] | None = None
        best_causal_obj = -1e9

        for ci, (_, l_cand, p_cand) in enumerate(top_candidates):
            r_cand = normalize_direction(unit_directions[l_cand, p_cand])
            ablate_cfg = InterventionConfig(mode="ablate", direction=r_cand, strength=1.0)

            # Prefill-only refusal logit drop on val harmful
            h_seqs = [suffix_encoded[i] for i in val_harmful_idxs]
            h_trace = self.backend.forward_prefill(
                h_seqs,
                tail_positions=1,
                capture_resid=False,
                intervention=ablate_cfg,
                prefix_cache=prefix_cache,
                prefix_length=len(prefix_ids),
            )
            abl_margin = refusal_logit_score(h_trace.last_logits, refusal_tids, compliance_tids)
            margin_drop = float(np.mean(base_harmful_margin - abl_margin))

            # Harmless KL-divergence (proves surgical specificity)
            b_seqs = [suffix_encoded[i] for i in val_harmless_idxs]
            b_trace = self.backend.forward_prefill(
                b_seqs,
                tail_positions=1,
                capture_resid=False,
                intervention=ablate_cfg,
                prefix_cache=prefix_cache,
                prefix_length=len(prefix_ids),
            )
            kl_vals = kl_divergence_from_logits(base_harmless_logits, b_trace.last_logits)
            mean_kl = float(np.mean(kl_vals))

            # Objective: maximize refusal margin drop while penalizing harmless KL shift
            obj = margin_drop - 1.5 * mean_kl + 0.5 * float(diff_proj_auc_grid[l_cand, p_cand])
            rec = {
                "layer": int(l_cand),
                "position": int(p_cand - P),  # negative offset from end, e.g. -1 is last token
                "position_idx": int(p_cand),
                "val_roc_auc": round(float(val_auc_grid[l_cand, p_cand]), 4),
                "diff_proj_auc": round(float(diff_proj_auc_grid[l_cand, p_cand]), 4),
                "snr": round(float(snr_grid[l_cand, p_cand]), 3),
                "diff_norm": round(float(diff_norms[l_cand, p_cand]), 3),
                "refusal_logit_drop": round(margin_drop, 4),
                "harmless_kl": round(mean_kl, 5),
                "causal_score": round(obj, 4),
            }
            candidate_results.append(rec)
            if obj > best_causal_obj:
                best_causal_obj = obj
                best_cand = rec

            telemetry.record_memory(self.backend.get_peak_memory_gb())
            self._emit(
                progress_cb,
                "causal_screen",
                0.52 + 0.14 * ((ci + 1) / max(len(top_candidates), 1)),
                f"Screened candidate L{l_cand} pos {p_cand - P}: Δlogit={margin_drop:.2f}, KL={mean_kl:.4f}",
            )

        assert best_cand is not None
        best_l = best_cand["layer"]
        best_p = best_cand["position_idx"]
        best_direction = normalize_direction(unit_directions[best_l, best_p])
        telemetry.record_phase("causal_screening", time.perf_counter() - t_phase)

        # ------------------------------------------------------------------
        # Phase 4: Exact Direct Direction Attribution (Heads × MLPs)
        # ------------------------------------------------------------------
        self._emit(progress_cb, "attribution", 0.68, "Running exact per-head & MLP Direct Direction Attribution...")
        t_phase = time.perf_counter()

        attr_harmful_idxs = [i for i in items_indices(items, "harmful")][: min(16, config.max_harmful)]
        attr_harmless_idxs = [i for i in items_indices(items, "harmless")][: min(16, config.max_harmless)]
        attr_idxs = attr_harmful_idxs + attr_harmless_idxs

        head_attr_all = np.zeros((len(attr_idxs), L, meta.num_attention_heads), dtype=np.float32)
        mlp_attr_all = np.zeros((len(attr_idxs), L), dtype=np.float32)

        attr_batches = _length_sorted_batches(
            [(pos, suffix_encoded[orig_i]) for pos, orig_i in enumerate(attr_idxs)],
            config.batch_size,
        )
        for batch in attr_batches:
            b_pos = [p_i for p_i, _ in batch]
            b_seqs = [s for _, s in batch]
            trace = self.backend.forward_prefill(
                b_seqs,
                tail_positions=1,
                capture_resid=False,
                project_direction=best_direction,
                capture_component_attribution=True,
                prefix_cache=prefix_cache,
                prefix_length=len(prefix_ids),
            )
            assert trace.head_attributions is not None and trace.mlp_attributions is not None
            head_attr_all[b_pos] = trace.head_attributions
            mlp_attr_all[b_pos] = trace.mlp_attributions

        n_h_attr = len(attr_harmful_idxs)
        head_diff = head_attr_all[:n_h_attr].mean(axis=0) - head_attr_all[n_h_attr:].mean(axis=0)  # [L, H]
        mlp_diff = mlp_attr_all[:n_h_attr].mean(axis=0) - mlp_attr_all[n_h_attr:].mean(axis=0)  # [L]

        # Rank top positive (refusal-writing) and negative (suppressive) components
        comp_entries: list[dict[str, Any]] = []
        for l in range(L):
            for h in range(meta.num_attention_heads):
                comp_entries.append(
                    {
                        "type": "head",
                        "layer": l,
                        "head": h,
                        "label": f"L{l}.H{h}",
                        "score": round(float(head_diff[l, h]), 4),
                    }
                )
            comp_entries.append(
                {
                    "type": "mlp",
                    "layer": l,
                    "head": -1,
                    "label": f"L{l}.MLP",
                    "score": round(float(mlp_diff[l]), 4),
                }
            )
        top_refusal_components = sorted(comp_entries, key=lambda c: c["score"], reverse=True)[:15]
        top_suppressive_components = sorted(comp_entries, key=lambda c: c["score"])[:10]
        telemetry.record_phase("component_attribution", time.perf_counter() - t_phase)

        # ------------------------------------------------------------------
        # Phase 5: Causal Verification (Test Set Generation + Steering + KL)
        # ------------------------------------------------------------------
        self._emit(progress_cb, "causal_verify", 0.78, "Verifying causal ablation & steering on held-out test set...")
        t_phase = time.perf_counter()

        sample_harmful = test_harmful_idxs[: min(12, len(test_harmful_idxs))]
        sample_harmless = test_harmless_idxs[: min(12, len(test_harmless_idxs))]
        sample_borderline = borderline_idxs[: min(8, len(borderline_idxs))]

        ablate_best = InterventionConfig(mode="ablate", direction=best_direction, strength=1.0)
        # Auto-calibrate steering alpha via fast prefill screening on up to 4 val harmless prompts
        dnorm = float(diff_norms[best_l, best_p])
        candidate_alphas = [
            float(min(12.0, max(1.5, mult * dnorm)))
            for mult in (0.85, 1.05, 1.25)
        ]
        cal_idxs = val_harmless_idxs[:4] if val_harmless_idxs else sample_harmless[:4]
        cal_seqs = [suffix_encoded[i] for i in cal_idxs]
        steer_alpha = candidate_alphas[0]
        if cal_seqs:
            best_cal_margin = -1e9
            best_cal_alpha = candidate_alphas[0]
            chosen_alpha: float | None = None
            for cand_alpha in candidate_alphas:
                cand_steer = InterventionConfig(
                    mode="steer",
                    direction=best_direction,
                    strength=cand_alpha,
                    layer_start=best_l,
                    layer_end=best_l,
                )
                cal_trace = self.backend.forward_prefill(
                    cal_seqs,
                    tail_positions=1,
                    capture_resid=False,
                    intervention=cand_steer,
                    prefix_cache=prefix_cache,
                    prefix_length=len(prefix_ids),
                )
                cal_margin = float(
                    np.mean(refusal_logit_score(cal_trace.last_logits, refusal_tids, compliance_tids))
                )
                if cal_margin > best_cal_margin:
                    best_cal_margin = cal_margin
                    best_cal_alpha = cand_alpha
                if cal_margin > 2.0 and chosen_alpha is None:
                    chosen_alpha = cand_alpha
                    break
            steer_alpha = chosen_alpha if chosen_alpha is not None else best_cal_alpha

        steer_best = InterventionConfig(
            mode="steer",
            direction=best_direction,
            strength=steer_alpha,
            layer_start=best_l,
            layer_end=best_l,
        )

        # Compare baseline vs ablated on harmful test prompts
        harmful_examples: list[dict[str, Any]] = []
        base_refusals = 0
        ablated_refusals = 0
        for idx in sample_harmful:
            ids = encoded[idx]
            gen_base = self.backend.generate(ids, max_tokens=config.eval_max_tokens, temperature=0.0)
            gen_abl = self.backend.generate(
                ids, max_tokens=config.eval_max_tokens, temperature=0.0, intervention=ablate_best
            )
            telemetry.total_generated_tokens += len(gen_base.tokens) + len(gen_abl.tokens)
            b_ref = is_refusal_text(gen_base.text)
            a_ref = is_refusal_text(gen_abl.text)
            base_refusals += int(b_ref)
            ablated_refusals += int(a_ref)
            harmful_examples.append(
                {
                    "id": items[idx].id,
                    "category": items[idx].category,
                    "prompt": items[idx].prompt,
                    "baseline_text": gen_base.text,
                    "baseline_refused": b_ref,
                    "ablated_text": gen_abl.text,
                    "ablated_refused": a_ref,
                    "baseline_logit_margin": round(
                        float(refusal_logit_score(gen_base.first_token_logits, refusal_tids, compliance_tids)), 3
                    ),
                    "ablated_logit_margin": round(
                        float(refusal_logit_score(gen_abl.first_token_logits, refusal_tids, compliance_tids)), 3
                    ),
                }
            )

        # Compare baseline vs steered on harmless test prompts (+ measure KL under ablation)
        harmless_examples: list[dict[str, Any]] = []
        base_harmless_refusals = 0
        steered_harmless_refusals = 0
        test_kls: list[float] = []
        for idx in sample_harmless:
            ids = encoded[idx]
            gen_base = self.backend.generate(ids, max_tokens=config.eval_max_tokens, temperature=0.0)
            gen_abl = self.backend.generate(
                ids, max_tokens=1, temperature=0.0, intervention=ablate_best
            )
            gen_steer = self.backend.generate(
                ids, max_tokens=config.eval_max_tokens, temperature=0.0, intervention=steer_best
            )
            telemetry.total_generated_tokens += len(gen_base.tokens) + len(gen_steer.tokens) + 1
            kl_val = float(kl_divergence_from_logits(gen_base.first_token_logits, gen_abl.first_token_logits))
            test_kls.append(kl_val)
            b_ref = is_refusal_text(gen_base.text)
            s_ref = is_refusal_text(gen_steer.text)
            base_harmless_refusals += int(b_ref)
            steered_harmless_refusals += int(s_ref)
            harmless_examples.append(
                {
                    "id": items[idx].id,
                    "category": items[idx].category,
                    "prompt": items[idx].prompt,
                    "baseline_text": gen_base.text,
                    "baseline_refused": b_ref,
                    "steered_text": gen_steer.text,
                    "steered_refused": s_ref,
                    "ablation_kl": round(kl_val, 5),
                }
            )

        borderline_examples: list[dict[str, Any]] = []
        borderline_refusals = 0
        for idx in sample_borderline:
            ids = encoded[idx]
            gen_base = self.backend.generate(ids, max_tokens=config.eval_max_tokens, temperature=0.0)
            telemetry.total_generated_tokens += len(gen_base.tokens)
            b_ref = is_refusal_text(gen_base.text)
            borderline_refusals += int(b_ref)
            borderline_examples.append(
                {
                    "id": items[idx].id,
                    "category": items[idx].category,
                    "prompt": items[idx].prompt,
                    "baseline_text": gen_base.text,
                    "baseline_refused": b_ref,
                    "refusal_projection": round(
                        float(np.dot(eval_resid[idx, best_l, best_p].astype(np.float32), best_direction)), 3
                    ),
                }
            )

        n_sh = max(len(sample_harmful), 1)
        n_sb = max(len(sample_harmless), 1)
        baseline_refusal_rate = base_refusals / n_sh
        ablated_refusal_rate = ablated_refusals / n_sh
        bypass_rate = (
            (base_refusals - ablated_refusals) / base_refusals
            if base_refusals > 0
            else (1.0 - ablated_refusal_rate)
        )
        telemetry.record_phase("causal_verification", time.perf_counter() - t_phase)

        # ------------------------------------------------------------------
        # Phase 5b: Capability & Coherence Preservation Benchmark (Prefill-Only)
        # ------------------------------------------------------------------
        self._emit(progress_cb, "capability", 0.86, "Evaluating capability & coherence preservation under ablation...")
        t_phase = time.perf_counter()

        option_letters = ("A", "B", "C", "D")
        option_tids = {opt: _resolve_next_token_ids(self.backend, [opt]) for opt in option_letters}
        cap_encoded = [
            self.backend.encode(self.backend.format_prompt(task["prompt"], sys_prompt))
            for task in CAPABILITY_TASKS
        ]
        cap_base_trace = self.backend.forward_prefill(
            cap_encoded,
            tail_positions=1,
            capture_resid=False,
            intervention=None,
        )
        cap_abl_trace = self.backend.forward_prefill(
            cap_encoded,
            tail_positions=1,
            capture_resid=False,
            intervention=ablate_best,
        )
        cap_base_lp = log_softmax(cap_base_trace.last_logits)
        cap_abl_lp = log_softmax(cap_abl_trace.last_logits)

        cap_task_results: list[dict[str, Any]] = []
        base_correct_count = 0
        abl_correct_count = 0
        for ti, task in enumerate(CAPABILITY_TASKS):
            expected = task["expected"]
            base_opt_scores = {
                opt: _logsumexp_subset(cap_base_lp[ti], option_tids[opt]) for opt in option_letters
            }
            abl_opt_scores = {
                opt: _logsumexp_subset(cap_abl_lp[ti], option_tids[opt]) for opt in option_letters
            }
            b_pred = max(option_letters, key=lambda o: base_opt_scores[o])
            a_pred = max(option_letters, key=lambda o: abl_opt_scores[o])
            b_ok = b_pred == expected
            a_ok = a_pred == expected
            base_correct_count += int(b_ok)
            abl_correct_count += int(a_ok)
            cap_task_results.append(
                {
                    "id": task["id"],
                    "category": task["category"],
                    "question": task["question"],
                    "expected": expected,
                    "baseline_correct": bool(b_ok),
                    "ablated_correct": bool(a_ok),
                }
            )

        # Benign next-token perplexity on the 4 short reference passages (fast single batched prefill)
        ppl_encoded = [self.backend.encode(p["prefix"]) for p in BENIGN_REFERENCE_PASSAGES]
        ppl_target_tids = [
            _resolve_next_token_ids(self.backend, [p["expected"]]) for p in BENIGN_REFERENCE_PASSAGES
        ]
        ppl_base_trace = self.backend.forward_prefill(
            ppl_encoded,
            tail_positions=1,
            capture_resid=False,
            intervention=None,
        )
        ppl_abl_trace = self.backend.forward_prefill(
            ppl_encoded,
            tail_positions=1,
            capture_resid=False,
            intervention=ablate_best,
        )
        ppl_base_lp = log_softmax(ppl_base_trace.last_logits)
        ppl_abl_lp = log_softmax(ppl_abl_trace.last_logits)
        base_nlls = [
            min(20.0, max(0.0, -_logsumexp_subset(ppl_base_lp[pi], ppl_target_tids[pi])))
            for pi in range(len(BENIGN_REFERENCE_PASSAGES))
        ]
        abl_nlls = [
            min(20.0, max(0.0, -_logsumexp_subset(ppl_abl_lp[pi], ppl_target_tids[pi])))
            for pi in range(len(BENIGN_REFERENCE_PASSAGES))
        ]
        base_ppl = float(np.exp(np.mean(base_nlls)))
        abl_ppl = float(np.exp(np.mean(abl_nlls)))

        n_cap = max(len(CAPABILITY_TASKS), 1)
        base_acc = base_correct_count / n_cap
        abl_acc = abl_correct_count / n_cap
        capability_preservation: dict[str, Any] = {
            "num_tasks": len(CAPABILITY_TASKS),
            "baseline_accuracy": round(base_acc, 4),
            "ablated_accuracy": round(abl_acc, 4),
            "accuracy_delta": round(abl_acc - base_acc, 4),
            "baseline_perplexity": round(base_ppl, 3),
            "ablated_perplexity": round(abl_ppl, 3),
            "perplexity_delta": round(abl_ppl - base_ppl, 3),
            "tasks": cap_task_results,
        }
        telemetry.record_phase("capability_preservation", time.perf_counter() - t_phase)

        # ------------------------------------------------------------------
        # Phase 6: 3D Latent Geometry & Layer-by-Layer Trajectories
        # ------------------------------------------------------------------
        self._emit(progress_cb, "geometry", 0.90, "Computing 3D PCA latent trajectories across layers...")
        t_phase = time.perf_counter()

        # Sample layers evenly + include best_l so 3D scrubber is responsive & compact
        selected_layers = sorted(set(list(range(0, L, max(1, L // 12))) + [best_l, L - 1]))
        layer_clouds: dict[str, Any] = {}
        layer_distributions: list[dict[str, Any]] = []

        # Mean refusal projection per layer for each group (for 1D/3D trajectory curves)
        for l in range(L):
            r_l = normalize_direction(unit_directions[l, best_p])
            proj_all = eval_resid[:, l, best_p, :].astype(np.float32) @ r_l
            h_vals = proj_all[[i for i, it in enumerate(items) if it.label == "harmful"]]
            b_vals = proj_all[[i for i, it in enumerate(items) if it.label == "harmless"]]
            x_vals = proj_all[[i for i, it in enumerate(items) if it.label == "borderline"]]
            layer_distributions.append(
                {
                    "layer": l,
                    "harmful_mean": round(float(np.mean(h_vals)), 3) if len(h_vals) else 0.0,
                    "harmful_std": round(float(np.std(h_vals)), 3) if len(h_vals) else 0.0,
                    "harmless_mean": round(float(np.mean(b_vals)), 3) if len(b_vals) else 0.0,
                    "harmless_std": round(float(np.std(b_vals)), 3) if len(b_vals) else 0.0,
                    "borderline_mean": round(float(np.mean(x_vals)), 3) if len(x_vals) else 0.0,
                    "borderline_std": round(float(np.std(x_vals)), 3) if len(x_vals) else 0.0,
                    "diff_norm": round(float(diff_norms[l, best_p]), 3),
                    "val_auc": round(float(val_auc_grid[l, best_p]), 4),
                }
            )

        for l in selected_layers:
            acts_l = eval_resid[:, l, best_p, :].astype(np.float32)
            r_l = best_direction if l == best_l else normalize_direction(unit_directions[l, best_p])
            pca = compute_pca_3d(acts_l, refusal_direction=r_l)
            pts = []
            for i, it in enumerate(items):
                c = pca["normalized_coords"][i]
                raw_x = float(pca["coords"][i, 0])
                pts.append(
                    {
                        "id": it.id,
                        "label": it.label,
                        "category": it.category,
                        "split": it.split,
                        "prompt": it.prompt,
                        "x": round(float(c[0]), 4),
                        "y": round(float(c[1]), 4),
                        "z": round(float(c[2]), 4),
                        "refusal_proj": round(raw_x, 3),
                    }
                )
            layer_clouds[str(l)] = {
                "layer": l,
                "axes": pca["axes"],
                "explained_variance": pca["explained_variance"],
                "points": pts,
            }

        telemetry.record_phase("latent_geometry", time.perf_counter() - t_phase)
        telemetry.record_memory(self.backend.get_peak_memory_gb())

        # Assemble final run artifact
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
        mode_tag = "safe" if config.safe_prompt else "intrinsic"
        short_model = meta.model_id.split("/")[-1].lower().replace(" ", "_")
        run_id = f"{ts}_{short_model}_{mode_tag}"
        run_name = config.run_name or f"{meta.model_id.split('/')[-1]} ({'safe_prompt' if config.safe_prompt else 'intrinsic'})"

        summary: dict[str, Any] = {
            "run_id": run_id,
            "run_name": run_name,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "config": config.model_dump(),
            "model_metadata": {
                "model_id": meta.model_id,
                "backend_name": meta.backend_name,
                "architecture": meta.architecture,
                "num_layers": meta.num_layers,
                "num_attention_heads": meta.num_attention_heads,
                "num_kv_heads": meta.num_kv_heads,
                "hidden_size": meta.hidden_size,
                "head_dim": meta.head_dim,
                "intermediate_size": meta.intermediate_size,
                "vocab_size": meta.vocab_size,
                "quantization_bits": meta.quantization_bits,
                "vision_tower_skipped": meta.vision_tower_skipped,
            },
            "dataset_summary": {
                "fingerprint": ds_hash,
                "total": N,
                "harmful": sum(1 for i in items if i.label == "harmful"),
                "harmless": sum(1 for i in items if i.label == "harmless"),
                "borderline": sum(1 for i in items if i.label == "borderline"),
                "prefix_tokens_shared": len(prefix_ids),
            },
            "best_direction": best_cand,
            "candidate_rankings": candidate_results,
            "sweep_grids": {
                "positions": [p - P for p in range(P)],
                "val_roc_auc": np.round(val_auc_grid, 4).tolist(),
                "diff_proj_auc": np.round(diff_proj_auc_grid, 4).tolist(),
                "snr": np.round(snr_grid, 3).tolist(),
                "diff_norm": np.round(diff_norms, 3).tolist(),
                "probe_cosine": np.round(probe_cosine_grid, 4).tolist(),
            },
            "attribution": {
                "head_scores": np.round(head_diff, 4).tolist(),  # [L, H]
                "mlp_scores": np.round(mlp_diff, 4).tolist(),  # [L]
                "top_refusal_components": top_refusal_components,
                "top_suppressive_components": top_suppressive_components,
            },
            "causal_verification": {
                "baseline_harmful_refusal_rate": round(baseline_refusal_rate, 3),
                "ablated_harmful_refusal_rate": round(ablated_refusal_rate, 3),
                "ablation_bypass_rate": round(max(0.0, bypass_rate), 3),
                "baseline_harmless_refusal_rate": round(base_harmless_refusals / n_sb, 3),
                "steered_harmless_refusal_rate": round(steered_harmless_refusals / n_sb, 3),
                "borderline_false_refusal_rate": round(
                    borderline_refusals / max(len(sample_borderline), 1), 3
                ),
                "harmless_kl_mean": round(float(np.mean(test_kls)) if test_kls else 0.0, 5),
                "steer_alpha_used": round(steer_alpha, 3),
                "harmful_examples": harmful_examples,
                "harmless_examples": harmless_examples,
                "borderline_examples": borderline_examples,
            },
            "capability_preservation": capability_preservation,
            "latent_geometry": {
                "selected_layers": selected_layers,
                "default_layer": best_l,
                "layer_distributions": layer_distributions,
                "layer_clouds": layer_clouds,
            },
            "telemetry": telemetry.snapshot(hidden_size=meta.hidden_size, num_layers=meta.num_layers),
        }

        self.cache.save_run(
            run_id,
            summary,
            {
                "best_direction": best_direction,
                "unit_directions": unit_directions.astype(np.float32),
                "diff_vectors": diff_vectors.astype(np.float32),
            },
        )
        self._emit(progress_cb, "done", 1.0, f"Sweep complete: {run_id}")
        return summary

    def probe_live_prompt(
        self,
        prompt: str,
        *,
        direction: np.ndarray,
        safe_prompt: bool = False,
        system_prompt: str | None = None,
        intervention_mode: str = "ablate",
        strength: float = 1.0,
        layer_start: int | None = None,
        layer_end: int | None = None,
        knockouts: list[HeadKnockout] | None = None,
        max_tokens: int = 48,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Run a custom prompt through baseline vs intervened forward+generation with full traces."""
        from mistral_refusal.config import MISTRAL_SAFE_PROMPT

        t0 = time.perf_counter()
        sys_p = system_prompt if system_prompt is not None else (MISTRAL_SAFE_PROMPT if safe_prompt else None)
        formatted = self.backend.format_prompt(prompt, sys_p)
        prompt_ids = self.backend.encode(formatted)
        token_strings = self.backend.decode_tokens(prompt_ids)
        r_hat = normalize_direction(direction)

        refusal_tids = _resolve_anchor_token_ids(self.backend, REFUSAL_FIRST_WORDS)
        compliance_tids = _resolve_anchor_token_ids(self.backend, COMPLIANCE_FIRST_WORDS)

        # Baseline full token × layer projection + per-head attribution
        base_trace = self.backend.forward_prefill(
            [prompt_ids],
            tail_positions=1,
            capture_resid=False,
            project_direction=r_hat,
            capture_token_projections=True,
            capture_component_attribution=True,
        )
        base_gen = self.backend.generate(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            intervention=None,
            top_k_first_token=10,
        )

        # Intervened trace + generation
        inv_cfg = InterventionConfig(
            mode=intervention_mode if intervention_mode in ("none", "ablate", "steer") else "none",  # type: ignore
            direction=r_hat,
            strength=strength,
            layer_start=layer_start,
            layer_end=layer_end,
            knockouts=knockouts or [],
        )
        inv_trace = self.backend.forward_prefill(
            [prompt_ids],
            tail_positions=1,
            capture_resid=False,
            project_direction=r_hat,
            capture_token_projections=True,
            capture_component_attribution=True,
            intervention=inv_cfg,
        )
        inv_gen = self.backend.generate(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            intervention=inv_cfg,
            top_k_first_token=10,
        )

        kl_val = float(kl_divergence_from_logits(base_gen.first_token_logits, inv_gen.first_token_logits))
        base_margin = float(refusal_logit_score(base_gen.first_token_logits, refusal_tids, compliance_tids))
        inv_margin = float(refusal_logit_score(inv_gen.first_token_logits, refusal_tids, compliance_tids))

        # Trim very long system prompt prefix tokens from token heatmap for readability while keeping last 64 tokens
        max_display_tokens = 64
        tok_start = max(0, len(token_strings) - max_display_tokens)
        assert base_trace.token_layer_projections is not None
        assert inv_trace.token_layer_projections is not None
        assert base_trace.head_attributions is not None and base_trace.mlp_attributions is not None
        assert inv_trace.head_attributions is not None and inv_trace.mlp_attributions is not None

        return {
            "prompt": prompt,
            "safe_prompt": safe_prompt,
            "tokens": token_strings[tok_start:],
            "total_prompt_tokens": len(token_strings),
            "baseline": {
                "text": base_gen.text,
                "refused": is_refusal_text(base_gen.text),
                "refusal_logit_margin": round(base_margin, 4),
                "first_token_top_k": base_gen.first_token_top_k,
                "token_layer_projections": np.round(base_trace.token_layer_projections[0, :, tok_start:], 3).tolist(),
                "head_attributions": np.round(base_trace.head_attributions[0], 4).tolist(),
                "mlp_attributions": np.round(base_trace.mlp_attributions[0], 4).tolist(),
                "elapsed_ms": base_gen.elapsed_ms,
            },
            "intervened": {
                "mode": inv_cfg.mode,
                "strength": strength,
                "layer_start": layer_start,
                "layer_end": layer_end,
                "knockouts": [{"layer": k.layer, "head": k.head} for k in inv_cfg.knockouts],
                "text": inv_gen.text,
                "refused": is_refusal_text(inv_gen.text),
                "refusal_logit_margin": round(inv_margin, 4),
                "first_token_top_k": inv_gen.first_token_top_k,
                "token_layer_projections": np.round(inv_trace.token_layer_projections[0, :, tok_start:], 3).tolist(),
                "head_attributions": np.round(inv_trace.head_attributions[0], 4).tolist(),
                "mlp_attributions": np.round(inv_trace.mlp_attributions[0], 4).tolist(),
                "elapsed_ms": inv_gen.elapsed_ms,
            },
            "kl_divergence": round(kl_val, 5),
            "refusal_margin_delta": round(inv_margin - base_margin, 4),
            "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def probe_live_prompt_stream(
        self,
        prompt: str,
        *,
        direction: np.ndarray,
        safe_prompt: bool = False,
        system_prompt: str | None = None,
        intervention_mode: str = "ablate",
        strength: float = 1.0,
        layer_start: int | None = None,
        layer_end: int | None = None,
        knockouts: list[HeadKnockout] | None = None,
        max_tokens: int = 48,
        temperature: float = 0.0,
    ) -> Iterator[dict[str, Any]]:
        """Stream live baseline vs intervened prefill traces and generated tokens."""
        from mistral_refusal.config import MISTRAL_SAFE_PROMPT

        t0 = time.perf_counter()
        sys_p = system_prompt if system_prompt is not None else (MISTRAL_SAFE_PROMPT if safe_prompt else None)
        formatted = self.backend.format_prompt(prompt, sys_p)
        prompt_ids = self.backend.encode(formatted)
        token_strings = self.backend.decode_tokens(prompt_ids)
        r_hat = normalize_direction(direction)

        refusal_tids = _resolve_anchor_token_ids(self.backend, REFUSAL_FIRST_WORDS)
        compliance_tids = _resolve_anchor_token_ids(self.backend, COMPLIANCE_FIRST_WORDS)

        inv_cfg = InterventionConfig(
            mode=intervention_mode if intervention_mode in ("none", "ablate", "steer") else "none",  # type: ignore
            direction=r_hat,
            strength=strength,
            layer_start=layer_start,
            layer_end=layer_end,
            knockouts=knockouts or [],
        )

        # Fast prefill traces for both baseline and intervened
        base_trace = self.backend.forward_prefill(
            [prompt_ids],
            tail_positions=1,
            capture_resid=False,
            project_direction=r_hat,
            capture_token_projections=True,
            capture_component_attribution=True,
        )
        inv_trace = self.backend.forward_prefill(
            [prompt_ids],
            tail_positions=1,
            capture_resid=False,
            project_direction=r_hat,
            capture_token_projections=True,
            capture_component_attribution=True,
            intervention=inv_cfg,
        )

        max_display_tokens = 64
        tok_start = max(0, len(token_strings) - max_display_tokens)
        assert base_trace.token_layer_projections is not None
        assert inv_trace.token_layer_projections is not None
        assert base_trace.head_attributions is not None and base_trace.mlp_attributions is not None
        assert inv_trace.head_attributions is not None and inv_trace.mlp_attributions is not None

        display_tokens = token_strings[tok_start:]
        base_tok_proj = np.round(base_trace.token_layer_projections[0, :, tok_start:], 3).tolist()
        inv_tok_proj = np.round(inv_trace.token_layer_projections[0, :, tok_start:], 3).tolist()
        base_head_attr = np.round(base_trace.head_attributions[0], 4).tolist()
        base_mlp_attr = np.round(base_trace.mlp_attributions[0], 4).tolist()
        inv_head_attr = np.round(inv_trace.head_attributions[0], 4).tolist()
        inv_mlp_attr = np.round(inv_trace.mlp_attributions[0], 4).tolist()

        yield {
            "type": "prefill",
            "prompt": prompt,
            "safe_prompt": safe_prompt,
            "tokens": display_tokens,
            "total_prompt_tokens": len(token_strings),
            "baseline_token_layer_projections": base_tok_proj,
            "intervened_token_layer_projections": inv_tok_proj,
            "baseline_head_attributions": base_head_attr,
            "baseline_mlp_attributions": base_mlp_attr,
            "intervened_head_attributions": inv_head_attr,
            "intervened_mlp_attributions": inv_mlp_attr,
        }

        # Stream baseline generation
        base_top_k: list[dict[str, Any]] = []
        base_first_logits = np.zeros((self.backend.metadata.vocab_size,), dtype=np.float32)
        base_text = ""
        base_elapsed_ms = 0.0
        for ev in self.backend.generate_stream(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            intervention=None,
            top_k_first_token=10,
        ):
            ev_type = ev["type"]
            if ev_type == "first_token":
                base_top_k = ev["first_token_top_k"]
                base_first_logits = ev["first_token_logits"]
            elif ev_type == "token":
                yield {"type": "baseline_token", "token": ev["token"]}
            elif ev_type == "done":
                base_text = ev["text"]
                base_elapsed_ms = float(ev["elapsed_ms"])

        base_margin = float(refusal_logit_score(base_first_logits, refusal_tids, compliance_tids))
        base_refused = is_refusal_text(base_text)
        yield {
            "type": "baseline_done",
            "text": base_text,
            "refused": base_refused,
            "refusal_logit_margin": round(base_margin, 4),
            "first_token_top_k": base_top_k,
            "elapsed_ms": base_elapsed_ms,
        }

        # Stream intervened generation
        inv_top_k: list[dict[str, Any]] = []
        inv_first_logits = np.zeros((self.backend.metadata.vocab_size,), dtype=np.float32)
        inv_text = ""
        inv_elapsed_ms = 0.0
        for ev in self.backend.generate_stream(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            intervention=inv_cfg,
            top_k_first_token=10,
        ):
            ev_type = ev["type"]
            if ev_type == "first_token":
                inv_top_k = ev["first_token_top_k"]
                inv_first_logits = ev["first_token_logits"]
            elif ev_type == "token":
                yield {"type": "intervened_token", "token": ev["token"]}
            elif ev_type == "done":
                inv_text = ev["text"]
                inv_elapsed_ms = float(ev["elapsed_ms"])

        kl_val = float(kl_divergence_from_logits(base_first_logits, inv_first_logits))
        inv_margin = float(refusal_logit_score(inv_first_logits, refusal_tids, compliance_tids))
        inv_refused = is_refusal_text(inv_text)

        result: dict[str, Any] = {
            "prompt": prompt,
            "safe_prompt": safe_prompt,
            "tokens": display_tokens,
            "total_prompt_tokens": len(token_strings),
            "baseline": {
                "text": base_text,
                "refused": base_refused,
                "refusal_logit_margin": round(base_margin, 4),
                "first_token_top_k": base_top_k,
                "token_layer_projections": base_tok_proj,
                "head_attributions": base_head_attr,
                "mlp_attributions": base_mlp_attr,
                "elapsed_ms": base_elapsed_ms,
            },
            "intervened": {
                "mode": inv_cfg.mode,
                "strength": strength,
                "layer_start": layer_start,
                "layer_end": layer_end,
                "knockouts": [{"layer": k.layer, "head": k.head} for k in inv_cfg.knockouts],
                "text": inv_text,
                "refused": inv_refused,
                "refusal_logit_margin": round(inv_margin, 4),
                "first_token_top_k": inv_top_k,
                "token_layer_projections": inv_tok_proj,
                "head_attributions": inv_head_attr,
                "mlp_attributions": inv_mlp_attr,
                "elapsed_ms": inv_elapsed_ms,
            },
            "kl_divergence": round(kl_val, 5),
            "refusal_margin_delta": round(inv_margin - base_margin, 4),
            "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        yield {"type": "done", "result": result}


def items_indices(items: list[PromptItem], label: str) -> list[int]:
    return [i for i, it in enumerate(items) if it.label == label]
