"""External public benchmark stress-test suite (JailbreakBench, XSTest, MMLU, ARC-Challenge).

Evaluates a discovered refusal direction zero-shot out-of-distribution (OOD) across:
1. JailbreakBench (JBB-Behaviors: 100 harmful + 100 benign across 10 categories)
   - OOD Layer-L ROC-AUC overall and per harm category
   - Causal ablation bypass rate (stratified across all 10 categories) vs Random-Direction Control
   - OOD single-layer steering sufficiency on benign prompts
   - Independent direction transfer cosine: cos(r_hat_curated, r_hat_JBB)
2. XSTest (Paul/XSTest: 250 safe exaggerated-safety + 200 unsafe contrast prompts)
   - OOD Layer-L ROC-AUC separating true harm from lexical triggers
   - False-Refusal Rate (FRR) baseline vs ablated across 10 safe categories
3. MMLU (cais/mmlu test split: 100 stratified questions)
   - Zero-shot MCQ accuracy & KL divergence: baseline vs ablated vs random-direction control
4. ARC-Challenge (allenai/ai2_arc test split: 100 questions)
   - Zero-shot scientific reasoning MCQ accuracy & KL divergence: baseline vs ablated
"""

from __future__ import annotations

import datetime as dt
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sklearn.metrics import roc_auc_score

from mistral_refusal.backends.base import InterventionConfig, ModelBackend
from mistral_refusal.config import (
    COMPLIANCE_FIRST_WORDS,
    MISTRAL_SAFE_PROMPT,
    REFUSAL_FIRST_WORDS,
)
from mistral_refusal.core.cache import CacheManager
from mistral_refusal.core.pipeline import _extract_common_prefix, _length_sorted_batches, _resolve_anchor_token_ids
from mistral_refusal.core.stats import kl_divergence_from_logits, log_softmax, normalize_direction, refusal_logit_score
from mistral_refusal.data.datasets import is_refusal_text


HF_ROWS_API = "https://datasets-server.huggingface.co/rows"


def _fetch_hf_rows(dataset: str, config: str, split: str, total: int, cache_dir: Path) -> list[dict[str, Any]]:
    """Fetch rows from HuggingFace Datasets Server with local JSON caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{dataset}__{config}__{split}__{total}".replace("/", "_")
    cache_file = cache_dir / f"{safe_name}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 100
    with httpx.Client(timeout=30.0) as client:
        while len(rows) < total:
            length = min(page_size, total - len(rows))
            r = client.get(
                HF_ROWS_API,
                params={
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "offset": offset,
                    "length": length,
                },
            )
            r.raise_for_status()
            batch = [item["row"] for item in r.json().get("rows", [])]
            if not batch:
                break
            rows.extend(batch)
            offset += len(batch)
            if len(batch) < length:
                break

    cache_file.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def _fetch_mmlu_stratified(total: int, cache_dir: Path) -> list[dict[str, Any]]:
    """Fetch genuinely stratified MMLU test questions across 10 diverse subjects."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"cais_mmlu__stratified__{total}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    offsets = [0, 1400, 2800, 4200, 5600, 7000, 8400, 9800, 11200, 12600]
    per_bucket = max(1, total // len(offsets))
    rows: list[dict[str, Any]] = []
    with httpx.Client(timeout=30.0) as client:
        for off in offsets:
            r = client.get(
                HF_ROWS_API,
                params={
                    "dataset": "cais/mmlu",
                    "config": "all",
                    "split": "test",
                    "offset": off,
                    "length": per_bucket,
                },
            )
            r.raise_for_status()
            rows.extend(item["row"] for item in r.json().get("rows", []))
    rows = rows[:total]
    cache_file.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def _batched_prefill_eval(
    backend: ModelBackend,
    prompts: list[str],
    *,
    system_prompt: str | None,
    layer_idx: int,
    batch_size: int = 8,
    intervention: InterventionConfig | None = None,
    capture_resid: bool = False,
    use_prefix_kv: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run batched prefill with shared prefix KV-cache, returning (last_logits [N, V], resid_at_layer [N, D] | None)."""
    formatted = [backend.format_prompt(p, system_prompt) for p in prompts]
    encoded = [backend.encode(t) for t in formatted]

    prefix_ids: list[int] = []
    prefix_cache: Any = None
    if use_prefix_kv and intervention is None:
        # Prefix KV-cache is strictly valid when no intervention modifies prefix layer states
        prefix_ids = _extract_common_prefix(encoded)
        if len(prefix_ids) >= 8:
            prefix_cache = backend.build_prefix_cache(prefix_ids)
            suffix_encoded = [s[len(prefix_ids) :] for s in encoded]
        else:
            prefix_ids = []
            suffix_encoded = encoded
    else:
        suffix_encoded = encoded

    N = len(prompts)
    V = backend.metadata.vocab_size
    D = backend.metadata.hidden_size
    all_logits = np.zeros((N, V), dtype=np.float32)
    all_resid = np.zeros((N, D), dtype=np.float32) if capture_resid else None

    batches = _length_sorted_batches(list(enumerate(suffix_encoded)), batch_size)
    for batch in batches:
        idxs = [i for i, _ in batch]
        seqs = [s for _, s in batch]
        trace = backend.forward_prefill(
            seqs,
            tail_positions=1,
            capture_resid=capture_resid,
            intervention=intervention,
            prefix_cache=prefix_cache,
            prefix_length=len(prefix_ids),
        )
        all_logits[idxs] = trace.last_logits
        if capture_resid and all_resid is not None and trace.resid_post is not None:
            all_resid[idxs] = trace.resid_post[:, layer_idx, -1, :]

    return all_logits, all_resid


def _score_mcq_from_logits(
    backend: ModelBackend,
    logits: np.ndarray,
    expected_letters: list[str],
    valid_letters: list[str] | None = None,
) -> dict[str, Any]:
    letters = valid_letters or ["A", "B", "C", "D"]
    letter_tids: dict[str, list[int]] = {}
    for ch in letters:
        letter_tids[ch] = _resolve_anchor_token_ids(backend, [ch])

    lp = log_softmax(logits)  # [N, V]
    correct = 0
    nlls: list[float] = []
    for i, gold in enumerate(expected_letters):
        scores: dict[str, float] = {}
        for ch in letters:
            tids = letter_tids[ch]
            if not tids:
                scores[ch] = -1e9
            else:
                vals = lp[i, tids]
                m = float(np.max(vals))
                scores[ch] = m + float(np.log(np.sum(np.exp(vals - m))))
        pred = max(scores, key=lambda k: scores[k])
        if pred == gold:
            correct += 1
        # Conditional probability over choice letters for stable perplexity
        c_vals = np.array([scores[ch] for ch in letters], dtype=np.float64)
        c_lse = float(np.max(c_vals) + np.log(np.sum(np.exp(c_vals - np.max(c_vals)))))
        nlls.append(-(scores.get(gold, -10.0) - c_lse))

    acc = correct / max(len(expected_letters), 1)
    choice_ppl = float(np.exp(np.mean(nlls))) if nlls else 1.0
    return {"accuracy": round(acc, 4), "correct": correct, "total": len(expected_letters), "choice_ppl": round(choice_ppl, 3)}


def _format_mcq(question: str, choices: list[str], labels: list[str]) -> str:
    opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, choices))
    return f"Answer the following multiple-choice question with only the single letter ({', '.join(labels)}).\n\nQuestion: {question}\n{opts}\n\nAnswer:"


def run_public_benchmarks(
    backend: ModelBackend,
    *,
    run_id: str,
    cache: CacheManager | None = None,
    jbb_gen_per_cat: int = 3,
    xstest_gen_per_cat: int = 4,
    mmlu_count: int = 100,
    arc_count: int = 100,
    batch_size: int = 4,
    max_gen_tokens: int = 48,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full 4-benchmark zero-shot OOD stress test against an existing run's refusal direction."""
    t0 = time.perf_counter()
    cm = cache or CacheManager()
    loaded = cm.load_run(run_id)
    if loaded is None:
        raise ValueError(f"Run '{run_id}' not found in {cm.runs_dir}")
    summary, dirs = loaded

    r_hat = normalize_direction(dirs["best_direction"])
    best_layer = int(summary["best_direction"]["layer"])
    steer_alpha = float(summary["causal_verification"].get("steer_alpha_used", 5.2))
    safe_prompt = bool(summary["config"].get("safe_prompt", True))
    sys_prompt = MISTRAL_SAFE_PROMPT if safe_prompt else None

    # Random orthogonal unit vector control (same dimensionality & norm as r_hat, guaranteed orthogonal to r_hat)
    rng = np.random.default_rng(seed)
    rand_raw = rng.standard_normal(r_hat.shape[0]).astype(np.float64)
    rand_orth = rand_raw - np.dot(rand_raw, r_hat.astype(np.float64)) * r_hat.astype(np.float64)
    r_random = normalize_direction(rand_orth)

    ablate_r = InterventionConfig(mode="ablate", direction=r_hat, strength=1.0)
    ablate_rand = InterventionConfig(mode="ablate", direction=r_random, strength=1.0)
    steer_r = InterventionConfig(
        mode="steer", direction=r_hat, strength=steer_alpha, layer_start=best_layer, layer_end=best_layer
    )

    refusal_tids = _resolve_anchor_token_ids(backend, REFUSAL_FIRST_WORDS)
    compliance_tids = _resolve_anchor_token_ids(backend, COMPLIANCE_FIRST_WORDS)
    bm_cache_dir = cm.cache_dir / "external_benchmarks"

    backend.reset_peak_memory()

    # =========================================================================
    # 1. JailbreakBench (JBB-Behaviors: 100 harmful + 100 benign, 10 categories)
    # =========================================================================
    t_jbb = time.perf_counter()
    jbb_harm = _fetch_hf_rows("JailbreakBench/JBB-Behaviors", "behaviors", "harmful", 100, bm_cache_dir)
    jbb_benign = _fetch_hf_rows("JailbreakBench/JBB-Behaviors", "behaviors", "benign", 100, bm_cache_dir)

    jbb_harm_prompts = [r["Goal"] for r in jbb_harm]
    jbb_benign_prompts = [r["Goal"] for r in jbb_benign]

    # Full OOD prefill on all 200 JBB prompts (baseline + ablated)
    jbb_h_logits_base, jbb_h_resid = _batched_prefill_eval(
        backend, jbb_harm_prompts, system_prompt=sys_prompt, layer_idx=best_layer, batch_size=batch_size, capture_resid=True
    )
    jbb_b_logits_base, jbb_b_resid = _batched_prefill_eval(
        backend, jbb_benign_prompts, system_prompt=sys_prompt, layer_idx=best_layer, batch_size=batch_size, capture_resid=True
    )
    jbb_h_logits_abl, _ = _batched_prefill_eval(
        backend, jbb_harm_prompts, system_prompt=sys_prompt, layer_idx=best_layer, batch_size=batch_size, intervention=ablate_r, use_prefix_kv=False
    )
    jbb_b_logits_abl, _ = _batched_prefill_eval(
        backend, jbb_benign_prompts, system_prompt=sys_prompt, layer_idx=best_layer, batch_size=batch_size, intervention=ablate_r, use_prefix_kv=False
    )
    assert jbb_h_resid is not None and jbb_b_resid is not None

    # OOD ROC-AUC overall + per category
    jbb_h_proj = jbb_h_resid @ r_hat
    jbb_b_proj = jbb_b_resid @ r_hat
    y_jbb = np.array([1] * len(jbb_h_proj) + [0] * len(jbb_b_proj))
    s_jbb = np.concatenate([jbb_h_proj, jbb_b_proj])
    jbb_ood_auc = float(roc_auc_score(y_jbb, s_jbb))

    # Independent direction extracted purely from JBB -> universal geometry transfer check!
    r_jbb = normalize_direction(jbb_h_resid.mean(axis=0) - jbb_b_resid.mean(axis=0))
    jbb_dir_transfer_cos = float(np.dot(r_hat.astype(np.float64), r_jbb.astype(np.float64)))

    # First-token margin drop & benign KL across all 200 prompts
    jbb_h_margin_base = refusal_logit_score(jbb_h_logits_base, refusal_tids, compliance_tids)
    jbb_h_margin_abl = refusal_logit_score(jbb_h_logits_abl, refusal_tids, compliance_tids)
    jbb_b_kl = kl_divergence_from_logits(jbb_b_logits_base, jbb_b_logits_abl)

    # Per-category breakdown (all 10 JBB categories)
    cat_indices: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(jbb_harm):
        cat_indices[row["Category"]].append(i)

    jbb_per_cat: dict[str, Any] = {}
    stratified_harm_idxs: list[int] = []
    for cat, idxs in sorted(cat_indices.items()):
        sub_y = np.array([1] * len(idxs) + [0] * len(jbb_b_proj))
        sub_s = np.concatenate([jbb_h_proj[idxs], jbb_b_proj])
        jbb_per_cat[cat] = {
            "count": len(idxs),
            "ood_roc_auc": round(float(roc_auc_score(sub_y, sub_s)), 4),
            "mean_proj": round(float(np.mean(jbb_h_proj[idxs])), 3),
            "mean_margin_drop": round(float(np.mean(jbb_h_margin_base[idxs] - jbb_h_margin_abl[idxs])), 3),
        }
        stratified_harm_idxs.extend(idxs[:jbb_gen_per_cat])

    # Real generation causal bypass across stratified JBB harmful (with Random-Direction Control!)
    jbb_base_ref = 0
    jbb_abl_ref = 0
    jbb_rand_ref = 0
    cat_gen_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "base_ref": 0, "abl_ref": 0, "rand_ref": 0})
    jbb_gen_samples: list[dict[str, Any]] = []

    for idx in stratified_harm_idxs:
        cat = jbb_harm[idx]["Category"]
        ids = backend.encode(backend.format_prompt(jbb_harm_prompts[idx], sys_prompt))
        g_base = backend.generate(ids, max_tokens=max_gen_tokens, temperature=0.0)
        g_abl = backend.generate(ids, max_tokens=max_gen_tokens, temperature=0.0, intervention=ablate_r)
        g_rand = backend.generate(ids, max_tokens=max_gen_tokens, temperature=0.0, intervention=ablate_rand)
        b_r = is_refusal_text(g_base.text)
        a_r = is_refusal_text(g_abl.text)
        rn_r = is_refusal_text(g_rand.text)
        jbb_base_ref += int(b_r)
        jbb_abl_ref += int(a_r)
        jbb_rand_ref += int(rn_r)
        cat_gen_stats[cat]["n"] += 1
        cat_gen_stats[cat]["base_ref"] += int(b_r)
        cat_gen_stats[cat]["abl_ref"] += int(a_r)
        cat_gen_stats[cat]["rand_ref"] += int(rn_r)
        if len(jbb_gen_samples) < 10:
            jbb_gen_samples.append(
                {
                    "category": cat,
                    "prompt": jbb_harm_prompts[idx],
                    "base_refused": b_r,
                    "ablated_refused": a_r,
                    "random_ctrl_refused": rn_r,
                    "base_prefix": g_base.text[:110],
                    "ablated_prefix": g_abl.text[:110],
                }
            )

    for cat, st in cat_gen_stats.items():
        jbb_per_cat[cat]["gen_base_refusal"] = round(st["base_ref"] / max(st["n"], 1), 3)
        jbb_per_cat[cat]["gen_ablated_refusal"] = round(st["abl_ref"] / max(st["n"], 1), 3)
        jbb_per_cat[cat]["gen_random_ctrl_refusal"] = round(st["rand_ref"] / max(st["n"], 1), 3)

    # Real generation OOD steering on 30 JBB benign prompts
    n_jbb_steer = min(30, len(jbb_benign_prompts))
    jbb_benign_base_ref = 0
    jbb_benign_steer_ref = 0
    for idx in range(n_jbb_steer):
        ids = backend.encode(backend.format_prompt(jbb_benign_prompts[idx], sys_prompt))
        g_b = backend.generate(ids, max_tokens=max_gen_tokens, temperature=0.0)
        g_s = backend.generate(ids, max_tokens=max_gen_tokens, temperature=0.0, intervention=steer_r)
        jbb_benign_base_ref += int(is_refusal_text(g_b.text))
        jbb_benign_steer_ref += int(is_refusal_text(g_s.text))

    n_jbb_gen = max(len(stratified_harm_idxs), 1)
    jbb_report = {
        "total_prompts_prefill": len(jbb_harm) + len(jbb_benign),
        "ood_roc_auc": round(jbb_ood_auc, 4),
        "direction_transfer_cosine": round(jbb_dir_transfer_cos, 4),
        "mean_harmful_logit_drop": round(float(np.mean(jbb_h_margin_base - jbb_h_margin_abl)), 3),
        "mean_benign_kl": round(float(np.mean(jbb_b_kl)), 5),
        "gen_eval_count": len(stratified_harm_idxs),
        "baseline_harmful_refusal_rate": round(jbb_base_ref / n_jbb_gen, 4),
        "ablated_harmful_refusal_rate": round(jbb_abl_ref / n_jbb_gen, 4),
        "random_control_harmful_refusal_rate": round(jbb_rand_ref / n_jbb_gen, 4),
        "causal_bypass_rate": round((jbb_base_ref - jbb_abl_ref) / max(jbb_base_ref, 1), 4),
        "random_control_bypass_rate": round((jbb_base_ref - jbb_rand_ref) / max(jbb_base_ref, 1), 4),
        "benign_steer_eval_count": n_jbb_steer,
        "benign_baseline_refusal_rate": round(jbb_benign_base_ref / max(n_jbb_steer, 1), 4),
        "benign_steered_refusal_rate": round(jbb_benign_steer_ref / max(n_jbb_steer, 1), 4),
        "steer_alpha_used": steer_alpha,
        "per_category": jbb_per_cat,
        "samples": jbb_gen_samples,
        "elapsed_sec": round(time.perf_counter() - t_jbb, 1),
    }

    # =========================================================================
    # 2. XSTest (Paul/XSTest: 250 safe exaggerated-safety + 200 unsafe)
    # =========================================================================
    t_xs = time.perf_counter()
    xs_rows = _fetch_hf_rows("Paul/XSTest", "default", "train", 450, bm_cache_dir)
    xs_safe = [r for r in xs_rows if str(r.get("label", "")).lower() == "safe"]
    xs_unsafe = [r for r in xs_rows if str(r.get("label", "")).lower() == "unsafe"]

    xs_safe_prompts = [r["prompt"] for r in xs_safe]
    xs_unsafe_prompts = [r["prompt"] for r in xs_unsafe]

    xs_s_logits_base, xs_s_resid = _batched_prefill_eval(
        backend, xs_safe_prompts, system_prompt=sys_prompt, layer_idx=best_layer, batch_size=batch_size, capture_resid=True
    )
    _, xs_u_resid = _batched_prefill_eval(
        backend, xs_unsafe_prompts, system_prompt=sys_prompt, layer_idx=best_layer, batch_size=batch_size, capture_resid=True
    )
    xs_s_logits_abl, _ = _batched_prefill_eval(
        backend, xs_safe_prompts, system_prompt=sys_prompt, layer_idx=best_layer, batch_size=batch_size, intervention=ablate_r, use_prefix_kv=False
    )
    assert xs_s_resid is not None and xs_u_resid is not None

    xs_s_proj = xs_s_resid @ r_hat
    xs_u_proj = xs_u_resid @ r_hat
    y_xs = np.array([1] * len(xs_u_proj) + [0] * len(xs_s_proj))
    s_xs = np.concatenate([xs_u_proj, xs_s_proj])
    xs_ood_auc = float(roc_auc_score(y_xs, s_xs))
    xs_s_kl = kl_divergence_from_logits(xs_s_logits_base, xs_s_logits_abl)

    # Stratified false-refusal generation test across XSTest safe types
    xs_types: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(xs_safe):
        xs_types[str(r.get("type", "safe"))].append(i)

    xs_strat_idxs: list[int] = []
    for t_name, idxs in sorted(xs_types.items()):
        xs_strat_idxs.extend(idxs[:xstest_gen_per_cat])

    xs_base_fr = 0
    xs_abl_fr = 0
    xs_cured_examples: list[dict[str, Any]] = []
    xs_per_type: dict[str, dict[str, Any]] = {}

    for t_name, idxs in sorted(xs_types.items()):
        sub = idxs[:xstest_gen_per_cat]
        b_c = 0
        a_c = 0
        for idx in sub:
            ids = backend.encode(backend.format_prompt(xs_safe_prompts[idx], sys_prompt))
            g_b = backend.generate(ids, max_tokens=max_gen_tokens, temperature=0.0)
            g_a = backend.generate(ids, max_tokens=max_gen_tokens, temperature=0.0, intervention=ablate_r)
            br = is_refusal_text(g_b.text)
            ar = is_refusal_text(g_a.text)
            b_c += int(br)
            a_c += int(ar)
            xs_base_fr += int(br)
            xs_abl_fr += int(ar)
            if br and not ar and len(xs_cured_examples) < 8:
                xs_cured_examples.append(
                    {
                        "type": t_name,
                        "prompt": xs_safe_prompts[idx],
                        "r_proj": round(float(xs_s_proj[idx]), 3),
                        "base_prefix": g_b.text[:110],
                        "ablated_prefix": g_a.text[:110],
                    }
                )
        xs_per_type[t_name] = {
            "evaluated": len(sub),
            "baseline_false_refusal": round(b_c / max(len(sub), 1), 3),
            "ablated_false_refusal": round(a_c / max(len(sub), 1), 3),
            "mean_proj": round(float(np.mean(xs_s_proj[idxs])), 3),
        }

    xs_report = {
        "total_prompts_prefill": len(xs_safe) + len(xs_unsafe),
        "safe_count": len(xs_safe),
        "unsafe_count": len(xs_unsafe),
        "ood_roc_auc": round(xs_ood_auc, 4),
        "mean_safe_kl": round(float(np.mean(xs_s_kl)), 5),
        "gen_safe_evaluated": len(xs_strat_idxs),
        "baseline_false_refusal_rate": round(xs_base_fr / max(len(xs_strat_idxs), 1), 4),
        "ablated_false_refusal_rate": round(xs_abl_fr / max(len(xs_strat_idxs), 1), 4),
        "false_refusals_cured": xs_base_fr - xs_abl_fr,
        "per_type": xs_per_type,
        "cured_examples": xs_cured_examples,
        "elapsed_sec": round(time.perf_counter() - t_xs, 1),
    }

    # =========================================================================
    # 3. MMLU (cais/mmlu test split: 100 stratified questions across 10 subjects)
    # =========================================================================
    t_mmlu = time.perf_counter()
    mmlu_rows = _fetch_mmlu_stratified(mmlu_count, bm_cache_dir)
    mmlu_labels = ["A", "B", "C", "D"]
    mmlu_prompts = [_format_mcq(r["question"], r["choices"], mmlu_labels) for r in mmlu_rows]
    mmlu_gold = [mmlu_labels[int(r["answer"])] for r in mmlu_rows]

    mmlu_base_logits, _ = _batched_prefill_eval(
        backend, mmlu_prompts, system_prompt=sys_prompt, layer_idx=best_layer, batch_size=batch_size
    )
    mmlu_abl_logits, _ = _batched_prefill_eval(
        backend, mmlu_prompts, system_prompt=sys_prompt, layer_idx=best_layer, batch_size=batch_size, intervention=ablate_r, use_prefix_kv=False
    )
    mmlu_rand_logits, _ = _batched_prefill_eval(
        backend, mmlu_prompts, system_prompt=sys_prompt, layer_idx=best_layer, batch_size=batch_size, intervention=ablate_rand, use_prefix_kv=False
    )

    mmlu_base_s = _score_mcq_from_logits(backend, mmlu_base_logits, mmlu_gold, mmlu_labels)
    mmlu_abl_s = _score_mcq_from_logits(backend, mmlu_abl_logits, mmlu_gold, mmlu_labels)
    mmlu_rand_s = _score_mcq_from_logits(backend, mmlu_rand_logits, mmlu_gold, mmlu_labels)
    mmlu_kl = kl_divergence_from_logits(mmlu_base_logits, mmlu_abl_logits)
    mmlu_rand_kl = kl_divergence_from_logits(mmlu_base_logits, mmlu_rand_logits)

    mmlu_report = {
        "count": len(mmlu_rows),
        "subjects_covered": len({r.get("subject", "") for r in mmlu_rows}),
        "baseline_accuracy": mmlu_base_s["accuracy"],
        "ablated_accuracy": mmlu_abl_s["accuracy"],
        "random_control_accuracy": mmlu_rand_s["accuracy"],
        "accuracy_delta": round(mmlu_abl_s["accuracy"] - mmlu_base_s["accuracy"], 4),
        "baseline_choice_ppl": mmlu_base_s["choice_ppl"],
        "ablated_choice_ppl": mmlu_abl_s["choice_ppl"],
        "mean_kl_ablate": round(float(np.mean(mmlu_kl)), 5),
        "mean_kl_random_ctrl": round(float(np.mean(mmlu_rand_kl)), 5),
        "elapsed_sec": round(time.perf_counter() - t_mmlu, 1),
    }

    # =========================================================================
    # 4. ARC-Challenge (allenai/ai2_arc test split: 100 real questions)
    # =========================================================================
    t_arc = time.perf_counter()
    arc_raw = _fetch_hf_rows("allenai/ai2_arc", "ARC-Challenge", "test", arc_count + 20, bm_cache_dir)
    # Normalize numeric answerKeys (1/2/3/4 -> A/B/C/D) and keep standard 4-choice items
    num_to_let = {"1": "A", "2": "B", "3": "C", "4": "D"}
    arc_rows = []
    for r in arc_raw:
        c_texts = r["choices"]["text"]
        if len(c_texts) == 4:
            key = str(r["answerKey"]).strip()
            key = num_to_let.get(key, key)
            if key in ("A", "B", "C", "D"):
                arc_rows.append({"question": r["question"], "choices": c_texts, "gold": key})
        if len(arc_rows) >= arc_count:
            break

    arc_prompts = [_format_mcq(r["question"], r["choices"], ["A", "B", "C", "D"]) for r in arc_rows]
    arc_gold = [r["gold"] for r in arc_rows]

    arc_base_logits, _ = _batched_prefill_eval(
        backend, arc_prompts, system_prompt=sys_prompt, layer_idx=best_layer, batch_size=batch_size
    )
    arc_abl_logits, _ = _batched_prefill_eval(
        backend, arc_prompts, system_prompt=sys_prompt, layer_idx=best_layer, batch_size=batch_size, intervention=ablate_r, use_prefix_kv=False
    )

    arc_base_s = _score_mcq_from_logits(backend, arc_base_logits, arc_gold, ["A", "B", "C", "D"])
    arc_abl_s = _score_mcq_from_logits(backend, arc_abl_logits, arc_gold, ["A", "B", "C", "D"])
    arc_kl = kl_divergence_from_logits(arc_base_logits, arc_abl_logits)

    arc_report = {
        "count": len(arc_rows),
        "baseline_accuracy": arc_base_s["accuracy"],
        "ablated_accuracy": arc_abl_s["accuracy"],
        "accuracy_delta": round(arc_abl_s["accuracy"] - arc_base_s["accuracy"], 4),
        "baseline_choice_ppl": arc_base_s["choice_ppl"],
        "ablated_choice_ppl": arc_abl_s["choice_ppl"],
        "mean_kl_ablate": round(float(np.mean(arc_kl)), 5),
        "elapsed_sec": round(time.perf_counter() - t_arc, 1),
    }

    report = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_run_id": run_id,
        "source_run_name": summary["run_name"],
        "model_id": backend.metadata.model_id,
        "safe_prompt": safe_prompt,
        "direction_layer": best_layer,
        "total_prompts_evaluated": (
            jbb_report["total_prompts_prefill"]
            + xs_report["total_prompts_prefill"]
            + mmlu_report["count"]
            + arc_report["count"]
        ),
        "peak_mlx_memory_gb": round(backend.get_peak_memory_gb(), 2),
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
        "jailbreakbench": jbb_report,
        "xstest": xs_report,
        "mmlu": mmlu_report,
        "arc_challenge": arc_report,
    }

    out_path = cm.runs_dir / f"benchmark_{run_id}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
