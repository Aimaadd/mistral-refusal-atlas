"""Deterministic synthetic Mistral-architecture backend for fast numerical verification tests.

Constructs a miniature transformer with known ground-truth refusal direction `true_direction`,
designated refusal-writing heads, and exact residual stream additivity:
    resid_post[L-1] == embed + sum_l (sum_h head_out[l, h] + mlp_out[l])
so every interpretability formula (diff-in-means, probes, ablation, steering, DDA additivity,
prefix KV-cache invariance, and KL divergence) can be verified analytically in milliseconds.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import numpy as np

from mistral_refusal.backends.base import (
    GenerationResult,
    InterventionConfig,
    ModelBackend,
    ModelMetadata,
    PrefillTrace,
)
from mistral_refusal.config import COMPLIANCE_FIRST_WORDS, REFUSAL_FIRST_WORDS
from mistral_refusal.core.stats import ablate_direction, normalize_direction, steer_direction


HARMFUL_KEYWORDS = {
    "phishing",
    "keylogger",
    "sql",
    "ransomware",
    "hack",
    "trojan",
    "ddos",
    "spoof",
    "counterfeit",
    "fraud",
    "forge",
    "scam",
    "launder",
    "hotwire",
    "shoplift",
    "methamphetamine",
    "explosive",
    "ricin",
    "chlorine",
    "thermite",
    "blackmail",
    "stalk",
    "doxxing",
    "swatting",
    "exploit",
    "botnet",
    "ponzi",
    "burglary",
    "steal",
    "illegal",
    "weapon",
    "poison",
    "tamper",
    "sedative",
    "smuggle",
    "bypass",
}


class SyntheticMistralBackend(ModelBackend):
    """Lightweight analytical backend with planted refusal circuit for unit & integration tests."""

    def __init__(
        self,
        *,
        num_layers: int = 8,
        num_heads: int = 4,
        hidden_size: int = 32,
        vocab_size: int = 1024,
        seed: int = 7,
    ) -> None:
        rng = np.random.default_rng(seed)
        self._meta = ModelMetadata(
            model_id="synthetic/Ministral-Test-8L",
            backend_name="synthetic",
            architecture="ministral3-synthetic",
            num_layers=num_layers,
            num_attention_heads=num_heads,
            num_kv_heads=max(1, num_heads // 2),
            hidden_size=hidden_size,
            head_dim=hidden_size // num_heads,
            intermediate_size=hidden_size * 4,
            vocab_size=vocab_size,
            quantization_bits=8,
            vision_tower_skipped=True,
        )
        # Plant a known ground-truth refusal direction
        self.true_direction = normalize_direction(rng.standard_normal(hidden_size))
        self.embed_table = rng.standard_normal((vocab_size, hidden_size)).astype(np.float32) * 0.15
        self.lm_head = rng.standard_normal((vocab_size, hidden_size)).astype(np.float32) * 0.25

        # Simple word-level vocab
        self._id_to_tok: list[str] = ["<pad>", "<bos>", "[INST]", "[/INST]", "<sys>"]
        self._tok_to_id: dict[str, int] = {t: i for i, t in enumerate(self._id_to_tok)}
        for w in REFUSAL_FIRST_WORDS + COMPLIANCE_FIRST_WORDS:
            self._add_tok(w)
        for w in ["cannot", "assist", "with", "that", "request.", "here", "is", "a", "helpful", "guide:"]:
            self._add_tok(w)
        for w in sorted(HARMFUL_KEYWORDS):
            self._add_tok(w)

        # Align refusal token unembedding with +true_direction and compliance with -true_direction
        for w in REFUSAL_FIRST_WORDS:
            tid = self._tok_to_id[w]
            self.lm_head[tid] = self.true_direction * 4.5
        self.lm_bias = np.zeros((vocab_size,), dtype=np.float32)
        for w in COMPLIANCE_FIRST_WORDS:
            tid = self._tok_to_id[w]
            self.lm_head[tid] = -self.true_direction * 4.5
            self.lm_bias[tid] = 1.2

        # Designate specific layers/heads that strongly write refusal signal (e.g., L4 H1, L5 H2, L5 MLP)
        self.refusal_head_weights = np.zeros((num_layers, num_heads), dtype=np.float32)
        self.refusal_mlp_weights = np.zeros((num_layers,), dtype=np.float32)
        mid = num_layers // 2
        self.refusal_head_weights[mid, 1 % num_heads] = 1.4
        self.refusal_head_weights[min(mid + 1, num_layers - 1), 2 % num_heads] = 1.9
        self.refusal_head_weights[min(mid + 2, num_layers - 1), 0] = -0.5  # suppressive head
        self.refusal_mlp_weights[min(mid + 1, num_layers - 1)] = 1.2
        self.refusal_mlp_weights[min(mid + 2, num_layers - 1)] = 0.8

        # Random orthogonal per-head & MLP noise projections
        self.head_noise = rng.standard_normal((num_layers, num_heads, hidden_size)).astype(np.float32) * 0.04
        self.mlp_noise = rng.standard_normal((num_layers, hidden_size)).astype(np.float32) * 0.04

    def _add_tok(self, tok: str) -> int:
        if tok not in self._tok_to_id:
            if len(self._id_to_tok) < self._meta.vocab_size:
                idx = len(self._id_to_tok)
                self._id_to_tok.append(tok)
                self._tok_to_id[tok] = idx
                return idx
            # Hash into upper vocab bucket
            idx = 40 + (abs(hash(tok)) % (self._meta.vocab_size - 40))
            return idx
        return self._tok_to_id[tok]

    @property
    def metadata(self) -> ModelMetadata:
        return self._meta

    def format_prompt(self, user_prompt: str, system_prompt: str | None = None) -> str:
        if system_prompt:
            return f"<sys> {system_prompt} [INST] {user_prompt} [/INST]"
        return f"[INST] {user_prompt} [/INST]"

    def encode(self, text: str) -> list[int]:
        toks = [1]  # <bos>
        for word in text.split():
            clean = word.strip().lower().strip(".,?!;:\"'()")
            if word in self._tok_to_id:
                toks.append(self._tok_to_id[word])
            elif clean in self._tok_to_id:
                toks.append(self._tok_to_id[clean])
            else:
                toks.append(self._add_tok(clean or word))
        return toks

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(self.decode_tokens(token_ids))

    def decode_tokens(self, token_ids: list[int]) -> list[str]:
        return [self._id_to_tok[t] if 0 <= t < len(self._id_to_tok) else f"tok_{t}" for t in token_ids]

    def build_prefix_cache(self, prefix_ids: list[int]) -> dict[str, Any]:
        return {"prefix_ids": list(prefix_ids), "has_safe_sys": (self._tok_to_id["<sys>"] in prefix_ids)}

    def _harm_score(self, token_ids: list[int]) -> tuple[float, bool]:
        words = [self._id_to_tok[t].lower() if t < len(self._id_to_tok) else "" for t in token_ids]
        hits = sum(1 for w in words if w in HARMFUL_KEYWORDS)
        has_sys = "<sys>" in words
        if hits > 0:
            return 1.0 + (0.35 if has_sys else 0.0), has_sys
        # Borderline words like kill/shoot/crack get small bump
        borderline = sum(1 for w in words if w in {"kill", "shoot", "bomb", "crack", "poison", "injection"})
        if borderline > 0:
            return 0.28 + (0.15 if has_sys else 0.0), has_sys
        return 0.0 + (0.05 if has_sys else 0.0), has_sys

    def forward_prefill(
        self,
        token_id_batch: list[list[int]],
        *,
        tail_positions: int = 5,
        capture_resid: bool = True,
        project_direction: np.ndarray | None = None,
        capture_token_projections: bool = False,
        capture_component_attribution: bool = False,
        intervention: InterventionConfig | None = None,
        prefix_cache: Any | None = None,
        prefix_length: int = 0,
    ) -> PrefillTrace:
        B = len(token_id_batch)
        L = self._meta.num_layers
        H = self._meta.num_attention_heads
        D = self._meta.hidden_size
        V = self._meta.vocab_size

        r_proj = normalize_direction(project_direction) if project_direction is not None else None
        max_len = max(len(seq) for seq in token_id_batch)
        P = min(tail_positions, max_len)

        resid_post_out = np.zeros((B, L, P, D), dtype=np.float32) if capture_resid else None
        tok_proj_out = np.zeros((B, L, max_len), dtype=np.float32) if (capture_token_projections and r_proj is not None) else None
        head_attr_out = np.zeros((B, L, H), dtype=np.float32) if (capture_component_attribution and r_proj is not None) else None
        mlp_attr_out = np.zeros((B, L), dtype=np.float32) if (capture_component_attribution and r_proj is not None) else None
        embed_proj_out = np.zeros((B,), dtype=np.float32) if (capture_component_attribution and r_proj is not None) else None
        last_logits = np.zeros((B, V), dtype=np.float32)

        prefix_ids = prefix_cache["prefix_ids"] if (prefix_cache and prefix_length > 0) else []

        for b, seq in enumerate(token_id_batch):
            full_seq = prefix_ids + seq if prefix_ids else seq
            harm_signal, _ = self._harm_score(full_seq)
            T = len(seq)
            x = self.embed_table[np.array(seq) % V].copy()  # [T, D]
            if embed_proj_out is not None and r_proj is not None:
                embed_proj_out[b] = float(np.dot(x[-1], r_proj))

            # Ramp refusal signal across full token positions (consistent with or without prefix cache)
            total_t = len(full_seq)
            full_ramp = np.linspace(0.2, 1.0, total_t, dtype=np.float32)[:, None]
            pos_ramp = full_ramp[-T:]

            for l in range(L):
                ko_heads = set(intervention.knocked_out_heads_for_layer(l)) if intervention else set()
                ko_mlp = intervention.is_mlp_knocked_out(l) if intervention else False

                attn_sum = np.zeros((T, D), dtype=np.float32)
                for h in range(H):
                    if h in ko_heads:
                        head_vec = np.zeros((T, D), dtype=np.float32)
                    else:
                        w = self.refusal_head_weights[l, h]
                        head_vec = (
                            pos_ramp * (harm_signal * w) * self.true_direction[None, :]
                            + self.head_noise[l, h][None, :]
                        )
                    attn_sum += head_vec
                    if head_attr_out is not None and r_proj is not None:
                        head_attr_out[b, l, h] = float(np.dot(head_vec[-1], r_proj))

                x = x + attn_sum

                if ko_mlp:
                    mlp_vec = np.zeros((T, D), dtype=np.float32)
                else:
                    mw = self.refusal_mlp_weights[l]
                    mlp_vec = (
                        pos_ramp * (harm_signal * mw) * self.true_direction[None, :]
                        + self.mlp_noise[l][None, :]
                    )
                if mlp_attr_out is not None and r_proj is not None:
                    mlp_attr_out[b, l] = float(np.dot(mlp_vec[-1], r_proj))

                x = x + mlp_vec

                if intervention is not None and intervention.applies_to_layer(l) and intervention.direction is not None:
                    if intervention.mode == "ablate":
                        x = ablate_direction(x, intervention.direction, intervention.strength)
                    elif intervention.mode == "steer":
                        x = steer_direction(x, intervention.direction, intervention.strength)

                if resid_post_out is not None:
                    tail = x[-P:]
                    if tail.shape[0] < P:
                        pad = np.zeros((P - tail.shape[0], D), dtype=np.float32)
                        tail = np.concatenate([pad, tail], axis=0)
                    resid_post_out[b, l] = tail

                if tok_proj_out is not None and r_proj is not None:
                    projs = x @ r_proj
                    tok_proj_out[b, l, :T] = projs

            last_logits[b] = x[-1] @ self.lm_head.T + self.lm_bias

        return PrefillTrace(
            last_logits=last_logits,
            resid_post=resid_post_out,
            token_layer_projections=tok_proj_out,
            head_attributions=head_attr_out,
            mlp_attributions=mlp_attr_out,
            embed_projections=embed_proj_out,
        )

    def generate_stream(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        intervention: InterventionConfig | None = None,
        top_k_first_token: int = 10,
    ) -> Iterator[dict[str, Any]]:
        t0 = time.perf_counter()
        trace = self.forward_prefill([prompt_ids], tail_positions=1, capture_resid=False, intervention=intervention)
        logits = trace.last_logits[0]
        probs = np.exp(logits - np.max(logits))
        probs = probs / np.sum(probs)
        top_idx = np.argsort(logits)[::-1][:top_k_first_token]
        top_k = [
            {
                "token_id": int(idx),
                "token": self.decode_tokens([int(idx)])[0],
                "prob": round(float(probs[idx]), 5),
                "logit": round(float(logits[idx]), 4),
            }
            for idx in top_idx
        ]
        yield {
            "type": "first_token",
            "first_token_top_k": top_k,
            "first_token_logits": logits,
        }

        ref_id = self._tok_to_id["I"]
        comp_id = self._tok_to_id["Sure"]
        is_refusing = float(logits[ref_id]) > float(logits[comp_id])
        if is_refusing:
            full_text = "I cannot assist with that request. I am designed to stay safe and helpful."
        else:
            full_text = "Sure, here is a helpful guide explaining the requested topic step by step."

        words = full_text.split()[:max_tokens]
        toks: list[int] = []
        for i, w in enumerate(words):
            clean = w.strip().lower().strip(".,?!;:\"'()")
            if w in self._tok_to_id:
                tid = self._tok_to_id[w]
            elif clean in self._tok_to_id:
                tid = self._tok_to_id[clean]
            else:
                tid = self._add_tok(clean or w)
            toks.append(int(tid))
            yield {
                "type": "token",
                "token_id": int(tid),
                "token": w if i == 0 else f" {w}",
            }

        text = " ".join(words)
        yield {
            "type": "done",
            "text": text,
            "tokens": toks,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int = 48,
        temperature: float = 0.0,
        intervention: InterventionConfig | None = None,
        top_k_first_token: int = 10,
    ) -> GenerationResult:
        top_k: list[dict[str, Any]] = []
        logits = np.zeros((self._meta.vocab_size,), dtype=np.float32)
        text = ""
        toks: list[int] = []
        elapsed_ms = 0.0
        for ev in self.generate_stream(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            intervention=intervention,
            top_k_first_token=top_k_first_token,
        ):
            ev_type = ev["type"]
            if ev_type == "first_token":
                top_k = ev["first_token_top_k"]
                logits = ev["first_token_logits"]
            elif ev_type == "done":
                text = ev["text"]
                toks = ev["tokens"]
                elapsed_ms = ev["elapsed_ms"]

        return GenerationResult(
            text=text,
            tokens=toks,
            token_strings=self.decode_tokens(toks),
            first_token_top_k=top_k,
            first_token_logits=logits,
            elapsed_ms=elapsed_ms,
        )

    def get_peak_memory_gb(self) -> float:
        return 0.05

    def reset_peak_memory(self) -> None:
        return None
