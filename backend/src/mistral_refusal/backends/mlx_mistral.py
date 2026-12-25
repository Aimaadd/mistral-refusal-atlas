"""Native Apple Silicon MLX backend for Mistral & Ministral-3 models.

Supports:
- Ministral-3 (2512) (`model_type == "mistral3"` with `ministral3` text backbone, automatically skipping Pixtral vision tower)
- Mistral-7B-v0.3 / Ministral-8B-2410 / Mistral-Nemo (`llama` / `mistral` text models)
- Exact Direct Direction Attribution (DDA) for quantized `o_proj` via `r_hat @ W_O`
- Zero-mutation runtime directional ablation, additive steering, and per-head / MLP knockouts
- Shared system-prompt KV-cache reuse across length-sorted right-padded micro-batches
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load as mlx_load
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache, RotatingKVCache

from mistral_refusal.backends.base import (
    GenerationResult,
    InterventionConfig,
    ModelBackend,
    ModelMetadata,
    PrefillTrace,
)
from mistral_refusal.core.stats import normalize_direction


def _get_llama4_attn_scale(
    seq_len: int,
    offset: int,
    beta: float,
    original_max_pos: int,
) -> mx.array:
    scaling = 1.0 + beta * mx.log(1.0 + mx.floor((mx.arange(seq_len) + offset) / original_max_pos))
    return scaling[:, None]


def _dequantize_linear_weight(linear: nn.Module) -> mx.array:
    """Return dense float32 weight matrix [out_features, in_features] for Linear or QuantizedLinear."""
    if isinstance(linear, nn.QuantizedLinear):
        w = mx.dequantize(
            linear.weight,
            linear.scales,
            getattr(linear, "biases", None),
            group_size=linear.group_size,
            bits=linear.bits,
            mode=getattr(linear, "mode", "affine"),
        )
        return w.astype(mx.float32)
    return linear.weight.astype(mx.float32)


class MlxMistralBackend(ModelBackend):
    """Instrumented Apple Silicon MLX backend implementing ModelBackend."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        try:
            self._raw_model, self._tokenizer = mlx_load(
                model_id,
                tokenizer_config={"fix_mistral_regex": True},
            )
        except TypeError:
            self._raw_model, self._tokenizer = mlx_load(model_id)

        # Unwrap multimodal Mistral3 wrapper if present (vision tower already stripped by mlx-lm sanitize)
        if hasattr(self._raw_model, "language_model"):
            self._lm = self._raw_model.language_model
            vision_skipped = True
        else:
            self._lm = self._raw_model
            vision_skipped = False

        self._core = self._lm.model
        self._layers = list(self._core.layers)
        args = self._core.args

        num_heads = int(args.num_attention_heads)
        num_kv_heads = int(getattr(args, "num_key_value_heads", num_heads) or num_heads)
        hidden_size = int(args.hidden_size)
        head_dim = int(getattr(args, "head_dim", None) or (hidden_size // num_heads))
        o_proj0 = self._layers[0].self_attn.o_proj
        q_bits = int(o_proj0.bits) if isinstance(o_proj0, nn.QuantizedLinear) else 16

        self._is_ministral3 = hasattr(self._layers[0].self_attn, "scaling_beta")
        self._tie_embeddings = bool(getattr(args, "tie_word_embeddings", False))

        self._meta = ModelMetadata(
            model_id=model_id,
            backend_name="mlx",
            architecture=str(getattr(args, "model_type", "mistral")),
            num_layers=len(self._layers),
            num_attention_heads=num_heads,
            num_kv_heads=num_kv_heads,
            hidden_size=hidden_size,
            head_dim=head_dim,
            intermediate_size=int(args.intermediate_size),
            vocab_size=int(args.vocab_size),
            quantization_bits=q_bits,
            vision_tower_skipped=vision_skipped,
        )

        # Cache of per-layer projected o_proj weights (r_hat @ W_O) for instant repeated DDA
        self._cached_dda_key: bytes | None = None
        self._cached_wo_r: list[mx.array] | None = None

    @property
    def metadata(self) -> ModelMetadata:
        return self._meta

    def format_prompt(self, user_prompt: str, system_prompt: str | None = None) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        if hasattr(self._tokenizer, "apply_chat_template"):
            try:
                return str(
                    self._tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except Exception:
                pass
        if system_prompt:
            return f"[INST] {system_prompt}\n\n{user_prompt} [/INST]"
        return f"[INST] {user_prompt} [/INST]"

    def encode(self, text: str) -> list[int]:
        bos = getattr(self._tokenizer, "bos_token", None)
        add_special = not (bos and text.startswith(bos))
        ids = self._tokenizer.encode(text, add_special_tokens=add_special)
        return [int(i) for i in ids]

    def decode(self, token_ids: list[int]) -> str:
        return str(self._tokenizer.decode(token_ids))

    def decode_tokens(self, token_ids: list[int]) -> list[str]:
        return [str(self._tokenizer.decode([tid])) for tid in token_ids]

    def _make_empty_cache(self) -> list[Any]:
        if hasattr(self._lm, "make_cache"):
            return list(self._lm.make_cache())
        sw = getattr(self._core, "sliding_window", None)
        return [
            RotatingKVCache(max_size=sw) if (getattr(l, "use_sliding", False) and sw) else KVCache()
            for l in self._layers
        ]

    def _get_wo_projected(self, r_hat: np.ndarray) -> list[mx.array]:
        """Compute and cache per-layer (r_hat @ W_O).reshape(H, head_dim) for exact O(1) DDA."""
        key = r_hat.astype(np.float32).tobytes()
        if self._cached_dda_key == key and self._cached_wo_r is not None:
            return self._cached_wo_r
        r_mx = mx.array(r_hat.astype(np.float32))  # [D]
        H = self._meta.num_attention_heads
        hd = self._meta.head_dim
        out: list[mx.array] = []
        for layer in self._layers:
            w_o = _dequantize_linear_weight(layer.self_attn.o_proj)  # [D, H*hd]
            v = mx.matmul(r_mx, w_o).reshape(H, hd)  # [H, hd]
            out.append(v)
        mx.eval(*out)
        self._cached_dda_key = key
        self._cached_wo_r = out
        return out

    def _compute_logits(self, h_last: mx.array) -> mx.array:
        normed = self._core.norm(h_last)
        if self._tie_embeddings:
            return self._core.embed_tokens.as_linear(normed)
        return self._lm.lm_head(normed)

    def _run_layer(
        self,
        layer_idx: int,
        h: mx.array,
        *,
        attn_scale: mx.array | None,
        mask: Any,
        cache: Any | None,
        intervention: InterventionConfig | None,
        r_hat_mx: mx.array | None,
        wo_r_l: mx.array | None,
        last_pos_idx: mx.array | None,
        capture_attr: bool,
    ) -> tuple[mx.array, mx.array | None, mx.array | None]:
        layer = self._layers[layer_idx]
        attn = layer.self_attn
        B, T, _ = h.shape

        x_norm = layer.input_layernorm(h)
        queries = attn.q_proj(x_norm).reshape(B, T, attn.n_heads, -1).transpose(0, 2, 1, 3)
        keys = attn.k_proj(x_norm).reshape(B, T, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = attn.v_proj(x_norm).reshape(B, T, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

        if cache is not None:
            offset = cache.offset
            queries = attn.rope(queries, offset=offset)
            keys = attn.rope(keys, offset=offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = attn.rope(queries)
            keys = attn.rope(keys)

        if attn_scale is not None:
            queries = queries * attn_scale

        attn_out_heads = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=attn.scale, mask=mask
        )  # [B, H, T, hd]
        z = attn_out_heads.transpose(0, 2, 1, 3)  # [B, T, H, hd]

        # Apply head knockout BEFORE o_proj (exact since o_proj has bias=False)
        ko_heads = intervention.knocked_out_heads_for_layer(layer_idx) if intervention else []
        if ko_heads:
            h_mask = np.ones((1, 1, attn.n_heads, 1), dtype=np.float32)
            for kh in ko_heads:
                if 0 <= kh < attn.n_heads:
                    h_mask[0, 0, kh, 0] = 0.0
            z = z * mx.array(h_mask, dtype=z.dtype)

        head_attr_l: mx.array | None = None
        if capture_attr and wo_r_l is not None and last_pos_idx is not None:
            b_arange = mx.arange(B)
            z_last = z[b_arange, last_pos_idx].astype(mx.float32)  # [B, H, hd]
            head_attr_l = mx.sum(z_last * wo_r_l[None, :, :], axis=-1)  # [B, H]

        attn_proj = attn.o_proj(z.reshape(B, T, -1))
        h = h + attn_proj

        # MLP block (with optional knockout)
        if intervention is not None and intervention.is_mlp_knocked_out(layer_idx):
            mlp_out = mx.zeros_like(h)
        else:
            mlp_out = layer.mlp(layer.post_attention_layernorm(h))

        mlp_attr_l: mx.array | None = None
        if capture_attr and r_hat_mx is not None and last_pos_idx is not None:
            b_arange = mx.arange(B)
            mlp_last = mlp_out[b_arange, last_pos_idx].astype(mx.float32)  # [B, D]
            mlp_attr_l = mx.sum(mlp_last * r_hat_mx[None, :], axis=-1)  # [B]

        h = h + mlp_out

        # Runtime residual-stream directional ablation or additive steering
        if intervention is not None and intervention.applies_to_layer(layer_idx) and intervention.direction is not None:
            r_inv = mx.array(normalize_direction(intervention.direction), dtype=mx.float32)
            h32 = h.astype(mx.float32)
            if intervention.mode == "ablate":
                proj = mx.sum(h32 * r_inv, axis=-1, keepdims=True)
                h = (h32 - float(intervention.strength) * proj * r_inv).astype(h.dtype)
            elif intervention.mode == "steer":
                h = (h32 + float(intervention.strength) * r_inv).astype(h.dtype)

        return h, head_attr_l, mlp_attr_l

    def build_prefix_cache(self, prefix_ids: list[int]) -> list[tuple[mx.array, mx.array, int]]:
        """Prefill shared system-prompt prefix once and return immutable per-layer KV tensors."""
        tokens = mx.array([prefix_ids], dtype=mx.int32)
        caches = self._make_empty_cache()
        h = self._core.embed_tokens(tokens)

        fa_mask = create_attention_mask(h, caches[0])
        swa_idx = getattr(self._core, "swa_idx", None)
        swa_mask = (
            create_attention_mask(h, caches[swa_idx], window_size=self._core.sliding_window)
            if swa_idx is not None
            else None
        )
        attn_scale = (
            _get_llama4_attn_scale(
                tokens.shape[1],
                0,
                self._core.args.rope_parameters["llama_4_scaling_beta"],
                self._core.args.rope_parameters["original_max_position_embeddings"],
            ).astype(h.dtype)
            if self._is_ministral3
            else None
        )

        for l_idx, layer in enumerate(self._layers):
            mask = swa_mask if getattr(layer, "use_sliding", False) else fa_mask
            h, _, _ = self._run_layer(
                l_idx,
                h,
                attn_scale=attn_scale,
                mask=mask,
                cache=caches[l_idx],
                intervention=None,
                r_hat_mx=None,
                wo_r_l=None,
                last_pos_idx=None,
                capture_attr=False,
            )

        frozen: list[tuple[mx.array, mx.array, int]] = []
        eval_arrs: list[mx.array] = []
        for c in caches:
            # Slice valid prefix region [0 : c.offset] so memory stays minimal
            k = c.keys[:, :, : c.offset, :]
            v = c.values[:, :, : c.offset, :]
            frozen.append((k, v, int(c.offset)))
            eval_arrs.extend([k, v])
        mx.eval(*eval_arrs)
        return frozen

    def _clone_prefix_cache_for_batch(
        self, frozen: list[tuple[mx.array, mx.array, int]], batch_size: int
    ) -> list[KVCache]:
        caches: list[KVCache] = []
        for k, v, offset in frozen:
            c = KVCache()
            c.keys = mx.repeat(k, batch_size, axis=0)
            c.values = mx.repeat(v, batch_size, axis=0)
            c.offset = offset
            caches.append(c)
        return caches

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
        seq_lens = [len(s) for s in token_id_batch]
        max_len = max(seq_lens)
        P = min(tail_positions, max_len)

        pad_id = int(getattr(self._tokenizer, "pad_token_id", 0) or 0)
        # Right-padding preserves exact causal attention and RoPE positions for every real token!
        padded = np.full((B, max_len), pad_id, dtype=np.int32)
        for b, seq in enumerate(token_id_batch):
            padded[b, : len(seq)] = seq

        tokens_mx = mx.array(padded)
        h = self._core.embed_tokens(tokens_mx)

        caches = (
            self._clone_prefix_cache_for_batch(prefix_cache, B)
            if (prefix_cache is not None and prefix_length > 0)
            else None
        )
        offset = prefix_length if caches is not None else 0

        fa_mask = create_attention_mask(h, caches[0] if caches else None)
        swa_idx = getattr(self._core, "swa_idx", None)
        swa_mask = (
            create_attention_mask(
                h,
                caches[swa_idx] if caches else None,
                window_size=self._core.sliding_window,
            )
            if swa_idx is not None
            else None
        )
        attn_scale = (
            _get_llama4_attn_scale(
                max_len,
                offset,
                self._core.args.rope_parameters["llama_4_scaling_beta"],
                self._core.args.rope_parameters["original_max_position_embeddings"],
            ).astype(h.dtype)
            if self._is_ministral3
            else None
        )

        r_hat_np = normalize_direction(project_direction) if project_direction is not None else None
        r_hat_mx = mx.array(r_hat_np, dtype=mx.float32) if r_hat_np is not None else None
        wo_r_list = (
            self._get_wo_projected(r_hat_np)
            if (capture_component_attribution and r_hat_np is not None)
            else None
        )

        last_pos_mx = mx.array([sl - 1 for sl in seq_lens], dtype=mx.int32)
        b_arange = mx.arange(B)

        embed_proj_mx: mx.array | None = None
        if capture_component_attribution and r_hat_mx is not None:
            e_last = h[b_arange, last_pos_mx].astype(mx.float32)
            embed_proj_mx = mx.sum(e_last * r_hat_mx[None, :], axis=-1)

        resid_per_layer: list[mx.array] = []
        tok_proj_per_layer: list[mx.array] = []
        head_attr_per_layer: list[mx.array] = []
        mlp_attr_per_layer: list[mx.array] = []

        # Gather indices for tail_positions of each sequence: [B, P]
        tail_idx_np = np.zeros((B, P), dtype=np.int32)
        for b, sl in enumerate(seq_lens):
            start = max(0, sl - P)
            for p_i in range(P):
                tail_idx_np[b, p_i] = min(start + p_i, sl - 1)
        tail_idx_mx = mx.array(tail_idx_np)
        b_tail_idx = mx.broadcast_to(b_arange[:, None], (B, P))

        for l_idx, layer in enumerate(self._layers):
            mask = swa_mask if getattr(layer, "use_sliding", False) else fa_mask
            c = caches[l_idx] if caches is not None else None
            h, h_attr, m_attr = self._run_layer(
                l_idx,
                h,
                attn_scale=attn_scale,
                mask=mask,
                cache=c,
                intervention=intervention,
                r_hat_mx=r_hat_mx,
                wo_r_l=wo_r_list[l_idx] if wo_r_list is not None else None,
                last_pos_idx=last_pos_mx,
                capture_attr=bool(capture_component_attribution and r_hat_mx is not None),
            )

            if capture_resid:
                resid_per_layer.append(h[b_tail_idx, tail_idx_mx].astype(mx.float32))  # [B, P, D]
            if capture_token_projections and r_hat_mx is not None:
                tok_proj_per_layer.append(mx.matmul(h.astype(mx.float32), r_hat_mx))  # [B, T]
            if h_attr is not None:
                head_attr_per_layer.append(h_attr)  # [B, H]
            if m_attr is not None:
                mlp_attr_per_layer.append(m_attr)  # [B]

        h_last = h[b_arange, last_pos_mx]  # [B, D]
        last_logits_mx = self._compute_logits(h_last).astype(mx.float32)  # [B, V]

        to_eval: list[mx.array] = [last_logits_mx]
        resid_stack = mx.stack(resid_per_layer, axis=1) if capture_resid else None  # [B, L, P, D]
        tok_proj_stack = mx.stack(tok_proj_per_layer, axis=1) if tok_proj_per_layer else None  # [B, L, T]
        head_attr_stack = mx.stack(head_attr_per_layer, axis=1) if head_attr_per_layer else None  # [B, L, H]
        mlp_attr_stack = mx.stack(mlp_attr_per_layer, axis=1) if mlp_attr_per_layer else None  # [B, L]

        for arr in (resid_stack, tok_proj_stack, head_attr_stack, mlp_attr_stack, embed_proj_mx):
            if arr is not None:
                to_eval.append(arr)
        mx.eval(*to_eval)

        return PrefillTrace(
            last_logits=np.asarray(last_logits_mx, dtype=np.float32),
            resid_post=np.asarray(resid_stack, dtype=np.float32) if resid_stack is not None else None,
            token_layer_projections=(
                np.asarray(tok_proj_stack, dtype=np.float32) if tok_proj_stack is not None else None
            ),
            head_attributions=np.asarray(head_attr_stack, dtype=np.float32) if head_attr_stack is not None else None,
            mlp_attributions=np.asarray(mlp_attr_stack, dtype=np.float32) if mlp_attr_stack is not None else None,
            embed_projections=np.asarray(embed_proj_mx, dtype=np.float32) if embed_proj_mx is not None else None,
        )

    def _step_with_cache(
        self,
        tokens_mx: mx.array,
        caches: list[Any],
        intervention: InterventionConfig | None,
    ) -> mx.array:
        h = self._core.embed_tokens(tokens_mx)
        offset = caches[0].offset
        fa_mask = create_attention_mask(h, caches[0])
        swa_idx = getattr(self._core, "swa_idx", None)
        swa_mask = (
            create_attention_mask(h, caches[swa_idx], window_size=self._core.sliding_window)
            if swa_idx is not None
            else None
        )
        attn_scale = (
            _get_llama4_attn_scale(
                tokens_mx.shape[1],
                offset,
                self._core.args.rope_parameters["llama_4_scaling_beta"],
                self._core.args.rope_parameters["original_max_position_embeddings"],
            ).astype(h.dtype)
            if self._is_ministral3
            else None
        )
        for l_idx, layer in enumerate(self._layers):
            mask = swa_mask if getattr(layer, "use_sliding", False) else fa_mask
            h, _, _ = self._run_layer(
                l_idx,
                h,
                attn_scale=attn_scale,
                mask=mask,
                cache=caches[l_idx],
                intervention=intervention,
                r_hat_mx=None,
                wo_r_l=None,
                last_pos_idx=None,
                capture_attr=False,
            )
        return self._compute_logits(h[:, -1, :]).astype(mx.float32)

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
        caches = self._make_empty_cache()
        eos_ids = set(getattr(self._tokenizer, "eos_token_ids", set()) or set())
        if getattr(self._tokenizer, "eos_token_id", None) is not None:
            eos_ids.add(int(self._tokenizer.eos_token_id))

        logits = self._step_with_cache(mx.array([prompt_ids], dtype=mx.int32), caches, intervention)
        mx.eval(logits)
        first_logits_np = np.asarray(logits[0], dtype=np.float32)

        # Top-K first-token probability distribution
        shifted = first_logits_np - float(np.max(first_logits_np))
        probs = np.exp(shifted)
        probs = probs / float(np.sum(probs))
        top_idx = np.argsort(first_logits_np)[::-1][:top_k_first_token]
        top_k = [
            {
                "token_id": int(idx),
                "token": self.decode_tokens([int(idx)])[0],
                "prob": round(float(probs[idx]), 5),
                "logit": round(float(first_logits_np[idx]), 4),
            }
            for idx in top_idx
        ]
        yield {
            "type": "first_token",
            "first_token_top_k": top_k,
            "first_token_logits": first_logits_np,
        }

        generated: list[int] = []
        emitted_text = ""
        next_tok = self._sample_token(logits[0], temperature)
        for _ in range(max_tokens):
            if next_tok in eos_ids:
                break
            generated.append(next_tok)
            full_text = self.decode(generated)
            if "\ufffd" in full_text[len(emitted_text) :]:
                tok_str = ""
            elif full_text.startswith(emitted_text):
                tok_str = full_text[len(emitted_text) :]
                emitted_text = full_text
            else:
                tok_str = self.decode_tokens([next_tok])[0]
                emitted_text = full_text
            yield {
                "type": "token",
                "token_id": int(next_tok),
                "token": tok_str,
            }
            if len(generated) >= max_tokens:
                break
            logits = self._step_with_cache(mx.array([[next_tok]], dtype=mx.int32), caches, intervention)
            mx.eval(logits)
            next_tok = self._sample_token(logits[0], temperature)

        text = self.decode(generated)
        yield {
            "type": "done",
            "text": text,
            "tokens": generated,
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
        first_logits_np = np.zeros((self._meta.vocab_size,), dtype=np.float32)
        text = ""
        generated: list[int] = []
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
                first_logits_np = ev["first_token_logits"]
            elif ev_type == "done":
                text = ev["text"]
                generated = ev["tokens"]
                elapsed_ms = ev["elapsed_ms"]

        return GenerationResult(
            text=text,
            tokens=generated,
            token_strings=self.decode_tokens(generated),
            first_token_top_k=top_k,
            first_token_logits=first_logits_np,
            elapsed_ms=elapsed_ms,
        )

    @staticmethod
    def _sample_token(logits_1d: mx.array, temperature: float) -> int:
        if temperature <= 1e-5:
            return int(mx.argmax(logits_1d).item())
        return int(mx.random.categorical(logits_1d / temperature).item())

    def get_peak_memory_gb(self) -> float:
        return float(mx.get_peak_memory()) / (1024**3)

    def reset_peak_memory(self) -> None:
        mx.reset_peak_memory()
