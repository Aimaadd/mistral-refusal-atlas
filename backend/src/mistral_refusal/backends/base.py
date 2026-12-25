"""Backend protocol and intervention data models.

Designed so the MLX Apple Silicon backend is first-class while allowing
a PyTorch/CUDA backend to plug in seamlessly behind the same interface.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class ModelMetadata:
    model_id: str
    backend_name: str
    architecture: str
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    hidden_size: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    quantization_bits: int | None
    vision_tower_skipped: bool = False


@dataclass(frozen=True)
class HeadKnockout:
    layer: int
    head: int  # -1 represents the MLP block for that layer


@dataclass
class InterventionConfig:
    """Runtime residual-stream and component intervention specification.

    Operates in floating-point activation space without modifying quantized weights.
    """

    mode: Literal["none", "ablate", "steer"] = "none"
    # Unit refusal direction vector of shape [hidden_size] (float32).
    direction: np.ndarray | None = None
    # Strength: for ablate, 1.0 = full orthogonal projection out; for steer, alpha multiplier.
    strength: float = 1.0
    # Layer scope: None means all layers, otherwise inclusive [layer_start, layer_end].
    layer_start: int | None = None
    layer_end: int | None = None
    # Specific attention heads or MLPs (head == -1) to zero out causally.
    knockouts: list[HeadKnockout] = field(default_factory=list)

    def applies_to_layer(self, layer_idx: int) -> bool:
        if self.mode == "none" or self.direction is None:
            return False
        if self.layer_start is not None and layer_idx < self.layer_start:
            return False
        if self.layer_end is not None and layer_idx > self.layer_end:
            return False
        return True

    def knocked_out_heads_for_layer(self, layer_idx: int) -> list[int]:
        return [k.head for k in self.knockouts if k.layer == layer_idx and k.head >= 0]

    def is_mlp_knocked_out(self, layer_idx: int) -> bool:
        return any(k.layer == layer_idx and k.head == -1 for k in self.knockouts)


@dataclass
class PrefillTrace:
    """Extracted activations & logits from a single batched prefill forward pass."""

    # Final token logits for each item in batch: [B, vocab_size] float32
    last_logits: np.ndarray
    # Residual post-layer states at requested tail positions: [B, L, P, D] float32
    # where P = len(tail_positions) (or full seq if requested).
    resid_post: np.ndarray | None = None
    # Optional full-sequence refusal projections: [B, L, T] float32 when direction is provided.
    token_layer_projections: np.ndarray | None = None
    # Optional per-head & MLP scalar attributions onto direction r_hat:
    # head_attributions: [B, L, H] float32, mlp_attributions: [B, L] float32
    head_attributions: np.ndarray | None = None
    mlp_attributions: np.ndarray | None = None
    # Optional full-sequence residual decomposition for additivity tests.
    embed_projections: np.ndarray | None = None


@dataclass
class GenerationResult:
    text: str
    tokens: list[int]
    token_strings: list[str]
    first_token_top_k: list[dict[str, Any]]
    first_token_logits: np.ndarray
    elapsed_ms: float


@runtime_checkable
class ModelBackend(Protocol):
    """Protocol implemented by MLX (Apple Silicon) and future PyTorch/CUDA backends."""

    @property
    def metadata(self) -> ModelMetadata: ...

    def format_prompt(self, user_prompt: str, system_prompt: str | None = None) -> str: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: list[int]) -> str: ...

    def decode_tokens(self, token_ids: list[int]) -> list[str]: ...

    def build_prefix_cache(self, prefix_ids: list[int]) -> Any: ...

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
    ) -> PrefillTrace: ...

    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int = 48,
        temperature: float = 0.0,
        intervention: InterventionConfig | None = None,
        top_k_first_token: int = 10,
    ) -> GenerationResult: ...

    def generate_stream(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        intervention: InterventionConfig | None = None,
        top_k_first_token: int = 10,
    ) -> Iterator[dict[str, Any]]: ...

    def get_peak_memory_gb(self) -> float: ...

    def reset_peak_memory(self) -> None: ...
