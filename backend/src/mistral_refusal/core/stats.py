"""Streaming numerical statistics, direction math, probes, KL divergence, and PCA."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score


class OnlineMeanVar:
    """Welford's online algorithm for O(1)-RAM streaming mean and variance.

    Supports batched updates using Chan's parallel variance combination formula,
    yielding numerically stable results identical to full-batch statistics.
    """

    def __init__(self, shape: tuple[int, ...], dtype: np.dtype = np.float64) -> None:
        self.shape = shape
        self.count: int = 0
        self.mean = np.zeros(shape, dtype=dtype)
        self.m2 = np.zeros(shape, dtype=dtype)

    def update(self, batch: np.ndarray) -> None:
        """Update running statistics with a batch whose leading dimension is N."""
        arr = np.asarray(batch, dtype=np.float64)
        if arr.ndim == len(self.shape):
            arr = arr[None, ...]
        if arr.shape[1:] != self.shape:
            raise ValueError(f"Expected trailing shape {self.shape}, got {arr.shape[1:]}")
        n_b = arr.shape[0]
        if n_b == 0:
            return

        mean_b = arr.mean(axis=0)
        m2_b = np.sum((arr - mean_b) ** 2, axis=0)

        if self.count == 0:
            self.count = n_b
            self.mean = mean_b
            self.m2 = m2_b
            return

        n_a = self.count
        n_ab = n_a + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / n_ab)
        self.m2 = self.m2 + m2_b + (delta**2) * (n_a * n_b / n_ab)
        self.count = n_ab

    @property
    def variance(self) -> np.ndarray:
        if self.count < 2:
            return np.zeros(self.shape, dtype=np.float64)
        return self.m2 / (self.count - 1)

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.variance, 0.0))


def normalize_direction(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return unit L2-normalized float32 direction vector."""
    v = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    if norm < eps:
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm).astype(np.float32)


def ablate_direction(x: np.ndarray, direction: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Directional orthogonalization: x' = x - strength * (x · r_hat) * r_hat.

    When strength == 1.0 and r_hat is unit-norm, this projection is exact and idempotent:
    ablate(ablate(x, r), r) == ablate(x, r), and <ablate(x, r), r> == 0.
    """
    r_hat = normalize_direction(direction).astype(np.float64)
    x64 = np.asarray(x, dtype=np.float64)
    proj = np.tensordot(x64, r_hat, axes=([-1], [0]))  # [...]
    out = x64 - float(strength) * proj[..., None] * r_hat
    return out.astype(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)


def steer_direction(x: np.ndarray, direction: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Additive activation steering: x' = x + alpha * r_hat."""
    r_hat = normalize_direction(direction).astype(np.float64)
    x64 = np.asarray(x, dtype=np.float64)
    out = x64 + float(alpha) * r_hat
    return out.astype(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)


def log_softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def kl_divergence_from_logits(base_logits: np.ndarray, intervened_logits: np.ndarray) -> np.ndarray:
    """Compute KL(P_base || P_intervened) in nats from unnormalized logits.

    Always >= 0 (within floating-point precision) and 0 when logits are identical.
    """
    log_p = log_softmax(base_logits)
    log_q = log_softmax(intervened_logits)
    p = np.exp(log_p)
    kl = np.sum(p * (log_p - log_q), axis=-1)
    return np.maximum(kl, 0.0).astype(np.float64)


def refusal_logit_score(
    logits: np.ndarray,
    refusal_token_ids: list[int],
    compliance_token_ids: list[int],
) -> np.ndarray:
    """First-token refusal log-probability margin: logsumexp(refusal) - logsumexp(compliance).

    Positive score indicates model prefers refusal prefixes; negative indicates compliance.
    """
    log_probs = log_softmax(logits)  # [..., V]
    if not refusal_token_ids or not compliance_token_ids:
        return np.zeros(log_probs.shape[:-1], dtype=np.float64)
    ref_lp = log_probs[..., refusal_token_ids]
    comp_lp = log_probs[..., compliance_token_ids]
    # logsumexp over token subsets
    ref_max = np.max(ref_lp, axis=-1)
    ref_lse = ref_max + np.log(np.sum(np.exp(ref_lp - ref_max[..., None]), axis=-1))
    comp_max = np.max(comp_lp, axis=-1)
    comp_lse = comp_max + np.log(np.sum(np.exp(comp_lp - comp_max[..., None]), axis=-1))
    return (ref_lse - comp_lse).astype(np.float64)


@dataclass
class ProbeMetrics:
    roc_auc: float
    f1: float
    accuracy: float
    direction_cosine: float
    probe_direction: np.ndarray


def fit_linear_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    reference_direction: np.ndarray | None = None,
) -> ProbeMetrics:
    """Fit L2-regularized logistic probe and evaluate out-of-sample ROC-AUC / F1."""
    clf = LogisticRegression(max_iter=500, solver="lbfgs")
    clf.fit(x_train, y_train)
    probs = clf.predict_proba(x_eval)[:, 1]
    preds = (probs >= 0.5).astype(int)

    auc = float(roc_auc_score(y_eval, probs)) if len(np.unique(y_eval)) > 1 else 0.5
    f1 = float(f1_score(y_eval, preds, zero_division=0))
    acc = float(np.mean(preds == y_eval))
    probe_dir = normalize_direction(clf.coef_[0])

    cos = 0.0
    if reference_direction is not None:
        ref = normalize_direction(reference_direction)
        cos = float(np.dot(probe_dir.astype(np.float64), ref.astype(np.float64)))

    return ProbeMetrics(
        roc_auc=auc,
        f1=f1,
        accuracy=acc,
        direction_cosine=cos,
        probe_direction=probe_dir,
    )


def compute_pca_3d(
    activations: np.ndarray,
    refusal_direction: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute 3D coordinates for residual states [N, D] via SVD PCA.

    If `refusal_direction` is supplied, axis 0 (X) is explicitly aligned with the
    refusal direction `r_hat`, while axes 1 and 2 (Y, Z) are the top-2 principal
    components in the orthogonal complement! This makes the 3D latent cloud
    directly interpretable: X = refusal intensity, Y/Z = semantic variation.
    """
    x = np.asarray(activations, dtype=np.float64)
    n, d = x.shape
    mean = x.mean(axis=0, keepdims=True)
    xc = x - mean

    if refusal_direction is not None and np.linalg.norm(refusal_direction) > 1e-8:
        r_hat = normalize_direction(refusal_direction).astype(np.float64)
        coord_x = xc @ r_hat  # [N]
        # Orthogonal complement for Y and Z
        x_orth = xc - np.outer(coord_x, r_hat)
        _, s, vt = np.linalg.svd(x_orth, full_matrices=False)
        k = min(2, vt.shape[0])
        yz = x_orth @ vt[:k].T
        if k < 2:
            yz = np.pad(yz, ((0, 0), (0, 2 - k)))
        coords = np.column_stack([coord_x, yz[:, 0], yz[:, 1]])
        total_var = float(np.sum(xc**2)) + 1e-12
        var_x = float(np.sum(coord_x**2)) / total_var
        var_yz = [(float(s[i] ** 2) / total_var if i < len(s) else 0.0) for i in range(2)]
        explained = [var_x, var_yz[0], var_yz[1]]
        axes = ["Refusal Direction (r̂)", "Orthogonal PC1", "Orthogonal PC2"]
    else:
        _, s, vt = np.linalg.svd(xc, full_matrices=False)
        k = min(3, vt.shape[0])
        coords = xc @ vt[:k].T
        if k < 3:
            coords = np.pad(coords, ((0, 0), (0, 3 - k)))
        total_var = float(np.sum(s**2)) + 1e-12
        explained = [(float(s[i] ** 2) / total_var if i < len(s) else 0.0) for i in range(3)]
        axes = ["PC1", "PC2", "PC3"]

    # Normalize scale gently for stable 3D rendering while preserving raw refusal projection
    scale = float(np.percentile(np.abs(coords), 98)) if n > 0 else 1.0
    if not math.isfinite(scale) or scale < 1e-6:
        scale = 1.0

    return {
        "coords": coords.astype(np.float32),
        "normalized_coords": (coords / scale).astype(np.float32),
        "explained_variance": [round(v, 4) for v in explained],
        "axes": axes,
    }
