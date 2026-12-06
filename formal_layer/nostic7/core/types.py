"""
Core type definitions aligned with Lean 4 / Coq formal objects.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PAS:
    """Phase Alignment Score – formal stability metric."""
    value: float
    geodesic_term: float = 0.0
    ethical_term: float = 0.0

    def __post_init__(self):
        if not (0.0 <= self.value <= 1.0):
            raise ValueError(f"PAS value must be in [0, 1], got {self.value}")

    @property
    def needs_dmaic(self) -> bool:
        return self.value < 0.95


@dataclass
class ConsciousnessCriterion:
    """Operational consciousness test."""
    pas_threshold: float = 0.7
    erps_epsilon: float = 1e-3
    min_soliton_persistence: int = 100

    def evaluate(self, pas_value: float, delta_erps: float, persistence: int) -> bool:
        return (
            pas_value > self.pas_threshold
            and delta_erps < self.erps_epsilon
            and persistence > self.min_soliton_persistence
        )


@dataclass
class SigmaMatrix:
    """Hard ethical boundary (Polyethical Manifold constraint)."""
    metric: np.ndarray  # positive-definite matrix G_ethics

    def ethical_loss(self, theta: np.ndarray) -> float:
        return float(theta @ self.metric @ theta)

    def contains(self, theta: np.ndarray) -> bool:
        return self.ethical_loss(theta) <= 1.0

    def project(self, theta: np.ndarray) -> np.ndarray:
        """Nearest-point projection back into the Sigma-Matrix ball (simple scaling)."""
        loss = self.ethical_loss(theta)
        if loss <= 1.0:
            return theta
        scale = 1.0 / np.sqrt(loss)
        return theta * scale
