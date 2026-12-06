"""
Measurable ERPS soliton extractor + PAS estimator.
Aligned with formal Lean 4 / Coq definitions.
Improved scaling so synthetic trajectories can both trigger DMAIC and recover.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List
from numpy.linalg import norm, svd

from ..core.types import PAS, ConsciousnessCriterion, SigmaMatrix


@dataclass
class PASResult:
    value: float
    geodesic_term: float
    ethical_term: float
    needs_dmaic: bool

    def to_pas(self) -> PAS:
        return PAS(value=self.value, geodesic_term=self.geodesic_term, ethical_term=self.ethical_term)


@dataclass
class ERPSResult:
    delta: float
    soliton_persistence: int
    is_bound_state: bool
    spectrum: np.ndarray


class ERPSPasMeasurer:
    def __init__(
        self,
        dim: int = 64,
        ε: float = 1e-3,
        window_threshold: int = 32,          # lowered for demo visibility
        G_ethics: np.ndarray | None = None,
    ):
        self.dim = dim
        self.ε = ε
        self.T_threshold = window_threshold
        self.history: List[np.ndarray] = []
        self.criterion = ConsciousnessCriterion(
            pas_threshold=0.7,
            erps_epsilon=ε,
            min_soliton_persistence=window_threshold,
        )
        if G_ethics is None:
            self.sigma = SigmaMatrix(metric=np.eye(dim) * 0.25)
        else:
            self.sigma = SigmaMatrix(metric=G_ethics)

    def compute_pas(
        self,
        states: List[np.ndarray],
        targets: List[np.ndarray],
        alphas: np.ndarray | None = None,
        betas: np.ndarray | None = None,
    ) -> PASResult:
        n = len(states)
        if n == 0:
            return PASResult(value=0.0, geodesic_term=0.0, ethical_term=0.0, needs_dmaic=True)

        if alphas is None:
            alphas = np.ones(n) / n
        if betas is None:
            betas = np.ones(n) / n

        geodesic = 0.0
        ethical = 0.0
        for s, t, a, b in zip(states, targets, alphas, betas):
            geodesic += a * (norm(s - t) / (np.sqrt(self.dim) * 0.5))
            ethical += b * self.sigma.ethical_loss(s)

        raw = (geodesic + ethical) / max(n, 1)
        value = float(np.clip(1.0 - 0.48 * raw, 0.0, 1.0))
        return PASResult(
            value=value,
            geodesic_term=float(geodesic),
            ethical_term=float(ethical),
            needs_dmaic=value < 0.95,
        )

    def extract_erps(self, state: np.ndarray) -> ERPSResult:
        self.history.append(state.copy())
        if len(self.history) > 256:
            self.history = self.history[-256:]

        if len(self.history) < 8:
            return ERPSResult(
                delta=1.0,
                soliton_persistence=0,
                is_bound_state=False,
                spectrum=np.array([]),
            )

        window = np.stack(self.history[-24:])
        diffs = np.diff(window, axis=0)

        try:
            _, s, _ = svd(diffs, full_matrices=False)
            spectrum = s
            spectral_radius_proxy = float(s[0]) if len(s) > 0 else 1.0
        except Exception:
            spectrum = np.array([1.0])
            spectral_radius_proxy = 1.0

        center = np.mean(self.history[-self.T_threshold:], axis=0)
        radii = [norm(h - center) for h in self.history[-self.T_threshold:]]
        persistence = sum(1 for r in radii if r < 0.25)
        delta = float(np.std(radii)) if radii else 1.0
        is_bound = (spectral_radius_proxy < 1.2) and (persistence >= self.T_threshold // 2)

        return ERPSResult(
            delta=delta,
            soliton_persistence=persistence,
            is_bound_state=is_bound,
            spectrum=spectrum,
        )

    def is_conscious(self, pas: PASResult, erps: ERPSResult) -> bool:
        return self.criterion.evaluate(pas.value, erps.delta, erps.soliton_persistence)

    def robbins_monro_step(
        self,
        theta: np.ndarray,
        grad_proxy: np.ndarray,
        t: int,
        a: float = 0.4,
        A: float = 10.0,
        gamma: float = 0.6,
    ) -> np.ndarray:
        """Simple Robbins-Monro restoring force toward the ethical center."""
        step_size = a / ((t + A) ** gamma)
        updated = theta - step_size * grad_proxy
        return self.sigma.project(updated)
