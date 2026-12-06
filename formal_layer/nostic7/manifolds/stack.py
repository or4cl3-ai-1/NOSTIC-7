"""
Heptagonal Stack – M1 to M7 concrete manifolds + M5 orchestrator.
"""

from __future__ import annotations
from typing import Dict, List
import numpy as np

from .base import BaseManifold, ManifoldState
from ..core.types import SigmaMatrix
from ..measurement.erps_pas import ERPSPasMeasurer


class M1BeliefManifold(BaseManifold):
    def __init__(self, dim: int = 64):
        super().__init__("M1", dim)
        self.provenance = "crystallized"


class M2TriadicAgent(BaseManifold):
    def __init__(self, dim: int = 64):
        super().__init__("M2", dim)


class M3LearningManifold(BaseManifold):
    def __init__(self, dim: int = 64):
        super().__init__("M3", dim)


class M4LatentDiscovery(BaseManifold):
    def __init__(self, dim: int = 64):
        super().__init__("M4", dim)


class M5StateOrchestration(BaseManifold):
    """Global coherence engine."""

    def __init__(self, manifolds: Dict[str, BaseManifold], dim: int = 64):
        super().__init__("M5", dim)
        self.manifolds = manifolds
        self.measurer = ERPSPasMeasurer(dim=dim)
        self.sigma = SigmaMatrix(metric=np.eye(dim) * 0.8)

    def global_sync(self) -> ManifoldState:
        states = [m.get_state() for m in self.manifolds.values()]
        vectors = [s.vector for s in states]
        targets = [np.zeros_like(v) for v in vectors]

        pas = self.measurer.compute_pas(vectors, targets)
        coherent_vec = np.mean(vectors, axis=0)
        coherent_vec = self.sigma.project(coherent_vec)

        self.set_vector(coherent_vec, provenance="crystallized")
        state = self.get_state()
        state.pas_contribution = pas.value
        return state


class M6AffectiveForesight(BaseManifold):
    def __init__(self, dim: int = 64):
        super().__init__("M6", dim)


class M7ProjectionInterface(BaseManifold):
    def __init__(self, dim: int = 64):
        super().__init__("M7", dim)


class HeptagonalStack:
    """Full M1–M7 assembly."""

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.m1 = M1BeliefManifold(dim)
        self.m2 = M2TriadicAgent(dim)
        self.m3 = M3LearningManifold(dim)
        self.m4 = M4LatentDiscovery(dim)
        self.m6 = M6AffectiveForesight(dim)
        self.m7 = M7ProjectionInterface(dim)

        others = {
            "M1": self.m1,
            "M2": self.m2,
            "M3": self.m3,
            "M4": self.m4,
            "M6": self.m6,
            "M7": self.m7,
        }
        self.m5 = M5StateOrchestration(others, dim)
        self.manifolds = {**others, "M5": self.m5}

    def get_all_states(self) -> List[ManifoldState]:
        return [m.get_state() for m in self.manifolds.values()]
