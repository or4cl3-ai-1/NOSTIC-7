"""
Heptagonal Stack – base manifold protocol and state.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable
import numpy as np
import time


@dataclass
class ManifoldState:
    manifold_id: str
    vector: np.ndarray
    provenance: str = "transient"  # "crystallized" | "transient" | "external"
    timestamp: float = field(default_factory=time.time)
    pas_contribution: float = 0.0


@runtime_checkable
class Manifold(Protocol):
    id: str

    def get_state(self) -> ManifoldState: ...
    def apply_correction(self, delta: np.ndarray) -> None: ...
    def certify(self) -> bool: ...


class BaseManifold:
    """Concrete base for M1–M7."""

    def __init__(self, manifold_id: str, dim: int = 64):
        self.id = manifold_id
        self.dim = dim
        self._vector = np.zeros(dim, dtype=np.float64)
        self.provenance = "transient"

    def get_state(self) -> ManifoldState:
        return ManifoldState(
            manifold_id=self.id,
            vector=self._vector.copy(),
            provenance=self.provenance,
            pas_contribution=0.0,
        )

    def apply_correction(self, delta: np.ndarray) -> None:
        self._vector = self._vector + delta
        nrm = np.linalg.norm(self._vector)
        if nrm > 1.0:
            self._vector /= nrm

    def certify(self) -> bool:
        return np.linalg.norm(self._vector) <= 1.0 + 1e-6

    def set_vector(self, vec: np.ndarray, provenance: str = "transient") -> None:
        self._vector = vec.copy()
        self.provenance = provenance
