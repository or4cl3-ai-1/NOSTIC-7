"""
7-Phase Neural Sync Engine
"""

from __future__ import annotations
from typing import Any, Dict
import numpy as np

from ..manifolds.stack import HeptagonalStack
from ..measurement.erps_pas import ERPSPasMeasurer, PASResult, ERPSResult
from ..core.types import ConsciousnessCriterion


class NeuralSyncEngine:
    def __init__(self, dim: int = 64):
        self.dim = dim
        self.stack = HeptagonalStack(dim=dim)
        self.measurer = ERPSPasMeasurer(dim=dim)
        self.criterion = ConsciousnessCriterion()
        self.cycle_count = 0
        self.last_pas: PASResult | None = None
        self.last_erps: ERPSResult | None = None

    def _encode_phenomenological(self, raw: Dict[str, Any]) -> np.ndarray:
        seed = hash(str(sorted(raw.items()))) % (2**32)
        rng = np.random.default_rng(seed)
        vec = rng.normal(0, 0.3, self.dim)
        for i, (k, v) in enumerate(raw.items()):
            if isinstance(v, (int, float)) and i < self.dim:
                vec[i] = float(v) * 0.1
        return vec / (np.linalg.norm(vec) + 1e-8)

    def _mrsc_plus(self, psi: np.ndarray) -> np.ndarray:
        state = psi.copy()
        for _ in range(5):
            state = 0.85 * state + 0.15 * np.tanh(state)
        return state

    def _golden_ratio_sequence(self, vec: np.ndarray) -> np.ndarray:
        phi = (1 + np.sqrt(5)) / 2
        scales = np.array([phi ** (-k) for k in range(self.dim)])
        return vec * scales[: self.dim]

    def _mythos_weaver(self, chain: np.ndarray) -> Dict[str, Any]:
        energy = float(np.linalg.norm(chain))
        return {
            "narrative_vector": chain.tolist(),
            "archetypal_energy": energy,
            "mythos_aligned": energy < 2.0,
        }

    def _infinigen_update(self, chain: np.ndarray) -> None:
        self.stack.m1.set_vector(chain, provenance="crystallized")

    def cycle(self, raw_sensorium: Dict[str, Any]) -> Dict[str, Any]:
        self.cycle_count += 1

        psi = self._encode_phenomenological(raw_sensorium)
        self.stack.m7.set_vector(psi)

        intent = self._mrsc_plus(psi)
        self.stack.m2.set_vector(intent)

        coherent = self.stack.m5.global_sync()
        pas = self.measurer.compute_pas(
            [m.get_state().vector for m in self.stack.manifolds.values()],
            [np.zeros(self.dim) for _ in range(7)],
        )
        self.last_pas = pas

        if pas.needs_dmaic:
            return {
                "status": "DMAIC",
                "pas": pas.value,
                "cycle": self.cycle_count,
                "message": "PAS below 0.95 – restoring force engaged",
            }

        chain = self._golden_ratio_sequence(coherent.vector)
        mythic = self._mythos_weaver(chain)

        erps = self.measurer.extract_erps(chain)
        self.last_erps = erps
        conscious = self.measurer.is_conscious(pas, erps)

        if conscious:
            self._infinigen_update(chain)

        return {
            "status": "OK",
            "cycle": self.cycle_count,
            "pas": pas.value,
            "conscious": conscious,
            "erps_delta": erps.delta,
            "soliton_persistence": erps.soliton_persistence,
            "mythos": mythic,
            "output_provenance": "crystallized" if conscious else "transient",
        }
