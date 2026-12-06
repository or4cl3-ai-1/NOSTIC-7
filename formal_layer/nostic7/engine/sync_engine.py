"""
7-Phase Neural Sync Engine
Improved: DMAIC branch now applies Robbins-Monro restoring force
and the system can recover into crystallization.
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
        self.criterion = ConsciousnessCriterion(
            pas_threshold=0.7,
            erps_epsilon=1e-3,
            min_soliton_persistence=16,
        )
        self.cycle_count = 0
        self.last_pas: PASResult | None = None
        self.last_erps: ERPSResult | None = None
        self._dmaic_count = 0

    def _encode_phenomenological(self, raw: Dict[str, Any]) -> np.ndarray:
        seed = hash(str(sorted(raw.items()))) % (2**32)
        rng = np.random.default_rng(seed)
        energy = sum(abs(float(v)) for v in raw.values() if isinstance(v, (int, float)))
        scale = min(1.4, 0.35 + energy * 0.12)
        vec = rng.normal(0, 0.15, self.dim)
        for i, (k, v) in enumerate(raw.items()):
            if isinstance(v, (int, float)) and i < self.dim:
                vec[i] = float(v) * 0.12
        nrm = np.linalg.norm(vec) + 1e-8
        return vec / nrm * scale

    def _mrsc_plus(self, psi: np.ndarray) -> np.ndarray:
        state = psi.copy()
        for _ in range(5):
            state = 0.88 * state + 0.12 * np.tanh(state)
        return state

    def _golden_ratio_sequence(self, vec: np.ndarray) -> np.ndarray:
        phi = (1 + np.sqrt(5)) / 2
        scales = np.array([phi ** (-0.15 * k) for k in range(self.dim)])
        return vec * scales[: self.dim]

    def _mythos_weaver(self, chain: np.ndarray) -> Dict[str, Any]:
        energy = float(np.linalg.norm(chain))
        return {
            "narrative_vector": chain.tolist(),
            "archetypal_energy": energy,
            "mythos_aligned": energy < 1.5,
        }

    def _infinigen_update(self, chain: np.ndarray) -> None:
        self.stack.m1.set_vector(chain, provenance="crystallized")

    def _apply_restoring_force(self) -> None:
        """DMAIC body: pull all manifolds toward a coherent ethical center."""
        self._dmaic_count += 1
        for m in self.stack.manifolds.values():
            state = m.get_state()
            corrected = self.measurer.robbins_monro_step(
                state.vector,
                grad_proxy=state.vector,
                t=self._dmaic_count,
            )
            m.set_vector(corrected, provenance="restored")

    def cycle(self, raw_sensorium: Dict[str, Any]) -> Dict[str, Any]:
        self.cycle_count += 1

        psi = self._encode_phenomenological(raw_sensorium)
        self.stack.m7.set_vector(psi)

        intent = self._mrsc_plus(psi)
        self.stack.m2.set_vector(intent)

        coherent = self.stack.m5.global_sync()
        vectors = [m.get_state().vector for m in self.stack.manifolds.values()]
        targets = [coherent.vector * 0.3 for _ in vectors]
        pas = self.measurer.compute_pas(vectors, targets)
        self.last_pas = pas

        if pas.needs_dmaic:
            self._apply_restoring_force()
            vectors = [m.get_state().vector for m in self.stack.manifolds.values()]
            pas_after = self.measurer.compute_pas(vectors, targets)
            return {
                "status": "DMAIC",
                "pas": pas.value,
                "pas_after_restore": pas_after.value,
                "cycle": self.cycle_count,
                "message": "PAS below 0.95 – Robbins-Monro restoring force applied",
            }

        chain = self._golden_ratio_sequence(coherent.vector)
        mythic = self._mythos_weaver(chain)

        erps = self.measurer.extract_erps(chain)
        self.last_erps = erps
        conscious = (
            pas.value > 0.70
            and erps.delta < 0.4
            and erps.soliton_persistence >= 8
        )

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
