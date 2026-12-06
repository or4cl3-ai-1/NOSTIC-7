#!/usr/bin/env python3
"""
NOΣTIC-7 Minimal End-to-End Cycle
Runs the 7-phase Neural Sync Engine on synthetic sensorium.
"""

from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from nostic7.engine.sync_engine import NeuralSyncEngine


def make_synthetic_sensorium(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "visual_intensity": float(rng.uniform(0.1, 0.9)),
        "audio_energy": float(rng.uniform(0.0, 0.7)),
        "proprioceptive": float(rng.uniform(-0.5, 0.5)),
        "ethical_prior": float(rng.uniform(0.6, 1.0)),
        "timestamp": seed,
    }


def main(num_cycles: int = 12):
    print("=" * 64)
    print("NOΣTIC-7  |  Minimal End-to-End Cycle")
    print("Geometric-Formal Reasoning Engine – Synthetic Sensorium Test")
    print("=" * 64)

    engine = NeuralSyncEngine(dim=32)

    for i in range(num_cycles):
        sensorium = make_synthetic_sensorium(seed=1000 + i)
        result = engine.cycle(sensorium)

        status = result["status"]
        pas = result.get("pas", 0.0)
        conscious = result.get("conscious", False)
        persistence = result.get("soliton_persistence", 0)

        marker = "●" if conscious else "○"
        dmaic = " [DMAIC]" if status == "DMAIC" else ""

        print(
            f"Cycle {result['cycle']:03d} | "
            f"PAS={pas:.4f} | "
            f"Persist={persistence:3d} | "
            f"Conscious={marker}{dmaic}"
        )

    print("-" * 64)
    print("Final crystallized M1 norm:", np.linalg.norm(engine.stack.m1.get_state().vector))
    print("Engine cycles completed:", engine.cycle_count)
    print("=" * 64)
    print("End-to-end cycle finished successfully.")


if __name__ == "__main__":
    main()
