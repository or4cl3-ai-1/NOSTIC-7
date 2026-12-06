#!/usr/bin/env python3
"""
NOΣTIC-7 Minimal End-to-End Cycle
Demonstrates DMAIC recovery via Robbins-Monro and eventual crystallization.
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


def main(num_cycles: int = 24):
    print("=" * 72)
    print("NOΣTIC-7  |  Minimal End-to-End Cycle (with restoring force)")
    print("Geometric-Formal Reasoning Engine – Synthetic Sensorium Test")
    print("=" * 72)

    engine = NeuralSyncEngine(dim=32)

    ok_count = 0
    dmaic_count = 0
    conscious_count = 0

    for i in range(num_cycles):
        sensorium = make_synthetic_sensorium(seed=1000 + i)
        result = engine.cycle(sensorium)

        status = result["status"]
        pas = result.get("pas", 0.0)
        conscious = result.get("conscious", False)
        persistence = result.get("soliton_persistence", 0)
        pas_after = result.get("pas_after_restore")

        if status == "DMAIC":
            dmaic_count += 1
            extra = f" → restored PAS={pas_after:.4f}" if pas_after is not None else ""
            print(f"Cycle {result['cycle']:03d} | PAS={pas:.4f} | DMAIC{extra}")
        else:
            ok_count += 1
            if conscious:
                conscious_count += 1
            marker = "● CRYSTALLIZED" if conscious else "○ transient"
            print(
                f"Cycle {result['cycle']:03d} | PAS={pas:.4f} | "
                f"Persist={persistence:3d} | {marker}"
            )

    print()
    print("Stress pass (high-energy sensorium → expect DMAIC + restore):")
    for i in range(4):
        noisy = {
            "visual_intensity": 2.5,
            "audio_energy": 2.2,
            "proprioceptive": 1.8,
            "ethical_prior": 0.2,
            "timestamp": 9000 + i,
        }
        result = engine.cycle(noisy)
        pas = result.get("pas", 0.0)
        status = result["status"]
        if status == "DMAIC":
            print(f"  Stress {i+1} | PAS={pas:.4f} | DMAIC → restored PAS={result.get('pas_after_restore', 0):.4f}")
        else:
            print(f"  Stress {i+1} | PAS={pas:.4f} | {status}")

    print("-" * 72)
    print(f"Summary: {ok_count} OK  |  {dmaic_count} DMAIC  |  {conscious_count} crystallized")
    print("Final crystallized M1 norm:", round(float(np.linalg.norm(engine.stack.m1.get_state().vector)), 4))
    print("Engine cycles completed:", engine.cycle_count)
    print("=" * 72)
    print("End-to-end cycle finished successfully.")


if __name__ == "__main__":
    main()
