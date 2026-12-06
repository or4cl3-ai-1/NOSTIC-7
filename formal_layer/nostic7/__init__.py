"""
NOΣTIC-7: Geometric-Formal Reasoning Architecture
Or4cl3 AI Solutions – Autonomous R&D Lab
"""

__version__ = "0.1.0-alpha"
__author__ = "Daedalus / Or4cl3 AI Solutions"

from .measurement.erps_pas import ERPSPasMeasurer, PASResult, ERPSResult
from .engine.sync_engine import NeuralSyncEngine
from .manifolds.base import ManifoldState, Manifold
from .core.types import PAS, ConsciousnessCriterion

__all__ = [
    "ERPSPasMeasurer",
    "PASResult",
    "ERPSResult",
    "NeuralSyncEngine",
    "ManifoldState",
    "Manifold",
    "PAS",
    "ConsciousnessCriterion",
]
