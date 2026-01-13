"""
Simulation module for main simulation experiments.

Re-exports functions from the core module for backward compatibility.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.simulation import generate_data, simulate_marked_hawkes
from core.perturbation import perturb_environments, perturb_environments_flags

__all__ = [
    "generate_data",
    "simulate_marked_hawkes",
    "perturb_environments",
    "perturb_environments_flags",
]
