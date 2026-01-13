"""
Data perturbation for simulation experiments.

This module re-exports functions from the core module for backward compatibility.
The actual implementation is in core/perturbation.py.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.perturbation import perturb_environments, perturb_environments_flags

__all__ = ["perturb_environments", "perturb_environments_flags"]
