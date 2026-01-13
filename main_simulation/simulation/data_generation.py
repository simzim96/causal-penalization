"""
Data generation for simulation experiments.

This module re-exports functions from the core module for backward compatibility.
The actual implementation is in core/simulation.py.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.simulation import simulate_marked_hawkes, generate_data

__all__ = ["simulate_marked_hawkes", "generate_data"]
