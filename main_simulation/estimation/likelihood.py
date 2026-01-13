"""
Likelihood functions for Hawkes processes.

This module re-exports functions from the core module for backward compatibility.
The actual implementation is in core/likelihood.py.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.likelihood import neg_log_likelihood
from core.kernels import spatial_kernel

__all__ = ["neg_log_likelihood", "spatial_kernel"]
