"""
Estimation module for main simulation experiments.

Re-exports functions from the core module for backward compatibility.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.likelihood import neg_log_likelihood, get_parameter_bounds
from core.kernels import spatial_kernel
from core.estimation import estimate_non_penalized, estimate_penalized

# Alias for backward compatibility
get_bounds = get_parameter_bounds

__all__ = [
    "neg_log_likelihood",
    "spatial_kernel",
    "get_bounds",
    "get_parameter_bounds",
    "estimate_non_penalized",
    "estimate_penalized",
]
