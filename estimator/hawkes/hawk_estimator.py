"""
Marked spatio-temporal Hawkes process estimator.

This module provides parameter estimation for Hawkes processes with
both non-penalized and penalized methods.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.kernels import spatial_kernel
from core.likelihood import neg_log_likelihood, get_parameter_bounds
from core.estimation import estimate_non_penalized, estimate_penalized

# Re-export for backward compatibility
__all__ = [
    "spatial_kernel",
    "neg_log_likelihood",
    "estimate_non_penalized",
    "estimate_penalized",
    "get_parameter_bounds",
]

# Backward compatibility: provide bounds as a function call
def get_default_bounds(num_cov: int = 2):
    """Get default parameter bounds for the given number of covariates."""
    return get_parameter_bounds(num_cov)
