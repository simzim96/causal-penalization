"""
Constants used throughout the causal-penalization codebase.

This module centralizes magic numbers and configuration values to improve
maintainability and clarity.
"""

from typing import Final

# Numerical constants
INVALID_LIKELIHOOD_PENALTY: Final[float] = 1e10
"""Penalty value returned for invalid parameter configurations in likelihood functions."""

SMALL_POSITIVE: Final[float] = 1e-6
"""Small positive value used as lower bound for parameters that must be positive."""

# Parameter bounds
ALPHA_UPPER_BOUND: Final[float] = 0.99
"""Upper bound for branching ratio (alpha) to ensure subcritical process."""

# Simulation defaults
DEFAULT_MAX_EVENTS: Final[int] = 10000
"""Default maximum number of events in Hawkes process simulation."""

DEFAULT_COVARIATE_NOISE_STD: Final[float] = 0.1
"""Standard deviation for noise added to offspring covariates."""

# Optimization defaults
DEFAULT_TOLERANCE: Final[float] = 1e-6
"""Default convergence tolerance for iterative algorithms."""

DEFAULT_MAX_ITERATIONS: Final[int] = 1000
"""Default maximum number of iterations for optimization."""

DEFAULT_PENALIZED_MAX_ITER: Final[int] = 20
"""Default maximum iterations for penalized estimation."""

DEFAULT_PENALIZED_TOL: Final[float] = 1e-4
"""Default tolerance for penalized estimation convergence."""

# Random state
DEFAULT_SEED_START: Final[int] = 100
"""Starting seed value for reproducible simulations."""
