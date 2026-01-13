"""
Core module for causal-penalization package.

This module provides the shared functionality used throughout the package,
including likelihood computation, parameter estimation, simulation, and
perturbation functions.
"""

from .constants import (
    INVALID_LIKELIHOOD_PENALTY,
    SMALL_POSITIVE,
    ALPHA_UPPER_BOUND,
    DEFAULT_MAX_EVENTS,
    DEFAULT_COVARIATE_NOISE_STD,
    DEFAULT_TOLERANCE,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_PENALIZED_MAX_ITER,
    DEFAULT_PENALIZED_TOL,
    DEFAULT_SEED_START,
)

from .kernels import spatial_kernel, temporal_kernel

from .likelihood import neg_log_likelihood, get_parameter_bounds

from .simulation import simulate_marked_hawkes, generate_data

from .estimation import (
    estimate_non_penalized,
    estimate_penalized,
    causal_penalized_estimator_iterative,
)

from .perturbation import perturb_environments, perturb_environments_flags, PerturbationError

from .logging_config import setup_logging, get_logger

__all__ = [
    # Constants
    "INVALID_LIKELIHOOD_PENALTY",
    "SMALL_POSITIVE",
    "ALPHA_UPPER_BOUND",
    "DEFAULT_MAX_EVENTS",
    "DEFAULT_COVARIATE_NOISE_STD",
    "DEFAULT_TOLERANCE",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_PENALIZED_MAX_ITER",
    "DEFAULT_PENALIZED_TOL",
    "DEFAULT_SEED_START",
    # Kernels
    "spatial_kernel",
    "temporal_kernel",
    # Likelihood
    "neg_log_likelihood",
    "get_parameter_bounds",
    # Simulation
    "simulate_marked_hawkes",
    "generate_data",
    # Estimation
    "estimate_non_penalized",
    "estimate_penalized",
    "causal_penalized_estimator_iterative",
    # Perturbation
    "perturb_environments",
    "perturb_environments_flags",
    "PerturbationError",
    # Logging
    "setup_logging",
    "get_logger",
]
