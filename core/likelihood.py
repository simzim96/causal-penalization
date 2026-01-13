"""
Likelihood functions for marked spatio-temporal Hawkes processes.

This module provides likelihood computation for parameter estimation
in Hawkes process models.
"""

import numpy as np
from numpy.typing import NDArray
from typing import Tuple

from .constants import INVALID_LIKELIHOOD_PENALTY, SMALL_POSITIVE
from .kernels import spatial_kernel
from .logging_config import get_logger

logger = get_logger(__name__)


def neg_log_likelihood(
    params: NDArray[np.floating],
    events: NDArray[np.floating],
    T: float,
    area: float
) -> float:
    """
    Calculate the negative log-likelihood for the marked spatio-temporal Hawkes process.

    This function computes the negative log-likelihood of observing a set of events
    under the marked spatio-temporal Hawkes process model. The likelihood consists
    of two components:
    1. The sum of log-intensities at each event time/location
    2. The negative integral of the intensity function over the entire space-time domain

    Model:
        lambda(t,x,y;z) = mu + sum_{t_j < t} alpha * beta * exp(-beta*(t-t_j))
                          * exp(<gamma, z_j>) * spatial_kernel(x - x_j, y - y_j; sigma)

    Parameters:
        params: Model parameters [mu, alpha, beta, sigma, gamma_1, ..., gamma_m]
            - mu: Background intensity (must be positive)
            - alpha: Branching ratio (must be in (0, 1) for stability)
            - beta: Temporal decay rate (must be positive)
            - sigma: Spatial standard deviation (must be positive)
            - gamma_*: Coefficients for the mark covariates
        events: Array of events with shape (n_events, 3 + num_cov), where each row is
                [t, x, y, z1, z2, ...] representing time, x-coord, y-coord, and covariates.
        T: End time of the observation period.
        area: Area of the spatial region.

    Returns:
        Negative log-likelihood value (-log L). Returns INVALID_LIKELIHOOD_PENALTY
        for invalid parameter values.

    Notes:
        - The integrated intensity is approximated, assuming uniform spatial distribution.
        - For numerical stability, returns a large penalty for invalid parameters.
    """
    mu = params[0]
    alpha = params[1]
    beta = params[2]
    sigma = params[3]
    gamma = params[4:]

    # Validate parameters
    if mu <= 0 or alpha <= 0 or beta <= 0 or sigma <= 0:
        logger.debug(f"Invalid parameters: mu={mu}, alpha={alpha}, beta={beta}, sigma={sigma}")
        return INVALID_LIKELIHOOD_PENALTY

    n = events.shape[0]
    if n == 0:
        logger.warning("Empty events array provided to likelihood function")
        return INVALID_LIKELIHOOD_PENALTY

    log_likelihood = 0.0

    # Sum of log-intensities at each event
    for i in range(n):
        t_i, x_i, y_i = events[i, :3]
        z_i = events[i, 3:] if events.shape[1] > 3 else np.array([])

        intensity = mu

        for j in range(i):
            t_j, x_j, y_j = events[j, :3]
            z_j = events[j, 3:] if events.shape[1] > 3 else np.array([])

            dt = t_i - t_j
            if dt <= 0:
                continue

            # Compute contribution from event j to intensity at event i
            covariate_effect = np.exp(np.dot(gamma, z_j)) if len(gamma) > 0 else 1.0
            contribution = alpha * beta * np.exp(-beta * dt) * covariate_effect
            contribution *= spatial_kernel(x_i - x_j, y_i - y_j, sigma)
            intensity += contribution

        if intensity <= 0:
            logger.debug(f"Non-positive intensity at event {i}: {intensity}")
            return INVALID_LIKELIHOOD_PENALTY

        log_likelihood += np.log(intensity)

    # Integrated intensity over the observation window
    integrated_background = mu * T * area

    integrated_offspring = 0.0
    for j in range(n):
        t_j = events[j, 0]
        z_j = events[j, 3:] if events.shape[1] > 3 else np.array([])
        covariate_effect = np.exp(np.dot(gamma, z_j)) if len(gamma) > 0 else 1.0
        integrated_offspring += alpha * covariate_effect * (1 - np.exp(-beta * (T - t_j)))

    log_likelihood -= (integrated_background + integrated_offspring)

    return -log_likelihood


def get_parameter_bounds(num_cov: int) -> list:
    """
    Create parameter bounds for optimization.

    Parameters:
        num_cov: Number of covariates in the model.

    Returns:
        List of (min, max) tuples for each parameter:
        - mu: (SMALL_POSITIVE, None)
        - alpha: (SMALL_POSITIVE, 0.99)  # Must be subcritical
        - beta: (SMALL_POSITIVE, None)
        - sigma: (SMALL_POSITIVE, None)
        - gamma_*: (None, None) for each covariate
    """
    from .constants import ALPHA_UPPER_BOUND

    base_bounds = [
        (SMALL_POSITIVE, None),          # mu
        (SMALL_POSITIVE, ALPHA_UPPER_BOUND),  # alpha
        (SMALL_POSITIVE, None),          # beta
        (SMALL_POSITIVE, None),          # sigma
    ]
    gamma_bounds = [(None, None)] * num_cov

    return base_bounds + gamma_bounds
