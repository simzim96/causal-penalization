"""
Simulation functions for marked spatio-temporal Hawkes processes.

This module provides functions for simulating Hawkes process realizations
across multiple environments.
"""

import numpy as np
from numpy.typing import NDArray
from typing import List, Optional, Tuple

from .constants import (
    DEFAULT_MAX_EVENTS,
    DEFAULT_COVARIATE_NOISE_STD,
    DEFAULT_SEED_START,
)
from .logging_config import get_logger

logger = get_logger(__name__)


def simulate_marked_hawkes(
    mu: float,
    alpha: float,
    beta: float,
    sigma: float,
    T: float,
    region: Tuple[float, float, float, float],
    num_cov: int = 2,
    true_gamma: Optional[NDArray[np.floating]] = None,
    max_events: int = DEFAULT_MAX_EVENTS,
    covariate_noise_std: float = DEFAULT_COVARIATE_NOISE_STD,
    rng: Optional[np.random.Generator] = None,
) -> NDArray[np.floating]:
    """
    Simulate a marked spatio-temporal Hawkes process with covariates.

    Each event is represented as (t, x, y, z1, z2, ..., z_num_cov) where (x,y)
    is the spatial location and the z's are covariates. Immigrant events are
    generated with constant intensity and their covariates are drawn uniformly
    from [0,1]. Offspring events are generated using an exponential waiting time
    and Gaussian spatial displacement; their covariates are inherited from the
    parent with added Gaussian noise.

    The expected number of offspring for a parent is given by:
        offspring_mean = alpha * exp(<gamma, z_parent>)
    where true_gamma is the true covariate effect vector.

    Parameters:
        mu: Background intensity per unit time and area.
        alpha: Baseline mean number of offspring per event.
        beta: Temporal decay rate.
        sigma: Standard deviation of the Gaussian spatial kernel.
        T: Time horizon.
        region: (xmin, xmax, ymin, ymax) for spatial domain.
        num_cov: Number of covariates per event.
        true_gamma: True covariate effect vector (length=num_cov).
                   If None, covariate effects are ignored.
        max_events: Maximum number of events to simulate (prevents runaway).
        covariate_noise_std: Standard deviation for offspring covariate noise.
        rng: NumPy random generator for reproducibility. If None, creates one.

    Returns:
        Array of events with shape (n_events, 3 + num_cov).

    Raises:
        ValueError: If parameters are invalid.
    """
    # Validate parameters
    if mu <= 0:
        raise ValueError(f"mu must be positive, got {mu}")
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    if beta <= 0:
        raise ValueError(f"beta must be positive, got {beta}")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    if max_events <= 0:
        raise ValueError(f"max_events must be positive, got {max_events}")

    # Create random generator if not provided
    if rng is None:
        rng = np.random.default_rng()

    xmin, xmax, ymin, ymax = region
    area = (xmax - xmin) * (ymax - ymin)

    # Generate immigrant (background) events
    n_immigrants = rng.poisson(mu * T * area)
    # Limit immigrants to max_events
    n_immigrants = min(n_immigrants, max_events)

    immigrants: List[Tuple] = []

    for _ in range(n_immigrants):
        t = rng.uniform(0, T)
        x = rng.uniform(xmin, xmax)
        y = rng.uniform(ymin, ymax)
        covs = rng.uniform(0, 1, size=num_cov)
        immigrants.append((t, x, y, *covs))

    immigrants.sort(key=lambda ev: ev[0])

    events = immigrants.copy()
    queue = immigrants.copy()

    if len(events) >= max_events:
        logger.warning(
            f"Maximum number of events ({max_events}) reached during immigrant generation. "
            "No offspring will be generated."
        )

    # Generate offspring events
    max_reached = False
    while queue and len(events) < max_events and not max_reached:
        parent = queue.pop(0)
        t_parent, x_parent, y_parent = parent[0], parent[1], parent[2]
        cov_parent = np.array(parent[3:])

        # Compute offspring mean with covariate modulation
        if true_gamma is not None:
            offspring_mean = alpha * np.exp(np.dot(cov_parent, true_gamma))
        else:
            offspring_mean = alpha

        n_offspring = rng.poisson(offspring_mean)

        for _ in range(n_offspring):
            if len(events) >= max_events:
                logger.warning(
                    f"Maximum number of events ({max_events}) reached. "
                    "Consider increasing max_events or checking alpha value."
                )
                max_reached = True
                break

            dt = rng.exponential(1.0 / beta)
            t_child = t_parent + dt

            if t_child > T:
                continue

            dx = rng.normal(0, sigma)
            dy = rng.normal(0, sigma)
            x_child = x_parent + dx
            y_child = y_parent + dy

            # Offspring covariates: parent's covariates plus noise, clipped to [0,1]
            cov_child = np.clip(
                cov_parent + rng.normal(0, covariate_noise_std, size=num_cov),
                0, 1
            )

            child = (t_child, x_child, y_child, *cov_child)
            events.append(child)
            queue.append(child)

    # Sort events by time and return as array
    if events:
        events.sort(key=lambda ev: ev[0])
        return np.array(events)
    else:
        # Return empty 2D array with correct shape
        return np.empty((0, 3 + num_cov))


def generate_data(
    num_env: int,
    mu: float,
    alpha: float,
    beta: float,
    sigma: float,
    T: float,
    region: Tuple[float, float, float, float],
    num_cov: int = 2,
    true_gamma: Optional[NDArray[np.floating]] = None,
    max_events: int = DEFAULT_MAX_EVENTS,
    seeds: Optional[List[int]] = None,
    show_progress: bool = True,
) -> List[NDArray[np.floating]]:
    """
    Generate simulation data for multiple environments.

    Parameters:
        num_env: Number of environments to generate.
        mu: Background intensity per unit time and area.
        alpha: Baseline mean number of offspring per event.
        beta: Temporal decay rate.
        sigma: Standard deviation of the Gaussian spatial kernel.
        T: Time horizon.
        region: (xmin, xmax, ymin, ymax) for spatial domain.
        num_cov: Number of covariates per event.
        true_gamma: True covariate effect vector (length=num_cov).
        max_events: Maximum number of events to simulate per environment.
        seeds: Random seeds for each environment. If None, uses sequential seeds.
        show_progress: Whether to show progress bar (requires tqdm).

    Returns:
        List of event arrays, one per environment.
    """
    if seeds is None:
        seeds = list(range(DEFAULT_SEED_START, DEFAULT_SEED_START + num_env))

    events_list: List[NDArray[np.floating]] = []

    # Try to use tqdm for progress bar
    iterator = range(num_env)
    if show_progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Generating data")
        except ImportError:
            logger.debug("tqdm not available, progress bar disabled")

    for i in iterator:
        rng = np.random.default_rng(seeds[i])
        events = simulate_marked_hawkes(
            mu=mu,
            alpha=alpha,
            beta=beta,
            sigma=sigma,
            T=T,
            region=region,
            num_cov=num_cov,
            true_gamma=true_gamma,
            max_events=max_events,
            rng=rng,
        )
        events_list.append(events)
        logger.info(f"Environment {i+1} (seed={seeds[i]}): {events.shape[0]} events simulated.")

    return events_list
