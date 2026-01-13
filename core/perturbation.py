"""
Environment perturbation functions for testing causal inference methods.

This module provides functions to apply various perturbations to event data
across multiple environments, useful for testing the robustness of causal
parameter estimation.
"""

import numpy as np
from numpy.typing import NDArray
from typing import List, Optional

from .logging_config import get_logger

logger = get_logger(__name__)


class PerturbationError(Exception):
    """Exception raised for errors during perturbation operations."""
    pass


def perturb_environments(
    events_list: List[NDArray[np.floating]],
    perturb_fraction: float = 0.5,
    perturb_cov_shift: bool = False,
    shift_value: float = 0.5,
    perturb_cov_remove: bool = False,
    remove_indices: Optional[List[int]] = None,
    perturb_time_offset: bool = False,
    time_offset: float = 10.0,
    rng: Optional[np.random.Generator] = None,
) -> List[NDArray[np.floating]]:
    """
    Perturb a fraction of environments using independent boolean flags.

    This function applies various perturbations to a subset of environments
    to test the robustness of causal inference methods under distributional
    shifts.

    Parameters:
        events_list: List of event arrays (one per environment).
                    Each event array has shape (n_events, 3 + num_cov) with columns:
                    t, x, y, z1, z2, ..., z_num_cov.
        perturb_fraction: Fraction of environments to perturb (between 0 and 1).
        perturb_cov_shift: If True, add a random scaled shift to all covariate columns.
        shift_value: Scale of the shift to add to covariates.
        perturb_cov_remove: If True, remove (set to zero) specified covariate columns.
        remove_indices: List of covariate indices to set to zero.
                       If None and perturb_cov_remove is True, defaults to [0].
        perturb_time_offset: If True, add a constant time offset to all event times.
        time_offset: The constant value to add to event times.
        rng: NumPy random generator. If None, creates one.

    Returns:
        List of perturbed event arrays.

    Raises:
        PerturbationError: If perturbation operations fail.
        ValueError: If parameters are invalid.
    """
    # Validate inputs
    if not 0 <= perturb_fraction <= 1:
        raise ValueError(f"perturb_fraction must be in [0, 1], got {perturb_fraction}")

    if not events_list:
        return []

    # Create random generator if not provided
    if rng is None:
        rng = np.random.default_rng()

    num_env = len(events_list)
    num_to_perturb = int(np.ceil(perturb_fraction * num_env))

    # Randomly choose which environments to perturb
    indices_to_perturb = set(rng.choice(num_env, num_to_perturb, replace=False))

    logger.debug(f"Perturbing environments: {sorted(indices_to_perturb)}")

    perturbed_events_list: List[NDArray[np.floating]] = []

    for i, events in enumerate(events_list):
        # Always copy to avoid modifying original data
        events_copy = events.copy()

        if i in indices_to_perturb:
            # Apply covariate shift
            if perturb_cov_shift:
                try:
                    if events_copy.shape[1] > 3:
                        random_scale = rng.standard_normal()
                        events_copy[:, 3:] += shift_value * random_scale
                        logger.debug(
                            f"Environment {i}: Applied covariate shift "
                            f"(scale={shift_value * random_scale:.3f})"
                        )
                except IndexError as e:
                    raise PerturbationError(
                        f"Failed to apply covariate shift to environment {i}: "
                        f"Array shape {events_copy.shape} does not have covariate columns. "
                        f"Original error: {e}"
                    )

            # Apply covariate removal
            if perturb_cov_remove:
                # Create a fresh copy of remove_indices to avoid mutation
                indices_to_remove = remove_indices if remove_indices is not None else [0]

                for idx in indices_to_remove:
                    try:
                        col_idx = 3 + idx
                        if col_idx < events_copy.shape[1]:
                            events_copy[:, col_idx] = 0
                            logger.debug(
                                f"Environment {i}: Removed covariate at index {idx}"
                            )
                        else:
                            logger.warning(
                                f"Environment {i}: Covariate index {idx} out of bounds "
                                f"(max index: {events_copy.shape[1] - 4})"
                            )
                    except IndexError as e:
                        raise PerturbationError(
                            f"Failed to remove covariate {idx} in environment {i}: "
                            f"Array shape {events_copy.shape}. Original error: {e}"
                        )

            # Apply time offset
            if perturb_time_offset:
                try:
                    events_copy[:, 0] += time_offset
                    logger.debug(
                        f"Environment {i}: Applied time offset of {time_offset}"
                    )
                except IndexError as e:
                    raise PerturbationError(
                        f"Failed to apply time offset to environment {i}: "
                        f"Array shape {events_copy.shape}. Original error: {e}"
                    )

        perturbed_events_list.append(events_copy)

    return perturbed_events_list


# Alias for backward compatibility
perturb_environments_flags = perturb_environments
