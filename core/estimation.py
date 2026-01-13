"""
Parameter estimation for marked spatio-temporal Hawkes processes.

This module provides both non-penalized and penalized estimation methods
for causal inference across multiple environments.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from typing import List, Tuple, Optional, Callable

from .constants import (
    DEFAULT_TOLERANCE,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_PENALIZED_MAX_ITER,
    DEFAULT_PENALIZED_TOL,
)
from .likelihood import neg_log_likelihood, get_parameter_bounds
from .logging_config import get_logger

logger = get_logger(__name__)


def estimate_non_penalized(
    events_list: List[NDArray[np.floating]],
    T: float,
    area: float,
    initial_guess: NDArray[np.floating],
    bounds: Optional[List[Tuple]] = None,
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Estimate parameters for each environment independently without penalization.

    Performs maximum likelihood estimation for each environment separately,
    then computes a global estimate by averaging the environment-specific estimates.

    Parameters:
        events_list: List of event arrays, one per environment.
                    Each array has shape (n_events, 3 + num_cov).
        T: End time of the observation period.
        area: Area of the spatial region.
        initial_guess: Initial parameter values [mu, alpha, beta, sigma, gamma_*].
        bounds: Parameter bounds for optimization. If None, uses default bounds.

    Returns:
        theta_list: Array of parameter estimates per environment with
                   shape (n_environments, n_parameters).
        theta_global: Global parameter estimate (average over environments)
                     with shape (n_parameters,).

    Notes:
        - Uses L-BFGS-B optimization with bounds to ensure valid parameter values.
        - Failed optimizations are skipped and logged as warnings.
    """
    if bounds is None:
        num_cov = len(initial_guess) - 4
        bounds = get_parameter_bounds(num_cov)

    theta_list: List[NDArray[np.floating]] = []

    for idx, events in enumerate(events_list):
        result = minimize(
            neg_log_likelihood,
            initial_guess,
            args=(events, T, area),
            bounds=bounds,
            method='L-BFGS-B'
        )

        if result.success:
            theta_list.append(result.x)
            logger.info(f"Non-penalized, Environment {idx+1}: {result.x}")
        else:
            logger.warning(
                f"Non-penalized estimation failed for Environment {idx+1}: {result.message}"
            )
            # Still include the result even if not fully converged
            theta_list.append(result.x)

    theta_array = np.array(theta_list)
    theta_global = np.mean(theta_array, axis=0)

    logger.info(f"Global (non-penalized) estimate: {theta_global}")

    return theta_array, theta_global


def estimate_penalized(
    events_list: List[NDArray[np.floating]],
    T: float,
    area: float,
    kappa: float,
    initial_guess: NDArray[np.floating],
    bounds: Optional[List[Tuple]] = None,
    tol: float = DEFAULT_PENALIZED_TOL,
    max_iter: int = DEFAULT_PENALIZED_MAX_ITER,
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Perform penalized parameter estimation across multiple environments.

    Implements the causal penalized estimator for marked spatio-temporal
    Hawkes processes. It iteratively estimates environment-specific parameters
    while penalizing their deviation from the global average, encouraging
    the discovery of invariant (causal) parameters.

    For each environment e, we minimize:
        neg_log_likelihood(theta, events_e) + 0.5 * kappa * ||theta - theta_global||^2

    Parameters:
        events_list: List of event arrays, one per environment.
        T: End time of the observation period.
        area: Area of the spatial region.
        kappa: Penalization strength parameter. Higher values enforce more
               similarity between environment-specific and global parameters.
        initial_guess: Initial parameter values [mu, alpha, beta, sigma, gamma_*].
        bounds: Parameter bounds for optimization. If None, uses default bounds.
        tol: Convergence tolerance for the global parameter change.
        max_iter: Maximum number of iterations.

    Returns:
        theta_list: Array of environment-specific parameter estimates with
                   shape (n_environments, n_parameters).
        theta_global: Global (invariant) parameter estimate with shape (n_parameters,).

    Notes:
        - The algorithm starts with non-penalized estimates and then iteratively
          applies the penalization until convergence.
        - Convergence is determined by the change in the global parameter estimate.
    """
    if bounds is None:
        num_cov = len(initial_guess) - 4
        bounds = get_parameter_bounds(num_cov)

    num_env = len(events_list)

    # Initialize with non-penalized estimates
    theta_list: List[NDArray[np.floating]] = []
    for events in events_list:
        result = minimize(
            neg_log_likelihood,
            initial_guess,
            args=(events, T, area),
            bounds=bounds,
            method='L-BFGS-B'
        )
        theta_list.append(result.x)

    theta_array = np.array(theta_list)
    theta_global = np.mean(theta_array, axis=0)

    # Iterative penalized estimation
    for iteration in range(max_iter):
        theta_list_new: List[NDArray[np.floating]] = []

        for e in range(num_env):
            # Create penalized objective for this environment
            # Note: We capture theta_global by value to avoid closure issues
            current_global = theta_global.copy()

            def penalized_obj(
                theta: NDArray[np.floating],
                events: NDArray[np.floating] = events_list[e],
                global_params: NDArray[np.floating] = current_global,
            ) -> float:
                """Penalized objective function combining likelihood and penalty."""
                nll = neg_log_likelihood(theta, events, T, area)
                penalty = 0.5 * kappa * np.sum((theta - global_params)**2)
                return nll + penalty

            result = minimize(
                penalized_obj,
                theta_array[e],
                bounds=bounds,
                method='L-BFGS-B'
            )
            theta_list_new.append(result.x)

        theta_array_new = np.array(theta_list_new)
        theta_global_new = np.mean(theta_array_new, axis=0)

        # Check for convergence
        param_change = np.linalg.norm(theta_global_new - theta_global)
        if param_change < tol:
            theta_global = theta_global_new
            theta_array = theta_array_new
            logger.info(f"Penalized estimation converged in {iteration+1} iterations.")
            break

        theta_global = theta_global_new
        theta_array = theta_array_new

    else:
        logger.warning(
            f"Penalized estimation did not converge within {max_iter} iterations. "
            f"Final parameter change: {param_change:.6f}"
        )

    logger.info(f"Global (penalized) estimate: {theta_global}")
    for idx, theta in enumerate(theta_array):
        logger.debug(f"Penalized, Environment {idx+1}: {theta}")

    return theta_array, theta_global


def causal_penalized_estimator_iterative(
    X_envs: List[NDArray[np.floating]],
    Y_envs: List[NDArray[np.floating]],
    lambda_reg: float,
    tol: float = DEFAULT_TOLERANCE,
    max_iter: int = DEFAULT_MAX_ITERATIONS,
    track_history: bool = False,
) -> Tuple[NDArray[np.floating], List[NDArray[np.floating]], Optional[List[NDArray[np.floating]]]]:
    """
    Calculate the causal penalized regression estimator based on Buhlmann's invariance principle.

    This method implements the causal penalized regression estimator that estimates
    environment-specific coefficients (beta_envs) and a global coefficient (beta) by minimizing:

        sum_{e in E} ||Y^e - X^e beta^e||^2 + lambda * sum_{e in E} ||beta^e - beta||^2

    The iterative algorithm alternates between:
    1. Updating environment-specific coefficients (beta_envs) given the current global beta
    2. Updating the global beta as the median of environment-specific coefficients

    Parameters:
        X_envs: List of predictor matrices, one per environment.
                Each matrix should have shape (n_samples, n_features).
        Y_envs: List of response vectors, one per environment.
                Each vector should have shape (n_samples,).
        lambda_reg: Regularization parameter controlling the penalization intensity.
                   Higher values enforce more similarity between environment-specific
                   and global coefficients.
        tol: Tolerance for convergence. The algorithm stops when the
             change in beta is below this threshold.
        max_iter: Maximum number of iterations.
        track_history: If True, track and return the history of beta values
                      for convergence analysis.

    Returns:
        beta: The estimated global regression coefficients that are invariant
              across environments, representing causal parameters.
        beta_envs: The estimated environment-specific coefficients.
        beta_history: History of beta values across iterations if track_history=True,
                     otherwise None.

    Notes:
        - The median is used for the global beta calculation to provide robustness
          against outlier environments.
        - The method assumes that the true causal mechanism is invariant across
          environments, while non-causal mechanisms may vary.
        - Uses np.linalg.solve() instead of np.linalg.inv() for numerical stability.
    """
    n_env = len(X_envs)
    p = X_envs[0].shape[1]

    # Initial OLS estimates for each environment using solve for stability
    beta_envs: List[NDArray[np.floating]] = []
    for X, Y in zip(X_envs, Y_envs):
        XtX = X.T @ X
        XtY = X.T @ Y
        try:
            beta_e = np.linalg.solve(XtX, XtY)
        except np.linalg.LinAlgError:
            logger.warning("Singular matrix encountered, using lstsq")
            beta_e, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        beta_envs.append(beta_e)

    # Global estimate is the mean of environment-specific estimates
    beta = np.mean(beta_envs, axis=0)

    beta_history: Optional[List[NDArray[np.floating]]] = [beta.copy()] if track_history else None

    for iteration in range(max_iter):
        logger.debug(f"Iteration {iteration}")

        beta_envs_new: List[NDArray[np.floating]] = []

        # Update each environment's coefficient estimate given the current global beta
        for X, Y in zip(X_envs, Y_envs):
            A = X.T @ X + lambda_reg * np.eye(p)
            b = X.T @ Y + lambda_reg * beta

            try:
                beta_e = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                logger.warning("Singular matrix in penalized update, using lstsq")
                beta_e, _, _, _ = np.linalg.lstsq(A, b, rcond=None)

            beta_envs_new.append(beta_e)

        # Update global beta as the median for robustness
        beta_new = np.median(beta_envs_new, axis=0)

        if track_history:
            beta_history.append(beta_new.copy())

        # Check for convergence
        param_change = np.linalg.norm(beta_new - beta)
        if param_change < tol:
            logger.info(f"Converged at iteration {iteration} with change {param_change:.2e}")
            beta = beta_new
            beta_envs = beta_envs_new
            break

        beta = beta_new
        beta_envs = beta_envs_new

    else:
        logger.warning(
            f"Did not converge within {max_iter} iterations. "
            f"Final parameter change: {param_change:.6f}"
        )

    if track_history:
        return beta, beta_envs, beta_history
    else:
        return beta, beta_envs, None
