"""
Kernel functions for spatio-temporal point processes.

This module contains kernel functions used in Hawkes process models,
including spatial and temporal kernels.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def spatial_kernel(x_diff: ArrayLike, y_diff: ArrayLike, sigma: float) -> NDArray[np.floating]:
    """
    Compute the Gaussian spatial kernel for the Hawkes process.

    This function calculates the probability density of spatial influence
    between two events separated by x_diff and y_diff. The kernel follows
    a bivariate Gaussian distribution centered at the origin:

        f(dx, dy) = 1/(2*pi*sigma^2) * exp(-(dx^2 + dy^2)/(2*sigma^2))

    Parameters:
        x_diff: The x-coordinate difference between two spatial points.
                Can be a scalar or array.
        y_diff: The y-coordinate difference between two spatial points.
                Can be a scalar or array.
        sigma: The standard deviation parameter controlling the spatial spread.
               Larger values result in wider spatial influence. Must be positive.

    Returns:
        The value of the kernel at the given spatial difference(s).

    Raises:
        ValueError: If sigma is not positive.

    Examples:
        >>> spatial_kernel(0.0, 0.0, 1.0)  # Maximum at origin
        0.15915494309189535

        >>> spatial_kernel(1.0, 1.0, 1.0)  # Decay with distance
        0.05854983152431917
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")

    x_diff = np.asarray(x_diff)
    y_diff = np.asarray(y_diff)

    normalization = 1.0 / (2 * np.pi * sigma**2)
    distance_sq = x_diff**2 + y_diff**2
    return normalization * np.exp(-distance_sq / (2 * sigma**2))


def temporal_kernel(dt: ArrayLike, beta: float) -> NDArray[np.floating]:
    """
    Compute the exponential temporal kernel for the Hawkes process.

    This kernel models the temporal decay of influence from past events:

        g(dt) = beta * exp(-beta * dt)  for dt > 0

    Parameters:
        dt: Time difference(s) between events. Must be positive.
        beta: Temporal decay rate. Larger values cause faster decay.
              Must be positive.

    Returns:
        The value of the temporal kernel at the given time difference(s).

    Raises:
        ValueError: If beta is not positive.
    """
    if beta <= 0:
        raise ValueError(f"beta must be positive, got {beta}")

    dt = np.asarray(dt)
    return beta * np.exp(-beta * dt)
