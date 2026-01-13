"""
Unit tests for the core module.

Tests cover kernels, likelihood, simulation, estimation, and perturbation functions.
"""

import numpy as np
import pytest
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.constants import (
    INVALID_LIKELIHOOD_PENALTY,
    SMALL_POSITIVE,
    ALPHA_UPPER_BOUND,
    DEFAULT_MAX_EVENTS,
)
from core.kernels import spatial_kernel, temporal_kernel
from core.likelihood import neg_log_likelihood, get_parameter_bounds
from core.simulation import simulate_marked_hawkes, generate_data
from core.estimation import (
    estimate_non_penalized,
    estimate_penalized,
    causal_penalized_estimator_iterative,
)
from core.perturbation import perturb_environments, PerturbationError


class TestConstants:
    """Test that constants have expected values."""

    def test_invalid_likelihood_penalty_is_large(self):
        """INVALID_LIKELIHOOD_PENALTY should be a large positive number."""
        assert INVALID_LIKELIHOOD_PENALTY > 1e6
        assert INVALID_LIKELIHOOD_PENALTY > 0

    def test_small_positive_is_small(self):
        """SMALL_POSITIVE should be a small positive number."""
        assert SMALL_POSITIVE > 0
        assert SMALL_POSITIVE < 1e-4

    def test_alpha_upper_bound_is_subcritical(self):
        """ALPHA_UPPER_BOUND should be less than 1 for subcritical processes."""
        assert ALPHA_UPPER_BOUND < 1.0
        assert ALPHA_UPPER_BOUND > 0


class TestSpatialKernel:
    """Tests for the spatial_kernel function."""

    def test_spatial_kernel_at_origin(self):
        """Kernel should have maximum value at origin."""
        sigma = 1.0
        value_at_origin = spatial_kernel(0.0, 0.0, sigma)
        value_away = spatial_kernel(1.0, 0.0, sigma)
        assert value_at_origin > value_away

    def test_spatial_kernel_symmetric(self):
        """Kernel should be symmetric."""
        sigma = 1.0
        assert np.isclose(
            spatial_kernel(1.0, 0.0, sigma),
            spatial_kernel(-1.0, 0.0, sigma)
        )
        assert np.isclose(
            spatial_kernel(0.0, 1.0, sigma),
            spatial_kernel(0.0, -1.0, sigma)
        )
        assert np.isclose(
            spatial_kernel(1.0, 1.0, sigma),
            spatial_kernel(-1.0, -1.0, sigma)
        )

    def test_spatial_kernel_integrates_to_one(self):
        """2D Gaussian kernel should integrate to approximately 1."""
        sigma = 1.0
        # Numerical integration over a large grid
        x = np.linspace(-10, 10, 1000)
        y = np.linspace(-10, 10, 1000)
        dx = x[1] - x[0]
        dy = y[1] - y[0]

        X, Y = np.meshgrid(x, y)
        Z = spatial_kernel(X, Y, sigma)
        integral = np.sum(Z) * dx * dy

        assert np.isclose(integral, 1.0, rtol=0.01)

    def test_spatial_kernel_invalid_sigma(self):
        """Should raise ValueError for non-positive sigma."""
        with pytest.raises(ValueError, match="sigma must be positive"):
            spatial_kernel(0.0, 0.0, 0.0)
        with pytest.raises(ValueError, match="sigma must be positive"):
            spatial_kernel(0.0, 0.0, -1.0)

    def test_spatial_kernel_array_input(self):
        """Should handle array inputs correctly."""
        x_diff = np.array([0.0, 1.0, 2.0])
        y_diff = np.array([0.0, 1.0, 2.0])
        result = spatial_kernel(x_diff, y_diff, 1.0)
        assert result.shape == (3,)
        assert result[0] > result[1] > result[2]


class TestTemporalKernel:
    """Tests for the temporal_kernel function."""

    def test_temporal_kernel_decay(self):
        """Kernel should decay with time."""
        beta = 1.0
        assert temporal_kernel(0.0, beta) > temporal_kernel(1.0, beta)
        assert temporal_kernel(1.0, beta) > temporal_kernel(2.0, beta)

    def test_temporal_kernel_invalid_beta(self):
        """Should raise ValueError for non-positive beta."""
        with pytest.raises(ValueError, match="beta must be positive"):
            temporal_kernel(1.0, 0.0)
        with pytest.raises(ValueError, match="beta must be positive"):
            temporal_kernel(1.0, -1.0)


class TestLikelihood:
    """Tests for the likelihood function."""

    def test_neg_log_likelihood_invalid_params(self):
        """Should return penalty for invalid parameters."""
        events = np.array([[0.5, 0.5, 0.5, 0.3, 0.3]])

        # Negative mu
        params = np.array([-0.1, 0.5, 0.8, 0.5, 0.0, 0.0])
        assert neg_log_likelihood(params, events, 1.0, 1.0) == INVALID_LIKELIHOOD_PENALTY

        # Negative alpha
        params = np.array([0.1, -0.5, 0.8, 0.5, 0.0, 0.0])
        assert neg_log_likelihood(params, events, 1.0, 1.0) == INVALID_LIKELIHOOD_PENALTY

    def test_neg_log_likelihood_returns_finite(self):
        """Should return finite value for valid parameters."""
        events = np.array([
            [0.1, 0.5, 0.5, 0.3, 0.3],
            [0.5, 0.6, 0.4, 0.4, 0.4],
            [0.8, 0.7, 0.6, 0.5, 0.5],
        ])
        params = np.array([0.1, 0.5, 0.8, 0.5, 0.1, 0.1])
        result = neg_log_likelihood(params, events, 1.0, 1.0)
        assert np.isfinite(result)

    def test_get_parameter_bounds(self):
        """Should return correct bounds structure."""
        bounds = get_parameter_bounds(2)
        assert len(bounds) == 6  # mu, alpha, beta, sigma, gamma1, gamma2

        # Check mu bounds
        assert bounds[0][0] == SMALL_POSITIVE
        assert bounds[0][1] is None

        # Check alpha bounds (subcritical)
        assert bounds[1][0] == SMALL_POSITIVE
        assert bounds[1][1] == ALPHA_UPPER_BOUND

        # Check gamma bounds (unbounded)
        assert bounds[4][0] is None
        assert bounds[4][1] is None


class TestSimulation:
    """Tests for simulation functions."""

    def test_simulate_marked_hawkes_basic(self):
        """Should generate valid event array."""
        rng = np.random.default_rng(42)
        events = simulate_marked_hawkes(
            mu=0.1,
            alpha=0.3,
            beta=1.0,
            sigma=0.5,
            T=10.0,
            region=(0, 1, 0, 1),
            num_cov=2,
            max_events=100,
            rng=rng,
        )

        assert events.ndim == 2
        assert events.shape[1] == 5  # t, x, y, z1, z2

        # Times should be positive and sorted
        assert np.all(events[:, 0] >= 0)
        assert np.all(events[:, 0] <= 10.0)
        assert np.all(np.diff(events[:, 0]) >= 0)  # sorted

    def test_simulate_marked_hawkes_respects_max_events(self):
        """Should not exceed max_events."""
        rng = np.random.default_rng(42)
        max_events = 50
        events = simulate_marked_hawkes(
            mu=1.0,  # High intensity to generate many events
            alpha=0.5,
            beta=1.0,
            sigma=0.5,
            T=100.0,
            region=(0, 10, 0, 10),
            max_events=max_events,
            rng=rng,
        )
        assert len(events) <= max_events

    def test_simulate_marked_hawkes_invalid_params(self):
        """Should raise ValueError for invalid parameters."""
        with pytest.raises(ValueError, match="mu must be positive"):
            simulate_marked_hawkes(
                mu=-0.1, alpha=0.5, beta=1.0, sigma=0.5,
                T=10.0, region=(0, 1, 0, 1)
            )

    def test_generate_data_multiple_envs(self):
        """Should generate correct number of environments."""
        events_list = generate_data(
            num_env=3,
            mu=0.1,
            alpha=0.3,
            beta=1.0,
            sigma=0.5,
            T=10.0,
            region=(0, 1, 0, 1),
            max_events=50,
            show_progress=False,
        )
        assert len(events_list) == 3
        for events in events_list:
            assert events.ndim == 2

    def test_generate_data_reproducible_with_seeds(self):
        """Should be reproducible with same seeds."""
        seeds = [100, 101, 102]
        events_list1 = generate_data(
            num_env=3, mu=0.1, alpha=0.3, beta=1.0, sigma=0.5,
            T=10.0, region=(0, 1, 0, 1), seeds=seeds, show_progress=False
        )
        events_list2 = generate_data(
            num_env=3, mu=0.1, alpha=0.3, beta=1.0, sigma=0.5,
            T=10.0, region=(0, 1, 0, 1), seeds=seeds, show_progress=False
        )

        for e1, e2 in zip(events_list1, events_list2):
            np.testing.assert_array_equal(e1, e2)


class TestPerturbation:
    """Tests for perturbation functions."""

    def test_perturb_environments_no_modification_without_flags(self):
        """Without flags, events should be unchanged (but copied)."""
        rng = np.random.default_rng(42)
        original = [np.random.rand(10, 5) for _ in range(3)]

        perturbed = perturb_environments(
            original,
            perturb_fraction=0.5,
            perturb_cov_shift=False,
            perturb_cov_remove=False,
            perturb_time_offset=False,
            rng=rng,
        )

        # Should be copied, not the same object
        for orig, pert in zip(original, perturbed):
            assert orig is not pert
            np.testing.assert_array_equal(orig, pert)

    def test_perturb_environments_covariate_shift(self):
        """Covariate shift should modify covariate columns."""
        rng = np.random.default_rng(42)
        original = [np.zeros((10, 5)) for _ in range(3)]

        perturbed = perturb_environments(
            original,
            perturb_fraction=1.0,
            perturb_cov_shift=True,
            shift_value=1.0,
            rng=rng,
        )

        # At least some environments should have non-zero covariates
        any_modified = any(
            not np.allclose(p[:, 3:], 0) for p in perturbed
        )
        assert any_modified

    def test_perturb_environments_time_offset(self):
        """Time offset should add to time column."""
        rng = np.random.default_rng(42)
        original = [np.zeros((10, 5)) for _ in range(3)]
        offset = 5.0

        perturbed = perturb_environments(
            original,
            perturb_fraction=1.0,
            perturb_time_offset=True,
            time_offset=offset,
            rng=rng,
        )

        # All perturbed environments should have time offset applied
        for p in perturbed:
            assert np.allclose(p[:, 0], offset) or np.allclose(p[:, 0], 0)

    def test_perturb_environments_invalid_fraction(self):
        """Should raise ValueError for invalid fraction."""
        with pytest.raises(ValueError, match="perturb_fraction must be in"):
            perturb_environments([], perturb_fraction=1.5)
        with pytest.raises(ValueError, match="perturb_fraction must be in"):
            perturb_environments([], perturb_fraction=-0.1)


class TestCausalEstimator:
    """Tests for the causal penalized estimator."""

    def test_causal_estimator_returns_correct_shape(self):
        """Should return arrays of correct shape."""
        rng = np.random.default_rng(42)
        n_samples, n_features, n_env = 50, 3, 5

        X_envs = [rng.standard_normal((n_samples, n_features)) for _ in range(n_env)]
        beta_true = np.array([1.0, -0.5, 0.3])
        Y_envs = [X @ beta_true + rng.standard_normal(n_samples) * 0.1 for X in X_envs]

        beta, beta_envs, _ = causal_penalized_estimator_iterative(
            X_envs, Y_envs, lambda_reg=1.0, max_iter=10
        )

        assert beta.shape == (n_features,)
        assert len(beta_envs) == n_env
        for b in beta_envs:
            assert b.shape == (n_features,)

    def test_causal_estimator_recovers_true_params(self):
        """Should approximately recover true parameters."""
        rng = np.random.default_rng(42)
        n_samples, n_features, n_env = 100, 3, 10

        X_envs = [rng.standard_normal((n_samples, n_features)) for _ in range(n_env)]
        beta_true = np.array([1.0, -0.5, 0.3])
        Y_envs = [X @ beta_true + rng.standard_normal(n_samples) * 0.1 for X in X_envs]

        beta, _, _ = causal_penalized_estimator_iterative(
            X_envs, Y_envs, lambda_reg=1.0, max_iter=100
        )

        # Should be close to true parameters
        np.testing.assert_allclose(beta, beta_true, rtol=0.2)

    def test_causal_estimator_tracks_history(self):
        """Should track history when requested."""
        rng = np.random.default_rng(42)
        n_samples, n_features, n_env = 20, 2, 3

        X_envs = [rng.standard_normal((n_samples, n_features)) for _ in range(n_env)]
        Y_envs = [rng.standard_normal(n_samples) for _ in range(n_env)]

        _, _, history = causal_penalized_estimator_iterative(
            X_envs, Y_envs, lambda_reg=1.0, max_iter=5, track_history=True
        )

        assert history is not None
        assert len(history) >= 2  # At least initial and one iteration


class TestIntegration:
    """Integration tests for the full pipeline."""

    def test_full_pipeline_runs(self):
        """Full pipeline from simulation to estimation should run without errors."""
        # Generate data
        events_list = generate_data(
            num_env=3,
            mu=0.01,
            alpha=0.3,
            beta=1.0,
            sigma=0.5,
            T=50.0,
            region=(0, 5, 0, 5),
            num_cov=2,
            max_events=100,
            show_progress=False,
        )

        # Apply perturbations
        perturbed = perturb_environments(
            events_list,
            perturb_fraction=0.3,
            perturb_cov_shift=True,
            shift_value=0.2,
        )

        # Estimate parameters
        initial_guess = np.array([0.01, 0.3, 1.0, 0.5, 0.0, 0.0])
        T = 50.0
        area = 25.0

        theta_list, theta_global = estimate_non_penalized(
            perturbed, T, area, initial_guess
        )

        assert theta_list.shape[0] == 3
        assert theta_global.shape[0] == 6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
