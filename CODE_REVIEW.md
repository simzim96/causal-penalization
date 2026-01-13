# Code Review: Bad Coding Practices

This document identifies coding weaknesses and bad practices found in the `causal-penalization` codebase.

---

## 1. Code Duplication (DRY Violations)

### Critical Duplications

| Function | Duplicated In | Notes |
|----------|---------------|-------|
| `spatial_kernel()` | `estimator/hawkes/hawk_estimator.py:6`, `main_simulation/estimation/likelihood.py:3` | Identical implementations |
| `neg_log_likelihood()` | `estimator/hawkes/hawk_estimator.py:25`, `main_simulation/estimation/likelihood.py:10` | Nearly identical with minor differences |
| `estimate_non_penalized()` | `estimator/hawkes/hawk_estimator.py:89`, `main_simulation/estimation/parameter_estimation.py:14` | Similar logic, different signatures |
| `estimate_penalized()` | `estimator/hawkes/hawk_estimator.py:130`, `main_simulation/estimation/parameter_estimation.py:37` | Similar logic, different signatures |
| `simulate_marked_hawkes()` | `simulate/simulate_marked_temporal.py:3`, `main_simulation/simulation/data_generation.py:4` | Different implementations with incompatible signatures |
| `generate_data()` | `simulate/simulate_marked_temporal.py:84`, `main_simulation/simulation/data_generation.py:79` | Different signatures and behavior |

**Impact**: Changes need to be made in multiple places, increasing maintenance burden and risk of inconsistencies.

---

## 2. Poor Error Handling

### Bare `except` Clauses

**Location**: `main_simulation/simulation/data_perturbation.py:39-57`

```python
try:
    events_copy[:, 3:] += shift_value * np.random.randn()
except:
    print(f"Error: Id out of bound.")
```

**Problems**:
- Catches ALL exceptions including `KeyboardInterrupt`, `SystemExit`
- Error message is misleading ("Id out of bound" is incorrect terminology)
- Silently continues instead of properly handling the error
- No useful debugging information (no exception type or traceback)

---

## 3. Excessive Print Statements (No Logging Framework)

**Affected Files**:
- `estimator/estimator.py:61` - Prints every iteration
- `estimator/hawkes/hawk_estimator.py:121-127` - Prints for every environment
- `main_simulation/estimation/parameter_estimation.py:28-34` - Prints for every environment
- `main_simulation/simulation/data_generation.py:91` - Prints for every environment

**Problems**:
- No way to control verbosity
- Cannot redirect output to files
- No log levels (debug, info, warning, error)
- Makes the code unusable in production/batch scenarios

---

## 4. Global State Issues

### Module-Level Mutable State

**Location**: `estimator/hawkes/hawk_estimator.py:87`
```python
bounds = [(1e-6, None), (1e-6, 0.99), (1e-6, None), (1e-6, None), (None, None), (None, None)]
```

**Problems**:
- Global mutable state is an anti-pattern
- Hard to test functions that depend on global state
- Couples parameter count to global variable

### Global Random State Modification

**Location**: `simulate/simulate_marked_temporal.py:40`
```python
np.random.seed(seed)
```

**Problems**:
- Modifies global NumPy random state
- Can cause unexpected behavior in concurrent code
- Better to use `np.random.default_rng()` for isolated random state

---

## 5. Logic Bugs and Dead Code

### Redundant Stability Counter

**Location**: `estimator/estimator.py:79-82`
```python
if np.linalg.norm(beta_new - beta) < tol:
    stability_counter += 1
    if stability_counter >= 1:  # Always true after increment!
        ...
```

The `stability_counter >= 1` check is always true after incrementing, making it dead code.

### Unused Parameters

**Location**: `simulate/simulate_marked_temporal.py:84`
```python
def generate_data(num_env, mu, alpha, beta, sigma, gamma1, gamma2, T, region, seeds=None):
```

The parameters `gamma1` and `gamma2` are **never used** in the function body.

### Parameter Mutation Bug

**Location**: `main_simulation/simulation/data_perturbation.py:44-46`
```python
if perturb_cov_remove:
    if remove_indices is None:
        remove_indices = [0]  # Mutates default for subsequent environments!
```

The `remove_indices` assignment persists across loop iterations, potentially causing unexpected behavior.

---

## 6. Magic Numbers

Hardcoded numeric values without explanation:

| Location | Value | Issue |
|----------|-------|-------|
| `hawk_estimator.py:60,76` | `1e10` | Penalty value for invalid params |
| `hawk_estimator.py:87` | `0.99` | Alpha upper bound |
| `data_generation.py:4` | `max_events=9` | Extremely low default (likely should be 9000?) |
| `data_generation.py:69` | `0.1` | Covariate noise std |
| `simulate_marked_temporal.py:74-75` | `0.1` | Covariate noise std |
| `parameter_estimation.py:10` | `0.99` | Alpha upper bound |

---

## 7. Numerical Stability Issues

### Direct Matrix Inversion

**Location**: `estimator/estimator.py:53,67`
```python
beta_envs = [np.linalg.inv(X.T @ X) @ (X.T @ Y) for X, Y in zip(X_envs, Y_envs)]
...
beta_e = np.linalg.inv(A) @ b
```

**Problems**:
- `np.linalg.inv()` is numerically unstable for ill-conditioned matrices
- Should use `np.linalg.solve()` or `np.linalg.lstsq()` instead
- No handling of singular matrices

---

## 8. Missing Type Hints

The entire codebase lacks type annotations, making it harder to:
- Understand expected parameter types
- Use static analysis tools
- Maintain the code

**Example of what's missing**:
```python
# Current
def spatial_kernel(x_diff, y_diff, sigma):

# Should be
def spatial_kernel(x_diff: float, y_diff: float, sigma: float) -> float:
```

---

## 9. Unused Imports

| File | Unused Import |
|------|---------------|
| `estimator/estimator.py:2` | `matplotlib.pyplot` (imported but never used) |

---

## 10. No Test Coverage

**Location**: `test.py`
```python
# %%import numpy as np
```

The test file is essentially empty with a syntax error (no space after `#`). No unit tests exist for:
- Estimator convergence
- Likelihood calculations
- Data generation correctness
- Perturbation functions

---

## 11. Inconsistent API Design

### Different Function Signatures for Same Purpose

**`generate_data()` in two files:**

```python
# simulate/simulate_marked_temporal.py
def generate_data(num_env, mu, alpha, beta, sigma, gamma1, gamma2, T, region, seeds=None)

# main_simulation/simulation/data_generation.py
def generate_data(num_env, mu, alpha, beta, sigma, T, region, num_cov=2, true_gamma=None)
```

**Problems**:
- Confusing for users of the codebase
- Different capabilities (one supports arbitrary covariates, one doesn't)
- Import errors if wrong version is used

---

## 12. Potential Infinite Loop / Runaway Process

**Location**: `simulate/simulate_marked_temporal.py:60`
```python
while queue:  # No max_events limit!
    parent = queue.pop(0)
    N_offspring = np.random.poisson(alpha)
    ...
```

If `alpha >= 1`, this can lead to explosive branching with potentially infinite events. Compare to `main_simulation/simulation/data_generation.py:51` which has protection:

```python
while queue and len(events) < max_events:
```

---

## Summary of Priority Fixes

| Priority | Issue | Impact |
|----------|-------|--------|
| **High** | Code duplication | Maintenance nightmare |
| **High** | No tests | No safety net for changes |
| **High** | Bare except clauses | Hides real errors |
| **High** | Potential infinite loop | Can hang the process |
| **Medium** | Print instead of logging | Poor production readiness |
| **Medium** | Numerical instability | Incorrect results on edge cases |
| **Medium** | Magic numbers | Hard to understand/maintain |
| **Low** | Missing type hints | Reduced code clarity |
| **Low** | Unused imports | Code cleanliness |

---

*Review conducted on 2026-01-13*
