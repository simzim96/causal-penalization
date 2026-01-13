"""
Linear causal penalized regression estimator.

This module provides the causal penalized regression estimator based on
Buhlmann's invariance principle for linear models.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.estimation import causal_penalized_estimator_iterative

# Re-export for backward compatibility
__all__ = ["causal_penalized_estimator_iterative"]
