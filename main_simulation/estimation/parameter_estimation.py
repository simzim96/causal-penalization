"""
Parameter estimation for Hawkes processes.

This module re-exports functions from the core module for backward compatibility.
The actual implementation is in core/estimation.py.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.likelihood import get_parameter_bounds
from core.estimation import estimate_non_penalized, estimate_penalized

# Alias for backward compatibility
get_bounds = get_parameter_bounds

__all__ = ["get_bounds", "get_parameter_bounds", "estimate_non_penalized", "estimate_penalized"]
