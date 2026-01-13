"""
Logging configuration for the causal-penalization package.

Provides a centralized logging setup that can be configured via environment
variables or programmatically.
"""

import logging
import os
from typing import Optional


def setup_logging(
    level: Optional[int] = None,
    format_string: Optional[str] = None,
    logger_name: str = "causal_penalization"
) -> logging.Logger:
    """
    Configure and return a logger for the causal-penalization package.

    Parameters:
        level: Logging level (e.g., logging.INFO, logging.DEBUG).
               Defaults to INFO, or reads from CAUSAL_PEN_LOG_LEVEL env var.
        format_string: Custom format string for log messages.
        logger_name: Name of the logger to configure.

    Returns:
        Configured logger instance.
    """
    # Get level from environment variable if not specified
    if level is None:
        env_level = os.environ.get("CAUSAL_PEN_LOG_LEVEL", "INFO").upper()
        level = getattr(logging, env_level, logging.INFO)

    # Default format string
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # Create logger
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)

    # Avoid adding duplicate handlers
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        formatter = logging.Formatter(format_string)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def get_logger(name: str = "causal_penalization") -> logging.Logger:
    """
    Get a logger instance for the given name.

    If the logger hasn't been configured yet, it will be set up with defaults.

    Parameters:
        name: Name of the logger (typically module name).

    Returns:
        Logger instance.
    """
    logger = logging.getLogger(name)

    # Set up with defaults if no handlers configured
    if not logger.handlers and not logger.parent.handlers:
        setup_logging(logger_name=name)

    return logger
