"""
Logging utilities for the Writing AI Assistant.
Provides structured logging with performance metrics tracking.
"""

import logging
import sys
import time
from functools import wraps
from typing import Callable, Any
from contextlib import contextmanager

from .config import settings


def setup_logger(name: str = "grammar_api") -> logging.Logger:
    """
    Create and configure a logger instance.

    Args:
        name: Logger name, typically the module name

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)

    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO))

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)

    # Formatter
    formatter = logging.Formatter(
        settings.LOG_FORMAT,
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(formatter)

    logger.addHandler(console_handler)

    return logger


# Module-level logger
logger = setup_logger()


class PerformanceMetrics:
    """
    Track performance metrics for monitoring and debugging.
    Thread-safe metrics collection for request processing.
    """

    def __init__(self):
        self._start_time: float = 0.0
        self._checkpoints: dict[str, float] = {}

    def start(self) -> None:
        """Start timing."""
        self._start_time = time.perf_counter()
        self._checkpoints.clear()

    def checkpoint(self, name: str) -> float:
        """
        Record a checkpoint and return elapsed time from start.

        Args:
            name: Checkpoint identifier

        Returns:
            Elapsed time in milliseconds
        """
        elapsed = (time.perf_counter() - self._start_time) * 1000
        self._checkpoints[name] = elapsed
        return elapsed

    def elapsed_ms(self) -> int:
        """Get total elapsed time in milliseconds."""
        return int((time.perf_counter() - self._start_time) * 1000)

    def get_checkpoints(self) -> dict[str, float]:
        """Get all recorded checkpoints."""
        return self._checkpoints.copy()

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of all metrics."""
        return {
            "total_ms": self.elapsed_ms(),
            "checkpoints": self._checkpoints.copy()
        }


@contextmanager
def log_performance(operation: str):
    """
    Context manager for logging operation performance.

    Args:
        operation: Name of the operation being timed

    Usage:
        with log_performance("grammar_check"):
            # do work
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(f"{operation} completed in {elapsed_ms:.2f}ms")


def log_function_time(func: Callable) -> Callable:
    """
    Decorator to log function execution time.

    Args:
        func: Function to wrap

    Returns:
        Wrapped function with timing logs
    """
    @wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.debug(f"{func.__name__} executed in {elapsed_ms:.2f}ms")
            return result
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.error(f"{func.__name__} failed after {elapsed_ms:.2f}ms: {e}")
            raise
    return wrapper


async def log_async_function_time(func: Callable) -> Callable:
    """
    Decorator to log async function execution time.

    Args:
        func: Async function to wrap

    Returns:
        Wrapped async function with timing logs
    """
    @wraps(func)
    async def wrapper(*args, **kwargs) -> Any:
        start = time.perf_counter()
        try:
            result = await func(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.debug(f"{func.__name__} executed in {elapsed_ms:.2f}ms")
            return result
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.error(f"{func.__name__} failed after {elapsed_ms:.2f}ms: {e}")
            raise
    return wrapper


def log_request(endpoint: str, text_length: int, issue_count: int, processing_ms: int) -> None:
    """
    Log API request details.

    Args:
        endpoint: API endpoint path
        text_length: Length of input text
        issue_count: Number of issues found
        processing_ms: Processing time in milliseconds
    """
    logger.info(
        f"Request: endpoint={endpoint}, "
        f"text_length={text_length}, "
        f"issues={issue_count}, "
        f"processing_ms={processing_ms}"
    )


def log_nlp_pipeline(
    spacy_ms: float,
    langtool_ms: float,
    custom_rules_ms: float,
    propn_rules_ms: float,
    merge_ms: float,
    total_issues: int
) -> None:
    """
    Log NLP pipeline performance breakdown.

    Args:
        spacy_ms: Time spent in spaCy processing
        langtool_ms: Time spent in LanguageTool
        custom_rules_ms: Time spent in custom rules
        propn_rules_ms: Time spent in proper noun detection rules
        merge_ms: Time spent merging issues
        total_issues: Total issues found
    """
    logger.debug(
        f"NLP Pipeline: spacy={spacy_ms:.1f}ms, "
        f"langtool={langtool_ms:.1f}ms, "
        f"custom_rules={custom_rules_ms:.1f}ms, "
        f"propn_rules={propn_rules_ms:.1f}ms, "
        f"merge={merge_ms:.1f}ms, "
        f"total_issues={total_issues}"
    )


def log_error(error: Exception, context: str = "") -> None:
    """
    Log an error with context.

    Args:
        error: Exception that occurred
        context: Additional context about where the error occurred
    """
    if context:
        logger.error(f"Error in {context}: {type(error).__name__}: {error}")
    else:
        logger.error(f"Error: {type(error).__name__}: {error}")


def log_startup(engines_loaded: list[str]) -> None:
    """
    Log application startup information.

    Args:
        engines_loaded: List of NLP engines that were loaded
    """
    logger.info(
        f"Application started: "
        f"version={settings.API_VERSION}, "
        f"engines={', '.join(engines_loaded)}"
    )


def log_shutdown() -> None:
    """Log application shutdown."""
    logger.info("Application shutting down")
