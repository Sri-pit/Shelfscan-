"""
Logging utility with Unicode support for Windows
FIXED: No longer replaces sys.stdout (breaks PyQt5)
"""

import logging
import sys
from pathlib import Path


def setup_logger(name: str, log_file: str = "app.log", level=logging.INFO):
    """
    Setup logger with Unicode support for Windows terminals
    FIXED: Does NOT replace sys.stdout/stderr (was breaking PyQt5)

    Args:
        name: Logger name
        log_file: Log file path
        level: Logging level

    Returns:
        Configured logger instance
    """

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # ── File handler (UTF-8) ──
    try:
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        print(f"Warning: Could not create file handler: {e}")

    # ── Console handler ──
    # CRITICAL FIX: Never replace sys.stdout/sys.stderr.
    # Instead, use a StreamHandler that encodes safely per-record.
    try:
        console_handler = logging.StreamHandler(sys.__stdout__)  # use original stdout
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)

        # Safe emit: swallow unicode errors instead of crashing
        original_emit = console_handler.emit

        def safe_emit(record):
            try:
                original_emit(record)
            except Exception:
                pass  # Silently ignore Windows console encoding errors

        console_handler.emit = safe_emit
        logger.addHandler(console_handler)
    except Exception as e:
        print(f"Warning: Could not create console handler: {e}")

    return logger


def setup_simple_logger(name: str, log_file: str = "app.log", level=logging.INFO):
    """
    Alias for setup_logger — kept for backward compatibility.
    """
    return setup_logger(name, log_file, level)


__all__ = ['setup_logger', 'setup_simple_logger']