# app/logger.py

import logging        # Python's built-in logging module
import sys            # sys.stdout lets us print logs to terminal


def setup_logger(name: str) -> logging.Logger:
    """
    Creates and returns a logger with consistent formatting.
    Every module imports this and calls setup_logger(__name__)
    so logs show which file they came from.
    """

    # getLogger returns existing logger if already created
    # so calling setup_logger twice never duplicates handlers
    logger = logging.getLogger(name)

    # Only add handlers if none exist yet — prevents duplicate log lines
    if not logger.handlers:

        # Set minimum level — DEBUG shows everything
        # In production change to INFO to reduce noise
        logger.setLevel(logging.DEBUG)

        # ── Console handler — prints logs to terminal ──────────────────────
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.DEBUG)

        # Format: timestamp | level | module name | message
        # Example: 2024-01-15 10:23:45 | INFO | app.main | Question received
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        console_handler.setFormatter(formatter)

        # ── File handler — saves logs to a file ────────────────────────────
        # Useful for debugging production issues after the fact
        file_handler = logging.FileHandler("app.log", encoding="utf-8")
        file_handler.setLevel(logging.INFO)   # only INFO+ goes to file
        file_handler.setFormatter(formatter)

        # Attach both handlers to the logger
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

    return logger