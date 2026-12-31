#!/usr/bin/env python3
"""Declared performance measurement protocol constants.

All CUDA latency measurements are timed strictly in the trusted root parent
(`grade.py`) using `time.monotonic_ns()` across non-overlapping phases over
O_CLOEXEC pipes. This module provides only the shared protocol metadata and
never performs in-process timing inside the candidate worker.
"""

from __future__ import annotations

WARMUP_ITERS = 20
TIMED_ITERS = 50
REPEATS = 9
SEED = 32892
STATISTIC = "median"
TIMING_AUTHORITY = "root_parent_monotonic_ns"


def protocol() -> dict:
    """The declared parent-owned timing protocol, for the manifest."""
    return {
        "warmup_iters": WARMUP_ITERS,
        "timed_iters": TIMED_ITERS,
        "repeats": REPEATS,
        "seed": SEED,
        "statistic": STATISTIC,
        "timing_authority": TIMING_AUTHORITY,
    }
