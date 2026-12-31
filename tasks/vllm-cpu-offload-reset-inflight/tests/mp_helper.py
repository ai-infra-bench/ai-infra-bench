#!/usr/bin/env python3
"""Pure-stdlib multiprocessing completion helper for unprivileged lifecycle checks."""

from __future__ import annotations

import time
from typing import Any


def completion_worker(commands: Any, completions: Any) -> None:
    """Echo completion tokens after a brief delay to simulate worker DMA completion."""
    while True:
        command = commands.get()
        if command is None:
            return
        time.sleep(float(command.get("delay", 0.05)))
        completions.put(command["name"])
