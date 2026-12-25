#!/usr/bin/env python3
"""Run the verifier's current lookup and insert workloads for calibration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests'))
from benchmark_prefix import main

if __name__ == '__main__':
    main()
