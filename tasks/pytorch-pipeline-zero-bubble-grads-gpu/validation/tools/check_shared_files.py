#!/usr/bin/env python3
"""Check that this GPU task shares its verifier, solution and controls with the CPU sibling.

Both tasks grade the same fix with the same harness; only the device settings
(tests/pp_settings.json), the environment and the task metadata differ.
Usage: python3 check_shared_files.py   (exit 1 when a shared file has drifted)
"""

import sys
from pathlib import Path

GPU = Path(__file__).resolve().parents[2]
CPU = GPU.parent / "pytorch-pipeline-zero-bubble-grads"
SHARED = [
    "tests/test.sh",
    "tests/test_pipeline_grads.py",
    "tests/pp_models.py",
    "tests/pp_reference.py",
    "tests/pp_worker.py",
    "tests/pp_stage_candidate.py",
    "tests/verifier_lib.py",
    "tests/check_junit.py",
    "solution/solve.sh",
    "solution/oracle.patch",
    "validation/ci-cases.json",
]
SHARED += sorted(str(p.relative_to(CPU)) for p in (CPU / "validation/patches").glob("*.patch"))

drift = [rel for rel in SHARED if (GPU / rel).read_bytes() != (CPU / rel).read_bytes()]
extra = sorted(
    str(p.relative_to(GPU)) for p in (GPU / "validation/patches").glob("*.patch") if not (CPU / p.relative_to(GPU)).exists()
)
for rel in drift:
    print(f"DRIFT {rel}")
for rel in extra:
    print(f"EXTRA {rel}")
print(f"checked {len(SHARED)} shared files")
sys.exit(1 if drift or extra else 0)
