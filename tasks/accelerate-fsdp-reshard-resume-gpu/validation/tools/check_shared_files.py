#!/usr/bin/env python3
"""Check that this GPU task shares its verifier, solution and controls with the CPU sibling.

Both tasks grade the same fix with the same harness. Only the device and API settings
(tests/fsdp_settings.json), the instruction, the environment, the task metadata and this
directory differ.
Usage: python3 check_shared_files.py   (exit 1 when a shared file has drifted)
"""

import sys
from pathlib import Path

GPU = Path(__file__).resolve().parents[2]
CPU = GPU.parent / "accelerate-fsdp-reshard-resume"
SHARED = [
    "tests/test.sh",
    "tests/test_fsdp_reshard_resume.py",
    "tests/fsdp_resume_harness.py",
    "tests/fsdp_model.py",
    "tests/verifier_lib.py",
    "tests/check_junit.py",
    "solution/solve.sh",
    "solution/oracle.patch",
    "validation/ci-cases.json",
]
SHARED += sorted(str(p.relative_to(CPU)) for p in (CPU / "validation/patches").glob("*.patch"))
ALLOWED_DIFFERENT = {"tests/fsdp_settings.json"}

drift = [rel for rel in SHARED if (GPU / rel).read_bytes() != (CPU / rel).read_bytes()]
extra = sorted(
    str(p.relative_to(GPU))
    for sub in ("tests", "solution", "validation/patches")
    for p in (GPU / sub).iterdir()
    if p.is_file() and str(p.relative_to(GPU)) not in SHARED and str(p.relative_to(GPU)) not in ALLOWED_DIFFERENT
)
for rel in drift:
    print(f"DRIFT {rel}")
for rel in extra:
    print(f"EXTRA {rel}")
print(f"checked {len(SHARED)} shared files")
sys.exit(1 if drift or extra else 0)
