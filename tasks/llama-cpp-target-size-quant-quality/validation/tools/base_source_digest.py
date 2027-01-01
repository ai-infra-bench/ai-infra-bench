#!/usr/bin/env python3
"""Print `base_source_sha256` for tests/cases.json: the fingerprint of the unchanged workspace source.

The verifier takes the same snapshot of the candidate source (tests/grade.py: snapshot and
tree_digest); a candidate whose snapshot matches this fingerprint is the pinned upstream
source and scores 0 without being built. Run as root in the task image:

  docker run --rm --network none -v "$PWD/tests:/grader:ro" -v "$PWD/validation/tools:/tools:ro" \
      quant-task:dev python3 -I /tools/base_source_digest.py /grader
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import grade  # noqa: E402

grade.WORK = Path(tempfile.mkdtemp(prefix="quant-digest-", dir="/var/tmp"))
print(grade.tree_digest(grade.snapshot({})))
