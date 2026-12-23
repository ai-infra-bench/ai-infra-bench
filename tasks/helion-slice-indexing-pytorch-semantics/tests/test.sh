#!/bin/sh
set -eu
chmod 700 /tests
cd /
exec /usr/bin/env -i HOME=/root PATH=/usr/local/bin:/usr/bin:/bin \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /usr/local/bin/python -I -B -u /tests/grade.py
