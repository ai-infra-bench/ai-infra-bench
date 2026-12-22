#!/bin/sh
set -eu
cd /workspace/llama.cpp
python3 /tests/test_verify.py
