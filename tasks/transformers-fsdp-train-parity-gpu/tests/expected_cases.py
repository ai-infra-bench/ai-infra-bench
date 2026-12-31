"""Prints how many test cases test_fsdp_trainer_parity.py must report for this verifier_config.json."""

import json
import os

BASE_SCENARIOS = 10
BASE_MIXED = 1

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "verifier_config.json")) as stream:
    config = json.load(stream)
print(BASE_SCENARIOS + len(config.get("extra_scenarios", {})) + BASE_MIXED + len(config.get("extra_mixed_scenarios", {})))
