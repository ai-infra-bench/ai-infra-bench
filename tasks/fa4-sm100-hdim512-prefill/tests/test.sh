#!/bin/bash
set -euo pipefail
umask 022
mkdir -p /logs/verifier
chown root:root /logs/verifier /tests /tests/*.py
chmod 0755 /logs/verifier /tests

publish_reward() {
    local staging
    staging=$(mktemp -d /logs/verifier/.reward.XXXXXXXX)
    printf '%s\n' "$1" > "$staging/reward.txt"
    printf '{"reward":%s}\n' "$1" > "$staging/reward.json"
    chmod 0644 "$staging"/reward.*
    # Harbor prefers JSON, so replace it last.
    mv -f "$staging/reward.txt" /logs/verifier/reward.txt
    mv -f "$staging/reward.json" /logs/verifier/reward.json
    rmdir "$staging"
}

rm -rf -- /logs/verifier/{reward.txt,reward.json,checks.log}
publish_reward 0
chmod 0400 /tests/check_forward.py
chmod 0444 /tests/worker.py /tests/inputs.py
scratch=$(mktemp -d /tmp/fa4-results.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
chown agent:agent "$scratch"
cd /
env -u PYTHONPATH python -IB /tests/check_forward.py "$scratch" | tee /logs/verifier/checks.log
publish_reward 1
