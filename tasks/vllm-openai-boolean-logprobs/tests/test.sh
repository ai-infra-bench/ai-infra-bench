#!/usr/bin/env bash
set -uo pipefail
umask 077
install -d -m 0755 /logs/verifier
chown root:root /logs/verifier
# Harbor reads the bind-mounted rewards as the host runner user after grading.
# Allow traversal, while keeping writes restricted to root.
chmod 0755 /logs/verifier
rm -f /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/junit.xml

# Candidate code runs as agent, while grading and published outputs stay root-owned.
stage=$(mktemp -d /tmp/logprobs-pytest.XXXXXX) || exit 1
chown agent:agent "$stage"
trap 'rm -rf "$stage"' EXIT
pytest_rc=1
junit_rc=1
cd /workspace/vllm || exit 1
if sudo -n -u agent -- /tests/run_candidate_pytest.sh "$stage"; then
  pytest_rc=0
fi
if [ -f "$stage/junit.xml" ] && [ ! -L "$stage/junit.xml" ]; then
  cp -- "$stage/junit.xml" /logs/verifier/junit.xml
  chmod 0644 /logs/verifier/junit.xml
  if python -I /tests/check_junit.py /logs/verifier/junit.xml; then
    junit_rc=0
  fi
fi

reward=0
if [ "$pytest_rc" -eq 0 ] && [ "$junit_rc" -eq 0 ]; then reward=1; fi
for name in reward.txt reward.json; do
  tmp=$(mktemp "/logs/verifier/.${name}.XXXXXX") || exit 1
  if [ "$name" = reward.txt ]; then
    printf '%s\n' "$reward" > "$tmp"
  else
    printf '{"reward":%s,"pytest_rc":%s,"junit_rc":%s}\n' \
      "$reward" "$pytest_rc" "$junit_rc" > "$tmp"
  fi
  chmod 0644 "$tmp"
  mv -f -- "$tmp" "/logs/verifier/$name"
done
exit 0
