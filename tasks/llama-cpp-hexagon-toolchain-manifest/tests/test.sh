#!/bin/sh
set -u

LOG=/logs/verifier
mkdir -p "$LOG"
chown root:root "$LOG"
chmod 755 "$LOG"
rm -f "$LOG/reward.txt" "$LOG/reward.json"
printf '0\n' > "$LOG/reward.txt"
printf '{"reward":0}\n' > "$LOG/reward.json"
chmod 644 "$LOG/reward.txt" "$LOG/reward.json"

agent_uid=$(id -u agent)
agent_pids=$(ps -eo uid=,pid= | awk -v uid="$agent_uid" '$1 == uid {print $2}')
if [ -n "$agent_pids" ]; then
  # The task image has no agent-owned keepalive; clear any process left by a submission.
  kill -KILL $agent_pids 2>/dev/null || true
fi
chmod 700 /tests

reward=0
if runuser -u agent -- python3 -c 'import sys; exec(sys.stdin.read())' < /tests/test_verify.py > "$LOG/test.log" 2>&1; then
  reward=1
fi
cat "$LOG/test.log" 2>/dev/null || true

tmp_txt=$(mktemp "$LOG/.reward.txt.XXXXXX")
tmp_json=$(mktemp "$LOG/.reward.json.XXXXXX")
printf '%s\n' "$reward" > "$tmp_txt"
printf '{"reward":%s}\n' "$reward" > "$tmp_json"
chmod 644 "$tmp_txt" "$tmp_json"
mv -f "$tmp_txt" "$LOG/reward.txt"
mv -f "$tmp_json" "$LOG/reward.json"
exit 0
