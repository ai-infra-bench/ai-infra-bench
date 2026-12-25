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

python3 -I -c 'import pwd, sys; sys.path.insert(0, "/tests"); from verifier_lib import terminate_agent_processes; terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=100)'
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
