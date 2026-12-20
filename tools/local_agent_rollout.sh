#!/usr/bin/env bash
# Run one real-agent rollout of a task through Harbor, reusing a locally built image.
#
# Usage:
#   tools/local_agent_rollout.sh <task> <image> [model] [agent-timeout-multiplier] [agent]
#   SETUP_MULT (env, default 1.0): multiplier for the agent SETUP timeout, kept at 1.0 so
#   a slow first-time CLI install (e.g. grok as a non-root agent user) is not capped by the
#   agent-execution multiplier.
#   HARBOR_BIN (env, optional): explicit Harbor executable (e.g. harbor or /path/to/harbor);
#   defaults to `uvx --from harbor==$HARBOR_VERSION harbor`.
#   ROLLOUT_HARBOR_ARGS (env): extra `harbor run` arguments, word-split (no secrets: they are
#   logged), e.g. "--ak config=/path/codex-config.toml" for a custom codex model provider.
#   e.g. tools/local_agent_rollout.sh pi-background-processes ai-infra-bench/pi-background-processes:local \
#            claude-opus-5 0.05 claude-code
#
# Credentials are read from $ROLLOUT_ENV (default ~/.ai-infra-bench/rollout.env), a
# KEY=VALUE file that is sourced and never printed. Secret values from $ROLLOUT_ENV and
# matching environment variables (*_API_KEY, *_TOKEN, *_SECRET, *_PASSWORD) are redacted
# BEFORE output is written to the saved .harbor.log file or terminal.
set -euo pipefail

TASK=${1:?task name}
IMAGE=${2:?image tag}
MODEL=${3:-claude-opus-5}   # "default" leaves the model choice to the agent CLI
MODEL_ARGS=(); [ "$MODEL" != default ] && MODEL_ARGS=(--model "$MODEL")
MULT=${4:-0.05}
AGENT=${5:-claude-code}
ROLLOUT_ENV=${ROLLOUT_ENV:-$HOME/.ai-infra-bench/rollout.env}
SCRATCH=${AI_INFRA_SCRATCH:-$HOME/ai-infra-scratch}   # colima shares only $HOME
HARBOR_VERSION=${HARBOR_VERSION:-0.22.0}
REPO=$(cd "$(dirname "$0")/.." && pwd)

# shellcheck source=/dev/null
if [ -f "$ROLLOUT_ENV" ]; then set -a; . "$ROLLOUT_ENV"; set +a; fi

has_provider_credential() {
  python3 - "$ROLLOUT_ENV" <<'PY'
import os, re, sys
secret_re = re.compile(r"(?:^|_)(?:API_KEY|AUTH_TOKEN|OAUTH_TOKEN|ACCESS_TOKEN|TOKEN|SECRET)$", re.I)
for name, val in os.environ.items():
    if val and secret_re.search(name):
        raise SystemExit(0)
raise SystemExit(1)
PY
}

case "$AGENT" in
  *grok_build_oauth*)
    # Custom agent (tools/harbor_agents/grok_build_oauth.py): reuses the host's grok login.
    [ -f "${GROK_AUTH_JSON:-$HOME/.grok/auth.json}" ] || { echo "no grok session: run 'grok login' first" >&2; exit 2; } ;;
  *)
    if ! has_provider_credential; then
      echo "no provider credential found in $ROLLOUT_ENV or environment" >&2; exit 2
    fi ;;
esac

# Model API host: used for the direct-egress allowlist and for the proxy reachability probe.
case "$AGENT" in
  claude-code) API_HOST=api.anthropic.com; BASE_URL=${ANTHROPIC_BASE_URL:-} ;;
  codex)       API_HOST=api.openai.com;    BASE_URL=${OPENAI_BASE_URL:-} ;;
  grok-build|*grok_build_oauth*) API_HOST=api.x.ai; BASE_URL=${XAI_BASE_URL:-} ;;
  *)           API_HOST=${ROLLOUT_API_HOST:?set ROLLOUT_API_HOST for agent $AGENT}; BASE_URL= ;;
esac
if [ -n "$BASE_URL" ]; then
  API_HOST=$(printf '%s' "$BASE_URL" | sed -E 's#^[a-z]+://##; s#[/:].*$##')
fi

# Host checks (docker VM clock, platform notes): an unreliable VM clock makes timing cases of
# the verifier fail at random, which would be read as the agent's failure.
if [ "${ROLLOUT_SKIP_PREFLIGHT:-0}" != 1 ]; then
  bash "$REPO/tools/local_preflight.sh" "$IMAGE" || { rc=$?; [ "$rc" = 3 ] && exit 3; }
fi

# Proxy decision (see header).
PROXY_ARGS=()
USE_PROXY=${ROLLOUT_USE_PROXY:-auto}
HOST_PROXY=${HTTPS_PROXY:-${https_proxy:-${HTTP_PROXY:-${http_proxy:-}}}}
if [ "$USE_PROXY" = auto ]; then
  if [ -n "$HOST_PROXY" ]; then USE_PROXY=1; else USE_PROXY=0; echo "network: no host proxy configured, using direct egress"; fi
fi
if [ "$USE_PROXY" = public ]; then
  # A host with unrestricted direct egress (e.g. a Linux dev box): agent phase public
  # without any proxy, verifier phase no-network. Needed for agents whose installer fetches
  # from hosts the direct-mode allowlist does not name.
  echo "network: no proxy; agent phase public, verifier phase no-network"
  HOST_ARGS=()
elif [ "$USE_PROXY" = 1 ]; then
  [ -n "$HOST_PROXY" ] || { echo "proxy requested but no HTTPS_PROXY/HTTP_PROXY on host" >&2; exit 2; }
  CT_PROXY=$(printf '%s' "$HOST_PROXY" | sed -E 's#127\.0\.0\.1|localhost#host.docker.internal#')
  PROXY_IP=$(docker run --rm "$IMAGE" sh -c 'getent hosts host.docker.internal | cut -d" " -f1')
  [ -n "$PROXY_IP" ] || { echo "cannot resolve host.docker.internal inside the image" >&2; exit 2; }
  docker run --rm -e "HTTPS_PROXY=$CT_PROXY" "$IMAGE" sh -c "curl -sS -m 15 -o /dev/null https://$API_HOST/" \
    || { echo "proxy $CT_PROXY cannot reach $API_HOST from a container" >&2; exit 2; }
  CT_NO_PROXY="localhost,127.0.0.1,::1,host.docker.internal,$PROXY_IP${NO_PROXY:+,$NO_PROXY}"
  echo "network: forwarding proxy $CT_PROXY (host $PROXY_IP) into the agent; agent phase public, verifier phase no-network"
  PROXY_ARGS=(--ae "HTTPS_PROXY=$CT_PROXY" --ae "HTTP_PROXY=$CT_PROXY" --ae "https_proxy=$CT_PROXY" --ae "http_proxy=$CT_PROXY" \
              --ae "NO_PROXY=$CT_NO_PROXY" --ae "no_proxy=$CT_NO_PROXY")
  HOST_ARGS=()
else
  HOST_ARGS=(--allow-agent-host "$API_HOST")
  if [ -n "${ROLLOUT_EXTRA_ENV_HOSTS:-}" ]; then
    for h in $ROLLOUT_EXTRA_ENV_HOSTS; do
      HOST_ARGS+=(--allow-environment-host "$h")
    done
  elif [ "$AGENT" = claude-code ]; then
    HOST_ARGS+=(--allow-environment-host registry.npmjs.org --allow-environment-host downloads.claude.ai)
  fi
fi

# Task copy using the locally built image directly. Going through Dockerfile
# build makes BuildKit resolve the image for the host platform (arm64 here),
# which fails for amd64-only task images; [environment].docker_image lets
# Docker run the image under emulation while the egress sidecar stays host-native.
# One copy per run (the basename stays the task name): concurrent rollouts of the
# same task must not delete each other's copy while Harbor still reads it.
ROLL="$SCRATCH/rollout-task/$$/$TASK"
rm -rf "$ROLL"; mkdir -p "$(dirname "$ROLL")"
cp -R "$REPO/tasks/$TASK" "$ROLL"
printf 'FROM %s\n' "$IMAGE" > "$ROLL/environment/Dockerfile"
rm -rf "$ROLL/validation" "$ROLL/environment/lock" "$ROLL/environment/baseline_check.py" "$ROLL/environment/image-manifest.json"
python3 - "$ROLL/task.toml" "$IMAGE" <<'PY'
import re, sys
path, image = sys.argv[1], sys.argv[2]
text = open(path).read()
match = re.search(r'(?ms)^\[environment\]\n.*?(?=^\[|\Z)', text)
assert match, "missing [environment] in task.toml"
seg = match.group(0)
if re.search(r'(?m)^docker_image\s*=', seg):
    seg = re.sub(r'(?m)^docker_image\s*=.*$', f'docker_image = "{image}"', seg)
else:
    lines = seg.splitlines()
    lines.insert(1, f'docker_image = "{image}"')
    seg = '\n'.join(lines) + '\n\n'
open(path, 'w').write(text.replace(match.group(0), seg))
PY
if [ "$USE_PROXY" = 1 ] || [ "$USE_PROXY" = public ]; then
  python3 - "$ROLL/task.toml" <<'PY'
import re, sys
path = sys.argv[1]
text = open(path).read()

def set_mode(text, section, mode):
    match = re.search(rf'(?ms)^\[{section}\]\n.*?(?=^\[|\Z)', text)
    assert match, f"missing [{section}] in task.toml"
    seg = match.group(0)
    if re.search(r'(?m)^network_mode\s*=', seg):
        new = re.sub(r'(?m)^network_mode\s*=.*$', f'network_mode = "{mode}"', seg)
    else:
        new = seg.rstrip('\n') + f'\nnetwork_mode = "{mode}"\n\n'
    return text.replace(seg, new)

text = set_mode(text, 'environment', 'public')
text = set_mode(text, 'agent', 'public')
text = set_mode(text, 'verifier', 'no-network')
open(path, 'w').write(text)
PY
  echo "rollout task.toml network policy:"; grep -nE '^\[|network_mode' "$ROLL/task.toml"
fi

STAMP=$(date +%Y%m%d-%H%M%S)
JOBS="$SCRATCH/harbor-jobs/rollouts"
AGENT_TAG=$(printf '%s' "$AGENT" | sed -E 's#^.*[:.]##' | tr '/:' '__')
JOB="$TASK--$AGENT_TAG--$(printf '%s' "$MODEL" | tr '/:' '__')--x$MULT--$STAMP"
mkdir -p "$JOBS"
echo "job: $JOBS/$JOB"
AUTH_MODE=api-key; [ "$AGENT" = claude-code ] && [ "${CLAUDE_FORCE_OAUTH:-0}" != 0 ] && AUTH_MODE=subscription-oauth
echo "agent=$AGENT model=$MODEL auth=$AUTH_MODE api_host=$API_HOST agent_timeout_multiplier=$MULT"

if [ -n "${HARBOR_BIN:-}" ]; then
  read -r -a HARBOR_CMD <<< "$HARBOR_BIN"
else
  HARBOR_CMD=(uvx --from "harbor==$HARBOR_VERSION" harbor)
fi

redact_secrets() {
  python3 -u -c '
import os
import re
import sys

rollout_env_path = sys.argv[1]
secret_name_re = re.compile(
    r"(?:^|_)(?:API_KEY|AUTH_TOKEN|OAUTH_TOKEN|ACCESS_TOKEN|TOKEN|SECRET|PASSWORD|CREDENTIAL)$",
    re.I,
)
non_secret_re = re.compile(
    r"(?:^|_)(?:BASE_URL|URL|HOST|MODEL|PROXY|FORCE_OAUTH|ENV|PATH|DIR|BIN|VERSION|MULT|ARGS|TIMEOUT)$",
    re.I,
)

secrets = set()
for name, val in os.environ.items():
    if val and len(val) >= 4 and secret_name_re.search(name):
        secrets.add(val)

if rollout_env_path and os.path.isfile(rollout_env_path):
    with open(rollout_env_path, encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip(chr(34)).strip(chr(39))
            if len(v) >= 4 and (secret_name_re.search(k) or not non_secret_re.search(k)):
                secrets.add(v)

ordered_secrets = sorted(secrets, key=len, reverse=True)
inline_kv_re = re.compile(
    r"(\b[A-Z0-9_]*(?:API_KEY|AUTH_TOKEN|OAUTH_TOKEN|ACCESS_TOKEN|SECRET|PASSWORD)\s*=\s*)([^\s\x27\x22&;]+)",
)

for line in sys.stdin:
    for secret in ordered_secrets:
        if secret in line:
            line = line.replace(secret, "[REDACTED]")
    line = inline_kv_re.sub(r"\1[REDACTED]", line)
    sys.stdout.write(line)
    sys.stdout.flush()
' "$ROLLOUT_ENV"
}

# Redact all secret values BEFORE tee writes to disk so the saved .harbor.log never contains raw secrets.
PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" "${HARBOR_CMD[@]}" run \
  --path "$ROLL" --agent "$AGENT" ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} --env docker \
  --jobs-dir "$JOBS" --job-name "$JOB" --n-concurrent 1 \
  --cpus ignore --memory ignore \
  --agent-timeout-multiplier "$MULT" \
  --agent-setup-timeout-multiplier "${SETUP_MULT:-1.0}" \
  ${HOST_ARGS[@]+"${HOST_ARGS[@]}"} \
  ${PROXY_ARGS[@]+"${PROXY_ARGS[@]}"} \
  ${ROLLOUT_HARBOR_ARGS:-} \
  --yes 2>&1 | redact_secrets | tee "$JOBS/$JOB.harbor.log" || true

RESULT="$JOBS/$JOB/result.json"
if [ -f "$RESULT" ]; then
  python3 - "$RESULT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("stats:", json.dumps(d.get("stats", {}), indent=1)[:800])
PY
else
  echo "no result.json at $RESULT" >&2; exit 1
fi
