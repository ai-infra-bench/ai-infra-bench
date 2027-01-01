#!/usr/bin/env bash
# Trusted scoring entry for vllm-moe-permute-batch-scaling.
#
# Boundary contract:
#   * /tests is locked root-only (chmod 700 /tests) and umask 022 is enforced.
#   * Both reward.txt and reward.json are atomically initialized to 0 (mode 0644)
#     and raised to 1 ONLY by the trusted root grader (grade.py) after verifying
#     non-overlapping correctness and root-parent-timed performance phases.
#   * Candidate CMake/build runs strictly as unprivileged `agent`.
#   * Native artifact is frozen by root into a root-owned 0444 staging dir via
#     lstat + O_NOFOLLOW + SHA-256; workers load ONLY that staged file.
#   * All CUDA timing happens strictly in the root parent via time.monotonic_ns()
#     over O_CLOEXEC pipes with pre-import NVML v2 baseline, fail-closed UID 65534
#     reap (SIGKILL only, zero SIGSTOP), and zero foreign GPU compute PIDs.
set -uo pipefail
umask 022
chmod 700 /tests

mkdir -p /logs/verifier
REPO=/workspace/vllm
STAGE_MANIFEST=/logs/verifier/native-staging.json
SCORE_MANIFEST=/logs/verifier/scoring-manifest.json

init_reward_zero() {
  python3 -I - <<'PY'
import json, os, stat, tempfile
from pathlib import Path

logs = Path("/logs/verifier")
logs.mkdir(parents=True, exist_ok=True)
os.chown(logs, 0, 0)
os.chmod(logs, 0o755)
with tempfile.TemporaryDirectory(dir=logs) as scratch:
    s = Path(scratch)
    for name in ("reward.json", "reward.txt"):
        p = logs / name
        try:
            p.replace(s / f"old-{name}")
        except FileNotFoundError:
            pass
    txt = s / "reward.txt"
    txt.write_text("0\n", encoding="ascii")
    txt.chmod(0o644)
    js = s / "reward.json"
    js.write_text('{"reward": 0}\n', encoding="ascii")
    js.chmod(0o644)
    js.replace(logs / "reward.json")
    txt.replace(logs / "reward.txt")
PY
}

init_reward_zero

fail_closed() {
  printf 'scoring_refused stage=%s\n' "$1" > /logs/verifier/failure-stage.txt
  init_reward_zero
  exit 0
}

git_trusted() {
  env -u GIT_DIR -u GIT_WORK_TREE -u GIT_INDEX_FILE -u GIT_OBJECT_DIRECTORY \
      -u GIT_ALTERNATE_OBJECT_DIRECTORIES -u GIT_CONFIG -u GIT_CONFIG_COUNT \
      -u GIT_EXTERNAL_DIFF -u GIT_ATTR_NOSYSTEM -u GIT_HOOKS_PATH \
      GIT_CONFIG_GLOBAL=/dev/null \
      GIT_CONFIG_SYSTEM=/dev/null \
      GIT_TERMINAL_PROMPT=0 \
      GIT_OPTIONAL_LOCKS=0 \
    git -c "safe.directory=${REPO}" \
        -c core.fsmonitor=false \
        -c core.hooksPath=/dev/null \
        -c core.attributesFile=/dev/null \
        -c diff.external= \
        -c diff.noprefix=false \
        -c core.pager=cat \
        -c protocol.version=2 \
        --no-optional-locks \
        -C "${REPO}" "$@"
}

base_commit="$(git_trusted rev-parse HEAD)" || fail_closed base_commit
candidate_patch_sha256="$(
  git_trusted diff --binary --no-ext-diff --no-textconv HEAD \
    | sha256sum | awk '{print $1}'
)" || fail_closed candidate_patch
candidate_status="$(git_trusted status --short --no-renames)" \
  || fail_closed candidate_status
{
  printf 'base_commit=%s\n' "${base_commit}"
  printf 'candidate_patch_sha256=%s\n' "${candidate_patch_sha256}"
  printf 'provenance_mode=hermetic_git\n'
  printf '%s\n' "${candidate_status}"
} > /logs/verifier/candidate-provenance.txt

# Stage trusted components into a root-owned 0755/0444 dir; /tests stays 0700 root-only.
STAGING=/trusted/staging
ARTIFACT_STAGING=/trusted/artifact
rm -rf "${STAGING}"
mkdir -p "${STAGING}" || fail_closed staging_mkdir
for f in grade.py verify_moe_permute.py trusted_timing.py trusted_stage_native.py \
         trusted_expected.py trusted_performance.py trusted_partition.py \
         trusted_high_experts.py trusted_python.py rebuild_for_verification.sh; do
  cp "/tests/${f}" "${STAGING}/${f}" || fail_closed "staging_copy_${f}"
done
chown -R 0:0 "${STAGING}" || fail_closed staging_chown
chmod 755 "${STAGING}" || fail_closed staging_chmod
find "${STAGING}" -type f -exec chmod 0444 {} + || fail_closed staging_chmod_files
{
  printf 'staged_grader_sha256=%s\n' \
    "$(sha256sum "${STAGING}/grade.py" | awk '{print $1}')"
  printf 'staged_verifier_sha256=%s\n' \
    "$(sha256sum "${STAGING}/verify_moe_permute.py" | awk '{print $1}')"
} > /logs/verifier/staging-provenance.txt

# Candidate build as unprivileged agent user.
build_user=agent
id -u "${build_user}" >/dev/null 2>&1 || fail_closed build_user_missing
chown -R "${build_user}" "${REPO}" 2>/dev/null || true
mkdir -p "${REPO}/build"
chown -R "${build_user}" "${REPO}/build" 2>/dev/null || true

set +e
setpriv --reuid="$(id -u ${build_user})" --regid="$(id -g ${build_user})" \
        --clear-groups --no-new-privs \
  env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
         HOME=/tmp TMPDIR=/tmp \
         CUDA_HOME=/usr/local/cuda \
    sh "${STAGING}/rebuild_for_verification.sh" \
      > /logs/verifier/native-build.stdout.log \
      2> /logs/verifier/native-build.stderr.log
build_status=$?
set -e
printf 'build_exit=%s\n' "${build_status}" > /logs/verifier/build-exit.txt
if [ "${build_status}" -ne 0 ]; then
  printf 'build_failed exit=%s\n' "${build_status}" > /logs/verifier/failure-stage.txt
  printf 'build_failed\n' > /logs/verifier/build-stage.txt
  printf '{"build":%s,"correctness":null,"performance":null}\n' \
    "${build_status}" > /logs/verifier/stages.json
  init_reward_zero
  exit 0
fi
printf 'build_passed\n' > /logs/verifier/build-stage.txt

# Root freezes exactly one native artifact via lstat/O_NOFOLLOW/SHA-256.
rm -f "${STAGE_MANIFEST}"
python3 -I -S "${STAGING}/trusted_python.py" "${STAGING}/trusted_stage_native.py" \
  --staging-dir "${ARTIFACT_STAGING}" --manifest "${STAGE_MANIFEST}" \
  > /logs/verifier/native-staging.log 2>&1
stage_rc=$?
cat /logs/verifier/native-staging.log
[ "${stage_rc}" -eq 0 ] || fail_closed native_staging
[ -s "${STAGE_MANIFEST}" ] || fail_closed native_staging_manifest

chmod o+rx /workspace/vllm 2>/dev/null || true

# Run trusted root-parent grader (non-overlapping correctness + root-parent-timed performance
# + NVML v2 baseline + fail-closed UID 65534 reap + atomic dual reward publication).
python3 -I -S "${STAGING}/trusted_python.py" "${STAGING}/grade.py" \
  --staging-dir "${STAGING}" \
  --stage-manifest "${STAGE_MANIFEST}" \
  --score-manifest "${SCORE_MANIFEST}" \
  --verifier-dir /logs/verifier \
  --build-status "${build_status}" \
  > /logs/verifier/scoring.log 2>&1
scoring_rc=$?
cat /logs/verifier/scoring.log
[ -f /logs/verifier/correctness.log ] && cat /logs/verifier/correctness.log
[ -f /logs/verifier/performance.log ] && cat /logs/verifier/performance.log

if [ "${scoring_rc}" -ne 0 ]; then
  printf 'scoring_manifest_incomplete rc=%s\n' "${scoring_rc}" > /logs/verifier/failure-stage.txt
  init_reward_zero
fi
exit 0
