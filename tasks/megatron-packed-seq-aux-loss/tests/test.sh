#!/usr/bin/env bash
set -euo pipefail
umask 022
chmod 700 /tests

verifier_dir=/logs/verifier
chown root:root /tests /tests/{check_results,fixtures,prepare_inputs,reference,reward,root_broker,test_packed_seq_aux_loss}.py
chmod 0700 /tests
chmod 0400 /tests/{check_results,fixtures,prepare_inputs,reference,reward,root_broker,test_packed_seq_aux_loss}.py
python -IB /tests/reward.py "$verifier_dir" initialize

reap_agent() {
    python -IB - <<'REAP'
import os, pwd, signal, time
uid = pwd.getpwnam("agent").pw_uid
keepalive = {("sleep", "infinity"), ("/bin/sleep", "infinity"), ("/usr/bin/sleep", "infinity")}
def read_stat(pid):
    try:
        txt = open(f"/proc/{pid}/stat", "rb").read().decode("utf-8", "replace")
        fields = txt[txt.rfind(")") + 2:].split()
        return fields[0], int(fields[1]), int(fields[19])
    except (OSError, IndexError, ValueError):
        return None
def read_cmdline(pid):
    try:
        parts = [p.decode("utf-8", "replace") for p in open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")]
    except OSError:
        return ()
    while parts and parts[-1] == "":
        parts.pop()
    return tuple(parts)
def read_uids(pid):
    try:
        for line in open(f"/proc/{pid}/status", "rb").read().decode("utf-8", "replace").splitlines():
            if line.startswith("Uid:"):
                return {int(v) for v in line.split()[1:]}
    except (OSError, ValueError):
        return None
    return set()
def all_threads_zombie(pid):
    try:
        tids = [int(t) for t in os.listdir(f"/proc/{pid}/task") if t.isdigit()]
    except OSError:
        return None
    if not tids:
        return None
    for tid in tids:
        try:
            txt = open(f"/proc/{pid}/task/{tid}/stat", "rb").read().decode("utf-8", "replace")
            fields = txt[txt.rfind(")") + 2:].split()
            if fields[0] != "Z":
                return False
        except (OSError, IndexError):
            return None
    return True
pid1_start = (read_stat(1) or (None, None, None))[2]
clean = 0
for _ in range(100):
    targets = []
    dirty = False
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or entry == "1":
            continue
        pid = int(entry)
        uids = read_uids(pid)
        if uids is None:
            dirty = True
            continue
        if uid not in uids:
            continue
        st = read_stat(pid)
        if st is None:
            dirty = True
            continue
        if st[0] == "Z":
            z = all_threads_zombie(pid)
            if z is None:
                dirty = True
                continue
            if z:
                continue
        if pid1_start is not None and st[1] == 1 and 0 <= st[2] - pid1_start <= 1000 and read_cmdline(pid) in keepalive:
            continue
        targets.append(pid)
    if not targets and not dirty:
        clean += 1
        if clean == 2:
            raise SystemExit(0)
    else:
        clean = 0
        for pid in targets:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    time.sleep(0.05)
raise SystemExit(1)
REAP
}

reap_agent

stage_root=/opt/megatron-verifier
rm -rf -- "$stage_root"
install -d -o root -g root -m 0755 "$stage_root"
install -o root -g root -m 0444 /tests/test_packed_seq_aux_loss.py "$stage_root/run_driver.py"
python -IB /tests/prepare_inputs.py snapshot /workspace/Megatron-LM "$stage_root/src"

scratch=$(mktemp -d /tmp/packed-seq-verifier.XXXXXX)
trap 'rm -rf -- "$scratch" "$stage_root"' EXIT
chmod 0711 "$scratch"
install -m 0700 -o root -g root -d "$scratch/scorer"
install -m 0755 -o root -g root -d "$scratch/worker_inputs"
install -m 0400 -o root -g root /tests/check_results.py /tests/fixtures.py /tests/prepare_inputs.py /tests/reference.py /tests/root_broker.py "$scratch/scorer/"

cd /

run_case() {
    local label=$1 tp=$2 cp=$3 cp_layout=$4 num_ranks
    shift 4
    num_ranks=$((tp * cp))
    local log="$verifier_dir/$label.log" results="$verifier_dir/$label-results.log"
    local broker_log="$verifier_dir/$label-broker.log"
    local reports="$scratch/scorer/reports-$label"
    local private_inputs="$scratch/scorer/$label-inputs.json"
    local worker_inputs="$scratch/worker_inputs/$label-inputs.json"
    local broker_sock="$scratch/$label-broker.sock"
    rm -rf -- "$log" "$results" "$broker_log" "$reports" "$private_inputs" "$worker_inputs" "$broker_sock"
    install -m 0700 -o root -g root -d "$reports"

    # Root generates separate private (0600, with hidden) and worker (0444, no hidden/keys) bundles.
    python -IB "$scratch/scorer/prepare_inputs.py" bundle \
        --private "$private_inputs" --worker "$worker_inputs" "$@"

    # Start root-owned pre-import Unix socket broker; closes and unlinks socket after handshake.
    python -IB "$scratch/scorer/root_broker.py" \
        --socket "$broker_sock" \
        --private-inputs "$private_inputs" \
        --reports-dir "$reports" \
        --ranks "$num_ranks" \
        --expected-user agent \
        "$@" >"$broker_log" 2>&1 &
    local broker_pid=$!

    local waited=0
    while [ ! -S "$broker_sock" ]; do
        if ! kill -0 "$broker_pid" 2>/dev/null; then
            cat "$broker_log"
            return 1
        fi
        sleep 0.05
        waited=$((waited + 1))
        if [ "$waited" -ge 200 ]; then
            kill -KILL "$broker_pid" 2>/dev/null || true
            wait "$broker_pid" 2>/dev/null || true
            echo "broker socket did not appear" >&2
            return 1
        fi
    done

    reap_agent
    local worker_rc=0
    timeout --kill-after=15s 300s runuser -u agent -- env -i \
        PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
        HOME=/home/agent USER=agent \
        PYTHONPATH="$stage_root/src" PYTHONDONTWRITEBYTECODE=1 \
        TORCH_DISABLE_NATIVE_JIT=1 \
        CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 \
        OMP_NUM_THREADS=1 torchrun --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 \
        --local-addr=127.0.0.1 \
        --nnodes=1 --nproc-per-node="$num_ranks" "$stage_root/run_driver.py" \
        --tp "$tp" --cp "$cp" --cp-layout "$cp_layout" \
        --inputs "$worker_inputs" --broker-sock "$broker_sock" "$@" >"$log" 2>&1 || worker_rc=$?

    local broker_rc=0
    wait "$broker_pid" || broker_rc=$?
    reap_agent

    if [ "$worker_rc" -ne 0 ] || [ "$broker_rc" -ne 0 ]; then
        cat "$log"
        cat "$broker_log"
        return 1
    fi

    OMP_NUM_THREADS=1 python -IB "$scratch/scorer/check_results.py" \
        --inputs "$private_inputs" "$reports" "$num_ranks" "$@" | tee "$results"
}

run_case single 1 1 zigzag unpacked fixed fixed-documents compact padded unpacked-masked fixed-masked fixed-padded
run_case cp 1 2 zigzag compact padded
run_case sp 2 1 zigzag padded
run_case tp-cp 2 2 zigzag compact padded skewed fixed-masked fixed-padded
run_case contiguous-tp-cp 2 2 contiguous padded skewed fixed-masked fixed-padded

python -IB /tests/reward.py "$verifier_dir" succeed
