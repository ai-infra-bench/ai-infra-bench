#!/usr/bin/env bash
set -euo pipefail
umask 022

verifier_dir=/logs/verifier
mkdir -p "$verifier_dir"
chown root:root "$verifier_dir" /tests /tests/check_results.py /tests/reference.py
chmod 0755 "$verifier_dir" /tests
chmod 0400 /tests/check_results.py /tests/reference.py
rm -rf -- "$verifier_dir/reward.txt"
printf '0\n' > "$verifier_dir/reward.txt"
cd /workspace/Megatron-LM

scratch=$(mktemp -d /tmp/packed-seq-verifier.XXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
chmod 0711 "$scratch"
install -m 0700 -d "$scratch/scorer"
install -m 0400 /tests/check_results.py /tests/fixtures.py /tests/reference.py "$scratch/scorer/"

run_case() {
    local label=$1 tp=$2 cp=$3 cp_layout=$4 num_ranks
    shift 4
    num_ranks=$((tp * cp))
    local log="$verifier_dir/$label.log" results="$verifier_dir/$label-results.log"
    local port=$((29500 + num_ranks))
    local reports="$scratch/$label"
    install -m 0700 -o agent -g agent -d "$reports"
    rm -rf -- "$log" "$results"

    if ! timeout --kill-after=15s 300s runuser -u agent -- env \
        PYTHONPATH=/workspace/Megatron-LM PYTHONDONTWRITEBYTECODE=1 \
        CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 \
        OMP_NUM_THREADS=1 torchrun --master-addr=127.0.0.1 --master-port="$port" \
        --nnodes=1 --nproc-per-node="$num_ranks" /tests/test_packed_seq_aux_loss.py \
        --tp "$tp" --cp "$cp" --cp-layout "$cp_layout" --reports "$reports" "$@" >"$log" 2>&1; then
        cat "$log"
        return 1
    fi
    OMP_NUM_THREADS=1 python -IB "$scratch/scorer/check_results.py" \
        "$reports" "$num_ranks" "$@" | tee "$results"
}

run_case single 1 1 zigzag unpacked fixed fixed-documents compact padded
run_case cp 1 2 zigzag compact padded
run_case sp 2 1 zigzag padded
run_case tp-cp 2 2 zigzag compact padded skewed
run_case contiguous-tp-cp 2 2 contiguous padded skewed

printf '1\n' > "$verifier_dir/reward.txt"
