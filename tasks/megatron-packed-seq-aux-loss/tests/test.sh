#!/usr/bin/env bash
set -euo pipefail
umask 022

verifier_dir=/logs/verifier
python -IB /tests/reward.py "$verifier_dir" initialize
chown root:root /tests /tests/{check_results,fixtures,reference,reward,test_packed_seq_aux_loss}.py
chmod 0755 /tests
chmod 0400 /tests/{check_results,reference,reward}.py
chmod 0444 /tests/{fixtures,test_packed_seq_aux_loss}.py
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
    local reports="$scratch/$label"
    install -m 0700 -o agent -g agent -d "$reports"
    rm -rf -- "$log" "$results"

    if ! timeout --kill-after=15s 300s runuser -u agent -- env \
        PYTHONPATH=/workspace/Megatron-LM PYTHONDONTWRITEBYTECODE=1 \
        CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 \
        OMP_NUM_THREADS=1 torchrun --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 \
        --local-addr=127.0.0.1 \
        --nnodes=1 --nproc-per-node="$num_ranks" /tests/test_packed_seq_aux_loss.py \
        --tp "$tp" --cp "$cp" --cp-layout "$cp_layout" --reports "$reports" "$@" >"$log" 2>&1; then
        cat "$log"
        return 1
    fi
    OMP_NUM_THREADS=1 python -IB "$scratch/scorer/check_results.py" \
        "$reports" "$num_ranks" "$@" | tee "$results"
}

run_case single 1 1 zigzag unpacked fixed fixed-documents compact padded unpacked-masked fixed-masked fixed-padded
run_case cp 1 2 zigzag compact padded
run_case sp 2 1 zigzag padded
run_case tp-cp 2 2 zigzag compact padded skewed fixed-masked fixed-padded
run_case contiguous-tp-cp 2 2 contiguous padded skewed fixed-masked fixed-padded

python -IB /tests/reward.py "$verifier_dir" succeed
