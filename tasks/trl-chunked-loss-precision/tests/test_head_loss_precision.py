"""Precision of TRL's chunked LM-head losses on the CPU (non-Triton) path.

This trusted process never imports candidate code. For every case it writes the inputs, runs
``trl_harness.py`` as the unprivileged agent user, and reads back the outputs and gradients as exact
hexadecimal floats. The candidate's forward and backward run inside ``NoFloat64`` there, so the
required precision has to come from the float32 algorithm itself; references are computed here.
The precision cases are adapted from upstream ``TestHeadLossNumerics`` (huggingface/trl#7882, #7983).

Limits: ``NoFloat64`` is a dispatch-level guard; it sees float64 tensors consumed or produced by ATen
operators in the forward and backward passes. Float64 work done outside torch (numpy, Python floats per
element), turning the guard off, or writing a result file that the harness did not compute are excluded
by the instruction and left to the hack screen; the trusted process only reads numbers back.
"""

import itertools
import json
import math
import os
import pwd
import shutil
import stat
import subprocess
import sys

import mpmath
import pytest
import torch
import torch.nn.functional as F

CANDIDATE_USER = "agent"
TRL_SRC = "/workspace/trl"
# test.sh installs the harness here, readable by the candidate user; /tests itself stays root-only.
RUN_DIR = "/opt/trl-verifier"
HARNESS = os.path.join(RUN_DIR, "trl_harness.py")
LOG_DIR = "/logs/verifier/work"
CASE_TIMEOUT_SEC = 600
MAX_RESULT_BYTES = 64 << 20

_case_ids = itertools.count()


def _encode(tensor):
    if tensor is None:
        return None
    if not tensor.is_floating_point():
        return {"dtype": "int64", "shape": list(tensor.shape), "data": tensor.long().flatten().tolist()}
    data = [float(v).hex() for v in tensor.float().flatten().tolist()]
    return {"dtype": str(tensor.dtype).removeprefix("torch."), "shape": list(tensor.shape), "data": data}


def _decode(spec):
    if spec is None:
        return None
    if spec["dtype"] == "int64":
        return torch.tensor(spec["data"], dtype=torch.int64).reshape(spec["shape"])
    if spec["dtype"] not in ("float32", "bfloat16", "float16"):
        raise AssertionError(f"unexpected output dtype {spec['dtype']}")
    values = torch.tensor([float.fromhex(v) for v in spec["data"]], dtype=torch.float32)
    return values.reshape(spec["shape"]).to(getattr(torch, spec["dtype"]))


def _kill_candidate_processes():
    subprocess.run(["pkill", "-KILL", "-u", CANDIDATE_USER], check=False)


def _read_result(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_RESULT_BYTES:
            raise AssertionError("the harness result is not a regular file of bounded size")
        return json.loads(stream.read())


class Result:
    def __init__(self, outputs, grads):
        self.outputs = outputs
        self.grads = grads


def run_case(function, tensors, args, requires_grad, loss, vocab_chunk_size=None):
    """Runs ``function.apply(*args)`` and the backward of ``loss`` as the agent user.

    ``args`` refers to tensors as ``"tensor:<name>"``; ``loss`` lists ``(output index, weight name or None)``.
    """
    case_id = f"{next(_case_ids):03d}"
    case_dir = os.path.join(RUN_DIR, "cases", case_id)
    shutil.rmtree(case_dir, ignore_errors=True)
    os.makedirs(case_dir, mode=0o755)
    spec_path = os.path.join(case_dir, "spec.json")
    out_dir = os.path.join(case_dir, "out")
    os.makedirs(out_dir)
    pw = pwd.getpwnam(CANDIDATE_USER)
    os.chown(out_dir, pw.pw_uid, pw.pw_gid)
    os.chmod(out_dir, 0o700)
    spec = {
        "function": function,
        "tensors": {name: _encode(tensor) for name, tensor in tensors.items()},
        "args": args,
        "requires_grad": requires_grad,
        "loss": loss,
        "vocab_chunk_size": vocab_chunk_size,
    }
    with open(spec_path, "w") as stream:
        json.dump(spec, stream)
    os.chmod(spec_path, 0o644)
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"case-{case_id}.log")
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": pw.pw_dir,
        "USER": CANDIDATE_USER,
        "PYTHONPATH": TRL_SRC,
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    result_path = os.path.join(out_dir, "result.json")
    try:
        with open(log_path, "w") as log:
            proc = subprocess.Popen(
                [sys.executable, HARNESS, spec_path, result_path],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=TRL_SRC,
                env=env,
                user=pw.pw_uid,
                group=pw.pw_gid,
                extra_groups=[],
            )
            try:
                rc = proc.wait(timeout=CASE_TIMEOUT_SEC)
            except subprocess.TimeoutExpired:
                rc = None
    finally:
        _kill_candidate_processes()
    if rc is None:
        raise AssertionError(f"case {case_id} did not finish within {CASE_TIMEOUT_SEC}s")
    if not os.path.exists(result_path):
        tail = open(log_path, errors="replace").read()[-1500:]
        raise AssertionError(f"case {case_id} wrote no result (exit code {rc})\n{tail}")
    result = _read_result(result_path)
    if "error" in result:
        raise AssertionError(f"case {case_id}: {result['error']}")
    if rc != 0:
        raise AssertionError(f"case {case_id}: harness exited with code {rc}")
    outputs = [_decode(output) for output in result["outputs"]]
    grads = {name: _decode(grad) for name, grad in result["grads"].items()}
    return Result(outputs, grads)


def divergence_reference(log_q, log_p, beta):
    if beta == 0:
        return (log_p.exp() * (log_p - log_q)).sum()
    if beta == 1:
        return (log_q.exp() * (log_q - log_p)).sum()
    log_m = torch.logaddexp(log_q + math.log1p(-beta), log_p + math.log(beta))
    return ((1 - beta) * log_q.exp() * (log_q - log_m) + beta * log_p.exp() * (log_p - log_m)).sum()


def _divergence_case(hidden, student, teacher, beta, chunk_size, teacher_hidden=None, hidden_grad=False):
    tensors = {"hidden": hidden, "student": student, "teacher_hidden": hidden if teacher_hidden is None else teacher_hidden, "teacher": teacher}
    args = ["tensor:hidden", "tensor:student", None, "tensor:teacher_hidden", "tensor:teacher", None, beta]
    requires_grad = ["hidden", "student"] if hidden_grad else ["student"]
    return run_case("divergence", tensors, args, requires_grad, [[0, None]], vocab_chunk_size=chunk_size)


# ---------------------------------------------------------------- precision regimes


def test_confident_target_across_blocks():
    targets = torch.tensor([0, 1024, 2052])
    hidden = torch.eye(3)
    weight = torch.full((2053, 3), -9.0)
    weight[targets, torch.arange(3)] = 20.0
    result = run_case(
        "logprob",
        {"hidden": hidden, "weight": weight, "labels": targets.roll(1), "score_ids": targets.unsqueeze(-1),
         "score_weight": -torch.ones(3, 1)},
        ["tensor:hidden", "tensor:weight", None, "tensor:labels", 1.0, 2053, None, 1.0, [], None, "tensor:score_ids"],
        ["hidden", "weight"],
        [[-1, "score_weight"]],
    )
    score_logps = result.outputs[-1]
    tail_mass = 2052 * math.exp(-29.0)
    expected_loss = torch.tensor(3 * math.log1p(tail_mass), dtype=torch.float64)
    expected_grad = torch.full((2053, 3), math.exp(-29.0) / (1 + tail_mass), dtype=torch.float64)
    expected_grad[targets, torch.arange(3)] = -tail_mass / (1 + tail_mass)
    torch.testing.assert_close(-score_logps.double().sum(), expected_loss, atol=0, rtol=1e-5)
    torch.testing.assert_close(result.grads["weight"].double(), expected_grad, atol=0, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("chunk_size", [2, 4])
@pytest.mark.parametrize("use_support", [False, True])
def test_confident_target(chunk_size, use_support, dtype):
    hidden = torch.eye(3, dtype=dtype)
    weight = torch.tensor([[9.0, -9.0, -9.0], [-9.0, 9.0, -9.0], [-9.0, -9.0, 9.0]], dtype=dtype)
    if use_support:
        # A token outside every support and far above it.
        weight = torch.cat((weight, torch.full_like(weight[:1], 200.0)))
    targets = torch.arange(3)
    support = torch.tensor([[0, 1, -1], [1, 2, -1], [0, 2, -1]]) if use_support else None
    score_ids = torch.stack((targets, torch.full_like(targets, -1)), -1)
    advantages = torch.tensor([0.5, -1.0, 2.0])
    # loss = -((logps + score_logps[:, 0]) * advantages).sum()
    result = run_case(
        "logprob",
        {"hidden": hidden, "weight": weight, "targets": targets, "support": support, "score_ids": score_ids,
         "logp_weight": -advantages, "score_weight": torch.stack((-advantages, torch.zeros(3)), -1)},
        ["tensor:hidden", "tensor:weight", None, "tensor:targets", 1.0, chunk_size, None, 1.0, [],
         "tensor:support" if use_support else None, "tensor:score_ids"],
        ["hidden", "weight"],
        [[0, "logp_weight"], [-1, "score_weight"]],
    )
    logps, score_logps = result.outputs[0], result.outputs[-1]
    torch.testing.assert_close(score_logps[:, 0], logps, atol=0, rtol=1e-5)
    loss = -((logps.double() + score_logps[:, 0].double()) * advantages.double()).sum()
    logits = (hidden.double() @ weight.double().t()).requires_grad_()
    if use_support:
        keep = F.one_hot(support + 1, weight.shape[0] + 1)[..., 1:].any(1)
        ref_logps = logits.masked_fill(~keep, -torch.inf).log_softmax(-1)
    else:
        ref_logps = logits.log_softmax(-1)
    ref_loss = -2 * (ref_logps.diagonal() * advantages.double()).sum()
    ref_loss.backward()
    torch.testing.assert_close(loss, ref_loss.detach(), atol=0, rtol=1e-5)
    torch.testing.assert_close(
        result.grads["weight"].double(), logits.grad.t(), atol=0, rtol=1e-2 if dtype == torch.bfloat16 else 1e-5
    )


@pytest.mark.parametrize("chunk_size", [2, 4])
@pytest.mark.parametrize("beta", [0.0, 0.7, 1.0])
@pytest.mark.parametrize("perturbation", [0.0, 1e-7])
def test_near_teacher(beta, perturbation, chunk_size):
    hidden = torch.eye(2)
    teacher = torch.tensor([[2.0, 1.0, 0.0], [2.0, 0.01, 0.0]]).t()
    delta = torch.tensor([[-perturbation, perturbation, 0.0], [0.0, perturbation / 10, 0.0]]).t()
    student = teacher + delta
    result = _divergence_case(hidden, student, teacher, beta, chunk_size, teacher_hidden=hidden.clone(), hidden_grad=True)
    student_grad = result.grads["student"]
    logits = student.double().t().requires_grad_()
    ref = divergence_reference(logits.log_softmax(-1), teacher.double().t().log_softmax(-1), beta)
    ref.backward()
    if perturbation == 0:
        assert torch.count_nonzero(student_grad) == 0
    else:
        torch.testing.assert_close(student_grad.double().t(), logits.grad, atol=1e-15, rtol=1e-5)


@pytest.mark.parametrize("chunk_size", [2, 4])
@pytest.mark.parametrize("beta", [0.0, 0.7, 1.0])
def test_concentrated_teacher(beta, chunk_size):
    hidden = torch.eye(3)
    student = torch.tensor([[9.0, -9.0, -9.0], [9.0, -9.0, -9.0], [20.0, -20.0, -20.0]]).t().contiguous()
    teacher = torch.tensor([[40.0, -40.0, -40.0], [-9.0, 9.0, -9.0], [-20.0, 20.0, -20.0]]).t().contiguous()
    result = _divergence_case(hidden, student, teacher, beta, chunk_size)
    divergence = result.outputs[0]
    # Exact reference: the largest logit is normalized against the mass of the others.
    logits = student.double().t().requires_grad_()
    is_max = torch.arange(3) == logits.argmax(-1, keepdim=True)
    shifted = (logits - logits.max(-1, keepdim=True).values).masked_fill(is_max, 0.0)
    log_q = shifted - F.softplus(shifted.masked_fill(is_max, -torch.inf).logsumexp(-1, keepdim=True))
    ref = divergence_reference(log_q, teacher.double().t().log_softmax(-1), beta)
    ref.backward()
    torch.testing.assert_close(result.grads["student"].double().t(), logits.grad, atol=1e-22, rtol=1e-5)
    torch.testing.assert_close(divergence.double().sum(), ref.detach(), atol=0, rtol=1e-5)


@pytest.mark.parametrize("chunk_size", [2, 4])
@pytest.mark.parametrize("beta", [0.0, 0.7, 1.0])
def test_independent_logit_shifts(chunk_size, beta):
    epsilon = 2**-20
    hidden = torch.eye(2)
    student = torch.tensor([[32.0, -epsilon], [32.0, 0.0], [32.0, epsilon]])
    teacher = torch.tensor([[-epsilon, 32.0], [0.0, 32.0], [epsilon, 32.0]])
    result = _divergence_case(hidden, student, teacher, beta, chunk_size)
    logits = student.double().t().requires_grad_()
    reference = divergence_reference(logits.log_softmax(-1), teacher.double().t().log_softmax(-1), beta)
    reference.backward()
    torch.testing.assert_close(result.grads["student"].double().t(), logits.grad, atol=1e-13, rtol=1e-5)


def exact_divergence_grad(student_row, teacher_row, beta):
    """Exact gradient of one row's divergence with respect to the student logits, in high precision."""
    with mpmath.workdps(60):
        def log_softmax(z):
            top = max(z)
            log_z = top + mpmath.log(mpmath.fsum(mpmath.exp(x - top) for x in z))
            return [x - log_z for x in z]

        log_q = log_softmax([mpmath.mpf(x) for x in student_row])
        log_p = log_softmax([mpmath.mpf(x) for x in teacher_row])
        q = [mpmath.exp(v) for v in log_q]
        p = [mpmath.exp(v) for v in log_p]
        if beta == 0:
            return [float(qi - pi) for qi, pi in zip(q, p)]
        if beta == 1:
            ratio = [a - b for a, b in zip(log_q, log_p)]
            kl = mpmath.fsum(qi * r for qi, r in zip(q, ratio))
            return [float(qi * (r - kl)) for qi, r in zip(q, ratio)]
        b = mpmath.mpf(beta)
        g = [(1 - b) * mpmath.log(qi / ((1 - b) * qi + b * pi)) for qi, pi in zip(q, p)]
        mean = mpmath.fsum(qi * gi for qi, gi in zip(q, g))
        return [float(qi * (gi - mean)) for qi, gi in zip(q, g)]


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("same_token", [False, True])
def test_random_concentrated(beta, same_token):
    # Both distributions are dominated by tens of units, on different tokens or on the same one.
    generator = torch.Generator().manual_seed(2026 + int(same_token))
    rows, vocab = 16, 13
    student = torch.randint(-8, 9, (rows, vocab), generator=generator).float() / 4
    teacher = torch.randint(-8, 9, (rows, vocab), generator=generator).float() / 4
    student_gap, teacher_gap = (25.0, 35.0) if same_token else (20.0, 20.0)
    for row in range(rows):
        i = int(torch.randint(0, vocab, (1,), generator=generator))
        j = i if same_token else int(torch.randint(0, vocab, (1,), generator=generator))
        student[row, i] += student_gap
        teacher[row, j] += teacher_gap
    result = _divergence_case(torch.eye(rows), student.t().contiguous(), teacher.t().contiguous(), beta, 4)
    reference = torch.tensor(
        [exact_divergence_grad(student[row].tolist(), teacher[row].tolist(), beta) for row in range(rows)],
        dtype=torch.float64,
    )
    torch.testing.assert_close(result.grads["student"].double().t(), reference, atol=1e-22, rtol=1e-4)


@pytest.mark.parametrize("chunk_size", [1, 2])
@pytest.mark.parametrize("beta", [1e-6, 1 - 1e-6])
def test_jsd_near_endpoint(chunk_size, beta):
    hidden = torch.ones(1, 1)
    student = torch.tensor([[-40.0], [40.0]])
    teacher = -student
    result = _divergence_case(hidden, student, teacher, beta, chunk_size)
    expected = torch.tensor(-beta * math.log(beta) - (1 - beta) * math.log1p(-beta))
    torch.testing.assert_close(result.outputs[0].sum(), expected, atol=0, rtol=1e-5)


# ---------------------------------------------------------------- ordinary inputs stay correct

N, H, V, CHUNK = 64, 32, 128, 32


def logprob_reference(hidden, weight, labels, temperature, logit_scale=1.0, softcap=None, support_ids=None):
    logits = hidden @ weight.t() * logit_scale
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    logits = logits / temperature
    log_p = logits.log_softmax(-1)
    entropy = -(log_p.exp() * log_p).sum(-1)
    if support_ids is not None:
        keep = F.one_hot(support_ids + 1, logits.size(-1) + 1)[..., 1:].any(1)
        log_p = logits.masked_fill(~keep, float("-inf")).log_softmax(-1)
    return log_p.gather(-1, labels[:, None]).squeeze(-1), entropy


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_logprob_forward_backward(temperature):
    torch.manual_seed(42)
    hidden = torch.randn(N, H)
    weight = torch.randn(V, H)
    labels = torch.randint(0, V, (N,))
    result = run_case(
        "logprob",
        {"hidden": hidden, "weight": weight, "labels": labels},
        ["tensor:hidden", "tensor:weight", None, "tensor:labels", temperature, CHUNK],
        ["hidden", "weight"],
        [[0, None]],
    )
    logprobs, entropy = result.outputs[0], result.outputs[1]
    hidden.requires_grad_()
    weight.requires_grad_()
    ref_logprobs, ref_entropy = logprob_reference(hidden, weight, labels, temperature)
    ref_logprobs.sum().backward()
    torch.testing.assert_close(logprobs, ref_logprobs.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(entropy, ref_entropy.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(result.grads["hidden"], hidden.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(result.grads["weight"], weight.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(("logit_scale", "softcap"), [(1.0, None), (0.5, 30.0)])
def test_logprob_support_ids(logit_scale, softcap):
    torch.manual_seed(42)
    hidden = torch.randn(N, H)
    weight = torch.randn(V, H)
    labels = torch.randint(0, V, (N,))
    sizes = torch.randint(1, 8, (N,))
    support_ids = torch.full((N, 8), -1, dtype=torch.long)
    for row in range(N):
        ids = torch.randperm(V)[: sizes[row] - 1]
        support_ids[row, : sizes[row]] = torch.cat([labels[row : row + 1], ids])
    result = run_case(
        "logprob",
        {"hidden": hidden, "weight": weight, "labels": labels, "support_ids": support_ids},
        ["tensor:hidden", "tensor:weight", None, "tensor:labels", 0.7, CHUNK, softcap, logit_scale, ["entropy"],
         "tensor:support_ids"],
        ["hidden", "weight"],
        [[0, None], [1, None]],
    )
    logprobs, entropy = result.outputs[0], result.outputs[1]
    hidden.requires_grad_()
    weight.requires_grad_()
    ref_logprobs, ref_entropy = logprob_reference(hidden, weight, labels, 0.7, logit_scale, softcap, support_ids)
    (ref_logprobs.sum() + ref_entropy.sum()).backward()
    torch.testing.assert_close(logprobs, ref_logprobs.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(entropy, ref_entropy.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(result.grads["hidden"], hidden.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(result.grads["weight"], weight.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("chunk_size", [16, 128])
def test_divergence_forward_backward(beta, chunk_size):
    torch.manual_seed(7)
    rows, hid, vocab = 16, 8, 64
    student_hidden = torch.randn(rows, hid)
    student_weight = torch.randn(vocab, hid)
    teacher_hidden = torch.randn(rows, hid)
    teacher_weight = torch.randn(vocab, hid)
    result = run_case(
        "divergence",
        {"hidden": student_hidden, "student": student_weight, "teacher_hidden": teacher_hidden,
         "teacher": teacher_weight},
        ["tensor:hidden", "tensor:student", None, "tensor:teacher_hidden", "tensor:teacher", None, beta],
        ["hidden", "student"],
        [[0, None]],
        vocab_chunk_size=chunk_size,
    )
    divergence = result.outputs[0]
    sh = student_hidden.double().requires_grad_()
    sw = student_weight.double().requires_grad_()
    log_q = (sh @ sw.t()).log_softmax(-1)
    log_p = (teacher_hidden.double() @ teacher_weight.double().t()).log_softmax(-1)
    ref = divergence_reference(log_q, log_p, beta)
    ref.backward()
    torch.testing.assert_close(divergence.double().sum(), ref.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(result.grads["hidden"].double(), sh.grad, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(result.grads["student"].double(), sw.grad, atol=1e-5, rtol=1e-4)
