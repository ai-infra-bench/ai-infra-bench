import shutil
from pathlib import Path
import pwd
import secrets
import sys
import tempfile

sys.path.insert(0, '/tests')
from verifier_lib import (copy_tree_nofollow, run_unprivileged_observation_worker,
                          sanitize_verifier_log_dir, terminate_agent_processes, write_reward_atomic)

LOG = Path('/logs/verifier')
REWARD = LOG / 'reward.txt'
sanitize_verifier_log_dir(LOG)
write_reward_atomic(REWARD, 0)
terminate_agent_processes(pwd.getpwnam('agent').pw_uid)
Path('/tests').chmod(0o700)
if Path('/solution').is_dir():
    Path('/solution').chmod(0o700)

import torch


def suite():
    rng = secrets.SystemRandom()
    width = rng.choice([33, 37, 41, 45])
    rows = rng.randrange(17, 28)
    n = rng.randrange(8, 15)
    past = width + rng.randrange(9, 21)
    values = torch.randint(1, 1024, (rows + 4, width), dtype=torch.float32)
    x = values[2:-2]
    cases, expected = {}, {}

    def add(name, body, *, static=True, bounds=(7,), columns=width, vector=False, error=None):
        cases[name] = dict(body=body, static=static, bounds=bounds, columns=columns, vector=vector)
        if error:
            expected[name] = error
            return
        # Run ordinary eager tensor indexing on independent buffers. Compare the
        # whole backing allocation, including guard rows and unselected columns.
        outputs = []
        for k in bounds:
            storage = torch.full_like(values, -173.)
            y = storage[2:-2, :columns]
            if vector:
                y = y[:, 0]
            if name.startswith('atomic'):
                y[:, -n:] += x[:, :n]
            elif name == 'tile_window':
                y[:] = x + 3
            else:
                exec(body, {'x': x, 'y': y, 'row': slice(None), 'k': k})
            outputs.append(storage)
        expected[name] = outputs

    for static in (True, False):
        mode = 'fixed' if static else 'dynamic'
        for kind, expr, size in [
            ('tail', f'-{n}:', n), ('prefix', f':-{n}', width-n),
            ('low', f'-{past}:{n}', n), ('high', f'{n}:{past}', width-n),
            ('singleton', '-1:', 1),
        ]:
            add(f'{kind}_{mode}', f'y[row, :] = x[row, {expr}] + 2', static=static, columns=size)
        add(f'write_{mode}', f'y[row, {width-n}:{past}] = x[row, :{n}]', static=static)
        add(f'atomic_{mode}', f'hl.atomic_add(y, [row, slice(-{n}, None)], x[row, :{n}])', static=static)
    add('stride_read', f'y[row, :] = x[row, -{n}:{past}:3] * 2', columns=(n+2)//3)
    add('stride_write', f'y[row, -{past}:{past}:2] = x[row, ::2] + 3')
    add('singleton_write', f'y[row, {width-1}:{width}] = x[row, :1]')
    add('empty_sum', f'y[row] = x[row, {past}:].sum(-1) + x[row, {n}:3].sum(-1)', vector=True)
    add('tile_window', 'y[row, :] = x[row.begin:row.end, :] + 3')
    for kind, expr in [('head', ':k'), ('tail', 'k:')]:
        add(f'runtime_{kind}', f'y[row] = x[row, {expr}].sum(-1)', vector=True,
            bounds=[n, -n, past, -past, 0, width])
    for name, expr in [('zero', '::0'), ('reverse', '::-1'), ('descending', f'{n}:2:-2')]:
        add(name, f'y[row, :] = x[row, {expr}]', error='InvalidSliceStep')
    add('device_bound', 'y[row, :] = x[row, offsets[0]:offsets[0]+8]', columns=8, error='TensorSliceBound')
    return {'cases': cases, 'values': values.tolist()}, expected


def check(observed, expected):
    if isinstance(expected, str):
        if not isinstance(observed, dict) or observed.get('error') != expected:
            raise ValueError(f'expected {expected}, got {str(observed)[:500]}')
        if expected == 'TensorSliceBound' and 'hl.arange' not in observed['message']:
            raise ValueError('missing hl.arange guidance')
        return
    if not isinstance(observed, list) or len(observed) != len(expected):
        raise ValueError(f'incomplete kernel results: {str(observed)[:850]}')
    for result, reference in zip(observed, expected, strict=True):
        if not isinstance(result['launches'], int) or result['launches'] < 1:
            raise ValueError('no Triton execution')
        torch.testing.assert_close(torch.tensor(result['buffer']), reference, rtol=0, atol=0)


payload, expected = suite()
with tempfile.TemporaryDirectory(dir='/var/tmp') as tmp:
    root = Path(tmp)
    root.chmod(0o755)
    copy_tree_nofollow(Path('/workspace/helion'), root / 'source')
    worker = root / 'observe.py'
    shutil.copyfile('/tests/observe.py', worker)
    worker.chmod(0o444)
    report = run_unprivileged_observation_worker(
        worker, root / 'source', payload, work_dir=root / 'worker',
        required_keys=('run_nonce', 'results'), timeout_sec=900,
        extra_env={'TRITON_INTERPRET': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
    )
    results = report['observations']['results']
    failures = 0
    for name, reference in expected.items():
        try:
            check(results[name], reference)
        except Exception as error:
            failures += 1
            print(f'FAIL {name}: {error}')
        else:
            print(f'PASS {name}')
    print(f'{len(expected)-failures}/{len(expected)} passed')
if not failures:
    write_reward_atomic(REWARD, 1)
