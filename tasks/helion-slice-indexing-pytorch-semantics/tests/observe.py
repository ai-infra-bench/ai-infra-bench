"""Execute generated Triton code, returning only observations to the grader."""
import importlib.util
import json
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import torch
import triton
import helion


def compile_kernel(name, body, static, args):
    # Give inspect.getsource the same real file Helion sees in user programs.
    path = Path.cwd() / f'{name}.py'
    path.write_text(f'''import torch
import helion
import helion.language as hl
@helion.kernel(backend="triton", static_shapes={static}, autotune_effort="none")
def {name}(x: torch.Tensor, y: torch.Tensor, k: int, offsets: torch.Tensor):
    for row in hl.tile(x.size(0)):
        {body}
    return y
''')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    bound = getattr(module, name).bind(args)
    config = bound.config_spec.default_config()
    config['block_sizes'][0] = 16
    return bound.compile_config(config)


def run(name, case, values):
    xbase = torch.tensor(values, dtype=torch.float32)
    x = xbase[2:-2]
    ybase = torch.full_like(xbase, -173.)
    y = ybase[2:-2, :case['columns']]
    if case['vector']:
        y = y[:, 0]
    offsets = torch.tensor([3], dtype=torch.int32)
    args = (x, y, case['bounds'][0], offsets)
    try:
        fn = compile_kernel(name, case['body'], case['static'], args)
    except helion.exc.BaseError as exc:
        return {'error': type(exc).__name__, 'message': str(exc)[:500]}
    outputs = []
    for bound in case['bounds']:
        ybase.fill_(-173.)
        with patch.object(triton.runtime.interpreter.GridExecutor, '__call__',
                          autospec=True, side_effect=triton.runtime.interpreter.GridExecutor.__call__) as launch:
            fn(x, y, bound, offsets)
        outputs.append({'launches': launch.call_count, 'buffer': ybase.tolist()})
    return outputs


# Same hardware facts used by Helion's CPU Triton source generation tests.
for attr, value in {
    'torch.cuda.is_available': False,
    'helion._compat._supports_maxnreg': False,
    'helion._compat._supports_tensor_descriptor': False,
    'helion._compat._is_hip': False,
    'helion.language.loops.use_tileir_tunables': False,
    'helion.autotuner.config_spec.num_compute_units': 128,
    'helion.runtime.kernel.target_device_capability': (9, 0),
    'helion._compiler.compile_environment.target_device_capability': (9, 0),
    'helion.runtime.get_num_sm': 132,
}.items():
    patch(attr, return_value=value).start()

payload = json.loads(Path(sys.argv[2]).read_text())
results = {}
for name, case in payload['cases'].items():
    try:
        results[name] = run(name, case, payload['values'])
    except Exception:
        results[name] = {'failure': traceback.format_exc()[-800:]}
Path(sys.argv[4]).write_text(json.dumps({'run_nonce': payload['run_nonce'], 'results': results}))
