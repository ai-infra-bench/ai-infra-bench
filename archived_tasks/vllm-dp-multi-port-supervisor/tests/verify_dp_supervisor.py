#!/usr/bin/env python3
"""Exercise public serving, real HTTP and complete process ownership transitions."""
import argparse
import contextlib
import ctypes
import errno
import importlib.util
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import psutil

ROOT = Path('/workspace/repo')
ENDPOINTS = ('/health', '/ready', '/readyz')
UNPRIV_UID = 65534
UNPRIV_GID = 65534
_ALLOWED_ENV_KEYS = (
    'PATH',
    'LANG',
    'LC_ALL',
    'LC_CTYPE',
    'TZ',
    'LD_LIBRARY_PATH',
    'LIBRARY_PATH',
    'CPATH',
    'SSL_CERT_FILE',
    'SSL_CERT_DIR',
    'REQUESTS_CA_BUNDLE',
    'HF_HUB_OFFLINE',
    'TRANSFORMERS_OFFLINE',
    'VLLM_NO_USAGE_STATS',
    'DO_NOT_TRACK',
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'NUMEXPR_MAX_THREADS',
    'CUDA_HOME',
    'PYTHONUNBUFFERED',
)


def _make_unpriv_scratch() -> tuple[Path, Path, Path, Path]:
    """Create a per-group scratch directory writable by the candidate UID."""
    scratch = Path(tempfile.mkdtemp(prefix='dp-cand-'))
    try:
        home_dir = scratch / 'home'
        tmp_dir = scratch / 'tmp'
        cache_dir = scratch / 'cache'
        for directory in (home_dir, tmp_dir, cache_dir):
            directory.mkdir(mode=0o700)
        if os.geteuid() == 0:
            for directory in (scratch, home_dir, tmp_dir, cache_dir):
                os.chown(directory, UNPRIV_UID, UNPRIV_GID)
                os.chmod(directory, 0o700)
        else:
            os.chmod(scratch, 0o700)
        return scratch, home_dir, tmp_dir, cache_dir
    except Exception:
        shutil.rmtree(scratch, ignore_errors=True)
        raise


def _build_candidate_env(
    harness: Path,
    *,
    devices: str,
    trace_port: int,
    trace_token: str,
    detached_engine: bool,
    home_dir: Path,
    tmp_dir: Path,
    cache_dir: Path,
) -> dict[str, str]:
    # Strict allowlist (passed through `env -i` below) so verifier internals
    # never leak into unprivileged candidate processes.
    env: dict[str, str] = {'PATH': '/usr/local/bin:/usr/bin:/bin'}
    for key in _ALLOWED_ENV_KEYS:
        value = os.environ.get(key)
        if value is not None:
            env[key] = value
    for key, value in os.environ.items():
        if key.startswith('VLLM_') and key != 'VLLM_CACHE_ROOT':
            env[key] = value
    env.update(
        {
            'CPU_VISIBLE_MEMORY_NODES': devices,
            'DP_FIXTURE_TRACE_PORT': str(trace_port),
            'DP_FIXTURE_TRACE_TOKEN': trace_token,
            'DP_FIXTURE_DETACHED_ENGINE': '1' if detached_engine else '0',
            'PYTHONPATH': str(harness) + os.pathsep + str(ROOT),
            'PYTHONNOUSERSITE': '1',
            'PYTHONDONTWRITEBYTECODE': '1',
            'HOME': str(home_dir),
            'TMPDIR': str(tmp_dir),
            'TMP': str(tmp_dir),
            'TEMP': str(tmp_dir),
            'XDG_CACHE_HOME': str(cache_dir),
            'XDG_CONFIG_HOME': str(cache_dir),
            'XDG_DATA_HOME': str(cache_dir),
            'VLLM_CACHE_ROOT': str(cache_dir / 'vllm'),
            'TRITON_CACHE_DIR': str(cache_dir / 'triton'),
            'TORCHINDUCTOR_CACHE_DIR': str(cache_dir / 'inductor'),
            'HF_HOME': str(cache_dir / 'hf'),
            'MPLCONFIGDIR': str(cache_dir / 'mpl'),
        }
    )
    if os.geteuid() == 0:
        env['USER'] = 'nobody'
        env['LOGNAME'] = 'nobody'
    return env


def _build_candidate_cmd(args: list[str], env: dict[str, str]) -> list[str]:
    """Drop privileges via setpriv + env -i; fail closed if unavailable."""
    env_bin = shutil.which('env') or '/usr/bin/env'
    if not os.path.isfile(env_bin) or not os.access(env_bin, os.X_OK):
        raise RuntimeError('env binary is required for isolated candidate execution')
    env_pairs = [f'{k}={v}' for k, v in sorted(env.items())]
    cmd: list[str] = []
    if os.geteuid() == 0:
        setpriv_bin = shutil.which('setpriv')
        if setpriv_bin is None:
            raise RuntimeError('setpriv is required for unprivileged candidate execution')
        cmd.extend([
            setpriv_bin,
            f'--reuid={UNPRIV_UID}',
            f'--regid={UNPRIV_GID}',
            '--clear-groups',
            '--no-new-privs',
            '--',
        ])
    cmd.extend([env_bin, '-i', *env_pairs, *args])
    return cmd


def _load_float_reward():
    module_path = Path(__file__).resolve().with_name('float_reward.py')
    spec = importlib.util.spec_from_file_location('float_reward', module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'unable to load float_reward from {module_path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json_atomic(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix='.summary.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(json.dumps(payload, indent=2, allow_nan=False) + '\n')
            handle.flush()
            os.fchmod(handle.fileno(), 0o644)
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def request(port, path='/health', data=None, timeout=.4):
    req = Request(f'http://127.0.0.1:{port}{path}', data=None if data is None else json.dumps(data).encode(), headers={'Content-Type':'application/json'})
    try:
        with urlopen(req, timeout=timeout) as response:
            return response.status, response.read()
    except HTTPError as exc:
        return exc.code, b''
    except (TimeoutError, URLError, ConnectionError):
        return -1, b''


def eventually(predicate, timeout=45, label='condition'):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.04)
    raise AssertionError('timed out: ' + label)


def closed(port):
    with socket.socket() as sock:
        sock.settimeout(.2)
        return sock.connect_ex(('127.0.0.1', port)) == errno.ECONNREFUSED


def alive(process):
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


class Group:
    def __init__(self, harness, *, local=2, total=2, start=0, tp=1, pp=1, devices='3,1', interval=.15, timeout=.2, threshold=3, extra=(), mode=True, detached_engine=False):
        # Sequential cases have no competing allocator in this network namespace.
        for port in range(23100, 32000-local):
            sockets=[]
            try:
                for n in range(local+1):
                    sock=socket.socket(); sockets.append(sock); sock.bind(('127.0.0.1',port+n))
                break
            except OSError:
                continue
            finally:
                for sock in sockets: sock.close()
        else:
            raise RuntimeError('no contiguous ports')
        self.ports=list(range(port,port+local)); self.supervisor=port+local
        self.known={}; self.stop=threading.Event(); self.trace=[]
        self.trace_token=secrets.token_hex(16)
        self.trace_socket=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.trace_socket.bind(('127.0.0.1',0));self.trace_socket.setblocking(False)
        self.mode=mode
        self._scratch_dir = None
        args=[sys.executable,'-m','vllm.entrypoints.cli.main','serve','benchmark/fake-model','--host','127.0.0.1','--port',str(port),'--uvicorn-log-level','warning']
        if mode:
            args += ['--data-parallel-multi-port-external-lb','--data-parallel-supervisor-port',str(self.supervisor),'--data-parallel-size',str(total),'--data-parallel-size-local',str(local),'--data-parallel-start-rank',str(start),'--tensor-parallel-size',str(tp),'--pipeline-parallel-size',str(pp),'--dp-supervisor-probe-interval-s',str(interval),'--dp-supervisor-probe-timeout-s',str(timeout),'--dp-supervisor-probe-failure-threshold',str(threshold)]
        # Values can refer to the allocated ports without exposing a fixed port.
        args += [str(port+x) if isinstance(x,int) else x for x in extra]
        try:
            self._scratch_dir, home_dir, tmp_dir, cache_dir = _make_unpriv_scratch()
            env = _build_candidate_env(
                harness,
                devices=devices,
                trace_port=self.trace_socket.getsockname()[1],
                trace_token=self.trace_token,
                detached_engine=detached_engine,
                home_dir=home_dir,
                tmp_dir=tmp_dir,
                cache_dir=cache_dir,
            )
            cmd = _build_candidate_cmd(args, env)
            # Clear parent env completely (env -i supplies the allowlist) and
            # keep close_fds=True so unrelated verifier FDs never leak across execve.
            self.process = subprocess.Popen(cmd, cwd=ROOT, env={}, close_fds=True, start_new_session=True)
        except Exception:
            with contextlib.suppress(OSError):
                self.trace_socket.close()
            if self._scratch_dir is not None:
                shutil.rmtree(self._scratch_dir, ignore_errors=True)
                self._scratch_dir = None
            raise
        self.collector=threading.Thread(target=self._collect,daemon=True);self.collector.start()

    def remember(self):
        # The verifier is a subreaper: children that outlive a failed startup are
        # still reachable without assuming the candidate's process-group design.
        for proc in psutil.Process().children(recursive=True):
            if proc.pid != self.process.pid:
                with contextlib.suppress(psutil.NoSuchProcess):
                    self.known[(proc.pid,proc.create_time())]=proc

    def _collect(self):
        while not self.stop.wait(.02):
            self.remember()
            self.drain_trace()

    def drain_trace(self):
        while True:
            try: data=self.trace_socket.recv(4096)
            except (BlockingIOError, OSError): break
            try:
                event=json.loads(data)
            except (UnicodeDecodeError, ValueError):
                continue
            if not isinstance(event, dict) or event.get('token') != self.trace_token:
                continue
            event.pop('token', None)
            self.trace.append(event)

    def wait_services(self):
        for port in self.ports:
            def _child_ready(target_port=port):
                if self.process.poll() is not None:
                    raise AssertionError(
                        f'process exited early with code {self.process.returncode} '
                        f'before child {target_port} started'
                    )
                return request(target_port)[0] == 503
            eventually(_child_ready, label=f'child {port} startup')

    def status_all(self, expected):
        for path in ENDPOINTS:
            def _endpoint_ready(target_path=path):
                if self.process.poll() is not None:
                    raise AssertionError(
                        f'supervisor exited early with code {self.process.returncode} '
                        f'while waiting for {target_path} ({expected})'
                    )
                code = request(self.supervisor, target_path)[0]
                return code > 0 and (code == 200) == (expected == 200)
            eventually(_endpoint_ready, timeout=5, label=path)

    def set(self,index,**config):
        assert request(self.ports[index],'/control',config)[0]==200

    def events(self,index=0):
        return json.loads(request(self.ports[index],'/events')[1])

    def identity(self,index):
        return json.loads(request(self.ports[index],'/identity')[1])

    def ready(self):
        for index in range(len(self.ports)): self.set(index,healthy=True)
        self.status_all(200)

    def assert_clean(self):
        self.process.wait(timeout=20)
        self.remember()
        ports=self.ports+([self.supervisor] if self.mode else [])
        eventually(lambda:all(closed(port) for port in ports),timeout=10,label='TCP listeners released')
        eventually(lambda:not any(alive(p) for p in list(self.known.values())),timeout=10,label='all descendants exited')

    def close(self):
        # Teardown is deliberately outside candidate-success assertions and must
        # never raise so a failed milestone cannot pollute subsequent milestones.
        with contextlib.suppress(Exception):
            self.remember()
        self.stop.set()
        with contextlib.suppress(Exception):
            self.collector.join(timeout=5)
        with contextlib.suppress(Exception):
            self.drain_trace()
        with contextlib.suppress(Exception):
            self.trace_socket.close()

        # Kill candidate session/process first, then repeatedly sweep adopted
        # descendants until none remain alive.
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(self.process.pid, signal.SIGKILL)
        if self.process.poll() is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                self.process.kill()
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            self.process.wait(timeout=5)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with contextlib.suppress(Exception):
                self.remember()
            live = [proc for proc in list(self.known.values()) if alive(proc)]
            for proc in live:
                with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                    proc.kill()
            # Reap any direct or subreaper-adopted children without blocking.
            while True:
                try:
                    reaped_pid, _ = os.waitpid(-1, os.WNOHANG)
                except ChildProcessError:
                    break
                if reaped_pid == 0:
                    break
            if not live:
                break
            time.sleep(.05)

        # Wait briefly for any lingering listeners to finish closing.
        ports = self.ports + ([self.supervisor] if self.mode else [])
        close_deadline = time.monotonic() + 3.0
        while time.monotonic() < close_deadline:
            if all(closed(port) for port in ports):
                break
            time.sleep(.05)

        if self._scratch_dir is not None:
            shutil.rmtree(self._scratch_dir, ignore_errors=True)
            self._scratch_dir = None


@contextlib.contextmanager
def group(harness,**kwargs):
    g=Group(harness,**kwargs)
    try: yield g
    finally: g.close()


def readiness(harness):
    with group(harness) as g:
        g.wait_services();g.status_all(503)
        g.set(0,healthy=True);time.sleep(.35);g.status_all(503)
        g.set(1,healthy=True);g.status_all(200)
        identity=g.identity(0)
        # This is an actual descendant and listener, not only a reported PID.
        engine=psutil.Process(identity['engine']['pid'])
        assert engine.ppid()==identity['pid']
        assert not closed(identity['engine']['port'])
        g.remember()
        psutil.Process(identity['pid']).kill()
        g.assert_clean()
        assert not alive(engine) and closed(identity['engine']['port'])

    # A rank may die before the initial all-healthy transition. A single local
    # rank is still a valid slice of a larger DP deployment.
    with group(harness,local=1,total=2,start=1,devices='5') as g:
        g.wait_services();g.status_all(503);g.remember()
        psutil.Process(g.identity(0)['pid']).kill()
        g.assert_clean()


def detached_descendants(harness):
    # A new session changes signal routing, not ownership. Drive the public CLI
    # and inspect real processes/sockets without requiring a cleanup algorithm.
    for phase in ('ready_rank_exit', 'startup_rank_exit', 'startup_sigint'):
        with group(harness, local=1, total=2, start=1, devices='5',
                   detached_engine=True) as g:
            g.wait_services(); g.status_all(503)
            if phase == 'ready_rank_exit':
                g.ready()
            identity = g.identity(0)
            engine = psutil.Process(identity['engine']['pid'])
            engine_port = identity['engine']['port']
            assert engine.ppid() == identity['pid'], 'fixture must create a descendant'
            assert os.getsid(engine.pid) != os.getsid(identity['pid']), 'fixture session not detached'
            assert not closed(engine_port), 'fixture listener did not start'
            g.remember()
            if phase == 'startup_sigint':
                g.process.send_signal(signal.SIGINT)
            else:
                psutil.Process(identity['pid']).kill()
            try:
                g.assert_clean()
                assert not alive(engine) and closed(engine_port)
            except (AssertionError, subprocess.TimeoutExpired) as exc:
                # Record before test teardown, which kills leaked processes only
                # after the candidate has already failed its cleanup assertion.
                raise AssertionError(
                    f'{phase}: descendant_alive={alive(engine)}, '
                    f'listener_open={not closed(engine_port)}; {exc}'
                ) from exc
            print(f'PASS detached_descendants/{phase}', flush=True)


def probe_settings(harness):
    with group(harness,interval=.6,timeout=.2,threshold=3) as g:
        g.wait_services();g.ready()
        # Successful probes reset the counter; two separate short bursts must not
        # accumulate into a terminal failure. Sustained failure stops at three.
        g.set(0,healthy=True,sequence=[False,True,False,False,True])
        g.set(1,healthy=True,sequence=[False,True,False,False,True])
        start=len(g.events())
        eventually(lambda:len(g.events())>=start+6,timeout=12,label='probe sequence')
        assert g.process.poll() is None
        events=g.events()[-5:]
        gaps=[b['time']-a['time'] for a,b in zip(events,events[1:])]
        assert min(gaps)>.35, ('probe interval ignored',gaps)
        g.set(0,healthy=False,epoch=1)
        g.status_all(503)
        assert g.process.poll() is None, 'threshold ignored'
        g.assert_clean()
        time.sleep(.05)
        failures=[event for event in g.trace if event['port']==g.ports[0] and event['epoch']==1]
        assert len(failures)==3, ('consecutive failure threshold not honored',failures)

    # A delay between two configured timeouts distinguishes honored deadlines
    # from hardcoded values without benchmarking total model/runtime speed.
    with group(harness,interval=.15,timeout=1.0,threshold=2) as g:
        g.wait_services();g.ready();g.set(0,delay=.45)
        time.sleep(1.8)
        assert g.process.poll() is None, 'configured long probe timeout ignored'
        g.status_all(200)
        g.set(0,delay=3,epoch=2)
        g.assert_clean()
        time.sleep(.05)
        attempts=[event for event in g.trace if event['port']==g.ports[0] and event['epoch']==2]
        assert len(attempts)==2, ('timeout failure count',attempts)
        gap=attempts[1]['time']-attempts[0]['time']
        assert .8<gap<2, ('probe timeout not honored',gap)

    with group(harness,threshold=3) as g:
        g.wait_services();g.ready()
        g.set(0,disconnect=True,epoch=3)
        g.assert_clean();time.sleep(.05)
        attempts=[event for event in g.trace if event['port']==g.ports[0] and event['epoch']==3]
        # Clients may transparently retry a disconnected idempotent request.
        # Exact logical failure counts are checked with non-200 responses above.
        assert len(attempts)>=3, ('connection failures were not exercised',attempts)


def mapping_and_signals(harness):
    with group(harness,total=4,start=2,tp=2,pp=2,devices='7,2,5,0,6,3,1,4') as g:
        g.wait_services();g.ready()
        assert [(g.identity(i)['rank'],g.identity(i)['devices']) for i in range(2)]==[(2,'7,2,5,0'),(3,'6,3,1,4')]
        g.process.send_signal(signal.SIGINT);g.assert_clean()
    with group(harness,local=3,total=5,start=2,devices='4,0,2') as g:
        g.wait_services();g.status_all(503)
        g.process.send_signal(signal.SIGTERM);g.assert_clean()


def invalid(harness):
    # Confirm multi-port mode is actually implemented and accepts a valid launch
    # so unimplemented bases or exit-nonzero stubs cannot claim validation credit.
    with group(harness,local=1,total=2,start=0,devices='3') as g:
        g.wait_services()
        g.process.send_signal(signal.SIGTERM)
        g.assert_clean()

    for options in [('--data-parallel-supervisor-port',1),('--headless',),('--data-parallel-hybrid-lb',),('--data-parallel-external-lb',),('--data-parallel-start-rank','9'),('--dp-supervisor-probe-interval-s','0'),('--dp-supervisor-probe-timeout-s','0'),('--dp-supervisor-probe-failure-threshold','0')]:
        with group(harness,extra=options) as g:
            assert g.process.wait(timeout=45)!=0, ('invalid configuration accepted',options)
            g.assert_clean()


def ordinary(harness):
    with group(harness,local=1,mode=False) as g:
        g.wait_services();g.set(0,healthy=True)
        assert request(g.ports[0])[0]==200
        g.process.send_signal(signal.SIGTERM);g.assert_clean()


MILESTONES = (
    ('readiness_and_lifecycle', 0.25, readiness),
    ('detached_descendant_cleanup', 0.20, detached_descendants),
    ('probe_config_and_thresholds', 0.25, probe_settings),
    ('device_mapping_and_signals', 0.15, mapping_and_signals),
    ('invalid_config_rejection', 0.15, invalid),
)


def _enable_subreaper() -> tuple[bool, str | None]:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0) != 0:
            err = ctypes.get_errno()
            return False, f'prctl(PR_SET_CHILD_SUBREAPER) failed: errno={err}'
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, f'{type(exc).__name__}: {exc}'


def evaluate_mode_b(
    harness,
    *,
    subreaper_fn=_enable_subreaper,
    ordinary_fn=ordinary,
    milestones=MILESTONES,
) -> dict:
    """Run Mode B hard-gated evaluation and return structured verdict summary."""
    subreaper_ok, subreaper_err = subreaper_fn()
    hard_gate = {
        'passed': False,
        'subreaper_ok': subreaper_ok,
        'subreaper_error': subreaper_err,
        'ordinary': {'passed': False, 'duration_s': 0.0, 'error': None},
    }
    milestone_results = {}

    if not subreaper_ok:
        print(f'FAIL hard_gate/subreaper: {subreaper_err}', flush=True)
        return {
            'mode': 'mode_b_hard_gated',
            'reward': 0.0,
            'hard_gate': hard_gate,
            'milestones': milestone_results,
            'rubric': None,
        }

    gate_start = time.monotonic()
    try:
        ordinary_fn(harness)
        gate_elapsed = round(time.monotonic() - gate_start, 3)
        hard_gate['ordinary'] = {'passed': True, 'duration_s': gate_elapsed, 'error': None}
        hard_gate['passed'] = True
        print(f'PASS hard_gate/ordinary {gate_elapsed:.2f}s', flush=True)
    except Exception as exc:  # noqa: BLE001
        gate_elapsed = round(time.monotonic() - gate_start, 3)
        err_msg = f'{type(exc).__name__}: {exc}'
        hard_gate['ordinary'] = {'passed': False, 'duration_s': gate_elapsed, 'error': err_msg}
        print(f'FAIL hard_gate/ordinary {gate_elapsed:.2f}s: {err_msg}', flush=True)
        return {
            'mode': 'mode_b_hard_gated',
            'reward': 0.0,
            'hard_gate': hard_gate,
            'milestones': milestone_results,
            'rubric': None,
        }

    rubric = {}
    for name, weight, fn in milestones:
        start = time.monotonic()
        try:
            fn(harness)
            elapsed = round(time.monotonic() - start, 3)
            score = round(float(weight), 6)
            rubric[name] = score
            milestone_results[name] = {
                'weight': weight,
                'score': score,
                'passed': True,
                'duration_s': elapsed,
                'error': None,
            }
            print(f'PASS {name} (+{score:.2f}) {elapsed:.2f}s', flush=True)
        except Exception as exc:  # noqa: BLE001
            elapsed = round(time.monotonic() - start, 3)
            err_msg = f'{type(exc).__name__}: {exc}'
            rubric[name] = 0.0
            milestone_results[name] = {
                'weight': weight,
                'score': 0.0,
                'passed': False,
                'duration_s': elapsed,
                'error': err_msg,
            }
            print(f'FAIL {name} (+0.00/{weight:.2f}) {elapsed:.2f}s: {err_msg}', flush=True)

    total_score = round(sum(rubric.values()), 6)
    return {
        'mode': 'mode_b_hard_gated',
        'reward': total_score,
        'hard_gate': hard_gate,
        'milestones': milestone_results,
        'rubric': rubric,
    }


def publish_results(output_dir: Path, summary: dict, float_reward_mod=None) -> float:
    """Publish reward.txt, optional rubric.json, reward.json, and summary.json atomically."""
    if float_reward_mod is None:
        float_reward_mod = _load_float_reward()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    score = float_reward_mod.write_float_reward_atomic(
        output_dir / 'reward.txt',
        summary['reward'],
        rubric=summary['rubric'],
    )
    _write_json_atomic(output_dir / 'summary.json', summary)
    return score


def main(argv=None):
    parser = argparse.ArgumentParser(description='Mode B hard-gated verifier for vllm-dp-multi-port-supervisor')
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('/logs/verifier'),
        help='Directory to publish reward.txt, rubric.json, reward.json, and summary.json',
    )
    args = parser.parse_args(argv)
    float_reward_mod = _load_float_reward()

    with tempfile.TemporaryDirectory(prefix='dp-contract-') as temp:
        harness = Path(temp)
        # Keep the staged fixture root-owned and read-only to the unprivileged
        # candidate UID (65534) while /tests itself remains 0700 root:root.
        os.chmod(harness, 0o755)
        fixture = Path(__file__).with_name('service_fixture.py')
        fixture_dst = harness / 'service_fixture.py'
        fixture_dst.write_bytes(fixture.read_bytes())
        os.chmod(fixture_dst, 0o644)
        site_dst = harness / 'sitecustomize.py'
        site_dst.write_text('import service_fixture; service_fixture.install()\n', encoding='utf-8')
        os.chmod(site_dst, 0o644)
        summary = evaluate_mode_b(harness)

    final_score = publish_results(args.output, summary, float_reward_mod)
    print(f'FINAL reward={final_score:.6f} hard_gate={summary["hard_gate"]["passed"]}', flush=True)


if __name__ == '__main__':
    main()
