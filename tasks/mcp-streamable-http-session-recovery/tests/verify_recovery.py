#!/usr/bin/env python3
"""Behavioral checks at the public Client -> HTTP boundary.

The supervisor owns the server, expected results and completion inventory.
Candidate code runs only in a child process, never in the scoring interpreter.
Thread events determine races; timeouts are deadlock guards, not ordering tools.
"""
import argparse
import http.server
import json
import os
import pathlib
import pwd
import queue
import subprocess
import sys
import threading
import time
import traceback
import uuid

_TESTS_DIR = pathlib.Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from process_hygiene import stop_user_processes


def check(value, message):
    if not value:
        raise AssertionError(message)


class Stream:
    def __init__(self, initial=b'', tail=b''):
        self.initial = initial
        self.tail = tail
        self.entered = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()


def notification(marker):
    return ('data: ' + json.dumps({'jsonrpc': '2.0', 'method': 'notifications/contract-marker',
                                   'params': {'marker': marker}}) + '\n\n').encode()


class State:
    def __init__(self):
        self.cv = threading.Condition()
        self.events = []
        self.live = set()
        self.ready = set()
        self.executions = []
        self.initializes = 0
        self.token = uuid.uuid4().hex
        self.before = lambda event: None
        self.stateless = False
        self.get_404 = 0
        self.protocol_version = None
        self.streams = []

    def record(self, event):
        with self.cv:
            self.events.append(event)
            self.cv.notify_all()

    def wait(self, predicate):
        with self.cv:
            check(self.cv.wait_for(lambda: predicate(self.events), timeout=8), 'expected HTTP event did not arrive')

    def expire(self):
        with self.cv:
            self.live.clear()

    def handle(self, event):
        self.record(event)
        override = self.before(event)
        if override is not None:
            return override
        method, rpc, sid = event['http'], event['rpc'], event['session']
        if method == 'GET':
            if self.get_404:
                self.get_404 -= 1
                return 404, {}, {'error': 'Session not found'}
            return 405, {}, {}
        if rpc == 'initialize':
            check(not sid, 'initialize carried a stale session ID')
            with self.cv:
                self.initializes += 1
                generation = self.initializes
                session = f'{generation}-{uuid.uuid4().hex}'
                self.live.add(session)
            result = {'protocolVersion': self.protocol_version or event['body']['params']['protocolVersion'],
                      'capabilities': {'tools': {}, 'resources': {} if generation > 1 else {'subscribe': True}},
                      'serverInfo': {'name': f'server-{generation}', 'version': '1.0.0'},
                      'instructions': f'instructions-{generation}'}
            return 200, ({} if self.stateless else {'MCP-Session-Id': session}), {'jsonrpc': '2.0', 'id': event['body']['id'], 'result': result}
        if not self.stateless and sid not in self.live:
            return 404, {}, {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32000, 'message': 'Session not found'}}
        if rpc == 'notifications/initialized':
            self.ready.add(sid)
            return 202, {}, None
        check(sid in self.ready, 'application request arrived before notifications/initialized')
        if rpc and rpc.startswith('notifications/'):
            return 202, {}, None
        check(event['headers'].get('x-contract-token') == self.token, 'custom HTTP headers were lost')
        if rpc == 'tools/call':
            label = event['body']['params']['arguments']['label']
            self.executions.append(label)
            result = {'content': [{'type': 'text', 'text': f'{self.token}:{label}'}]}
        elif rpc == 'tools/list':
            result = {'tools': []}
        else:
            result = {}
        return 200, {}, {'jsonrpc': '2.0', 'id': event['body']['id'], 'result': result}


class Harness:
    def __init__(self, sdk, node, user=None, driver=None):
        self.state = State()
        state = self.state

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.respond()

            def do_POST(self):
                self.respond()

            def respond(self):
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                event = {'http': self.command, 'rpc': body.get('method'), 'body': body,
                         'session': self.headers.get('MCP-Session-Id'),
                         'headers': {k.lower(): v for k, v in self.headers.items()}}
                try:
                    status, headers, value = state.handle(event)
                    if status == 0:
                        self.close_connection = True
                        self.connection.shutdown(2)
                        return
                    if isinstance(value, Stream):
                        state.streams.append(value)
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/event-stream')
                        self.send_header('Connection', 'close')
                        self.end_headers()
                        self.close_connection = True
                        try:
                            self.wfile.write(value.initial)
                            self.wfile.flush()
                            value.entered.set()
                            value.release.wait(8)
                            self.wfile.write(value.tail)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                        finally:
                            value.finished.set()
                        return
                    payload = b'' if value is None else json.dumps(value).encode()
                except (BrokenPipeError, ConnectionResetError):
                    if isinstance(value, Stream):
                        value.finished.set()
                    return
                except Exception as error:
                    state.record({'server_error': str(error)})
                    status, headers, payload = 500, {}, b'fixture error'
                try:
                    self.send_response(status)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(payload)))
                    self.send_header('Connection', 'close')
                    self.close_connection = True
                    for name, value in headers.items():
                        self.send_header(name, value)
                    self.end_headers()
                    self.wfile.write(payload)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.http = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.http.daemon_threads = True
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.http.server_port}/mcp'
        identity = pwd.getpwnam(user) if user else None
        self.identity = identity

        def drop():
            if identity:
                os.setgroups([])
                os.setgid(identity.pw_gid)
                os.setuid(identity.pw_uid)

        env = {'PATH': '/usr/local/bin:/usr/bin:/bin', 'HOME': '/tmp', 'NODE_NO_WARNINGS': '1'}
        driver_path = str(driver or pathlib.Path(__file__).with_name('client-driver.mjs'))
        self.child = subprocess.Popen([node, driver_path, sdk],
                                      cwd=sdk,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, env=env, start_new_session=True, preexec_fn=drop if identity else None)
        self.responses = queue.Queue()
        self.buffer = {}
        self.stderr = []

        def reader():
            for line in self.child.stdout:
                try:
                    self.responses.put(json.loads(line))
                except ValueError:
                    self.responses.put({'invalid_output': line})
            self.responses.put({'child_exited': self.child.poll()})

        threading.Thread(target=reader, daemon=True).start()
        threading.Thread(target=lambda: self.stderr.extend(self.child.stderr), daemon=True).start()
        self.serial = 0
        self.gates = []

    def gate(self):
        event = threading.Event()
        self.gates.append(event)
        return event

    def send(self, op, **kwargs):
        self.serial += 1
        self.child.stdin.write(json.dumps({'id': self.serial, 'op': op, **kwargs}) + '\n')
        self.child.stdin.flush()
        return self.serial

    def receive(self, serial):
        deadline = time.monotonic() + 9
        while serial not in self.buffer:
            try:
                response = self.responses.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty:
                raise AssertionError('client operation did not settle')
            check('id' in response, f'client protocol failed: {response}; {"".join(self.stderr)[-1000:]}')
            self.buffer[response['id']] = response
        return self.buffer.pop(serial)

    def command(self, op, **kwargs):
        return self.receive(self.send(op, **kwargs))

    def connect(self):
        result = self.command('connect', url=self.url, token=self.state.token)
        check(result['ok'], f'initial connection failed: {result}')
        return result

    def good_call(self, label):
        self.good_result(self.command('call', label=label), label)

    def good_result(self, result, label):
        check(result['ok'], f'call {label} failed: {result}')
        check(result['value']['content'][0]['text'] == f'{self.state.token}:{label}', 'wrong correlated tool result')
        check(self.state.executions.count(label) == 1, 'tool did not execute exactly once at server')

    def close(self):
        for gate in self.gates:
            gate.set()
        for stream in self.state.streams:
            stream.release.set()
        self.child.terminate()
        try:
            self.child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
        if self.identity:
            stop_user_processes(self.identity.pw_uid)
        self.http.shutdown()
        self.http.server_close()
        check(not any('server_error' in e for e in self.state.events), 'fixture failed rather than candidate behavior')


def expired(h):
    h.connect()
    h.good_call('before')
    h.state.expire()


def recovery(h):
    expired(h)
    h.good_call('after')
    check(h.state.initializes == 2, 'no single replacement handshake')
    h.good_call('later')
    info = h.command('info')['value']
    check(info['info']['name'] == 'server-2' and info['instructions'] == 'instructions-2', 'client metadata stayed stale')
    check(info['capabilities']['resources'] == {}, 'server capabilities stayed stale')


def concurrent(h):
    expired(h)
    gate = h.gate()
    arrived = threading.Barrier(3)

    def before(e):
        if e.get('rpc') == 'tools/call' and e['session'] not in h.state.live:
            arrived.wait(timeout=7)
        if e.get('rpc') == 'initialize':
            check(gate.wait(7), 'recovery gate not released')

    h.state.before = before
    ids = [h.send('call', label=f'parallel-{i}') for i in range(3)]
    h.state.wait(lambda es: any(e.get('rpc') == 'initialize' for e in es[4:]))
    queued = h.command('startCall', label='queued')
    check(queued['ok'], 'queued call did not start')
    gate.set()
    for i, request in enumerate(ids):
        h.good_result(h.receive(request), f'parallel-{i}')
    h.good_result(h.command('waitCall', request=queued['value']['key']), 'queued')
    check(h.state.initializes == 2, 'concurrent failures caused duplicate initialization')


def delayed_old_404(h):
    expired(h)
    held = threading.Event()
    release = h.gate()

    def before(e):
        if e.get('rpc') == 'tools/call' and e['body']['params']['arguments']['label'] == 'late' and e['session'] not in h.state.live:
            held.set()
            check(release.wait(7), 'late request not released')

    h.state.before = before
    old = h.send('call', label='late')
    check(held.wait(7), 'old request not held')
    h.good_call('recover')
    release.set()
    h.good_result(h.receive(old), 'late')
    h.good_call('still-healthy')
    check(h.state.initializes == 2, 'late old 404 invalidated replacement session')


def delayed_old_header(h):
    h.connect()
    held = threading.Event()
    release = h.gate()

    def before(e):
        if e.get('rpc') == 'tools/list':
            old_id = e['session']
            held.set()
            check(release.wait(7), 'old response not released')
            return 200, {'MCP-Session-Id': old_id}, {'jsonrpc': '2.0', 'id': e['body']['id'], 'result': {'tools': []}}

    h.state.before = before
    old = h.send('list')
    check(held.wait(7), 'old request not held')
    h.state.expire()
    h.good_call('recover')
    release.set()
    check(h.receive(old)['ok'], 'valid earlier response lost')
    h.good_call('healthy')
    check(h.state.initializes == 2, 'old session header overwrote replacement session')


def delayed_success_is_not_replayed(h):
    """A successful old-session POST may arrive after another call recovers."""
    h.connect()
    for label in ('committed-side-effect-a', 'committed-side-effect-b'):
        held = threading.Event()
        release = h.gate()

        def before(event):
            if (event.get('rpc') == 'tools/call'
                    and event['body']['params']['arguments']['label'] == label
                    and not held.is_set()):
                # Commit the tool effect before delaying its successful response.
                h.state.executions.append(label)
                held.set()
                check(release.wait(7), 'successful response not released')
                result = {'content': [{'type': 'text', 'text': f'{h.state.token}:{label}'}]}
                return 200, {'MCP-Session-Id': event['session']}, {
                    'jsonrpc': '2.0', 'id': event['body']['id'], 'result': result}

        h.state.before = before
        old = h.send('call', label=label)
        check(held.wait(7), 'successful request not held')
        h.state.expire()
        h.good_call(f'recover-{label}')
        release.set()
        h.good_result(h.receive(old), label)
        h.good_call(f'healthy-{label}')
    check(h.state.initializes == 3, 'successful late responses started extra handshakes')


def rejected_without_session(h):
    h.state.before = lambda e: (404, {}, {'error': 'wrong endpoint'})
    check(not h.command('connect', url=h.url, token=h.state.token)['ok'], 'sessionless 404 succeeded')
    check(len([e for e in h.state.events if e.get('rpc') == 'initialize']) == 1, 'initial 404 started recovery loop')


def retry_bound(h):
    expired(h)
    h.state.before = lambda e: (404, {}, {}) if e.get('rpc') == 'tools/call' else None
    result = h.command('call', label='never')
    check(not result['ok'], 'permanent 404 unexpectedly succeeded')
    check(h.state.initializes == 2, 'retry 404 triggered repeated recovery')
    check(len([e for e in h.state.events if e.get('rpc') == 'tools/call']) == 3, 'request retry was not bounded to one')


def failure_fanout(h, stage):
    expired(h)
    arrived = threading.Barrier(3)

    def before(e):
        if e.get('rpc') == 'tools/call' and e['session'] not in h.state.live:
            arrived.wait(timeout=7)
        if e.get('rpc') == stage:
            return 503, {}, {'error': 'recovery unavailable'}

    h.state.before = before
    ids = [h.send('call', label=f'failed-{i}') for i in range(3)]
    for request in ids:
        check(not h.receive(request)['ok'], 'failed recovery accepted a call')
    check(len([e for e in h.state.events if e.get('rpc') == 'initialize']) == 2, 'failed handshake repeated per waiter')


def cancellation(h, mode):
    expired(h)
    gate = h.gate()
    entered = threading.Event()

    def before(e):
        if e.get('rpc') == 'initialize':
            entered.set()
            check(gate.wait(7), 'handshake gate not released')

    h.state.before = before
    request = h.send('call', label='discarded', timeout=1000 if mode == 'timeout' else 5000)
    check(entered.wait(7), 'recovery did not start')
    survivor = h.command('startCall', label='survivor') if mode != 'close' else None
    if mode == 'abort':
        h.command('abort', request=request)
    elif mode == 'close':
        check(h.command('close')['ok'], 'close did not settle')
    check(not h.receive(request)['ok'], 'cancelled request succeeded')
    gate.set()
    if survivor is not None:
        check(survivor['ok'], 'surviving waiter did not start')
        h.good_result(h.command('waitCall', request=survivor['value']['key']), 'survivor')
    else:
        check(not h.command('call', label='after-close')['ok'], 'closed client reopened')
    check('discarded' not in h.state.executions, 'cancelled call executed after recovery')


def pagination(h):
    expired(h)
    check(not h.command('list', cursor='old-session-cursor')['ok'], 'expired cursor silently replayed')
    check(len([e for e in h.state.events if e.get('rpc') == 'tools/list']) == 1, 'cursor was sent to replacement session')
    h.good_call('after-cursor')
    check(h.state.initializes == 2, 'pagination did not leave client recovered')


def notification_first(h):
    expired(h)
    check(not h.command('notify')['ok'], 'expired notification silently replayed')
    h.good_call('after-notification')
    notifications = [e for e in h.state.events if e.get('rpc') == 'notifications/roots/list_changed']
    check(len(notifications) == 1, 'old notification was replayed')
    check(h.state.initializes == 2, 'notification expiry left client stuck')


def renegotiation(h, unsupported=False):
    expired(h)
    h.state.protocol_version = 'unsupported-version' if unsupported else '2025-06-18'
    if unsupported:
        check(not h.command('call', label='unsupported')['ok'], 'unsupported handshake accepted')
        check('unsupported' not in h.state.executions, 'tool executed after invalid handshake')
    else:
        h.good_call('renegotiated')
        events = [e for e in h.state.events if (e.get('session') or '').startswith('2-')]
        check(events and all(e['headers'].get('mcp-protocol-version') == '2025-06-18' for e in events), 'new negotiated version was not used in HTTP headers')


def resumed_session(h):
    h.connect()
    sid = h.command('info')['value']['session']
    h.command('close')
    result = h.command('connect', url=h.url, token=h.state.token, session=sid)
    check(result['ok'], 'could not resume existing session')
    h.state.expire()
    h.good_call('after-resume-expiry')
    check(h.state.initializes == 2, 'resumed transport could not recover')


def no_false_recovery(h, mode):
    h.connect()

    def before(e):
        if e.get('rpc') != 'tools/call':
            return None
        if mode == 'rpc':
            return 200, {}, {'jsonrpc': '2.0', 'id': e['body']['id'], 'error': {'code': -32602, 'message': 'invalid tool input'}}
        if mode == 'poison':
            return 500, {'MCP-Session-Id': 'poison-session'}, {}
        if mode == 'disconnect':
            h.state.executions.append(e['body']['params']['arguments']['label'])
            return 0, {}, None
        return int(mode), {}, {}

    h.state.before = before
    check(not h.command('call', label='rejected')['ok'], 'error unexpectedly succeeded')
    check(h.state.initializes == 1, 'ordinary error caused session recovery')
    h.state.before = lambda e: None
    h.good_call('after-error')
    check(h.state.initializes == 1, 'error response poisoned session state')
    if mode == 'disconnect':
        check(h.state.executions.count('rejected') == 1, 'ambiguous network failure replayed a side effect')


def healthy(h, stateless=False):
    h.state.stateless = stateless
    h.connect()
    for label in ('first', 'second'):
        h.good_call(label)
    check(h.state.initializes == 1, 'healthy server triggered recovery')


def get_recovery(h, repeat=False):
    h.state.get_404 = 50 if repeat else 1
    h.connect()
    h.state.wait(lambda es: len([e for e in es if e.get('rpc') == 'initialize']) >= 2)
    if not repeat:
        h.good_call('after-get-expiry')
        check(h.state.initializes == 2, 'GET recovery repeated handshake')
    else:
        h.state.wait(lambda es: len([e for e in es if e.get('http') == 'GET']) >= 2)
        check(h.command('waitError')['ok'], 'fresh GET failure was not reported')
        check(h.state.initializes <= 2, 'repeated standalone GET 404 caused a recovery loop')
    check(all('last-event-id' not in e.get('headers', {}) for e in h.state.events if e.get('http') == 'GET'), 'replacement GET reused old SSE cursor')


def direct(h):
    result = h.command('direct', url=h.url, session='expired-direct-session')
    check(result['ok'] and result['value']['session'] is None, 'direct transport retained rejected session ID')
    check(h.state.initializes == 0, 'transport negotiated without Client owner')


def sse_generation(h):
    first = Stream(initial=b'id: old-session-cursor\ndata:\n\n')
    late = Stream(initial=notification('stale-session-message'))
    late.release.set()
    current = Stream(tail=notification('current-session-message'))
    reconnect_started = threading.Event()
    release_reconnect = h.gate()
    old_gets = 0

    def before(e):
        nonlocal old_gets
        if e.get('http') != 'GET':
            return None
        if (e.get('session') or '').startswith('1-'):
            old_gets += 1
            if old_gets == 1:
                return 200, {}, first
            check(e['headers'].get('last-event-id') == 'old-session-cursor', 'old stream was not legally resumable')
            reconnect_started.set()
            check(release_reconnect.wait(7), 'old reconnect not released')
            return 200, {}, late
        return 200, {}, current

    h.state.before = before
    h.connect()
    check(first.entered.wait(7), 'standalone stream did not open')
    h.state.expire()
    first.release.set()
    check(reconnect_started.wait(7), 'old reconnect did not enter controlled window')
    h.good_call('recover-with-old-get-in-flight')
    check(current.entered.wait(7), 'replacement stream did not open')
    release_reconnect.set()
    check(late.finished.wait(7), 'old stream was not released')
    current.release.set()
    result = h.command('waitNotification', marker='current-session-message')
    check(result['ok'], 'current session notification not received')
    markers = [n.get('params', {}).get('marker') for n in h.command('info')['value']['notifications']]
    check('current-session-message' in markers and 'stale-session-message' not in markers, 'old stream delivered into replacement session')
    new_gets = [e for e in h.state.events if e.get('http') == 'GET' and (e.get('session') or '').startswith('2-')]
    check(new_gets and all('last-event-id' not in e['headers'] for e in new_gets), 'old SSE cursor crossed sessions')
    check(h.state.initializes == 2, 'old reconnect caused another handshake')


CASES = {
    'recover_and_refresh_metadata': recovery,
    'concurrent_failures_and_queued_call': concurrent,
    'delayed_old_404': delayed_old_404,
    'delayed_old_session_header': delayed_old_header,
    'delayed_success_is_not_replayed': delayed_success_is_not_replayed,
    'sessionless_404_is_not_recovery': rejected_without_session,
    'request_retry_is_bounded': retry_bound,
    'initialize_failure_fans_out': lambda h: failure_fanout(h, 'initialize'),
    'initialized_failure_fans_out': lambda h: failure_fanout(h, 'notifications/initialized'),
    'cancel_one_waiter': lambda h: cancellation(h, 'abort'),
    'timeout_one_waiter': lambda h: cancellation(h, 'timeout'),
    'close_during_handshake': lambda h: cancellation(h, 'close'),
    'expired_cursor_is_not_replayed': pagination,
    'notification_can_observe_expiry_first': notification_first,
    'resumed_session_can_recover': resumed_session,
    'recovery_updates_protocol_header': renegotiation,
    'unsupported_recovery_version_fails': lambda h: renegotiation(h, True),
    'http_400_is_not_recovery': lambda h: no_false_recovery(h, '400'),
    'http_401_is_not_recovery': lambda h: no_false_recovery(h, '401'),
    'http_503_is_not_recovery': lambda h: no_false_recovery(h, '503'),
    'jsonrpc_error_is_not_recovery': lambda h: no_false_recovery(h, 'rpc'),
    'error_header_cannot_poison_session': lambda h: no_false_recovery(h, 'poison'),
    'ambiguous_disconnect_is_not_replayed': lambda h: no_false_recovery(h, 'disconnect'),
    'healthy_stateful': healthy,
    'healthy_stateless': lambda h: healthy(h, True),
    'standalone_get_404_recovers': get_recovery,
    'standalone_get_404_is_bounded': lambda h: get_recovery(h, True),
    'direct_transport_clears_expired_session': direct,
    'sse_reconnect_cannot_cross_sessions': sse_generation,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sdk', required=True)
    parser.add_argument('--node', default='node')
    parser.add_argument('--user')
    parser.add_argument('--driver')
    parser.add_argument('--output', required=True)
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--fail-fast', action='store_true', help='stop after a definitive behavioral failure')
    args = parser.parse_args()
    results = []
    for name, case in CASES.items():
        if args.case and name != args.case:
            continue
        h = Harness(args.sdk, args.node, args.user, args.driver)
        record = {'name': name, 'passed': False}
        try:
            case(h)
            record['passed'] = True
        except Exception:
            record['error'] = traceback.format_exc()
        finally:
            try:
                h.close()
            except Exception:
                record['passed'] = False
                record['cleanup_error'] = traceback.format_exc()
            record['wire'] = h.state.events
        results.append(record)
        print(f'{name}: {"PASS" if record["passed"] else "FAIL"}', flush=True)
        if not record['passed']:
            print(record.get('error', record.get('cleanup_error', '')), flush=True)
            if args.fail_fast:
                break
    pathlib.Path(args.output).write_text(json.dumps({'results': results}, indent=2) + '\n')
    return 0 if results and all(r['passed'] for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
