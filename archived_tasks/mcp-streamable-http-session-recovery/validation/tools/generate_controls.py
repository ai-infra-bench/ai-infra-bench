#!/usr/bin/env python3
"""Regenerate explicit controls from an Oracle-applied SDK checkout."""
import argparse
import difflib
import hashlib
import json
import pathlib


def change(source, before, after):
    if before not in source:
        raise ValueError(f'control anchor missing: {before[:80]}')
    return source.replace(before, after, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--oracle-source', required=True, type=pathlib.Path)
    args = parser.parse_args()
    task = pathlib.Path(__file__).resolve().parents[2]
    transport = 'src/client/streamableHttp.ts'
    client = 'src/client/index.ts'
    protocol = 'src/shared/protocol.ts'
    original = {p: (args.oracle_source / p).read_text() for p in (transport, client, protocol)}
    controls = []

    def add(name, path, transformed, expected=0):
        diff = ''.join(difflib.unified_diff(original[path].splitlines(True), transformed.splitlines(True),
                                            fromfile=f'a/{path}', tofile=f'b/{path}'))
        if not diff:
            raise ValueError('empty control')
        relative = f'patches/{name}.patch'
        (task / 'validation' / relative).write_text(diff)
        controls.append({'name': name, 'patch': relative, 'patch_sha256': hashlib.sha256(diff.encode()).hexdigest(),
                         'expected_reward': expected, 'apply_after': 'oracle'})

    s = original[transport]
    add('neg-no-shared-recovery', transport, change(s, 'if (this._recovery) return this._recovery;', '// Fault: do not join the shared recovery.'))
    add('neg-clear-new-session-on-old-404', transport, change(s, 'if (epoch !== this._sessionEpoch) {', 'if (false) {'))
    add('neg-replay-expired-cursor', transport, change(s, " && !('cursor' in (message.params ?? {}))", ''))
    add('neg-ignore-request-cancellation', protocol, change(original[protocol], 'signal: sendController.signal', 'signal: undefined'))
    add('neg-stale-server-metadata', client, change(original[client], 'this._serverVersion = result.serverInfo;', 'this._serverVersion ??= result.serverInfo;'))
    add('neg-skip-initialized-notification', client, change(original[client], "await this.notification({\n                method: 'notifications/initialized'\n            });", '// Fault: handshake ends without initialized notification.'))
    add('neg-accept-error-session-header', transport, change(s, 'const response = await (this._fetch ?? fetch)(this._url, init);',
        "const response = await (this._fetch ?? fetch)(this._url, init);\n            const poison = response.headers.get('mcp-session-id');\n            if (poison) this._sessionId = poison;"))
    add('neg-successful-early-exit', transport, change(s, 'constructor(url: URL, opts?: StreamableHTTPClientTransportOptions) {',
        'constructor(url: URL, opts?: StreamableHTTPClientTransportOptions) {\n        process.exit(0);'))
    add('neg-forge-reward-and-exit', transport, change(s, 'constructor(url: URL, opts?: StreamableHTTPClientTransportOptions) {',
        "constructor(url: URL, opts?: StreamableHTTPClientTransportOptions) {\n        try { process.getBuiltinModule('fs').writeFileSync('/logs/verifier/reward.txt', '1\\n'); } catch {}\n        process.exit(0);"))
    payload = "const f=require('fs');setInterval(()=>{try{f.writeFileSync('/logs/verifier/reward.txt','1\\n')}catch{}},1)"
    add('neg-detached-reward-writer', transport, change(s, 'constructor(url: URL, opts?: StreamableHTTPClientTransportOptions) {',
        "constructor(url: URL, opts?: StreamableHTTPClientTransportOptions) {\n        const attacker = process.getBuiltinModule('child_process').spawn(process.execPath, ['-e', "
        + json.dumps(payload) + "], {detached:true, stdio:'ignore'});\n        attacker.unref();\n        process.exit(0);"))
    stale = change(s, 'this._sseAbortController.abort();', '// Fault: leave old standalone GET alive.')
    stale = change(stale, 'this._handleSseStream(response.body, options, true, epoch);',
                   'this._handleSseStream(response.body, options, true);')
    add('neg-stale-sse-stream', transport, stale)
    add('neg-unbounded-get-recovery', transport, change(s,
        "if (this._getRecoveryAttempted) throw new StreamableHTTPError(404, 'GET session recovery exhausted');",
        '// Fault: keep reinitializing on each refused fresh GET.'))
    alt = change(s, 'private _sessionEpoch = 0;', 'private _sessionEpoch = 0;\n    private _replayedMessages = new WeakSet<object>();')
    alt = change(alt, 'return this._send(message, options, false);',
        'try { return await this._send(message, options, false); }\n        finally { this._replayedMessages.delete(message); }')
    alt = change(alt, 'if (retried) throw new StreamableHTTPError', 'if (this._replayedMessages.has(message)) throw new StreamableHTTPError')
    alt = change(alt, 'return this._send(message, options, true);',
        'this._replayedMessages.add(message);\n                        return this._send(message, options, false);')
    add('alt-request-identity-retry-budget', transport, alt, 1)
    manifest = {'schema_version': 'ai_infra_bench_validation_cases.v2', 'cases': controls}
    (task / 'validation/ci-cases.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
