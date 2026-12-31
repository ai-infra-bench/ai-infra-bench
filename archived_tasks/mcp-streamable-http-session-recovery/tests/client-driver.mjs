// Executed as an unprivileged child. The Python supervisor owns the HTTP server
// and checks its wire transcript independently of this child's reports.
import { createInterface } from 'node:readline';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const root = resolve(process.argv[2]);
const { Client } = await import(pathToFileURL(resolve(root, 'dist/esm/client/index.js')));
const { StreamableHTTPClientTransport } = await import(pathToFileURL(resolve(root, 'dist/esm/client/streamableHttp.js')));
let client;
let transport;
let observedErrors = [];
let errorWaiters = [];
let notifications = [];
let notificationWaiters = [];
const controllers = new Map();
const pendingCalls = new Map();
const reply = (id, value) => process.stdout.write(JSON.stringify({ id, ...value }) + '\n');
async function dispatch(c) {
    switch (c.op) {
        case 'connect':
            client = new Client({ name: 'recovery-contract-client', version: '1.0.0' }, { capabilities: { roots: { listChanged: true } } });
            observedErrors = [];
            errorWaiters = [];
            notifications = [];
            notificationWaiters = [];
            client.fallbackNotificationHandler = message => {
                notifications.push(message);
                for (const waiter of notificationWaiters.splice(0)) waiter(notifications);
            };
            client.onerror = error => {
                observedErrors.push(String(error));
                for (const resolve of errorWaiters.splice(0)) resolve(observedErrors);
            };
            client.onclose = () => client.onerror(new Error('Connection closed'));
            transport = new StreamableHTTPClientTransport(new URL(c.url), {
                requestInit: { headers: { 'x-contract-token': c.token } },
                sessionId: c.session,
                reconnectionOptions: { initialReconnectionDelay: 10, maxReconnectionDelay: 20, reconnectionDelayGrowFactor: 1, maxRetries: 2 }
            });
            await client.connect(transport, { timeout: 5000 });
            return { session: transport.sessionId };
        case 'direct':
            transport = new StreamableHTTPClientTransport(new URL(c.url), { sessionId: c.session });
            await transport.start();
            try { await transport.send({ jsonrpc: '2.0', id: 77, method: 'tools/list' }); }
            catch (error) { return { session: transport.sessionId ?? null, error: String(error) }; }
            return { session: transport.sessionId ?? null };
        case 'call':
        case 'startCall': {
            const controller = new AbortController();
            controllers.set(c.id, controller);
            const operation = (async () => {
                try {
                    return await client.callTool({ name: 'echo', arguments: { label: c.label } }, undefined,
                        { signal: controller.signal, timeout: c.timeout ?? 5000 });
                } finally { controllers.delete(c.id); }
            })();
            if (c.op === 'startCall') {
                operation.catch(() => {});
                pendingCalls.set(c.id, operation);
                return { key: c.id };
            }
            return operation;
        }
        case 'waitCall': return await pendingCalls.get(c.request);
        case 'list': return await client.listTools(c.cursor === undefined ? undefined : { cursor: c.cursor }, { timeout: 5000 });
        case 'notify': return await client.notification({ method: 'notifications/roots/list_changed' });
        case 'abort': controllers.get(c.request)?.abort('cancelled by contract client'); return null;
        case 'close': await (client ?? transport).close(); return null;
        case 'waitError': return observedErrors.length ? observedErrors : new Promise(resolve => errorWaiters.push(resolve));
        case 'waitNotification': return notifications.some(n => n.params?.marker === c.marker) ? notifications : new Promise(resolve => notificationWaiters.push(resolve));
        case 'info': return { info: client.getServerVersion(), capabilities: client.getServerCapabilities(), instructions: client.getInstructions(), session: transport.sessionId, notifications };
        default: throw new Error(`Unknown operation: ${c.op}`);
    }
}
createInterface({ input: process.stdin }).on('line', (line) => {
    const command = JSON.parse(line);
    dispatch(command).then(value => reply(command.id, { ok: true, value }),
        error => reply(command.id, { ok: false, error: String(error), code: error.code }));
});
