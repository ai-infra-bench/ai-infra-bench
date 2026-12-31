#!/usr/bin/env node
// Curator diagnostic, not a task verifier. Requires a built MCP SDK checkout.
// Usage: node tasks/mcp-streamable-http-session-recovery/validation/tools/mcp_session_recovery_probe.mjs /path/to/typescript-sdk
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const root = resolve(process.argv[2] ?? '.');
const require = createRequire(resolve(root, 'package.json'));
const express = require('express');
const load = (file) => import(pathToFileURL(resolve(root, 'dist/esm', file)).href);
const { Client } = await load('client/index.js');
const { StreamableHTTPClientTransport } = await load('client/streamableHttp.js');
const { McpServer } = await load('server/mcp.js');
const { StreamableHTTPServerTransport } = await load('server/streamableHttp.js');
const { isInitializeRequest } = await load('types.js');
const sessions = new Map();
const servers = [];
const clients = [];
const wire = [];
const errors = [];
let toolExecutions = 0;
let initializations = 0;

const app = express();
app.use(express.json());
app.all('/mcp', async (req, res) => {
    const id = req.headers['mcp-session-id'];
    const event = { method: req.method, rpc: req.body?.method ?? null, session: id ?? null };
    wire.push(event);
    res.once('finish', () => { event.status = res.statusCode; });
    try {
        if (id && sessions.has(id)) {
            await sessions.get(id).handleRequest(req, res, req.body);
        } else if (!id && req.method === 'POST' && isInitializeRequest(req.body)) {
            initializations += 1;
            const server = new McpServer({ name: 'session-recovery-probe', version: '1.0.0' });
            server.registerTool('counter', { description: 'Return the execution count' }, async () => ({
                content: [{ type: 'text', text: String(++toolExecutions) }]
            }));
            const transport = new StreamableHTTPServerTransport({
                sessionIdGenerator: () => randomUUID(),
                onsessioninitialized: (sessionId) => sessions.set(sessionId, transport)
            });
            servers.push(server);
            await server.connect(transport);
            await transport.handleRequest(req, res, req.body);
        } else {
            res.status(id ? 404 : 400).json({
                jsonrpc: '2.0', id: null,
                error: { code: -32000, message: id ? 'Session not found' : 'Initialize first' }
            });
        }
    } catch (error) {
        errors.push(String(error));
        if (!res.headersSent) res.status(500).end();
        else res.end();
    }
});
const http = createServer(app);
http.listen(0, '127.0.0.1');
await once(http, 'listening');
const endpoint = new URL(`http://127.0.0.1:${http.address().port}/mcp`);

async function connect() {
    const client = new Client({ name: 'recovery-probe-client', version: '1.0.0' });
    const transport = new StreamableHTTPClientTransport(endpoint);
    clients.push(client);
    // GET failures are expected after expiry; the probe records wire behavior.
    client.onerror = () => {};
    await client.connect(transport);
    return { client, transport };
}
const call = (client) => client.callTool({ name: 'counter' }, undefined, { timeout: 5000 });

try {
    const { client, transport } = await connect();
    assert.equal((await call(client)).content[0].text, '1');
    const expiredId = transport.sessionId;
    assert.ok(expiredId);
    const expiredTransport = sessions.get(expiredId);
    sessions.delete(expiredId);
    await expiredTransport.close();

    const attempts = [];
    for (let i = 0; i < 2; i += 1) {
        try {
            await call(client);
            attempts.push({ outcome: 'success' });
        } catch (error) {
            attempts.push({ outcome: 'error', code: error.code, message: error.message });
        }
    }
    const retainedStaleSession = transport.sessionId === expiredId;
    const initializationsBeforeReconnect = initializations;
    await client.close();
    const replacement = await connect();
    const afterReconnect = await call(replacement.client);
    assert.equal(errors.length, 0, JSON.stringify(errors));
    assert.equal(afterReconnect.content[0].text, String(toolExecutions));
    console.log(JSON.stringify({
        sdk: require('./package.json').version,
        attempts, retainedStaleSession, initializationsBeforeReconnect,
        initializationsAfterReconnect: initializations,
        toolExecutions, explicitReconnectSucceeded: true, wire
    }, null, 2));
} finally {
    await Promise.allSettled(clients.map((client) => client.close()));
    await Promise.allSettled(servers.map((server) => server.close()));
    await new Promise((done) => { http.close(done); http.closeAllConnections(); });
}
