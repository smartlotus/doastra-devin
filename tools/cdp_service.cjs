// Persistent Chrome CDP control service with automatic reconnection.
// Chrome's debug port admits one live browser WebSocket and may close it
// after a while; this service transparently reconnects (each new browser
// connection may need a user approval click, so the connect window is long)
// while keeping its local TCP endpoint stable for project clients. Clients
// read .runtime/kaggle_adapter_20261024/cdp_service.json for port+token.
// The service holds no Kaggle logic and never reads cookies.
'use strict';
const fs = require('fs'), net = require('net'), crypto = require('crypto');
const STATE = '.runtime/kaggle_adapter_20261024/cdp_service.json';
let state = { alive: false };
let token = null, server = null, ws = null, callId = 0;
const pending = new Map();
let reconnectTimer = null;

function writeState() { try { fs.writeFileSync(STATE, JSON.stringify(state, null, 1)); } catch (e) {} }

function drainPending(reason) {
  for (const [id, v] of pending) { clearTimeout(v.timer); v.reject(Error(reason)); }
  pending.clear();
}

function call(method, params = {}, sessionId) {
  return new Promise((resolve, reject) => {
    if (!ws || ws.readyState !== 1) { reject(Error('browser websocket down')); return; }
    const id = ++callId;
    const timer = setTimeout(() => { pending.delete(id); reject(Error('CDP timeout: ' + method)); }, 60000);
    pending.set(id, { resolve, reject, timer });
    ws.send(JSON.stringify({ id, method, params, sessionId }));
  });
}

function connect() {
  clearTimeout(reconnectTimer);
  const lines = fs.readFileSync('C:/Users/28389/AppData/Local/Google/Chrome/User Data/DevToolsActivePort', 'utf8').trim().split(/\r?\n/);
  const url = 'ws://127.0.0.1:' + lines[0] + lines[1];
  const socket = new WebSocket(url);
  let settled = false;
  const giveUp = setTimeout(() => { if (!settled) { socket.close(); } }, 180000);
  socket.onopen = () => {
    settled = true; clearTimeout(giveUp);
    ws = socket;
    state = { alive: true, browser_ws: url, reason: null, reconnects: (state.reconnects || 0) + (state.port ? 1 : 0) };
    if (!token) token = crypto.randomBytes(24).toString('hex');
    if (!server) startServer();
    writeState();
  };
  socket.onmessage = e => {
    const r = JSON.parse(e.data), v = pending.get(r.id);
    if (v) { clearTimeout(v.timer); pending.delete(r.id); r.error ? v.reject(r.error) : v.resolve(r.result); }
  };
  socket.onclose = () => {
    if (ws === socket) ws = null;
    drainPending('browser websocket closed');
    if (!settled) clearTimeout(giveUp);
    state = { ...state, alive: false, reason: 'reconnecting after chrome websocket close' };
    writeState();
    reconnectTimer = setTimeout(connect, 5000);
  };
  socket.onerror = () => {};
}

function startServer() {
  server = net.createServer(sock => {
    let buf = '';
    sock.on('data', d => {
      buf += d; let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 1);
        if (!line.trim()) continue;
        let m; try { m = JSON.parse(line); } catch (e) { sock.write(JSON.stringify({ id: null, error: 'bad json' }) + '\n'); continue; }
        if (m.token !== token) { sock.write(JSON.stringify({ id: m.id, error: 'unauthorized' }) + '\n'); continue; }
        call(m.method, m.params || {}, m.sessionId)
          .then(r => sock.write(JSON.stringify({ id: m.id, result: r }) + '\n'))
          .catch(e => sock.write(JSON.stringify({ id: m.id, error: String(e && e.message || e) }) + '\n'));
      }
    });
    sock.on('error', () => {});
  });
  server.on('error', () => { state = { alive: false, reason: 'tcp listen failed' }; writeState(); process.exit(1); });
  server.listen(0, '127.0.0.1', () => {
    state.port = server.address().port;
    state.token = token;
    state.started_utc = new Date().toISOString();
    state.pid = process.pid;
    writeState();
    console.log(JSON.stringify({ service_ready: true, port: state.port }));
    // Traffic keeps the browser connection from being treated as idle.
    setInterval(() => { try { if (ws && ws.readyState === 1) ws.send(JSON.stringify({ id: ++callId, method: 'Target.getTargets' })); } catch (e) {} }, 90000).unref();
  });
}

connect();
