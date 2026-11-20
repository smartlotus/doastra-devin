// Browser-level CDP bridge for the user's Chrome (remote debugging port).
// Reads one JSON request per stdin line: {id, method, params, sessionId}
// Writes one JSON response per stdout line: {id, result} or {id, error}.
// The bridge holds no Kaggle knowledge and never reads cookies; pages act
// with their own logged-in session. Exit codes: 0 clean, 1 connection error.
'use strict';
const fs = require('fs'), readline = require('readline');
const PORT_FILE = 'C:/Users/28389/AppData/Local/Google/Chrome/User Data/DevToolsActivePort';
let lines;
try { lines = fs.readFileSync(PORT_FILE, 'utf8').trim().split(/\r?\n/); }
catch (e) { process.stdout.write(JSON.stringify({ fatal: 'DevToolsActivePort missing' }) + '\n'); process.exit(1); }
const ws = new WebSocket('ws://127.0.0.1:' + lines[0] + lines[1]);
let n = 0; const pending = new Map(); let lastError = null; let stdinClosed = false; let wsClosed = false;
ws.onclose = () => { wsClosed = true; process.exit(0); };
function maybeExit() {
  if (stdinClosed && pending.size === 0 && !wsClosed) {
    try { ws.close(1000, 'bridge done'); } catch (e) { process.exit(0); }
    // Give the WebSocket close handshake time to reach Chrome before exiting;
    // exiting too fast leaves a half-open client that blocks later connections.
    setTimeout(() => process.exit(0), 3000).unref();
  }
}
ws.onerror = () => {
  lastError = 'browser websocket closed or unreachable';
  for (const [id, v] of pending) { clearTimeout(v.timer); v.reject(Error(lastError)); }
  process.exit(1);
};
function call(method, params = {}, sessionId) {
  return new Promise((resolve, reject) => {
    const id = ++n;
    const timer = setTimeout(() => { pending.delete(id); reject(Error('CDP timeout: ' + method)); maybeExit(); }, 60000);
    pending.set(id, { resolve, reject, timer });
    ws.send(JSON.stringify({ id, method, params, sessionId }));
  });
}
ws.onmessage = e => {
  const r = JSON.parse(e.data), v = pending.get(r.id);
  if (v) { clearTimeout(v.timer); pending.delete(r.id); r.error ? v.reject(r.error) : v.resolve(r.result); maybeExit(); }
};
ws.onopen = () => {
  const rl = readline.createInterface({ input: process.stdin });
  rl.on('line', async line => {
    let req;
    try { req = JSON.parse(line); } catch (e) { process.stdout.write(JSON.stringify({ id: null, error: 'bad json' }) + '\n'); return; }
    try {
      const result = await call(req.method, req.params || {}, req.sessionId);
      process.stdout.write(JSON.stringify({ id: req.id, result }) + '\n');
    } catch (e) {
      process.stdout.write(JSON.stringify({ id: req.id, error: String(e && e.message || e) }) + '\n');
    }
    maybeExit();
  });
  rl.on('close', () => { stdinClosed = true; maybeExit(); });
};
setTimeout(() => { if (ws.readyState !== 1) { process.stdout.write(JSON.stringify({ fatal: 'bridge connect timeout' }) + '\n'); process.exit(1); } }, 180000).unref();
