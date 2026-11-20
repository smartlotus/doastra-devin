/* One retained CDP socket, one explicitly requested existing ChatGPT target.
 * No browser launch, global auto-attach, credentials, model selection or resend.
 */
const STORE = Symbol.for('doastra.web-review.chrome-sessions.v1');
const sessions = globalThis[STORE] ||= new Map();
const ALLOWED = new Set(['Browser.getVersion', 'Target.getTargets', 'Target.attachToTarget',
  'Runtime.evaluate', 'Input.insertText', 'Input.dispatchKeyEvent']);

function validate(endpoint, conversationUrl) {
  const ws = new URL(endpoint);
  if (ws.protocol !== 'ws:' || !['127.0.0.1', 'localhost', '[::1]'].includes(ws.hostname)
      || !ws.port || ws.username || ws.password || ws.search || ws.hash
      || !/^\/devtools\/browser(?:\/[a-zA-Z0-9-]+)?$/.test(ws.pathname))
    throw new Error('Only the currently verified loopback Chrome CDP endpoint is allowed');
  const page = new URL(conversationUrl);
  if (page.origin !== 'https://chatgpt.com' || !/^\/c\/[a-zA-Z0-9-]+$/.test(page.pathname)
      || page.username || page.password || page.search || page.hash)
    throw new Error('An exact existing ChatGPT conversation URL is required');
  return page.href;
}

class Channel {
  constructor({endpoint, WebSocket, userAgent, permissionTimeoutMs = 600000, commandTimeoutMs = 15000}) {
    if (typeof WebSocket !== 'function' || !userAgent || /[\r\n]/.test(userAgent))
      throw new Error('Supply the installed WebSocket implementation and an honest tool User-Agent');
    if (!Number.isFinite(permissionTimeoutMs) || permissionTimeoutMs < 1 || permissionTimeoutMs > 900000)
      throw new Error('Permission/upgrade wait must be bounded to fifteen minutes');
    if (!Number.isFinite(commandTimeoutMs) || commandTimeoutMs < 1 || commandTimeoutMs > 60000)
      throw new Error('Ordinary command waits must be bounded to sixty seconds');
    this.status = 'permission_or_upgrade_pending'; this.endpoint = endpoint;
    this.startedUtc = new Date().toISOString(); this.trace = []; this.pending = new Map(); this.nextId = 1;
    this.commandTimeoutMs = commandTimeoutMs;
    this.socket = new WebSocket(endpoint, [], {headers: {'User-Agent': userAgent},
      perMessageDeflate: false, handshakeTimeout: permissionTimeoutMs, maxPayload: 32 * 1024 * 1024});
    this.open = new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.status = 'upgrade_timeout';
        reject(new Error('Upgrade wait expired; permission denial is NOT established'));
        this.socket.terminate();
      }, permissionTimeoutMs);
      this.socket.once('open', () => {
        clearTimeout(timer); this.status = 'transport_open';
        this.socket._socket?.setKeepAlive?.(true, 60000); // TCP liveness, not webpage polling.
        resolve();
      });
      this.socket.once('error', error => {clearTimeout(timer); this.status = 'transport_error'; reject(error);});
      this.socket.once('close', () => {clearTimeout(timer); reject(new Error('Socket closed before/after upgrade'));});
    });
    this.socket.on('message', raw => {
      let message;
      try {message = JSON.parse(raw.toString());} catch {return;}
      const entry = this.pending.get(message.id);
      if (!entry) return;
      this.pending.delete(message.id); clearTimeout(entry.timer);
      this.record({kind: 'response', method: entry.method, id: message.id, error: message.error?.message});
      message.error ? entry.reject(new Error(message.error.message)) : entry.resolve(message.result);
    });
    this.socket.on('close', code => {
      this.closed = true; this.closeCode = code; this.status = 'disconnected';
      for (const entry of this.pending.values()) {clearTimeout(entry.timer); entry.reject(new Error('CDP disconnected'));}
      this.pending.clear();
    });
    this.socket.on('error', () => {}); // open/request promises carry the actual failure.
  }
  record(value) {this.trace.push({...value, at: new Date().toISOString()}); if (this.trace.length > 200) this.trace.shift();}
  request(method, params = {}, sessionId, timeoutMs = this.commandTimeoutMs) {
    if (!ALLOWED.has(method)) throw new Error('Command outside the scoped review transport');
    if (this.closed || this.socket.readyState !== 1) return Promise.reject(new Error('No live CDP socket'));
    if (!Number.isFinite(timeoutMs) || timeoutMs < 1 || timeoutMs > 3660000) throw new Error('Finite CDP deadline required');
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {this.pending.delete(id); reject(new Error('CDP command timeout: ' + method));}, timeoutMs);
      this.pending.set(id, {resolve, reject, timer, method}); this.record({kind: 'send', method, id});
      try {this.socket.send(JSON.stringify({id, method, params, ...(sessionId ? {sessionId} : {})}));}
      catch (error) {clearTimeout(timer); this.pending.delete(id); reject(error);}
    });
  }
}

function pageFor(handle, channel, sessionId) {
  return {
    url: () => handle.conversationUrl,
    isClosed: () => !!channel.closed || channel.socket.readyState !== 1,
    async evaluate(expression, arg, {timeoutMs = 15000} = {}) {
      const code = typeof expression === 'function'
        ? '(' + expression.toString() + ')(' + (arg === undefined ? 'undefined' : JSON.stringify(arg)) + ')'
        : expression;
      const result = await channel.request('Runtime.evaluate',
        {expression: code, awaitPromise: true, returnByValue: true}, sessionId, timeoutMs);
      if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
      return result.result?.value;
    },
    // The existing watcher uses a long page Promise; host RPC waits remain short.
    forCompletionWatch(timeoutMs = 3660000) {
      return {evaluate: (expr, arg) => this.evaluate(expr, arg, {timeoutMs})};
    },
    async health() {
      const version = await channel.request('Browser.getVersion', {}, undefined, 15000);
      const url = await this.evaluate('location.href');
      if (url !== handle.conversationUrl) throw new Error('Target navigated; do not operate or resend');
      return {status: 'live_target_verified', product: version.product, url};
    },
    async insertText(text) {
      await this.health();
      return channel.request('Input.insertText', {text}, sessionId);
    },
    async key(key, {code = key, modifiers = 0} = {}) {
      await this.health();
      await channel.request('Input.dispatchKeyEvent', {type: 'keyDown', key, code, modifiers}, sessionId);
      return channel.request('Input.dispatchKeyEvent', {type: 'keyUp', key, code, modifiers}, sessionId);
    }
  };
}

async function bind(handle, channel, suppliedSessionId) {
  handle.phase = 'browser_protocol';
  const version = await channel.request('Browser.getVersion', {}, undefined, 15000);
  handle.product = version.product;
  let sessionId = suppliedSessionId;
  if (!sessionId) {
    handle.phase = 'target_lookup';
    const result = await channel.request('Target.getTargets', {}, undefined, 15000);
    const matches = result.targetInfos.filter(t => t.type === 'page' && t.url === handle.conversationUrl);
    if (matches.length !== 1) throw new Error('Exact target absent or ambiguous; do not choose another tab');
    handle.targetId = matches[0].targetId;
    handle.phase = 'target_attach';
    sessionId = (await channel.request('Target.attachToTarget', {targetId: handle.targetId, flatten: true}, undefined, 15000)).sessionId;
  }
  handle.sessionId = sessionId; handle.page = pageFor(handle, channel, sessionId);
  handle.phase = 'target_readiness'; await handle.page.health();
  handle.phase = 'ready'; handle.status = 'ready'; handle.readyUtc = new Date().toISOString();
  return handle;
}

function startSession(options) {
  const {endpoint, conversationUrl, hostAllowsCDP, retry = false} = options;
  if (hostAllowsCDP !== true) throw new Error('Host/user CDP authorization must be established before connecting');
  validate(endpoint, conversationUrl);
  const old = sessions.get(conversationUrl);
  if (old && !old.channel.closed && old.channel.socket.readyState !== 3) {
    if (old.endpoint !== endpoint) throw new Error('Endpoint changed while a session is live; diagnose ownership first');
    return old; // Pending, ready, or degraded: never create a parallel request.
  }
  if (old && !retry) throw new Error('Previous session ended; an explicit, user-ready retry is required');
  const channel = new Channel(options);
  const handle = {status: 'pending', phase: 'permission_or_upgrade', endpoint, conversationUrl, channel};
  sessions.set(conversationUrl, handle);
  handle.promise = channel.open.then(() => bind(handle, channel)).catch(error => {
    handle.status = 'failed'; handle.error = String(error.message || error); return handle;
  });
  return handle;
}

function adoptSession({endpoint, conversationUrl, channel, sessionId, hostAllowsCDP}) {
  if (hostAllowsCDP !== true) throw new Error('Existing CDP authorization required');
  validate(endpoint, conversationUrl);
  const old = sessions.get(conversationUrl);
  if (old) throw new Error('Use the retained existing handle; do not replace it');
  if (channel.closed || channel.socket.readyState !== 1 || !sessionId) throw new Error('A live already-attached channel is required');
  channel.socket._socket?.setKeepAlive?.(true, 60000);
  const handle = {status: 'pending', phase: 'adopting', endpoint, conversationUrl, channel, adopted: true};
  sessions.set(conversationUrl, handle);
  handle.promise = bind(handle, channel, sessionId).catch(error => {
    handle.status = 'failed'; handle.error = String(error.message || error); return handle;
  });
  return handle;
}

async function waitForSession(handle, timeoutMs = 45000) {
  if (!Number.isFinite(timeoutMs) || timeoutMs < 0 || timeoutMs > 60000) throw new Error('Host wait capped at sixty seconds');
  let timer;
  try {await Promise.race([handle.promise, new Promise(resolve => {timer = setTimeout(resolve, timeoutMs);})]);}
  finally {clearTimeout(timer);}
  if (handle.status === 'ready' && (handle.channel.closed || handle.channel.socket.readyState !== 1)) {
    handle.status = 'disconnected'; handle.phase = 'connection_ended';
  }
  return {status: handle.status, phase: handle.phase, error: handle.error,
    connected: !handle.channel.closed && handle.channel.socket.readyState === 1};
}

function assertNewDelivery(packetDir, taskId, visibleTaskAlreadyPresent, fs = require('node:fs')) {
  if (!/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$/.test(taskId)) throw new Error('Invalid task ID');
  const path = require('node:path');
  if (visibleTaskAlreadyPresent || ['capture.json', 'DELIVERY_ATTEMPT.json'].some(f => fs.existsSync(path.join(packetDir, f))))
    throw new Error('Task already captured, attempted, or visible; inspect without resending');
}

function reserveDeliveryAttempt(packetDir, taskId, proof) {
  const fs = require('node:fs'); const path = require('node:path');
  const root = path.resolve(__dirname, '../..');
  const directory = path.resolve(packetDir);
  if (!directory.startsWith(root + path.sep) || path.basename(directory) !== taskId)
    throw new Error('Delivery journal must be inside this project task directory');
  validate(proof.endpoint, proof.conversationUrl);
  if (proof.actualAppTokenSelected !== true || proof.inputManifestVerified !== true || !proof.modelObserved)
    throw new Error('Actual app, current input hashes and observed model must be verified before reserving delivery');
  assertNewDelivery(directory, taskId, proof.visibleTaskAlreadyPresent, fs);
  const manifest = JSON.parse(fs.readFileSync(path.join(directory, 'manifest.json'), 'utf8'));
  if (manifest.task_id !== taskId) throw new Error('Delivery task/manifest mismatch');
  if (manifest.workspace !== 'doastraforgpt' || !Array.isArray(manifest.inputs) || !manifest.inputs.length)
    throw new Error('Scoped project inputs are required');
  const crypto = require('node:crypto');
  for (const item of manifest.inputs) {
    const file = fs.realpathSync(path.resolve(root, item.path));
    if (!file.startsWith(root + path.sep)) throw new Error('Input outside the authorized project');
    if (crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex') !== item.sha256)
      throw new Error('Input changed; prepare a new task instead of sending a stale prompt');
  }
  // Exclusive creation also defeats two callers racing after the preflight.
  fs.writeFileSync(path.join(directory, 'DELIVERY_ATTEMPT.json'), JSON.stringify({taskId,
    status: 'reserved_before_click', observedUtc: new Date().toISOString(), ...proof,
    automaticResend: false}, null, 2) + '\n', {encoding: 'utf8', flag: 'wx'});
}

module.exports = {startSession, adoptSession, waitForSession, assertNewDelivery, reserveDeliveryAttempt, validate};
