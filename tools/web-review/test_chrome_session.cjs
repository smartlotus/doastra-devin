const assert = require('node:assert/strict');
const {EventEmitter} = require('node:events');
const fs = require('node:fs'); const path = require('node:path');
const {startSession, adoptSession, waitForSession, assertNewDelivery, reserveDeliveryAttempt, validate} = require('./chrome_session.cjs');
const endpoint = 'ws://127.0.0.1:9222/devtools/browser/test';
class FakeSocket extends EventEmitter {
  static instances = [];
  constructor(url, protocols, options) {super(); this.readyState = 0; this.options = options;
    this.sent = []; this._socket = {setKeepAlive: () => {this.keepAlive = true;}};
    FakeSocket.instances.push(this);}
  connect() {this.readyState = 1; this.emit('open');}
  send(text) {const m = JSON.parse(text); this.sent.push(m);
    let result;
    if (m.method === 'Browser.getVersion') result = {product: 'Chrome/fixture'};
    else if (m.method === 'Target.getTargets') result = {targetInfos: [
      {type: 'page', targetId: 'wanted', url: this.url},
      {type: 'page', targetId: 'discarded', url: 'https://example.invalid/ignored'}]};
    else if (m.method === 'Target.attachToTarget') {assert.equal(m.params.targetId, 'wanted'); result = {sessionId: 'selected'};}
    else if (m.method === 'Runtime.evaluate') result = {result: {value: m.params.expression === 'location.href' ? this.url : 2}};
    else return;
    setImmediate(() => this.emit('message', Buffer.from(JSON.stringify({id: m.id, result}))));
  }
  terminate() {this.readyState = 3; this.emit('close', 1006);}
}
const options = url => ({endpoint, conversationUrl: url, WebSocket: FakeSocket,
  userAgent: 'doastra-test', hostAllowsCDP: true, permissionTimeoutMs: 2000});
async function main() {
  assert.throws(() => validate('ws://example.com:9222/devtools/browser/test', 'https://chatgpt.com/c/test'), /loopback/);
  assert.throws(() => validate(endpoint, 'https://chatgpt.com/c/test?secret=x'), /exact/);
  assert.throws(() => startSession({...options('https://chatgpt.com/c/test'), hostAllowsCDP: false}), /authorization/);
  const url = 'https://chatgpt.com/c/session-fixture';
  const h = startSession(options(url)); const socket = FakeSocket.instances.at(-1); socket.url = url;
  assert.equal(startSession(options(url)), h, 'A pending user approval reuses the same socket/request');
  assert.equal((await waitForSession(h, 0)).status, 'pending'); socket.connect();
  assert.equal((await waitForSession(h, 1000)).status, 'ready');
  assert.equal(startSession(options(url)), h, 'Ready session is retained between tool calls');
  assert.ok(socket.keepAlive);
  assert.deepEqual(socket.sent.filter(x => x.method.startsWith('Target.')).map(x => x.method),
    ['Target.getTargets', 'Target.attachToTarget'], 'Never globally auto-attach or initialize discarded tabs');
  assert.equal(socket.sent.find(x => x.method === 'Target.attachToTarget').params.targetId, 'wanted');
  assert.equal(await h.page.evaluate('1+1'), 2);
  socket.url = 'https://chatgpt.com/c/moved';
  await assert.rejects(h.page.health(), /navigated/); socket.url = url;
  assert.throws(() => h.channel.request('Browser.close'), /outside/);
}

async function remaining() {
  const url = 'https://chatgpt.com/c/second-fixture'; const h = startSession(options(url));
  const socket = FakeSocket.instances.at(-1);socket.url = url;socket.connect();await h.promise;
  await assert.rejects(waitForSession(h, Infinity), /sixty/);
  assert.throws(() => startSession({...options(url), endpoint: endpoint + '-new'}), /Endpoint changed/);
  socket.terminate();assert.ok(h.page.isClosed());
  assert.equal((await waitForSession(h, 0)).status, 'disconnected', 'Do not report stale ready after socket closure');
  assert.throws(() => startSession(options(url)), /explicit/);
  const retry = startSession({...options(url), retry: true});const next = FakeSocket.instances.at(-1);next.url = url;next.connect();await retry.promise;
  assert.notEqual(retry, h);next.terminate();
  const timed = startSession({...options('https://chatgpt.com/c/timeout-fixture'), permissionTimeoutMs: 2});
  assert.equal((await waitForSession(timed, 100)).status, 'failed');
  assert.match(timed.error, /NOT established/);
  assert.throws(() => assertNewDelivery('x', 'task', true), /already/);
  const runtimeRoot = path.resolve(__dirname, '../../.runtime');fs.mkdirSync(runtimeRoot, {recursive: true});
  const temp = fs.mkdtempSync(path.join(runtimeRoot, 'chrome-session-test-'));const packet = path.join(temp, 'test_task');fs.mkdirSync(packet);
  try {
    const input = path.join(packet, 'input.txt');fs.writeFileSync(input, 'fixture');
    const root = path.resolve(__dirname, '../..');
    fs.writeFileSync(path.join(packet, 'manifest.json'), JSON.stringify({task_id: 'test_task', workspace: 'doastraforgpt',
      inputs: [{path: path.relative(root, input), sha256: require('node:crypto').createHash('sha256').update('fixture').digest('hex')}]}));
    const proof = {endpoint, conversationUrl: url, actualAppTokenSelected: true,
      inputManifestVerified: true, modelObserved: 'fixture', visibleTaskAlreadyPresent: false};
    reserveDeliveryAttempt(packet, 'test_task', proof);
    assert.throws(() => reserveDeliveryAttempt(packet, 'test_task', proof), /already/);
    assert.equal(JSON.parse(fs.readFileSync(path.join(packet, 'DELIVERY_ATTEMPT.json'))).automaticResend, false);
    const stale = path.join(temp, 'stale_task');fs.mkdirSync(stale);
    const oldManifest = JSON.parse(fs.readFileSync(path.join(packet, 'manifest.json')));
    fs.writeFileSync(path.join(stale, 'manifest.json'), JSON.stringify({...oldManifest, task_id: 'stale_task'}));
    fs.writeFileSync(input, 'changed');
    assert.throws(() => reserveDeliveryAttempt(stale, 'stale_task', proof), /Input changed/);
    assert.equal(fs.existsSync(path.join(stale, 'DELIVERY_ATTEMPT.json')), false);
  } finally {
    const target = fs.realpathSync(temp);
    assert.ok(target.startsWith(fs.realpathSync(runtimeRoot) + path.sep));
    fs.rmSync(target, {recursive: true});
  }
  // All remaining sockets owned by this fixture are explicitly closed.
  for (const socket of FakeSocket.instances) if (socket.readyState !== 3) socket.terminate();
}
main().then(remaining).then(() => process.stdout.write('CHROME SESSION FIXTURES PASS\n')).catch(error => {
  for (const socket of FakeSocket.instances) if (socket.readyState !== 3) socket.terminate();
  process.stderr.write(String(error.stack || error) + '\n');process.exitCode = 1;
});
