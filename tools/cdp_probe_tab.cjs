// One-shot probe: open a fresh Kaggle tab through tools/cdp_bridge.cjs,
// verify page-context auth against a private kernel, hunt for embedded
// kernelSessionId, then close the tab. Read-only; creates no state.
'use strict';
const { spawn } = require('child_process');
const bridge = spawn(process.execPath, [require('path').join(__dirname, 'cdp_bridge.cjs')], { stdio: ['pipe', 'pipe', 'inherit'] });
let buf = ''; const waiters = new Map(); let nextId = 0;
bridge.stdout.on('data', d => {
  buf += d.toString();
  let i;
  while ((i = buf.indexOf('\n')) >= 0) {
    const line = buf.slice(0, i); buf = buf.slice(i + 1);
    if (!line.trim()) continue;
    const msg = JSON.parse(line);
    const w = waiters.get(msg.id);
    if (w) { waiters.delete(msg.id); msg.error ? w.reject(Error(msg.error)) : w.resolve(msg.result); }
  }
});
function call(method, params, sessionId) {
  return new Promise((resolve, reject) => {
    const id = ++nextId; waiters.set(id, { resolve, reject });
    bridge.stdin.write(JSON.stringify({ id, method, params, sessionId }) + '\n');
  });
}
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function evaluate(sid, expression, awaitPromise) {
  const r = await call('Runtime.evaluate', { expression, awaitPromise: !!awaitPromise, returnByValue: true }, sid);
  if (r.exceptionDetails) throw Error('page exception: ' + JSON.stringify(r.exceptionDetails.exception || {}).slice(0, 300));
  return r.result && r.result.value;
}
(async () => {
  const target = await call('Target.createTarget', { url: 'https://www.kaggle.com/code/lotus30/act-formal36-expanded-036/log' });
  const tid = target.targetId;
  try {
    const { sessionId } = await call('Target.attachToTarget', { targetId: tid, flatten: true });
    let auth = null, html = '';
    for (let i = 0; i < 40; i++) {
      await sleep(1500);
      try {
        html = await evaluate(sessionId, 'document.documentElement.outerHTML.length');
        auth = await evaluate(sessionId, `(async()=>{const r=await fetch('/api/v1/kernels/status?userName=lotus30&kernelSlug=act-formal36-expanded-036',{credentials:'include'});return JSON.stringify({http:r.status,body:(await r.text()).slice(0,160)});})()`, true);
        if (auth) break;
      } catch (e) { /* page still loading */ }
    }
    const sessionIds = await evaluate(sessionId, `(() => { const m = document.documentElement.outerHTML.match(/"kernelSessionId"\\s*:\\s*\\d+/g) || []; return JSON.stringify(m.slice(0,5)); })()`);
    console.log(JSON.stringify({ fresh_tab: tid, html_len: html, auth_probe: JSON.parse(auth || 'null'), embedded_kernel_session_ids: JSON.parse(sessionIds || '[]') }, null, 1));
  } finally {
    try { await call('Target.closeTarget', { targetId: tid }); } catch (e) {}
    bridge.stdin.end();
  }
})().catch(e => { console.log(JSON.stringify({ error: String(e && e.message || e) })); bridge.kill(); process.exitCode = 1; });
