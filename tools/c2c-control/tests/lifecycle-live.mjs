import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { runConnection } from "../connection-runtime.mjs";
const workspaceRoot = path.resolve(process.cwd());
if (process.argv[2] !== "--confirm-connection-cycle" || path.basename(workspaceRoot) !== "doastraforgpt")
  throw new Error("This check cycles only the explicitly selected C2C connection");
const state = path.join(workspaceRoot, ".runtime", "c2c-connection");
process.env.C2C_STATE_DIR = state;
const profile = path.dirname(path.dirname(workspaceRoot));
const options = { workspaceRoot, cli: path.join(profile,"codex-with-chatgpt","bin","c2c.js"),
  expectedId:"422414d348a0",expectedBase:"https://c2c-doastraforgpt.doforastra.cc.cd" };
const run = action => runConnection({ ...options, action });
const hash = file => createHash("sha256").update(fs.readFileSync(file)).digest("hex");
const auth = path.join(state,"auth",options.expectedId+".json");
const endpoint = path.join(state,"endpoints",options.expectedId+".json");
const before = { auth:hash(auth), endpoint:hash(endpoint) };
const checks = [];
try {
  await run("stop");
  const status = await run("status");
  if (status.running !== false) throw new Error("Stop did not complete");
  checks.push("authenticated_stop");
  // Reproduce the stale-PID condition using this test process, never by killing
  // an unrelated Windows process or altering an actual experiment record.
  const runtimeFile = path.join(state,"runtime",options.expectedId+".json");
  const stale = Buffer.from(JSON.stringify({ workspaceId:options.expectedId,workspaceRoot,pid:process.pid,
    port:48765,startedAt:"2020-01-01T00:00:00Z",adminToken:"synthetic-expired-test-record" }));
  fs.mkdirSync(path.dirname(runtimeFile),{recursive:true});
  fs.writeFileSync(runtimeFile,stale,{flag:"wx",mode:0o600});
  const recovered = await run("start");
  const archives = fs.readdirSync(path.dirname(runtimeFile)).filter(name=>name.startsWith(options.expectedId+".stale-"));
  if (!archives.some(name=>fs.readFileSync(path.join(path.dirname(runtimeFile),name)).equals(stale)))
    throw new Error("Stale PID recovery did not preserve its original bytes");
  checks.push("reused_pid_auto_recovery");
  const duplicates = await Promise.all([run("start"),run("start")]);
  if (duplicates.some(result=>result.pid !== recovered.pid)) throw new Error("Duplicate startup created another owner");
  checks.push("concurrent_start_reuses_one_process");
  const reconnect = await run("reconnect");
  if (reconnect.pid !== recovered.pid) throw new Error("Tunnel reconnection replaced the bridge");
  checks.push("tunnel_reconnect_preserves_bridge");
  await run("stop");
  const restarted = await run("start");
  if (restarted.pid === recovered.pid) throw new Error("Stop and restart did not create a new owner");
  checks.push("cold_restart");
  for (let attempt=1;;attempt++) {
    try {
      const r=await fetch(options.expectedBase+"/health",{signal:AbortSignal.timeout(12000)});
      const health=await r.json();
      if (!r.ok || health.workspaceId!==options.expectedId) throw new Error("Public health identity failed");
      break;
    } catch(error) { if(attempt===3) throw error; await new Promise(resolve=>setTimeout(resolve,1500)); }
  }
  checks.push("public_health");
  if (hash(auth)!==before.auth || hash(endpoint)!==before.endpoint) throw new Error("Setup or authorization records changed");
  checks.push("authorization_and_endpoint_preserved");
  console.log(JSON.stringify({ok:true,checks,pid:restarted.pid}));
} catch(error) {
  // Restore the user's connection even when an acceptance check fails.
  try { await run("start"); } catch { }
  console.log(JSON.stringify({ok:false,checks,error:error.message}));process.exitCode=1;
}
