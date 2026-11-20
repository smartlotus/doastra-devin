import fs from "node:fs";
import path from "node:path";
import { runConnection } from "../connection-runtime.mjs";
import { pathToFileURL } from "node:url";
const workspaceRoot=path.resolve(process.cwd());
if(process.argv[2]!=="--confirm-monitor-recovery"||path.basename(workspaceRoot)!=="doastraforgpt")
  throw new Error("Explicit connection monitor acceptance is required");
const state=path.join(workspaceRoot,".runtime","c2c-connection");
process.env.C2C_STATE_DIR=state;
const options={workspaceRoot,cli:path.join(path.dirname(path.dirname(workspaceRoot)),"codex-with-chatgpt","bin","c2c.js"),
  expectedId:"422414d348a0",expectedBase:"https://c2c-doastraforgpt.doforastra.cc.cd"};
const before=await runConnection({...options,action:"status"});
if(before.running!==true) throw new Error("Connection must be online before the monitor check");
const tunnelOnly = process.argv.includes("--tunnel-only");
if(tunnelOnly){
  const dist=path.resolve(path.dirname(options.cli),"..","dist");
  const {adminFetch}=await import(pathToFileURL(path.join(dist,"process","daemon.js")).href);
  const runtime=JSON.parse(fs.readFileSync(path.join(state,"runtime",options.expectedId+".json")));
  await adminFetch(runtime,"POST","/admin/tunnel/stop",10000);
}else await runConnection({...options,action:"stop"});
const started=Date.now();
console.log(JSON.stringify({phase:tunnelOnly?"tunnel_stopped":"service_stopped",previousPid:before.pid,waitingFor:"GUI monitor"}));
let recovered=false;
while(Date.now()-started<90000){
  await new Promise(resolve=>setTimeout(resolve,2000));
  try {
    const r=await fetch("http://127.0.0.1:48765/health",{signal:AbortSignal.timeout(1500)});
    const health=await r.json();
    if(!r.ok||health.workspaceId!==options.expectedId) continue;
    const current=await runConnection({...options,action:"status"});
    if((!tunnelOnly&&current.pid===before.pid)||!current.tunnel?.running)continue;
    if(tunnelOnly&&current.pid!==before.pid)throw new Error("Tunnel recovery must preserve the bridge");
    const publicResponse=await fetch(options.expectedBase+"/health",{signal:AbortSignal.timeout(10000)});
    if(!publicResponse.ok)continue;
    const publicHealth=await publicResponse.json();
    if(publicHealth.workspaceId!==options.expectedId)continue;
    console.log(JSON.stringify({ok:true,check:tunnelOnly?"GUI_monitor_restored_stopped_tunnel":"GUI_monitor_restored_stopped_service",elapsedSeconds:Math.round((Date.now()-started)/1000),pid:current.pid}));
    recovered=true;break;
  }catch{}
}
if(!recovered){
  await runConnection({...options,action:"start"});
  console.log(JSON.stringify({ok:false,error:"GUI monitor did not restore the connection within 90 seconds; connection restored by test cleanup"}));
  process.exitCode=1;
}
