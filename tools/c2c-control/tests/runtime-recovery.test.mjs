import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { classifyRuntime, archiveStaleRuntime } from "../connection-runtime.mjs";

const runtime = { workspaceId: "422414d348a0", pid: 33404, startedAt: "2026-10-06T05:21:40Z" };
const idle = { ok: true, process: null, listenerPids: [], bridgePids: [] };
const cases = [
  ["exited process", runtime, idle, "stale"],
  ["PID reused by input method", runtime, { ...idle, process: {name:"ImeService.exe",createdAt:"2026-10-07T14:03:51Z"} }, "stale"],
  ["PID reused by another Node program", runtime, { ...idle, process: {name:"node.exe",createdAt:"2026-10-07T14:03:51Z"} }, "stale"],
  ["old unresponsive process", runtime, { ...idle, process: {createdAt:"2026-10-06T05:21:39Z"} }, "unknown"],
  ["unknown creation time", runtime, { ...idle, process: {createdAt:null} }, "unknown"],
  ["CIM unavailable", runtime, {ok:false}, "unknown"],
  ["port owned by another service", runtime, {...idle,listenerPids:[123]}, "unknown"],
  ["another bridge is starting", runtime, {...idle,bridgePids:[123]}, "unknown"],
  ["runtime missing and no service", null, idle, "stopped"],
  ["runtime missing with live bridge", null, {...idle,bridgePids:[123]}, "unknown"]
];
for (const [label, record, facts, expected] of cases)
  test(label, () => assert.equal(classifyRuntime(record, null, facts).state, expected));
test("matching health is healthy", () => assert.equal(classifyRuntime(runtime,{workspaceId:runtime.workspaceId},idle).state,"healthy"));
test("another workspace health refuses recovery", () => assert.equal(classifyRuntime(runtime,{workspaceId:"other"},idle).state,"unknown"));
const root = path.resolve(".runtime", "c2c-control-tests");
fs.mkdirSync(root,{recursive:true});
test("stale runtime is archived without losing bytes", () => {
  const file = path.join(fs.mkdtempSync(path.join(root,"stale-")),"runtime.json");
  const bytes = Buffer.from(JSON.stringify(runtime)); fs.writeFileSync(file,bytes);
  const archive = archiveStaleRuntime(file,bytes,{state:"stale"});
  assert.equal(fs.existsSync(file),false); assert.deepEqual(fs.readFileSync(archive),bytes);
});
test("concurrent runtime update is preserved", () => {
  const file = path.join(fs.mkdtempSync(path.join(root,"race-")),"runtime.json");
  fs.writeFileSync(file,"new runtime");
  assert.throws(()=>archiveStaleRuntime(file,Buffer.from("old runtime"),{state:"stale"}),/changed/);
  assert.equal(fs.readFileSync(file,"utf8"),"new runtime");
});
test("uncertain runtime is never archived", () => assert.throws(()=>archiveStaleRuntime("unused",Buffer.alloc(0),{state:"unknown"}),/verified stale/));
