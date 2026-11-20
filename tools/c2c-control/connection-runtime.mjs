import fs from "node:fs";
import path from "node:path";
import { spawn, execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import { fileURLToPath, pathToFileURL } from "node:url";
const here = path.dirname(fileURLToPath(import.meta.url));
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const samePath = (a, b) => path.resolve(a).toLowerCase() === path.resolve(b).toLowerCase();
const normalized = value => (value ?? "").replace(/\/+$/, "").toLowerCase();
export function selectPhysicalAddress(adapters) {
  const candidates = (Array.isArray(adapters) ? adapters : [adapters]).filter(item =>
    item?.hardware === true && item.status === "Up" && item.gateway &&
    /^\d{1,3}(\.\d{1,3}){3}$/.test(item.address ?? "") &&
    !item.address.startsWith("169.254.") && !item.address.startsWith("127."));
  candidates.sort((a, b) => (a.metric ?? 9999) - (b.metric ?? 9999) || a.index - b.index);
  return candidates[0]?.address ?? "";
}

async function configureTransport() {
  process.env.C2C_TUNNEL_PROTOCOL ||= "http2";
  if (!process.env.TUNNEL_EDGE_BIND_ADDRESS?.trim()) {
    const shell = path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
    const script = "$ErrorActionPreference='Stop'; @(Get-NetAdapter -Physical | Where-Object Status -eq 'Up' | ForEach-Object { $a=$_; $c=Get-NetIPConfiguration -InterfaceIndex $a.ifIndex; $m=Get-NetIPInterface -InterfaceIndex $a.ifIndex -AddressFamily IPv4; foreach($ip in $c.IPv4Address) { [pscustomobject]@{hardware=[bool]$a.HardwareInterface;status=[string]$a.Status;gateway=[string]$c.IPv4DefaultGateway.NextHop;address=[string]$ip.IPAddress;metric=$m.InterfaceMetric;index=$a.ifIndex} } }) | ConvertTo-Json -Compress";
    const output = await new Promise((resolve, reject) => execFile(shell,
      ["-NoProfile", "-NonInteractive", "-Command", script], { windowsHide: true, timeout: 15000 },
      (error, stdout) => error ? reject(new Error("Physical network inspection failed; retry later")) : resolve(stdout)));
    const address = selectPhysicalAddress(JSON.parse(output.trim() || "[]"));
    if (address) process.env.TUNNEL_EDGE_BIND_ADDRESS = address;
  }
  return { protocol: process.env.C2C_TUNNEL_PROTOCOL, address: process.env.TUNNEL_EDGE_BIND_ADDRESS ?? "" };
}

export function transportChanged(receipt, runtime, transport) {
  return receipt?.pid !== runtime.pid || receipt?.startedAt !== runtime.startedAt ||
    receipt?.protocol !== transport.protocol || receipt?.address !== transport.address;
}

export function classifyRuntime(runtime, health, facts) {
  if (health) return { state: health.workspaceId === runtime?.workspaceId ? "healthy" : "unknown", reason: "health_identity" };
  if (!facts?.ok) return { state: "unknown", reason: "process_inspection_failed" };
  if (facts.listenerPids.length || facts.bridgePids.length) return { state: "unknown", reason: "active_process_or_port" };
  if (!runtime) return { state: "stopped", reason: "no_runtime" };
  if (!facts.process) return { state: "stale", reason: "process_exited" };
  const born = Date.parse(facts.process.createdAt), started = Date.parse(runtime.startedAt);
  if (Number.isFinite(born) && Number.isFinite(started) && born > started + 1000)
    return { state: "stale", reason: "pid_reused" };
  return { state: "unknown", reason: "existing_process_unresponsive" };
}

export function archiveStaleRuntime(file, original, observation) {
  if (observation.state !== "stale") throw new Error("Only a verified stale record can be archived");
  if (!fs.readFileSync(file).equals(original)) throw new Error("Runtime changed during inspection; no record was moved");
  const archive = file.replace(/\.json$/, `.stale-${Date.now()}-${randomUUID()}.json`);
  fs.renameSync(file, archive);
  return archive;
}

export async function inspectProcesses(pid, port, workspace, cli) {
  const powershell = path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
  return new Promise((resolve, reject) => {
    const child = spawn(powershell, ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
      path.join(here, "inspect-process.ps1"), "-OwnerPid", String(pid ?? 0), "-Port", String(port ?? 0),
      "-Workspace", workspace, "-Cli", cli], { windowsHide: true, stdio: ["ignore", "pipe", "pipe"] });
    let output = "";
    child.stdout.setEncoding("utf8").on("data", chunk => { output += chunk; });
    child.stderr.resume();
    const timeout = setTimeout(() => { child.kill(); reject(new Error("Process inspection timed out")); }, 12000);
    child.on("error", error => { clearTimeout(timeout); reject(error); });
    child.on("exit", code => {
      clearTimeout(timeout);
      try {
        const facts = JSON.parse(output.replace(/^\uFEFF/, "").trim());
        if (code || !facts.ok) throw new Error("Process inspection unavailable; no process was changed");
        resolve(facts);
      } catch (error) { reject(error); }
    });
  });
}

export function lockStillMatches(file, original) {
  try { return fs.readFileSync(file).equals(original); }
  catch (error) { if (error.code === "ENOENT") return false; throw error; }
}

export function publishRecoveryLock(file, owner, io = fs) {
  // Prepare and flush a complete record before publishing an exclusive name.
  // A killed writer can leave a candidate, but never an empty public lock.
  const candidate = file + `.candidate-${owner.pid}-${randomUUID()}`;
  let fd;
  try {
    fd = io.openSync(candidate, "wx", 0o600);
    io.writeFileSync(fd, JSON.stringify(owner));
    io.fsyncSync(fd);
    io.closeSync(fd);
    fd = undefined;
    io.linkSync(candidate, file); // Atomic no-replace publication on local NTFS.
  } finally {
    if (fd !== undefined) io.closeSync(fd);
    try { io.unlinkSync(candidate); }
    catch (error) { if (error.code !== "ENOENT") throw error; }
  }
}

export function parseRecoveryOwner(bytes) {
  const owner = JSON.parse(bytes);
  if (!owner || !Number.isSafeInteger(owner.pid) || owner.pid <= 0 ||
      typeof owner.createdAt !== "string" || !Number.isFinite(Date.parse(owner.createdAt)) ||
      typeof owner.nonce !== "string" || !/^[a-f0-9-]{36}$/i.test(owner.nonce))
    throw new Error("Recovery lock owner is invalid");
  return owner;
}

export async function recoveryLock(state, workspace, cli, operation) {
  const file = path.join(state, "controller-recovery.lock");
  const owner = { pid: process.pid, createdAt: new Date().toISOString(), nonce: randomUUID() };
  const deadline = Date.now() + 15000;
  while (true) {
    try { publishRecoveryLock(file, owner); break; }
    catch (error) {
      if (error.code !== "EEXIST") throw error;
      let bytes;
      try { bytes = fs.readFileSync(file); } catch (error) { if (error.code === "ENOENT") continue; throw error; }
      let previous;
      try { previous = parseRecoveryOwner(bytes); }
      catch {
        // A legacy writer can still be between create and write. Bound the
        // wait, preserving uncertain ownership rather than starting twice.
        if (Date.now() > deadline)
          throw new Error("Recovery lock is incomplete; owner cannot be verified. Preserve it for diagnosis");
        await sleep(250);
        continue;
      }
      const facts = await inspectProcesses(previous.pid, 0, workspace, cli);
      const reused = facts.process && Date.parse(facts.process.createdAt) > Date.parse(previous.createdAt) + 1000;
      // The other recovery can finish while CIM is inspecting its owner.
      // A released/replaced lock is normal contention, not a connection error.
      if (!lockStillMatches(file, bytes)) continue;
      if (!facts.process || reused) {
        try { fs.renameSync(file, file + `.stale-${randomUUID()}`); }
        catch (error) { if (error.code !== "ENOENT") throw error; }
        continue;
      }
      if (Date.now() > deadline) throw new Error("Another recovery is in progress; retry later");
      await sleep(250);
    }
  }
  try { return await operation(); }
  finally {
    try { if (JSON.parse(fs.readFileSync(file)).nonce === owner.nonce) fs.unlinkSync(file); }
    catch { /* Preserve a changed lock; never remove another operation's lock. */ }
  }
}

export async function runConnection({ action, workspaceRoot, cli, expectedId, expectedBase }) {
  const state = process.env.C2C_STATE_DIR;
  if (!state) throw new Error("C2C_STATE_DIR is required");
  const dist = path.resolve(path.dirname(cli), "..", "dist");
  const moduleAt = relative => import(pathToFileURL(path.join(dist, relative)).href);
  const { Workspace } = await moduleAt("workspace/manager.js");
  const { readTunnelState, namedTunnelBinding } = await moduleAt("tunnel/state.js");
  const { readLastEndpoint } = await moduleAt("config/endpoint.js");
  const { ensureBridge, adminFetch } = await moduleAt("process/daemon.js");
  const { probeBridge } = await moduleAt("bridge/runtime.js");
  const workspace = new Workspace(workspaceRoot);
  if (workspace.id !== expectedId) throw new Error("Workspace identity mismatch");
  const binding = namedTunnelBinding(readTunnelState(expectedId)), endpoint = readLastEndpoint(expectedId);
  if (!binding || normalized(`https://${binding.hostname}`) !== normalized(expectedBase) ||
      endpoint?.workspaceId !== expectedId || normalized(endpoint?.mcpUrl) !== normalized(expectedBase + "/mcp"))
    throw new Error("Fixed connection configuration mismatch; no setup records were changed");
  const runtimeFile = path.join(state, "runtime", expectedId + ".json");
  async function observe() {
    let bytes = null, runtime = null;
    try { bytes = fs.readFileSync(runtimeFile); runtime = JSON.parse(bytes); }
    catch (error) { if (error.code !== "ENOENT") throw error; }
    if (runtime && (runtime.workspaceId !== expectedId || !samePath(runtime.workspaceRoot, workspace.root) ||
        !Number.isInteger(runtime.pid) || runtime.pid <= 0 || !Number.isInteger(runtime.port)))
      throw new Error("Runtime identity mismatch; no process was changed");
    const health = await probeBridge(runtime?.port ?? 48765);
    if (health) {
      if (!runtime || health.workspaceId !== expectedId) return { state: "unknown", reason: "unmanaged_listener" };
      const info = await adminFetch(runtime, "GET", "/admin/info", 4000);
      if (info.workspaceId !== expectedId || !samePath(info.workspaceRoot, workspace.root) || info.pid !== runtime.pid)
        throw new Error("Live service identity mismatch");
      return { state: "healthy", runtime, info };
    }
    const facts = await inspectProcesses(runtime?.pid, runtime?.port ?? 48765, workspace.root, cli);
    return { ...classifyRuntime(runtime, health, facts), runtime, bytes };
  }
  function status(observation) {
    if (observation.state === "healthy") return { ok: true, running: true, ...observation.info };
    return { ok: observation.state !== "unknown", running: observation.state === "unknown" ? null : false,
      state: observation.state, reason: observation.reason };
  }
  if (action === "status") return status(await observe());
  if (!["start", "stop", "reconnect"].includes(action)) throw new Error("Unsupported connection action");
  return recoveryLock(state, workspace.root, cli, async () => {
    let observation = await observe();
    if (observation.state === "unknown") throw new Error(`Connection identity is uncertain (${observation.reason}); retrying later`);
    if (observation.state === "stale") {
      archiveStaleRuntime(runtimeFile, observation.bytes, observation);
      observation = await observe();
      if (observation.state !== "stopped") throw new Error("State changed after stale record recovery");
    }
    if (action === "stop") {
      if (observation.state === "healthy") {
        await adminFetch(observation.runtime, "POST", "/admin/shutdown", 5000);
        for (let n = 0; n < 25; n++) {
          await sleep(200);
          if (!(await probeBridge(observation.runtime.port))) return { ok: true, running: false };
        }
        throw new Error("Shutdown is pending; retry status before any start");
      }
      return { ok: true, running: false };
    }
    const transport = await configureTransport();
    const receiptFile = path.join(state, "controller-transport.json");
    let receipt = null;
    try { receipt = JSON.parse(fs.readFileSync(receiptFile, "utf8")); }
    catch (error) { if (error.code !== "ENOENT") throw error; }
    // The daemon retains its launch environment. Migrate only the authenticated
    // workspace during recovery when its transport or adapter address changes.
    if (observation.state === "healthy" && transportChanged(receipt, observation.runtime, transport) &&
        (action === "reconnect" || !observation.info.tunnel?.running)) {
      await adminFetch(observation.runtime, "POST", "/admin/shutdown", 5000);
      for (let n = 0; n < 25 && await probeBridge(observation.runtime.port); n++) await sleep(200);
      if (await probeBridge(observation.runtime.port)) throw new Error("Transport restart is pending; retry later");
      observation = await observe();
      if (observation.state !== "stopped") throw new Error("Transport restart ownership is uncertain; retry later");
    }
    const launched = observation.state !== "healthy";
    const runtime = launched ? (await ensureBridge(workspace.root)).runtime : observation.runtime;
    if (launched) {
      const temp = receiptFile + "." + randomUUID();
      fs.writeFileSync(temp, JSON.stringify({ pid: runtime.pid, startedAt: runtime.startedAt, ...transport }), { mode: 0o600 });
      fs.renameSync(temp, receiptFile);
    }
    let info = await adminFetch(runtime, "GET", "/admin/info", 4000);
    if (info.workspaceId !== expectedId || !samePath(info.workspaceRoot, workspace.root) || info.tunnel?.provider !== "cloudflare-named")
      throw new Error("Service identity or provider mismatch; no process was stopped");
    if (action === "reconnect") { await adminFetch(runtime, "POST", "/admin/tunnel/stop", 10000); await sleep(300); }
    if (action === "reconnect" || !info.tunnel.running || normalized(info.publicUrl) !== normalized(expectedBase)) {
      await adminFetch(runtime, "POST", "/admin/tunnel/start", 55000);
      info = await adminFetch(runtime, "GET", "/admin/info", 4000);
    }
    if (!info.tunnel?.running || normalized(info.publicUrl) !== normalized(expectedBase)) throw new Error("Fixed route is not ready yet");
    return { ok: true, workspaceId: expectedId, publicUrl: info.publicUrl, pid: info.pid, endpointPreserved: true };
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [action, workspaceRoot, cli, expectedId, expectedBase] = process.argv.slice(2);
  try { console.log(JSON.stringify(await runConnection({ action, workspaceRoot, cli, expectedId, expectedBase }))); }
  catch (error) { console.log(JSON.stringify({ ok: false, error: error.message })); process.exitCode = 1; }
}
