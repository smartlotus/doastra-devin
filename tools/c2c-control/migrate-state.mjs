import fs from "node:fs";
import path from "node:path";
import { createHash, randomUUID } from "node:crypto";
import { fileURLToPath, pathToFileURL } from "node:url";
import { spawnSync } from "node:child_process";

const digest = bytes => createHash("sha256").update(bytes).digest("hex");

export async function migrateConnectionState({ workspace, source, workspaceId, publicBase, observeSource }) {
  const destination = path.join(workspace, ".runtime", "c2c-connection");
  const relative = file => path.join(file, `${workspaceId}.json`);
  const validate = directory => {
    const binding = JSON.parse(fs.readFileSync(path.join(directory, relative("tunnels")), "utf8"));
    const endpoint = JSON.parse(fs.readFileSync(path.join(directory, relative("endpoints")), "utf8"));
    if (binding.workspaceId !== workspaceId || binding.preference !== "named" || !binding.tunnelName ||
        `https://${binding.hostname}` !== publicBase || endpoint.workspaceId !== workspaceId ||
        endpoint.mcpUrl !== publicBase + "/mcp") throw new Error("Saved connection identity mismatch");
    if (!fs.existsSync(path.join(directory, relative("auth")))) throw new Error("Authorization record is missing");
  };
  if (fs.existsSync(destination)) {
    validate(destination);
    return { ok: true, alreadyMigrated: true, destination };
  }
  validate(source);
  const observation = await observeSource();
  if (observation.state !== "stopped") throw new Error("Source bridge is running or uncertain; migration refused");
  const protectedPath = ".runtime/c2c-connection/auth/" + workspaceId + ".json";
  const ignored = spawnSync("git", ["check-ignore", "--", protectedPath], { cwd: workspace, windowsHide: true });
  if (ignored.status !== 0 || !fs.readFileSync(path.join(workspace, ".c2cignore"), "utf8").includes(".runtime/c2c-connection*/"))
    throw new Error("Connection state must be excluded from Git and workspace reads before migration");

  const stage = destination + ".pending-" + randomUUID();
  fs.mkdirSync(stage, { recursive: true, mode: 0o700 });
  const copied = [];
  // Copy only this workspace's setup and hashed authorization records. Runtime
  // PIDs, admin tokens and old log files are deliberately not adopted.
  for (const folder of ["tunnels", "endpoints", "auth", "sessions"]) {
    const rel = relative(folder);
    const input = path.join(source, rel);
    if (!fs.existsSync(input)) continue;
    const bytes = fs.readFileSync(input);
    const output = path.join(stage, rel);
    fs.mkdirSync(path.dirname(output), { recursive: true, mode: 0o700 });
    fs.writeFileSync(output, bytes, { flag: "wx", mode: 0o600 });
    if (digest(fs.readFileSync(output)) !== digest(bytes)) throw new Error("Migration copy validation failed");
    copied.push(rel);
  }
  const prefs = path.join(source, "prefs.json");
  if (fs.existsSync(prefs)) fs.copyFileSync(prefs, path.join(stage, "prefs.json"));
  validate(stage);
  fs.renameSync(stage, destination);
  return { ok: true, alreadyMigrated: false, destination, copied, authorizationPreserved: true };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    const [workspace, source, cli, workspaceId, publicBase] = process.argv.slice(2);
    process.env.C2C_STATE_DIR = source;
    const moduleRoot = path.resolve(path.dirname(cli), "..", "dist");
    const { Workspace } = await import(pathToFileURL(path.join(moduleRoot, "workspace", "manager.js")).href);
    const actual = new Workspace(workspace);
    if (actual.id !== workspaceId) throw new Error("Workspace identity mismatch");
    const { findBridgeObservation } = await import(pathToFileURL(path.join(moduleRoot, "bridge", "runtime.js")).href);
    console.log(JSON.stringify(await migrateConnectionState({ workspace: actual.root, source, workspaceId, publicBase,
      observeSource: () => findBridgeObservation(workspaceId) })));
  } catch (error) {
    console.log(JSON.stringify({ ok: false, error: error.message }));
    process.exitCode = 1;
  }
}
