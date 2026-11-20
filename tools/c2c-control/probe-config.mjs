import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

// Read only the public tunnel binding, never the auth or runtime token files.
const [workspaceRoot, cli] = process.argv.slice(2);
const dist = path.resolve(path.dirname(cli), "..", "dist");
const { getStateDir } = await import(pathToFileURL(path.join(dist, "config", "paths.js")).href);
const { Workspace } = await import(pathToFileURL(path.join(dist, "workspace", "manager.js")).href);
const workspace = new Workspace(workspaceRoot);
const stateDirectory = getStateDir();
const configurationFile = path.join(stateDirectory, "tunnels", `${workspace.id}.json`);
let binding = null;
let readError = null;
try {
  const record = JSON.parse(fs.readFileSync(configurationFile, "utf8"));
  binding = { workspaceId: record.workspaceId, preference: record.preference,
    hostname: record.hostname, tunnelName: record.tunnelName };
} catch (error) {
  readError = { code: error.code ?? error.name, message: error.message };
}
console.log(JSON.stringify({ timestamp: new Date().toISOString(),
  node: process.execPath, actualWorkspaceRoot: workspace.root,
  actualWorkspaceId: workspace.id, stateDirectory, configurationFile, binding, readError }));
