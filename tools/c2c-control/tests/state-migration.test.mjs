import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { migrateConnectionState } from "../migrate-state.mjs";

const base = path.resolve(".runtime", "c2c-control-tests");
fs.mkdirSync(base, { recursive: true });
const id = "422414d348a0";
const url = "https://c2c-doastraforgpt.doforastra.cc.cd";

function fixture() {
  const root = fs.mkdtempSync(path.join(base, "migration-"));
  const workspace = path.join(root, "workspace");
  const source = path.join(root, "source");
  fs.mkdirSync(workspace);
  fs.writeFileSync(path.join(workspace, ".c2cignore"), ".runtime/c2c-connection*/\n");
  const records = {
    tunnels: { workspaceId: id, preference: "named", tunnelName: "test-tunnel", hostname: new URL(url).hostname },
    endpoints: { workspaceId: id, mcpUrl: url + "/mcp" },
    auth: { clients: [{ clientId: "synthetic-test-client" }], tokens: [{ hash: "synthetic-test-hash" }] },
    runtime: { pid: 99999999, adminToken: "synthetic-not-to-be-copied" },
    logs: { diagnostic: "synthetic" }
  };
  for (const [folder, record] of Object.entries(records)) {
    fs.mkdirSync(path.join(source, folder), { recursive: true });
    fs.writeFileSync(path.join(source, folder, id + ".json"), JSON.stringify(record));
  }
  return { workspace, source, workspaceId: id, publicBase: url, observeSource: async () => ({ state: "stopped" }) };
}

test("copies authorization exactly and excludes stale runtime/logs and other workspaces", async () => {
  const f = fixture();
  fs.writeFileSync(path.join(f.source, "auth", "another-workspace.json"), "{}");
  const result = await migrateConnectionState(f);
  assert.deepEqual(fs.readFileSync(path.join(result.destination, "auth", id + ".json")),
    fs.readFileSync(path.join(f.source, "auth", id + ".json")));
  assert.equal(fs.existsSync(path.join(result.destination, "runtime")), false);
  assert.equal(fs.existsSync(path.join(result.destination, "logs")), false);
  assert.equal(fs.existsSync(path.join(result.destination, "auth", "another-workspace.json")), false);
});

test("repeat migration never replaces the active authorization store", async () => {
  const f = fixture();
  const first = await migrateConnectionState(f);
  const auth = path.join(first.destination, "auth", id + ".json");
  const before = fs.readFileSync(auth);
  fs.writeFileSync(path.join(f.source, "auth", id + ".json"), "{}");
  assert.equal((await migrateConnectionState(f)).alreadyMigrated, true);
  assert.deepEqual(fs.readFileSync(auth), before);
});

for (const state of ["healthy", "unknown"]) {
  test(`refuses ${state} source bridge without creating a destination`, async () => {
    const f = fixture();
    f.observeSource = async () => ({ state });
    await assert.rejects(migrateConnectionState(f), /migration refused/);
    assert.equal(fs.existsSync(path.join(f.workspace, ".runtime", "c2c-connection")), false);
  });
}

test("wrong fixed route refuses migration", async () => {
  const f = fixture();
  f.publicBase = "https://wrong.example.com";
  await assert.rejects(migrateConnectionState(f), /identity mismatch/);
});

test("workspace read protection is required before copying authorizations", async () => {
  const f = fixture();
  fs.writeFileSync(path.join(f.workspace, ".c2cignore"), "");
  await assert.rejects(migrateConnectionState(f), /excluded from Git and workspace reads/);
});
