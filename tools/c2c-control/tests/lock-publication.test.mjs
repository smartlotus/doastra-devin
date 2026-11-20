import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { spawn } from "node:child_process";
import { pathToFileURL } from "node:url";
import { publishRecoveryLock, parseRecoveryOwner } from "../connection-runtime.mjs";

const root = path.resolve(".runtime", "c2c-control-tests");
fs.mkdirSync(root, { recursive: true });
const lock = () => path.join(fs.mkdtempSync(path.join(root, "publish-")), "lock");
const owner = () => ({ pid: process.pid, createdAt: new Date().toISOString(), nonce: randomUUID() });

test("publishes a complete owner only after flushing and closing", () => {
  const file = lock(), record = owner(), order = [];
  const io = { ...fs,
    fsyncSync(fd) { order.push("flush"); fs.fsyncSync(fd); },
    closeSync(fd) { order.push("close"); fs.closeSync(fd); },
    linkSync(source, destination) {
      assert.deepEqual(order, ["flush", "close"]);
      assert.equal(fs.existsSync(destination), false);
      assert.deepEqual(parseRecoveryOwner(fs.readFileSync(source)), record);
      fs.linkSync(source, destination);
    }
  };
  publishRecoveryLock(file, record, io);
  assert.deepEqual(parseRecoveryOwner(fs.readFileSync(file)), record);
  assert.deepEqual(fs.readdirSync(path.dirname(file)), ["lock"]);
});

for (const failure of ["writeFileSync", "fsyncSync", "linkSync"])
  test(`failure at ${failure} does not publish an empty lock`, () => {
    const file = lock();
    const io = { ...fs, [failure]() { throw new Error("injected failure"); } };
    assert.throws(() => publishRecoveryLock(file, owner(), io), /injected failure/);
    assert.equal(fs.existsSync(file), false);
    assert.deepEqual(fs.readdirSync(path.dirname(file)), []);
  });

test("existing owner remains byte-identical when another caller contends", () => {
  const file = lock(); publishRecoveryLock(file, owner());
  const original = fs.readFileSync(file);
  assert.throws(() => publishRecoveryLock(file, owner()), { code: "EEXIST" });
  assert.deepEqual(fs.readFileSync(file), original);
});

test("malformed owner records cannot enter PID recovery", () => {
  for (const record of ["", "{", "null", "{}", '{"pid":0}', JSON.stringify({ ...owner(), createdAt: "bad" })])
    assert.throws(() => parseRecoveryOwner(Buffer.from(record)));
});

test("real writer death before publication leaves no public lock", async () => {
  const file = lock(), moduleUrl = pathToFileURL(path.resolve("tools/c2c-control/connection-runtime.mjs")).href;
  const child = spawn(process.execPath, ["--input-type=module", "-e", `
    import fs from 'node:fs';
    import { publishRecoveryLock } from ${JSON.stringify(moduleUrl)};
    publishRecoveryLock(process.argv[1], ${JSON.stringify(owner())}, {
      ...fs, fsyncSync(fd) { fs.fsyncSync(fd); process.exit(77); }
    });
  `, file], { windowsHide: true, stdio: "ignore" });
  const code = await new Promise((resolve, reject) => { child.on("error", reject); child.on("exit", resolve); });
  assert.equal(code, 77);
  assert.equal(fs.existsSync(file), false);
  publishRecoveryLock(file, owner());
  assert.doesNotThrow(() => parseRecoveryOwner(fs.readFileSync(file)));
});

test("eight simultaneous processes elect exactly one complete owner", async () => {
  const file = lock(), moduleUrl = pathToFileURL(path.resolve("tools/c2c-control/connection-runtime.mjs")).href;
  const results = await Promise.all(Array.from({ length: 8 }, () => new Promise((resolve, reject) => {
    const child = spawn(process.execPath, ["--input-type=module", "-e", `
      import { publishRecoveryLock } from ${JSON.stringify(moduleUrl)};
      import { randomUUID } from 'node:crypto';
      try { publishRecoveryLock(process.argv[1], {pid:process.pid,createdAt:new Date().toISOString(),nonce:randomUUID()}); }
      catch(e) { process.exit(e.code === 'EEXIST' ? 23 : 99); }
    `, file], { windowsHide: true, stdio: "ignore" });
    child.on("error", reject); child.on("exit", resolve);
  })));
  assert.equal(results.filter(code => code === 0).length, 1);
  assert.equal(results.filter(code => code === 23).length, 7);
  assert.doesNotThrow(() => parseRecoveryOwner(fs.readFileSync(file)));
});
