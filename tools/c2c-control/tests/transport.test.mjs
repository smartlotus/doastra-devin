import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { selectPhysicalAddress, transportChanged, lockStillMatches } from "../connection-runtime.mjs";

const wifi = { hardware: true, status: "Up", address: "192.168.10.197", gateway: "192.168.10.1", metric: 40, index: 12 };
test("VPN default route is excluded", () => assert.equal(selectPhysicalAddress([
  { ...wifi, hardware: false, address: "10.0.0.1", metric: 0 }, wifi]), wifi.address));
test("disconnected and link-local physical adapters are excluded", () => assert.equal(selectPhysicalAddress([
  { ...wifi, status: "Disconnected" }, { ...wifi, address: "169.254.1.2" }]), ""));
test("lowest metric connected physical route wins", () => assert.equal(selectPhysicalAddress([
  wifi, { ...wifi, address: "192.168.1.2", metric: 10 }]), "192.168.1.2"));
test("single adapter and no adapter JSON work", () => {
  assert.equal(selectPhysicalAddress(wifi), wifi.address); assert.equal(selectPhysicalAddress(null), "");
});
const runtime = { pid: 100, startedAt: "2026-10-13T08:00:00Z" };
const transport = { protocol: "http2", address: wifi.address };
const receipt = { ...runtime, ...transport };
test("same live daemon transport is reused", () => assert.equal(transportChanged(receipt, runtime, transport), false));
test("adapter change, daemon change and missing receipt require transport migration", () => {
  assert.equal(transportChanged(receipt, runtime, { ...transport, address: "192.168.1.2" }), true);
  assert.equal(transportChanged(receipt, { ...runtime, startedAt: "2026-10-13T09:00:00Z" }, transport), true);
  assert.equal(transportChanged(null, runtime, transport), true);
});
test("lock released or replaced during owner inspection is normal contention", () => {
  const root = path.resolve(".runtime", "c2c-control-tests"); fs.mkdirSync(root, { recursive: true });
  const file = path.join(fs.mkdtempSync(path.join(root, "lock-")), "lock");
  const original = Buffer.from("owner A"); fs.writeFileSync(file, original);
  assert.equal(lockStillMatches(file, original), true);
  fs.writeFileSync(file, "owner B"); assert.equal(lockStillMatches(file, original), false);
  fs.unlinkSync(file); assert.equal(lockStillMatches(file, original), false);
});
