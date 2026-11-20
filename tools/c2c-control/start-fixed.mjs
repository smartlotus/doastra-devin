import { runConnection } from "./connection-runtime.mjs";
const [workspaceRoot, cli, expectedId, expectedBase] = process.argv.slice(2);
try { console.log(JSON.stringify(await runConnection({ action: "start", workspaceRoot, cli, expectedId, expectedBase }))); }
catch (error) { console.log(JSON.stringify({ ok: false, error: error.message })); process.exitCode = 1; }