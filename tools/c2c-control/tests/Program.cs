using C2CControl;
using System.Diagnostics;

var good = new ConnectionStatus(true, true, ConnectionPolicy.WorkspaceId, ConnectionPolicy.PublicBase, "cloudflare-named");
var checks = 0;

async Task Scenario(string name, ConnectionStatus initial, bool bindingValid, string expected, bool failStart = false, bool refused = false)
{
    var calls = new List<string>();
    var status = initial;
    var failed = false;
    try
    {
        await ConnectionPolicy.EnsureFixedAsync(
            () => { calls.Add("binding"); ConnectionPolicy.ValidateBinding(bindingValid ? "named" : "quick",
                bindingValid, new Uri(ConnectionPolicy.PublicBase).Host); return Task.CompletedTask; },
            () => { calls.Add("status"); return Task.FromResult(status); },
            () => { calls.Add("stop"); status = default; return Task.CompletedTask; },
            () => { calls.Add("start"); status = failStart ? initial : good; return Task.CompletedTask; });
    }
    catch (InvalidOperationException)
    {
        failed = true;
    }
    if (failed != (refused || failStart)) throw new Exception(name + ": unexpected recovery outcome");
    if (string.Join(",", calls) != expected) throw new Exception(name + ": " + string.Join(",", calls));
    checks++;
    Console.WriteLine("PASS " + name);
}

await Scenario("same workspace quick address is replaced", good with { PublicUrl = "https://old.trycloudflare.com", Provider = "cloudflare-quick" }, true,
    "binding,status,stop,start,status");
await Scenario("quick provider without URL is replaced", good with { PublicUrl = null, TunnelRunning = false, Provider = "cloudflare-quick" }, true,
    "binding,status,stop,start,status");
await Scenario("healthy named bridge is reused without rewriting the endpoint", good, true, "binding,status");
await Scenario("stopped bridge is started", default, true, "binding,status,start,status");
await Scenario("other workspace is never stopped", good with { WorkspaceId = "another" }, true, "binding,status", refused: true);
await Scenario("missing named binding cannot launch quick", default, false, "binding", refused: true);
await Scenario("failed recovery is not success", default, true, "binding,status,start,status", true);
var uncertainMutations = 0;
try
{
    await ConnectionPolicy.EnsureFixedAsync(() => Task.CompletedTask,
        () => throw new InvalidOperationException("Admin request failed (404)"),
        () => { uncertainMutations++; return Task.CompletedTask; },
        () => { uncertainMutations++; return Task.CompletedTask; });
    throw new Exception("uncertain status was accepted");
}
catch (InvalidOperationException) { }
if (uncertainMutations != 0) throw new Exception("uncertain status caused a process mutation");
checks++;
Console.WriteLine("PASS uncertain process status is not restarted");
var process = new ProcessStartInfo();
process.Environment["C2C_STATE_DIR"] = "isolated-test-state";
ConnectionPolicy.ConfigureEnvironment(process, "configured-account-state");
if (process.Environment["C2C_STATE_DIR"] != "configured-account-state") throw new Exception("state directory was not pinned");
checks++;
var installedRoot = Path.Combine(Path.GetTempPath(), "c2c-path-regression", "profile", "Desktop", "doastraforgpt");
var paths = ConnectionPolicy.PathsForInstallation(Path.Combine(installedRoot, "tools", "c2c-control", "dist"));
if (paths.Workspace != installedRoot || paths.State != Path.Combine(Path.GetTempPath(), "c2c-path-regression",
    "profile", "AppData", "Local", "codex-with-chatgpt")) throw new Exception("installation paths were not anchored");
checks++;
try
{
    ConnectionPolicy.PathsForInstallation(Path.Combine(installedRoot, "copied-executable"));
    throw new Exception("unknown executable location was accepted");
}
catch (InvalidOperationException) { }
checks++;
var conventional = paths.State;
var packaged = Path.Combine(Directory.GetParent(conventional)!.FullName, "Packages", "OpenAI.Codex_2p2nqsd0c76g0",
    "LocalCache", "Local", "codex-with-chatgpt");
var configured = System.Text.Json.JsonSerializer.Serialize(new
{
    workspaceId = ConnectionPolicy.WorkspaceId, preference = "named", tunnelName = "existing-tunnel",
    hostname = new Uri(ConnectionPolicy.PublicBase).Host
});
var packageFile = Path.Combine(packaged, "tunnels", ConnectionPolicy.WorkspaceId + ".json");
var normalFile = Path.Combine(conventional, "tunnels", ConnectionPolicy.WorkspaceId + ".json");
if (ConnectionPolicy.ResolveStateDirectory(conventional, file => file == packageFile ? configured : null) != packaged)
    throw new Exception("desktop startup did not find the packaged state");
checks++;
if (ConnectionPolicy.ResolveStateDirectory(conventional, _ => configured) != packaged)
    throw new Exception("virtualized and desktop startup selected different stores");
checks++;
if (ConnectionPolicy.ResolveStateDirectory(conventional, file => file == normalFile ? configured : null) != conventional)
    throw new Exception("non-packaged installation did not use its state");
checks++;
void RefuseState(string label, Func<string,string?> reader)
{
    try { ConnectionPolicy.ResolveStateDirectory(conventional, reader); }
    catch (Exception error) when (error is InvalidOperationException or System.Text.Json.JsonException or UnauthorizedAccessException)
    { checks++; Console.WriteLine("PASS " + label); return; }
    throw new Exception(label + " was not rejected");
}
RefuseState("absent configuration does not create another store", _ => null);
RefuseState("wrong workspace in packaged store is rejected", _ => configured.Replace(ConnectionPolicy.WorkspaceId, "different"));
RefuseState("unreadable configuration is not treated as absent", _ => throw new UnauthorizedAccessException());
RefuseState("corrupt configuration is not treated as absent", _ => "{bad-json");
var dedicated = Path.Combine(installedRoot, ".runtime", "c2c-connection");
var dedicatedFile = Path.Combine(dedicated, "tunnels", ConnectionPolicy.WorkspaceId + ".json");
if (ConnectionPolicy.ResolveStateDirectory(conventional, file => file == dedicatedFile ? configured : null, dedicated) != dedicated)
    throw new Exception("controller did not select its writable state");
checks++;
var refusedFallback = false;
try { ConnectionPolicy.ResolveStateDirectory(conventional, file => file == packageFile ? configured : null, dedicated); }
catch (InvalidOperationException) { refusedFallback = true; }
if (!refusedFallback) throw new Exception("migrated controller silently returned to the package cache");
checks++;
Console.WriteLine("PASS migrated controller does not return to package cache");
var delays = Enumerable.Range(1, 8).Select(n => RetrySchedule.Delay(n).TotalSeconds).ToArray();
if (!delays.SequenceEqual(new double[] {20, 40, 80, 120, 120, 120, 120, 120}))
    throw new Exception("retry delay is not bounded or stops after three attempts");
checks++;
Console.WriteLine($"{checks} connection recovery checks passed");

using (var handler = ConnectionHttp.CreateHandler())
{
    if (handler.UseProxy || handler.ConnectTimeout != TimeSpan.FromSeconds(10) ||
        handler.PooledConnectionLifetime != TimeSpan.FromSeconds(60))
        throw new Exception("monitor reused a system proxy or an unbounded pooled connection");
    Console.WriteLine("PASS monitor has a direct HTTPS client with bounded connections");
}
if (args.Contains("--verify-public"))
{
    var oldProxy = Environment.GetEnvironmentVariable("HTTPS_PROXY");
    try
    {
        // Isolated process setting: reproduce an unavailable local proxy.
        Environment.SetEnvironmentVariable("HTTPS_PROXY", "http://127.0.0.1:1");
        using var client = ConnectionHttp.CreateClient();
        using var response = await client.GetAsync(ConnectionPolicy.PublicBase + "/health");
        response.EnsureSuccessStatusCode();
        using var health = System.Text.Json.JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        if (health.RootElement.GetProperty("workspaceId").GetString() != ConnectionPolicy.WorkspaceId)
            throw new Exception("direct health returned a different workspace");
        Console.WriteLine("PASS public health succeeds with an unavailable proxy in this test process");
    }
    finally { Environment.SetEnvironmentVariable("HTTPS_PROXY", oldProxy); }
}
