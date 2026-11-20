using System.Diagnostics;
using System.Drawing;
using System.Text;
using System.Text.Json;
using System.Windows.Forms;

namespace C2CControl;

internal static class Program
{
    [STAThread]
    private static void Main(string[] args)
    {
        if (args.Contains("--probe"))
        {
            try { Console.WriteLine(ControlWindow.ProbeConfigurationAsync().GetAwaiter().GetResult()); }
            catch (Exception error) { Console.WriteLine(JsonSerializer.Serialize(new { error = error.Message })); Environment.ExitCode = 1; }
            return;
        }
        if (args.Contains("--diagnose"))
        {
            try { Console.WriteLine(ControlWindow.ConfigurationReportAsync().GetAwaiter().GetResult()); }
            catch (Exception error)
            {
                Console.WriteLine(JsonSerializer.Serialize(new { ok = false, error = error.Message }));
                Environment.ExitCode = 1;
            }
            return;
        }
        if (args.Contains("--verify"))
        {
            try
            {
                ControlWindow.VerifyConnectionAsync().GetAwaiter().GetResult();
                Console.WriteLine("{\"ok\":true,\"checks\":[\"named_binding\",\"local_identity\",\"public_health\",\"oauth_metadata\",\"mcp_protection\"]}");
            }
            catch (Exception error)
            {
                Console.WriteLine(JsonSerializer.Serialize(new { ok = false, error = error.Message }));
                Environment.ExitCode = 1;
            }
            return;
        }
        using var singleInstance = new Mutex(true, @"Local\C2CControl-422414d348a0", out var firstInstance);
        using var showRequest = new EventWaitHandle(false, EventResetMode.AutoReset, @"Local\C2CControl-422414d348a0-Show");
        if (!firstInstance)
        {
            showRequest.Set();
            return;
        }
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new ControlWindow(!args.Contains("--observe"), showRequest));
    }
}

internal sealed class ControlWindow : Form
{
    private const string ExpectedWorkspaceId = ConnectionPolicy.WorkspaceId;
    private const string PublicBase = ConnectionPolicy.PublicBase;
    private static readonly (string Workspace, string Cli, string State) Installation =
        ConnectionPolicy.PathsForInstallation(AppContext.BaseDirectory);
    private static readonly string StateDirectory = ConnectionPolicy.ResolveStateDirectory(Installation.State,
        controllerDirectory: Path.Combine(Installation.Workspace, ".runtime", "c2c-connection"));
    private static readonly string Workspace = Installation.Workspace;
    private static readonly string Cli = Installation.Cli;
    private static readonly HttpClient Http = ConnectionHttp.CreateClient();

    private readonly SemaphoreSlim _operation = new(1, 1);
    private readonly System.Windows.Forms.Timer _timer = new() { Interval = 20_000 };
    private readonly System.Windows.Forms.Timer _showTimer = new() { Interval = 500 };
    private readonly Label _headline = new();
    private readonly Label _detail = new();
    private readonly Label _address = new();
    private readonly TextBox _results = new();
    private readonly Button _start = new();
    private readonly Button _stop = new();
    private readonly Button _test = new();
    private readonly Button _repair = new();
    private readonly NotifyIcon _tray = new();
    private bool _monitor;
    private bool _exit;
    private int _repairFailures;
    private int _publicFailures;
    private int _polls;
    private DateTimeOffset _lastPublicOk;
    private DateTimeOffset _nextRecovery;

    public ControlWindow(bool keep = true, EventWaitHandle? showRequest = null)
    {
        Text = "Codex with ChatGPT 连接控制";
        Font = new Font("Microsoft YaHei UI", 9F);
        Size = new Size(640, 485);
        MinimumSize = new Size(590, 440);
        StartPosition = FormStartPosition.CenterScreen;
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath) ?? SystemIcons.Application;

        _headline.SetBounds(24, 22, 565, 34);
        _headline.Font = new Font(Font.FontFamily, 15F, FontStyle.Bold);
        _headline.Text = "正在读取连接状态…";

        _detail.SetBounds(26, 66, 570, 48);
        _detail.Text = "本程序只控制当前 doastraforgpt 工作区。";

        _address.SetBounds(26, 116, 570, 42);
        _address.Text = PublicBase;
        _address.ForeColor = Color.FromArgb(48, 74, 112);

        ConfigureButton(_start, "开启并保持", 24, 169, async () => await StartAsync());
        ConfigureButton(_stop, "关闭连接", 176, 169, async () => await StopAsync());
        ConfigureButton(_test, "检测连接", 328, 169, async () => await TestAsync());
        ConfigureButton(_repair, "诊断修复", 480, 169, async () => await RepairAsync());

        _results.SetBounds(24, 224, 574, 178);
        _results.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
        _results.Multiline = true;
        _results.ReadOnly = true;
        _results.ScrollBars = ScrollBars.Vertical;
        _results.BackColor = Color.White;
        _results.Text = "检测不会调用 ChatGPT，也不会消耗 Pro 对话额度。\r\n" +
                        "公网检测只能确认连接入口可达，不能证明 ChatGPT 账户授权仍有效。";

        Controls.AddRange(new Control[] { _headline, _detail, _address, _start, _stop, _test, _repair, _results });

        var menu = new ContextMenuStrip();
        menu.Items.Add("显示窗口", null, (_, _) => ShowWindow());
        menu.Items.Add("开启并保持", null, async (_, _) => await StartAsync());
        menu.Items.Add("关闭连接", null, async (_, _) => await StopAsync());
        menu.Items.Add("退出程序（连接保持当前状态）", null, (_, _) => ExitUi());
        _tray.Icon = Icon;
        _tray.Text = "C2C 连接控制";
        _tray.ContextMenuStrip = menu;
        _tray.Visible = true;
        _tray.DoubleClick += (_, _) => ShowWindow();

        FormClosing += (_, args) =>
        {
            if (_exit) return;
            args.Cancel = true;
            Hide();
            _tray.ShowBalloonTip(3000, "C2C 连接控制", "窗口已收起；保持开启时会在托盘继续检查连接。", ToolTipIcon.Info);
        };
        FormClosed += (_, _) =>
        {
            _timer.Stop();
            _showTimer.Stop();
            _tray.Visible = false;
            _tray.Dispose();
            _operation.Dispose();
        };

        _timer.Tick += async (_, _) => await PollAsync();
        _showTimer.Tick += async (_, _) =>
        {
            if (showRequest?.WaitOne(0) == true)
            {
                ShowWindow();
                if (!_monitor) await StartAsync();
            }
        };
        Shown += async (_, _) =>
        {
            if (keep) await StartAsync();
            else await PollAsync();
            _timer.Start();
            _showTimer.Start();
        };
    }

    private static void ConfigureButton(Button button, string label, int left, int top, Func<Task> action)
    {
        button.Text = label;
        button.SetBounds(left, top, 136, 40);
        button.Click += async (_, _) => await action();
    }

    private void ShowWindow()
    {
        Show();
        WindowState = FormWindowState.Normal;
        Activate();
    }

    private void ExitUi()
    {
        _exit = true;
        Close();
    }

    private void SetBusy(bool busy)
    {
        _start.Enabled = !busy;
        _stop.Enabled = !busy;
        _test.Enabled = !busy;
        _repair.Enabled = !busy;
    }

    private void Log(string message)
    {
        _results.AppendText($"\r\n[{DateTime.Now:HH:mm:ss}] {message}");
    }

    private void ShowState(string headline, string detail, Color color)
    {
        _headline.Text = headline;
        _headline.ForeColor = color;
        _detail.Text = detail;
        _tray.Text = headline.Length <= 60 ? headline : "C2C 连接控制";
    }

    private static string? PrerequisiteProblem()
    {
        if (!Directory.Exists(Workspace)) return $"未找到工作区：{Workspace}";
        if (!File.Exists(Cli)) return $"未找到 C2C 程序：{Cli}";
        if (FindNode() is null) return "未找到 node.exe。请确认 Node.js 已安装。";
        return null;
    }

    private static string? FindNode()
    {
        var standard = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "nodejs", "node.exe");
        if (File.Exists(standard)) return standard;
        foreach (var folder in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator))
        {
            if (string.IsNullOrWhiteSpace(folder)) continue;
            var candidate = Path.Combine(folder.Trim('"'), "node.exe");
            if (File.Exists(candidate)) return candidate;
        }
        return null;
    }

    private static async Task<(int ExitCode, string Output, string Error)> RunCliAsync(int timeoutSeconds, params string[] arguments)
        => await RunNodeAsync(timeoutSeconds, new[] { Cli }.Concat(arguments).ToArray());

    private static async Task<(int ExitCode, string Output, string Error)> RunNodeAsync(int timeoutSeconds, params string[] arguments)
    {
        var start = new ProcessStartInfo(FindNode()!)
        {
            WorkingDirectory = Workspace,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        ConnectionPolicy.ConfigureEnvironment(start, StateDirectory);
        foreach (var argument in arguments) start.ArgumentList.Add(argument);
        using var process = Process.Start(start) ?? throw new InvalidOperationException("无法启动 C2C 程序。");
        var stdout = process.StandardOutput.ReadToEndAsync();
        var stderr = process.StandardError.ReadToEndAsync();
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(timeoutSeconds));
        try
        {
            await process.WaitForExitAsync(timeout.Token);
        }
        catch (OperationCanceledException)
        {
            if (!process.HasExited) process.Kill();
            throw new TimeoutException($"C2C 命令超过 {timeoutSeconds} 秒。请先检查连接状态。");
        }
        return (process.ExitCode, await stdout, await stderr);
    }

    private static bool JsonBool(JsonElement root, string key)
    {
        return root.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.True;
    }

    private static string? JsonString(JsonElement root, string key)
    {
        return root.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.String
            ? value.GetString() : null;
    }

    private static JsonDocument ParseCliJson(string output, string requiredKey)
    {
        // The CLI prints one JSON object, but process startup may add text to stdout.
        // Find an entire object instead of assuming stdout contains nothing else.
        for (var start = 0; start < output.Length; start++)
        {
            if (output[start] != '{') continue;
            var depth = 0;
            var quoted = false;
            var escaped = false;
            for (var end = start; end < output.Length; end++)
            {
                var current = output[end];
                if (quoted)
                {
                    if (escaped) escaped = false;
                    else if (current == '\\') escaped = true;
                    else if (current == '"') quoted = false;
                    continue;
                }
                if (current == '"') quoted = true;
                else if (current == '{') depth++;
                else if (current == '}' && --depth == 0)
                {
                    try
                    {
                        var json = JsonDocument.Parse(output.Substring(start, end - start + 1));
                        if (json.RootElement.ValueKind == JsonValueKind.Object &&
                            json.RootElement.TryGetProperty(requiredKey, out _)) return json;
                        json.Dispose();
                    }
                    catch (JsonException) { /* This brace pair was not a CLI result. */ }
                    break;
                }
            }
        }
        throw new InvalidOperationException("C2C 命令没有返回可识别的状态。" + ShortError(output));
    }

    private static async Task<ConnectionStatus> ReadStatusAsync()
    {
        var result = await RunNodeAsync(20, Path.Combine(AppContext.BaseDirectory, "connection-runtime.mjs"),
            "status", Workspace, Cli, ExpectedWorkspaceId, PublicBase);
        if (result.ExitCode != 0)
            throw new InvalidOperationException("无法读取 C2C 状态。" + ShortError(result.Error + result.Output));
        using var json = ParseCliJson(result.Output, "running");
        var root = json.RootElement;
        if (root.TryGetProperty("running", out var running) && running.ValueKind == JsonValueKind.Null)
            throw new InvalidOperationException("正在核实连接进程身份；将自动重试，未启动重复进程。");
        if (!JsonBool(root, "running")) return new ConnectionStatus(false, false, null, null);
        var tunnel = root.GetProperty("tunnel");
        return new ConnectionStatus(true, JsonBool(tunnel, "running"),
            JsonString(root, "workspaceId"), JsonString(root, "publicUrl"), JsonString(tunnel, "provider"));
    }

    private static async Task ValidateNamedBindingAsync()
    {
        var result = await RunCliAsync(12, "tunnel", "status", "-w", Workspace, "--json");
        if (result.ExitCode != 0)
            throw new InvalidOperationException("无法读取固定域名配置。" + ShortError(result.Error + result.Output));
        using var json = ParseCliJson(result.Output, "preference");
        var root = json.RootElement;
        RecordConfiguration(root);
        if (JsonString(root, "preference") != "named" || !JsonBool(root, "namedReady"))
        {
            var probe = await ProbeConfigurationAsync();
            File.AppendAllText(Path.Combine(AppContext.BaseDirectory, "configuration-diagnostics.jsonl"),
                probe + Environment.NewLine, Encoding.UTF8);
        }
        ConnectionPolicy.ValidateBinding(JsonString(root, "preference"), JsonBool(root, "namedReady"),
            JsonString(root, "hostname"));
    }

    private static string ConfigurationReport(JsonElement binding) => JsonSerializer.Serialize(new
    {
        timestamp = DateTimeOffset.Now,
        workspace = Workspace,
        expectedWorkspaceId = ExpectedWorkspaceId,
        cli = Cli,
        stateDirectory = StateDirectory,
        preference = JsonString(binding, "preference"),
        namedReady = JsonBool(binding, "namedReady"),
        hostname = JsonString(binding, "hostname")
    });

    private static void RecordConfiguration(JsonElement binding)
    {
        try
        {
            // Only paths and the public binding are recorded, never account credentials.
            File.AppendAllText(Path.Combine(AppContext.BaseDirectory, "configuration-diagnostics.jsonl"),
                ConfigurationReport(binding) + Environment.NewLine, Encoding.UTF8);
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    internal static async Task<string> ConfigurationReportAsync()
    {
        var problem = PrerequisiteProblem();
        if (problem is not null) throw new InvalidOperationException(problem);
        var result = await RunCliAsync(12, "tunnel", "status", "-w", Workspace, "--json");
        if (result.ExitCode != 0)
            throw new InvalidOperationException("无法读取配置。" + ShortError(result.Error + result.Output));
        using var json = ParseCliJson(result.Output, "preference");
        return ConfigurationReport(json.RootElement);
    }

    internal static async Task<string> ProbeConfigurationAsync()
    {
        var result = await RunNodeAsync(12, Path.Combine(AppContext.BaseDirectory, "probe-config.mjs"), Workspace, Cli);
        if (result.ExitCode != 0) throw new InvalidOperationException("读取配置诊断失败。" + ShortError(result.Error + result.Output));
        using var json = ParseCliJson(result.Output, "actualWorkspaceId");
        return json.RootElement.GetRawText();
    }

    private static Task<ConnectionStatus> EnsureFixedConnectionAsync() => ConnectionPolicy.EnsureFixedAsync(
        ValidateNamedBindingAsync, ReadStatusAsync,
        () => RunLifecycleAsync("stop"),
        StartFixedServiceAsync);

    private static async Task StartFixedServiceAsync()
        => await RunLifecycleAsync("start");

    private static async Task RunLifecycleAsync(string action)
    {
        var result = await RunNodeAsync(100, Path.Combine(AppContext.BaseDirectory, "connection-runtime.mjs"),
            action, Workspace, Cli, ExpectedWorkspaceId, PublicBase);
        if (result.ExitCode != 0)
            throw new InvalidOperationException("固定连接启动未完成。" + ShortError(result.Error + result.Output));
        using var json = ParseCliJson(result.Output, "ok");
        if (!JsonBool(json.RootElement, "ok"))
            throw new InvalidOperationException("固定连接启动未完成。" + JsonString(json.RootElement, "error"));
    }

    private static string ShortError(string error)
    {
        var value = error.Trim();
        return value.Length == 0 ? "" : " " + value[..Math.Min(value.Length, 180)];
    }

    private void Render(ConnectionStatus status)
    {
        if (!status.Running)
        {
            ShowState("连接未运行", _monitor ? "托盘监控将尝试恢复。" : "点击“开启并保持”启动固定地址连接。", Color.Firebrick);
            return;
        }
        if (status.WorkspaceId != ExpectedWorkspaceId)
        {
            _monitor = false;
            ShowState("连接配置不匹配", "当前服务属于其他工作区；已暂停自动恢复。", Color.Firebrick);
            return;
        }
        if (!status.TunnelRunning)
        {
            ShowState("本地在线，公网未连接", "点击“诊断修复”或等待托盘监控恢复。", Color.DarkOrange);
            return;
        }
        if (!ConnectionPolicy.Matches(status))
        {
            ShowState("连接地址待恢复", _monitor ? "正在自动恢复此工作区的固定地址。" : "点击“开启并保持”恢复固定地址。", Color.DarkOrange);
            return;
        }
        if (_publicFailures > 0)
        {
            ShowState("公网连接异常", "本地服务仍在运行；公网检测失败。可点击“诊断修复”。", Color.DarkOrange);
            return;
        }
        if (DateTimeOffset.Now - _lastPublicOk > TimeSpan.FromMinutes(2))
        {
            ShowState("本地已连接，公网待检测", "点击“检测连接”核验公网入口；托盘也会定期检查。", Color.DarkOrange);
            return;
        }
        ShowState("固定地址已验证", _monitor ? "托盘正在监控；关闭此窗口不会关闭连接。" : "当前在线；点击“开启并保持”可启用托盘监控。", Color.ForestGreen);
    }

    private static async Task CheckPublicHealthAsync()
    {
        HttpResponseMessage response;
        try { response = await Http.GetAsync(PublicBase + "/health"); }
        catch (HttpRequestException error)
        {
            throw new InvalidOperationException("HTTPS 握手或网络连接失败。" +
                (error.InnerException is null ? "" : " " + error.InnerException.Message), error);
        }
        catch (TaskCanceledException error)
        {
            throw new InvalidOperationException("公网请求超时。", error);
        }
        using (response)
        {
            if ((int)response.StatusCode == 530)
                throw new InvalidOperationException("Cloudflare 返回 1033：固定域名暂时找不到活跃连接。");
            if (!response.IsSuccessStatusCode)
                throw new InvalidOperationException($"公网健康检查返回 {(int)response.StatusCode}。");
            using var health = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
            if (JsonString(health.RootElement, "workspaceId") != ExpectedWorkspaceId ||
                JsonString(health.RootElement, "status") != "ok")
                throw new InvalidOperationException("公网响应来自错误的工作区。");
        }
    }

    private async Task VerifyPublicHealthAsync(int attempts)
    {
        Exception? lastError = null;
        for (var attempt = 1; attempt <= attempts; attempt++)
        {
            try
            {
                await CheckPublicHealthAsync();
                _lastPublicOk = DateTimeOffset.Now;
                _publicFailures = 0;
                return;
            }
            catch (Exception error) when (error is InvalidOperationException or JsonException)
            {
                lastError = error;
                if (attempt < attempts) await Task.Delay(1500 * attempt);
            }
        }
        _publicFailures++;
        throw new InvalidOperationException($"本地服务在线，但公网连续 {attempts} 次未通过：{lastError?.Message}", lastError);
    }

    private static async Task<HttpResponseMessage> GetPublicResponseAsync(string path, int attempts)
    {
        Exception? lastError = null;
        for (var attempt = 1; attempt <= attempts; attempt++)
        {
            try
            {
                var response = await Http.GetAsync(PublicBase + path);
                if ((int)response.StatusCode != 530) return response;
                response.Dispose();
                lastError = new InvalidOperationException("Cloudflare 返回 1033：当前没有健康的外部连接。");
            }
            catch (HttpRequestException error)
            {
                lastError = new InvalidOperationException("HTTPS 握手或网络连接失败。" +
                    (error.InnerException is null ? "" : " " + error.InnerException.Message), error);
            }
            catch (TaskCanceledException error)
            {
                lastError = new InvalidOperationException("公网请求超时。", error);
            }
            if (attempt < attempts) await Task.Delay(1500 * attempt);
        }
        throw new InvalidOperationException(lastError?.Message ?? "公网请求失败。", lastError);
    }

    private async Task PollAsync()
    {
        if (!await _operation.WaitAsync(0)) return;
        try
        {
            var problem = PrerequisiteProblem();
            if (problem is not null)
            {
                ShowState("缺少运行条件", problem, Color.Firebrick);
                return;
            }
            var status = await ReadStatusAsync();
            Render(status);
            if (status.Running && status.TunnelRunning && ConnectionPolicy.Matches(status) &&
                (++_polls % 3 == 0 || _lastPublicOk == default))
            {
                try { await VerifyPublicHealthAsync(1); }
                catch (InvalidOperationException error)
                {
                    if (_publicFailures == 1 || _publicFailures % 3 == 0) Log(error.Message);
                }
                Render(status);
            }
            var localReady = status.Running && status.TunnelRunning && ConnectionPolicy.Matches(status);
            if (!_monitor || (localReady && _publicFailures < 2) || DateTimeOffset.Now < _nextRecovery) return;
            ShowState("正在自动恢复", localReady ? "公网连续检测失败，正在重连固定地址。" : "正在恢复此工作区的连接服务。", Color.DarkOrange);
            Log(localReady ? "公网连续失败，重连此工作区固定地址…" : "本地服务中断，正在自动恢复…");
            if (localReady) await RunLifecycleAsync("reconnect");
            else await EnsureFixedConnectionAsync();
            await VerifyPublicHealthAsync(2);
            var restored = await ReadStatusAsync();
            _repairFailures = 0;
            _nextRecovery = default;
            Render(restored);
            Log("固定连接已自动恢复，公网检测通过。");
        }
        catch (Exception error)
        {
            if (_monitor && DateTimeOffset.Now >= _nextRecovery) ScheduleRecovery(error);
            else if (!_monitor) ShowState("连接状态待核实", error.Message, Color.DarkOrange);
        }
        finally { _operation.Release(); }
    }

    private async Task StartAsync()
    {
        await _operation.WaitAsync();
        SetBusy(true);
        _monitor = true;
        _repairFailures = 0;
        _nextRecovery = default;
        try
        {
            var problem = PrerequisiteProblem();
            if (problem is not null) throw new InvalidOperationException(problem);
            ShowState("正在开启…", "只启动此工作区的 C2C 服务。", Color.DarkOrange);
            var started = await EnsureFixedConnectionAsync();
            _monitor = true;
            _repairFailures = 0;
            await VerifyPublicHealthAsync(2);
            Render(started);
            Log("连接已开启；关闭 Codex 后请保持本程序在托盘中运行。");
        }
        catch (Exception error)
        {
            ScheduleRecovery(error);
        }
        finally { SetBusy(false); _operation.Release(); }
    }

    private async Task StopAsync()
    {
        await _operation.WaitAsync();
        SetBusy(true);
        _monitor = false;
        _lastPublicOk = default;
        _publicFailures = 0;
        try
        {
            var problem = PrerequisiteProblem();
            if (problem is not null) throw new InvalidOperationException(problem);
            await RunLifecycleAsync("stop");
            Render(await ReadStatusAsync());
            Log("已关闭此工作区的连接；ChatGPT 配对记录未删除。");
        }
        catch (Exception error)
        {
            ShowState("关闭未完成", error.Message, Color.Firebrick);
            Log(error.Message);
        }
        finally { SetBusy(false); _operation.Release(); }
    }

    private async Task RepairAsync()
    {
        await _operation.WaitAsync();
        SetBusy(true);
        _monitor = true;
        _nextRecovery = default;
        try
        {
            var problem = PrerequisiteProblem();
            if (problem is not null) throw new InvalidOperationException(problem);
            ShowState("正在诊断…", "检查并恢复本地连接。", Color.DarkOrange);
            var current = await EnsureFixedConnectionAsync();
            if (current.Running && current.TunnelRunning && ConnectionPolicy.Matches(current))
            {
                try { await VerifyPublicHealthAsync(2); }
                catch (InvalidOperationException)
                {
                    Log("本地在线，正在重连此工作区的固定地址。");
                    await RunLifecycleAsync("reconnect");
                    current = await ReadStatusAsync();
                    await VerifyPublicHealthAsync(2);
                }
            }
            _monitor = true;
            _repairFailures = 0;
            _nextRecovery = default;
            Render(current);
            Log("固定地址已恢复并通过公网检测；已开启托盘监控。");
        }
        catch (Exception error)
        {
            ScheduleRecovery(error);
        }
        finally { SetBusy(false); _operation.Release(); }
    }

    private async Task TestAsync()
    {
        await _operation.WaitAsync();
        SetBusy(true);
        try
        {
            var problem = PrerequisiteProblem();
            if (problem is not null) throw new InvalidOperationException(problem);
            ShowState("正在检测…", "不向 ChatGPT 发送消息。", Color.DarkOrange);
            await VerifyConnectionAsync();
            _lastPublicOk = DateTimeOffset.Now;
            _publicFailures = 0;
            ShowState("连接入口检测通过", "本地工作区、公网服务和授权入口正常；ChatGPT 账户实际读取仍需在 ChatGPT 验证。", Color.ForestGreen);
            Log("本地工作区、公网 /health、授权元数据、/mcp 保护均通过；未消耗 Pro 对话额度。");
        }
        catch (Exception error)
        {
            ShowState("连接检测未通过", error.Message, Color.Firebrick);
            Log(error.Message);
        }
        finally { SetBusy(false); _operation.Release(); }
    }

    private void ScheduleRecovery(Exception error)
    {
        _repairFailures++;
        var delay = RetrySchedule.Delay(_repairFailures);
        _nextRecovery = DateTimeOffset.Now + delay;
        ShowState("等待自动恢复", $"{(int)delay.TotalSeconds} 秒后重试；{error.Message}", Color.DarkOrange);
        Log($"第 {_repairFailures} 次未连通，{(int)delay.TotalSeconds} 秒后自动重试。{error.Message}");
    }

    internal static async Task VerifyConnectionAsync()
    {
        var problem = PrerequisiteProblem();
        if (problem is not null) throw new InvalidOperationException(problem);
        await ValidateNamedBindingAsync();
        var status = await ReadStatusAsync();
        if (!status.Running || !status.TunnelRunning) throw new InvalidOperationException("本地服务或固定地址连接未运行。");
        if (!ConnectionPolicy.Matches(status)) throw new InvalidOperationException("工作区或地址身份不匹配。");
        if (!File.Exists(Path.Combine(Workspace, "AGENTS.md"))) throw new InvalidOperationException("本地工作区缺少 AGENTS.md。");
        for (var attempt = 1; ; attempt++)
        {
            try { await CheckPublicHealthAsync(); break; }
            catch (Exception error) when (attempt < 3 && error is InvalidOperationException or JsonException)
            { await Task.Delay(1500 * attempt); }
        }
        using var metadataResponse = await GetPublicResponseAsync("/.well-known/oauth-protected-resource/mcp", 3);
        if (!metadataResponse.IsSuccessStatusCode) throw new InvalidOperationException("授权入口不可访问。");
        using var metadata = JsonDocument.Parse(await metadataResponse.Content.ReadAsStringAsync());
        if (JsonString(metadata.RootElement, "resource") != PublicBase + "/mcp")
            throw new InvalidOperationException("授权入口指向错误的地址。");
        using var mcpResponse = await GetPublicResponseAsync("/mcp", 3);
        if ((int)mcpResponse.StatusCode != 401 || !mcpResponse.Headers.WwwAuthenticate.Any())
            throw new InvalidOperationException($"未授权请求预期返回 401，实际为 {(int)mcpResponse.StatusCode}。");
    }
}
