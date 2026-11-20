using System.Diagnostics;
using System.Text.Json;

namespace C2CControl;

internal readonly record struct ConnectionStatus(
    bool Running, bool TunnelRunning, string? WorkspaceId, string? PublicUrl, string? Provider = null);

internal static class ConnectionPolicy
{
    internal const string WorkspaceId = "422414d348a0";
    internal const string PublicBase = "https://c2c-doastraforgpt.doforastra.cc.cd";

    internal static (string Workspace, string Cli, string State) PathsForInstallation(string baseDirectory)
    {
        var tool = Directory.GetParent(Path.TrimEndingDirectorySeparator(Path.GetFullPath(baseDirectory)))
            ?? throw new InvalidOperationException("无法定位连接控制程序目录。");
        var root = tool.Parent?.Parent
            ?? throw new InvalidOperationException("无法定位项目目录。");
        if (tool.Name != "c2c-control" || tool.Parent?.Name != "tools" || root.Name != "doastraforgpt")
            throw new InvalidOperationException("请通过项目内 tools/c2c-control/dist 的程序或桌面快捷方式运行。");
        var profile = root.Parent?.Parent
            ?? throw new InvalidOperationException("无法定位此项目的用户目录。");
        return (root.FullName, Path.Combine(profile.FullName, "codex-with-chatgpt", "bin", "c2c.js"),
            Path.Combine(profile.FullName, "AppData", "Local", "codex-with-chatgpt"));
    }

    internal static void ConfigureEnvironment(ProcessStartInfo start, string stateDirectory)
    {
        // Use the same persisted account and named binding from every launcher.
        start.Environment["C2C_STATE_DIR"] = stateDirectory;
    }

    internal static string ResolveStateDirectory(string conventionalDirectory, Func<string, string?>? readBinding = null,
        string? controllerDirectory = null)
    {
        readBinding ??= file =>
        {
            try { return File.ReadAllText(file); }
            catch (FileNotFoundException) { return null; }
            catch (DirectoryNotFoundException) { return null; }
        };
        var localData = Directory.GetParent(conventionalDirectory)?.FullName
            ?? throw new InvalidOperationException("无法定位连接配置目录。");
        var packagedDirectory = Path.Combine(localData, "Packages", "OpenAI.Codex_2p2nqsd0c76g0",
            "LocalCache", "Local", "codex-with-chatgpt");

        // MSIX redirects LocalAppData for Codex children, while Explorer children
        // see the real directory. Choose the physical existing store for both.
        var candidates = controllerDirectory is null
            ? new[] { packagedDirectory, conventionalDirectory }
            : new[] { controllerDirectory }; // A migrated controller must not silently return to the old cache.
        foreach (var directory in candidates)
        {
            var file = Path.Combine(directory, "tunnels", WorkspaceId + ".json");
            var content = readBinding(file);
            if (content is null) continue;
            using var document = JsonDocument.Parse(content);
            var root = document.RootElement;
            string? Value(string key) => root.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.String
                ? value.GetString() : null;
            if (Value("workspaceId") != WorkspaceId)
                throw new InvalidOperationException("连接配置中的工作区身份不匹配：" + file);
            ValidateBinding(Value("preference"), !string.IsNullOrWhiteSpace(Value("tunnelName")), Value("hostname"));
            return directory;
        }
        throw new InvalidOperationException("未找到此工作区的固定连接配置。已检查桌面和 Codex 配置目录；未创建临时连接。");
    }

    internal static bool Matches(ConnectionStatus status) =>
        status.WorkspaceId == WorkspaceId &&
        string.Equals(status.PublicUrl?.TrimEnd('/'), PublicBase, StringComparison.OrdinalIgnoreCase) &&
        status.Provider != "cloudflare-quick";

    internal static void ValidateBinding(string? preference, bool ready, string? hostname)
    {
        if (preference != "named" || !ready ||
            !string.Equals(hostname, new Uri(PublicBase).Host, StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException("固定域名配置缺失或不匹配，已阻止启动临时地址。" +
                $" 模式={preference ?? "无"}，就绪={ready}，地址={hostname ?? "无"}。");
    }

    internal static async Task<ConnectionStatus> EnsureFixedAsync(
        Func<Task> validateBinding, Func<Task<ConnectionStatus>> readStatus,
        Func<Task> stop, Func<Task> start)
    {
        await validateBinding();
        var current = await readStatus();
        if (current.Running && current.WorkspaceId != WorkspaceId)
            throw new InvalidOperationException("当前服务属于其他工作区，未停止或重启它。");
        if (current.Running && current.TunnelRunning && Matches(current)) return current;

        // A running bridge retains the provider selected when it was created.
        // Starting its tunnel again cannot change quick to named.
        if (current.Running && (current.Provider == "cloudflare-quick" ||
            (current.PublicUrl is not null && !Matches(current))))
            await stop();

        await start();
        var restored = await readStatus();
        if (!restored.Running || !restored.TunnelRunning || !Matches(restored))
            throw new InvalidOperationException("固定地址尚未恢复；已暂停自动恢复。" +
                $" 工作区={restored.WorkspaceId ?? "无"}；地址={restored.PublicUrl ?? "无"}。");
        return restored;
    }
}
