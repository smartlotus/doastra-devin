namespace C2CControl;

internal static class ConnectionHttp
{
    internal static SocketsHttpHandler CreateHandler() => new()
    {
        // A stale system proxy must not make this monitor restart a healthy tunnel.
        // Direct HTTPS still follows Windows routing and validates certificates.
        UseProxy = false,
        ConnectTimeout = TimeSpan.FromSeconds(10),
        PooledConnectionLifetime = TimeSpan.FromSeconds(60),
        PooledConnectionIdleTimeout = TimeSpan.FromSeconds(30)
    };

    internal static HttpClient CreateClient() => new(CreateHandler())
    {
        Timeout = TimeSpan.FromSeconds(18)
    };
}
