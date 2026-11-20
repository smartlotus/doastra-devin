namespace C2CControl;

internal static class RetrySchedule
{
    internal static TimeSpan Delay(int failures) => TimeSpan.FromSeconds(
        Math.Min(120, 20 * Math.Pow(2, Math.Clamp(failures - 1, 0, 3))));
}
