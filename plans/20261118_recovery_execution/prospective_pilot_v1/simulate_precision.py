"""Simulate the contract's paired interval for one seed at zero net effect."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import beta, multinomial


def interval_half_widths(n):
    # Two two-sided 97.5% marginal exact intervals. Bonferroni covers the pair.
    k = np.arange(n + 1)
    lower = np.zeros(n + 1)
    upper = np.ones(n + 1)
    lower[1:] = beta.ppf(0.0125, k[1:], n - k[1:] + 1)
    upper[:-1] = beta.ppf(0.9875, k[:-1] + 1, n - k[:-1])
    return (upper - lower) / 2


def main():
    development = json.loads(Path(__file__).with_name("DEVELOPMENT_AUDIT.json").read_bytes())
    rng = np.random.default_rng(20261118)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["roots_per_seed", "discordance", "draws", "median_half_width_pp",
                     "p90_half_width_pp", "exact_mean_half_width_pp", "controls_cap",
                     "active_seconds", "lease_seconds"])
    for budget in development["planning"]:
        n = budget["roots"]
        widths = interval_half_widths(n)
        wins, losses = np.tril_indices(n + 1)
        wins -= losses  # enumerate each pair with wins + losses <= n
        tables = np.column_stack((wins, losses, n - wins - losses))
        for discordance in (0.1, 0.2, 0.4):
            probs = [discordance / 2, discordance / 2, 1 - discordance]
            weights = multinomial.pmf(tables, n, probs)
            assert np.isclose(weights.sum(), 1)
            exact = np.dot(weights, widths[wins] + widths[losses])
            samples = rng.multinomial(n, probs, size=100_000)
            observed = widths[samples[:, 0]] + widths[samples[:, 1]]
            assert abs(observed.mean() - exact) < 0.002
            median, p90 = np.quantile(observed * 100, [0.5, 0.9], method="inverted_cdf")
            writer.writerow([n, discordance, len(samples), round(median, 2), round(p90, 2),
                             round(exact * 100, 2), budget["controls"], budget["active_seconds"],
                             budget["lease_seconds"]])


if __name__ == "__main__":
    main()

