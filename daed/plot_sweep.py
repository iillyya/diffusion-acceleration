import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def select_candidates(baseline, rows, tolerance_pct):
    quality = "frechet_colored_mnist"
    limit = baseline[quality] * (1 + tolerance_pct / 100)
    best = min(rows, key=lambda row: (row[quality], row["nfe"]))
    qualified = [row for row in rows if row[quality] <= limit]
    selected = min(qualified, key=lambda row: (row["nfe"], row[quality]), default=None)
    return dict(quality_tolerance_pct=tolerance_pct, quality_limit=limit,
                best_daed_by_quality=best, lowest_nfe_within_tolerance=selected)


def plot_sweep(report, destination):
    rows = report["candidates"]
    baseline = report["baseline"]
    limit = report["quality_limit"]
    selected = report["lowest_nfe_within_tolerance"]
    best = report["best_daed_by_quality"]
    quality = "frechet_colored_mnist"
    distances = [baseline[quality], limit, *(row[quality] for row in rows)]

    figure, panels = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    subtitle = (f"{report['samples']:,} images per method · "
                f"quality limit: DDPM + {report['quality_tolerance_pct']:g}%")
    if report["smoke"]:
        subtitle = f"Smoke test · {subtitle}"
    figure.suptitle(f"DAED on Colored MNIST\n{subtitle}")

    for ax, key, xlabel in zip(
        (panels[0, 0], panels[0, 1], panels[1, 0]),
        ("beta_dae", "log_snr", "nfe"),
        (r"Actual $\beta_{\mathrm{DAE}}$", "log SNR at the switch", "Network evaluations (NFE)"),
    ):
        ordered = sorted(rows, key=lambda row: row[key])
        ax.plot([row[key] for row in ordered], [row[quality] for row in ordered],
                "o-", color="#216684", label="DAED")
        if key == "nfe":
            ax.scatter(baseline[key], baseline[quality], marker="s", color="#5a6064", zorder=4)
        if selected is not None:
            ax.scatter(selected[key], selected[quality], marker="*", s=150,
                       color="#bd500c", zorder=5, label="Fewest NFE within limit")
        if selected != best:
            ax.scatter(best[key], best[quality], marker="D", facecolors="white",
                       edgecolors="#216684", zorder=4, label="Lowest DAED Fréchet")
        ax.axhline(baseline[quality], color="#5a6064", ls="--", label="DDPM")
        ax.axhline(limit, color="#bd500c", ls=":", label="Quality limit")
        ax.set(xlabel=xlabel, ylabel="Fréchet distance ↓")
        if min(distances) > 0 and max(distances) / min(distances) > 5:
            ax.set_yscale("log")
    panels[0, 0].set_xscale("log")
    panels[0, 0].legend(fontsize=8)
    panels[1, 0].xaxis.set_major_locator(MaxNLocator(integer=True))
    if min(row["log_snr"] for row in rows) <= 4 <= max(row["log_snr"] for row in rows):
        panels[0, 1].axvline(4, color="#666666", lw=0.9, ls=":")
        panels[0, 1].annotate("Paper reference", (4, 0.94), xycoords=("data", "axes fraction"),
                             xytext=(4, 0), textcoords="offset points", fontsize=8)

    ax = panels[1, 1]
    ax.plot([row["beta_dae"] for row in rows], [row["reconstruction_mae_daed"] for row in rows],
            "o-", color="#216684", label="DAE")
    ax.plot([row["beta_dae"] for row in rows], [row["reconstruction_mae_ddpm"] for row in rows],
            "s--", color="#5a6064", label="DDPM from the same noisy inputs")
    ax.set(xscale="log", xlabel=r"Actual $\beta_{\mathrm{DAE}}$", ylabel="Reconstruction MAE ↓")
    ax.legend(fontsize=8)
    for ax in panels.flat:
        ax.grid(alpha=0.22)
    figure.savefig(destination, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot an existing DAED beta sweep")
    parser.add_argument("report", type=Path)
    parser.add_argument("--quality-tolerance-pct", type=float)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    output = "beta_sweep.png"
    if args.quality_tolerance_pct is not None:
        tolerance = args.quality_tolerance_pct
        if not math.isfinite(tolerance) or tolerance < 0:
            parser.error("the quality tolerance must be finite and nonnegative")
        report.update(select_candidates(report["baseline"], report["candidates"], tolerance))
        output = f"beta_sweep_tolerance_{tolerance:g}.png"
    plot_sweep(report, args.report.with_name(output))
