"""Export report figures that treat each sampler setting as a separate run."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


ROOT = Path(__file__).resolve().parent
DAED_RUNS = ROOT.parent / "colored_mnist_daed" / "runs"
RUNS = (
    "matched_time_four_MHgIQZ",
    "matched_time_daed_es_GvJmRI",
    "matched_nfe_final_cVIUQw",
    "daed_k80_B5et1y",
)
STYLES = {
    "DDPM": ("#182D3A", "s"),
    "Respaced DDPM": ("#697682", "o"),
    "DDIM": ("#805A9D", "^"),
    "DEIS": ("#007B80", "o"),
    "DAED": ("#A35124", "D"),
    "ES-DDPM": ("#3A62AD", "s"),
    "HSIVI-SM": ("#267642", "P"),
}
ES_STOPS = (4, 9, 19, 49, 99, 199, 399)
TIME_TICKS = (10, 20, 50, 100, 200, 500, 1000)
WALL_TIME_ANCHORS = (10, 20, 40, 100, 400, 750, 900)
WALL_TIME_TOLERANCE = 1.35
DAED_K80 = "daed_k80"
INK = "#182D3A"
MUTED = "#4B616A"


def load_runs():
    measured = {method: [] for method in STYLES}
    protocol = None
    for run in RUNS:
        report = json.loads((ROOT / "runs" / run / "results.json").read_text())
        settings = tuple(report[key] for key in ("samples", "batch_size", "generation_seed", "reference_seed"))
        if protocol is None:
            protocol = settings
        if settings != protocol or report["smoke"]:
            raise ValueError(f"{run} does not match the evaluation protocol")
        for value in report["measurements"]:
            if value["method"] == "DDPM" and (run != RUNS[0] or value["lane"] != 0):
                continue
            measured[value["method"]].append(value)
    if protocol[0] != 5000 or any(not points for points in measured.values()):
        raise ValueError("Expected the complete benchmark on 5,000 samples per setting")
    return measured


def log_ticks(axis, positions):
    axis.set_major_locator(FixedLocator(positions))
    axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    axis.set_minor_locator(NullLocator())


def report_figure(title, subtitle):
    fig, ax = plt.subplots(figsize=(7.8, 4.65))
    fig.subplots_adjust(left=0.135, right=0.97, top=0.79, bottom=0.14)
    fig.text(0.135, 0.94, title, size=17, weight="bold", color=INK)
    fig.text(0.135, 0.875, subtitle, size=9.5, color=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#637781")
    ax.tick_params(colors=MUTED)
    ax.grid(which="major", color="#E1E7EA", linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def wall_time_figure(title, subtitle):
    fig, ax = report_figure(title, subtitle)
    ax.set_xscale("log")
    ax.set_xlim(5.5, 1200)
    log_ticks(ax.xaxis, TIME_TICKS)
    ax.set_xlabel("Seconds to generate 5,000 images (log scale)", labelpad=8)
    ax.set_ylabel("Colored MNIST FID", labelpad=9)
    return fig, ax


def aligned_wall_time_points(points):
    closest = {}
    highlighted = []
    for point in points:
        if point.get("name") == DAED_K80:
            highlighted.append(point)
            continue
        seconds = point["wall_seconds"]

        def distance(anchor):
            return max(seconds / anchor, anchor / seconds)

        anchor = min(WALL_TIME_ANCHORS, key=distance)
        ratio = distance(anchor)
        if ratio > WALL_TIME_TOLERANCE:
            continue
        if anchor not in closest or ratio < closest[anchor][0]:
            closest[anchor] = (ratio, point)
    selected = [point for _, point in closest.values()] + highlighted
    return sorted(selected, key=lambda point: point["wall_seconds"])


def overview(measured, *, align_wall_times=False):
    fig, ax = wall_time_figure(
        "Generation time and sample quality",
        "Each marker is one 5,000-image run at its measured generation time.",
    )
    if align_wall_times:
        log_ticks(ax.xaxis, (10, 20, 40, 100, 400, 1000))
    ax.set_yscale("log")
    ax.set_ylim(13, 1750)
    ax.set_ylabel("Colored MNIST FID (log scale)", labelpad=9)
    log_ticks(ax.yaxis, (20, 50, 100, 200, 500, 1000))
    for method, points in measured.items():
        if align_wall_times:
            points = aligned_wall_time_points(points)
        if not points:
            continue
        color, marker = STYLES[method]
        ax.plot(
            [value["wall_seconds"] for value in points],
            [value["frechet_colored_mnist"] for value in points],
            color=color, marker=marker, markersize=6.8, markeredgecolor="white", markeredgewidth=0.6,
            linewidth=1.6, linestyle="-" if align_wall_times and len(points) > 1 else "None",
            label="Full DDPM" if method == "DDPM" else method, zorder=3,
        )
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#E1E7EA",
              fontsize=8.5, columnspacing=1.1, handletextpad=0.3)
    return fig


def es_ddpm_detail(measured):
    fig, ax = wall_time_figure(
        "ES-DDPM at seven stopping times",
        "Each run uses the same trained DDPM and VAE. T′ is the number of reverse steps.",
    )
    ax.set_ylim(0, 545)
    settings = {value["denoiser_nfe"]: value for value in measured["ES-DDPM"]}
    color = STYLES["ES-DDPM"][0]
    for steps in ES_STOPS:
        run = settings[steps]
        point = run["wall_seconds"], run["frechet_colored_mnist"]
        ax.scatter(*point, color=color, s=54, zorder=3)
        ax.annotate(f"T′ = {steps}\n{point[1]:.1f}", point, xytext=(0, 8), textcoords="offset points",
                    ha="center", va="bottom", color=INK, fontsize=9, linespacing=1.2)
    return fig


def dataset_log_snr(run):
    with (DAED_RUNS / run / "snr.csv").open(newline="") as file:
        return {int(row["forward_step"]): float(row["log_snr_dataset"]) for row in csv.DictReader(file)}


def daed_switching_point_figure(measured):
    fig, ax = report_figure(
        "DAED quality across switching points",
        "Each DAED setting generates 5,000 images at a fixed switch from DDPM to the autoencoder.",
    )
    log_snr = dataset_log_snr("daed_default")
    points = sorted(measured["DAED"], key=lambda row: row["split"])
    xs = [log_snr[point["split"]] for point in points]
    ys = [point["frechet_colored_mnist"] for point in points]
    baseline = measured["DDPM"][0]["frechet_colored_mnist"]
    color, marker = STYLES["DAED"]
    ax.plot(xs, ys, color=color, marker=marker, markersize=6.8, markeredgecolor="white",
            markeredgewidth=0.6, linewidth=1.6, label="DAED", zorder=3)
    ax.axhline(baseline, color=MUTED, linestyle="--", linewidth=1.2,
               label=f"Full DDPM (FID {baseline:.2f})")
    for x, y, point in zip(xs, ys, points):
        offset, alignment = (-8, "top") if y <= baseline else (8, "bottom")
        ax.annotate(f"$k={point['split']}$\n{y:.2f}", (x, y), xytext=(0, offset),
                    textcoords="offset points", ha="center", va=alignment, color=INK, fontsize=9,
                    linespacing=1.2)
    ax.set_xlim(max(xs) + 0.3, min(xs) - 0.3)
    ax.set_yscale("log")
    ax.set_ylim(9.5, 575)
    log_ticks(ax.yaxis, (10, 20, 30, 50, 100, 200, 300))
    ax.set_xlabel("Dataset log-SNR at the DAED switch", labelpad=8)
    ax.set_ylabel("Colored MNIST FID (log scale)", labelpad=9)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E1E7EA",
              fontsize=8.5)
    return fig


def daed_log_snr(measured):
    exploratory = []
    for split in (5, 8, 11, 19, 33):
        path = DAED_RUNS / "daed_followups_4zIQFj" / f"raw_sweep_k{split}" / "weight_comparison.json"
        report = json.loads(path.read_text())
        if (report["split"], report["samples"], report["reference_offset"]) != (split, 2000, 5000):
            raise ValueError(f"{path} does not match the exploratory DAED protocol")
        exploratory.append(report)
    baselines = {entry["methods"]["ddpm"]["frechet_colored_mnist"] for entry in exploratory}
    if len(baselines) != 1:
        raise ValueError("The exploratory splits require a shared DDPM reference")

    panels = (
        ("Exploratory sweep · 2,000 images", "daed_beta_sweep",
         [(entry["split"], entry["methods"]["dae_raw"]["frechet_colored_mnist"]) for entry in exploratory],
         next(iter(baselines))),
        ("Main benchmark · 5,000 images", "daed_default",
         [(entry["split"], entry["frechet_colored_mnist"]) for entry in measured["DAED"]],
         measured["DDPM"][0]["frechet_colored_mnist"]),
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.25))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.74, bottom=0.23, wspace=0.31)
    fig.text(0.11, 0.93, "DAED quality across split noise levels", size=17, weight="bold", color=INK)
    fig.text(0.11, 0.85, "Each marker uses one trained DAE and the same frozen DDPM.", size=10, color=MUTED)
    color = STYLES["DAED"][0]
    for ax, (title, snr_run, scores, baseline) in zip(axes, panels):
        log_snr = dataset_log_snr(snr_run)
        points = sorted(((log_snr[split], fd, split) for split, fd in scores), reverse=True)
        xs, ys, splits = zip(*points)
        ax.set_title(title, fontsize=11, loc="left", pad=10, color=INK)
        ax.plot(xs, ys, color=color, marker="D", markersize=5, linewidth=1.6)
        ax.axhline(baseline, color=MUTED, linestyle="--", linewidth=1.2)
        ax.annotate(f"Full DDPM · {baseline:.2f}", (0.97, baseline), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", ha="right", color=MUTED, fontsize=8)
        for x, y, split in zip(xs, ys, splits):
            label_offset = 12 if snr_run == "daed_default" and y < baseline else 7
            ax.annotate(f"k={split}", (x, y), xytext=(0, label_offset), textcoords="offset points",
                        ha="center", color=INK, fontsize=8,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})
        ax.set_xlabel("Log SNR at the DAED split", labelpad=7)
        ax.set_xlim(max(xs) + 0.28, min(xs) - 0.38)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#637781")
        ax.tick_params(colors=MUTED)
        ax.grid(axis="y", color="#E1E7EA", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Colored MNIST Fréchet distance")
    axes[0].set_ylim(20.3, 30.5)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Fréchet distance (log scale)")
    axes[1].set_ylim(14, 460)
    log_ticks(axes[1].yaxis, (20, 50, 100, 200, 300))
    fig.text(0.11, 0.08, "Each panel uses its own reference subset. The dashed line is its full-DDPM score.",
             color=MUTED, fontsize=9)
    return fig


def generated_digits_figure():
    budget_runs = ROOT / "runs"
    rows = (
        ("Real test images", DAED_RUNS / "daed_default/real.png"),
        ("Full DDPM (500 NFE)", budget_runs / "matched_time_four_MHgIQZ/gpu0/ddpm.png"),
        (r"DAED ($k=33$)", budget_runs / "matched_time_daed_es_GvJmRI/gpu0/daed_k33.png"),
        (r"DAED ($k=80$)", budget_runs / "daed_k80_B5et1y/gpu0/daed_k80.png"),
        ("DDIM (20 NFE)", budget_runs / "matched_time_four_MHgIQZ/gpu0/ddim_20_quad.png"),
        ("DEIS (20 NFE)", budget_runs / "matched_time_four_MHgIQZ/gpu1/deis_20_quad.png"),
        (r"ES-DDPM ($T'=399$)", budget_runs / "matched_nfe_final_cVIUQw/gpu1/es_ddpm_t399.png"),
        ("HSIVI-SM (5 NFE)", budget_runs / "matched_time_four_MHgIQZ/gpu1/hsivi_5.png"),
        ("HSIVI-SM (20 NFE)", budget_runs / "matched_nfe_final_cVIUQw/gpu0/hsivi_20.png"),
    )
    columns, tile_size, padding = 8, 28, 2
    stride = tile_size + padding
    grid_size = columns * stride + padding
    fig, axes = plt.subplots(len(rows), columns, figsize=(7.8, 6.1))
    fig.subplots_adjust(left=0.28, right=0.99, bottom=0.018, top=0.982, wspace=0.12, hspace=0.10)
    for (label, path), row_axes in zip(rows, axes):
        grid = plt.imread(path)
        if grid.shape[:2] != (grid_size, grid_size):
            raise ValueError(f"Expected an 8-by-8 sample grid in {path}")
        for column, ax in enumerate(row_axes):
            left = padding + column * stride
            ax.imshow(grid[padding:padding + tile_size, left:left + tile_size], interpolation="nearest")
            ax.set_axis_off()
        label_axis = row_axes[0]
        label_axis.text(-0.2, 0.5, label, transform=label_axis.transAxes,
                        ha="right", va="center", color=INK, fontsize=11)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "report_figures")
    parser.add_argument("--exclude-respaced-ddpm", action="store_true",
                        help="include only the full DDPM reference and the accelerators in the course report")
    parser.add_argument("--align-wall-times", action="store_true",
                        help="connect representative points selected near shared times")
    args = parser.parse_args()
    measured = load_runs()
    if args.exclude_respaced_ddpm:
        del measured["Respaced DDPM"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.labelcolor": INK, "pdf.fonttype": 42}):
        for name, figure in (("quality_vs_wall_time", overview(measured, align_wall_times=args.align_wall_times)),
                             ("daed_switching_point", daed_switching_point_figure(measured)),
                             ("es_ddpm_stopping_time", es_ddpm_detail(measured)),
                             ("generated_digits", generated_digits_figure()),
                             ("daed_fd_by_log_snr", daed_log_snr(measured))):
            figure.savefig(args.out_dir / f"{name}.pdf")
            figure.savefig(args.out_dir / f"{name}.png", dpi=180)
            plt.close(figure)


if __name__ == "__main__":
    main()
