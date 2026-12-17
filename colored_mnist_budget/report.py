import argparse
import csv
import json
import math
from pathlib import Path


DEFAULT_CAPS = (20, 40, 100, 400, 1200)
METHODS = ("DDPM", "Respaced DDPM", "DDIM", "DAED", "DEIS", "ES-DDPM", "HSIVI-SM")
METRICS = ("wall_seconds", "frechet_colored_mnist", "digit_color_tv", "total_nfe",
           "denoiser_nfe", "decoder_nfe", "speedup_vs_ddpm", "lane", "gpu")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, fields, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def time_caps(caps):
    if not caps or any(not math.isfinite(cap) or cap <= 0 for cap in caps):
        raise ValueError("Time caps must be finite and positive")
    return sorted(set(caps))


def summarize(run_dir, caps):
    caps = time_caps(caps)
    plan = json.loads((run_dir / "plan.json").read_text())
    measurements = []
    baselines = []
    for index, lane in enumerate(plan["lanes"]):
        rows = [json.loads((run_dir / f"gpu{index}" / f"{job['name']}.json").read_text())
                for job in lane["jobs"]]
        ddpm = next(row for row in rows if row["method"] == "DDPM")
        baselines.append(ddpm)
        for row in rows:
            row["total_nfe"] = row["denoiser_nfe"] + row["decoder_nfe"]
            row["speedup_vs_ddpm"] = ddpm["wall_seconds"] / row["wall_seconds"]
        measurements.extend(rows)

    warnings = []
    if len({(row["device_name"], row["torch_version"]) for row in baselines}) > 1:
        warnings.append("GPU models or PyTorch versions differ.")
    times = [row["wall_seconds"] for row in baselines]
    ratio = max(times) / min(times)
    if ratio > 1.05:
        warnings.append(f"DDPM timing differs across GPUs by {(ratio - 1):.1%}. "
                        "Interpret close timing comparisons with caution.")

    measured_methods = {row["method"] for row in measurements}
    methods = [method for method in METHODS if method in measured_methods]
    budget_rows = []
    for cap in caps:
        for method in methods:
            # GPU 0 is the designated DDPM measurement. GPU 1's DDPM is only a hardware check.
            eligible = [row for row in measurements if row["method"] == method
                        and row["wall_seconds"] <= cap and (method != "DDPM" or row["lane"] == 0)]
            best = min(eligible, key=lambda row: (row["frechet_colored_mnist"], row["wall_seconds"]),
                       default=None)
            entry = dict(time_cap_seconds=cap, method=method, status="measured" if best else "no_measurement_within_cap")
            if best:
                entry.update(configuration=best["name"], **{key: best[key] for key in METRICS})
            budget_rows.append(entry)

    results = dict(samples=plan["samples"], batch_size=plan["batch_size"], generation_seed=plan["seed"],
                   reference_seed=plan["config"]["seed"] + 1, smoke=plan["config"]["smoke"],
                   ddpm_timing_ratio=ratio, timing_warning=" ".join(warnings),
                   measurements=measurements, budgets=budget_rows)
    write_csv(run_dir / "measurements.csv", ("method", "name", *METRICS), measurements)
    write_csv(run_dir / "time_budget.csv", ("time_cap_seconds", "method", "status", "configuration", *METRICS),
              budget_rows)
    write_json(run_dir / "results.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description="Summarize measured quality under common time caps.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--caps", nargs="+", type=float, default=DEFAULT_CAPS)
    args = parser.parse_args()
    try:
        report = summarize(args.run_dir, args.caps)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f"{error}\n")
    if report["timing_warning"]:
        print(report["timing_warning"])
    print(args.run_dir / "time_budget.csv")


if __name__ == "__main__":
    main()
