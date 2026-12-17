import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from report import DEFAULT_CAPS, summarize, time_caps, write_json


ROOT = Path(__file__).resolve().parent.parent


def existing(path):
    if not path.is_file():
        raise ValueError(f"Missing file: {path}")
    return str(path.resolve())


def source_dir(explicit, names, marker):
    choices = ([explicit] if explicit else
               [parent / name for parent in (ROOT, ROOT.parent) for name in names])
    for path in choices:
        if (path / marker).is_file():
            return str(path.resolve())
    if explicit is None:
        found = {path.resolve() for parent in (ROOT, ROOT.parent) for path in parent.iterdir()
                 if (path / marker).is_file()}
        if len(found) == 1:
            return str(found.pop())
        if found:
            raise ValueError(f"Multiple checkouts contain {marker}: {', '.join(map(str, sorted(found)))}")
    raise ValueError(f"Cannot find {marker} in: {', '.join(map(str, choices))}")


def targets(args, config, baseline):
    steps = config["steps"]
    result = []
    solver_nfe = () if args.skip_solvers else args.solver_nfe
    es_steps = () if args.skip_es_ddpm else args.es_steps
    hsivi_nfe = () if args.skip_hsivi else (args.train_hsivi_nfe or args.hsivi_nfe)
    hsivi_limit = min(steps - 1, round(0.8 * steps))
    for option, values, lower, upper in (
        ("solver-nfe", solver_nfe, 1, steps), ("es-steps", es_steps, 1, steps),
        ("train-hsivi-nfe" if args.train_hsivi_nfe else "hsivi-nfe", hsivi_nfe, 1, hsivi_limit),
        ("respaced-ddpm-nfe", args.respaced_ddpm_nfe, 2, steps - 1),
        ("train-daed-splits", args.train_daed_splits, 2, steps - 1),
    ):
        if len(set(values)) != len(values) or any(not lower <= value <= upper for value in values):
            raise ValueError(f"--{option} needs distinct values from {lower} to {upper}")

    checkpoint_dir = args.run_dir.resolve() / "checkpoints"
    for nfe in args.respaced_ddpm_nfe:
        result.append(dict(name=f"ddpm_respaced_{nfe}", method="Respaced DDPM",
                           denoiser_nfe=nfe, decoder_nfe=0, grid="uniform"))

    for nfe in solver_nfe:
        grid = "quad" if nfe <= 50 else "uniform"
        for method, degree in (("DDIM", 0), ("DEIS", 3)):
            result.append(dict(name=f"{method.lower()}_{nfe}_{grid}", method=method,
                               denoiser_nfe=nfe, decoder_nfe=0, grid=grid, degree=degree))
    for step in es_steps:
        result.append(dict(name=f"es_ddpm_t{step}", method="ES-DDPM",
                           denoiser_nfe=step, decoder_nfe=1))
    for nfe in hsivi_nfe:
        job = dict(name=f"hsivi_{nfe}", method="HSIVI-SM", denoiser_nfe=nfe, decoder_nfe=0)
        if args.train_hsivi_nfe:
            job["checkpoint"] = str(checkpoint_dir / f"hsivi_nfe{nfe}.pt")
            job["training"] = dict(iterations=10_000, batch_size=64, critic_updates_per_phi=20,
                                   save_every=100 if nfe >= 100 else 500)
        else:
            job["checkpoint"] = existing(args.hsivi_runs / f"hsivi_nfe{nfe}" / "hsivi.pt")
        result.append(job)
    seen = set()
    daed_specs = () if args.skip_daed or args.train_daed_splits else (
        args.daed or [f"33={baseline / 'daed_k33.pt'}"])
    for item in daed_specs:
        split, sep, path = item.partition("=")
        if not sep or not path or not split.isdecimal() or not 2 <= int(split) < steps:
            raise ValueError(f"--daed expects K=CHECKPOINT, with 2 <= K < {steps}: {item}")
        k = int(split)
        if k in seen:
            raise ValueError(f"Duplicate DAED split {k}")
        seen.add(k)
        result.append(dict(name=f"daed_k{k}", method="DAED", split=k,
                           denoiser_nfe=steps - k + 1, decoder_nfe=0,
                           checkpoint=existing(Path(path))))
    for k in args.train_daed_splits:
        result.append(dict(name=f"daed_k{k}", method="DAED", split=k,
                           denoiser_nfe=steps - k + 1, decoder_nfe=0,
                           checkpoint=str(checkpoint_dir / f"daed_k{k}.pt"),
                           training=dict(updates=config["dae_updates"])))
    return result


def estimated_seconds(job):
    nfe = job["denoiser_nfe"]
    inference = 1.85 * nfe  # Recent A5000 runs, 5,000 samples.
    if "training" not in job:
        return inference
    if job["method"] == "HSIVI-SM":
        # 2,662 s at 5 NFE and 4,189 s at 10 NFE. Used to balance jobs.
        return inference + 1135 + 305 * nfe
    return inference + 1200  # Rough estimate for one 10,000-update DAE.


def make_plan(args):
    baseline = args.baseline_run.resolve()
    config = json.loads(Path(existing(baseline / "config.json")).read_text())
    existing(baseline / "ddpm.pt")
    existing(baseline / "classifier.pt")
    samples = args.samples if args.samples is not None else config["samples"]
    batch_size = args.batch_size if args.batch_size is not None else config["batch_size"]
    if not 2 <= samples <= 10_000 or batch_size < 1:
        raise ValueError("Use 2–10000 samples and a positive batch size")
    if len(set(args.gpus)) != len(args.gpus) or not 1 <= len(args.gpus) <= 2:
        raise ValueError("Choose one or two distinct CUDA device IDs")
    if "cpu" in args.gpus and args.gpus != ["cpu"]:
        raise ValueError("Use --gpus cpu on its own")

    variants = targets(args, config, baseline)
    lanes = [dict(gpu=gpu, jobs=[]) for gpu in args.gpus]
    costs = [0] * len(lanes)
    train_requested = bool(args.train_hsivi_nfe or args.train_daed_splits)
    if train_requested:
        cost_of = estimated_seconds
    else:
        def cost_of(job):
            return job["denoiser_nfe"]
    for variant in sorted(variants, key=cost_of, reverse=True):
        lane = min(range(len(lanes)), key=costs.__getitem__)
        lanes[lane]["jobs"].append(variant)
        costs[lane] += cost_of(variant)
    for lane in lanes:
        if not train_requested:
            lane["jobs"].reverse()
        lane["jobs"].append(dict(name="ddpm", method="DDPM",
                                 denoiser_nfe=config["steps"], decoder_nfe=0))

    plan = dict(baseline=str(baseline), config=config, samples=samples, batch_size=batch_size,
                seed=config["seed"] if args.seed is None else args.seed,
                data_dir=str((args.data_dir or Path(config["data_dir"])).resolve()), lanes=lanes)
    if not args.skip_solvers:
        plan["deis_source"] = source_dir(args.deis_source, ("deis-upstream", "deis-v01", "deis"),
                                         "th_deis/sde.py")
    if not args.skip_hsivi:
        plan["hsivi_source"] = source_dir(args.hsivi_source, ("hsivi-upstream", "hsivi-upstream-code", "HSIVI"),
                                          "models/ddpm_cifar.py")
    if not args.skip_es_ddpm:
        plan["vae"] = existing(args.vae_checkpoint)
        plan["es_source"] = source_dir(args.es_ddpm_source, ("es-ddpm-upstream", "Early_Stopped_DDPM"),
                                       "guided_diffusion/gaussian_diffusion.py")
    return plan


def launch(args, plan):
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A benchmark is already running in {args.run_dir}") from error
        run_workers(args, plan)


def run_workers(args, plan):
    manifest = args.run_dir / "plan.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError("Existing plan differs. Choose a new --run-dir for changed settings.")
        print(f"Resuming {args.run_dir}", flush=True)
    else:
        write_json(manifest, plan)

    workers = []
    try:
        for index, lane in enumerate(plan["lanes"]):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if lane["gpu"] == "cpu" else lane["gpu"],
                       JAX_PLATFORMS="cpu")
            log_path = args.run_dir / f"gpu{index}.log"
            with log_path.open("a") as log:
                cmd = [sys.executable, "-u", str(Path(__file__).with_name("worker.py")),
                       str(manifest.resolve()), str(index)]
                workers.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
            print(f"Device {lane['gpu']}: {log_path} ({len(lane['jobs'])} configurations)", flush=True)
        failed = [index for index, worker in enumerate(workers) if worker.wait()]
        if failed:
            raise RuntimeError(f"Workers failed: {failed}. See gpu*.log. Completed settings can be resumed.")
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()
    report = summarize(args.run_dir, args.caps)
    if report["timing_warning"]:
        print(report["timing_warning"], flush=True)
    print(f"Completed. Results: {args.run_dir / 'time_budget.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run the Colored MNIST matched wall-clock benchmark.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", default=["0", "1"])
    parser.add_argument("--baseline-run", type=Path, default=ROOT / "colored_mnist_daed/runs/daed_default")
    parser.add_argument("--vae-checkpoint", type=Path, default=ROOT / "colored_mnist_es_ddpm/runs/es_ddpm_gpu2/vae.pt")
    parser.add_argument("--hsivi-runs", type=Path, default=ROOT / "colored_mnist_hsivi/runs")
    parser.add_argument("--deis-source", type=Path)
    parser.add_argument("--es-ddpm-source", type=Path)
    parser.add_argument("--hsivi-source", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--caps", type=float, nargs="+", default=DEFAULT_CAPS, metavar="SECONDS",
                        help="reporting time limits for the whole sample set")
    parser.add_argument("--respaced-ddpm-nfe", type=int, nargs="+", default=(),
                        help="evaluate stochastic DDPM on uniform shorter grids")
    solver_options = parser.add_mutually_exclusive_group()
    solver_options.add_argument("--solver-nfe", type=int, nargs="+", default=[5, 8, 10, 15, 20, 40, 50, 100, 160, 200])
    solver_options.add_argument("--skip-solvers", action="store_true", help="omit DDIM and DEIS")
    es_options = parser.add_mutually_exclusive_group()
    es_options.add_argument("--es-steps", type=int, nargs="+", default=[5, 8, 10, 15, 20, 40, 50, 100, 160, 200])
    es_options.add_argument("--skip-es-ddpm", action="store_true", help="omit ES-DDPM and its VAE")
    hsivi_options = parser.add_mutually_exclusive_group()
    hsivi_options.add_argument("--hsivi-nfe", type=int, nargs="+", default=[5, 10])
    hsivi_options.add_argument("--train-hsivi-nfe", type=int, nargs="+",
                               help="train and evaluate an HSIVI-SM sampler for each supplied NFE")
    hsivi_options.add_argument("--skip-hsivi", action="store_true", help="omit HSIVI-SM")
    daed_options = parser.add_mutually_exclusive_group()
    daed_options.add_argument("--daed", action="append", metavar="K=PATH", help="repeat for multiple trained DAEs")
    daed_options.add_argument("--train-daed-splits", type=int, nargs="+", default=(),
                              help="train and evaluate a DAE for each supplied split k")
    daed_options.add_argument("--skip-daed", action="store_true", help="omit DAED sampling")
    parser.add_argument("--plan-only", action="store_true", help="check checkpoint paths and print assignments")
    args = parser.parse_args()
    try:
        args.caps = time_caps(args.caps)
        plan = make_plan(args)
        if args.plan_only:
            print(json.dumps({lane["gpu"]: [job["name"] for job in lane["jobs"]] for lane in plan["lanes"]},
                             indent=2))
        else:
            launch(args, plan)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
