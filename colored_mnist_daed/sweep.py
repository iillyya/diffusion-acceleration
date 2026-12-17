import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torchvision.utils import save_image

from data import colored_mnist, quantize
from method import denoise_once, make_diffusions, make_unet, sample_reverse
from metrics import DigitColorClassifier, digit_color_histogram, frechet, representations
from plot_sweep import plot_sweep, select_candidates
from run import benchmark, fit_diffusion, reconstruction, write_snr


def options():
    parser = argparse.ArgumentParser(description="Sweep the DAED switch on a trained Colored MNIST DDPM")
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", default="cuda")
    candidates = parser.add_mutually_exclusive_group()
    candidates.add_argument("--betas", type=float, nargs="+", help="target corruption variances")
    candidates.add_argument("--splits", type=int, nargs="+", help="exact one-based DAED split steps")
    parser.add_argument("--dae-weights", choices=("raw", "ema"), help="which DAE weights to evaluate (default: ema)")
    parser.add_argument("--checkpoint-dir", type=Path, help="reuse DAEs saved by an earlier sweep")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, help="sampling batch size, defaults to the baseline run size")
    parser.add_argument("--dae-updates", type=int, help="updates per DAE, defaults to the baseline run budget")
    parser.add_argument("--reconstruction-samples", type=int, default=128)
    parser.add_argument("--timing-samples", type=int, default=256, help="0 disables direct timing of the selected pair")
    parser.add_argument("--quality-tolerance-pct", type=float, default=10.0)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("select an available CPU or CUDA device")
    if args.samples < 2 or args.reconstruction_samples < 1 or args.timing_samples < 0:
        parser.error("use at least 2 quality samples, at least 1 reconstruction sample, and nonnegative timing samples")
    if args.betas is None and args.splits is None:
        args.betas = [0.01, 0.018, 0.025, 0.05, 0.1]
    if any(not 0 < beta < 1 for beta in (args.betas or [])) or not 0 <= args.quality_tolerance_pct < float("inf"):
        parser.error("betas must be in (0, 1) and the quality tolerance must be finite and nonnegative")
    if args.baseline_run.resolve() == args.run_dir.resolve():
        parser.error("use a different output directory for the sweep")
    if args.checkpoint_dir is not None and not args.checkpoint_dir.is_dir():
        parser.error("--checkpoint-dir must be an existing directory")
    return args, device


def load_weights(model, path, expected_updates, weights):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["step"] != expected_updates:
        raise ValueError(f"{path} saved at {state['step']}, expected {expected_updates} updates")
    model.load_state_dict(state["model"])
    if weights == "ema":
        with torch.no_grad():
            for parameter, average in zip(model.parameters(), state["ema"], strict=True):
                parameter.copy_(average)
    return model.eval()


def load_ema(model, path, expected_updates):
    return load_weights(model, path, expected_updates, "ema")


@torch.inference_mode()
def paired_samples(diffusion, baseline, denoisers, args, device):
    samples = {"ddpm": []}
    samples.update({f"daed_k{k}": [] for k in denoisers})
    rng = torch.Generator(device=device).manual_seed(args.seed + 40_000)
    for batch, start in enumerate(range(0, args.samples, args.batch_size)):
        size = min(args.batch_size, args.samples - start)
        noisy = torch.randn(size, 3, 28, 28, generator=rng, device=device)
        torch.manual_seed(args.seed + 41_000 + batch)
        states = {}
        current_step = diffusion.num_timesteps
        for k in sorted(denoisers, reverse=True):
            noisy = sample_reverse(diffusion, baseline, noisy, start_at=current_step, stop_at=k)
            states[k] = noisy
            current_step = k
        outputs = {"ddpm": sample_reverse(diffusion, baseline, noisy, start_at=current_step)}
        # Run the denoisers after DDPM so their RNG draws cannot change the shared DDPM trajectory.
        for k, (dae, model) in denoisers.items():
            outputs[f"daed_k{k}"] = denoise_once(dae, model, states[k])
        for name, output in outputs.items():
            if not torch.isfinite(output).all():
                raise FloatingPointError(f"{name}: non-finite generated images")
            samples[name].append(quantize(output).cpu())
        if (batch + 1) % 10 == 0 or start + size == args.samples:
            print(f"Sampling: {start + size}/{args.samples} for every candidate", flush=True)
    return {name: torch.cat(batches) for name, batches in samples.items()}


def main():
    args, device = options()
    source = json.loads((args.baseline_run / "config.json").read_text())
    args.seed = source["seed"]
    if args.batch_size is None:
        args.batch_size = source["batch_size"]
    if args.dae_updates is None:
        args.dae_updates = source["dae_updates"]
    if min(args.batch_size, args.dae_updates) < 1:
        raise ValueError("batch size and DAE updates must be positive")
    args.data_dir = (args.data_dir or Path(source["data_dir"])).resolve()
    torch.set_num_threads(source["cpu_threads"])

    steps, schedule = source["steps"], source["schedule"]
    channels, blocks = source["channels"], source["blocks"]
    dae_weights = args.dae_weights or "ema"
    candidates = {}
    if args.splits is not None:
        if len(set(args.splits)) != len(args.splits) or any(not 2 <= k < steps for k in args.splits):
            raise ValueError("provide distinct split steps between 2 and steps-1")
        for split in args.splits:
            diffusion, dae, k = make_diffusions(steps, schedule, split, source["target_beta"])
            candidates[k] = (dae, [])
    else:
        for target in args.betas:
            diffusion, dae, k = make_diffusions(steps, schedule, None, target)
            candidates.setdefault(k, (dae, []))[1].append(target)
    original_splits = {make_diffusions(steps, schedule, split, source["target_beta"])[2]
                       for split in (source["split"] or [None])}

    baseline = load_ema(make_unet(channels, blocks), args.baseline_run / "ddpm.pt", source["baseline_updates"])
    evaluator = DigitColorClassifier()
    evaluator.load_state_dict(torch.load(args.baseline_run / "classifier.pt", map_location="cpu", weights_only=True))

    train = colored_mnist(args.data_dir, train=True, seed=source["color_seed"], download=args.download)[0]
    if source["smoke"]:
        train = train[:128]
    test = colored_mnist(args.data_dir, train=False, seed=source["color_seed"], download=args.download)
    rng = torch.Generator().manual_seed(args.seed + 1)
    reserved = torch.randperm(len(test[0]), generator=rng)[source["samples"]:]
    if len(reserved) < args.samples:
        raise ValueError(f"Only {len(reserved)} test examples remain outside the baseline evaluation. Reduce --samples.")
    test = tuple(tensor[reserved[:args.samples]] for tensor in test)
    settings = {key: str(value.resolve()) if isinstance(value, Path) else value
                for key, value in vars(args).items() if value is not None and key not in ("download", "run_dir")}
    settings["baseline_config"] = source
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.run_dir / "sweep_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        raise ValueError("This sweep directory has different settings. Use the original flags or a new directory.")
    config_path.write_text(json.dumps(settings, indent=2) + "\n")
    log_snr = write_snr(diffusion, test[0], args.run_dir / "snr.csv")

    daes = {}
    training = SimpleNamespace(batch_size=source["batch_size"], dae_updates=args.dae_updates,
                               save_every=source["save_every"])
    for k, (dae, requested) in sorted(candidates.items()):
        label = f"daed_k{k}"
        print(f"{label}: target={requested}, beta={dae.betas[0]:.6f}, log SNR={log_snr[k - 1]:.3f}", flush=True)
        torch.manual_seed(args.seed + 1)
        model = make_unet(channels, blocks, dae=True)
        filename = f"{label}.pt"
        existing = args.checkpoint_dir / filename if args.checkpoint_dir is not None else None
        if existing is None or not existing.is_file():
            baseline_dae = args.baseline_run / filename
            existing = baseline_dae if (k in original_splits and args.dae_updates == source["dae_updates"]
                                       and baseline_dae.is_file()) else None
        if existing is not None:
            model = load_weights(model, existing, args.dae_updates, dae_weights)
            print(f"{label}: using {dae_weights} weights from {existing}", flush=True)
        else:
            checkpoint = args.run_dir / filename
            model = fit_diffusion(model, dae, train, checkpoint, training, device, dae=True, seed=args.seed + 1)
            if dae_weights == "raw":
                model = load_weights(model, checkpoint, args.dae_updates, dae_weights)
        daes[k] = (dae, model.cpu())
    del train

    baseline = baseline.to(device)
    evaluator = evaluator.to(device).eval()
    denoisers = {k: (dae, model.to(device)) for k, (dae, model) in daes.items()}
    generated = paired_samples(diffusion, baseline, denoisers, args, device)
    errors = reconstruction(diffusion, baseline, denoisers, test[0][:args.reconstruction_samples], args, device)
    real, digits, colors = representations(evaluator, test[0], args.batch_size, device)
    reference_histogram = digit_color_histogram(test[1], test[2])
    save_image(test[0][:64].float() / 255, args.run_dir / "real.png", nrow=8)
    quality = {}
    for label, images in generated.items():
        features, prediction, color = representations(evaluator, images, args.batch_size, device)
        histogram = digit_color_histogram(prediction, color)
        quality[label] = dict(frechet_colored_mnist=frechet(real, features),
                              digit_color_tv=float((histogram - reference_histogram).abs().sum() / 2))
        save_image(images[:64].float() / 255, args.run_dir / f"{label}.png", nrow=8)

    baseline_row = dict(nfe=steps, **quality["ddpm"])
    rows = [dict(k=k, beta_dae=float(dae.betas[0]), target_betas=requested,
                 log_snr=float(log_snr[k - 1]), nfe=steps - k + 1,
                 reconstruction_mae_daed=errors[k]["daed"], reconstruction_mae_ddpm=errors[k]["ddpm"],
                 **quality[f"daed_k{k}"])
            for k, (dae, requested) in sorted(candidates.items())]
    selection = select_candidates(baseline_row, rows, args.quality_tolerance_pct)
    report = dict(smoke=source["smoke"], samples=args.samples, batch_size=args.batch_size,
                  reconstruction_samples=min(args.reconstruction_samples, len(test[0])),
                  dae_updates=args.dae_updates, dae_weights=dae_weights,
                  device=str(device), torch_version=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  classifier_digit_accuracy=float((digits == test[1]).float().mean()),
                  classifier_color_accuracy=float((colors == test[2]).float().mean()),
                  baseline=baseline_row, candidates=rows, **selection)
    report_path = args.run_dir / "sweep_summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    with (args.run_dir / "sweep.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_sweep(report, args.run_dir / "beta_sweep.png")

    if args.timing_samples:
        k = (selection["lowest_nfe_within_tolerance"] or selection["best_daed_by_quality"])["k"]
        print(f"Direct wall-clock benchmark: DDPM vs. DAED k={k}", flush=True)
        timing_args = SimpleNamespace(seed=args.seed, samples=args.timing_samples, batch_size=args.batch_size)
        _, measurements = benchmark(diffusion, baseline, {k: denoisers[k]}, timing_args, device)
        report["wall_clock_benchmark"] = dict(samples=args.timing_samples, k=k, methods=measurements)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Sweep report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
