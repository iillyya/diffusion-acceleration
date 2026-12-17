import argparse
import csv
from functools import partial
import json
from pathlib import Path
import sys
import time

import torch
from torchvision.utils import save_image

from sampler import DiscreteDEIS, load_upstream

# Share the DAED experiment's checkpoint, dataset, and quality protocol.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colored_mnist_daed"))
from data import colored_mnist, quantize
from method import make_diffusions, make_unet, sample_reverse
from metrics import DigitColorClassifier, digit_color_histogram, frechet, representations
from run import write_snr
from sweep import load_ema


def options():
    parser = argparse.ArgumentParser(description="Benchmark DEIS v1 on a trained Colored MNIST DDPM")
    parser.add_argument("--baseline-run", type=Path, required=True, help="completed DAED baseline run directory")
    parser.add_argument("--deis-source", type=Path, required=True, help="official DEIS v0.1 checkout")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--nfe", nargs="+", type=int, help="budgets, default 5 10 15 20 50")
    parser.add_argument("--orders", nargs="+", type=int, choices=range(4), default=[0, 3])
    parser.add_argument("--grid", choices=("quad", "uniform"), default="quad")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("select an available CPU or CUDA device")
    if args.baseline_run.resolve() == args.run_dir.resolve():
        parser.error("use a separate output directory for the DEIS benchmark")

    config_path = args.baseline_run / "config.json"
    for path in (config_path, args.baseline_run / "ddpm.pt", args.baseline_run / "classifier.pt"):
        if not path.is_file():
            parser.error(f"required baseline file is missing: {path}")
    source = json.loads(config_path.read_text())

    if args.samples is None:
        args.samples = source["samples"]
    if args.batch_size is None:
        args.batch_size = source["batch_size"]
    if args.nfe is None:
        args.nfe = [n for n in (5, 10, 15, 20, 50) if n <= source["steps"]] or [source["steps"]]
    if not 2 <= args.samples <= 10_000 or args.batch_size < 1:
        parser.error("use 2–10000 samples and a positive batch size")
    if len(set(args.nfe)) != len(args.nfe) or any(not 1 <= n <= source["steps"] for n in args.nfe):
        parser.error(f"provide distinct NFE budgets between 1 and {source['steps']}")
    if len(set(args.orders)) != len(args.orders):
        parser.error("provide distinct polynomial degrees")
    return args, source, device


@torch.inference_mode()
def benchmark(model, variants, *, samples, batch_size, seed, device):
    images = {name: [] for name in variants}
    seconds = dict.fromkeys(variants, 0.0)
    calls = dict.fromkeys(variants, 0)
    count = 0

    def count_forward(_model, _inputs):
        nonlocal count
        count += 1

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    rng = torch.Generator(device=device).manual_seed(seed + 10_000)
    hook = model.register_forward_pre_hook(count_forward)
    try:
        warmup = torch.randn(min(samples, batch_size), 3, 28, 28, generator=rng, device=device)
        for _, draw in variants.values():
            draw(warmup)
        synchronize()

        for batch, start in enumerate(range(0, samples, batch_size)):
            size = min(batch_size, samples - start)
            noise = torch.randn(size, 3, 28, 28, generator=rng, device=device)
            names = variants if batch % 2 == 0 else reversed(variants)
            for name in names:
                nfe, draw = variants[name]
                if name == "ddpm":
                    torch.manual_seed(seed + 30_000 + batch)
                count = 0
                synchronize()
                started = time.perf_counter()
                output = draw(noise)
                synchronize()
                seconds[name] += time.perf_counter() - started
                if count != nfe:
                    raise RuntimeError(f"{name}: measured {count} calls, expected {nfe}")
                calls[name] += count
                if not torch.isfinite(output).all():
                    raise FloatingPointError(f"{name}: non-finite output")
                images[name].append(quantize(output).cpu())
            if (batch + 1) % 10 == 0 or start + size == samples:
                print(f"Sampled {start + size}/{samples} images per method", flush=True)
    finally:
        hook.remove()

    results = {
        name: dict(nfe=nfe, forward_calls_total=calls[name], wall_seconds=seconds[name],
                   images_per_second=samples / seconds[name], speedup_vs_ddpm=seconds["ddpm"] / seconds[name])
        for name, (nfe, _) in variants.items()
    }
    return {name: torch.cat(batches) for name, batches in images.items()}, results


def main():
    args, source, device = options()
    torch.set_num_threads(source["cpu_threads"])
    upstream = load_upstream(args.deis_source)
    diffusion, _, _ = make_diffusions(source["steps"], source["schedule"], None, source["target_beta"])
    baseline = load_ema(make_unet(source["channels"], source["blocks"]),
                        args.baseline_run / "ddpm.pt", source["baseline_updates"]).to(device)
    classifier = DigitColorClassifier()
    weights = torch.load(args.baseline_run / "classifier.pt", map_location="cpu", weights_only=True)
    classifier.load_state_dict(weights)
    classifier = classifier.to(device).eval()

    data_dir = args.data_dir or Path(source["data_dir"])
    test = colored_mnist(data_dir, train=False, seed=source["color_seed"], download=args.download)
    test_rng = torch.Generator().manual_seed(source["seed"] + 1)
    test_indices = torch.randperm(len(test[0]), generator=test_rng)[:args.samples]
    real_images, real_digits, real_colors = (tensor[test_indices] for tensor in test)
    del test
    if source["smoke"]:
        print("Smoke checkpoint: metrics verify the pipeline only.", flush=True)

    variants = {"ddpm": (diffusion.num_timesteps, partial(sample_reverse, diffusion, baseline))}
    samplers = {}
    for nfe in args.nfe:
        for order in args.orders:
            name = f"deis_r{order}_nfe{nfe}" if order else f"ddim_nfe{nfe}"
            sampler = DiscreteDEIS(upstream, diffusion, nfe=nfe, order=order, grid=args.grid)
            samplers[name] = sampler
            variants[name] = (nfe, partial(sampler.sample, baseline))
            print(f"{name}: forward times {sampler.timesteps}", flush=True)

    generated, results = benchmark(baseline, variants, samples=args.samples, batch_size=args.batch_size,
                                   seed=source["seed"], device=device)
    real_features, digits, colors = representations(classifier, real_images, args.batch_size, device)
    real_histogram = digit_color_histogram(real_digits, real_colors)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_snr(diffusion, real_images, args.run_dir / "snr.csv")
    for name, images in {"real": real_images, **generated}.items():
        save_image(images[:64].float() / 255, args.run_dir / f"{name}.png", nrow=8)
        if name == "real":
            continue
        features, prediction, color = representations(classifier, images, args.batch_size, device)
        histogram = digit_color_histogram(prediction, color)
        results[name].update(frechet_colored_mnist=frechet(real_features, features),
                             digit_color_tv=float((histogram - real_histogram).abs().sum() / 2))
        if name in samplers:
            sampler = samplers[name]
            results[name].update(order=sampler.order, effective_order=sampler.degree,
                                 forward_timesteps=sampler.timesteps, schedule_log_snr=sampler.log_snr)

    report = dict(paper="arXiv:2204.13902v1", upstream_tag="v0.1",
                  baseline_run=str(args.baseline_run.resolve()), smoke=source["smoke"],
                  baseline_config=source, device=str(device), torch_version=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  samples=args.samples, batch_size=args.batch_size, grid=args.grid,
                  classifier_digit_accuracy=float((digits == real_digits).float().mean()),
                  classifier_color_accuracy=float((colors == real_colors).float().mean()),
                  methods=results)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (args.run_dir / "metrics.json").write_text(summary + "\n")
    columns = ("nfe", "order", "effective_order", "forward_calls_total", "wall_seconds",
               "images_per_second", "speedup_vs_ddpm", "frechet_colored_mnist", "digit_color_tv")
    with (args.run_dir / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("method", *columns))
        for name, metrics in results.items():
            writer.writerow((name, *(metrics.get(key, "") for key in columns)))
    print(f"Saved metrics and grids to {args.run_dir}", flush=True)


if __name__ == "__main__":
    main()
