import argparse
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch
from torchvision.utils import save_image

from hsivi import fit, load_trained, load_upstream, make_bridge, make_model, sample, synchronize

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "colored_mnist_daed"))
from data import colored_mnist, quantize
from method import make_diffusions, make_unet, sample_reverse
from metrics import DigitColorClassifier, digit_color_histogram, frechet, representations
from run import save_checkpoint, write_snr
from sweep import load_ema


def options():
    parser = argparse.ArgumentParser(description="Train and benchmark HSIVI-SM on a pretrained Colored MNIST DDPM")
    parser.add_argument("--hsivi-source", type=Path, required=True, help="official HSIVI checkout")
    parser.add_argument("--baseline-run", type=Path, default=PROJECT / "colored_mnist_daed/runs/daed_default")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, help="MNIST root (default: DAED config)")
    parser.add_argument("--download", action="store_true", help="download MNIST for evaluation")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:N, or cpu")
    parser.add_argument("--nfe", type=int, default=5)
    parser.add_argument("--samples", type=int, help="default: DAED sample count")
    parser.add_argument("--batch-size", type=int, help="sampling batch size (default: DAED setting)")
    parser.add_argument("--train-batch-size", type=int, default=64)
    parser.add_argument("--train-iters", type=int, default=10_000, help="number of critic updates")
    parser.add_argument("--critic-updates", type=int, default=20, help="update φ once every N critic iterations")
    parser.add_argument("--save-every", type=int, default=500, help="checkpoint interval in critic iterations")
    parser.add_argument("--checkpoint", type=Path, help="default: hsivi.pt in the run directory")
    parser.add_argument("--eval-only", action="store_true", help="benchmark a saved sampler without training")
    args = parser.parse_args()

    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    if device.type == "cuda" and (not torch.cuda.is_available() or
                                  (device.index is not None and device.index >= torch.cuda.device_count())):
        parser.error("select an available CUDA device")
    if device.type not in ("cpu", "cuda"):
        parser.error("select CPU or CUDA")
    if args.baseline_run.resolve() == args.run_dir.resolve():
        parser.error("use a separate output directory for the HSIVI run")
    for name in ("config.json", "ddpm.pt", "classifier.pt"):
        if not (args.baseline_run / name).is_file():
            parser.error(f"missing {args.baseline_run / name}")
    source = json.loads((args.baseline_run / "config.json").read_text())
    args.samples = source["samples"] if args.samples is None else args.samples
    args.batch_size = source["batch_size"] if args.batch_size is None else args.batch_size
    args.checkpoint = args.checkpoint or args.run_dir / "hsivi.pt"
    if args.checkpoint.resolve().parent == args.baseline_run.resolve():
        parser.error("store the HSIVI checkpoint outside the DAED run directory")
    if not 2 <= args.samples <= 10_000 or min(args.batch_size, args.train_batch_size, args.save_every,
                                             args.critic_updates) < 1:
        parser.error("use 2–10000 samples and positive batch sizes and update intervals")
    if not args.eval_only and args.train_iters < args.critic_updates:
        parser.error("--train-iters must allow at least one φ update")
    if args.eval_only and not args.checkpoint.is_file():
        parser.error(f"missing HSIVI checkpoint {args.checkpoint}")
    return args, source, device


@torch.inference_mode()
def benchmark(variants, *, samples, batch_size, seed, device):
    images = {name: [] for name in variants}
    seconds = {name: [] for name in variants}
    counts = dict.fromkeys(variants, 0)
    count = 0

    def count_forward(_module, _inputs):
        nonlocal count
        count += 1

    rng = torch.Generator(device=device).manual_seed(seed + 10_000)
    warmup = torch.randn(min(samples, batch_size), 3, 28, 28, generator=rng, device=device)
    for _, _, draw in variants.values():
        draw(warmup)
    synchronize(device)

    hooks = [network.register_forward_pre_hook(count_forward) for _, network, _ in variants.values()]
    try:
        for batch, start in enumerate(range(0, samples, batch_size)):
            size = min(batch_size, samples - start)
            noise = torch.randn(size, 3, 28, 28, generator=rng, device=device)
            for name in (variants if batch % 2 == 0 else reversed(variants)):
                nfe, _, draw = variants[name]
                torch.manual_seed(seed + 30_000 + batch)
                count = 0
                synchronize(device)
                started = time.perf_counter()
                output = draw(noise)
                synchronize(device)
                seconds[name].append(time.perf_counter() - started)
                if count != nfe:
                    raise RuntimeError(f"{name}: observed {count} calls, expected {nfe}")
                counts[name] += count
                if not torch.isfinite(output).all():
                    raise FloatingPointError(f"{name}: non-finite output")
                images[name].append(quantize(output).cpu())
            if (batch + 1) % 10 == 0 or start + size == samples:
                print(f"Sampled {start + size}/{samples} images per method", flush=True)
    finally:
        for hook in hooks:
            hook.remove()

    results = {}
    baseline_seconds = sum(seconds["ddpm"])
    for name, (nfe, _, _) in variants.items():
        wall = sum(seconds[name])
        results[name] = dict(nfe=nfe, forward_calls_total=counts[name], wall_seconds=wall,
                             batch_wall_seconds=seconds[name], images_per_second=samples / wall,
                             speedup_vs_ddpm=baseline_seconds / wall)
    return {name: torch.cat(batches) for name, batches in images.items()}, results


def main():
    args, source, device = options()
    torch.set_num_threads(source["cpu_threads"])
    upstream = load_upstream(args.hsivi_source)
    revision = subprocess.run(["git", "-C", str(args.hsivi_source), "rev-parse", "HEAD"],
                              capture_output=True, text=True)
    upstream_commit = revision.stdout.strip() if revision.returncode == 0 else None
    diffusion, _, _ = make_diffusions(source["steps"], source["schedule"], None, source["target_beta"])
    bridge = make_bridge(diffusion, args.nfe, device)
    nodes = bridge.timesteps.tolist()
    baseline_path = args.baseline_run / "ddpm.pt"
    digest = hashlib.sha256()
    with baseline_path.open("rb") as file:
        for chunk in iter(partial(file.read, 1024 * 1024), b""):
            digest.update(chunk)
    teacher_hash = digest.hexdigest()
    signature = dict(teacher_sha256=teacher_hash, schedule=source["schedule"], steps=source["steps"],
                     bridge_indices=nodes, upstream_commit=upstream_commit, seed=source["seed"])
    teacher = load_ema(make_unet(source["channels"], source["blocks"]),
                       baseline_path, source["baseline_updates"]).to(device)
    settings = dict(batch_size=args.train_batch_size, critic_updates_per_phi=args.critic_updates)
    state = None
    if args.checkpoint.is_file():
        state = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
        if state["signature"] != signature:
            raise ValueError(f"{args.checkpoint} uses a different DDPM, bridge, seed, or upstream version")
        if not args.eval_only and state["settings"] != settings:
            raise ValueError(f"{args.checkpoint} uses different training settings")
        print(f"HSIVI checkpoint at iteration {state['iteration']}: {args.checkpoint}", flush=True)
    reuse = args.eval_only or (state is not None and state["iteration"] >= args.train_iters)
    if reuse and not state["ema"]["num_updates"]:
        raise ValueError("the checkpoint has no φ updates yet; continue training before evaluation")

    data_dir = args.data_dir or Path(source["data_dir"])
    test = colored_mnist(data_dir, train=False, seed=source["color_seed"], download=args.download)
    test_rng = torch.Generator().manual_seed(source["seed"] + 1)
    indices = torch.randperm(len(test[0]), generator=test_rng)[:args.samples]
    real_images, real_digits, real_colors = (tensor[indices] for tensor in test)
    del test
    if source["smoke"]:
        print("DAED smoke checkpoint: quality metrics only verify the pipeline", flush=True)

    print(f"HSIVI bridge on DDPM indices: {nodes}", flush=True)
    model = make_model(upstream, teacher, bridge, train=not reuse)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if reuse:
        training = load_trained(model, state)
    else:
        training = fit(upstream, model, bridge, signature, settings, args, source["seed"], state, save_checkpoint)
    del state

    name = f"hsivi_nfe{args.nfe}"
    variants = {
        "ddpm": (diffusion.num_timesteps, teacher, partial(sample_reverse, diffusion, teacher)),
        name: (args.nfe, model.phinet, partial(sample, model, bridge)),
    }
    generated, results = benchmark(variants, samples=args.samples, batch_size=args.batch_size,
                                   seed=source["seed"], device=device)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    log_snr = write_snr(diffusion, real_images, args.run_dir / "snr.csv")
    results[name]["ddpm_timestep_indices"] = nodes

    classifier = DigitColorClassifier()
    classifier.load_state_dict(torch.load(args.baseline_run / "classifier.pt", map_location="cpu", weights_only=True))
    classifier = classifier.to(device).eval()
    real_features, digits, colors = representations(classifier, real_images, args.batch_size, device)
    real_histogram = digit_color_histogram(real_digits, real_colors)
    for variant, images in {"real": real_images, **generated}.items():
        save_image(images[:64].float() / 255, args.run_dir / f"{variant}.png", nrow=8)
        if variant != "real":
            features, prediction, color = representations(classifier, images, args.batch_size, device)
            histogram = digit_color_histogram(prediction, color)
            results[variant].update(frechet_colored_mnist=frechet(real_features, features),
                                    digit_color_tv=float((histogram - real_histogram).abs().sum() / 2))

    report = dict(paper="arXiv:2310.17153", upstream_commit=upstream_commit,
                  baseline_run=str(args.baseline_run.resolve()), baseline_config=source,
                  teacher_sha256=teacher_hash, smoke=source["smoke"],
                  checkpoint=str(args.checkpoint.resolve()), training=training,
                  device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  platform=platform.platform(), torch_version=str(torch.__version__), cpu_threads=torch.get_num_threads(),
                  samples=args.samples, batch_size=args.batch_size, eta=model.config.eta,
                  bridge_log_snr_dataset=log_snr[nodes].tolist(),
                  classifier_digit_accuracy=float((digits == real_digits).float().mean()),
                  classifier_color_accuracy=float((colors == real_colors).float().mean()), methods=results)
    (args.run_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    columns = ("nfe", "forward_calls_total", "wall_seconds", "images_per_second", "speedup_vs_ddpm",
               "frechet_colored_mnist", "digit_color_tv")
    with (args.run_dir / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("method", *columns))
        for variant, metrics in results.items():
            writer.writerow((variant, *(metrics[key] for key in columns)))
    print(f"Saved metrics and grids to {args.run_dir}", flush=True)


if __name__ == "__main__":
    main()
