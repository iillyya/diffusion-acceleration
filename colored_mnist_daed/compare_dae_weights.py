import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torchvision.utils import save_image

from data import colored_mnist, quantize
from method import denoise_once, make_diffusions, make_unet, sample_reverse
from metrics import DigitColorClassifier, digit_color_histogram, frechet, representations
from run import benchmark


def copy_ema(model, checkpoint):
    with torch.no_grad():
        for parameter, average in zip(model.parameters(), checkpoint["ema"], strict=True):
            parameter.copy_(average)


@torch.inference_mode()
def paired_generated(diffusion, dae_diffusion, ddpm, raw, ema, k, count, batch_size, seed, device):
    batches = {name: [] for name in ("ddpm", "dae_raw", "dae_ema")}
    rng = torch.Generator(device=device).manual_seed(seed + 10_000)
    # Match the initial-noise stream of the original DDPM/DAED benchmark.
    torch.randn(min(count, batch_size), 3, 28, 28, generator=rng, device=device)
    for index, start in enumerate(range(0, count, batch_size)):
        size = min(batch_size, count - start)
        noise = torch.randn(size, 3, 28, 28, generator=rng, device=device)
        torch.manual_seed(seed + 30_000 + index)
        at_switch = sample_reverse(diffusion, ddpm, noise, stop_at=k)
        outputs = {
            "ddpm": sample_reverse(diffusion, ddpm, at_switch, start_at=k),
            "dae_raw": denoise_once(dae_diffusion, raw, at_switch),
            "dae_ema": denoise_once(dae_diffusion, ema, at_switch),
        }
        for name, images in outputs.items():
            if not torch.isfinite(images).all():
                raise FloatingPointError(f"Non-finite output in {name}")
            batches[name].append(quantize(images).cpu())
        if (index + 1) % 10 == 0 or start + size == count:
            print(f"Sampling: {start + size}/{count} per variant", flush=True)
    return {name: torch.cat(chunks) for name, chunks in batches.items()}


def write_report(run_dir, filename, report, methods):
    run_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(report, methods=methods), indent=2) + "\n"
    (run_dir / filename).write_text(text)
    print(text, end="")


def main():
    parser = argparse.ArgumentParser(description="Compare raw and EMA weights from one trained DAE")
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", type=int, default=33)
    parser.add_argument("--dae-checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--generation-seed", type=int,
                        help="change sampling randomness while keeping the test reference fixed")
    parser.add_argument("--reference-offset", type=int, default=0,
                        help="skip this many examples in the fixed test permutation")
    parser.add_argument("--timing-only", action="store_true",
                        help="benchmark independent DDPM and raw-weight DAED generation without quality evaluation")
    args = parser.parse_args()
    device = torch.device(args.device)
    if not 2 <= args.samples <= 10_000:
        parser.error("--samples must be between 2 and 10000")
    if not 0 <= args.reference_offset <= 10_000 - args.samples:
        parser.error("--reference-offset and --samples must fit in the 10000-example test set")
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("choose an available CPU or CUDA device")
    if args.run_dir.resolve() == args.baseline_run.resolve():
        parser.error("use a separate output directory")

    baseline = args.baseline_run
    config = json.loads((baseline / "config.json").read_text())
    generation_seed = config["seed"] if args.generation_seed is None else args.generation_seed
    batch_size = config["batch_size"]
    torch.set_num_threads(config["cpu_threads"])
    architecture = config["channels"], config["blocks"]
    diffusion, dae_diffusion, k = make_diffusions(config["steps"], config["schedule"], args.split, config["target_beta"])

    ddpm = make_unet(*architecture)
    state = torch.load(baseline / "ddpm.pt", map_location="cpu", weights_only=True)
    if state["step"] != config["baseline_updates"]:
        raise ValueError("The DDPM checkpoint has not reached its configured update count")
    ddpm.load_state_dict(state["model"])
    copy_ema(ddpm, state)
    del state
    checkpoint = args.dae_checkpoint or baseline / f"daed_k{k}.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    raw = make_unet(*architecture, dae=True)
    raw.load_state_dict(state["model"])
    report = dict(samples=args.samples, batch_size=batch_size, device=str(device),
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  split=k, beta_dae=float(dae_diffusion.betas[0]), dae_updates=state["step"],
                  dae_checkpoint=str(checkpoint.resolve()))
    if args.generation_seed is not None:
        report["generation_seed"] = generation_seed
    if args.timing_only:
        del state
        for model in (ddpm, raw):
            model.eval().to(device)
        timing_args = SimpleNamespace(samples=args.samples, batch_size=batch_size, seed=generation_seed)
        _, measurements = benchmark(diffusion, ddpm, {k: (dae_diffusion, raw)}, timing_args, device)
        methods = dict(ddpm=measurements["ddpm"], dae_raw=measurements[f"daed_k{k}"])
        report["torch_version"] = str(torch.__version__)
        write_report(args.run_dir, "timing.json", report, methods)
        return

    ema = make_unet(*architecture, dae=True)
    ema.load_state_dict(state["model"])
    copy_ema(ema, state)
    del state
    for model in (ddpm, raw, ema):
        model.eval().to(device)

    evaluator = DigitColorClassifier()
    evaluator.load_state_dict(torch.load(baseline / "classifier.pt", map_location="cpu", weights_only=True))
    evaluator.eval().to(device)
    test = colored_mnist(args.data_dir or Path(config["data_dir"]), train=False,
                        seed=config["color_seed"], download=args.download)
    test_rng = torch.Generator().manual_seed(config["seed"] + 1)
    start = args.reference_offset
    indices = torch.randperm(len(test[0]), generator=test_rng)[start:start + args.samples]
    if start:
        report["reference_offset"] = start
    real, digit_labels, color_labels = (tensor[indices] for tensor in test)
    reference_features, _, _ = representations(evaluator, real, batch_size, device)
    reference_histogram = digit_color_histogram(digit_labels, color_labels)
    samples = paired_generated(diffusion, dae_diffusion, ddpm, raw, ema, k, args.samples,
                               batch_size, generation_seed, device)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    methods = {}
    for name, images in samples.items():
        features, digits, colors = representations(evaluator, images, batch_size, device)
        histogram = digit_color_histogram(digits, colors)
        methods[name] = dict(nfe=config["steps"] if name == "ddpm" else config["steps"] - k + 1,
                             frechet_colored_mnist=frechet(reference_features, features),
                             digit_color_tv=float((histogram - reference_histogram).abs().sum() / 2))
        save_image(images[:64].float() / 255, args.run_dir / f"{name}.png", nrow=8)
    write_report(args.run_dir, "weight_comparison.json", report, methods)


if __name__ == "__main__":
    main()
