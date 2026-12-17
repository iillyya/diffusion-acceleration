import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torchvision.utils import save_image

from data import colored_mnist, normalize, quantize
from method import denoise_once, make_diffusions, make_unet, sample_reverse
from metrics import DigitColorClassifier, digit_color_histogram, frechet, representations


def options():
    parser = argparse.ArgumentParser(description="DDPM vs. DAED on red/green Colored MNIST")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="download MNIST if missing")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:N, or cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--color-seed", type=int, default=1234)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--schedule", choices=("linear", "cosine"), default="linear")
    parser.add_argument("--split", action="append", type=int, help="one-based forward k; repeat to sweep")
    parser.add_argument("--target-beta", type=float, default=0.1, help="target merged beta for automatic split")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--baseline-updates", type=int, default=50_000)
    parser.add_argument("--dae-updates", type=int, default=10_000)
    parser.add_argument("--classifier-epochs", type=int, default=5)
    parser.add_argument("--samples", type=int, default=5_000)
    parser.add_argument("--save-every", type=int, default=2_000)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="tiny real-data training and sampling check")
    args = parser.parse_args()
    if args.smoke:
        args.steps, args.schedule, args.split = 8, "cosine", [3]
        args.channels, args.blocks, args.batch_size = 32, 1, 4
        args.baseline_updates, args.dae_updates, args.classifier_epochs = 2, 2, 1
        args.samples = 8
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu --smoke for a local check.")
    if device.type not in ("cuda", "cpu"):
        parser.error("use a CUDA or CPU device")
    if args.steps < 3 or (args.schedule == "linear" and args.steps <= 20):
        parser.error("use at least 3 cosine steps or more than 20 linear steps")
    if args.channels < 32 or args.channels % 32 or args.blocks < 1:
        parser.error("channels must be a positive multiple of 32, and blocks must be positive")
    positive = (args.batch_size, args.baseline_updates, args.dae_updates,
                args.classifier_epochs, args.save_every, args.cpu_threads)
    if min(positive) < 1 or not (2 <= args.samples <= 10_000) or not (0 < args.target_beta < 1):
        parser.error("use positive training settings, 2–10000 samples, and beta strictly between 0 and 1")
    if args.split and (len(set(args.split)) != len(args.split) or any(not 2 <= k < args.steps for k in args.split)):
        parser.error("provide distinct split values between 2 and steps-1")
    return args, device


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def fit_diffusion(model, diffusion, images, path, args, device, *, dae, seed):
    updates = args.dae_updates if dae else args.baseline_updates
    model = model.to(device)
    ema = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)
    first_step = 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        ema = [parameter.to(device) for parameter in state["ema"]]
        first_step = state["step"]
        del state
        print(f"{path.stem}: checkpoint at update {first_step}", flush=True)

    rng = torch.Generator()
    model.train()
    for step in range(first_step, updates):
        rng.manual_seed(seed + step)
        torch.manual_seed(seed + step)
        indices = torch.randint(len(images), (args.batch_size,), generator=rng)
        clean = normalize(images[indices], device)
        t = torch.zeros(len(clean), dtype=torch.long, device=device)
        if not dae:
            t.random_(diffusion.num_timesteps)
        loss = diffusion.training_losses(model, clean, t, dae_only=dae)["loss"].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for average, parameter in zip(ema, model.parameters()):
                average.lerp_(parameter, 0.0001)
        completed = step + 1
        if completed % args.save_every == 0 or completed == updates:
            loss_value = loss.item()
            if not np.isfinite(loss_value):
                raise FloatingPointError(f"{path.stem}: non-finite loss at update {completed}")
            save_checkpoint(path, dict(step=completed, model=model.state_dict(),
                                       optimizer=optimizer.state_dict(), ema=ema))
            print(f"{path.stem}: {completed}/{updates}, loss={loss_value:.5f}", flush=True)
    with torch.no_grad():
        for parameter, average in zip(model.parameters(), ema):
            parameter.copy_(average)
    return model.eval()


def fit_classifier(train, args, device):
    torch.manual_seed(args.seed)
    evaluator = DigitColorClassifier().to(device)
    path = args.run_dir / "classifier.pt"
    if path.exists():
        evaluator.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return evaluator.eval()
    images, digits, colors = train
    optimizer = torch.optim.AdamW(evaluator.parameters(), lr=1e-3)
    batch_size = max(args.batch_size, 128)
    for epoch in range(args.classifier_epochs):
        for batch in torch.randperm(len(images)).split(batch_size):
            _, digit_scores, color_scores = evaluator(normalize(images[batch], device))
            loss = cross_entropy(digit_scores, digits[batch].to(device))
            loss = loss + cross_entropy(color_scores, colors[batch].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        print(f"Quality classifier: epoch {epoch + 1}/{args.classifier_epochs}", flush=True)
    save_checkpoint(path, evaluator.state_dict())
    return evaluator.eval()


def write_snr(diffusion, images, path):
    energy = sum(float(normalize(batch, "cpu").square().sum(dtype=torch.float64))
                 for batch in images.split(256)) / images.numel()
    alpha_bar = diffusion.alphas_cumprod
    log_schedule = np.log(alpha_bar) - np.log1p(-alpha_bar)
    with path.open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["forward_step", "alpha_bar", "log_snr_schedule", "log_snr_dataset"])
        for t, (alpha, log_snr) in enumerate(zip(alpha_bar, log_schedule), start=1):
            writer.writerow([t, alpha, log_snr, log_snr + np.log(energy)])
    return log_schedule + np.log(energy)


@torch.inference_mode()
def reconstruction(diffusion, baseline, denoisers, images, args, device):
    errors = {}
    for split, (dae, model) in denoisers.items():
        absolute = dict(ddpm=0.0, daed=0.0)
        rng = torch.Generator(device=device).manual_seed(args.seed + 20_000)
        torch.manual_seed(args.seed + 21_000)
        for batch in images.split(args.batch_size):
            clean = normalize(batch, device)
            t = torch.full((len(batch),), split - 1, device=device, dtype=torch.long)
            noise = torch.randn(clean.shape, device=device, generator=rng)
            noisy = diffusion.q_sample(clean, t, noise=noise)
            restored = sample_reverse(diffusion, baseline, noisy, start_at=split)
            absolute["ddpm"] += (restored - clean).abs().sum().item()
            absolute["daed"] += (denoise_once(dae, model, noisy) - clean).abs().sum().item()
        errors[split] = {name: value / images.numel() for name, value in absolute.items()}
    return errors


@torch.inference_mode()
def benchmark(diffusion, baseline, denoisers, args, device):
    variants = {"ddpm": (0, None, None)}
    variants.update({f"daed_k{k}": (k, dae, model) for k, (dae, model) in denoisers.items()})
    samples = {name: [] for name in variants}
    seconds = dict.fromkeys(variants, 0.0)
    counts = dict.fromkeys(variants, 0)
    active = None

    def count_forward(_model, _inputs):
        if active is not None:
            counts[active] += 1

    handles = [baseline.register_forward_pre_hook(count_forward)]
    handles.extend(model.register_forward_pre_hook(count_forward) for _, model in denoisers.values())

    def draw(name, noise):
        split, dae, denoiser = variants[name]
        output = sample_reverse(diffusion, baseline, noise, stop_at=split)
        return denoise_once(dae, denoiser, output) if denoiser is not None else output

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    try:
        rng = torch.Generator(device=device).manual_seed(args.seed + 10_000)
        warmup = torch.randn(min(args.samples, args.batch_size), 3, 28, 28, generator=rng, device=device)
        for name in variants:
            draw(name, warmup)
        synchronize()
        for batch, start in enumerate(range(0, args.samples, args.batch_size)):
            size = min(args.batch_size, args.samples - start)
            noise = torch.randn(size, 3, 28, 28, generator=rng, device=device)
            order = list(variants) if batch % 2 == 0 else list(reversed(variants))
            for name in order:
                torch.manual_seed(args.seed + 30_000 + batch)
                synchronize()
                active = name
                started = time.perf_counter()
                output = draw(name, noise)
                synchronize()
                seconds[name] += time.perf_counter() - started
                active = None
                if not torch.isfinite(output).all():
                    raise FloatingPointError(f"{name}: non-finite generated images")
                samples[name].append(quantize(output).cpu())
            if (batch + 1) % 10 == 0 or start + size == args.samples:
                print(f"Sampling: {start + size}/{args.samples} per method", flush=True)
    finally:
        for handle in handles:
            handle.remove()

    measurements = {}
    for name, (k, _, _) in variants.items():
        batches = len(samples[name])
        expected = diffusion.num_timesteps - k + int(k > 0)
        if counts[name] != batches * expected:
            raise RuntimeError(f"{name}: {counts[name]} calls, expected {batches * expected}")
        measurements[name] = dict(nfe=expected, forward_calls_total=counts[name],
                                  wall_seconds=seconds[name], images_per_second=args.samples / seconds[name],
                                  speedup_vs_ddpm=seconds["ddpm"] / seconds[name])
    return {name: torch.cat(batches) for name, batches in samples.items()}, measurements


def main():
    args, device = options()
    torch.set_num_threads(args.cpu_threads)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    configuration = {key: str(value) if isinstance(value, Path) else value
                     for key, value in vars(args).items() if key not in ("download", "run_dir")}
    configuration_path = args.run_dir / "config.json"
    if configuration_path.exists() and json.loads(configuration_path.read_text()) != configuration:
        raise ValueError("This run directory has different settings. Use the original flags or a new directory.")
    configuration_path.write_text(json.dumps(configuration, indent=2) + "\n")

    train = colored_mnist(args.data_dir, train=True, seed=args.color_seed, download=args.download)
    test = colored_mnist(args.data_dir, train=False, seed=args.color_seed, download=args.download)
    if args.smoke:
        train = tuple(tensor[:128] for tensor in train)
    settings = [make_diffusions(args.steps, args.schedule, split, args.target_beta)
                for split in (args.split or [None])]
    diffusion = settings[0][0]
    test_rng = torch.Generator().manual_seed(args.seed + 1)
    test_indices = torch.randperm(len(test[0]), generator=test_rng)[:args.samples]
    test = tuple(tensor[test_indices] for tensor in test)
    log_snr = write_snr(diffusion, test[0], args.run_dir / "snr.csv")

    torch.manual_seed(args.seed)
    baseline = fit_diffusion(make_unet(args.channels, args.blocks), diffusion, train[0],
                             args.run_dir / "ddpm.pt", args, device, dae=False, seed=args.seed)
    denoisers = {}
    for _, dae, k in settings:
        print(f"DAED switch k={k}, beta={dae.betas[0]:.6f}, log SNR={log_snr[k - 1]:.3f}", flush=True)
        torch.manual_seed(args.seed + 1)
        model = fit_diffusion(make_unet(args.channels, args.blocks, dae=True), dae, train[0],
                              args.run_dir / f"daed_k{k}.pt", args, device, dae=True, seed=args.seed + 1)
        denoisers[k] = (dae, model)

    generated, measurements = benchmark(diffusion, baseline, denoisers, args, device)
    errors = reconstruction(diffusion, baseline, denoisers, test[0][:256], args, device)
    for _, dae, k in settings:
        measurements[f"daed_k{k}"].update(switch_step=k, merged_beta=float(dae.betas[0]),
                                           switch_log_snr=float(log_snr[k - 1]), reconstruction_mae=errors[k])

    evaluator = fit_classifier(train, args, device)
    real, digits, colors = representations(evaluator, test[0], args.batch_size, device)
    real_histogram = digit_color_histogram(test[1], test[2])
    for name, images in {"real": test[0], **generated}.items():
        save_image(images[:64].float() / 255, args.run_dir / f"{name}.png", nrow=8)
        if name == "real":
            continue
        features, prediction, color = representations(evaluator, images, args.batch_size, device)
        histogram = digit_color_histogram(prediction, color)
        measurements[name].update(frechet_colored_mnist=frechet(real, features),
                                  digit_color_tv=float((histogram - real_histogram).abs().sum() / 2))

    report = dict(smoke=args.smoke, device=str(device), torch_version=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  samples=args.samples, batch_size=args.batch_size,
                  classifier_digit_accuracy=float((digits == test[1]).float().mean()),
                  classifier_color_accuracy=float((colors == test[2]).float().mean()),
                  methods=measurements)
    summary = json.dumps(report, indent=2)
    (args.run_dir / "metrics.json").write_text(summary + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
