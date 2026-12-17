import argparse
import csv
from functools import partial
import json
import math
from pathlib import Path
import sys
import time

import torch
from torchvision.utils import save_image

from sampler import make_diffusion

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "colored_mnist_daed"))
from data import colored_mnist, quantize
from guided_diffusion.gaussian_diffusion import get_named_beta_schedule
from method import make_unet
from metrics import DigitColorClassifier, digit_color_histogram, frechet, representations
from run import write_snr
from sweep import load_ema
from vae import fit_vae


def options():
    parser = argparse.ArgumentParser(description="Benchmark the official ES-DDPM sampler on Colored MNIST")
    parser.add_argument("--es-ddpm-source", type=Path, required=True, help="official ES-DDPM checkout")
    parser.add_argument("--baseline-run", type=Path, default=PROJECT / "colored_mnist_daed/runs/daed_default")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, help="MNIST root; defaults to the DAED configuration")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:N, or cpu")
    parser.add_argument("--stop-steps", nargs="+", type=int, help="T' values; default 20 50 100 200 for T=500")
    parser.add_argument("--samples", type=int, help="defaults to the DAED configuration")
    parser.add_argument("--batch-size", type=int, help="sampling batch size; defaults to the DAED configuration")
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--vae-checkpoint", type=Path, help="defaults to vae.pt inside the output directory")
    parser.add_argument("--vae-epochs", type=int, default=20)
    parser.add_argument("--vae-batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--vae-lr", type=float, default=1e-3)
    parser.add_argument("--vae-pixel-variance", type=float, default=0.1)
    args = parser.parse_args()

    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("select an available CPU or CUDA device")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        parser.error("CUDA device index is outside the visible device list")
    if args.run_dir.resolve() == args.baseline_run.resolve():
        parser.error("use a separate output directory for the ES-DDPM benchmark")

    for name in ("config.json", "ddpm.pt", "classifier.pt"):
        if not (args.baseline_run / name).is_file():
            parser.error(f"missing {args.baseline_run / name}")
    source = json.loads((args.baseline_run / "config.json").read_text())
    if args.samples is None:
        args.samples = source["samples"]
    if args.batch_size is None:
        args.batch_size = source["batch_size"]
    if args.cpu_threads is None:
        args.cpu_threads = source["cpu_threads"]
    total_steps = source["steps"]
    if args.stop_steps is None:
        args.stop_steps = sorted({max(1, round(total_steps * fraction)) for fraction in (0.04, 0.1, 0.2, 0.4)})
    if len(set(args.stop_steps)) != len(args.stop_steps) or any(not 1 <= n < total_steps for n in args.stop_steps):
        parser.error(f"provide distinct stopping steps between 1 and {total_steps - 1}")
    if not 2 <= args.samples <= 10_000:
        parser.error("use between 2 and 10000 samples")
    positive = (args.batch_size, args.cpu_threads, args.vae_epochs, args.vae_batch_size,
                args.latent_dim, args.vae_lr, args.vae_pixel_variance)
    if any(not math.isfinite(value) or value <= 0 for value in positive):
        parser.error("batch sizes, thread count, and VAE settings must be positive and finite")
    return args, source, device


@torch.inference_mode()
def benchmark(diffusion, model, vae, *, stop_steps, latent_dim, samples, batch_size, seed, device):
    # None starts from Gaussian noise. Zero returns the decoder output unchanged.
    variants = {"ddpm": None, "vae": 0, **{f"es_ddpm_t{step}": step for step in stop_steps}}
    images = {name: [] for name in variants}
    expected = {name: (diffusion.num_timesteps, 0) if step is None else (step, 1)
                for name, step in variants.items()}
    seconds = dict.fromkeys(variants, 0.0)
    model_calls = dict.fromkeys(variants, 0)
    decoder_calls = dict.fromkeys(variants, 0)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    image_rng = torch.Generator(device=device).manual_seed(seed + 10_000)
    latent_rng = torch.Generator(device=device).manual_seed(seed + 20_000)
    warmup_size = min(samples, batch_size)
    warmup_noise = torch.randn(warmup_size, 3, 28, 28, device=device, generator=image_rng)
    warmup_latent = torch.randn(warmup_size, latent_dim, device=device, generator=latent_rng)
    warmup_steps = torch.full((warmup_size,), diffusion.num_timesteps - 1, device=device)
    diffusion.p_sample(model, warmup_noise, warmup_steps)
    warmup_images = vae.decoder(warmup_latent)
    diffusion.p_sample_loop(model, warmup_images.shape, noise=warmup_images, denoise_steps=1, device=device)
    synchronize()

    def count_forward(calls, _module, _inputs):
        calls[name] += 1

    hooks = (model.register_forward_pre_hook(partial(count_forward, model_calls)),
             vae.decoder.register_forward_pre_hook(partial(count_forward, decoder_calls)))
    try:
        for batch, start in enumerate(range(0, samples, batch_size)):
            size = min(batch_size, samples - start)
            noise = torch.randn(size, 3, 28, 28, device=device, generator=image_rng)
            latent = torch.randn(size, latent_dim, device=device, generator=latent_rng)
            order = variants if batch % 2 == 0 else reversed(variants)
            for name in order:
                step = variants[name]
                torch.manual_seed(seed + 30_000 + batch)
                synchronize()
                started = time.perf_counter()
                if step is None:
                    output = diffusion.p_sample_loop(model, noise.shape, noise=noise, device=device)
                else:
                    output = vae.decoder(latent)
                    if step:
                        # The authors' loop applies q(x_T' | decoded image) internally.
                        output = diffusion.p_sample_loop(model, output.shape, noise=output,
                                                         denoise_steps=step, device=device)
                synchronize()
                seconds[name] += time.perf_counter() - started
                actual = model_calls[name], decoder_calls[name]
                target = tuple((batch + 1) * calls for calls in expected[name])
                if actual != target:
                    raise RuntimeError(f"{name} (DDPM, decoder) calls: observed {actual}, expected {target}")
                if not torch.isfinite(output).all():
                    raise FloatingPointError(f"{name}: non-finite output")
                images[name].append(quantize(output).cpu())
            if (batch + 1) % 10 == 0 or start + size == samples:
                print(f"Sampled {start + size}/{samples} images per method", flush=True)
    finally:
        for hook in hooks:
            hook.remove()

    results = {}
    for name, (ddpm_nfe, decoder_nfe) in expected.items():
        step = variants[name]
        alpha_bar = float(diffusion.alphas_cumprod[step - 1]) if step else None
        results[name] = dict(
            start_step=diffusion.num_timesteps if step is None else step,
            start_alpha_bar=alpha_bar,
            start_log_snr=math.log(alpha_bar) - math.log1p(-alpha_bar) if alpha_bar is not None else None,
            ddpm_nfe=ddpm_nfe, decoder_nfe=decoder_nfe, total_nfe=ddpm_nfe + decoder_nfe,
            ddpm_forward_calls_total=model_calls[name], decoder_forward_calls_total=decoder_calls[name],
            wall_seconds=seconds[name], images_per_second=samples / seconds[name],
            speedup_vs_ddpm=seconds["ddpm"] / seconds[name],
        )
    return {name: torch.cat(batches) for name, batches in images.items()}, results


def main():
    args, source, device = options()
    torch.set_num_threads(args.cpu_threads)
    betas = get_named_beta_schedule(source["schedule"], source["steps"])
    diffusion = make_diffusion(args.es_ddpm_source, betas)
    baseline = load_ema(make_unet(source["channels"], source["blocks"]),
                        args.baseline_run / "ddpm.pt", source["baseline_updates"]).to(device)
    classifier = DigitColorClassifier()
    classifier.load_state_dict(torch.load(args.baseline_run / "classifier.pt", map_location="cpu", weights_only=True))
    classifier = classifier.to(device).eval()

    data_dir = args.data_dir or Path(source["data_dir"])
    test = colored_mnist(data_dir, train=False, seed=source["color_seed"], download=args.download)
    test_rng = torch.Generator().manual_seed(source["seed"] + 1)
    indices = torch.randperm(len(test[0]), generator=test_rng)[:args.samples]
    real_images, real_digits, real_colors = (tensor[indices] for tensor in test)
    del test
    vae_path = args.vae_checkpoint or args.run_dir / "vae.pt"
    vae_settings = dict(latent_dim=args.latent_dim, batch_size=args.vae_batch_size, lr=args.vae_lr,
                        pixel_variance=args.vae_pixel_variance, seed=source["seed"] + 100,
                        color_seed=source["color_seed"], train_limit=128 if source["smoke"] else None)
    vae, history = fit_vae(vae_path, vae_settings, args.vae_epochs, device, data_dir, args.download)
    generated, results = benchmark(diffusion, baseline, vae, stop_steps=args.stop_steps, latent_dim=args.latent_dim,
                                   samples=args.samples, batch_size=args.batch_size, seed=source["seed"], device=device)

    real_features, digits, colors = representations(classifier, real_images, args.batch_size, device)
    real_histogram = digit_color_histogram(real_digits, real_colors)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_snr(diffusion, real_images, args.run_dir / "snr.csv")
    save_image(real_images[:64].float() / 255, args.run_dir / "real.png", nrow=8)
    for name, images in generated.items():
        features, prediction, color = representations(classifier, images, args.batch_size, device)
        histogram = digit_color_histogram(prediction, color)
        results[name].update(frechet_colored_mnist=frechet(real_features, features),
                             digit_color_tv=float((histogram - real_histogram).abs().sum() / 2))
        save_image(images[:64].float() / 255, args.run_dir / f"{name}.png", nrow=8)

    report = dict(paper="arXiv:2205.12524v2", upstream_source=str(args.es_ddpm_source.resolve()),
                  baseline_run=str(args.baseline_run.resolve()), baseline_config=source,
                  smoke=source["smoke"], data_dir=str(data_dir.resolve()), samples=args.samples,
                  batch_size=args.batch_size, device=str(device), cpu_threads=args.cpu_threads,
                  torch_version=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  stop_steps=args.stop_steps, vae_checkpoint=str(vae_path.resolve()), vae_settings=vae_settings,
                  vae_training=history, classifier_digit_accuracy=float((digits == real_digits).float().mean()),
                  classifier_color_accuracy=float((colors == real_colors).float().mean()), methods=results)
    (args.run_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    columns = tuple(results["ddpm"])
    with (args.run_dir / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("method", *columns))
        writer.writeheader()
        writer.writerows(dict(method=name, **metrics) for name, metrics in results.items())
    print(f"Saved metrics and grids to {args.run_dir}", flush=True)


if __name__ == "__main__":
    main()
