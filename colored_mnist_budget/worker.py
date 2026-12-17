import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.utils import save_image

from report import write_json


ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "colored_mnist_daed")]

from data import colored_mnist, quantize
from guided_diffusion.gaussian_diffusion import GaussianDiffusion
from method import denoise_once, make_diffusions, make_unet, sample_reverse
from metrics import DigitColorClassifier, digit_color_histogram, frechet, representations
from run import fit_diffusion, save_checkpoint
from sweep import load_ema


def es_sample(diffusion, model, vae, steps, latent):
    image = vae.decoder(latent)
    return diffusion.p_sample_loop(model, image.shape, noise=image, denoise_steps=steps, device=image.device)


def daed_sample(diffusion, model, dae_diffusion, dae, split, noise):
    image = sample_reverse(diffusion, model, noise, stop_at=split)
    return denoise_once(dae_diffusion, dae, image)


def respaced_ddpm(diffusion, teacher, nfe, device):
    indices = np.rint(np.linspace(0, diffusion.num_timesteps - 1, nfe)).astype(np.int64)
    alpha_bar = diffusion.alphas_cumprod[indices]
    coarse = GaussianDiffusion(betas=1 - alpha_bar / np.r_[1.0, alpha_bar[:-1]],
                               model_mean_type=diffusion.model_mean_type,
                               model_var_type=diffusion.model_var_type,
                               loss_type=diffusion.loss_type, use_lap_loss=False)
    time_map = torch.as_tensor(indices, device=device)

    def predict(image, timesteps):
        return teacher(image, diffusion._scale_timesteps(time_map[timesteps]))

    return partial(sample_reverse, coarse, predict)


def load_vae(checkpoint, config, device):
    from colored_mnist_es_ddpm.vae import ColoredMNISTVAE

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    settings = state["settings"]
    if not state["history"] or settings["color_seed"] != config["color_seed"]:
        raise ValueError(f"{checkpoint} needs a trained VAE on the same Colored MNIST dataset")
    vae = ColoredMNISTVAE(settings["latent_dim"])
    vae.load_state_dict(state["model"])
    return vae.eval().to(device), settings["latent_dim"]


def load_hsivi(jobs, source, config, teacher_path, teacher, diffusion, device):
    from colored_mnist_hsivi import hsivi

    upstream = hsivi.load_upstream(source)
    revision = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                              capture_output=True, text=True)
    digest = hashlib.sha256()
    with teacher_path.open("rb") as file:
        for chunk in iter(partial(file.read, 1024 * 1024), b""):
            digest.update(chunk)
    teacher_hash = digest.hexdigest()
    for job in jobs:
        bridge = hsivi.make_bridge(diffusion, job["denoiser_nfe"], device)
        signature = dict(teacher_sha256=teacher_hash, schedule=config["schedule"], steps=config["steps"],
                         bridge_indices=bridge.timesteps.tolist(), seed=config["seed"],
                         upstream_commit=revision.stdout.strip() if revision.returncode == 0 else None)
        checkpoint = Path(job["checkpoint"])
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True) if checkpoint.is_file() else None
        training = job.get("training")
        if state is not None and state["signature"] != signature:
            raise ValueError(f"Incompatible HSIVI checkpoint: {checkpoint}")
        if training:
            settings = {key: training[key] for key in ("batch_size", "critic_updates_per_phi")}
            if state is not None and state["settings"] != settings:
                raise ValueError(f"Different HSIVI training settings: {checkpoint}")
        needs_training = training and (state is None or state["iteration"] < training["iterations"])
        model = hsivi.make_model(upstream, teacher, bridge, train=bool(needs_training))
        if needs_training:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            args = SimpleNamespace(train_iters=training["iterations"], save_every=training["save_every"],
                                   checkpoint=checkpoint)
            print(f"Training {job['name']} for {args.train_iters} iterations", flush=True)
            hsivi.fit(upstream, model, bridge, signature, settings, args, config["seed"], state, save_checkpoint)
        else:
            if state is None or not state["ema"]["num_updates"]:
                raise ValueError(f"Missing trained HSIVI checkpoint: {checkpoint}")
            hsivi.load_trained(model, state)
        del state
        yield job["name"], (partial(hsivi.sample, model, bridge), (3, 28, 28), (model.phinet,), ())


def dae_model(job, plan, config, dae_diffusion, device):
    checkpoint = Path(job["checkpoint"])
    training = job.get("training")
    seed = config["seed"] + 1
    if training:
        torch.manual_seed(seed)
    dae = make_unet(config["channels"], config["blocks"], dae=True)
    if training:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        images = colored_mnist(Path(plan["data_dir"]), train=True, seed=config["color_seed"], download=False)[0]
        if config["smoke"]:
            images = images[:128]
        args = SimpleNamespace(dae_updates=training["updates"], batch_size=config["batch_size"],
                               save_every=config["save_every"])
        print(f"Training {job['name']} for {args.dae_updates} updates", flush=True)
        dae = fit_diffusion(dae, dae_diffusion, images, checkpoint, args, device, dae=True, seed=seed)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if not state["step"] or (training and state["step"] != training["updates"]):
        raise ValueError(f"Incomplete DAE checkpoint: {checkpoint}")
    dae.load_state_dict(state["model"])
    return dae.eval().to(device)


def prepare(jobs, plan, config, diffusion, teacher, teacher_path, device):
    samplers = {"ddpm": (partial(sample_reverse, diffusion, teacher), (3, 28, 28), (teacher,), ())}
    for job in jobs:
        if job["method"] == "Respaced DDPM":
            draw = respaced_ddpm(diffusion, teacher, job["denoiser_nfe"], device)
            samplers[job["name"]] = (draw, (3, 28, 28), (teacher,), ())
    solver_jobs = [job for job in jobs if job["method"] in ("DDIM", "DEIS")]
    if solver_jobs:
        from colored_mnist_deis.sampler import DiscreteDEIS, load_upstream

        upstream = load_upstream(Path(plan["deis_source"]))
        for job in solver_jobs:
            print(f"Preparing {job['name']}", flush=True)
            solver = DiscreteDEIS(upstream, diffusion, nfe=job["denoiser_nfe"],
                                  order=job["degree"], grid=job["grid"])
            samplers[job["name"]] = (partial(solver.sample, teacher), (3, 28, 28), (teacher,), ())

    es_jobs = [job for job in jobs if job["method"] == "ES-DDPM"]
    if es_jobs:
        from colored_mnist_es_ddpm.sampler import make_diffusion as make_es_diffusion

        es_diffusion = make_es_diffusion(Path(plan["es_source"]), diffusion.betas)
        vae, latent_dim = load_vae(plan["vae"], config, device)
        for job in es_jobs:
            draw = partial(es_sample, es_diffusion, teacher, vae, job["denoiser_nfe"])
            samplers[job["name"]] = (draw, (latent_dim,), (teacher,), (vae.decoder,))

    hsivi_jobs = [job for job in jobs if job["method"] == "HSIVI-SM"]
    if hsivi_jobs:
        samplers.update(load_hsivi(hsivi_jobs, Path(plan["hsivi_source"]), config,
                                   teacher_path, teacher, diffusion, device))
    for job in jobs:
        if job["method"] == "DAED":
            k = job["split"]
            _, dae_diffusion, _ = make_diffusions(config["steps"], config["schedule"], k, config["target_beta"])
            dae = dae_model(job, plan, config, dae_diffusion, device)
            draw = partial(daed_sample, diffusion, teacher, dae_diffusion, dae, k)
            samplers[job["name"]] = (draw, (3, 28, 28), (teacher, dae), ())
    return samplers


@torch.inference_mode()
def generate(job, sampler, plan, device):
    draw, shape, denoisers, decoders = sampler
    expected = [job["denoiser_nfe"], job["decoder_nfe"]]
    samples, batch_size, seed = plan["samples"], plan["batch_size"], plan["seed"]
    rng = torch.Generator(device=device).manual_seed(seed + (20_000 if decoders else 10_000))

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    print(f"Starting {job['name']} ({sum(expected)} NFE)", flush=True)
    draw(torch.randn((min(samples, batch_size), *shape), generator=rng, device=device))
    synchronize()

    batches, seconds = [], []
    counts = [0, 0]
    totals = [0, 0]

    def count_call(index, _module, _inputs):
        counts[index] += 1

    with ExitStack() as stack:
        for index, networks in enumerate((denoisers, decoders)):
            for network in networks:
                hook = network.register_forward_pre_hook(partial(count_call, index))
                stack.callback(hook.remove)
        for batch, start in enumerate(range(0, samples, batch_size)):
            size = min(batch_size, samples - start)
            torch.manual_seed(seed + 30_000 + batch)
            counts[:] = (0, 0)
            synchronize()
            started = time.perf_counter()
            output = draw(torch.randn((size, *shape), generator=rng, device=device))
            synchronize()
            seconds.append(time.perf_counter() - started)
            if counts != expected:
                raise RuntimeError(f"{job['name']}: got {counts} calls, expected {expected}")
            if output.shape != (size, 3, 28, 28) or not torch.isfinite(output).all():
                raise FloatingPointError(f"{job['name']}: invalid generated batch")
            totals[0] += counts[0]
            totals[1] += counts[1]
            batches.append(quantize(output).cpu())
            if (batch + 1) % 10 == 0 or start + size == samples:
                print(f"{job['name']}: {start + size}/{samples}", flush=True)
    return torch.cat(batches), dict(wall_seconds=math.fsum(seconds), batch_wall_seconds=seconds,
                                    denoiser_calls_total=totals[0], decoder_calls_total=totals[1])


def main():
    parser = argparse.ArgumentParser(description="Run one worker of the matched wall-clock benchmark.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    plan = json.loads(args.manifest.read_text())
    lane = plan["lanes"][args.index]
    output = args.manifest.parent / f"gpu{args.index}"
    output.mkdir(exist_ok=True)
    jobs = [job for job in lane["jobs"] if not (output / f"{job['name']}.json").is_file()]
    if not jobs:
        print(f"Device {lane['gpu']}: all configurations already measured", flush=True)
        return

    config = plan["config"]
    device = torch.device("cpu" if lane["gpu"] == "cpu" else "cuda:0")
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected exactly one visible CUDA device for {lane['gpu']}")
    print(f"Device {lane['gpu']}: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}",
          flush=True)
    torch.set_num_threads(config["cpu_threads"])
    baseline = Path(plan["baseline"])
    diffusion, _, _ = make_diffusions(config["steps"], config["schedule"], None, config["target_beta"])
    teacher_path = baseline / "ddpm.pt"
    teacher = load_ema(make_unet(config["channels"], config["blocks"]),
                       teacher_path, config["baseline_updates"]).to(device)
    classifier = DigitColorClassifier()
    classifier.load_state_dict(torch.load(baseline / "classifier.pt", map_location="cpu", weights_only=True))
    classifier.eval().to(device)
    real = colored_mnist(Path(plan["data_dir"]), train=False, seed=config["color_seed"], download=False)
    reference_rng = torch.Generator().manual_seed(config["seed"] + 1)
    indices = torch.randperm(len(real[0]), generator=reference_rng)[:plan["samples"]]
    if len(indices) != plan["samples"]:
        raise ValueError("The test dataset has fewer entries than requested")
    images, digits, colors = (tensor[indices] for tensor in real)
    del real
    reference, _, _ = representations(classifier, images, plan["batch_size"], device)
    histogram = digit_color_histogram(digits, colors)
    ready = [job for job in jobs if "training" not in job]
    samplers = prepare(ready, plan, config, diffusion, teacher, teacher_path, device)
    for job in jobs:
        name = job["name"]
        if "training" in job:
            sampler = prepare([job], plan, config, diffusion, teacher, teacher_path, device)[name]
        else:
            sampler = samplers.pop(name)
        generated, timing = generate(job, sampler, plan, device)
        del sampler
        features, digits, colors = representations(classifier, generated, plan["batch_size"], device)
        fd = frechet(reference, features)
        tv = float((digit_color_histogram(digits, colors) - histogram).abs().sum() / 2)
        if not math.isfinite(fd) or not math.isfinite(tv):
            raise FloatingPointError(f"{job['name']}: non-finite quality metrics")
        save_image(generated[:64].float() / 255, output / f"{job['name']}.png", nrow=8)
        record = dict(job, **timing, lane=args.index, gpu=lane["gpu"],
                      device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                      torch_version=str(torch.__version__), frechet_colored_mnist=fd, digit_color_tv=tv)
        write_json(output / f"{job['name']}.json", record)
        print(f"{job['name']}: {timing['wall_seconds']:.2f}s, Fréchet {fd:.2f}, TV {tv:.4f}", flush=True)


if __name__ == "__main__":
    main()
