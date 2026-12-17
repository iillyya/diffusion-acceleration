from copy import deepcopy
from importlib import import_module
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
from torch import nn


def load_upstream(source):
    source = source.resolve()
    modules = ("models.ddpm_cifar", "models.ema", "torch_utils.losses")
    for name in modules:
        if not source.joinpath(*name.split(".")).with_suffix(".py").is_file():
            raise ValueError(f"{source} is missing the official {name} module")
    sys.path.insert(0, str(source))
    try:
        loaded = [import_module(name) for name in modules]
    finally:
        sys.path.pop(0)
    if any(not Path(module.__file__).resolve().is_relative_to(source) for module in loaded):
        raise ImportError(f"HSIVI modules must resolve to {source}")
    return SimpleNamespace(SpeedDDPM=loaded[0].SpeedDDPM, EMA=loaded[1].ExponentialMovingAverage,
                           get_loss=loaded[2].get_loss_fn_speedup)


def make_bridge(diffusion, nfe, device):
    # The authors use NFE + 1 nodes from index 0 to 80% of the original grid.
    last = min(diffusion.num_timesteps - 1, round(0.8 * diffusion.num_timesteps))
    if not 1 <= nfe <= last:
        raise ValueError(f"HSIVI requires between 1 and {last} transitions")
    nodes = [round(last * (index / nfe) ** 2) for index in range(nfe + 1)]
    for index in range(1, nfe):
        # Keep each transition nondegenerate after integer rounding.
        nodes[index] = min(max(nodes[index], nodes[index - 1] + 1), last - (nfe - index))
    alpha_bar = torch.tensor(diffusion.alphas_cumprod[nodes], dtype=torch.float32, device=device)
    return SimpleNamespace(timesteps=torch.tensor(nodes, device=device), one_minus_alpha_bars=1 - alpha_bar)


def make_model(upstream, teacher, bridge, *, train):
    class ColoredMNISTSpeedDDPM(upstream.SpeedDDPM):
        def __init__(self):
            # Keep the authors' dispatch and Gaussian kernel with the DAED U-Net.
            nn.Module.__init__(self)
            self.config = SimpleNamespace(n_discrete_steps=len(bridge.timesteps), eta=0.2,
                                          independent_log_gamma="dis", image_gamma="use")
            self.target_model = teacher.eval().requires_grad_(False)
            self.phinet = deepcopy(teacher).requires_grad_(True)
            self.phinet.register_parameter("log_scaled_gamma", nn.Parameter(
                torch.zeros((3, 28, 28), device=bridge.timesteps.device)))
            if train:
                self.fnet = deepcopy(teacher).requires_grad_(True)

        @property
        def device(self):
            return self.phinet.log_scaled_gamma.device

    return ColoredMNISTSpeedDDPM()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit(upstream, model, bridge, signature, settings, args, seed, state, save_checkpoint):
    phi = model.phinet
    critic = model.fnet
    phi.train()
    critic.train()
    ema = upstream.EMA(phi.parameters(), decay=0.999)
    phi_optimizer = torch.optim.Adam(phi.parameters(), lr=1.6e-5, betas=(0.9, 0.99))
    f_optimizer = torch.optim.Adam(critic.parameters(), lr=6.4e-5, betas=(0.9, 0.99))
    first_iter, elapsed = 0, 0.0
    if state is not None:
        phi.load_state_dict(state["phi"])
        critic.load_state_dict(state["critic"])
        phi_optimizer.load_state_dict(state["phi_optimizer"])
        f_optimizer.load_state_dict(state["f_optimizer"])
        ema.load_state_dict({**state["ema"], "shadow_params": [
            parameter.to(model.device).clone() for parameter in state["ema"]["shadow_params"]
        ]})
        first_iter, elapsed = state["iteration"], state["training_wall_seconds"]
        del state

    loss_fn = upstream.get_loss(bridge, model.config)
    shape = (settings["batch_size"], 3, 28, 28)
    cadence = settings["critic_updates_per_phi"]
    synchronize(model.device)
    started = time.perf_counter()
    for iteration in range(first_iter + 1, args.train_iters + 1):
        torch.manual_seed(seed + 100_000 + iteration)
        if iteration % cadence == 0:
            phi.requires_grad_(True)
            critic.requires_grad_(False)
            phi_loss = loss_fn(model, shape, train_phiNet=True)
            phi_loss.backward()
            torch.nn.utils.clip_grad_norm_(phi.parameters(), 1.0, error_if_nonfinite=True)
            phi_optimizer.step()
            phi_optimizer.zero_grad(set_to_none=True)
            ema.update(phi.parameters())

        phi.requires_grad_(False)
        critic.requires_grad_(True)
        f_loss = loss_fn(model, shape, train_FNet=True)
        f_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
        f_optimizer.step()
        f_optimizer.zero_grad(set_to_none=True)

        if iteration % args.save_every == 0 or iteration == args.train_iters:
            synchronize(model.device)
            elapsed += time.perf_counter() - started
            save_checkpoint(args.checkpoint, dict(
                signature=signature, settings=settings, iteration=iteration, training_wall_seconds=elapsed,
                phi=phi.state_dict(), critic=critic.state_dict(), ema=ema.state_dict(),
                phi_optimizer=phi_optimizer.state_dict(), f_optimizer=f_optimizer.state_dict(),
            ))
            print(f"HSIVI: {iteration}/{args.train_iters} iterations, φ updates={ema.num_updates}, "
                  f"f loss={f_loss.item():.4f}, training wall={elapsed:.2f}s", flush=True)
            started = time.perf_counter()

    ema.copy_to(phi.requires_grad_(True).parameters())
    del model.fnet
    phi.eval()
    return dict(iterations=args.train_iters, phi_updates=ema.num_updates, wall_seconds=elapsed, **settings)


def load_trained(model, state):
    model.phinet.load_state_dict(state["phi"])
    with torch.no_grad():
        for parameter, average in zip(model.phinet.parameters(), state["ema"]["shadow_params"], strict=True):
            parameter.copy_(average)
    model.phinet.eval()
    return dict(iterations=state["iteration"], phi_updates=state["ema"]["num_updates"],
                wall_seconds=state["training_wall_seconds"], **state["settings"])


def sample(model, bridge, noise):
    # Same reverse loop as the authors' sampler with an externally supplied x_T
    # so the benchmark can start DDPM and HSIVI from identical noise.
    image = noise
    sigmas = bridge.one_minus_alpha_bars.sqrt().view(-1, 1, 1, 1, 1)
    for index in range(len(bridge.timesteps) - 1, 0, -1):
        image, _ = model(image, time_cond=bridge.timesteps[index].expand(len(image)),
                         gamma_index=torch.full((len(image),), index - 1, device=image.device),
                         sigma_t=sigmas[index - 1], sigma_t_plus_1=sigmas[index], object_="phinet")
    return image
