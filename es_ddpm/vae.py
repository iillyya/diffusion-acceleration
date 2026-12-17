import math

import torch
from torch import nn

from data import colored_mnist, normalize
from run import save_checkpoint


class ColoredMNISTVAE(nn.Module):
    """Unconditional VAE with a Gaussian latent prior and RGB output in [-1, 1]."""

    def __init__(self, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 2 * latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * 7 * 7), nn.SiLU(), nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), nn.SiLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1), nn.Tanh(),
        )

    def forward(self, images):
        mean, log_variance = self.encoder(images).chunk(2, dim=1)
        latent = mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)
        return self.decoder(latent), mean, log_variance


def loss_terms(images, decoded, mean, log_variance, pixel_variance):
    reconstruction = (images - decoded).square().flatten(1).sum(1).mean() / (2 * pixel_variance)
    kl = 0.5 * (mean.square() + log_variance.expm1() - log_variance).sum(1).mean()
    return reconstruction, kl


def fit_vae(path, settings, epochs, device, data_dir, download):
    torch.manual_seed(settings["seed"])
    vae = ColoredMNISTVAE(settings["latent_dim"]).to(device)
    optimizer = torch.optim.Adam(vae.parameters(), lr=settings["lr"])
    history = []
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("settings") != settings:
            raise ValueError(f"VAE settings differ from {path}. Choose a different VAE checkpoint path.")
        vae.load_state_dict(state["model"])
        history = state["history"]
        if len(history) >= epochs:
            print(f"Loaded VAE trained for {len(history)} epochs from {path}", flush=True)
            return vae.eval(), history
        optimizer.load_state_dict(state["optimizer"])
        del state

    images, _, _ = colored_mnist(data_dir, train=True, seed=settings["color_seed"], download=download)
    images = images[:settings["train_limit"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    vae.train()
    for epoch in range(len(history) + 1, epochs + 1):
        epoch_seed = settings["seed"] + epoch
        torch.manual_seed(epoch_seed)
        rng = torch.Generator().manual_seed(epoch_seed)
        indices = torch.randperm(len(images), generator=rng)
        totals = torch.zeros(2, device=device)
        for batch in indices.split(settings["batch_size"]):
            clean = normalize(images[batch], device)
            decoded, mean, log_variance = vae(clean)
            reconstruction, kl = loss_terms(clean, decoded, mean, log_variance, settings["pixel_variance"])
            optimizer.zero_grad(set_to_none=True)
            (reconstruction + kl).backward()
            optimizer.step()
            totals += torch.stack((reconstruction.detach(), kl.detach())) * len(batch)

        reconstruction, kl = (totals / len(images)).tolist()
        if not all(math.isfinite(value) for value in (reconstruction, kl)):
            raise FloatingPointError(f"Non-finite VAE loss at epoch {epoch}")
        history.append(dict(epoch=epoch, reconstruction=reconstruction, kl=kl))
        save_checkpoint(path, dict(settings=settings, history=history, model=vae.state_dict(),
                                   optimizer=optimizer.state_dict()))
        print(f"VAE {epoch}/{epochs}: reconstruction={reconstruction:.3f}, KL={kl:.3f}", flush=True)
    return vae.eval(), history
