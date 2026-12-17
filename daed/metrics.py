import numpy as np
import torch
from torch import nn

from data import normalize


class DigitColorClassifier(nn.Module):
    """Learn a shared image representation of digit shape and foreground color."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 64), nn.ReLU(),
        )
        self.digit = nn.Linear(64, 10)
        self.color = nn.Linear(64, 2)

    def forward(self, images):
        features = self.encoder(images)
        return features, self.digit(features), self.color(features)


@torch.inference_mode()
def representations(model, images, batch_size, device):
    features, digits, colors = [], [], []
    for batch in images.split(batch_size):
        embedding, digit, color = model(normalize(batch, device))
        features.append(embedding.cpu())
        digits.append(digit.argmax(1).cpu())
        colors.append(color.argmax(1).cpu())
    return torch.cat(features).numpy(), torch.cat(digits), torch.cat(colors)


def frechet(real, generated):
    real, generated = real.astype(np.float64), generated.astype(np.float64)
    covariance = np.cov(real, rowvar=False)
    generated_covariance = np.cov(generated, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    covariance_root = (eigenvectors * np.sqrt(eigenvalues.clip(0))) @ eigenvectors.T
    product = covariance_root @ generated_covariance @ covariance_root
    product_eigenvalues = np.linalg.eigvalsh((product + product.T) / 2)
    distance = (
        np.square(real.mean(axis=0) - generated.mean(axis=0)).sum()
        + np.trace(covariance) + np.trace(generated_covariance)
        - 2 * np.sqrt(product_eigenvalues.clip(0)).sum()
    )
    return float(max(distance, 0))


def digit_color_histogram(digits, colors):
    return torch.bincount(2 * digits + colors, minlength=20).float() / len(digits)
