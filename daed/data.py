import torch
from torchvision.datasets import MNIST


def colored_mnist(root, *, train, seed, download):
    mnist = MNIST(root, train=train, download=download)
    rng = torch.Generator().manual_seed(seed + int(not train))
    colors = torch.randint(2, (len(mnist),), generator=rng)
    # Keep the grayscale intensity as the opacity of a red or green digit.
    palette = torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=torch.uint8)
    images = mnist.data[:, None] * palette[colors, :, None, None]
    return images, mnist.targets, colors


def normalize(images, device):
    return images.to(device=device, dtype=torch.float32).div_(127.5).sub_(1)


def quantize(images):
    return ((images.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
