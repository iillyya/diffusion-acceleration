import numpy as np
import torch

from guided_diffusion.gaussian_diffusion import (
    GaussianDiffusion,
    LossType,
    ModelMeanType,
    ModelVarType,
    get_named_beta_schedule,
)
from guided_diffusion.two_parts_model_DAE import TwoPartsUNetModelDAE
from guided_diffusion.unet import UNetModel


def make_unet(channels, blocks, *, dae=False):
    architecture = dict(
        image_size=28,
        in_channels=3,
        model_channels=channels,
        out_channels=3,
        num_res_blocks=blocks,
        channel_mult=(1, 2, 2),
        attention_resolutions=(2, 4),
        dropout=0.3,
        num_heads=4,
        use_scale_shift_norm=True,
    )
    if dae:
        # The official wrapper dispatches the whole timestep-zero batch to this U-Net.
        return TwoPartsUNetModelDAE(**architecture, dae_only=True).unet_1
    return UNetModel(**architecture)


def make_diffusions(steps, schedule, split, target_beta):
    betas = get_named_beta_schedule(schedule, steps)
    alpha_bar = np.cumprod(1 - betas)
    if split is None:
        # k counts forward transitions starting from the clean image.
        split = int(np.abs(1 - alpha_bar[1:-1] - target_beta).argmin()) + 2
    if not 2 <= split < steps:
        raise ValueError(f"split must be between 2 and {steps - 1}")
    merged_betas = np.r_[1 - alpha_bar[split - 1], betas[split:]]
    settings = dict(
        model_mean_type=ModelMeanType.EPSILON,
        model_var_type=ModelVarType.FIXED_LARGE,
        loss_type=LossType.MSE,
        use_lap_loss=False,
    )
    baseline = GaussianDiffusion(betas=betas, **settings)
    dae = GaussianDiffusion(betas=merged_betas, dae_model=True, **settings)
    return baseline, dae, split


def sample_reverse(diffusion, model, image, *, start_at=None, stop_at=0):
    # At zero-based index i the paper's x_(i+1) becomes x_i.
    # Thus the last executed index is k to hand x_k directly to the DAE.
    if start_at is None:
        start_at = diffusion.num_timesteps
    for index in range(start_at - 1, stop_at - 1, -1):
        t = torch.full((len(image),), index, device=image.device, dtype=torch.long)
        image = diffusion.p_sample(model, image, t, clip_denoised=True)["sample"]
    return image


def denoise_once(diffusion, model, image):
    t = torch.zeros(len(image), device=image.device, dtype=torch.long)
    return diffusion.p_sample(model, image, t, clip_denoised=True)["sample"]
