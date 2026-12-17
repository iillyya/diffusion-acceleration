from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from inspect import signature
import sys


def make_diffusion(checkout, betas):
    """Load the authors' sampler alongside DAED's guided_diffusion package."""
    package_dir = checkout.resolve() / "guided_diffusion"
    source_file = package_dir / "gaussian_diffusion.py"
    if not source_file.is_file() or not (package_dir / "__init__.py").is_file():
        raise FileNotFoundError(f"Official ES-DDPM checkout not found at {checkout}")

    name = f"_es_ddpm_guided_diffusion_{abs(hash(package_dir))}"
    spec = spec_from_file_location(name, package_dir / "__init__.py")
    if name not in sys.modules:
        package = module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
    upstream = import_module(f"{name}.gaussian_diffusion")
    if "denoise_steps" not in signature(upstream.GaussianDiffusion.p_sample_loop).parameters:
        raise ValueError(f"{checkout} lacks the authors' early-stopped sampling loop")

    return upstream.GaussianDiffusion(
        betas=betas,
        model_mean_type=upstream.ModelMeanType.EPSILON,
        model_var_type=upstream.ModelVarType.FIXED_LARGE,
        loss_type=upstream.LossType.MSE,
        rescale_timesteps=False,
    )
