from contextlib import contextmanager
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import torch


@contextmanager
def _legacy_jax_import():
    # DEIS v0.1 uses a JAX helper that subsequently moved.
    from jax._src.numpy import lax_numpy

    if hasattr(lax_numpy, "_promote_dtypes_inexact"):
        yield
        return
    from jax._src.numpy.util import promote_dtypes_inexact

    lax_numpy._promote_dtypes_inexact = promote_dtypes_inexact
    try:
        yield
    finally:
        del lax_numpy._promote_dtypes_inexact


def load_upstream(checkout: Path):
    package = checkout.resolve() / "th_deis"
    if not (package / "__init__.py").is_file():
        raise FileNotFoundError(f"Cannot find th_deis in the DEIS v0.1 checkout at {checkout}")
    sys.path.insert(0, str(package.parent))
    try:
        with _legacy_jax_import():
            from th_deis import sde
    finally:
        sys.path.pop(0)
    if Path(sde.__file__).resolve() != package / "sde.py" or not hasattr(sde, "ei_ab_step"):
        raise RuntimeError("Use the official DEIS v0.1 checkout specified in the README")
    return sde


class DiscreteDEIS:
    """Connect the authors' v0.1 solver to a zero-indexed epsilon DDPM."""

    def __init__(self, upstream, diffusion, *, nfe, order, grid):
        if not 1 <= nfe <= diffusion.num_timesteps or not 0 <= order <= 3:
            raise ValueError("NFE must be in [1, T] and polynomial degree in [0, 3]")
        self.nfe = nfe
        self.order = order
        self.degree = min(order, nfe - 1)
        # Paper time 0 is clean. Model label 0 was trained on paper time 1.
        alpha_bar = np.r_[1.0, diffusion.alphas_cumprod]
        try:
            enable_x64 = jax.enable_x64
        except AttributeError:
            from jax.experimental import enable_x64

        with jax.default_device(jax.devices("cpu")[0]), enable_x64(True):
            sde = upstream.DisVPSDE(alpha_bar)
            knots = jnp.arange(len(alpha_bar), dtype=float)
            values = jnp.asarray(alpha_bar)
            # Keep the checkpoint's alpha values, including 1 at the clean
            # endpoint. The upstream quadrature excludes its target endpoint.
            sde.alpha_fn = lambda t: jnp.interp(t, knots, values)
            times = sde.get_rev_timesteps(nfe, discr_method=grid)
            # sqrt(T)**2 can round below T in the authors' integer grid.
            if len(times) == nfe:
                times = np.r_[diffusion.num_timesteps, times]
            else:
                times[0] = diffusion.num_timesteps
            if len(times) != nfe + 1 or times[-1] != 0 or not np.all(np.diff(times) < 0):
                raise ValueError("DEIS requires a strictly decreasing grid from T to 0")

            current, following = alpha_bar[times[:-1]], alpha_bar[times[1:]]
            psi = np.sqrt(following / current)
            # DEIS 0 is deterministic DDIM (Proposition 2). Integrate the
            # constant polynomial exactly, including the first warm-up step.
            constant = np.sqrt(1 - following) - psi * np.sqrt(1 - current)
            if self.degree:
                coefficients = sde.get_deis_coef(self.degree, times.astype(float), highest_order=self.degree)
                coefficients[0, 1] = constant[0]
            else:
                coefficients = np.column_stack((psi, constant))

        if not np.isfinite(coefficients).all():
            raise FloatingPointError("Non-finite DEIS coefficients")
        self.timesteps = times.tolist()
        self.log_snr = (np.log(current) - np.log1p(-current)).tolist()
        self._coefficients = coefficients.tolist()
        self._step = upstream.ei_ab_step
        self._scale_timesteps = diffusion._scale_timesteps

    @torch.inference_mode()
    def sample(self, model, noise):
        image = noise
        history = [noise] * self.degree
        for t, coefficients in zip(self.timesteps[:-1], self._coefficients, strict=True):
            label = torch.full((len(noise),), t - 1, device=noise.device, dtype=torch.long)
            epsilon = model(image, self._scale_timesteps(label))
            image, history = self._step(image, coefficients, epsilon, history)
        return image
