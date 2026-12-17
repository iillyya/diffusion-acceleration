from unittest import TestCase

import numpy as np
import torch

from guided_diffusion.nn import checkpoint
from method import denoise_once, make_diffusions, sample_reverse


class DAEDSwitchTest(TestCase):
    def test_checkpoint_backpropagates_through_frozen_parameters(self):
        x = torch.tensor(2.0, requires_grad=True)
        frozen = torch.nn.Parameter(torch.tensor(3.0), requires_grad=False)
        trainable = torch.nn.Parameter(torch.tensor(5.0))

        result = checkpoint(lambda value: value * frozen + trainable, (x,), (frozen, trainable), True)
        result.backward()

        torch.testing.assert_close(x.grad, torch.tensor(3.0))
        torch.testing.assert_close(trainable.grad, torch.tensor(1.0))
        self.assertIsNone(frozen.grad)

    def test_merged_schedule_matches_forward_corruption(self):
        baseline, dae, k = make_diffusions(500, "linear", None, 0.1)
        np.testing.assert_allclose(dae.alphas_cumprod, baseline.alphas_cumprod[k - 1:])
        x = torch.randn(2, 3, 4, 4)
        noise = torch.randn_like(x)
        expected = baseline.q_sample(x, torch.full((2,), k - 1), noise)
        torch.testing.assert_close(dae.q_sample(x, torch.zeros(2, dtype=torch.long), noise), expected)

    def test_handoff_has_no_extra_ddpm_step(self):
        baseline, dae, k = make_diffusions(8, "cosine", 3, 0.1)
        calls = []

        def ddpm(x, t):
            calls.append(("ddpm", int(t[0])))
            return torch.zeros_like(x)

        def denoiser(x, t):
            calls.append(("dae", int(t[0])))
            return torch.zeros_like(x)

        noise = torch.randn(2, 3, 4, 4)
        handoff = sample_reverse(baseline, ddpm, noise, stop_at=k)
        result = denoise_once(dae, denoiser, handoff)
        self.assertEqual(calls, [("ddpm", t) for t in range(7, 2, -1)] + [("dae", 0)])
        self.assertEqual(result.shape, noise.shape)
