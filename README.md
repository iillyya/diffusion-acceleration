# Accelerating Diffusion Models

This project studies how to speed up diffusion sampling on red–green Colored MNIST. It benchmarks DDIM, DEIS, DAED, ES-DDPM, and HSIVI-SM against a shared 500-step DDPM. Evaluation covers generation time, network function evaluations, a Fréchet distance computed on Colored MNIST classifier features, and total variation over digit–color pairs.

## Repository layout

| Directory | Contents |
| --- | --- |
| [colored_mnist_daed/](colored_mnist_daed/) | Shared Colored MNIST loader, DDPM and DAED training, evaluation metrics, and DAED split sweeps. |
| [colored_mnist_deis/](colored_mnist_deis/) | Matched-step DDIM and DEIS samplers and benchmark. |
| [colored_mnist_es_ddpm/](colored_mnist_es_ddpm/) | VAE training and early-stopped DDPM sampling. |
| [colored_mnist_hsivi/](colored_mnist_hsivi/) | HSIVI-SM student training and sampling. |
| [colored_mnist_budget/](colored_mnist_budget/) | Shared benchmarking by runtime and evaluation count, result aggregation, and report figures. |
| [notebooks/](notebooks/) | Combined comparison and separate DAED, DEIS, and HSIVI-SM analyses with saved outputs. |

## Run

Use Python 3.12 and a CUDA-enabled PyTorch build for full GPU experiments. Run commands from the repository root.

~~~bash
python -m pip install -r requirements.txt
python colored_mnist_daed/run.py --download --device cuda \
  --run-dir colored_mnist_daed/runs/daed_default
~~~

The method benchmarks reuse the baseline DDPM and classifier produced by this run. DEIS, ES-DDPM, and HSIVI-SM import the corresponding authors' code from separate checkouts.

~~~bash
git clone --branch v0.1 https://github.com/qsh-zh/deis.git ../deis-upstream
git clone https://github.com/ZhaoyangLyu/Early_Stopped_DDPM.git ../es-ddpm-upstream
git -C ../es-ddpm-upstream checkout --detach 62bc8b1093b96398c1cdfda9fbed2dc031c1be2d
git clone --filter=blob:none --sparse https://github.com/longinYu/HSIVI.git ../hsivi-upstream
git -C ../hsivi-upstream checkout --detach 06e7831f121c92f62070975a14d3ebed01d98085
git -C ../hsivi-upstream sparse-checkout set models torch_utils
~~~

Train the shared ES-DDPM VAE in the default checkpoint directory before running the combined benchmark.

~~~bash
python colored_mnist_es_ddpm/benchmark.py --es-ddpm-source ../es-ddpm-upstream \
  --device cuda --run-dir colored_mnist_es_ddpm/runs/es_ddpm_gpu2
python colored_mnist_budget/benchmark.py --gpus 0 --train-hsivi-nfe 5 10 20 \
  --run-dir colored_mnist_budget/runs/benchmark
~~~

Each benchmark exposes its settings with *--help*. To rerun the analysis notebooks or regenerate the report figures, use the saved benchmark outputs in the run directories referenced by the analysis code. MNIST downloads, checkpoints, and run directories are generated locally.

The adapted DAED modules retain their [upstream MIT license](colored_mnist_daed/UPSTREAM_LICENSE). [DAED author implementation](https://github.com/KamilDeja/analysing_ddgm/tree/c31f49863f2452736fbc65effb8a8926ae45b34d).

## Papers

- DDPM. [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- DDIM. [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)
- DAED. [On Analyzing Generative and Denoising Capabilities of Diffusion-based Deep Generative Models](https://proceedings.neurips.cc/paper_files/paper/2022/file/a7fe86385ab2aa74024c6ddb5ea38585-Paper-Conference.pdf)
- DEIS. [Fast Sampling of Diffusion Models with Exponential Integrator](https://arxiv.org/abs/2204.13902v1)
- ES-DDPM. [Accelerating Diffusion Models via Early Stop of the Diffusion Process](https://arxiv.org/abs/2205.12524v2)
- HSIVI-SM. [Hierarchical Semi-Implicit Variational Inference with Application to Diffusion Model Acceleration](https://arxiv.org/abs/2310.17153)
