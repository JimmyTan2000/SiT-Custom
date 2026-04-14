## Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers (SiT)<br><sub>Official PyTorch Implementation</sub>

### [Paper](https://arxiv.org/pdf/2401.08740.pdf) | [Project Page](https://scalable-interpolant.github.io/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](http://colab.research.google.com/github/willisma/SiT/blob/main/run_SiT.ipynb)

![SiT samples](visuals/visual.png)

This repo contains PyTorch model definitions, pre-trained weights and training/sampling code for our paper exploring 
interpolant models with scalable transformers (SiTs). 

> [**Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers**](https://arxiv.org/pdf/2401.08740.pdf)<br>
> [Nanye Ma](https://willisma.github.io), [Mark Goldstein](https://marikgoldstein.github.io/), [Michael Albergo](http://malbergo.me/), [Nicholas Boffi](https://nmboffi.github.io/), [Eric Vanden-Eijnden](https://wp.nyu.edu/courantinstituteofmathematicalsciences-eve2/), [Saining Xie](https://www.sainingxie.com)
> <br>New York University<br>

We present Scalable Interpolant Transformers (SiT), a family of generative models built on the backbone of Diffusion Transformers (DiT). The interpolant framework, which allows for connecting two distributions in a more flexible way than standard diffusion models, makes possible a modular study of various design choices impacting generative models built on dynamical transport: using discrete vs. continuous time learning, deciding the model to learn, choosing the interpolant connecting the distributions, and deploying a deterministic or stochastic sampler. By carefully introducing the above ingredients, SiT surpasses DiT uniformly across model sizes on the conditional ImageNet 256x256 benchmark using the exact same backbone, number of parameters, and GFLOPs. By exploring various diffusion coefficients, which can be tuned separately from learning, SiT achieves an FID-50K score of 2.06.

This repository contains:

* 🪐 A simple PyTorch [implementation](models.py) of SiT
* ⚡️ Pre-trained class-conditional SiT models trained on ImageNet 256x256
* 🛸 A SiT [training script](train.py) using PyTorch DDP

## Setup

First, download and set up the repo:

```bash
git clone https://github.com/willisma/SiT.git
cd SiT
```

We provide an [`environment.yml`](environment.yml) file that can be used to create a Conda environment. If you only want 
to run pre-trained models locally on CPU, you can remove the `cudatoolkit` and `pytorch-cuda` requirements from the file.

```bash
conda env create -f environment.yml
conda activate SiT
```


## Sampling [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://github.com/willisma/SiT/blob/main/run_SiT.ipynb)
![More SiT samples](visuals/visual_2.png)

**Pre-trained SiT checkpoints.** You can sample from our pre-trained SiT models with [`sample.py`](sample.py). Weights for our pre-trained SiT model will be 
automatically downloaded depending on the model you use. The script has various arguments to adjust sampler configurations (ODE & SDE), sampling steps, change the classifier-free guidance scale, etc. For example, to sample from
our 256x256 SiT-XL model with default ODE setting, you can use:

```bash
python sample.py ODE --image-size 256 --seed 1
```

For convenience, our pre-trained SiT models can be downloaded directly here as well:

| SiT Model     | Image Resolution | FID-50K | Inception Score | Gflops | 
|---------------|------------------|---------|-----------------|--------|
| [XL/2](https://www.dl.dropboxusercontent.com/scl/fi/as9oeomcbub47de5g4be0/SiT-XL-2-256.pt?rlkey=uxzxmpicu46coq3msb17b9ofa&dl=0) | 256x256          | 2.06    | 270.27         | 119    |
<!-- | [XL/2](https://dl.fbaipublicfiles.com/SiT/models/SiT-XL-2-512x512.pt) | 512x512          | 2.62    |   252.21       | 525    | -->


**Custom SiT checkpoints.** If you've trained a new SiT model with [`train.py`](train.py) (see [below](#training-SiT)), you can add the `--ckpt`
argument to use your own checkpoint instead. For example, to sample from the EMA weights of a custom 
256x256 SiT-L/4 model with ODE sampler, run:

```bash
python sample.py ODE --model SiT-L/4 --image-size 256 --ckpt /path/to/model.pt
```

### Advanced sampler settings

|     |          |          |                         |
|-----|----------|----------|--------------------------|
| ODE | `--atol` | `float` |  Absolute error tolerance |
|     | `--rtol` | `float` | Relative error tolenrace |   
|     | `--sampling-method` | `str` | Sampling methods (refer to [`torchdiffeq`](https://github.com/rtqichen/torchdiffeq) ) |

|     |          |          |                         |
|-----|----------|----------|--------------------------|
| SDE | `--diffusion-form` | `str` | Form of SDE's diffusion coefficient (refer to Tab. 2 in [paper]()) |
|     | `--diffusion-norm` | `float` | Magnitude of SDE's diffusion coefficient |
|     | `--last-step` | `str` | Form of SDE's last step |
|     |               |       | None - Single SDE integration step |
|     |               |       | "Mean" - SDE integration step without diffusion coefficient |
|     |               |       | "Tweedie" - [Tweedie's denoising](https://efron.ckirby.su.domains/papers/2011TweediesFormula.pdf) step | 
|     |               |       | "Euler" - Single ODE integration step
|     | `--sampling-method` | `str` | Sampling methods |
|     |               |       | "Euler" - First order integration | 
|     |               |       | "Heun" - Second order integration | 

There are some more options; refer to [`train_utils.py`](train_utils.py) for details.

## Training SiT

We provide a training script for SiT in [`train.py`](train.py). To launch SiT-XL/2 (256x256) training with `N` GPUs on 
one node:

```bash
torchrun --nnodes=1 --nproc_per_node=N train.py --model SiT-XL/2 --data-path /path/to/imagenet/train
```

**Logging.** To enable `wandb`, firstly set `WANDB_KEY`, `ENTITY`, and `PROJECT` as environment variables:

```bash
export WANDB_KEY="key"
export ENTITY="entity name"
export PROJECT="project name"
```

Then in training command add the `--wandb` flag:

```bash
torchrun --nnodes=1 --nproc_per_node=N train.py --model SiT-XL/2 --data-path /path/to/imagenet/train --wandb
```

**Interpolant settings.** We also support different choices of interpolant and model predictions. For example, to launch SiT-XL/2 (256x256) with `Linear` interpolant and `noise` prediction: 

```bash
torchrun --nnodes=1 --nproc_per_node=N train.py --model SiT-XL/2 --data-path /path/to/imagenet/train --path-type Linear --prediction noise
```

**Resume training.** To resume training from custom checkpoint:

```bash
torchrun --nnodes=1 --nproc_per_node=N train.py --model SiT-L/2 --data-path /path/to/imagenet/train --ckpt /path/to/model.pt
```

**Caution.** Resuming training will automatically restore both model, EMA, and optimizer states and training configs to be the same as in the checkpoint.

## Evaluation (FID, Inception Score, etc.)

We include a [`sample_ddp.py`](sample_ddp.py) script which samples a large number of images from a SiT model in parallel. This script 
generates a folder of samples as well as a `.npz` file which can be directly used with [ADM's TensorFlow
evaluation suite](https://github.com/openai/guided-diffusion/tree/main/evaluations) to compute FID, Inception Score and
other metrics. For example, to sample 50K images from our pre-trained SiT-XL/2 model over `N` GPUs under default ODE sampler settings, run:

```bash
torchrun --nnodes=1 --nproc_per_node=N sample_ddp.py ODE --model SiT-XL/2 --num-fid-samples 50000
```

**Likelihood.** Likelihood evaluation is supported. To calculate likelihood, you can add the `--likelihood` flag to ODE sampler:

```bash
torchrun --nnodes=1 --nproc_per_node=N sample_ddp.py ODE --model SiT-XL/2 --likelihood
```

Notice that only under ODE sampler likelihood can be calculated; see [`sample_ddp.py`](sample_ddp.py) for more details and settings. 

### Enhancements
Training (and sampling) could likely be speed-up significantly by:
- [ ] using [Flash Attention](https://github.com/HazyResearch/flash-attention) in the SiT model
- [ ] using `torch.compile` in PyTorch 2.0

Basic features that would be nice to add:
- [ ] Monitor FID and other metrics
- [ ] AMP/bfloat16 support

Precision in likelihood calculation could likely be improved by:
- [ ] Uniform / Gaussian Dequantization


## Differences from JAX

Our models were originally trained in JAX on TPUs. The weights in this repo are ported directly from the JAX models. 
There may be minor differences in results stemming from sampling on different platforms (TPU vs. GPU). We observed that sampling on TPU performs marginally worse than GPU (2.15 FID 
versus 2.06 in the paper).


## License
This project is under the MIT license. See [LICENSE](LICENSE.txt) for details.

## Changelog: StreamingDataset Integration & Optimizations

This breakdown details all the modifications I had to make to `train.py` to get the highly optimized [imagenet.int8](https://huggingface.co/datasets/cloneofsimo/imagenet.int8) dataset working for my master thesis experiments. Here's what I changed, why I did it, and how the new architecture functions.

### 1. WandB Environment Variable Fix

**What I changed**: 
I moved the `ENTITY` and `PROJECT` environment variable reads.

**Why**:
Originally, `train.py` unconditionally attempted to read `os.environ["ENTITY"]` and `os.environ["PROJECT"]`. I noticed that if I ran `torchrun` without setting these variables (which happens when I run local tests without W&B), Python would throw a `KeyError` and instantly crash the script.

**How it works now**:
I pushed the lookups inside the `if args.wandb:` guard clause. I also swapped out standard dictionary indexing for `os.environ.get(..., "default")`. This gives it a secure fallback, so if I forget to export those variables, it just defaults gracefully and doesn't crash my local runs.

### 2. Replacing PyTorch ImageFolder with MosaicML StreamingDataset

**What I changed**:
I completely gutted `torchvision.datasets.ImageFolder` and `DistributedSampler` and replaced them with MosaicML's `StreamingDataset`. 

**Why**:
The original code was built for the standard ImageNet distribution (1.2 million raw `.jpg` files hanging out in class folders). However, I'm using the `imagenet.int8` variant to save time and space, which uses pre-sharded `.mds` binary files. `ImageFolder` was completely confused by the `.cache` directory inside it and treated it as a corrupted class folder.

**How it works now**:
`StreamingDataset` sequentially rips through the `.mds` files to maximize disk read speeds. It uses an adaptive `shuffle_block_size` buffer in RAM to mathematically emulate true randomness. Since `StreamingDataset` is inherently built for DDP, it natively calculates PyTorch's `dist.get_rank()` for me under the hood, meaning I didn't even need to manually attach a `DistributedSampler` anymore to partition the batches across my dual-GPU setup.

### 3. Creating the uint8 Hardware Decoder

**What I changed**:
I defined a custom `uint8(Encoding)` subclass right below my imports.

**Why**:
The `imagenet.int8` dataset uses extreme quantization: floating-point SDXL representation matrices compressed into `uint8` byte streams (which is how it turns 138GB into just 5GB!). Native PyTorch has absolutely no idea how to deserialize this back into floats natively.

**How it works now**:
My decoding lambda transforms the raw bytes back into `float32` tensors on the fly, and then scales them using `(x / 255.0 - 0.5) * 24.0`. This magical little formula perfectly decrypts the 0-255 uint8 range directly back into the precise decimal bounds expected from the SDXL scale factor, letting me just plug the latents straight into the transformer.

### 4. Ripping Out the On-the-Fly VAE Encoding

**What I changed**:
I stripped out the `x = vae.encode(x).latent_dist.sample().mul_(0.18215)` step from the main `train_steps` loop and replaced it with a direct reshape block.

**Why**:
Standard diffusion training pipelines encode raw large images on the fly at runtime, which creates massive GPU overhead and completely tanks training speeds. Because my `imagenet.int8` dataset essentially downloads the *answers* to the VAE operation encoded as integers, running a VAE on them during the forward pass was redundant and impossible anyway.

**How it works now**:
As batches stream in, the bytes are pushed to RAM, formatted by my `uint8` decoder, and instantly reshaped via `batch["vae_output"].view(-1, 4, latent_size, latent_size)`. I also had to forcibly cast the dataset's numerical string labels (like `['726', '917']`) into standard `torch.long` integers using a list comprehension (`[int(l) for l in batch["label"]]`). For whatever reason, PyTorch's internal collator hates string arrays, so mapping them to ints before pushing them to the device prevented my script from crashing with dimension errors.

### 5. Swapping the SD1.5 AutoencoderKL for SDXL

**What I changed**:
I remapped the core architecture evaluation config to use `"stabilityai/sdxl-vae"`.

**Why**:
The original SiT implementation used the SD 1.5 VAE, scaled by `0.18215`. However, the latent mappings inside my *new* dataset were specifically extracted using StabilityAI's SDXL encoding block. If I tried generating W&B EMA checkpoints using SD 1.5 weights to decode an SDXL latent mapping, it would output complete static.

**How it works now**:
The evaluation script now correctly uses the SDXL mappings to reconstruct the images. Additionally, because my custom `.int8` decoding formula manages proper scaling automatically, I deleted the `/ 0.18215` divisor during the generation step so it operates cleanly using standard Diffusers evaluation methods without exponentially shrinking the output.

### 6. Detaching EMA Preview Samples from Global Batch Size

**What I changed**:
I introduced a custom `--num-samples` parameterized argument to the training script and decoupled the EMA preview output logic from `local_batch_size`.

**Why**:
Previously, the code generated preview images locked strictly to the `local_batch_size`. This meant if I pushed the real training capacity to maximum size (like computing `512` entries on a single 16GB GPU), the script would suddenly try to decode `512` simultaneous latents simultaneously through the VAE and instantly crash with an `OutOfMemoryError`. 

**How it works now**:
It allocates an entirely independent sampling buffer equal to `args.num_samples` (defaulting safely to 16) divided evenly over however many GPUs I'm utilizing. I can push batch sizes to the absolute limit for processing speed, while the W&B evaluation step only decodes a tiny memory-safe 4x4 grid.

### 7. Preventing Weights & Biases Run ID Collisions

**What I changed**:
I refactored `wandb_utils.py` and `train.py` to stop using deterministic hashing for W&B Run IDs based on the experiment folder name. It now dynamically generates unique W&B IDs (`wandb.util.generate_id()`) and saves them locally into a persistent `wandb_id.txt` inside the corresponding `experiment_dir`.

**Why**:
Previously, the code deterministically hashed the `experiment_name` into a fixed W&B ID. If training crashed natively, it was fine. But if I manually deleted an unsuccessful run from the W&B dashboard to clean things up, W&B would permanently ban that ID. When I re-ran the local code, it would generate the exact same hash, hit a "Run previously created and deleted" `HTTP 409` conflict error on WandB's end, and lock me out of continuing local experiments in that folder structure. 

**How it works now**:
New training jobs will now safely generate a mathematically unique ID from W&B, instantly eliminating collision risks if a previous job was deleted on the dashboard. That dynamically generated ID is persisted in `wandb_id.txt` within the created run folder. If the script gets legitimately interrupted and needs to restart, the `initialize()` function checks the folder, finds the text file, and seamlessly resumes logging exactly where it left off.
