# Class-Conditional Latent Diffusion on ImageNet-100

This repository holds a class-conditional latent diffusion model that generates 128×128 images for the 100 classes of ImageNet-100. I implemented the full pipeline in PyTorch, from the DDPM and DDIM schedulers to latent-space training with classifier-free guidance, then trained and tuned the model on NVIDIA GH200 GPUs at NCSA DeltaAI. It was my solo guided project for CMU 11-685 Introduction to Deep Learning in Spring 2026, built on the course starter code and the course's pretrained VAE.

**Author:** Shengzhong Guan (`shengzhg@andrew.cmu.edu`)

## Results at a glance

| Metric | Result |
|---|---|
| Kaggle test FID | **21.34**, 3rd among student teams on the class leaderboard |
| Validation FID | **22.06** on 5,000 generated images, 50 per class |
| Gain over the midterm baseline | 4.6× lower FID, from 97.24 at the midterm to 21.34 |
| Model | 376M-parameter U-Net in the 32×32×3 latent space of a frozen VAE |
| Training | 1,500 epochs on one NVIDIA GH200, about 88 GPU-hours |
| Experiments | 100+ SLURM jobs, 17 for training and about 90 for sampling sweeps, about 310 GPU-hours in total |

FID is the Fréchet Inception Distance between generated and real images, and lower is better.

The largest single gain came from one sampler flag. The starter scheduler clips the predicted clean sample to [-1, 1] at every step. That is safe in pixel space, but the VAE latents here range to about ±15, so the clip was discarding most of the signal. Turning `clip_sample` off cut validation FID from 49.45 to 28.13 on the same checkpoint. A linear classifier-free guidance (CFG) schedule that ramps the scale from 2.0 to 5.0 over the sampling steps then took validation FID from 23.26 at the best constant scale to 22.06.

## What is implemented

The project covers the four required components and the extensions I added on top of them.

| Component | What it does here | Code |
|---|---|---|
| DDPM | U-Net denoiser, forward noising, ancestral sampling, and linear, cosine, and sigmoid noise schedules | `models/unet.py`, `schedulers/scheduling_ddpm.py` |
| DDIM | Deterministic sampling in 20 to 200 steps instead of 1,000, with optional stochasticity η | `schedulers/scheduling_ddim.py` |
| Latent DDPM | Diffusion on 32×32×3 latents from a frozen pretrained VAE, 16× fewer positions than 128×128 pixels | `models/vae.py`, `pipelines/ddpm.py` |
| Classifier-free guidance | 10% label dropout in training, then conditional and unconditional predictions are mixed at sampling time | `models/class_embedder.py`, `pipelines/ddpm.py` |
| Learned variance | The U-Net also predicts the reverse-process variance, trained with the Improved DDPM hybrid loss `L_simple + 0.001 · L_vlb` | `schedulers/scheduling_ddpm.py`, `train.py` |
| Min-SNR loss weighting | Caps the loss weight of low-noise timesteps at SNR 5 so they stop dominating training | `train.py` |
| v-prediction | Alternative training target that predicts velocity in place of noise | `schedulers/scheduling_ddpm.py`, `train.py` |
| EMA weights | Exponential moving average of the U-Net with decay 0.9999, used for sampling | `utils/ema.py` |
| CFG schedule | Guidance scale ramps linearly from a low value at high noise to a high value at low noise | `pipelines/ddpm.py` |
| Guidance interval | Guidance is applied only inside a chosen window of sampling steps | `pipelines/ddpm.py` |
| DPM-Solver++ | Second-order multistep sampler through a wrapper around the `diffusers` scheduler | `schedulers/scheduling_dpmpp.py` |
| Karras sigma spacing | Non-uniform DDIM step spacing with ρ = 7 | `schedulers/scheduling_ddim.py` |
| Checkpoint averaging | Merges several EMA snapshots into one checkpoint | `scripts/eval/sweep/make_avg_ckpt.py` |
| Mixed precision | bf16 autocast for training on GH200 | `train.py` |
| Long-run tooling | Periodic checkpoints, resume, and chained SLURM jobs for runs past the 48-hour wall-time limit | `train.py`, `scripts/production/` |

## Results

### From the midterm baseline to the final model

Each numbered row is one Kaggle submission. Validation FID compares 5,000 generated images with the 5,000-image validation split. Kaggle scores the same images against a hidden test split.

| # | Model | Sampler | Guidance | Val FID | Kaggle test FID |
|---|---|---|---|---|---|
| Midterm | Pixel-space DDPM, 6.8M parameters, 64×64, 15 epochs | DDIM 50 | none | 97.24 | |
| 1 | Latent model, epoch 524 | DDIM 50 | CFG 2.0 | 59.9 | 57.47 |
| 2 | Latent model, epoch 524 | DDIM 50 | CFG 3.0 | 51.76 | 49.55 |
| 3 | Latent model, epoch 524 | DDIM 20 | CFG 3.0 | 49.45 | 47.20 |
| 4 | Latent model, epoch 524 | DDIM 20, `clip_sample` off | CFG 3.0 | 28.13 | 26.73 |
| 5 | Latent model, epoch 1,499 | DDIM 20, `clip_sample` off | CFG 3.0 | 26.54 | 25.06 |
| 6 | Latent model, epoch 1,499 | DDIM 25, `clip_sample` off | CFG 3.0 | 25.10 | 23.80 |
| 7 | Latent model, epoch 1,499 | DDIM 100, `clip_sample` off | CFG 2.8 | 23.26 | 22.54 |
| 8 | Latent model, epoch 1,499 | DDIM 200, `clip_sample` off | CFG schedule 2.0 → 5.0 | **22.06** | **21.34** |

Validation FID stayed within 0.7 to 2.4 points of the Kaggle test FID on all eight submissions, so I tuned on validation and spent submissions only on clear gains.

Validation FID got worse between epoch 524 and epoch 779, from 59.9 to 64.5, while the training loss kept falling. Training on to epoch 1,499 turned that around and gave the best checkpoint.

### Training ablations

I ran five 8-hour training runs that each change one thing from run A. Each was sampled with DDIM 50, and the class-conditional runs used CFG 2.0.

| Run | Change from run A | Epochs | FID | Inception Score |
|---|---|---|---|---|
| A | Baseline with ε-prediction, min-SNR weighting, CFG, and 256 base channels | 135 | 106.3 | 16.5 |
| B | v-prediction | 134 | 93.4 | 16.6 |
| C | Wider U-Net with 320 base channels | 109 | 96.8 | 18.0 |
| D | No min-SNR weighting | 139 | 104.9 | 16.9 |
| E | Unconditional model with no class labels and no guidance | 144 | 154.8 | 6.7 |

Class conditioning with guidance was the largest factor, since the unconditional run E ended at FID 154.8 against 106.3 for run A. v-prediction gave the best FID of the five, and the wider U-Net gave the best Inception Score in the fewest epochs. These runs were scored before the `clip_sample` fix, so the absolute values are high and the comparison between rows is what counts.

I also re-trained three alternatives for 24 hours each and compared them with the production configuration at a similar epoch count, using DDIM 20, CFG 3.0, and `clip_sample` off.

| Configuration | Checkpoint epoch | Val FID |
|---|---|---|
| Cosine schedule, ε-prediction, learned variance (production) | 399 | 29.44 |
| Linear noise schedule | 389 | 30.50 |
| Sigmoid noise schedule | 374 | 31.37 |
| v-prediction with learned variance | 374 | 31.62 |

v-prediction won the short ablation. With learned variance and about 390 epochs of training, the ε-prediction model came out ahead, so the final model uses ε-prediction.

### Sampler sweeps on the final checkpoint

All rows use the epoch-1,499 checkpoint with `clip_sample` off.

| Sampler | Guidance | Val FID |
|---|---|---|
| DDIM 20 | CFG 3.0 | 26.54 |
| DDIM 25 | CFG 3.0 | 25.10 |
| DDIM 50 | CFG 3.0 | 23.60 |
| DDIM 100 | CFG 3.0 | 23.34 |
| DDIM 100 | CFG 2.8 | 23.26 |
| DDIM 200 | CFG 2.8 | 23.36 |
| DDIM 100 | CFG schedule 2.5 → 4.5 | 22.70 |
| DDIM 100 | CFG schedule 2.0 → 6.0 | 22.33 |
| DDIM 100 | CFG schedule 1.5 → 5.0 | 22.26 |
| DDIM 100 | CFG schedule 2.0 → 5.0 | 22.16 |
| DDIM 200 | CFG schedule 2.0 → 5.0 | **22.06** |
| DDIM 100 | CFG schedule 3.0 → 2.0, inverted | 23.70 |
| DDIM 100 | CFG 3.0 inside a 10% to 90% guidance interval | 22.30 |
| DPM-Solver++ 50 | CFG 3.0 | 43.79 |

Low guidance at high noise and high guidance at low noise worked best. The inverted schedule was worse than a constant scale, which supports the direction of the ramp.

### What did not help

- DPM-Solver++ scored 43.79 at 50 steps against 23.60 for DDIM on the same checkpoint.
- Karras sigma spacing mapped onto the discrete DDIM timesteps gave FID above 130. I suspect the nearest-timestep mapping, which crowds many sigmas onto the same few timesteps at the ends of the schedule, so a fair test needs a sampler written in sigma space.
- Averaging the last 3 or 5 EMA checkpoints left FID unchanged at 25.10.
- A guidance interval improved on a constant scale and reached 22.30 at its widest setting, but it stayed behind the CFG schedule at 22.16. Stacking the two gave 23.73.
- Linear and sigmoid noise schedules and v-prediction with learned variance all trailed the cosine ε-prediction setup, as the table above shows.

## Training setup

| Item | Setting |
|---|---|
| Data | ImageNet-100 at 128×128 with 130,000 training images and 5,000 validation images in 100 classes |
| Augmentation | Resize, center crop, random horizontal flip, normalization to [-1, 1] |
| VAE | Course-provided pretrained VAE, frozen, 4× downsampling to 32×32×3 latents scaled by 0.1845 |
| U-Net | 256 base channels with multipliers [1, 2, 3, 4], 2 residual blocks per level, self-attention and class cross-attention at the 8×8 and 4×4 levels, 6 output channels, 376M parameters |
| Objective | ε-prediction with min-SNR weighting at γ = 5, plus 0.001 × the variational bound term that trains the variance |
| Diffusion | 1,000 training timesteps, cosine noise schedule, 10% class-label dropout |
| Optimizer | AdamW, learning rate 1e-4 with cosine decay, weight decay 1e-4, gradient clipping at 1.0 |
| Batch and precision | Batch size 512 with bf16 autocast |
| EMA | Decay 0.9999 |
| Hardware | One NVIDIA GH200 per job on NCSA DeltaAI, about 600 images per second and 3.5 minutes per epoch |
| Schedule | 780 epochs in 44.6 hours, then resumed and trained to 1,500 epochs in 43 more hours |
| Evaluation | 5,000 images, 50 per class, with FID and Inception Score from `torchmetrics` against the validation split |

Long runs save a checkpoint every 25 epochs. DeltaAI limits a job to 48 hours, and two early 48-hour runs died around hour 27, one from a filesystem I/O error and one from a node failure. After that I submitted every long run together with a resume job chained through `sbatch --dependency=afterany`. The resume job continues from the latest checkpoint, or exits right away if the first job already finished. The learned-variance loss also went through a 2-epoch smoke job before its 48-hour run was submitted.

## Repository structure

```
.
├── configs/
│   └── ddpm.yaml               # Default hyperparameters (pixel-space DDPM)
├── models/
│   ├── unet.py                 # U-Net backbone with optional learned-variance head
│   ├── unet_modules.py         # ResBlock, time embedding, self- and cross-attention
│   ├── vae.py                  # VAE encode/decode wrappers
│   ├── vae_modules.py          # VAE encoder/decoder internals
│   ├── vae_distributions.py    # Diagonal Gaussian posterior
│   └── class_embedder.py       # Class embeddings with label dropout for CFG
├── schedulers/
│   ├── scheduling_ddpm.py      # DDPM: noise schedules, v-prediction, learned variance, VLB terms
│   ├── scheduling_ddim.py      # DDIM: η and Karras sigma spacing
│   └── scheduling_dpmpp.py     # DPM-Solver++ wrapper around diffusers
├── pipelines/
│   └── ddpm.py                 # Sampling loop: CFG, CFG schedule, guidance interval, VAE decode
├── utils/                      # EMA, checkpointing, distributed and metric helpers
├── scripts/
│   ├── overnight/              # Five 8-hour training ablations (runs A to E)
│   ├── production/             # 24- to 48-hour training runs and their resume jobs
│   └── eval/                   # FID/IS evaluation jobs, with the sampler sweeps in eval/sweep/
├── train.py                    # Training entry point
├── inference.py                # Generates 5,000 images, computes FID/IS, writes the Kaggle CSV
├── generate_submission.py      # Kaggle submission generator (Inception statistics)
└── fid_utils.py                # Inception feature utilities
```

## Usage

### Setup

```bash
pip install torch torchvision
pip install -r requirements.txt einops pytorch_lightning diffusers
```

`einops` and `pytorch_lightning` are needed to build and load the VAE. `diffusers` is only needed for the DPM-Solver++ sampler. The runs above used PyTorch 2.10.

### Data

The 128×128 ImageNet-100 dataset is expected under `data/imagenet100_128x128/`, with `train/` and `validation/` folders that hold one sub-folder per class. The pretrained VAE checkpoint for latent diffusion belongs in `pretrained/model.ckpt`.

### Training

The default config trains an unconditional pixel-space DDPM at 128×128. Any value in it can be overridden on the command line.

```bash
export WANDB_MODE=offline   # skip this line to log to Weights & Biases
python train.py --config configs/ddpm.yaml
```

Each run writes to `experiments/exp-<N>-<run_name>/`, with full checkpoints and EMA weights under `checkpoints/`.

The final latent model was trained with the flags below.

```bash
python train.py --config configs/ddpm.yaml \
    --run_name latent_learned_var \
    --latent_ddpm True --unet_in_size 32 --unet_in_ch 3 \
    --unet_ch 256 --unet_ch_mult 1 2 3 4 --unet_attn 2 3 --unet_num_res_blocks 2 \
    --use_cfg True --cfg_guidance_scale 2.0 \
    --beta_schedule cosine --prediction_type epsilon \
    --variance_type learned_range --vlb_weight 0.001 \
    --min_snr_gamma 5.0 --use_ema True --ema_decay 0.9999 \
    --mixed_precision bf16 --batch_size 512 --num_workers 16 \
    --use_ddim True --num_inference_steps 50 \
    --num_epochs 780 --save_every 25
```

To resume or extend a run, pass the same flags with `--resume experiments/exp-<N>-<run_name>/checkpoints/checkpoint_epoch_<E>.pth` and, to train longer, a larger `--num_epochs`. The final model resumed from epoch 779 with `--num_epochs 1500`.

### Inference and evaluation

```bash
python inference.py --config configs/ddpm.yaml \
    --ckpt experiments/exp-<N>-<run_name>/checkpoints/ema_epoch_1499.pth \
    --run_name final_eval \
    --latent_ddpm True --unet_in_size 32 --unet_in_ch 3 \
    --unet_ch 256 --unet_ch_mult 1 2 3 4 --unet_attn 2 3 --unet_num_res_blocks 2 \
    --use_cfg True --beta_schedule cosine --variance_type learned_range \
    --use_ddim True --num_inference_steps 200 --clip_sample False \
    --cfg_schedule_low 2.0 --cfg_schedule_high 5.0
```

This generates 5,000 images with 50 per class, reports FID and Inception Score against the validation split, and writes the Kaggle statistics file to `submissions/<run_name>.csv`. The command above is the final sampler configuration.

The sampler is controlled by these flags.

| Flag | Effect |
|---|---|
| `--num_inference_steps N` | Number of sampling steps |
| `--cfg_guidance_scale W` | Constant guidance scale |
| `--cfg_schedule_low A --cfg_schedule_high B` | Linear guidance schedule from A at the first step to B at the last |
| `--guidance_interval_start S --guidance_interval_end E` | Guidance only between these fractions of the sampling steps |
| `--clip_sample False` | Turns off clipping of the predicted clean sample, which latent diffusion needs |
| `--ddim_eta ETA` | DDIM stochasticity, where 0 is deterministic |
| `--ddim_karras True` | Karras sigma spacing for DDIM |
| `--use_dpmpp True` | DPM-Solver++ in place of DDIM |

### SLURM jobs

The job scripts under `scripts/` are the ones behind the numbers above. They carry my DeltaAI account, partition, and paths, so edit the `#SBATCH` header and the paths in each `_common.sh` before submitting them elsewhere.

```bash
cd scripts/production
sbatch smoke_learned_var.sh                       # 2-epoch end-to-end check
JID=$(sbatch --parsable P3_learned_var.sh)        # 47.5-hour training run
sbatch --dependency=afterany:$JID P3_resume.sh    # continues from the latest checkpoint if the run dies
```

`scripts/eval/sweep/T1_cfgsched_2_5_ddim200.sh` is the evaluation job for the final submission.

## References

- Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020.
- Song et al., *Denoising Diffusion Implicit Models*, ICLR 2021.
- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022.
- Ho & Salimans, *Classifier-Free Diffusion Guidance*, NeurIPS Workshop 2021.
- Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models*, ICML 2021.
- Salimans & Ho, *Progressive Distillation for Fast Sampling of Diffusion Models*, ICLR 2022.
- Hang et al., *Efficient Diffusion Training via Min-SNR Weighting Strategy*, ICCV 2023.
- Lu et al., *DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models*, arXiv:2211.01095, 2022.
- Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models*, NeurIPS 2022.
- Kynkäänniemi et al., *Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models*, NeurIPS 2024.
- Chen, *On the Importance of Noise Scheduling for Diffusion Models*, arXiv:2301.10972, 2023.
- Izmailov et al., *Averaging Weights Leads to Wider Optima and Better Generalization*, UAI 2018.
