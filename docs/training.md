# Data generation and JEPA training

The [main workflow](../README.md#train-new-models) uses the single-frame CNN for both systems.
The stacked and late-fusion models below are alternative projectile experiments.
Run commands from the repository root.

## Generate the dataset

### Lotka–Volterra

```bash
uv run python scripts/generate_data.py --config configs/data/lotka_volterra.yaml
```

The default configuration integrates 2,500 initial conditions with DOP853 and
renders each trajectory once with independently randomized dot positions per frame.
The 70/15/15 split gives 1,750 training, 375 validation and 375 test videos.
Each video has 128 frames at 30 FPS. Rendering uses
448 × 448 pixels on white, Lanczos downsampling to 112 × 112 and lossless WebP (method 4).

The same process pool runs simulation and then rendering, with four workers by default.
Use `--workers 8` to change both stages. Each family keeps its seed and output order
regardless of worker count. Lance writes remain sequential.

The generator creates a new directory and refuses to overwrite an existing one.
For a smaller run, append `--output data/small --families 10 --steps 16`
and pass `--data.root data/small` during training.

- `frames.lance` stores lossless WebP frames ordered by video and time.
- `states.lance` holds one physical trajectory per family for later controls.
- `metadata.json` records generation settings, split assignments and the Lance frame version.

### Projectile motion

```bash
uv run python scripts/generate_data.py --config configs/data/projectile_motion.yaml
```

The ball moves under constant downward acceleration in a unit square with the
origin at the bottom left. The simulator samples initial position and velocity
from the configured ranges and rejects flights that leave the visible region.
This conditions the distribution of initial states on the video duration.
There is no drag, bouncing or clipping. Gravity defaults to 0.24 image heights
per second squared. The state columns are `x`, `y`, `vx` and `vy`.

The default 2,500 videos use 128 frames at 30 FPS and the same 70/15/15 split
and Lance layout as Lotka–Volterra. Each frame shows one blue ball on white,
rendered at 4× resolution and downsampled to 112 × 112 before lossless WebP
encoding. Keep one replica because rendering is deterministic. The reference predictor uses two observations, each encoded independently.

### Shared data layout

Optimization and extraction read only metadata and the image column. They rely on
the original frame order. Family IDs equal the integer quotient of video ID and replica count.

## Train

For Lotka–Volterra, encode one RGB frame per state.

```bash
uv run python scripts/train.py fit --config configs/training/lotka_volterra.yaml
```

For the stacked-input projectile variant, stack two RGB frames in chronological order.
The six-channel CNN maps each pair to one 16-dimensional state. The predictor
starts from that state and feeds its own predictions back for five updates.
A training clip uses seven unique frames. Position and velocity probes use
the second frame of each pair as the reference time.

```bash
uv run python scripts/train.py fit --config configs/training/projectile_motion.yaml
```

To append the signed RGB difference as three extra channels, run

```bash
uv run python scripts/train.py fit --config configs/training/projectile_motion_diff.yaml
```

The encoder computes `difference_scale * (current - previous)` after normalization
on the model device. The default scale is 1.0. Both variants read the same videos
and produce a single 16-dimensional state per pair.

### Late fusion for projectile motion

The shared CNN maps each RGB frame to 64 features. A temporal MLP with two
128-unit GELU layers fuses each full window into a 16-dimensional state.
The training path reuses frame features across overlapping windows. Every
prediction target uses the same encoder and context length as the input.

```bash
uv run python scripts/train.py fit --config configs/training/projectile_motion_late_fusion.yaml
```

This config defaults to two frames, skip 4 and chronological concatenation.
For three frames, append `--data.context_frames 3 --model.encoder.init_args.context_frames 3`.
Either context supports `--model.encoder.init_args.feature_difference true`.
For a window with features `[a, b, c]`, this gives `[c, c-b, b-a]`. For two
frames `[a, b]`, it gives `[b, b-a]`. The fusion input width stays fixed
for each context length.

### Single-frame encoder with predictor history

```bash
uv run python scripts/train.py fit --config configs/training/projectile_motion_history.yaml
```

The CNN encodes one RGB frame at a time. The predictor concatenates two
16-dimensional embeddings in chronological order and adds its predicted
change to the latest embedding. To use three frames, append
`--model.predictor.init_args.history_size 3`. Both variants use skip 4.
Each of the five predictions replaces the oldest history entry by shifting
the window and appending the predicted embedding. Only the initial history
uses observed frames as predictor inputs.

FEReg sees the individual observed embeddings from the entire clip.
TwoNN and `probe/*` use the latest single embedding. The additional
`history_probe/*` metrics measure linear decodability from all observed
history embeddings concatenated together, with labels at the last input frame.

### Run logging

The default single-device run logs to W&B project `PixelsToEquations`. Use
`WANDB_MODE=offline` to keep logs local or append `--trainer.logger false` to disable logging.
The W&B group identifies the physical system (`lotka_volterra` or `projectile_motion`). The default run
name is `cnn-z16-ar5-fereg-steinsoftbudget-seed0`. Set `trainer.logger.init_args.name` to override it.
Tags describe the encoder, regularizer, prediction mode and latent width. Additional
tags in the YAML are merged with these defaults.

The training YAML specifies the encoder, predictor and regularizer independently.
Keep encoder and predictor latent dimensions equal. Match the encoder context length
to the data context length and the encoder image size to the square frame size.

By default, four DataLoader workers decode WebP frames on the CPU with Pillow.
On CUDA runs, pinned memory supports non-blocking transfers of uint8 pixels.
The GPU converts pixels to FP32 and scales them to [0, 1] before the encoder.
Validation, diagnostics and extraction use the same decoder setting.
The optional nvJPEG path applies only to JPEG datasets.

By default, the model takes one encoded state and predicts five consecutive latent states
recursively. For direct four-frame prediction, append
`--data.frame_skip 4 --data.rollout_steps 1`. The same `frame_skip` spaces the frames
inside each context and advances the predictor. With two context frames and a skip
of four, the encoder sees (0, 4), then (4, 8). The next training window starts at
(1, 5). Probes and latent exports use the last frame of each pair as its timestamp.
The prediction MSE averages over batch, future steps and coordinates. Gradients
flow through both sides of the loss.

During exploration, FEReg pools the context and target encodings across time and batch. At the default
batch size this gives 768 vectors per update. It uses quadratic potential, temperature
1, a Gaussian RBF with detached median pairwise distance and ridge 0.1. The logged
FEReg surrogate supplies the gradient of the free energy through a detached Stein
score. Its scalar value is not an entropy estimate. The Stein solve runs in FP32
under BF16 mixed precision. Its matrix size grows with batch size times sequence length.

### Two-phase training

This run starts from scratch and keeps the same AdamW state across both phases.
`model.exploration_fraction` sets the split of `trainer.max_steps`. With the default
0.5 split and 50,000 updates, the schedule is

| Updates | Regularizer | Encoder cosine decay | Predictor / encoder LR |
|---|---|---|---|
| 1–25,000 | Quadratic FEReg | 5e-4 to 5e-5 | Linear from 0 to 1 |
| 25,001–50,000 | SteinSoftBudget | 1e-4 to 1e-5 | Fixed at 1 |

The predictor warmup fraction applies within exploration. At the switch, both
learning rates jump to 1e-4 and `train/exploitation` changes from 0 to 1.
W&B logs both rates and the ratio under `optimization/`.

During exploitation, SteinSoftBudget estimates a separate score at each clip position, averaging
the surrogate over examples, time and coordinates. It adds a squared log penalty
on the ratio of centered covariance trace to latent width. The trace is computed
across the batch and averaged over time. The entropy and penalty weights are
0.008 and 0.01, with an outer weight of 1.

Validation evaluates 8,192 fixed clips every 1,000 updates. Model selection
uses pooled prediction MSE divided by the mean per-coordinate variance of all
validation target encodings. Compare the validation metrics at steps 25,000
and 50,000 to measure the change during exploitation.

### Diagnostics

Every 25 training steps the logger records encoder, predictor and global gradient
norms before clipping. `fereg/gradient_norm` measures the unweighted FEReg gradient
with respect to the pooled encodings, before multiplication by the loss weight.

At validation, `val/skill_score` is one minus prediction MSE divided by persistence
MSE. Zero means the predictor matches copying the initial encoding. The score is
omitted if the baseline error is zero. Mean displacement and cosine similarity
compare adjacent encoded states separated by the configured frame skip.

Covariance diagnostics include numerical rank, entropy effective rank and
participation ratio. Numerical rank counts eigenvalues above the largest
eigenvalue times the latent width times FP32 machine epsilon. The norm of the
mean vector measures centering separately from the mean vector length.

The `RepresentationDiagnostics` callback uses fixed samples and FP32 encoding.

- `latent/twonn_dimension` uses up to 2,048 validation windows. Both nearest
  neighbors must come from outside the query's physical family. The estimate
  is the reciprocal mean log distance ratio. Zero distances and ties are skipped.
  A split without valid pairs yields no estimate. Treat this as a sampling-sensitive check.
- Each physical coordinate has a `probe/<name>_r2` metric. These scores and
  `probe/mean_r2` measure validation
  performance of an affine least-squares readout fitted on up to 4,096 training
  windows. The targets are the simulated state values at the last context frame.
  Only this diagnostic reads physical states during training. Set `probe: false`
  to disable it. Neither probe scores nor test data influence checkpoint selection.

Each run saves `config.yaml` and `checkpoints/{best,last,step_XXXXX}.ckpt` under
`outputs/<system>/<run_id>/`. Periodic checkpoints are spaced 2,000 updates apart.
To resume, replace RUN_ID with the saved run directory name.

```bash
RUN=outputs/lotka_volterra/RUN_ID
uv run python scripts/train.py fit --config "$RUN/config.yaml" --ckpt_path "$RUN/checkpoints/last.ckpt"
```

Lightning restores model, optimizer and scheduler state. Mid-epoch resume can
change the shuffled batch order.

## Extract dense latents

```bash
uv run python scripts/extract_latents.py --checkpoint "$RUN/checkpoints/best.ckpt"
```

Keep the resolved YAML alongside the checkpoints directory. The script runs the frozen
encoder in FP32 with stride one and writes BF16 SafeTensors under `$RUN/latents/best/`.
Use `--root` to relocate the input dataset or `--output` to choose a new destination.
Each split file contains `latents` shaped [videos, valid context windows, latent dimension],
`trajectory_id`, `family_id` and a shared `frame_id` vector marking the last frame of each
context. The metadata includes the checkpoint SHA-256, training step and dataset settings.
