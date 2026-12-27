# Pixels to Equations

This repository generates Lotka–Volterra and projectile motion videos. It trains
a joint-embedding predictive architecture (JEPA) and exports dense latent trajectories.
The [Lotka–Volterra](notebooks/lotka_volterra.ipynb) and
[projectile motion](notebooks/projectile_motion.ipynb) notebooks show how
to choose a predictive representation and discover equations from it.
This experiment uses FEReg and a 16-dimensional encoder,
so its results are not directly comparable to the original 64-dimensional paper run.

The [benchmark review](docs/benchmark_review.md) groups the competing approaches.
The [DySIB pilot](docs/dysib.md) compares temporal context and latent width on both datasets.

## Quick check

Run from the repository root with uv and Python 3.12.

```bash
uv sync --locked
uv run pytest -q
```

The integration test generates a small Lance dataset in a temporary directory,
trains for five CPU BF16 steps across both phases with logging disabled, checks the checkpoint files
and compares exported BF16 latents against the frozen encoder.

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
encoding. Keep one replica because rendering is deterministic. Use two
frames for both the encoder and data context to make motion observable.

### Shared data layout

Optimization and extraction read only metadata and the image column. They rely on
the original frame order. Family IDs equal the integer quotient of video ID and replica count.

## Train

For Lotka–Volterra, encode one RGB frame per state.

```bash
uv run python scripts/train.py fit --config configs/training/lotka_volterra.yaml
```

For projectile motion, stack two RGB frames in chronological order.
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

## Reduce frozen projectile embeddings

From the repository root, run all four encoder and predictor combinations in
sequence. Each network can be affine or an MLP. The decoder is always an MLP.

```bash
uv run python scripts/train_reduction.py compare --config configs/reduction/projectile_motion.yaml
```

For one combination, use `fit` and specify the two architectures.

```bash
uv run python scripts/train_reduction.py fit --config configs/reduction/projectile_motion.yaml \
    --model.encoder linear --model.predictor mlp
```

The YAML points to the 112×112 run `9f27fc980e/latents/last`. To switch runs,
pass `--data.cache` with the dense cache directory and `--data.root` with its
matching dataset. Only the reduction networks train. Each batch contains
observed pairs from one flight per window, starting with frames (0, 4), (4, 8)
and continuing through (64, 68) for a window starting at zero.

The encoder maps each 32D pair to four coordinates. By default a fixed affine
transform fitted on training pairs whitens all 32 input directions. Disable
with `--model.whiten_input false`. The checkpoint stores the transform.
The loss combines reconstruction of observed pairs, 16 recursive predictions
in the reduced space, decoded future pair error and a penalty for deviation
from zero mean and identity covariance. Both decoded losses use original
JEPA coordinates. Only the first pair initializes the forecast.

W&B records one run per variant under `PixelsToEquations`, group
`projectile_motion`, job type `reduction`. Compare `probe/vx_r2` with
`raw_probe/vx_r2` and `pca_probe/vx_r2` on the same validation pairs.
Probes fit on all training pairs using physical labels at the later frame.
Labels are used exclusively for evaluation. TwoNN uses a fixed validation
sample and excludes neighbors from the same flight.

Find the resolved configuration and `checkpoints/{best,last}.ckpt` under
`outputs/reduction/projectile_motion/<run_id>/`. The best checkpoint minimizes
`val/future_mse` over the entire rollout. For downstream analysis, pass raw
pairs to the loaded model so it applies the stored input transform.

```python
from pixels_to_equations.data.latent_pairs import pair_frames
from pixels_to_equations.models.reduction import PredictiveAutoencoder

model = PredictiveAutoencoder.load_from_checkpoint(path, map_location="cpu").eval()
q = model.requires_grad_(False)(pair_frames(z.float(), skip=4))  # z is [video, frame, 16]
```

## Select context length and bottleneck width together

The shared sweep uses both frozen JEPA caches. Each predictor family has 144
runs across two systems, contexts 1–3, widths 1–8 and seeds 0–2. The affine
predictor and the 32-unit MLP control use the same MLP encoder and decoder,
AdamW weight decay of 0.0001, 5,000 optimizer updates and 16 training steps
per forecast. W&B groups each run by system. Preview the grid without training
or opening a W&B run with

```bash
uv run python scripts/sweep_reduction.py --sweep affine --dry-run
```

Train and evaluate one family at a time. Set `sweep=mlp` for the matched control.

```bash
sweep=affine
for width in {1..8}; do
    uv run python scripts/sweep_reduction.py --sweep "$sweep" --width "$width"
done
uv run python scripts/evaluate_sweep.py "outputs/reduction/unified/$sweep" --sweep "$sweep"
```

Every context ends at the same frames. For the first forecast, the histories
are [8], [4, 8] and [0, 4, 8]. Each update shifts the history by four frames.
Training starts at frames 8–63 and validation at 8–11, indexed from zero.
With 128 frames, 29 updates (116 frames) fit all four validation starts.
Only the newest embedding at each future step contributes to selection.

For each system and predictor, average validation forecast NMSE over matched
starts, horizons, videos and seeds. Use one cutoff across the entire grid,
the best mean plus 0.01. Choose the shortest eligible context, then the
smallest eligible width at that context. Choose the best validation seed
within that pair. The selected context estimates how much observed history
suffices for prediction under this setup. It cannot establish physical
differential order on its own.

`outputs/evaluation/unified/<sweep>/selection.csv` records this joint choice,
the checkpoint run ID and the selection frequency over 2,000 paired bootstrap
draws. The separate `dimensions.csv` reports width choices conditional on
each context. No physical labels or test trajectories enter selection.

## Discover equations from the selected affine reducers

[Discovery](scripts/discover.py) reads the joint `selection.csv` and resolves the
selected `best.ckpt` for each system. Run from the repository root with the
development dependencies installed. Omit the array ID for a local sweep.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
uv run python scripts/discover.py 2192847 --jobs 6
```

The default runs both stages. Use `--stage fit` for PySR alone or
`--stage evaluate` to replay the cached expressions without starting Julia.
Each worker runs one serial PySR search at a time. Reduce `--jobs` on
memory-limited machines. The first search may install Julia.

The reducer configuration supplies the stride and validation horizon. In
this sweep each search uses the same sample of 4,096 training windows, 29
updates of four frames each and observations from the frozen encoder. PySR
fits all increments jointly. It initializes from a least-squares fit to
observed increments and scores autonomous rollouts against the observed
future states. The affine predictor supplies only the validation baseline.

For each reducer we keep the lowest training rollout MSE across three search
seeds, breaking ties by expression size. Evaluation replays the loss, scores
all four starts per validation video and checks for an equivalent real modal
form of the selected map. Each complex conjugate pair defines a plane. When
the selected context has two frames and exactly two distinct real modes remain,
we group them into the first plane. The second-order form is a coordinate
choice. It does not establish physical order. If there are several ways
to pair real modes, the code keeps the original map.

For maps mixing affine increments and sines of
affine functions, it tries to center the coordinates at a common zero of the
increments and sine arguments. Both transformations must reproduce the
original forecasts within numerical precision. Unsupported maps retain
their original equations.
The [report generator](scripts/report_discovery.py) saves `report.md`, the
equations, validation scores, forecast curves, selected maps and plot under
`outputs/evaluation/unified/affine/2192847/symbolic/`. Each seed has its own
frontier and settings, including a checksum of the regression inputs.

### Evaluate the frozen equations on test videos

After selection, run the separate test stage explicitly. The default `all`
stage stops after validation.

```bash
uv run python scripts/discover.py 2192847 --stage test
```

This stage records the selected equations and input checksums in
`symbolic/test/frozen.json` before scoring. A replay refuses changes to those
inputs. It uses the same window starts, stride and horizon as validation,
checks the transformed equations against the original rollouts and writes
`report.md`, `test.png` and CSV tables in the same test directory. Paired
bootstrap intervals resample complete trajectory families. The test videos
for sweep 2192847 also appeared in earlier evaluations of older models.

## Replay the final notebooks and export poster figures

Both notebooks include executed cells. To rerun them, select the project
Python 3.12 kernel after `uv sync --locked`. Sweep `2192847` requires the
local 112 × 112 datasets, frozen JEPA caches, selected reducer checkpoints,
the three cached search frontiers per system, and the evaluation outputs
from the discovery and test stages above. The notebooks verify the frozen
inputs, replay the training losses and validation forecasts, and read the
test tables. They do not launch training, Julia or W&B.

| Notebook | History | Compression | Reducer | Symbolic test R² at +116 |
|---|---|---|---|---:|
| [Lotka–Volterra](notebooks/lotka_volterra.ipynb) | One frame | 16 → 2 | `1f30aa0d12` | 0.99731 |
| [Projectile motion](notebooks/projectile_motion.ipynb) | Two frames | 32 → 4 | `fb5b135726` | 0.95439 |

Rebuild the three paired figures from the repository root with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/poster_figures.py 2192847
```

The [figure script](scripts/poster_figures.py) writes vector PDFs and 300 dpi
PNGs in `outputs/evaluation/unified/affine/2192847/poster/`.

### Figure captions

1. **Predictive sufficiency.** Each curve averages the validation NMSE of
   three reducer seeds. Rings mark the shortest context and then the smallest
   dimension within 0.01 of the best mean for each system. The selected
   representations use two coordinates for Lotka–Volterra and four for
   projectile motion.
2. **Discovered equations.** Lines show autonomous symbolic forecasts from
   diamonds at frame 8. Circles show encoded observations. Blue, teal and
   orange mark the 10th, 50th and 90th percentiles of observed trajectory
   spread in the displayed validation plane. The axes show centered
   coordinates for Lotka–Volterra and two learned modal coordinates for
   projectile motion. The projectile update uses all four variables.
   Each prime advances four frames. Only displayed coefficients are rounded.
3. **Test accuracy.** Each model forecasts 29 updates from four starts in
   each of 375 test videos per system. The top row averages R² across reduced
   coordinates. The bottom row measures error in the newest decoded JEPA
   embedding relative to training variance. Symbolic equations improve
   endpoint R² on both systems. Mean projectile embedding NMSE rises slightly
   from 0.009664 to 0.009720. These videos were held out of the current
   selection and appeared in earlier exploratory evaluations.

## Reproduce the original predictive bottleneck sweep

The [predictive sweep](configs/reduction/predictive.yaml) uses the frozen 16D
frame embeddings in the two caches listed in [the launcher](scripts/sweep_reduction.py).
It compares one and two observations on Lotka–Volterra and two on projectile
motion. All three conditions use the same MLP architecture and three seeds.
Each width launches nine independent runs with scalar W&B logging.

```bash
for width in {1..8}; do
    uv run python scripts/sweep_reduction.py --width "$width"
done
```

Train for 5,000 updates with skip 4. In all conditions the last observation
in the initial history is at frame 4 through 63 for training, or 4 through 7
for validation (zero-based). The decoder reconstructs the complete history
at steps 0 through 16 from the initial code alone. This mean squared error,
latent prediction MSE at steps 1 through 16 and the whitening penalty have
equal weights. The original projectile comparison retains its four-term loss
through its explicit `future_weight` setting.

Checkpoint selection uses `val/forecast_nmse`. Score only the newest 16D
embedding at each of the 30 future steps. Divide MSE by the mean per-feature
training variance of the original frames. Average over horizons, the four
matched starts, videos and then seeds. Select the smallest width whose mean
is within 0.01 of the minimum in each condition. This is a relative accuracy
criterion over the tested widths, conditional on the frozen JEPA and predictor.

After all runs finish, evaluate locally from a directory containing their
configs and both checkpoints. The optional probes read physical labels only
after selection. No test trajectories enter this analysis.

```bash
uv run python scripts/evaluate_sweep.py outputs/reduction/predictive --probes
uv run python scripts/plot_sweep.py
```

`outputs/evaluation/predictive/` contains run and dimension CSVs, arrays of
errors by width, seed, video and horizon, optional probe scores and a local
figure. The bootstrap column reports the selection frequency over 2,000
paired resamples of seeds and videos, keeping all starts of a video together.
It describes sensitivity conditional on the selected checkpoints.

## Ablate predictor capacity and weight decay

The [ablation config](configs/reduction/ablation.yaml) fixes AdamW weight
decay at 0.0001 on encoder, decoder and predictor, including biases. The
[launcher](scripts/ablate_reduction.py) pairs seeds 0, 1 and 2 across each
configuration. Each task trains three reducers in one Python process with
independent W&B runs under the system group and job type `predictor_ablation`.

| Tasks | System | Context | Bottleneck | Predictors in task order |
|---|---|---:|---:|---|
| 0–3 | Lotka–Volterra | 1 | 2 | Affine, MLP widths 2, 4, 8 |
| 4–7 | Projectile motion | 2 | 4 | Affine, MLP widths 4, 8, 16 |

Preview the 24 runs, inspect a single task, or preview a change to the
predictor decay alone.

```bash
uv run python scripts/ablate_reduction.py --dry-run
uv run python scripts/ablate_reduction.py --task 1 --dry-run
uv run python scripts/ablate_reduction.py --task 1 --predictor-weight-decay 0.01 --dry-run
```

Remove `--dry-run` with an explicit task to train. Use `--weight-decay` to
set the decay on all components. Optional tasks 8 and 9 retain the previous
32-unit MLP on Lotka–Volterra and projectile motion respectively. These six
runs isolate the decay change against the matching zero-decay runs from
sweep 2191180. The main 24-run grid varies capacity at fixed decay.

Checkpoint selection still uses `val/forecast_nmse`. Every validation pass
also fits an affine map to the predictor increments on 16,384 training
states and rolls it forward for 30 updates. The scalar metrics
`val/affine_mean_r2` and `val/predictor_mean_r2` compare both forecasts
with observed coordinates. `val/affine_vs_predictor_mean_r2` measures how
closely the affine forecast follows the predictor. Each metric also has
an `endpoint_r2` counterpart at 120 frames.

## Earlier comparison of direct regression and MLP distillation

The local comparison uses the one-frame Lotka–Volterra reducer `c602e60a04`
and two-frame projectile reducer `8fa8384f23` from sweep `2191180`. It
requires the two reducer folders under `outputs/reduction/predictive/2191180/`
and their dense JEPA caches. Each symbolic map adds a jointly fitted vector
of increments every four frames.

- **A · Direct** minimizes 30-step autonomous rollout MSE against the encoded
  observations in 4,096 training windows.
- **B · Distillation** fits one-step MLP increments at the 122,880 current
  states from those windows. Only the MLP supplies target values for this search.

Each method gets a separate affine initialization fitted to its own targets.
Both use the same search settings, including a total size limit of 22 nodes
per coordinate on average. Within each search seed we keep the expression
with the lowest training loss. The two training losses measure different
quantities. Compare the methods on the shared validation rollouts instead.

```bash
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes JULIA_NUM_THREADS=1
for system in lotka_volterra projectile_motion; do
    for method in direct distill; do
        for seed in 0 1 2; do
            uv run python scripts/compare_symbolic.py "$system" "$method" --seed "$seed"
        done
    done
done
uv run python scripts/evaluate_symbolic.py
```

The evaluator replays each saved equation to check its training loss. It
then starts each model from the same four observed states per validation
video (frames 4–7) and runs it autonomously for 120 frames. The scores
include coordinate-averaged R² in the reduced space and decoded forecast
NMSE in the frozen 16D embedding. Search frontiers, settings, equations,
scores and plots stay in `outputs/evaluation/predictive/2191180/symbolic/`.
