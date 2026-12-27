# Earlier experiments and controls

These commands document the development experiments. Some depend on historical run IDs or cluster directories outside the reference archive. Use the [main workflow](workflow.md) to train new models or the [reference guide](../reference/README.md) to reproduce the reported results.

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

## Reproduce the original predictive bottleneck sweep

The [predictive sweep](../configs/reduction/predictive.yaml) uses the frozen 16D
frame embeddings in the two caches listed in [the launcher](../scripts/sweep_reduction.py).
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

The [ablation config](../configs/reduction/ablation.yaml) fixes AdamW weight
decay at 0.0001 on encoder, decoder and predictor, including biases. The
[launcher](../scripts/ablate_reduction.py) pairs seeds 0, 1 and 2 across each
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
