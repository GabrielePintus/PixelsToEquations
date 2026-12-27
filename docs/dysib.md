# RQ1 · How much history and how many predictive coordinates?

Compare the [predictive-sufficiency sweep](../README.md#select-context-length-and-bottleneck-width-together) with the conditional information sweeps in [Martini et al., section III.2](https://arxiv.org/html/2604.24662v3#S3.SS2). The first question is whether information saturates. If it does, ask where the plateau begins. A high score alone cannot identify the physical state.

## Reproduction

Run from the repository root with the development dependencies installed. The [adapter](../src/pixels_to_equations/models/dysib.py) imports the original PyTorch network and loss from an external GPL-3.0-or-later checkout. It checks the SHA-256 of [models.py](https://github.com/paarthgulati/DYSIB_Pendulum/blob/77536c7bced969d32081a64b3d8aa09f8e2cc493/models.py) before importing. No upstream checkpoint or pendulum data is needed.

```bash
git clone https://github.com/paarthgulati/DYSIB_Pendulum.git outputs/dependencies/dysib
git -C outputs/dependencies/dysib checkout 77536c7bced969d32081a64b3d8aa09f8e2cc493
uv run python scripts/prepare_dysib.py lotka_volterra
uv run python scripts/prepare_dysib.py projectile_motion
```

The [cache builder](../scripts/prepare_dysib.py) reads only train and validation images from the existing 112 × 112 Lance datasets. The grayscale conversion, bilinear resize to 28 × 28 and division by 255 follow the [upstream defaults](https://github.com/paarthgulati/DYSIB_Pendulum/blob/77536c7bced969d32081a64b3d8aa09f8e2cc493/data.py). To keep color, append `--mode RGB` to both preparation commands and pass `--pixels RGB28` to the sweep. Use separate output directories for different input sizes, batches or training budgets.

The [training CLI](../scripts/train_dysib.py) uses [this Lightning configuration](../configs/benchmarks/dysib.yaml). It logs scalar metrics to W&B and keeps the resolved configuration, best validation checkpoint and final checkpoint locally. The [launcher](../scripts/sweep_dysib.py) prints standalone commands by default. Adding `--run` trains the specified plan and saves a final validation summary per run.

| Plan | Context and width | Seeds | Epochs | Runs across both systems |
|---|---|---:|---:|---:|
| diagnostic | Context 2 at widths 2 and 4 | 1 | 6 | 4 |
| pilot | Context 2 at widths 1–5, contexts 1–3 at widths 2 and 4 | 1 | 6 | 18 |
| conditional | Context 2 at widths 1–8, contexts 1–3 at widths 2 and 4 | 3 | 300 | 72 |
| grid | All combinations of contexts 1–3 and widths 1–8 | 3 | 300 | 144 |

The width-four context sweep is a project-specific control. We count each intersection once. Use `--skip-diagnostic` to complete a pilot after its two diagnostic cells have run. It is an explicit filter and does not check the earlier runs.

To repeat the short comparison, use a fresh output directory. The local pilot used offline W&B.

```bash
export WANDB_MODE=offline
base=outputs/benchmarks/dysib/repeat
uv run python scripts/sweep_dysib.py --plan pilot --output "$base/original" --run
uv run python scripts/sweep_dysib.py --plan pilot --standardize --output "$base/standardized" --run
uv run python scripts/sweep_dysib.py --plan diagnostic --standardize --disjoint --output "$base/disjoint" --run
uv run python scripts/evaluate_dysib.py "$base/original" "$base/standardized" "$base/disjoint" --output "$base/report"
```

## Matched inputs and evaluation

- Each history ends at frame 8 through 115 inclusive. Each pair stays inside one video. The same 108 end times allow even a three-frame history followed by a disjoint three-frame target. The two-frame default advances [4, 8] to [8, 12]. With `--disjoint` it advances [4, 8] to [12, 16]. The latter changes both overlap and prediction lag.
- For each system the training split contains 1,750 videos and the validation split contains 375. No physical states or test frames enter the fit. Unlike the [upstream training script](https://github.com/paarthgulati/DYSIB_Pendulum/blob/77536c7bced969d32081a64b3d8aa09f8e2cc493/training.py), this comparison evaluates on validation data with fixed-size negative pools. It uses all available training trajectories, discarding the incomplete batch after each shuffle.
- Adam uses a constant learning rate of 0.0001, gradient norm clipping at 1 and full precision. The objective weights the two posterior KL terms by 0.01 and the predictive information term by 1. The optional `--standardize` control subtracts one global training pixel mean and divides by one global training standard deviation after scaling by 255. Both statistics are stored with the checkpoint.
- Each score averages the Gaussian InfoNCE lower bound in bits over eight fixed random validation batches of 1,024 pairs. A batch supplies 1,023 negatives and caps the score at 10 bits. Small negative estimates are possible. We reuse the same validation pairs and posterior noise streams across epochs. Report the final epoch for comparing training budgets. Preserve best checkpoints for diagnostics.
- The [summary script](../scripts/evaluate_dysib.py) writes individual scores, seed means and curves. Error bars for multiple seeds show between-seed standard deviation. These are distinct from the paper's uncertainty estimate for the information bound. The script does not infer a plateau from a single seed.
- For comparisons across encoders, latent R² and InfoNCE are different metrics. Compare selected pairs of context and dimension, then use a shared observable forecast score. The PySR extension would use the posterior mean returned by the adapter. Keep physical labels restricted to post-hoc evaluation.

## Local pilot

Rebuild the figure and CSV files for the local runs with

```bash
base=outputs/benchmarks/dysib
uv run python scripts/evaluate_dysib.py "$base/pilot" "$base/diagnostic" "$base/disjoint" --output "$base/report"
```

The local run comprised **40 fits** on the RTX 4070 SUPER with seed 0, six epochs and 1,104 updates each. There were 18 original-scale runs, 18 standardized runs and four disjoint standardized controls. The latter two stages were exploratory responses to the original results. No test split was opened.

The original grayscale [0, 1] input gave scores within 0.0005 bits of zero in all 18 cells. After resizing, global training means were 0.9785 for Lotka–Volterra and 0.9973 for projectile motion. The respective standard deviations were 0.0316 and 0.0305. Standardizing those same grayscale pixels produced the following final validation scores in bits.

| Two-frame context | Width 1 | Width 2 | Width 3 | Width 4 | Width 5 |
|---|---:|---:|---:|---:|---:|
| Lotka–Volterra | 2.01 | 5.36 | 4.96 | 5.67 | 6.53 |
| Projectile motion | 3.22 | 6.11 | 7.42 | 8.80 | 9.20 |

| System and width | One frame | Two frames | Three frames | Two frames, disjoint |
|---|---:|---:|---:|---:|
| Lotka–Volterra, 2 | 1.94 | 5.36 | 6.80 | 4.03 |
| Lotka–Volterra, 4 | 1.91 | 5.67 | 8.07 | 3.78 |
| Projectile motion, 2 | 5.72 | 6.11 | 6.08 | 4.45 |
| Projectile motion, 4 | 6.32 | 8.80 | 9.36 | 7.24 |

At width two the projectile score changes little from two to three frames, while at width four it still rises. The Lotka–Volterra context curves keep rising at both widths. Longer histories also increase the number of shared images. Important controls for a longer run include matching the negative pool, testing disjoint windows and comparing prediction of the newest observation across histories. The six-epoch results cannot establish saturation or a dimension estimate. The two systems also differ in what grayscale conversion discards.

### Does the score depend on the new frame?

```bash
uv run python scripts/check_dysib_overlap.py outputs/benchmarks/dysib/report
```

The [overlap check](../scripts/check_dysib_overlap.py) replays the final checkpoints on CPU. Within each validation batch it cyclically permutes the newest target image across examples while preserving the other images and posterior noise. CPU sampling gives slightly different unperturbed scores from the GPU. At two frames and width four, the Lotka–Volterra score fell from 5.66 to −27.76 bits and the projectile score fell from 8.80 to −359.91 bits. All 12 checked cells fell below zero. This falsifies the narrow explanation that these scores ignore the new image entirely. The altered target can also be internally inconsistent. A negative contrastive lower bound under this perturbation is neither negative mutual information nor a measure of how much dynamics the model recovered.

[Validation curves](../outputs/benchmarks/dysib/report/curves.png) · [Run-level results](../outputs/benchmarks/dysib/report/runs.csv) · [Overlap check](../outputs/benchmarks/dysib/report/overlap.csv)

## Forecasting the same physical observables

Run the [paired evaluator](../scripts/compare_dysib.py) from the repository root with the local pilot report, frozen JEPA caches and affine reducer sweep available.

```bash
uv run python scripts/compare_dysib.py --sweep 2192847 --samples 40
```

The evaluator pairs every standardized, single-step DySIB checkpoint with the same system, context, width and seed from the affine sweep. There are nine pairs per system at seed 0. Both models start from the same 375 validation videos at frames 8, 9, 10 and 11. These 1,500 overlapping windows per system supply 29 forecasts spaced four frames apart, ending at +116. The initial history is the only observation given to either predictor.

We fit a linear ridge readout and a separate nonlinear readout with 512 fixed random softplus features on each frozen representation. Both use a ridge penalty of 0.001 and training-only standardization. Simulator labels enter only these evaluation readouts and scoring. At each horizon we compute R² across windows for each physical variable and average the two scores, then average the 29 horizons equally. The targets are prey and predator populations or horizontal position and height. The per-horizon table also reports velocities separately. A negative R² means greater squared error than predicting the corresponding horizon's mean.

### Seed 0 validation results

The two configurations below were selected by the Pixels to Equations sweep. We fixed those configurations for both methods. We have no reliable DySIB saturation estimate from this pilot.

| System | Context × width | Forecast | Ours, linear | DySIB, linear | Ours, nonlinear | DySIB, nonlinear |
|---|---|---|---:|---:|---:|---:|
| Lotka–Volterra | 1 × 2 | Native | 0.983 | −0.725 | 0.995 | −0.691 |
| | | Shared affine | 0.982 | −0.200 | 0.994 | −0.203 |
| | | Encoded observations | 0.983 | 0.480 | 0.995 | 0.482 |
| Projectile motion | 2 × 4 | Native | 0.952 | −1.575 | 0.975 | −364.451 |
| | | Shared affine | 0.931 | −1.286 | 0.961 | −2.428 |
| | | Encoded observations | 0.974 | −0.846 | 0.999 | 0.091 |

- **Native** uses our learned affine predictor or DySIB's deterministic residual update initialized at the posterior mean. Across all 18 pairs, our mean rollout R² was higher in 18 with the linear readout and 17 with the nonlinear readout. The exception was one-frame, width-two projectile motion, where both scores were negative.
- **Shared affine** fits a fresh one-step least-squares transition in each frozen space with the same training protocol. Both representations still differ in forecast accuracy with this control.
- **Encoded observations** decodes actual future images through the frozen encoder. This measures readout quality without prediction drift. DySIB's low scores here show that rollout instability alone cannot account for the difference. Its projectile result also depends strongly on the readout.
- **Stochastic DySIB** averages 40 latent paths before applying each readout. At Lotka–Volterra 1 × 2, the mean was nonfinite for 412 windows at +12 frames and all 1,500 by +20. The affected scores remain missing. At projectile 2 × 4, mean R² was −1.475 with the linear readout and −132.135 with the nonlinear one.

**Limits.** DySIB saw standardized 28 × 28 grayscale images for six epochs (1,104 updates) and used the last checkpoint. Our pipeline used a pretrained 112 × 112 RGB JEPA and the best validation checkpoint from 5,000 reducer updates. This pilot compares the resulting checkpoints. A method comparison needs matched visual information, comparable training budgets including JEPA training, consistent checkpoint selection and multiple seeds. Evaluate each method's selected context and width as well as fixed pairs. Apply the same symbolic search budget to both sets of encoded observations before comparing equations on fresh trajectories. No symbolic fits or test evaluation were run in this pilot.

[Grid plot](../outputs/benchmarks/dysib/comparison/comparison.png) · [Paired scores and selection metrics](../outputs/benchmarks/dysib/comparison/paired.csv) · [All controls](../outputs/benchmarks/dysib/comparison/scores.csv) · [Per-horizon scores](../outputs/benchmarks/dysib/comparison/curves.csv)
