# From Pixels to Equations

**Discovering Dynamical Structure in Joint-Embedding Predictive Architectures**

Gabriele Gavino Pintus and Alessio Ansuini · Extended abstract submitted to NLDL 2027

[Interactive demo](website/README.md) · [Discovery protocol](docs/protocol.md) · [Results](reference/scores.csv) · [Citation](CITATION.cff)

Can we discover equations of motion from video alone? We train a JEPA to predict visual embeddings, compress their history into a low-dimensional state, then fit symbolic equations to trajectories of that state. Controlled image edits help us interpret the variables without simulator labels.

| System | Input frames | Variables | Affine R² | Symbolic R² | Notebooks |
|---|---:|---:|---:|---:|---|
| Lotka–Volterra | 1 | 2 | 0.99675 | **0.99731** | [Discovery](notebooks/lotka_volterra.ipynb) · [Interpretation](notebooks/lotka_volterra_interpretability.ipynb) |
| Projectile motion | 2 | 4 | 0.95262 | **0.95439** | [Discovery](notebooks/projectile_motion.ipynb) · [Interpretation](notebooks/projectile_motion_interpretability.ipynb) |

These are endpoint scores in the learned coordinates after 29 autonomous updates spanning 116 video frames. Each system has 375 test videos with four starting points per video. The two predictors use the same initial states. [Paired intervals](reference/paired.csv) resample entire trajectory families. Earlier exploratory runs evaluated older models on the same test split.

## Verify the results

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Run from the repository root.

```bash
uv sync --locked
uv run python scripts/verify_reference.py
```

This CPU check needs only the [compact reference files](reference/README.md) in Git. It replays both predictors, verifies every point of the test R² curves, checks the simplified equations and recomputes paired endpoint intervals. No training, GPU, Julia installation or W&B account is needed for replay.

To explore the models in a browser, run `cd website && npm ci && npm start` and open [localhost:8077](http://127.0.0.1:8077/). The trained networks and equations run locally.

## Reproduce the full analysis

The [reference guide](reference/README.md) covers the separate checkpoint archive, validation sweep, symbolic search replay, notebooks and poster figures. The archive is optional for verification and training from scratch.

## Train new models

The following commands reproduce the experimental protocol. They use 112 × 112 images, a 16-dimensional frame encoder, two training phases and an affine predictive autoencoder. The original 64-dimensional experiment used a different representation.

### 1. Generate data and train the JEPAs

Each dataset contains 2,500 videos of 128 frames. The simulator splits trajectory families into 1,750 training, 375 validation and 375 test videos. The default renders use 4× supersampling and lossless WebP.

```bash
uv run python scripts/generate_data.py --config configs/data/lotka_volterra.yaml
uv run python scripts/generate_data.py --config configs/data/projectile_motion.yaml

uv run python scripts/train.py fit --config configs/training/lotka_volterra.yaml
uv run python scripts/train.py fit --config configs/training/projectile_motion_history.yaml
```

Use a BF16-capable GPU for full training. Sign in to W&B or set `WANDB_MODE=offline` to log locally. Only training logs to W&B. The projectile predictor receives two consecutive embeddings sampled four frames apart. See [training details](docs/training.md) for hyperparameters, diagnostics and alternatives.

### 2. Export frame embeddings

Substitute the two run IDs printed by training. These exports use the final JEPA checkpoints and the paths in [local.yaml](configs/experiments/local.yaml). For additional experiments, give each export and experiment its own directory.

```bash
uv run python scripts/extract_latents.py \
    --checkpoint outputs/lotka_volterra/LV_RUN_ID/checkpoints/last.ckpt \
    --output outputs/lotka_volterra/latents/last
uv run python scripts/extract_latents.py \
    --checkpoint outputs/projectile_motion/PM_RUN_ID/checkpoints/last.ckpt \
    --output outputs/projectile_motion/latents/last
```

### 3. Select context length and bottleneck width together

The affine sweep trains 144 reducers across the two systems. Preview the commands first. Each width can run independently.

```bash
experiment=configs/experiments/local.yaml
uv run python scripts/sweep_reduction.py --sweep affine --experiment "$experiment" --dry-run
for width in {1..8}; do
    uv run python scripts/sweep_reduction.py --sweep affine --experiment "$experiment" --width "$width"
done
uv run python scripts/evaluate_sweep.py --sweep affine --experiment "$experiment"
```

We average validation forecast NMSE over three seeds, then select the shortest history and smallest width within 0.01 of the best mean over the grid. The best validation seed for that configuration supplies the reducer checkpoint.

### 4. Discover equations from the selected affine reducers

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
uv run python scripts/discover.py --experiment configs/experiments/local.yaml --jobs 2
```

PySR may install Julia on first use. The default fits and validates the equations. Use `--stage fit` or `--stage evaluate` to run the stages separately. Each search samples up to 4,096 distinct training windows. Set `--train-windows` consistently across both stages to change that budget.

After fixing the selection, score the test set separately.

```bash
uv run python scripts/discover.py --experiment configs/experiments/local.yaml --stage test
```

Results appear in `outputs/experiments/local/evaluation/symbolic/`. Keep frozen results intact and use a new experiment directory for subsequent searches.

## Development

```bash
uv run ruff check
uv run ruff format --check
uv run pytest -q
cd website && node --test coordinates.test.mjs
```

The Python tests include a CPU training and export check. The JPEG decoder test requires compatible FFmpeg libraries. The optional upstream DySIB test skips when the external repository is absent.

- [Source package](src/pixels_to_equations/) contains data loaders, models, discovery, evaluation and image interventions.
- [Benchmark review](docs/benchmark_review.md) and [DySIB pilot](docs/dysib.md) describe the comparisons and their limits.
- [Earlier experiments](docs/experiments.md) records the historical controls and ablations.
- [MIT license](LICENSE) covers the project code. Third-party components retain their own licenses.
