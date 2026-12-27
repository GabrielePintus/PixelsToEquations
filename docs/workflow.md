# Train new models

Run these commands from the repository root with Python 3.12 and [uv](https://docs.astral.sh/uv/). Start with `uv sync --locked`.

The [reference experiments](protocol.md) follow this workflow. They use 112 × 112 images, a 16-dimensional frame encoder, two training phases and an affine predictive autoencoder. The original 64-dimensional experiment used a different representation.

## 1. Generate data and train the JEPAs

Each dataset contains 2,500 videos of 128 frames. The simulator splits trajectory families into 1,750 training, 375 validation and 375 test videos. The default renders use 4× supersampling and lossless WebP.

```bash
uv run python scripts/generate_data.py --config configs/data/lotka_volterra.yaml
uv run python scripts/generate_data.py --config configs/data/projectile_motion.yaml

uv run python scripts/train.py fit --config configs/training/lotka_volterra.yaml
uv run python scripts/train.py fit --config configs/training/projectile_motion_history.yaml
```

Use a BF16-capable GPU for full training. Sign in to W&B or set `WANDB_MODE=offline` to log locally. Only training logs to W&B. The projectile predictor receives two consecutive embeddings sampled four frames apart. See [training details](training.md) for hyperparameters, diagnostics and alternatives.

## 2. Export frame embeddings

Substitute the two run IDs printed by training. These exports use the final JEPA checkpoints and the paths in [local.yaml](../configs/experiments/local.yaml). For additional experiments, give each export and experiment its own directory.

```bash
uv run python scripts/extract_latents.py \
    --checkpoint outputs/lotka_volterra/LV_RUN_ID/checkpoints/last.ckpt \
    --output outputs/lotka_volterra/latents/last
uv run python scripts/extract_latents.py \
    --checkpoint outputs/projectile_motion/PM_RUN_ID/checkpoints/last.ckpt \
    --output outputs/projectile_motion/latents/last
```

## 3. Select context length and bottleneck width together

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

## 4. Discover equations from the selected affine reducers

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

## Further reading

- [Source package](../src/pixels_to_equations/)
- [Earlier experiments and ablations](experiments.md)
- [Benchmark review](benchmark_review.md) and [DySIB pilot](dysib.md)
