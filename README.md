<h1 align="center">From Pixels to Equations</h1>

<p align="center">
  <strong>Discovering Dynamical Structure in Joint-Embedding Predictive Architectures</strong><br>
  Gabriele Gavino Pintus &nbsp;·&nbsp; Alessio Ansuini<br>
  <em>Extended abstract submitted to NLDL 2027</em>
</p>

<p align="center">
  <a href="https://gabrielepintus.github.io/PixelsToEquations/">Website</a> &nbsp;·&nbsp;
  <a href="docs/protocol.md">Method</a> &nbsp;·&nbsp;
  <a href="reference/README.md">Reproduce</a> &nbsp;·&nbsp;
  <a href="docs/workflow.md">Train</a>
</p>

![Lotka–Volterra video frames pass through a visual encoder. The learned state traces an orbit, and symbolic equations forecast its two coordinates.](website/public/figures/overview.svg)

**Can we discover equations of motion from video alone?** We train a JEPA to predict visual embeddings, compress their history with a predictive autoencoder, and fit symbolic equations to the resulting trajectories. To interpret the variables without labels, we add particles or move the projectile and measure how each variable responds.

## Results

Both models start from the same learned state and predict **116 frames ahead** without further observations. We report R² in the learned coordinates after 29 updates.

| System | Symbolic R² | Affine R² | Input frames | Variables | Notebooks |
|:---|---:|---:|---:|---:|:---|
| Lotka–Volterra | **0.99731** | 0.99675 | 1 | 2 | [Discovery](notebooks/lotka_volterra.ipynb) · [Interpretation](notebooks/lotka_volterra_interpretability.ipynb) |
| Projectile motion | **0.95439** | 0.95262 | 2 | 4 | [Discovery](notebooks/projectile_motion.ipynb) · [Interpretation](notebooks/projectile_motion_interpretability.ipynb) |

<sub>375 test videos per system, four starts per video. Earlier exploratory runs used the same test split. <a href="reference/scores.csv">Scores</a> · <a href="reference/paired.csv">Paired intervals</a></sub>

## Verify the results

Replay both forecasts on CPU with Python 3.12 and [uv](https://docs.astral.sh/uv/). No training or checkpoint download is required.

```bash
uv sync --locked
uv run python scripts/verify_reference.py
```

## Citation

```bibtex
@unpublished{pintusFromPixelsToEquations,
  title  = {From Pixels to Equations: Discovering Dynamical Structure
            in Joint-Embedding Predictive Architectures},
  author = {Pintus, Gabriele Gavino and Ansuini, Alessio},
  note   = {Extended abstract submitted to NLDL 2027}
}
```

---

[Source](src/pixels_to_equations/) · [Experiments](docs/experiments.md) · [Benchmarks](docs/benchmark_review.md) · [Tests](docs/workflow.md#development) · [MIT](LICENSE)
