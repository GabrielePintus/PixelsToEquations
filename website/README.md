# Local interactive demo

From the repository root, install the locked browser dependencies once and start the preview.

```bash
cd website
npm ci
npm start
```

Open [the demo](http://127.0.0.1:8077). The server binds to loopback and serves only `public/`. Stop it with Ctrl+C. The npm prepare script copies the fonts and single-threaded WebAssembly runtime into `public/vendor/`. After setup, the experiment works offline. There is no inference service. The GitHub link is external.

## Experiments

- **Lotka–Volterra** — Select a color by name and click the canvas to add a particle. Click a nearby dot to erase it, or use the plus and minus controls. Each population is limited to 20–112 dots. Both centered coordinates mix information from the two populations.
- **Projectile motion** — Move the blue marker to translate both observations. Move the teal marker to adjust the earlier observation relative to the current one. Arrow controls make finer edits. The markers represent two separate blue-ball input images four frames apart. The inferred flight path is anchored at the current position. Its scale comes from local perturbations.
- **Inside the model** shows the visual embedding, the initial state, the change in approximate visual units since reset and the simplified equations. The initial state, time series and Lotka–Volterra phase plane use the same simplified coordinates. The demo displays three significant figures and uses full precision for all 29 symbolic updates.

For Lotka–Volterra, we center the two coordinates at the learned equilibrium. For projectile motion, we separate the state into two independent pairs, each consisting of a coordinate and its four-frame change. Neither transformation uses simulator labels. The flight path and the changes since reset use a separate calibration based on image edits.

Run `node --test coordinates.test.mjs` from this directory to check the equation rendering and verify that both coordinate changes preserve every update.

The vector display enlarges input markers for interaction. The models receive 112 × 112 RGB images assembled from sprites rendered with the training colors and 4× supersampling. Neighboring sprite fringes are composited by channel minimum, so closely spaced dots can differ slightly from a whole-frame Lanczos render. Arbitrary edits can move outside the training distribution.

The visually grounded Lotka–Volterra display separates the linear response at equilibrium from the exact nonlinear remainder `sin(θ) − θ`. The two cross coefficients give the local effects of prey and predator edits. The projectile display highlights the vertical intercept at the training mean. Table 2 uses the means and standard deviation from the final validation check in `notebooks/projectile_motion_interpretability.ipynb` (256 videos). The simulated vertical reference is `−0.24 × 112 × (4/30)²` pixels per step squared. Simulator settings enter only this comparison.

## Model provenance

The small inference assets in `public/models/` are sufficient to run the demo. They contain the two CNNs and reducers from sweep 2192847, the original symbolic increments and sprites. The displayed R² values come from `outputs/evaluation/unified/affine/2192847/symbolic/test/scores.csv`.

To rebuild the models from local checkpoints, use the repository environment with ONNX 1.17 installed. Run from the repository root.

```bash
uv run --with onnx==1.17.0 python website/export.py
```

The exporter splits long GroupNorm reductions into rows to reduce floating-point drift in the browser. The stored bases in `grounding.json` are the training-only matrix B from each interpretability notebook and the symbolic center (Lotka–Volterra) or mean training coordinate (projectile). Regenerate these if changing checkpoints. The projection is local and approximate. It does not enter the symbolic rollout.

## Research page

The top of the page, equations and static figures load before the interactive example. The inference runtime loads as the reader approaches the demo. The [direct demo link](http://127.0.0.1:8077/#demo) also works.

Rebuild Figures 1 to 5 with `uv run python website/figures.py` from the repository root with the original dataset, validation embeddings and sweep outputs available. Figure 1 uses Lotka–Volterra validation video 1285. The stacked frames illustrate observations at times 0, 4 and 8. The initial symbolic state comes from frame 8. The four convolutional stages are schematic. The final strip shows the actual 16 features of frame 8, with sign encoded by color and magnitude by saturation. Figure 2 plots the validation means in `dimensions.csv` for the configurations in `selection.csv`, with orange dots marking the selected dimensions. Figure 3 uses the saved test curves. For Figures 4 and 5, `edits.json` contains the Lotka–Volterra interpretability notebook's validation effects `dv` and appearance assignments `visual` (0 blue, 1 orange), and the projectile notebook's training shift weights `modes`.

After `npm ci` in `website/` stages the KaTeX fonts, rebuild the two architecture diagrams with `uv run python website/architecture.py` from the repository root. The SVGs store math as outlines so the labels also render offline. The JEPA diagram shows the squared distance between the predicted and observed embeddings. The autoencoder diagram shows the squared distance between the predicted and observed histories. Both layouts use frames 0, 4 and 8 from projectile validation trajectory 16. The enlarged ball markers follow the centers measured from the images. Embeddings come from the frozen validation cache. The JEPA and autoencoder forecasts come from the last JEPA checkpoint and the selected reducer checkpoint, respectively. All embedding strips share one magnitude scale. The four-dimensional states share a separate scale.

The abstract summarizes the current experiments. The BibTeX entry is provisional. Neither the review manuscript nor a poster is included.

## GitHub Pages

The manual **Publish research page** workflow builds the locked dependencies,
tests the coordinates, and deploys only `website/public/`. Select GitHub
Actions as the Pages source before launching it. Ordinary pushes run the
checks without publishing a site.
