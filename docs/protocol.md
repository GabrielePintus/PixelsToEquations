# Discovery protocol

Follow the [training guide](workflow.md) to run new experiments or the [reference guide](../reference/README.md) to replay the reported results.
The reference run uses a 16-dimensional encoder. Its scores should be compared only with models evaluated in the same representation. The earlier 64-dimensional experiments have different targets.

## Select context length and bottleneck width together

The shared sweep uses both frozen JEPA caches. Each predictor family has 144
runs across two systems, contexts 1–3, widths 1–8 and seeds 0–2. The affine
predictor and the 32-unit MLP control use the same MLP encoder and decoder,
AdamW weight decay of 0.0001, 5,000 optimizer updates and 16 training steps
per forecast. W&B groups each run by system.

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

## Discover equations from the selected affine reducers

[Discovery](../scripts/discover.py) reads the joint `selection.csv` and resolves the
selected `best.ckpt` for each system.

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
The [report generator](../src/pixels_to_equations/discovery/report.py) saves validation curves, equations, scores and the selected map. New exports store checksums for every split. A separate holdout stage locks the selection and checks the split files before scoring. The archived run acquired split checksums during release preparation, after the original evaluation.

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
