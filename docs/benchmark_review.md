# Which methods should Pixels to Equations benchmark against?

Focused literature review for the Lotka–Volterra and projectile experiments · 18 December 2026

**Research question.** Can a model learn from videos alone how much history to keep, how many predictive variables to use and which compact equations forecast their evolution?

**Recommendation.** Compare against **DySIB** for history and dimension selection, **Neural State Variables** for geometric state discovery, **DelayKoop** for history and linear dynamics, **SINDy autoencoders** for joint discovery, **discrete SINDy** for the equation fit alone and **Symbolic Pregression** for direct discovery from projectile footage. Add a matched affine fit before any new training. The most informative result would be a favorable trade-off between history, dimension, expression complexity and forecast error on a shared observable.

[Sortable source list and implementation links](benchmark_methods.csv) · [Current selection rule](../src/pixels_to_equations/evaluation/sufficiency.py) · [Current discovery protocol](../README.md#discover-equations-from-the-selected-affine-reducers)

## What the present numbers establish

The [Lotka–Volterra](../notebooks/lotka_volterra.ipynb) and [projectile](../notebooks/projectile_motion.ipynb) notebooks use a frozen 16D per-frame JEPA, then a predictive autoencoder with an affine predictor. The sweep picks the shortest eligible history and the smallest eligible width within that history. Eligibility means validation NMSE at most 0.01 above the best mean over the grid. Direct PySR then fits the observed reduced trajectories over 29 updates of four frames.

| System | Selected context × dimension | Affine test R² | PySR test R² | Affine mean NMSE | PySR mean NMSE |
|---|---:|---:|---:|---:|---:|
| Lotka–Volterra | 1 × 2 | 0.996752 | 0.997313 | 0.002662 | 0.002590 |
| Projectile motion | 2 × 4 | 0.952624 | 0.954389 | 0.009664 | 0.009720 |

These are matched comparisons **within each learned representation**. R² measures the reduced state at +116 frames. NMSE measures the newest decoded JEPA embedding averaged over the rollout. The projectile result illustrates why the distinction matters. The symbolic fit improves endpoint R² while slightly worsening mean embedding error. Both projectile maps are affine. A direct, rollout-optimized affine refit could explain the entire gain on that system. The fitted Lotka–Volterra update has a sine, so its closest simple competitor is also worth refitting.

## 1. Discovering state and dimension from video

**Neural State Variables (NSV)** is the main geometric comparator [1]. Chen et al. predict future image pairs, estimate intrinsic dimension on the learned representation and train a compact state representation. Their original use of consecutive pairs and the Levina–Bickel estimator differs from our context search. Chavelli et al. [3] explicitly study sensitivity to the dimension estimator, including TwoNN. This makes the comparison more informative than treating a single geometric estimate as ground truth.

**Smooth NSV** [2] adds smooth state trajectories and a continuous neural vector field. It is a useful baseline for checking whether smoother coordinates make equations easier to fit.

### Closest prior work on predictive selection

**DySIB** [4] is the most direct comparison for selecting history and dimension. In [section III.2 and figures 3–4](https://arxiv.org/html/2604.24662v3#S3.SS2), Martini et al. vary the latent width with a two-frame window and vary the window with width two. They look for saturation of estimated predictive mutual information relative to its uncertainty. Both sweeps select two on simulated pendulum videos. Their supplementary figure S2 also checks disjoint windows. This is evidence for both selection criteria on one system, with the other hyperparameter fixed during each sweep. It leaves open how the two decisions interact on a new system.

The [preprint’s figure 7 and discussion](https://arxiv.org/html/2604.24662v3) evaluate stochastic latent rollouts and identify downstream symbolic regression as future work. Our scientific question is whether **choosing a state by long-horizon forecast error yields compact equations that generalize**. Inferring history and dimension from predictive information already has direct precedent.

**First head-to-head experiment.** Give both approaches the same frame cadence, training videos, validation protocol and allowed history. Plot both selection criteria over the context × width grid. Report the two conditional sweeps from the DySIB paper separately from any joint extension. Compare each method's selected representation and repeat at matched context and width. Fit the same PySR on encoded observations in both cases. This is our extension to DySIB. Compare forecast error on common observables at matched expression complexity. Evaluate the original neural predictors separately. Use validation data for all decisions and reserve fresh families for the final comparison.

| Candidate | What to compare on both systems | What to disclose |
|---|---|---|
| NSV | Native dimension and forecast, then the same PySR on its states | A fixed pair does not discover the shortest context. A stride-four adaptation should be labeled. |
| Levina–Bickel, TwoNN | Estimate dimension on identical frozen histories for each context. Compare their chosen widths with validation error at those widths. | Repeat with trajectory exclusion and matched sample counts. An estimator alone supplies no equation. |
| Smooth NSV | Compare the neural flow separately from Smooth NSV + our PySR | Report rejected trajectories and coverage. Evaluate the full common test set. |
| DySIB | Compare information saturation with forecast-error selection, then fit shared PySR | Report both conditional sweeps and the overlap of past and future windows. |

A dimension estimate that changes with neighborhood scale may still describe geometry. Predictive sufficiency answers a different question about what is needed at a specified horizon and tolerance. Show both width–error curves and the selected point. A smaller width is compelling only with comparable error.

### A sensitivity check on our existing validation sweep

I reapplied the selection rule to the saved mean errors in `outputs/evaluation/unified/affine/2192847/dimensions.csv`. No new training or test scoring was involved.

| Additive NMSE tolerance | Lotka–Volterra context × width | Projectile context × width |
|---:|---:|---:|
| 0.001 | 1 × 2 | 3 × 4 |
| 0.005 | 1 × 2 | 3 × 4 |
| 0.010 (current) | 1 × 2 | 2 × 4 |
| 0.020 | 1 × 2 | 2 × 4 |

The two-frame projectile model scores 0.009658 against 0.004582 for three frames. The gap of about 0.005076 puts it just outside the tighter 0.005 margin. The chosen **width** is stable over this range. The **history length** depends on the tolerated loss of accuracy. The original test evaluation used the 0.01 rule. The following validation-only analysis asks whether a simple elbow reproduces that selection.

### An elbow rule without a tuned error tolerance

Use the largest vertical gap below the line joining the first and last points in **log NMSE**. This measures proportional gains, so a tenfold reduction matters equally at any error scale. A straight or upward-bending curve with no positive gap gives no decision.

1. For each context, take the best seed-averaged validation NMSE across widths. Add a zero-context forecast that always outputs the training mean embedding. Without this baseline, two frames would be the only interior point of the three-context sweep.
2. At the selected context, apply the same rule across widths 1–8.
3. Resample whole validation videos and training seeds jointly across the grid. Repeat both decisions in each draw.

| System | Zero frames | One frame | Two frames | Three frames | Context × width | Paired selections |
|---|---:|---:|---:|---:|---:|---:|
| Lotka–Volterra | 1.019069 | 0.002527 | 0.001948 | 0.001723 | 1 × 2 | 2,000 / 2,000 |
| Projectile motion | 0.895119 | 0.361065 | 0.009658 | 0.004582 | 2 × 4 | 2,000 / 2,000 |

The decision depends on scale and sweep endpoints. On raw NMSE the same full-sample choices hold, but the projectile width is four in only 1,495 of 2,000 paired draws. With the current grid an interior elbow cannot select three frames or width eight. Extend the grid if performance is still improving substantially there. This is a retrospective check on three training seeds. Fix the rule before the next benchmark.

After restoring the reference archive and re-scoring the reducers into a separate directory, run `uv run python scripts/check_elbows.py --input outputs/replayed-selection` to regenerate the [elbow plot](results/elbows.png) from the saved validation errors and frame caches.

## 2. Linear dynamics in learned coordinates

**DeepKoopman** [5] learns coordinates admitting linear evolution and also considers a state-dependent frequency model. **Moore et al.** [6] use time-delay embedding, a mutual-information criterion for delay selection and learned linear dynamics. Their public implementation is organized as DelayKoop. This is the closest challenge to the combination of temporal context and an affine predictive bottleneck. The original study addresses time series. Feeding it the JEPA sequence is an adaptation.

Run DelayKoop on the same frozen 16D embeddings. Give it a native delay-selection experiment and a second run with the chosen history and width fixed. Report both the sample lag and the total frames spanned. Selecting a delay is distinct from selecting a number of context frames. Compare the native operator first, then optionally attach the same PySR. Count an auxiliary frequency network as learned complexity. Its parameters cannot disappear from the comparison just because the final update is matrix-shaped.

Include a cheap control with PCA on concatenated JEPA histories, followed by least-squares affine dynamics. This tests how much the nonlinear reducer buys over a linear projection. For projectile motion, inspect the residual of the fitted second difference as well. A coordinate transformation can put an affine system into displacement form without identifying gravity or physical axes.

## 3. Sparse identification and joint coordinate learning

**Discrete SINDy** [7] directly fits a sparse map in a chosen library. **SINDy autoencoders** [8] learn coordinates and sparse continuous dynamics together. The original objective uses observation derivatives. **Deep delay autoencoders** [9] combine histories with sparse dynamics and include a Lotka–Volterra experiment using a scalar measurement. That experiment is relevant evidence about partial observability, with a different measurement process from our randomly rendered dots.

**SPEED-AE** [10] is a recent preprint on identifiable coordinates and ODE recovery. Its Lotka–Volterra experiment uses an invertible mixing function. The reported causal pretraining uses additional trajectories with interventions. The approach is worth studying for identifiability. Reproducing that particular protocol would grant extra data. An observation-only variant would need its own label.

| Candidate | Input and output for our experiment | Main decision |
|---|---|---|
| Discrete SINDy | Frozen selected coordinates → four-frame map | Fit increments, include constant and linear terms, and report polynomial and trigonometric libraries separately. Tune sparsity on validation. |
| SINDy autoencoder | Raw frames or frozen JEPA histories → coordinates and sparse ODE | Estimate derivatives only from observations within each training trajectory. Report differentiation and integration choices. A discrete version changes the method. |
| Deep delay autoencoder | Frozen histories → sparse latent ODE | Report whether the observation is scalar or vector. An explicit one-signal experiment should identify how that signal was chosen. |
| SPEED-AE | Extra-data experiment, or a separately documented observational variant | Score state alignment and ODE recovery only under the assumptions actually provided. |

A basic sine library with terms such as sin(q₀) cannot directly express sin(a q₀ + b q₁). Use a predeclared richer library as a sensitivity check if justified. Inserting the coefficients learned by PySR into the competing dictionary would leak the result. Compare one-step fits and multi-step coefficient refinements separately so the optimization objective does not masquerade as an advantage of the expression language.

## 4. Discovering explicit physical laws from moving objects

**Symbolic Pregression** [11] is the strongest direct projectile comparison. It learns coordinates that simplify motion, then searches for differential equations. Its gravity examples make it particularly relevant. **Luan et al.** [12] jointly learn a physical coordinate transform and sparse equations using numerical integration. Their source-input extension is unnecessary for the present unforced comparison unless separately motivated.

**Visual Physics** [13] uses a pretrained detector, object positions and symbolic regression, including projectile motion. **Pixel2Phys** [14] combines pretrained visual tools and multimodal reasoning agents. Both provide useful external references if their input assumptions and inference budgets are explicit. A fit that sees an entire test flight to infer its initial velocity solves an easier reconstruction problem. Fit global laws on training flights and infer test-specific quantities from the allowed prefix.

The [Lotka–Volterra renderer](../src/pixels_to_equations/data/lotka_volterra/rendering.py) randomly assigns dot locations each frame. Populations evolve, individual dot identities do not persist. Tracking a dot therefore measures rendering noise. For this system use a clearly labeled hand-engineered control that sums color-specific foreground mass and fits a discrete map. For the [projectile](../src/pixels_to_equations/data/projectile_motion/simulation.py), use a foreground centroid and two observed positions. These controls need no simulator labels but encode substantial knowledge of the renderer. Report them in their own rows.

## 5. Visual self-supervision and regularization

**V-JEPA** [15] is a reference for feature prediction on video. **LeJEPA** [16] introduces SIGReg, which encourages an isotropic Gaussian embedding distribution. Neither supplies a complete discovery pipeline. A useful test here replaces FEReg with SIGReg in the same architecture and retains the downstream reducer and symbolic search. Call this a regularizer ablation. A full V-JEPA comparison should separately report external pretraining, context and which frames each token sees.

Prioritize three controlled variants before a large pretrained backbone. Use the same CNN with SIGReg, a reconstruction-only autoencoder and a direct pixel-to-predictive-autoencoder model that bypasses JEPA. Match data, update count, history and tuning budgets. When an encoder changes, a validation score measured in its own latent space may reward collapse. Always include a common observation-space check.

## Benchmark protocol

### A. Compare complete methods in common units

1. **Fix information access.** Keep the same trajectory-family split and all four starts at frames 8–11. At a start t, the maximum permitted input is [t−8, t−4, t]. Report what each model uses, counting any hidden temporal receptive field. Fit normalizers on training data. No test-time fitting on future frames.
2. **Use two evaluation tracks.** In an automatic track record selected history, width and compute. In a matched-capacity track impose the same context and width on methods that support them. Any supplied dimension, physical variable, derivative, external pretraining or intervention gets its own flag.
3. **Score common observable forecasts.** Use future prey and predator counts for Lotka–Volterra and future horizontal position and height for projectile motion. One option is to fit the same ridge readout on each method’s frozen training states after selection, then apply it unchanged to autonomous forecasts. This is supervised evaluation only. Also score the readout on encoded future observations to separate representation error from propagation error. Report per-variable R², normalized RMSE, endpoint and horizon mean. A separately declared small nonlinear probe can reveal coordinate warping.
4. **Keep an entirely label-free evaluation available.** For example, predefine image statistics such as color mass and foreground centroid as targets computed from the observed pixels. Calibrate a common readout on training data only. Disclose the handcrafted visual priors. Raw pixel MSE on randomly relocated dots rewards background prediction. Engineered targets favor methods given those same statistics, so label these controls clearly.
5. **Use paired uncertainty.** Run at least three independent training seeds where practical. Pair by test family across methods, keep all four starts together and report variation over training seeds separately. The current bootstrap covers videos conditional on a fitted model. The current test split has appeared in earlier work. Lock the protocol and generate fresh independent families for a definitive comparison.
6. **Check generalization.** Re-render held-out population trajectories with new dot placements. Separately test new initial conditions with unchanged dynamics and report whether trajectories stay inside the training range. Preserve each task's information budget.

### B. Compare solvers in one coordinate system

Hold the reducer checkpoint, training windows and stride fixed. Compare persistence, the trained predictor, a least-squares affine fit, a 29-step affine refit, discrete SINDy and direct PySR. Give models the same validation access and report search time. Use the same train-only normalization, operator accounting and 116-frame horizon. Include failed or divergent forecasts. The existing reduced R² and JEPA NMSE are appropriate here because the targets are identical.

Count expression nodes and fitted constants using the same operation rules. Report the cost of the basis transformation and encoder separately. A sparse continuous-time right-hand side and its integrated four-frame map are different objects. Compare predictions at identical times and label the model class. Report physical law recovery only when a specified coordinate correspondence allows it. A compact latent recurrence alone establishes predictive structure.

## First experiments in order

| Order | Experiment | Decision it supports |
|---|---|---|
| 1 | Affine refit and discrete SINDy on both frozen reducers | Does symbolic search improve over a simpler solver with the same loss? |
| 2 | DySIB and DySIB + PySR on both videos | Do the selected states support equally compact and accurate equations? |
| 3 | PCA and DelayKoop on frozen embeddings, plus matched geometric dimension estimates | Does the learned reducer or context criterion add value? |
| 4 | NSV and NSV + PySR on both videos, and Symbolic Pregression on projectile | Does the whole pipeline compete with established visual methods? |
| 5 | SINDy autoencoder and the matched SIGReg swap | Does staged training help, and how much is specific to FEReg? |
| 6 | Smooth NSV, delay autoencoders and pretrained visual methods | Which mechanism explains any remaining improvement? |

## Evidence and limits

This focused review compares methods qualitatively. The search covered SciSpace, alphaXiv, arXiv, journals, conference proceedings and author repositories. It prioritized video observations, sparse or symbolic dynamics, predictive state selection and time-delay models. The linked publications report different sensors, latent constraints, horizons and test protocols. I found no directly comparable published score on both of these exact renderers. No external method has been trained or timed here. The repositories were checked for relevant materials. Compatibility with this project remains untested. The years below follow the linked publication or preprint, which can differ from an index record.

## References and implementations

- **[1] Chen et al. (2022).** [Automated discovery of fundamental variables hidden in experimental data](https://www.nature.com/articles/s43588-022-00281-6) · [Implementation](https://github.com/BoyuanChen/neural-state-variables) · [SciSpace](https://scispace.com/papers/discovering-state-variables-hidden-in-experimental-data-zlw8kod3mnom?utm_source=chatgpt&utm_medium=tool)
- **[2] Huang et al. (2026).** [Automated discovery of operable dynamics from videos](https://www.nature.com/articles/s44387-026-00134-x) · [Implementation](https://github.com/generalroboticslab/automated_discovery_of_continuous_dynamics_from_videos) · [SciSpace](https://scispace.com/papers/automated-discovery-of-operable-dynamics-from-videos-pw6g6ko74ico?utm_source=chatgpt&utm_medium=tool)
- **[3] Chavelli et al. (2023).** [Assessing the Effectiveness of Intrinsic Dimension Estimators for Uncovering the Phase Space Dimensionality of Dynamical Systems from State Observations – A Comparative Analysis](https://felix.chavelli.fr/research.html) · [Implementation](https://github.com/fchavelli/id-estimation) · [SciSpace](https://scispace.com/papers/assessing-the-effectiveness-of-intrinsic-dimension-1beu7z78qa?utm_source=chatgpt&utm_medium=tool)
- **[4] Martini et al. (2026).** [Information bottleneck for learning the phase space of dynamics from high-dimensional observations](https://arxiv.org/abs/2604.24662) · [Implementation](https://github.com/paarthgulati/DYSIB_Pendulum) · [SciSpace](https://scispace.com/papers/information-bottleneck-for-learning-the-phase-space-of-t5ir4u0mhtwu?utm_source=chatgpt&utm_medium=tool)
- **[5] Lusch et al. (2018).** [Deep learning for universal linear embeddings of nonlinear dynamics](https://www.nature.com/articles/s41467-018-07210-0) · [Implementation](https://github.com/BethanyL/DeepKoopman)
- **[6] Moore et al. (2025).** [Automated global analysis of experimental dynamics through low-dimensional linear embeddings](https://www.nature.com/articles/s44260-025-00062-y) · [Implementation](https://github.com/generalroboticslab/AutomatedGlobalAnalysis) · [SciSpace](https://scispace.com/papers/automated-global-analysis-of-experimental-dynamics-through-4wrsqvegeror?utm_source=chatgpt&utm_medium=tool)
- **[7] Brunton et al. (2016).** [Discovering governing equations from data by sparse identification of nonlinear dynamical systems](https://arxiv.org/pdf/1509.03580) · [Implementation](https://pysindy.readthedocs.io/en/latest/generated/pysindy.DiscreteSINDy.html)
- **[8] Champion et al. (2019).** [Data-driven discovery of coordinates and governing equations](https://arxiv.org/abs/1904.02107) · [Implementation](https://github.com/kpchamp/SindyAutoencoders)
- **[9] Bakarji et al. (2023).** [Discovering governing equations from partial measurements with deep delay autoencoders](https://arxiv.org/abs/2201.05136) · [Implementation](https://github.com/josephbakarji/deep-delay-autoencoder) · [SciSpace](https://scispace.com/papers/discovering-governing-equations-from-partial-measurements-2ehh46ajul?utm_source=chatgpt&utm_medium=tool)
- **[10] Trenta et al. (2026).** [Identifying ODEs from Unstructured Data with Causal Representation Learning](https://arxiv.org/html/2609.37083v1)
- **[11] Udrescu & Tegmark (2021).** [Symbolic pregression: Discovering physical laws from distorted video](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.103.043307) · [SciSpace](https://scispace.com/papers/symbolic-pregression-discovering-physical-laws-from-1r6sdqrjk7v7?utm_source=chatgpt&utm_medium=tool)
- **[12] Luan et al. (2022).** [Distilling Governing Laws and Source Input for Dynamical Systems from Videos](https://www.ijcai.org/proceedings/2022/541) · [SciSpace](https://scispace.com/papers/distilling-governing-laws-and-source-input-for-dynamical-3h8hhktr?utm_source=chatgpt&utm_medium=tool)
- **[13] Chari et al. (2019).** [Visual Physics: Discovering Physical Laws from Videos](https://arxiv.org/abs/1911.11893)
- **[14] Li et al. (2026).** [Pixel2Phys: Distilling Governing Laws from Visual Dynamics](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Pixel2Phys_Distilling_Governing_Laws_from_Visual_Dynamics_CVPR_2026_paper.pdf) · [Implementation](https://github.com/lrk612/Pixel2Phys)
- **[15] Bardes et al. (2024).** [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471) · [Implementation](https://github.com/facebookresearch/jepa)
- **[16] Balestriero & LeCun (2025).** [LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics](https://arxiv.org/abs/2511.08544) · [Implementation](https://github.com/galilai-group/lejepa)
