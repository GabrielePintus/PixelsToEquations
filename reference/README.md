# Numerical reference and checkpoint archive

## Compact replay

From the repository root, run `uv run python scripts/verify_reference.py`. The inputs are from the affine sweep recorded in [reference.yaml](../configs/experiments/reference.yaml).

- The two NPZ files hold the observed reduced trajectories, trajectory family IDs, and residual affine weights and biases. Each trajectory contains the initial observation and 29 targets. Loading uses NumPy with pickles disabled.
- [selected.json](selected.json) stores the full-precision symbolic updates and changes of coordinates. [selection.csv](selection.csv) and [dimensions.csv](dimensions.csv) give the validation decisions.
- [curves.csv](curves.csv), [scores.csv](scores.csv) and [paired.csv](paired.csv) contain the reported test results. The compact replay checks R², transformation equivalence and paired differences. Recomputing embedding NMSE also requires decoder weights and embeddings.
- [sha256.json](sha256.json) records checksums of the compact inputs. Use only trusted experiment files, since the research scripts parse symbolic expressions and load model checkpoints.

## Extended replay

The optional release assets are named `pixels-to-equations-reference.zip` and `pixels-to-equations-reference.zip.sha256`. They are distributed separately from the Git source. Place both in the root of a fresh checkout. Verify the archive before extraction. Do not mix it with an existing experiment directory.

```bash
sha256sum -c pixels-to-equations-reference.zip.sha256
unzip -n pixels-to-equations-reference.zip
uv sync --locked
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
experiment=configs/experiments/reference.yaml
uv run python scripts/evaluate_sweep.py --sweep affine --experiment "$experiment" \
    --output outputs/replayed-selection
uv run python scripts/discover.py --experiment "$experiment" --stage evaluate
uv run python scripts/discover.py --experiment "$experiment" --stage test
uv run python scripts/poster_figures.py 2192847
```

The archive contains both JEPA models, dense BF16 caches, best and final weights for all 144 reducers, six PySR search frontiers, configurations and evaluation tables. It excludes training logs, optimizer state and raw videos. The weights support inference and analysis. To resume training, use an original full training checkpoint.

Portable checkpoint files have their own hashes. The original selection hashes remain in `symbolic/test/source-hashes.json`. The search cache requires an exact fingerprint of its numerical inputs. On a machine with different floating-point kernels, a mismatch stops cached validation. The compact replay remains available independently.

## Notebooks and poster

For the four [notebooks](../notebooks/) also generate both video datasets using the [two generation commands](../docs/workflow.md#1-generate-data-and-train-the-jepas). Use the repository's Python 3.12 kernel. Notebook cells load the reference models and replay the recorded searches locally.

The poster command produces PDFs and 300 dpi PNGs under `outputs/evaluation/unified/affine/2192847/poster/`. See the [caption guide](../docs/protocol.md#figure-captions).

## Maintainers

From the full original experiment directory, `uv run python scripts/package_reference.py` builds the ZIP and its checksum in `dist/`. Use `--compact PATH` to generate a separate, new compact reference for comparison. The packaging script checks the reference scores and strips training-only state and machine-specific paths.
