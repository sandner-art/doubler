# Statistics of real originals

Measured on Kaggle (Tesla T4) with doubler 0.2.0.dev3 and `notebooks/doubler_kaggle.ipynb`
(4 prompts x 4 steps at 256 px), 2026-12-04. Each file holds numbers only: per-block activation
RMS and max |x|, output scales and VAE latent moments of the original named in its `source`
field, with its licence. No weights, no activations.

`tests/test_real_stats.py` makes L1 doubles of the configs-only fixtures of the same models
against them. The files are named after those fixtures; the notebook names them after the
GRADIENT catalog id or the repo. Replace them by running the notebook again.
