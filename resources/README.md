# Resources — double descent takehome

`papers/` holds PDFs. Ratings are for *this* takehome, not the papers' general merit.

## Tier 1 — read these, cite these

| File | What it gives you |
|---|---|
| `hastie2019_ridgeless_least_squares.pdf` | The exact risk curve for min-norm least squares. This is the theory behind your `theory()` in `sweep_data.py`. Cite for the asymptotic formula and the γ→1 divergence. |
| `nakkiran2020_optimal_regularization_mitigates_dd.pdf` | **Your deliverable 4 is this paper's theorem.** Optimally-tuned ridge is provably monotone in n *and* in d for isotropic Gaussian x. Also contains the counterexample showing it fails outside isotropy. |
| `nakkiran2019_more_data_can_hurt.pdf` | Sample-wise double descent in exactly your setting (fix d, sweep n, GD from zero). 4 pages. This is your `sweep_data.py`. |
| `belkin2018_reconciling_bias_variance.pdf` | The origin of the name and the figure in your brief. One-line cite. |
| `krogh_hertz1992_linear_perceptron_with_noise.pdf` | **The whole takehome, from 1992.** Eq (23) is your `theory()`; eq (24) shows optimal weight decay λ = σ² kills the peak. Also notes the relaxation-time divergence at α=1 (your GD slowdown). Statistical-physics notation: α = n/d, F = generalization error, |u|=√N. |

## Tier 2 — good for explaining *why*

| File | What it gives you |
|---|---|
| `advani_saxe2017_highdim_dynamics.pdf` | GD dynamics view: the "frozen subspace", why early stopping works, epoch-wise behaviour. Closest to the brief's "train with gradient descent from zero init". |
| `bartlett2019_benign_overfitting.pdf` | Why the second descent happens at all — effective ranks of the covariance. Explains why a *decaying* spectrum (your `decay=1.0`) is the benign case. |
| `belkin2019_two_models_weak_features.pdf` | Simplest closed-form model of the peak. Good source for a one-slide derivation. |
| `curth2023_u_turn_on_double_descent.pdf` | NeurIPS oral arguing double descent in classical ML is an x-axis artifact. Strong "what would a skeptic say" slide. |

## Tier 3 — useful caveats and extras

| File | What it gives you |
|---|---|
| `kobak2020_optimal_ridge_penalty_can_be_negative.pdf` | Optimal ridge λ can be zero or **negative** on real data. Caveat on "just tune λ". |
| `regularization_wise_double_descent.pdf` | Risk can be non-monotone *in λ itself*. Bites if you tune λ on a coarse grid. |
| `patil_tibshirani_cv_early_stopped_gd.pdf` | When CV for early stopping works and when it fails. Relevant since you use 5-fold CV. |
| `viering2019_making_learners_monotone.pdf` | Model-agnostic wrapper that makes *any* learner monotone in n, with a proof. A second, orthogonal answer to deliverable 4. |
| `patil_du_subsampling_ridge_equivalence.pdf` | Subsampling ≡ ridge. Cute: throwing data away is a regularizer. |
| `mei_montanari_random_features_dd.pdf` | Random features asymptotics. Only if asked "does this go beyond linear?" |
| `nakkiran2019_deep_double_descent.pdf` | The deep-learning version. Cite to answer "so what?". |
| `early_stopping_least_squares_regularization.pdf` | Formalises early-stopping ≈ ridge with λ ≈ 1/t. Backs the equivalence in your `solvers.py` docstring. |
| `loog2020_brief_prehistory_of_double_descent.pdf` | 1-page PNAS letter: the peak was known in the 1990s. Nice opening slide. |
| `dar2021_farewell_bias_variance_overview.pdf` | Survey. Use as a map, not a read. |
| `zhao2019_highdim_regression_implicit_regularization.pdf`, `optimal_weighted_l2_overparam_regression.pdf` | Skimmed; not needed. |

## Online-only

- ICLR 2024 blogpost, *Double Descent Demystified* — https://iclr-blogposts.github.io/2024/blog/double-descent-demystified/
  Best single explainer of the SVD mechanism. Matches your `spectral_solve`.
  Code: https://github.com/RylanSchaeffer/Stanford-AI-Alignment-Double-Descent-Tutorial
  (The paper version is already in your dir as `2303.14151v1.pdf`.)
- MLU-Explain, *Double Descent* — https://mlu-explain.github.io/double-descent/ — visual, good for a slide.
- Code for the U-turn paper — https://github.com/alanjeffares/not-double-descent
- Monotone learning (COLT 2022), every learner can be monotonised — https://arxiv.org/abs/2202.05246
