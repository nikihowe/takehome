# Checklist

Ordered by payoff. Rationale for each is in `REPORT.md`.

## Theory curve — only matters once you plot it

`theory()` is currently defined but never called, so no existing figure is affected.

- [ ] **Fix the overparameterized branch of `theory()`** (`sweep_data.py:77`).
      Replace `r*(1 - 1/g) + se/(g - 1)` with `r*(1 - n/d) + se*n/(d - n - 1)`.
      The current form is the n,d→∞ limit (= Krogh & Hertz eq 23); it runs 21% low at
      the peak. The `-1` comes from the inverse-Wishart expectation and only matters
      when `d - n` is small, which is exactly at the peak.
- [ ] **Then actually plot it** over the empirical sweep. "Analytic prediction on top of
      measurements" is a strong 20 seconds and the reason the fix is worth doing.
- [ ] **Confirm the `n = d - 1` divergence**, not `n = d`. Sample n around d-3 .. d+3
      and check which point is worst. Cheap, and it's a good detail to be asked about.

## Strengthen the deliverable-4 claim

- [ ] **Verify λ\* is independent of n.** Sweep n at fixed d, plot `LAMS[argmin(risk)]`.
      Theory says λ\* = d·σ_eff²/‖w*‖² with σ_eff² = σ² + tail(d). Overlay the predicted
      constant. ~5 lines. Highest payoff item on this list.
- [ ] **Cite Nakkiran et al. Thm 1 / Thm 3** on the monotonicity slide — your setup is
      literally their hypothesis (isotropic Gaussian x, arbitrary w*, homoscedastic noise).
- [ ] **Add the counterexample as a caveat.** Their Thm 4: d=2, non-Gaussian x, one clean
      + one noisy coordinate, heteroscedastic noise → optimal ridge at n=2 is worse than
      n=1 (8.179 vs 8.157). One sentence; shows you know the boundary of your own claim.
- [ ] **Add the 1992 result.** Krogh & Hertz eq (24): optimal weight decay = σ². Same
      answer as Nakkiran's λ\* = dσ²/‖β*‖² under their normalization. "This was solved
      in 1992 and rediscovered in 2021" is a memorable 30 seconds and costs you nothing.
- [ ] **Nested datasets in `experiment_b`** (`regularization.py:96`). Draw once at n_max,
      use `X[:n]`. Makes "more data helps" a per-sample-path statement and is faster.

## Mechanism experiments (the part that earns the interview)

- [ ] **Three-factor ablation** — kill the spike three ways, each ~20 lines:
      - [ ] zero out the smallest singular values before solving
      - [ ] project test points onto the top-k right singular vectors
      - [ ] set σ = 0 *and* remove misspecification (no tail) → no spike
- [ ] **Truncated SVD / PCR as a third regularizer**, f(s) = 1{s > τ}. Shows the fix is
      the spectral filter, not ridge specifically. Slots into `spectral_solve` as-is.
- [ ] **Show GD ≡ min-norm once, explicitly.** You rely on this everywhere; demonstrate
      `gd_solve` vs `minnorm_solve` agreeing on one problem, then use closed forms freely.
- [ ] **Bias/variance split of the peak.** Confirm bias is monotone in d and the spike is
      pure variance. They will ask.

## Presentation

- [ ] Cut `double_descent_isotropic.png` and `double_descent_logx.png` to backup slides.
- [ ] **Tools-and-sources slide** — required by the brief (LLM use + papers).
- [ ] Rehearse the SVD/Marchenko–Pastur explanation without notes.
- [ ] Prepare answers to the five likely questions listed at the end of `REPORT.md`.
- [ ] Time it. Four scripts is more than 10 minutes of material.
