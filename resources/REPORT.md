# What to put in the presentation

Read alongside `resources/README.md`. Three things below are flagged **ASAP** — one is a
bug, one is a claim you can strengthen a lot, one is a rule from the brief.

---

## ASAP 1 — the `theory()` formula in `sweep_data.py` is the asymptotic one, and it is visibly wrong near the peak

Your overparameterized branch is

```python
return SIGMA**2 + tail + r * (1 - 1 / g) + se / (g - 1)      # g = d/n
```

That is the n,d→∞ limit. The **exact finite-n expectation** for isotropic Gaussian X is

```python
return SIGMA**2 + tail + r * (1 - n / d) + se * n / (d - n - 1)
```

Measured (4000 seeds, d=100, σ=0.5, ‖w‖=1, excess risk only):

| n | empirical | your asymptotic | exact finite-n |
|---|---|---|---|
| 90 | 2.591 | 2.350 | 2.600 |
| 95 | 6.103 | 4.800 | 5.988 |
| 105 | 6.154 | 6.250 | 6.250 |
| 110 | 2.783 | 2.778 | 2.778 |

The asymptotic version is **21% low exactly at the peak** — the one place the plot is about.
Your underparameterized branch `se*d/(n-d-1)` is already the exact one, so this is a
one-line fix and it makes theory sit on top of the data everywhere.

Bonus: `d-n-1` in the denominator says the risk blows up at `n = d-1`, not `n = d`. That
asymmetry is real and shows up in your sweeps. Being able to point at it is a good sign
you did the finite-sample work rather than quoting a limit.

## ASAP 2 — your deliverable 4 is a published theorem; say so and claim the stronger result

Nakkiran, Venkat, Kakade & Ma, *Optimal Regularization Can Mitigate Double Descent*
(ICLR 2021). For well-specified linear regression with x ~ N(0, I_d) and homoscedastic
noise, optimally-tuned ridge is monotone in **n** (Thm 1) *and* in **d** (Thm 3). Your
setup — isotropic Gaussian X, arbitrary w*, Gaussian noise — is exactly the hypothesis.
So you are not just showing "the peak went away empirically"; you have a guarantee.

Two details worth a slide each:

- **λ\* = dσ²/‖w*‖²** — independent of n. That is a genuinely surprising fact and it is
  checkable in your code in about five lines: sweep n, plot argmin over `LAMS`, see a
  flat line. If it holds in your runs, that's your best single "I understood the
  mechanism" moment. Note your effective noise is `σ² + tail`, so use that as σ².
- **It is not universal.** Their Thm 4 gives a d=2 counterexample — non-Gaussian x, one
  clean coordinate and one noisy one, heteroscedastic noise — where optimal ridge with
  n=2 is *worse* than n=1 (8.179 vs 8.157). The theorem needs isotropy, not just tuning.
  Knowing the boundary of your own claim is the thing that reads as senior.

## ASAP 3 — the brief requires you to disclose LLM use, and warns you on communication

Two sentences from the brief, easy to skim past:

> "we ask that you make note of what and how you used them"

> "we want to understand your experiences and thought processes without mediation through
> an AI system, and we also want to evaluate your non-AI-assisted communication skills"

So: put a short "tools and sources" slide at the end (LLM use + the papers below), and
make sure you can derive the spectral-filter argument at a whiteboard without notes. The
risk here is not using AI, it's being unable to answer "why does the smallest singular
value get small?" live.

---

## The 10 minutes I'd give

You have four assets already: `diagnostics.py`, `sweep_params.py`, `sweep_data.py`,
`regularization.py`. That's more than 10 minutes of material, so cut rather than add.

**1. The peak (1.5 min).** `double_descent.png`. Fix n, sweep d, GD from zero. Note the
one-line fact that makes the whole thing tractable: GD from zero stays in row(X), so it
converges to the min-norm solution — `pinv` and 20k GD steps agree. Show that agreement
once; it buys you the right to use closed forms for every other plot.

**2. The mechanism (3 min).** This is the part that gets you hired. One equation:

  ŵ = Σ_i (1/s_i)(u_iᵀy) v_i

At d ≈ n the design becomes square-ish and the smallest singular value s_min → 0
(Marchenko–Pastur edge). Noise in that direction gets multiplied by 1/s_min. So the peak
is not "too many parameters", it is **one ill-conditioned direction amplifying noise**.
Three things must co-occur (ICLR blogpost, Schaeffer et al., the PDF already in your dir):
small nonzero s_i, test features with mass on those v_i, and nonzero residual on train.
Ablate any one and the spike dies — cheap experiments, very convincing.

**3. Both axes (2 min).** `sweep_data.png`. The brief only asks for the model-size axis;
you also did sample-size, where *more data hurts*. That's the more counterintuitive plot
and it's the one that motivates deliverable 4. Cite Nakkiran 2019 (`more_data_can_hurt`).

**4. The fix (3 min).** `regularization.png`. Ridge and early stopping are the *same*
spectral filter:

  ridge: s²/n / (s²/n + λ)   early stop: 1 − (1 − η s²/n)^t

with λ ≈ 1/(ηt). Both damp exactly the small-s directions that cause the peak. Then the
guarantee: with tuned λ the curve is monotone in n, and that's Nakkiran et al. Thm 1, not
just your plot. Show the CV curve too — the honest version has no oracle.

**5. Caveats (30 s).** Two, fast: the counterexample above, and Kobak et al. — on real
data the optimal λ can be zero or negative because the low-variance directions already
supply implicit ridge. "Tune λ" is not unconditional advice.

---

## Things you could add cheaply, in order of payoff

1. **λ\* is flat in n.** Five lines, directly tests the theory. Highest payoff.
2. **The three-factor ablation.** Zero out small singular values / project test points
   onto top modes / set σ=0. Each kills the spike. Very visual, ~20 lines.
3. **Truncated SVD (PCR) as a third regularizer.** Same filter family, f(s) = 1{s > τ}.
   Shows the fix is about the filter, not about ridge specifically.
4. **Nested datasets in `experiment_b`.** Right now `p.sample(n, seed=5000+si)` draws a
   fresh dataset per n, so consecutive points aren't coupled. Growing one dataset
   (`X[:n]` from a big draw) makes "more data helps" a per-sample-path statement, not
   just a statement about two different medians. Cheaper *and* stronger.
5. **Ridgeless with d ≫ n.** You go to d=20000 in `sweep_data.py`; the benign-overfitting
   framing (Bartlett et al.) explains why the far-right of that curve is flat and good —
   it depends on the decaying spectrum you chose. Worth one sentence, since a decaying
   `w*` is a modelling choice you should be ready to defend.

## What I'd cut

- The isotropic-vs-decay comparison (`double_descent_isotropic.png`) unless asked. It's a
  robustness check, not a result. Keep it in the backup slides.
- `double_descent_logx.png` — pick one x-scale and commit.
- Anything about deep networks. You have 10 minutes and the brief is about linear
  regression. One sentence at the end citing Nakkiran's *Deep Double Descent* is enough.

## Questions they will probably ask

- *Why does the smallest singular value get small near d = n?* → Marchenko–Pastur: the
  spectrum edge of an n×d Gaussian matrix touches zero when d/n → 1. Have this cold.
- *Is the peak bias or variance?* → Variance, driven by 1/s_min. Bias is monotone
  decreasing in d throughout. Your decomposition can show this.
- *Does GD ever avoid the peak on its own?* → Yes, partially — finite training time is
  itself a filter (Advani & Saxe). GD "at convergence" is the worst case; GD stopped
  early is already regularized. This connects deliverables 1 and 4 nicely.
- *Would you see this without label noise?* → Not in the well-specified noiseless case.
  But model misspecification acts as noise — which is exactly what your `tail(d)` trick
  in `sweep_data.py` exploits. That trick is a good thing to be asked about.
- *Isn't this just an artifact of plotting against parameter count?* → Curth et al.
  (NeurIPS 2023 oral) argue exactly that for classical ML. Concede it partly: plot against
  effective degrees of freedom `tr(X(XᵀX+λI)⁻¹Xᵀ)` and the curve unfolds. Having a
  response here is a differentiator; most candidates won't know the paper.

## Citations slide

Belkin et al. 2019 (PNAS) · Hastie, Montanari, Rosset & Tibshirani 2022 (AoS) ·
Nakkiran 2019 (sample-wise DD) · Nakkiran, Venkat, Kakade & Ma 2021 (ICLR) ·
Bartlett, Long, Lugosi & Tsigler 2020 (PNAS) · Advani & Saxe 2020 (Neural Networks) ·
Schaeffer et al. 2023 / ICLR 2024 blogpost · Curth, Jeffares & van der Schaar 2023 ·
Kobak, Lomond & Sanchez 2020 (JMLR) · Loog et al. 2020 (PNAS letter, prehistory).
