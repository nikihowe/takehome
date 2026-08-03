# §4 walkthrough — Mathematical Intuition from Ordinary Linear Regression

Notes on Schaeffer et al., *Double Descent Demystified* ([arXiv:2303.14151](https://arxiv.org/abs/2303.14151)),
pp. 4–9. Companion to [`notes_minnorm.md`](notes_minnorm.md) (the "is min-norm regularized?"
question) and to our experiments in `repro_who.py` / `repro_who_gd.py`.

Six beats, ~20 min. **Beat 3 is the crux** — if you get that algebra, the rest follows.

---

## Beat 0 — the reframe (1 min)

In linear regression you don't get to choose $P$ independently: the model has one weight
per covariate, so $P = D$ always. You cannot sweep $P$ with the data fixed.

So they sweep $N$ instead. Double descent is about the **ratio** $P/N$, so this is
equivalent. The interpolation threshold is at $N = D$.

That is why every plot we made has "Num. Training Samples" on the x-axis.

---

## Beat 1 — two estimators, two regimes (3 min)

$$\hat\beta_{under} = (X^TX)^{-1}X^TY \qquad\qquad \hat\beta_{over} = X^T(XX^T)^{-1}Y$$

The thing to notice is **which matrix gets inverted**:

| | shape | invertible when |
|---|---|---|
| $X^TX$ | $D \times D$ | $N \geq D$ |
| $XX^T$ | $N \times N$ | $N \leq D$ |

Each formula is valid in exactly one regime. They meet at $N = D$, where $X$ is square and
both reduce to $X^{-1}Y$.

The Lagrangian derivation on p. 5 just shows where the second one comes from — skim it,
it's mechanical. (Why *this* constrained problem and not some other: see
[`notes_minnorm.md`](notes_minnorm.md).)

---

## Beat 2 — the notation trick (2 min)

$$y_n = \vec x_n \cdot \vec\beta^* + e_n \qquad\Longleftrightarrow\qquad Y = X\beta^* + E$$

**This is not an assumption.** They are not claiming the data is linear-plus-noise.
$\beta^*$ is *defined* as the best possible linear parameters, and $E$ is *defined* as
whatever is left over. Every dataset can be written this way.

This matters enormously later: $E$ need not be random. It can be pure deterministic
structure that a linear model cannot express. Hold onto it — it is the paper's most
contrarian claim (and the basis of their reinterpretation of ref. [7] in §7).

---

## Beat 3 — the derivation (5 min) ⭐

### Underparameterized

Substitute $Y = X\beta^* + E$:

$$\hat y_{under} = \vec x_{test}\cdot(X^TX)^{-1}X^T(X\beta^* + E)
= \underbrace{\vec x_{test}\cdot\beta^*}_{y^*_{test}} + \vec x_{test}\cdot(X^TX)^{-1}X^TE$$

The $\beta^*$ term **cancels exactly**, since $(X^TX)^{-1}X^TX = I$. So

$$\hat y_{under} - y^*_{test} = \vec x_{test}\cdot(X^TX)^{-1}X^TE$$

No bias at all. All the error comes from $E$.

### The SVD step

With $X = U\Sigma V^T$:

$$(X^TX)^{-1}X^T = (V\Sigma^2V^T)^{-1}V\Sigma U^T = V\Sigma^{-2}V^TV\Sigma U^T = V\Sigma^{-1}U^T$$

which is just $X^{+}$, the pseudoinverse. Expanding as a sum over singular modes:

$$\boxed{\;\hat y_{under} - y^*_{test} \;=\; \sum_{r=1}^{R}\frac{1}{\sigma_r}(\vec x_{test}\cdot\vec v_r)(\vec u_r \cdot E)\;}$$

### Overparameterized

Same substitution, but now $X^T(XX^T)^{-1}X \neq I_D$ — it is the orthogonal projector
onto the row space, of rank $N < D$. So the $\beta^*$ term does **not** cancel:

$$\hat y_{over} - y^*_{test} \;=\; \underbrace{\vec x_{test}\cdot\left(X^T(XX^T)^{-1}X - I_D\right)\beta^*}_{\textbf{bias}} \;+\; \underbrace{\sum_{r=1}^{R}\frac{1}{\sigma_r}(\vec x_{test}\cdot\vec v_r)(\vec u_r \cdot E)}_{\textbf{same term as before}}$$

> ⚠️ **Wart in the paper.** On pp. 6–7 they write the second term as
> $\vec x_{test}\cdot(X^TX)^{-1}X^TE$ *in the overparameterized regime*, where $X^TX$ is
> singular and that inverse does not exist. They mean $X^{+}$. Both $(X^TX)^{-1}X^T$ and
> $X^T(XX^T)^{-1}$ equal $X^{+}$ in their respective regimes — which is exactly why the
> same sum shows up on both sides. Harmless, but it will confuse you if you try to verify
> it literally.

---

## Beat 4 — read the two terms (3 min)

| term | what it is | bounded? |
|---|---|---|
| **bias** | $-\,\vec x_{test}\cdot\Pi_{\text{null}}\beta^*$ — the part of $\beta^*$ lying in directions the data never saw | **yes**, $\leq \|\beta^*\|$ |
| **variance** | $\sum_r \frac{1}{\sigma_r}(\vec x_{test}\cdot\vec v_r)(\vec u_r\cdot E)$ | **no** — $\sigma_r$ can approach $0$ |

Two things people get backwards:

1. **The bias term is *not* what causes double descent.** It is the *extra* term that
   overparameterization introduces, so it looks like the culprit — but it is bounded and
   it shrinks as $N$ grows. The paper says so explicitly on p. 7 and it is easy to skim past.

2. **The variance term appears in *both* regimes, identically.** That is why the spike is
   approached from both sides: the same quantity blows up whether you come from $N < D$
   or $N > D$.

---

## Beat 5 — the three factors (4 min)

$$\sum_{r=1}^{R}\underbrace{\frac{1}{\sigma_r}}_{\textbf{1}}\;\underbrace{(\vec x_{test}\cdot\vec v_r)}_{\textbf{2}}\;\underbrace{(\vec u_r \cdot E)}_{\textbf{3}} \tag{Eqn. 1}$$

| # | factor | in words |
|---|---|---|
| 1 | $1/\sigma_r$ | the training features barely vary in direction $r$ |
| 2 | $\vec x_{test}\cdot\vec v_r$ | but the test point **does** vary in that direction |
| 3 | $\vec u_r \cdot E$ | and the model class has residual error in that mode |

**The mechanism in one sentence:** the model is forced to extrapolate hard along a
direction it barely observed, using a coefficient it fit to error.

Because this is a **product**, all three must be large *simultaneously* — and killing any
one kills the effect. That is exactly §6's three ablations, and it is why they constitute
a genuine causal test rather than three unrelated patches.

Factor 3 is the payload: $E$ is residual *from the model class's perspective*, so
**no noise is required**. A noiseless deterministic nonlinearity produces double descent
perfectly well.

---

## Beat 6 — why it happens at the threshold (2 min)

Only factor 1 depends on $N$, and $\sigma_{\min}$ bottoms out at $N = D$.

Their argument (p. 9, Fig. 4): each new datum is unlikely to be orthogonal to the previous
ones, so it mostly adds variance along *already-seen* directions while contributing only a
little to a new one. Approaching $N = D$, for $\sigma_{\min}$ **not** to be small you would
need the $N$-th point to (a) lie in a direction none of the previous $N-1$ touched, and
(b) be large along it. Unlikely. Past the threshold, additional data fills in every
direction and $\sigma_{\min}$ recovers.

Formally this is the Marchenko–Pastur distribution; they deliberately skip it.

**We have already measured this.** The right-hand panel of our reproduction is exactly this
claim, and it is the cleanest result we have: the $\sigma_{\min}$ dip landed at $N = D$ for
$D = 4, 8, 12, 17$ — all four.

---

## The 20-second version

$$\text{prediction error} \;=\; \underbrace{\text{bias}}_{\text{bounded, null space}} \;+\; \underbrace{\sum_r \frac{1}{\sigma_r}(\vec x_{test}\cdot\vec v_r)(\vec u_r\cdot E)}_{\text{unbounded, row space}}$$

The sum is a **product of three factors**; it explodes when all three are large;
$1/\sigma_r$ peaks at $N = D$; the other two are properties of the data, not of $N$.

---

## Two honest gaps

**"Variance" is a misnomer.** Footnote 3 admits it: they do not center $X$, so $X^TX$ is
the second moment matrix, not a covariance matrix. And the term is not a variance in the
bias–variance-decomposition sense either — it is just the $E$-dependent part of a single
fit's error. Ref. [1] (Adlam & Pennington, *Understanding double descent requires a
fine-grained bias-variance decomposition*) exists precisely because the honest
decomposition is finer than this.

**Nothing here is an expectation.** Every equation holds for one fixed draw of $X$ and one
fixed $\vec x_{test}$. The word "probabilistically" in beat 6 is where randomness actually
enters, and it is the one step they do not do rigorously.

---

## Connections to our own results

- Beat 6 ↔ the $\sigma_{\min}$ dip tracking $D$ across $D = 4, 8, 12, 17$.
- Beat 5, factor 1 ↔ the GD budget sweep: every solver that damps small $\sigma$
  (finite-step GD, ridge) removes the spike; only $f(\sigma)\equiv 1$ (min-norm) spikes.
  See [`notes_minnorm.md`](notes_minnorm.md) §5.
- Beat 4 ↔ why min-norm's "regularization" (zeroing the null space) cannot fix the spike:
  it acts on the **bias** term, while the spike lives in the **variance** term.

---

## Next

Decompose Eqn. 1 numerically on WHO at $N = 16, 17, 18$, mode by mode: print $1/\sigma_r$,
$(\vec x_{test}\cdot\vec v_r)$ and $(\vec u_r\cdot E)$ for each $r$ and watch the first
blow up while the other two stay flat. Turns beat 5 from an assertion into a verified
result, and makes a strong figure.
