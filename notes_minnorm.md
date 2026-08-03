# Is the overparameterized fit "regularized"?

Notes on Schaeffer et al., *Double Descent Demystified* ([arXiv:2303.14151](https://arxiv.org/abs/2303.14151)),
Fig. 2 caption and §4. Written against our own WHO Life Expectancy experiments
(`repro_who.py`, `repro_who_gd.py`).

---

## The confusion

Two places in the paper look contradictory:

- **Fig. 2 caption** (polynomial regression, overparameterized regime): "the model is
  also *regularized* towards a small-norm solution, making variance small."
- **§4 and everywhere else**: this is *ordinary* linear regression, and §6 shows that
  *adding* regularization (ridge / singular-value cutoff) **destroys** double descent.

If double descent needs the absence of regularization, why is the overparameterized fit
described as regularized?

**Short answer.** No penalty is ever added. "Regularized" in that caption means
*implicit bias* — which interpolant the fitting procedure happens to return. The paper
switches senses of the word without flagging it.

The sharper answer is that min-norm is regularized in one set of directions and
completely unregularized in another, and the spike lives entirely in the second set.

---

## 1. Min-norm is a tie-break, not a penalty

When $N < P$ the training objective $\|X\beta - Y\|^2$ has infinitely many exact zeros:
an affine subspace of dimension $P - N$. Every point in it has training loss **exactly 0**.
So `argmin` returns a *set*, not a point — "ordinary least squares" does not name a
solution here. You must pick one. There is no "unregularized" option to compare against;
the choice is between tie-breaking rules.

The paper picks

$$\hat\beta_{over} \;=\; \arg\min_\beta \|\beta\|_2^2 \quad\text{s.t.}\quad X\beta = Y
\;=\; X^T(XX^T)^{-1}Y$$

Contrast with ridge:

$$\min_\beta \|X\beta - Y\|^2 + \lambda\|\beta\|^2$$

| | constraint on training fit | trades fit against norm? |
|---|---|---|
| min-norm | hard: $X\beta = Y$ exactly | **no** — norm only orders points already tied at loss 0 |
| ridge, $\lambda>0$ | none; solution does **not** interpolate | **yes** |

Lexicographic, not a weighted sum. And min-norm is the *endpoint* of the ridge path,
not a point on its interior:

$$\beta_\lambda = X^T(XX^T + \lambda I)^{-1}Y \;\xrightarrow[\lambda\to 0^+]{}\; X^+Y$$

Calling it regularized is calling $\lambda = 0$ a nonzero penalty.

Two reasons this specific tie-break is the right one to study:

1. **It's what the algorithm does.** GD from $w(0)=0$ keeps $w(t) \in \text{span}(X^T)$
   forever, so it converges to the interpolant in the row space, $X^+Y$ (their App. A).
   Descriptive, not an extra assumption. *(Caveat: only in the limit — see §5.)*
2. **Their own ablation depends on it.** Ablation 1 ("remove small singular values") is
   essentially ridge, and it *kills* double descent. Min-norm *exhibits* it. If min-norm
   were regularized in the meaningful sense, that ablation would compare regularized
   against regularized and show nothing.

---

## 2. The split that actually resolves it: row space vs null space

Decompose $\mathbb{R}^P$ into $\text{rowspace}(X)$ (dim $N$) and $\text{null}(X)$ (dim $P-N$).
Write any of our estimators in the SVD basis $X = U\Sigma V^T$:

$$\hat\beta \;=\; V \,\operatorname{diag}\!\left(\frac{f(\sigma_r)}{\sigma_r}\right) U^T Y$$

**Null space** ($\sigma = 0$) — the data says nothing. Min-norm sets these coefficients
to **zero**. This *is* a real choice, and it is the only thing the word "regularized" can
be pointing at.

**Row space** ($\sigma_r > 0$) — min-norm uses $f(\sigma_r) = 1$. **No damping at all.**
Every mode gets its full $1/\sigma_r$ weight, including the mode with $\sigma_r = 0.053$
that we measured at the WHO interpolation threshold.

> Min-norm regularizes where there is no data, and applies **zero** regularization where
> there is data. The interpolation spike lives entirely in the second place.

---

## 3. Mapping this onto their equations

This split is exactly the two terms on p. 7:

$$\hat y_{over} - y^*_{test} \;=\; \underbrace{\vec x_{test}\cdot\left(X^T(XX^T)^{-1}X - I_D\right)\beta^*}_{\textbf{bias — null space}} \;+\; \underbrace{\sum_{r=1}^{R}\frac{1}{\sigma_r}(\vec x_{test}\cdot\vec v_r)(\vec u_r\cdot E)}_{\textbf{variance — row space}}$$

$X^T(XX^T)^{-1}X$ is the orthogonal projector onto the row space, so
$\left(X^T(XX^T)^{-1}X - I_D\right)\beta^*$ is (minus) the null-space component of $\beta^*$
— the part min-norm threw away. **The bias term *is* the min-norm choice, written out.**
Note it is *bounded*: it cannot exceed $\|\beta^*\|$.

The variance term is the row space, carries the $1/\sigma_r$, and is **unbounded**.
That is the spike. Min-norm contributes nothing to controlling it.

**So the resolution is:** double descent needs no regularization, and the min-norm
"regularization" is confined to the term that does not produce the spike.

The underparameterized error has only the second term — same $\sum_r \frac{1}{\sigma_r}(\cdot)(\cdot)$
— which is why the spike is approached from *both* sides.

### The three factors (Eqn. 1)

Test error blows up only when all three are simultaneously large:

| # | factor | meaning |
|---|---|---|
| 1 | $1/\sigma_r$ | training features have small-but-nonzero variance in some direction |
| 2 | $\vec x_{test}\cdot\vec v_r$ | the test point varies along that same weakly-observed direction |
| 3 | $\vec u_r \cdot E$ | the best model *in the class* has residual error projecting onto that mode |

It's a **product**, so killing any one factor kills the effect — that's §6's three ablations.

Factor 3 is why the paper insists **noise is not required**: $E$ is residual *from the
perspective of the model class*, and can be fully deterministic structure a linear model
cannot express.

---

## 4. Why the polynomial picture still looks smooth

The Fig. 2 caption's "wiggle less" is doing real work — just for the **right-hand
descent**, not for the spike.

With $\phi_i$ the $i$-th Legendre polynomial, orthogonality on $[-1,1]$ gives
$\int_{-1}^{1} P_iP_j = \frac{2}{2i+1}\delta_{ij}$, so

$$\|f\|^2_{L^2} \;=\; \sum_i \frac{2}{2i+1}\,\beta_i^2$$

Minimizing $\|\beta\|_2^2 = \sum_i \beta_i^2$ therefore penalizes **high-order**
coefficients *more* than the function-space norm does, since $\frac{2}{2i+1}$ shrinks
with $i$. High-order Legendre polynomials are the oscillatory ones. So min-norm really
does bias toward smooth interpolants, and that is why the far-right panels of Fig. 2
look tame instead of wild.

This is a genuine inductive bias and it is why a second descent exists at all: pick a
*different* interpolant (e.g. a random point in the null space) and test error would stay
bad as $P$ grows. It is simply not a penalty, and not what kills the spike.

---

## 5. Where our own plots come in

All three solvers are the same formula with a different **spectral filter** $f$:

| solver | $f(\sigma)$ | small-$\sigma$ behavior |
|---|---|---|
| min-norm (`pinv`) | $1$ | **no damping** |
| ridge($\lambda$) | $\dfrac{\sigma^2}{\sigma^2+\lambda n}$ | $\to 0$ |
| GD at step $t$ | $1-(1-\eta\sigma^2/n)^t$ | $\to 0$ |

Min-norm is the only one with $f \equiv 1$: the unregularized corner of the family,
reached as $\lambda \to 0^+$ or $t \to \infty$.

### Measured on WHO Life Expectancy ($D = 17$, threshold at $N = 17$)

Spike sharpness = mean test MSE at $N{=}17$ divided by mean test MSE at $N{=}25$:

| solver | sharpness | test MSE at $N{=}17$ |
|---|---|---|
| GD, $10^3$ steps | 1.4× | 78,530 |
| GD, $10^6$ steps | 1.3× | 52,460 |
| GD, $10^9$ steps | 1.4× | 23,380 |
| GD, $10^{12}$ steps | 3.0× | 5,202 |
| **min-norm (`pinv`)** | **1287×** | **3,473,000** |

At finite GD budget **the spike is absent**, not merely damped — and train MSE never
reaches 0, so nothing is interpolating. Push the budget up and it grows back in:

```
mean test MSE at N=17, as the GD budget grows
    1e12       5,202      f(σ_min) ≈ 0    heavily damped
    1e15      63,870
    1e18     336,800
    1e21   3,452,000      f(σ_min) → 1    damping gone
 min-norm   3,473,000     GD lands within 0.6%
```

Consistent with App. A — GD *does* converge to min-norm — but it needs $\sim 10^{21}$
steps, because convergence along mode $r$ takes $\sim(\sigma_{max}/\sigma_r)^2$ steps and
the effective condition number at the threshold is $1.14\times 10^9$.

**Reading:** the spike grows in exactly as regularization is removed. So "double descent
occurs without regularization" isn't merely *compatible* with the GD sweep — the GD sweep
is direct evidence for it. Equivalently, the spike is a property of running least squares
**to convergence**, not of the parameter/data ratio alone: every solver above has
$P = D = 17$ and $N = 17$ at the threshold, and only the converged one spikes.

### Caveat: min-norm is not simply worse

For $N \gtrsim 25$, min-norm sits *below* GD-$10^{12}$ in test MSE. Away from the
threshold the small singular values are not dangerous and full convergence is correct.
It is only near $N = D$ that convergence is actively harmful. The honest statement is
that the optimal stopping time depends on where you sit relative to the interpolation
threshold — which is the same content as ref. [12] (Nakkiran et al., *Optimal
regularization can mitigate double descent*).

---

## Summary

1. The Fig. 2 caption should say **implicit bias**, not *regularized*. No penalty exists.
2. Min-norm **zeroes the unseen (null-space) directions** → bounded bias, and this is what
   drives the second descent.
3. Min-norm **does nothing to the weakly-seen (small-$\sigma$) directions** → unbounded
   variance, and this is what causes the spike.
4. Only (3) is what "regularization" would have to fix, and min-norm is by construction
   the choice that doesn't fix it. Hence: no contradiction, and your instinct that the
   phenomenon needs no regularization is correct.

---

## Next

Decompose $\sum_r \frac{1}{\sigma_r}(\vec x_{test}\cdot\vec v_r)(\vec u_r\cdot E)$
numerically on WHO at $N = 16, 17, 18$, mode by mode, to see which of the three factors
actually blows up. ~10 lines given `who_data.py`.
