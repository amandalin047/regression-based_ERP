# Statistical Foundations of Regression-Based ERP Analysis

## From confidence intervals to multicollinearity and variance inflation

These notes derive the statistical procedures used in a two-stage regression-based ERP (rERP) analysis. The emphasis is on mathematical justification, rather than memorization of formulas.

## Contents

1. [Notation and analysis structure](#1-notation-and-analysis-structure)
2. [Expectation, variance and sampling distributions](#2-expectation-variance-and-sampling-distributions)
3. [Sample variance and standard error](#3-sample-variance-and-standard-error)
4. [Student's t-distribution and confidence intervals](#4-students-t-distribution-and-confidence-intervals)
5. [Hypothesis testing, effect sizes and FDR](#5-hypothesis-testing-effect-sizes-and-fdr)
6. [Centering and predictor correlations](#6-centering-and-predictor-correlations)
7. [OLS and coefficient covariance](#7-ols-and-coefficient-covariance)
8. [Frisch–Waugh–Lovell theorem](#8-frischwaughlovell-theorem)
9. [Variance inflation factor](#9-variance-inflation-factor)
10. [Singular values and condition numbers](#10-singular-values-and-condition-numbers)
11. [Application to the rERP analysis](#11-application-to-the-rerp-analysis)

## 1. Notation and analysis structure

For participant $i$, let $X_i\in\mathbb R^{n_i\times p}$ be the design matrix after artifact rejection, where $n_i$ is the number of retained trials and $p=16$ includes the intercept, four continuous predictors, and all their interactions.

At a fixed electrode and latency, the first-level model is

```math
\mathbf y_i=X_i\boldsymbol\beta_i+\boldsymbol\varepsilon_i.
```

The first-level OLS estimates are subsequently averaged within six scalp regions and 44 temporal bins. The second-level array has shape

```python
coeffs.shape == (20, 16, 6, 44)
# participants, regression terms, ROIs, time bins
```

The unaggregated coefficient array has shape `(20, 16, 35, 1101)` in the current notebook. Each second-level test uses 20 participant-specific coefficients, not the pooled trials as independent observations.

To avoid confusing the two levels, use $B_i$ for a random participant-level coefficient estimate at one fixed term, ROI and time bin, and $b_i$ for its observed value. Let $N=20$. The population target is $\mu=E[B_i]$. In sections on first-level regression, $n$ denotes trials and $\sigma^2$ denotes first-level error variance; these are distinct from the between-participant variance of $B_i$.

## 2. Expectation, variance and sampling distributions

For a random variable $U$ with finite second moment,

```math
\mathrm{Var}(U)=E[(U-E[U])^2]=E[U^2]-E[U]^2.
```

The latter identity follows by expanding the square and using linearity of expectation.

For a constant $a$,

```math
\mathrm{Var}(aU)=E[a^2(U-E[U])^2]=a^2\mathrm{Var}(U).
```

For random variables $U,V$,

```math
\mathrm{Cov}(U,V)=E[(U-E[U])(V-E[V])].
```

Expanding the squared deviation of a sum gives

```math
\mathrm{Var}(U+V)=\mathrm{Var}(U)+\mathrm{Var}(V)+2\mathrm{Cov}(U,V).
```

More generally,

```math
\mathrm{Var}\left(\sum_i a_iU_i\right)
=\sum_i a_i^2\mathrm{Var}(U_i)+2\sum_{i\lt j}a_ia_j\mathrm{Cov}(U_i,U_j).
```

Independence implies zero covariance (the converse is not generally true).

### 2.1 Sampling distribution of the mean

Suppose $B_1,\ldots,B_N$ are independent and identically distributed with mean $\mu$ and variance $\tau^2$. Define

```math
\bar B=\frac1N\sum_{i=1}^N B_i.
```

By linearity,

```math
E[\bar B]=\frac1N\sum_i E[B_i]=\mu.
```

By independence and the variance scaling rule,

```math
\begin{aligned}
\mathrm{Var}(\bar B)
&=\frac1{N^2}\mathrm{Var}\left(\sum_i B_i\right)\\
&=\frac1{N^2}\sum_i\mathrm{Var}(B_i)\\
&=\frac{N\tau^2}{N^2}=\frac{\tau^2}{N}.
\end{aligned}
```

The factor $1/N^2$ comes from scaling a random variable; the factor $N$ comes from summing independent variances.

If the $B_i$ are normally distributed, then exactly

```math
\bar B\sim\mathcal N(\mu,\tau^2/N).
```

Without normality, the central limit theorem gives asymptotic normality under the usual iid finite-variance assumptions. Independence alone does not imply normality, and $N=20$ does not guarantee a good normal approximation.

## 3. Sample variance and standard error

The sample variance is

```math
S^2=\frac1{N-1}\sum_i(B_i-\bar B)^2.
```

Why $N-1$? The identity

```math
\sum_i(B_i-\bar B)^2=\sum_i(B_i-\mu)^2-N(\bar B-\mu)^2
```

follows by expanding $B_i-\mu=(B_i-\bar B)+(\bar B-\mu)$ and using $\sum_i(B_i-\bar B)=0$.

Taking expectations gives

```math
E\left[\sum_i(B_i-\bar B)^2\right]=N\tau^2-N\frac{\tau^2}{N}=(N-1)\tau^2.
```

Thus $E[S^2]=\tau^2$. The sample SD $S$ itself is not generally unbiased for $\tau$.

### 3.1 SD versus SE

| Quantity | Definition | Meaning |
|---|---|---|
| Population SD | $\tau$ | Dispersion of participant coefficients |
| Sample SD | $S$ | Estimate of that dispersion |
| Standard error | $\mathrm{SD}(\bar B)=\tau/\sqrt N$ | Dispersion of the sample mean across repeated samples |
| Estimated standard error | $\widehat{\mathrm{SE}}(\bar B)=S/\sqrt N$ | Estimate of the sampling SD of the mean |

SE is not an alternative estimator of the population SD. It is the SD of a **statistic**, here the sample mean. Its name describes the object whose variability is measured.

```python
import numpy as np
N = coeffs.shape[0]
beta_mean = coeffs.mean(axis=0)
beta_sd = coeffs.std(axis=0, ddof=1)
beta_se = beta_sd / np.sqrt(N)
```

All three output arrays have shape `(16, 6, 44)`. This code assumes finite observations and the same participant count in every cell.

## 4. Student's t-distribution and confidence intervals

If $\tau$ were known and the participant coefficients were iid normal,

```math
Z=\frac{\bar B-\mu}{\tau/\sqrt N}\sim\mathcal N(0,1).
```

Since $\tau$ is unknown, replace it with $S$. The resulting statistic is not standard normal.

### 4.1 Why the t-distribution arises

Let $\mathbf z=(\mathbf B-\mu\mathbf1)/\tau\sim\mathcal N(0,I_N)$, and let $\mathbf u=\mathbf1/\sqrt N$. Extend $\mathbf u$ to an orthonormal basis of $\mathbb R^N$. Orthogonal transformations preserve the standard multivariate normal distribution, so the coordinates in this basis are independent standard normals.

The first coordinate is

```math
\mathbf u^\top\mathbf z=\frac{\bar B-\mu}{\tau/\sqrt N}=Z.
```

The squared norm of the remaining $N-1$ coordinates is

```math
Q=\frac{(N-1)S^2}{\tau^2}\sim\chi^2_{N-1}.
```

Since these coordinates are independent of the first, $Z$ and $Q$ are independent. By the definition of Student's t-distribution,

```math
T=\frac{Z}{\sqrt{Q/(N-1)}}=\frac{\bar B-\mu}{S/\sqrt N}\sim t_{N-1}.
```

This exact result relies on iid normal sampling; otherwise the t procedure is generally approximate.

### 4.2 Derive the confidence interval

Let $c=F_{t_{N-1}}^{-1}(1-\alpha/2)$. By symmetry,

```math
P(-c\le T\le c)=1-\alpha.
```

Substituting and multiplying by the positive random variable $S/\sqrt N$ (assuming nonzero sample variance),

```math
P\left(-c\frac S{\sqrt N}\le\bar B-\mu\le c\frac S{\sqrt N}\right)=1-\alpha.
```

Rearranging to isolate $\mu$ gives

```math
P\left(\bar B-c\frac S{\sqrt N}\le\mu\le\bar B+c\frac S{\sqrt N}\right)=1-\alpha.
```

Therefore the random interval is

```math
C(\mathbf B)=\left[\bar B-c\frac S{\sqrt N},\;\bar B+c\frac S{\sqrt N}\right].
```

For $N=20$, $\alpha=.05$, $c=t_{19,.975}\approx2.093024$.

### 4.3 What does 95% actually mean?

The probability statement above is correct. The subtlety is that $\bar B$ and $S$ are random variables, whereas $\mu$ is a fixed parameter in the frequentist model.

More formally, for each fixed $\mu$ and $\tau\gt 0$,

```math
P_{\mu,\tau}\{\mathbf B:\mu\in C(\mathbf B)\}=.95.
```

This is a probability over possible samples. Once a particular sample $\mathbf b$ has been observed, $C(\mathbf b)$ is a fixed interval. It either contains $\mu$ or does not; the sampling coverage statement does not assign a 95% posterior probability to that particular event. A Bayesian credible interval instead uses a posterior distribution for the parameter.

The distinction is between a random interval covering a fixed parameter and a random parameter lying inside a fixed interval.

```python
from scipy import stats
alpha = 0.05
t_crit = stats.t.ppf(1 - alpha / 2, N - 1)
ci_lower = beta_mean - t_crit * beta_se
ci_upper = beta_mean + t_crit * beta_se
```

These are pointwise intervals, not simultaneous confidence bands over the scalp-time grid.

## 5. Hypothesis testing, effect sizes and FDR

For each cell, test $H_0:\mu=0$ against $H_1:\mu\ne0$:

```math
t_{\mathrm{obs}}=\frac{\bar b}{s/\sqrt N},\qquad p=2[1-F_{t_{N-1}}(|t_{\mathrm{obs}}|)].
```

A two-sided unadjusted test rejects at level $\alpha$ exactly when the corresponding $(1-\alpha)$ t interval excludes zero (apart from boundary conventions).

The standardized one-sample effect size, commonly denoted $d_z$ for a one-sample or paired contrast, is

```math
d_z=\frac{\bar b}{s},\qquad t_{\mathrm{obs}}=\sqrt N\,d_z.
```

It is standardized by between-participant SD, not by trial-level residual SD. It is not a standardized first-level regression coefficient.

### 5.1 Benjamini–Hochberg FDR

For one regression term, there are $m=6\times44=264$ tests. Sort the p-values $p_{(1)}\le\cdots\le p_{(m)}$. Find the largest $k$ such that

```math
p_{(k)}\le\frac{k}{m}\alpha.
```

Reject all hypotheses with ranks at most $k$; reject none if no such $k$ exists. Adjusted p-values in sorted order are

```math
\tilde p_{(i)}=\min\left(1,\min_{j\ge i}\frac{m}{j}p_{(j)}\right).
```

FDR is $E[V/\max(R,1)]$, where $V$ is the number of false rejections and $R$ the total number of rejections. BH controls FDR under independence and certain positive dependence conditions (PRDS); arbitrary dependence is not covered by the standard guarantee. Spatial and temporal dependence in EEG should be acknowledged.

Correction separately for each term controls the corresponding family, not necessarily a single combined family of all 4,224 tests. Pointwise CIs remain unadjusted even when FDR-significant bins are marked on the same plot.

```python
from statsmodels.stats.multitest import multipletests
t_stats, p_vals = stats.ttest_1samp(coeffs, popmean=0, axis=0)
p_fdr = np.empty_like(p_vals)
for j in range(coeffs.shape[1]):
    p_fdr[j] = multipletests(p_vals[j].ravel(), method='fdr_bh')[1].reshape(p_vals[j].shape)
sig_mask = p_fdr < alpha
cohen_dz = beta_mean / beta_sd
```

Assumes finite p-values and nonzero SD. Degenerate cells require explicit handling. Failure to reject an interaction is not evidence of equivalence or statistical independence.

## 6. Centering and predictor correlations

Let $X=[\mathbf1,\mathbf x_1,\ldots,\mathbf x_{p-1}]\in\mathbb R^{n\times p}$ be one participant's design matrix. Define

```math
H=I_n-\frac1n\mathbf1\mathbf1^\top.
```

Since $\mathbf1^\top\mathbf x=n\bar x$,

```math
H\mathbf x=\mathbf x-\bar x\mathbf1.
```

The matrix $P_1=\mathbf1\mathbf1^\top/n$ is the orthogonal projection onto $\mathrm{span}(\mathbf1)$, and $H=I-P_1$ projects onto its orthogonal complement. Both are symmetric and idempotent. For example, $P_1^2=P_1$ follows from $\mathbf1^\top\mathbf1=n$; hence $H^2=I-2P_1+P_1^2=H$.

### 6.1 Pearson correlation as cosine similarity

For nonconstant predictors,

```math
r_{jk}=\frac{(H\mathbf x_j)^\top(H\mathbf x_k)}{\|H\mathbf x_j\|\,\|H\mathbf x_k\|}.
```

The factors $1/(n-1)$ in sample covariance and sample variances cancel. Pearson correlation is therefore cosine similarity **after centering**, not merely after normalization.

Let $Z$ contain the non-intercept columns and $D=\mathrm{diag}(\|H\mathbf x_j\|)$. Then

```math
R=D^{-1}Z^\top HZD^{-1}.
```

Equivalently, if $Z_s$ contains centered columns divided by their sample SDs, $R=Z_s^\top Z_s/(n-1)$.

The raw Gram matrix $X^\top X$ contains inner products, not Pearson correlations. Indeed,

```math
\mathbf x_j^\top\mathbf x_k=(H\mathbf x_j)^\top(H\mathbf x_k)+n\bar x_j\bar x_k.
```

A large raw inner product can arise purely from nonzero means. The intercept has zero centered norm, so its Pearson correlation is undefined and it must be excluded from the correlation matrix.

```python
non_intercept = [j for j, name in enumerate(pred_names) if name != 'Intercept']
correlations = np.stack([
    np.corrcoef(X[:, non_intercept], rowvar=False)
    for X in design_matrices
])
mean_corr = correlations.mean(axis=0)
```

This is an equally weighted descriptive mean of within-participant correlations, not a pooled correlation or an inferential meta-analysis. Averaging can conceal participant-specific problems. Small pairwise correlations also do not rule out multivariate collinearity: one column can be nearly a linear combination of several others.

## 7. OLS and coefficient covariance

Assume a full-column-rank fixed design and the classical conditional error assumptions

```math
E[\boldsymbol\varepsilon\mid X]=0,\qquad
\mathrm{Cov}(\boldsymbol\varepsilon\mid X)=\sigma^2I_n.
```

OLS minimizes $\|\mathbf y-X\mathbf b\|^2$. Differentiating with respect to $\mathbf b$ yields the normal equations

```math
X^\top X\hat{\boldsymbol\beta}=X^\top\mathbf y.
```

Thus

```math
\hat{\boldsymbol\beta}=(X^\top X)^{-1}X^\top\mathbf y
=\boldsymbol\beta+A\boldsymbol\varepsilon,
\qquad A=(X^\top X)^{-1}X^\top.
```

For deterministic $A$ conditional on $X$, the covariance transformation rule follows directly from the definition:

```math
\mathrm{Cov}(A\boldsymbol\varepsilon\mid X)
=A\mathrm{Cov}(\boldsymbol\varepsilon\mid X)A^\top.
```

Therefore

```math
\begin{aligned}
\mathrm{Cov}(\hat{\boldsymbol\beta}\mid X)
&=\sigma^2AA^\top\\
&=\sigma^2(X^\top X)^{-1}X^\top X(X^\top X)^{-1}\\
&=\sigma^2(X^\top X)^{-1}.
\end{aligned}
```

The variance of coefficient $j$ is the corresponding diagonal entry. Normal errors are not required for this covariance identity. If errors have covariance $\Omega$ instead, the covariance is $A\Omega A^\top$.

### 7.1 Where inflation comes from: two predictors

Consider two centered predictors of unit Euclidean norm and correlation $r$. The intercept is orthogonal to both, so the slope block of the Gram matrix is

```math
G=\begin{pmatrix}1&r\\r&1\end{pmatrix},\qquad
G^{-1}=\frac1{1-r^2}\begin{pmatrix}1&-r\\-r&1\end{pmatrix}.
```

Consequently both slope variances equal $\sigma^2/(1-r^2)$. At $r=0$, each equals $\sigma^2$. As $|r|\to1$, the variances diverge. At exact collinearity the individual coefficients are not uniquely identified.

Geometrically, nearly parallel columns make different coefficient vectors produce nearly identical fitted responses. Noise can therefore cause large changes in individual coefficients without comparably large changes in predictions. This is a precision problem, not inherently an OLS bias problem.

## 8. Frisch–Waugh–Lovell theorem

Write the original model as

```math
\mathbf y=\beta_j\mathbf x_j+Z\boldsymbol\theta+\boldsymbol\varepsilon,
```

where $Z=X_{-j}$ contains every other column, including the intercept. Define

```math
P=Z(Z^\top Z)^{-1}Z^\top,\qquad M=I-P.
```

$P$ projects orthogonally onto $W=\mathrm{Col}(Z)$ and $M$ onto $W^\perp$. Define the auxiliary residual vector $\mathbf e_j=M\mathbf x_j$. This is the residual obtained by regressing predictor $j$ on all other predictors, not the EEG response residual.

### 8.1 Projection identities

Because $\mathbf e_j\in W^\perp$, and a projection acts as the identity on its image,

```math
M\mathbf e_j=\mathbf e_j.
```

Algebraically, this follows from idempotence alone: $M^2\mathbf x_j=M\mathbf x_j$. Symmetry is not required for this step. It is used subsequently to obtain

```math
\mathbf e_j^\top M=(M^\top\mathbf e_j)^\top=(M\mathbf e_j)^\top=\mathbf e_j^\top.
```

### 8.2 Prove equality of the OLS coefficients

Multiplying the population model by $M$ gives

```math
M\mathbf y=\beta_j\mathbf e_j+M\boldsymbol\varepsilon.
```

This identity alone does not prove equality of the estimators. We must compare the optimization problems.

The original problem is

```math
(\hat\beta_j,\hat{\boldsymbol\theta})=\arg\min_{b,\mathbf t}\|\mathbf y-b\mathbf x_j-Z\mathbf t\|^2.
```

For fixed $b$, the optimal fitted nuisance component is $P(\mathbf y-b\mathbf x_j)$ by the orthogonal projection theorem. Hence

```math
\min_{\mathbf t}\|\mathbf y-b\mathbf x_j-Z\mathbf t\|^2
=\|M\mathbf y-b\mathbf e_j\|^2.
```

Minimizing over $b$ now gives

```math
\hat\beta_j=\arg\min_b\|M\mathbf y-b\mathbf e_j\|^2.
```

This is precisely the OLS problem for the residualized regression through the origin, $M\mathbf y=\gamma_j\mathbf e_j+\text{error}$. Full column rank ensures $\mathbf e_j\ne0$ and uniqueness. Thus $\hat\gamma_j=\hat\beta_j$.

Solving the scalar normal equation and applying symmetry gives

```math
\boxed{\hat\beta_j=\frac{\mathbf e_j^\top M\mathbf y}{\mathbf e_j^\top\mathbf e_j}=\frac{\mathbf e_j^\top\mathbf y}{\|\mathbf e_j\|^2}.}
```

### 8.3 Prove equality of the fitted residuals

Let $\hat{\boldsymbol\varepsilon}=\mathbf y-\hat\beta_j\mathbf x_j-Z\hat{\boldsymbol\theta}$ be the original fitted residual and $\tilde{\boldsymbol\varepsilon}=M\mathbf y-\hat\gamma_j\mathbf e_j$ the residualized fitted residual.

Using coefficient equality and $MZ=0$,

```math
\tilde{\boldsymbol\varepsilon}=M(\mathbf y-\hat\beta_j\mathbf x_j)=M\hat{\boldsymbol\varepsilon}.
```

By the original normal equations, $\hat{\boldsymbol\varepsilon}\perp\mathrm{Col}(X)$, hence also $\hat{\boldsymbol\varepsilon}\perp W$. Therefore

```math
\boxed{\tilde{\boldsymbol\varepsilon}=\hat{\boldsymbol\varepsilon}.}
```

Do not confuse this with the transformed population error $M\boldsymbol\varepsilon$. In general $\tilde{\boldsymbol\varepsilon}\ne M\boldsymbol\varepsilon$ because the coefficient has been estimated. Also, the transformed error covariance is $\sigma^2M$, not $\sigma^2I$. Naively using the residualized regression's software-reported residual degrees of freedom would generally give incorrect standard errors; the full model uses $n-p$.

### 8.4 Derive the individual coefficient variance

Since $\mathbf e_j^\top Z=0$ and $\mathbf e_j^\top\mathbf x_j=\|\mathbf e_j\|^2$,

```math
\hat\beta_j=\beta_j+\frac{\mathbf e_j^\top\boldsymbol\varepsilon}{\|\mathbf e_j\|^2}.
```

Conditional on $X$, $\mathbf e_j$ is fixed. Under spherical errors,

```math
\begin{aligned}
\mathrm{Var}(\hat\beta_j\mid X)
&=\frac{\mathbf e_j^\top(\sigma^2I)\mathbf e_j}{\|\mathbf e_j\|^4}\\
&=\boxed{\frac{\sigma^2}{\|M\mathbf x_j\|^2}}.
\end{aligned}
```

Only the component of predictor $j$ orthogonal to the nuisance subspace identifies its individual coefficient.

## 9. Variance inflation factor

### 9.1 Define the reference variance

Consider a hypothetical design where the centered predictor $H\mathbf x_j$ is orthogonal to every other centered predictor, holding its norm and the error variance fixed.

Decompose

```math
\mathbf x_j=\bar x_j\mathbf1+H\mathbf x_j.
```

Since the intercept belongs to $W$, $M\mathbf1=0$. Under the hypothetical orthogonality assumption, $H\mathbf x_j\in W^\perp$ (it is orthogonal to the intercept and to every centered nuisance column). Thus $M(H\mathbf x_j)=H\mathbf x_j$, giving

```math
M\mathbf x_j=H\mathbf x_j.
```

The reference variance is therefore

```math
\mathrm{Var}_0(\hat\beta_j)=\frac{\sigma^2}{\|H\mathbf x_j\|^2}.
```

This is also the slope variance in a hypothetical intercept-plus-$\mathbf x_j$ model with the same spherical error variance. It is not necessarily the actual variance of an omitted-variable regression, whose error variance and estimand may differ.

### 9.2 Derive VIF from the auxiliary regression

Regress $\mathbf x_j$ on $Z$ (including the intercept). Its residual sum of squares is $\mathrm{RSS}_j=\|M\mathbf x_j\|^2$. Its total sum of squares is $\mathrm{TSS}_j=\|H\mathbf x_j\|^2$.

The coefficient of determination of this **auxiliary predictor regression** is

```math
R_j^2=1-\frac{\mathrm{RSS}_j}{\mathrm{TSS}_j}=1-\frac{\|M\mathbf x_j\|^2}{\|H\mathbf x_j\|^2}.
```

It measures how much centered variation in predictor $j$ can be explained by the other predictors. It is unrelated to the EEG response model's predictive $R^2$.

Define the variance inflation factor as the ratio

```math
\begin{aligned}
\mathrm{VIF}_j
&=\frac{\mathrm{Var}(\hat\beta_j\mid X)}{\mathrm{Var}_0(\hat\beta_j)}\\
&=\frac{\|H\mathbf x_j\|^2}{\|M\mathbf x_j\|^2}\\
&=\boxed{\frac1{1-R_j^2}}.
\end{aligned}
```

Because projection cannot increase the norm, VIF is at least 1. The corresponding standard-error inflation factor is $\sqrt{\mathrm{VIF}_j}$, not VIF itself.

### 9.3 Geometric interpretation

Let $U$ be the span of the centered nuisance predictors. Since $W=\mathrm{span}(\mathbf1)\oplus U$, the residual $M\mathbf x_j$ is the component of $H\mathbf x_j$ perpendicular to $U$.

Define $\theta_j\in[0,\pi/2]$ by $\cos\theta_j=\|P_UH\mathbf x_j\|/\|H\mathbf x_j\|$. Pythagoras gives

```math
\|M\mathbf x_j\|^2=\|H\mathbf x_j\|^2\sin^2\theta_j.
```

Hence $R_j^2=\cos^2\theta_j$ and

```math
\boxed{\mathrm{VIF}_j=\csc^2\theta_j.}
```

| Auxiliary $R_j^2$ | VIF | SE multiplier |
|---:|---:|---:|
| 0 | 1 | 1 |
| .50 | 2 | 1.414 |
| .80 | 5 | 2.236 |
| .90 | 10 | 3.162 |
| .99 | 100 | 10 |

At orthogonality VIF is 1; as the predictor approaches the nuisance subspace VIF diverges. Exact membership makes the individual coefficient unidentified.

### 9.4 Connection to the inverse correlation matrix

For the centered, unit-norm non-intercept design $C$, let $R=C^\top C$. Reorder the columns to put predictor $j$ first:

```math
R=\begin{pmatrix}1&\mathbf r^\top\\\mathbf r&R_{-j}\end{pmatrix}.
```

The auxiliary regression on the other normalized columns has fitted squared norm $\mathbf r^\top R_{-j}^{-1}\mathbf r=R_j^2$. The Schur complement of $R_{-j}$ is $1-R_j^2$. By block matrix inversion,

```math
(R^{-1})_{jj}=\frac1{1-R_j^2}=\mathrm{VIF}_j.
```

This connects the auxiliary regression, inverse Gram matrix and projection derivations.

```python
from statsmodels.stats.outliers_influence import variance_inflation_factor
import pandas as pd
vif_df = pd.DataFrame([
    [variance_inflation_factor(X, j) for j in non_intercept]
    for X in design_matrices
], columns=[pred_names[j] for j in non_intercept])
display(vif_df.describe())
```

Keep the intercept in the matrix supplied to the auxiliary regression, but do not report its VIF. Use the actual post-rejection design, including the interaction columns as fitted. Reconstructing interactions after centering base predictors would change the parameterization and potentially the individual VIFs.

## 10. Singular values and condition numbers

Let the thin SVD of a full-column-rank design be $X=U\Sigma V^\top$, with singular values $s_1\ge\cdots\ge s_p\gt 0$. Then

```math
X^\top X=V\Sigma^2V^\top,\qquad
\mathrm{Cov}(\hat{\boldsymbol\beta}\mid X)=\sigma^2V\Sigma^{-2}V^\top.
```

In the right-singular-vector direction $\mathbf v_k$, coefficient variance is $\sigma^2/s_k^2$. Small singular values therefore correspond to poorly identified coefficient directions. This is a global explanation of the same instability that VIF measures coordinate by coordinate.

The spectral condition number is

```math
\kappa_2(X)=\frac{s_1}{s_p},\qquad \kappa_2(X^\top X)=\kappa_2(X)^2.
```

A large condition number can arise from collinearity or unequal column scales. Compute both the raw design condition number and the condition number of centered, standardized non-intercept columns to distinguish these effects. The latter deliberately excludes the intercept because centering makes it zero.

```python
rows = []
for X in design_matrices:
    Z = X[:, non_intercept]
    Z_std = (Z - Z.mean(axis=0)) / Z.std(axis=0, ddof=1)
    rows.append({
        'Rank': np.linalg.matrix_rank(X),
        'Raw condition number': np.linalg.cond(X),
        'Standardized condition number': np.linalg.cond(Z_std),
    })
condition_df = pd.DataFrame(rows)
display(condition_df.describe())
```

Assumes nonconstant columns. Inspect rank and constant columns before computing diagnostics. In numerical implementations, prefer QR/SVD-based least squares (`np.linalg.lstsq`) over explicitly inverting $X^\top X$.

## 11. Application to the rERP analysis

The current notebook screenshots show 20 full-rank designs (rank 16), raw condition numbers ranging from 1.832 to 2.778, and standardized condition numbers ranging from 1.842 to 2.698. The displayed VIF distributions are low relative to conventional heuristic thresholds of 5 and 10. These thresholds are not universal statistical decision rules.

The observed diagnostics provide little evidence of severe multicollinearity in the fitted designs. They do not prove adequate power, absence of interactions, correct model specification, or independence of neural processes. First-level error covariance, trial counts, between-participant variability and the size of the true effects also affect inferential precision.

The earlier reported BH-significant bin counts were 131 for contextual valence (`Fval`), 9 for word emotionality (`Wemo`), and 92 for plausibility (`Plaus`, coded in the direction of implausibility); all interaction terms had zero surviving bins. The intercept had 213. These counts are transcribed from the displayed output, not independently recomputed. The word-emotionality result should be reconciled with any abstract claiming only two main effects survived correction.

Because the model contains all interactions, a first-order coefficient is the conditional slope when the other interacting predictors are zero. It is not automatically an average marginal effect. A null interaction test is not proof of parallel or independent processing.

### Summary of the mathematical chain

```math
\mathrm{Var}(\bar B)=\frac{\tau^2}{N}
\quad\Longrightarrow\quad
\widehat{\mathrm{SE}}(\bar B)=\frac S{\sqrt N}
```

```math
\frac{\bar B-\mu}{S/\sqrt N}\sim t_{N-1}
\quad\Longrightarrow\quad
C(\mathbf B)=\bar B\pm t_{N-1,1-\alpha/2}\frac S{\sqrt N}
```

```math
\mathrm{Cov}(\hat{\boldsymbol\beta}\mid X)=\sigma^2(X^\top X)^{-1}
```

```math
\mathrm{Var}(\hat\beta_j\mid X)=\frac{\sigma^2}{\|M\mathbf x_j\|^2}
\quad\Longrightarrow\quad
\mathrm{VIF}_j=\frac{\|H\mathbf x_j\|^2}{\|M\mathbf x_j\|^2}=\frac1{1-R_j^2}.
```

The central distinction is between uncertainty of the group mean across participants and uncertainty of individual first-level regression coefficients induced by the design. The two are related through the hierarchical analysis, but they are not interchangeable.

---

Implementation note: the Python snippets are intended as separate notebook cells using the existing variables. They have not been executed against the original EEG data. Verify coefficient units, ROI ordering, bin centers and missing-value handling before publication. This GitHub edition uses fenced math blocks for display equations and dollar-delimited inline math. For Jupyter, use the companion notebook-compatible Markdown edition.
