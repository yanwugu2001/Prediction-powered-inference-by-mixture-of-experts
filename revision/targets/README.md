# Target-specific weighting and multiple-root coverage

These are two independent, entirely synthetic Monte Carlo experiments for the
target-weighting and score-inversion arguments in Section 2 and the split-sample
sandwich procedure in Section 3. Each experiment has 4,000 independent
replications. Within a regression replication, all methods use the same data.
Within a root replication, both coverage rules use the same data.

## Reproduce

From this directory, using Python 3.13.5, NumPy 2.1.3 and SciPy 1.15.3:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B run_experiments.py --repetitions 4000
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B verify_results.py
```

The default seeds are 2026121901 (regression) and 2026121902 (multiple roots),
using NumPy's `default_rng` (PCG64). The scripts write only beside themselves.
The CSVs contain unrounded summaries and Monte Carlo standard errors (MCSEs).
The NPZ archives retain replicate-level outputs so the summaries can be verified
without rerunning the simulations. The manuscript snippet is `results.tex`.

## Experiment 1 — choice of A in two-dimensional linear regression

### Data-generating process

Draw independent uniform signs G, S1, S2 in {-1,+1} and independent
epsilon ~ N(0, 0.36). Set

- (a_G,b_G) = (1,1/4) if G=-1 and (1/4,1) if G=+1.
- X = (3 a_G S1, b_G S2), a two-dimensional covariate.
- theta* = (0.5,-0.5), h(X) = 2 S1 S2.
- Y = X' theta* + h(X) + epsilon.
- f1(X) = X' theta* + h(X) 1{G=-1}.
- f2(X) = X' theta* + h(X) 1{G=+1}.

G and both signs are recoverable from X. These fixed experts know the linear
component and each recovers the nonlinear conditional-mean component in one
region. E[X h(X)] = 0, so theta* is exactly the population least-squares
coefficient even under conditional-mean misspecification. The score is
g_theta(X,Y) = X(X' theta - Y), with Jacobian
J = E[XX'] = diag(153/32,17/32), giving a ninefold anisotropy.
Expert 1 is informative where |X1| is large, and expert 2 where |X2| is large.

Draw n=800 labelled and N=4000 unlabelled independent observations of the same
covariate marginal. The first 160 labelled and 800 unlabelled observations form
the fitting splits. The remaining m=640 and M=3200 form the held-out splits,
with rho=m/M=0.2. Unlabelled outcomes are ignored. Compute the labelled fitting
OLS pilot theta_bar and J_hat from the first 160 labelled covariates.

### Common simplex-power fit

Use the prediction mixture F=w1 f1+w2 f2 with w1,w2 >= 0, w1+w2=1,
and the scalar power lambda in [0,1]. The four method rows differ only in A:

- I: score-trace criterion.
- Jinv: pilot J_hat inverse, parameter-trace criterion.
- e1Jinv: first row of the pilot inverse, coefficient 1 criterion.
- e2Jinv: second row of the pilot inverse, coefficient 2 criterion.

Minimize the empirical trace of A [Cov_L(g_theta_bar(Y)-lambda g_theta_bar(F))
+ rho Cov_U(lambda g_theta_bar(F))] A', using unbiased fitting covariances.
For this affine-in-response score, alpha_k=lambda*w_k gives a convex quadratic
alpha' G_A alpha - 2 c_A' alpha plus a constant, subject to alpha>=0 and
alpha1+alpha2<=1. G_A is the sum of labelled and rho-weighted unlabelled
projected expert-score covariance Gram matrices and c_A cross-covaries the
projected true and expert scores on labelled fitting data. Evaluate the
unconstrained minimizer if feasible, each of the three closed edges (with
clipping), and zero; take the minimum. This is a global minimizer on the
triangle. Recover lambda=sum(alpha) and w1=alpha1/lambda (arbitrarily 1/2 if
lambda=0). Check first-order optimality at every vertex on every replication.

Freeze the two fitted alpha coefficients. On the held-out splits solve the
original two-dimensional rectified estimating equation for theta, with
H_theta=lambda g_theta(X,F). Its Jacobian is
J_H=(1-lambda) mean_L(XX')+lambda mean_U(XX'). For exposition the code uses
the equivalent sign-reversed score X(Y-X'theta). Let
r_i = X_i[Y_i-(1-lambda) X_i' theta_hat-sum_k alpha_k f_k(X_i)] and
h_j = X_j[sum_k alpha_k f_k(X_j)-lambda X_j' theta_hat].
The exact solution satisfies mean(r)+mean(h)=0. The estimated covariance is

```
J_H^(-1) [ Cov_L(r)/m + Cov_U(h)/M ] J_H^(-T).
```

Covariances here are held-out, evaluated at the fitted parameter, with sample
denominators m-1 and M-1. Report separate two-sided 95% normal sandwich
intervals for both coordinates. They are marginal intervals.

### Baselines

- Full labelled: ordinary OLS with the same total n=800 labels, no split, and
  sample-covariance sandwich using all labels.
- Split labelled: ordinary OLS and the same sandwich using m=640 labels.
- Unrestricted projection: following the existing gated simulation, freeze the
  pilot when defining the four-dimensional dictionary D(X) consisting of
  X(f1-X'theta_bar) and X(f2-X'theta_bar). Fit the unconstrained 4-by-2
  coefficient matrix C=(Cov_L(D)+rho Cov_U(D))^+ Cov_L(D,S), where
  S=X(Y-X'theta_bar) on the fitting split and the pseudoinverse relative
  cutoff is 1e-10. Apply D'C on the held-out covariates as a fixed vector
  augmentation, subtract its labelled mean and add its unlabelled mean to the
  sign-reversed original score. Use the held-out labelled Jacobian and
  covariance of rectifier and augmentation in the sandwich. This is a fitted
  signed score-space projection with a common dictionary for both coordinates.
- Unrestricted oracle: same frozen-augmentation estimator and sandwich with
  H(X)=X h(X)/(1+rho), the known population-optimal centred augmentation for
  the sign-reversed score. It uses the synthetic DGP and is an ideal efficiency
  reference.

The full-labelled baseline spends the entire label budget estimating theta.
All other methods use the indicated split budget. Both projection baselines
freeze the augmentation at the pilot or at its known population value, hence
use the labelled Jacobian rather than the powered two-sample Jacobian.

### Outputs

`regression.csv` reports coverage, mean full interval width, bias and mean
estimated variance, all by coordinate; the event that both marginal intervals
cover; total-budget-scaled empirical parameter covariance trace
n tr(Cov_MC(theta_hat)); and the scaled average sandwich trace
n mean[tr(V_hat)]. The same n=800 multiplier is applied to all methods.
The fitted methods also report the mean power and first-expert simplex weight.
All these quantities have MCSE columns. The NPZ contains
`estimates[R,8,2]`, `covariances[R,8,2,2]`, `weights[R,4,2]` (alpha,
not raw simplex weights), and `truth[2]`, in CSV method order.
The four weight rows are the four A choices in the order above.

## Experiment 2 — pointwise versus simultaneous root coverage

This is scalar Z-estimation on the continuum Theta=[-2,2]. Draw independent
uniform signs G,Z and independent epsilon~N(0,1). Take X=(G,Z),
Y=Z+sigma_G epsilon with sigma_-1=0.5 and sigma_+1=1.
Let f1(X)=-GZ and f2(X)=GZ. The score is

```
g_theta(X,Y) = theta^2-1 + q_theta(G)Y,    q_theta(G)=(1+theta G)/2.
```

The expectation is theta^2-1. Exactly two regular population score roots are
theta_-=-1 and theta_+=1, with derivatives -2 and +2, respectively.
At the negative root the random score selects only G=-1 observations, while
at the positive root it selects G=+1. Thus root scores have distinct
fluctuations and heterogeneous noise. Their centred population cross-covariance
is zero, and the limiting Gaussian score errors are independent. These are Z
roots; the example does not require both to be loss minima.

Use fresh independent labelled n=800 and unlabelled N=4000 samples. Follow
Section 2's full-variance score inversion with A=1 and rho=n/N=0.2, using both
full samples for candidate-specific fitting, rectification and imputation.
Write F_t=t f1, t=2w1-1 in [-1,1]. At every real candidate theta,

```
s=q_theta Y,   l=q_theta f1 (labelled),   u=q_theta f1 (unlabelled)
c=Cov_L(s,l),  d=Var_L(l)+rho Var_U(u),  a=Var_L(s)
t_hat=clip(c/d,-1,1)
m_hat=theta^2-1 + mean_L(s-t_hat*l) + mean_U(t_hat*u)
V_hat=a-2*t_hat*c+t_hat^2*d
C={theta in [-2,2]: |m_hat(theta)| <= z_0.975 sqrt(V_hat(theta)/n)}.
```

The variance estimates use unbiased sample denominators and the fitted weight
is re-evaluated at every candidate. The constant theta^2-1 cancels from the
sample variances. Since a,c,d are quadratic polynomials in theta and the
unweighted means are affine, compute the continuous accepted interval union
numerically through polynomial roots. Split [-2,2] at real zeros of c-d and
c+d (weight clipping changes). On an interior-weight branch the acceptance
inequality is

```
[(b*d+c*h)^2 - z^2/n*(a*d-c^2)*d] <= 0,
b=theta^2-1+mean_L(s),  h=mean_U(u)-mean_L(l).
```

On a clipped branch (t=+/-1), it is
(b+t*h)^2 - z^2/n*(a-2*t*c+d) <= 0. Solve the corresponding polynomial
equalities, classify each subinterval at its midpoint and merge adjacent
accepted intervals. Boundaries have probability zero at either fixed root
under the continuous errors. Direct score tests at the actual roots are
checked against the resulting interval union on all replications.

Report inclusion of -1, inclusion of +1, and inclusion of both. Also report
the same root membership tests at z_0.9875 (Bonferroni across these two known
roots, giving a 97.5% marginal level). This is an illustrative finite-root
adjustment. The ordinary z_0.975 set implements the pointwise Section 2 rule.
The Bonferroni row uses exact root membership at the larger critical value;
only the ordinary set's interval union, length and number of components are
computed and recorded. These procedures are pointwise asymptotic tests, so
the MC reports their finite-sample behavior rather than asserting exact
finite-sample coverage.

`multiple_roots.csv` reports coverage and MCSEs, the complementary probability
of missing at least one root, correlation of the two studentized score errors,
mean continuous set length, fraction with two connected components, and mean
first expert simplex weights at the two roots. The correlation MCSE uses the
usual large-sample approximation (1-r^2)/sqrt(R-3).
The NPZ's `records[R,6]` columns are the studentized score at -1 and +1,
fitted t at -1 and +1, ordinary set length, and ordinary component count.

## Monte Carlo accuracy and checks

For coverage or any binary event with observed fraction p, MCSE is
sqrt(p(1-p)/R). For means of replicate-level quantities (width, bias, variance,
weights and set length), MCSE is the sample SD divided by sqrt(R). For the
empirical trace, use the sample SD of n R/(R-1) times the squared Euclidean
deviation of each estimate from the MC mean, divided by sqrt(R), the
plug-in first-order MCSE. These are Monte Carlo uncertainties and the methods
are paired within each replication.

The main run enforced feasibility and first-order optimality for every
simplex-power fit, checked all held-out score equations to 1e-10, required
finite estimates and positive sandwich covariance matrices, and checked the
continuous set against both exact-root tests and 101 candidate score tests
per replication. The verification script independently reconstructs CSV
summaries and MCSEs from the archives, compares 200 triangle optimizations
against SciPy SLSQP, and compares 10 additional continuous inversions against
direct covariance calculations at 20,001 grid points.

The manuscript snippet was compiled in a minimal 11-point article wrapper with
amsmath and amssymb, with no LaTeX errors or overfull boxes. The wrapper was
removed after verification.
