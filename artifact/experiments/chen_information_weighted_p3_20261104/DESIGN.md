# Fixed p=3 Information-Weighted Regression Comparison

Scope: user's final request, p=3 only, n_total=10000*p=30000,
epsilon=1 Table 5 synthetic setting. No p=1..14 sweep, no manuscript edits.
Reference: Chen et al., arXiv:2502.13115v2, PDF Algorithms 4--5 pp.15--16,
Definitions 3--4 pp.5--6, Eq.(39) p.58. This is our implementation of the
paper equations, not author code or reproduction of a published experiment.

## Data and Fixed Parameters

Use the supplied generator and original Table 5 seed rule:
seed=(42+3*1000003+10000*10007+97*repeat) mod (2^32-1), repeats 0..99.
X has three independent Uniform[0,1] features; y is the clipped
0.2+0.2*sum(X)+N(0,0.03^2) response. First 24000 records train,
last 6000 test. Predictions are NOT clipped. Same held-out response MSE
as Table 5, reported multiplied by 1000, with sample SD (ddof=1).
Slight model misspecification from response clipping is retained unchanged.

Augment an intercept: dimension d=4, phi=(1,x), public norm bound B=2.
Do not learn bounds or normalize from private data. Training T=24000;
Algorithm 5 splits first12000 for Algorithm4 and remaining12000 for
regression. K=4 disjoint contiguous epochs of3000; no record reused.
lambda=1/sqrt(T), failure-probability parameter delta_conf=0.05,
privacy beta=min(1e-6,1/T^2)=1/576000000 (matches supplied AdaSSP/BinAgg).
sigma(alpha,beta)=4sqrt(log(2.5/beta))/alpha.

Fix before experiments C=1 and
gamma=C*B*K*[sigma(1,beta)*sqrt(d+log(K/delta_conf))+log(K/delta_conf)]
      /(T*lambda).
This explicitly instantiates Eq.(39)'s scale and includes the public B
dependence from Proposition5.2. The paper does NOT specify the sufficiently
large constant C; C=1 does NOT certify its high-probability error theorem.
No gamma/lambda/seed tuning or selection based on results is performed.
The same gamma/lambda are used for both arms to isolate final noise scaling.

## Exact Equations and Accounting

Stage4 uses the upper-triangular independent symmetric noise prescribed in
Definition3, standard deviation sigma(1,beta)*B/(gamma*3000).
W_next=sqrt(W*F^{-1}*W), which equals sym(F^{-1/2}W) because
sym(A)=sqrt(A^T*A). No replacing sym with (A+A^T)/2.
All matrix square roots are positive definite; a non-positive spectrum
is retained as a failed repeat, never silently clipped or re-seeded.

Stage5 vector noise SD=sigma(release_alpha,beta)*2/(gamma*T);
matrix noise SD=sigma(release_alpha,beta)*2*B/(gamma*T).
The final matrix noise has independently drawn ALL entries and is NOT
symmetrized. Solve the printed nonsymmetric linear equation with lambda I.

Two prespecified arms:
- Chen-literal-alpha1: alpha=1 in every printed channel. Each final channel
  is (1,beta/2) by Definition3. The two releases share D1, so ordinary
  sequential composition certifies only (2,beta) for this literal
  implementation, despite the paper's stated (alpha,beta) theorem.
  We do not claim this is a tight privacy lower bound or disprove the theorem.
- Chen-composed-eps1 (primary epsilon=1 comparator): alpha=1/2 in EACH
  final channel; each is (1/2,beta/2), giving (1,beta) on D1. Algorithm4
  keeps alpha=1 on disjoint D0 batches. Adaptive parallel composition on
  disjoint fixed index sets gives the conservative overall (1,beta)
  replace-one guarantee. No beta halving inside sigma is needed: the
  channel definition already supplies beta/2. This is an explicit
  calibration adaptation, not claimed verbatim printed Algorithm5.

For stage4, the per-record Frobenius norm is at most B/gamma using
phi^T W phi <= ||phi|| ||W phi||; upper-triangle vectorization cannot
increase that norm. Stage5 vector and matrix per-record norms are at most
1/gamma and B/gamma. These yield the HALF replacement sensitivities
used above. Disjoint D0/D1 stages do not add their epsilons.

This is NOT a matched pure add/remove epsilon comparison with PROBES.
Use explicit privacy labels, and do not infer equal-budget dominance.
Seeds and witnesses are research artifacts, not jointly private releases;
the two arms use common random numbers for diagnostic pairing only.

## Verification and Reporting

Register source/data-generator/reference/baseline hashes before execution.
Retain all 100 outcomes for each arm. Never report success-only means.
Archive all spectral steps, noises, coefficients and prediction hashes.
Independently regenerate data and rebuild steps and MSE for every success.
Replay failure outcomes rather than drop them. Existing baseline CSVs
are imported unchanged and explicitly distinguished from new fits.
OLS is recomputed on the same full training split. No old results changed.