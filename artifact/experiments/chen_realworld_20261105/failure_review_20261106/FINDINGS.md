# Chen C=1 Failure Diagnosis and Comparison Limits

Date: 2026-11-06. No new fitting, tuning, manuscript edits, or changes to frozen
experiments were made for this review.

## Bottom Line

The recorded failures are genuine loss of positive definiteness in the noisy
spectral update, not floating-point near-zero errors or failed final regression
solves. The core implementation matches the displayed matrix operations in
Algorithms 4 and 5. However, our C=1 parameter choice is an uncertified
finite-sample instantiation, not a fully verified realization of the paper's
high-probability guarantee. The theorem's sufficiently-large constants were
not established, and the actual half-data batch size matters.

This is a defensible reason not to put the CURRENT numbers in the main table
as a definitive Chen-versus-PROBES comparison. It is NOT evidence that Chen's
method cannot be compared, that its theorem is false, or that PROBES dominates
a correctly calibrated implementation.

## Primary Source Checked

Fan Chen, Jiachun Li, Alexander Rakhlin, and David Simchi-Levi,
*Beyond Covariance Matrix: The Statistical Complexity of Private Linear
Regression*, arXiv:2502.13115v2 (5 November 2025).

Checked the [saved paper](../../chen_information_weighted_p3_20261104/paper_v2.pdf)
directly, using PDF text and layout extraction, especially:

- Definitions 1-4, printed pages 5-6: bounded domain, Gaussian channel,
  alpha/beta range, replacement adjacency.
- Algorithm 4 and Proposition 5.2, page 15.
- Algorithm 5 and Theorem 5.3, page 16.
- Assumption 2 and Appendix F.1, page 55.
- Lemma F.2 and Proposition F.3, pages 56-57.
- Appendix F.3, equation (39) and Lemma F.4, pages 58-59.

The PDF SHA256 is recorded in [diagnosis.json](diagnosis.json). This is a
targeted algorithm/assumptions audit, not verification of every proof in the
80-page paper. No author-provided executable implementation was verified here.

## Verified Failure Mechanism

Algorithm 4 forms

$$
F_k=W_k^{1/2}(H_k+Z_k)W_k^{1/2}+\lambda W_k
    =W_k^{1/2}(H_k+Z_k+\lambda I)W_k^{1/2}.
$$

For positive-definite incoming $W_k$, congruence preserves inertia. Therefore
$F_k$ is positive definite exactly when $H_k+Z_k+\lambda I$ is positive
definite. The data moment $H_k$ is PSD, but the symmetric Gaussian $Z_k$ is
not. If its negative contribution exceeds the signal plus ridge in some
direction, the real positive-definite inverse square root required by the
next step does not exist.

The original 7,200 C=1 records were checked against their saved audit hashes.
All 2,374 failures have negative minimum eigenvalues, and all have strictly
positive minimum eigenvalues in the SAME-STATE counterfactual with only
their noise removed. This is not a rerun of noiseless training or a utility
comparison; incoming weights and data moments are held fixed.

| Failure location (zero-based stage) | Count |
| --- | ---: |
| spectral_0 | 1,874 |
| spectral_1 | 288 |
| spectral_2 | 135 |
| spectral_3 | 77 |
| Final regression | 0 |

There were 1,934 failures at epsilon1 and 440 at epsilon10, out of 3,600
attempts each. Failure eigenvalues range from -1.500060 to -0.000005841.
The smallest ratio of negative magnitude to machine-epsilon times dimension
times matrix spectral norm exceeds 1.30e10. This scale comparison is a
roundoff diagnostic, not a formal interval-arithmetic certificate. A 70-digit
eigensolve of the stored matrices independently confirms the weakest failure
and three Taxi examples. It is not a full 70-digit replay of training.

### Concrete Taxi Witness

For D2, p=6, epsilon1, original attempt 0:

- Total training rows: 1,000; first half: 500; each spectral batch: 125.
- Dimension including intercept: 7; gamma=18.800823; lambda=0.03162278.
- Per-entry symmetric Gaussian noise SD: 0.01728423.
- In the most negative direction of the first update:

$$
v^T H_0v+\lambda+v^TZ_0v
=0.00025347+0.03162278-0.04953249
=-0.01765625.
$$

Here $W_0=I$, so this is also the minimum eigenvalue of $F_0$.
The weighted moment has a zero-signal direction: in the first and fourth
spectral batches, normalized `mta_tax` equals the intercept exactly.
The p=6 batch ranks are 6,7,7,6 out of 7; p=5 also loses one rank in the
first/fourth batches. Other directions have weak signal as well.

This identifies why these DATA AND PARAMETERS are especially difficult.
It does not disqualify the paper's model: Chen explicitly studies potentially
ill-conditioned distributions, and sufficient regularization should protect
such directions under its stated good event.

## Paper-to-Code Check

| Component | Finding |
| --- | --- |
| Weighted moment and denominator in Algorithm 4 | Match [engine.py](../engine.py#L80). |
| Symmetric Gaussian noise scale | Matches sigma times B/(gamma N), with actual spectral batch N. |
| Spectral update | Matches [engine.py](../engine.py#L84). |
| `sym(F^(-1/2) W)` | Paper defines sym(A)=(A^T A)^(1/2), NOT (A+A^T)/2. Code uses sqrt(W F^(-1) W), the correct equivalent when F,W are PD. |
| Algorithm 5 moments and linear solve | Match; full second half retained, and its actual size used in the noise SD. |
| B and dimension | sqrt(p+1) correctly bounds the normalized training rows with intercept. It does not certify population support after data-derived normalization. |
| Unequal split/floor handling | Explicit finite-data convention for odd sizes; not a hidden removal of regression rows. Taxi is exactly divisible, so this cannot explain Taxi failures. |
| Constant C=1 | Our choice, NOT an author-certified constant or an established sufficient value. |
| Epsilon10 | Analytically calibrated extension beyond the paper's stated alpha in (0,1], NOT a verbatim paper instantiation. |
| Failure behavior | Code records failure. The displayed Algorithms 4-5 do not specify a fallback for an indefinite intermediate matrix. |

The old independent replay establishes implementation arithmetic and data
consistency. It does not establish theorem assumptions, sufficiently-large
constants, end-to-end privacy, or faithful reproduction of an author's code.

## The Parameter Problem

Proposition 5.2 requires

$$
\gamma\lambda\geq
C\,\sigma_{\alpha,\beta}B
\frac{\sqrt{d+\log(K/\delta_{\rm conf})}}{N},
$$

where $N$ is Algorithm 4's ACTUAL batch size. In Algorithm 5 this is
$N=\lfloor\lfloor T/2\rfloor/K\rfloor$, not $T/K$.

Our [configuration](../engine.py#L39) used

$$
\gamma=\frac{BK[\sigma\sqrt{d+\log(K/\delta_{\rm conf})}
+\log(K/\delta_{\rm conf})]}{T\lambda}.
$$

This is a chosen B-scaled interpretation of Appendix F.3 equation (39),
whose sufficiently-large constant was set to one. Absorbed factors, including
the half split, cannot be ignored when turning an asymptotic bound into an
exact numerical prescription. Constants in different statements need not
be numerically the same.

For Taxi p=6 epsilon1, our gamma*lambda=0.594534, while Proposition 5.2's
right-hand side is already 1.096318 if ITS constant is set to one. The ratio
is 0.542301. Thus this choice does not satisfy even that reference threshold,
let alone an unknown sufficiently-large constant. This is a SUFFICIENT
condition: failing it does not prove failure is necessary, and multiplying
gamma by two is not a demonstrated universal fix.

The more detailed proof is stricter still: Lemma F.2 uses

$$
\varepsilon_N=C_0\left[
\frac{B\log(dK/\delta_{\rm conf})}{(c-1)\gamma N}
+\frac{\sigma B\sqrt{d+\log(K/\delta_{\rm conf})}}{\gamma N}\right],
$$

and Proposition F.3 requires lambda >= ((c^2+1)/(c^2-1))*epsilon_N.
For c=1.1 that factor is approximately 10.524, and C0 is itself unspecified.
Neither requirement was numerically certified by setting C=1.

For exactly divisible T, our choice implies

$$
\frac{\mathrm{SD}(Z_{ij})}{\lambda}
=\frac{2\sigma}{\sigma\sqrt{d+\log(K/\delta_{\rm conf})}
+\log(K/\delta_{\rm conf})}.
$$

Consequently noise is not small relative to ridge simply because T grows:
both shrink together (sigma also changes logarithmically with the privacy
delta choice). Several weak directions and four required positive-definite
updates can make full-fit success extremely rare. Larger T can still improve
signal relative to ridge; this identity does not imply size never helps.

## Ambiguities in the Printed Paper

The displayed Theorem 5.3 on page 16 gives gamma proportional to
B*sigma*(sqrt(d)+log(1/delta))/T up to loglog factors, but the introduction
equation (5) and Section 5.1 describe gamma of order 1/(alpha*sqrt(T)).
With lambda=1/sqrt(T), Appendix F.3 equation (39) also requires gamma of
order 1/sqrt(T), not 1/T (with other parameters fixed up to logs).
These expressions are inconsistent as printed. It is reasonable to suspect
a typographical/scaling omission, but author clarification is needed.

The `theorem_leading` experiment copied a displayed leading expression and
set suppressed constants/log factors to one. That is NOT a verified
theorem-valid configuration. Its failures must not be used as evidence
against Theorem 5.3.

Other notation issues reinforce the need for care: Appendix F.1 uses U and
a denominator without 1+gamma||W phi|| and refers to Algorithm 13 while
purporting to prove Algorithm 4. The first noise statement in F.3 (page 59)
also does not literally match Algorithm 5's vector/matrix scales and B
factors. We followed the displayed Algorithms 4-5, not those mismatched
lines. These observations are not a disproof of the mathematical results.

Gaussian noise has unbounded support, so no finite ridge makes every possible
draw PD. A theorem can legitimately bound the bad event's probability; an
executable private mechanism must also specify what it returns on that event.
A fallback based only on already-private state can be post-processing, but
its full utility/privacy treatment must be stated. PSD repair is not
automatically a privacy violation; it is an algorithm modification here.

## What Justifies Deferring the Current Comparison

1. The finite-sample calibration has not been validated against the sufficient
   conditions or confirmed by the authors. Reporting these failures simply
   as performance of "Chen et al." risks misrepresenting their method.
2. Retry-until-success estimates E[RMSE | successful fit], not the original
   failure-inclusive experiment. It changes the output distribution and
   cannot retain a nominal single-attempt privacy claim without analysis.
   There is no universal rule that rejection sampling always spends a
   particular composed budget, but that budget/conditioning is unproved here.
3. Privacy conventions need alignment: this paper uses replacement adjacency
   and approximate DP; the PROBES manuscript uses add/remove adjacency and
   pure DP. Such methods CAN be compared once the conversion, privacy delta,
   preprocessing and reporting protocol are explicit. Merely sharing epsilon
   is insufficient. The existing benchmark already includes approximate-DP
   methods, so this difference alone is not an exclusion argument.
4. Theoretical targets differ: PROBES's current bound conditions on a fixed
   bounded dataset and its OLS solution; Chen studies a population
   information-weighted estimator with i.i.d. samples and a misspecification
   term in Appendix F.4. Do not compare the bounds as if their targets were
   identical. Empirical test RMSE is nevertheless a legitimate shared metric.

Reasons that are NOT defensible: "different algorithm", "ill-conditioned
data", "not exactly linear", "Gaussian instead of Laplace", or "it failed,
therefore our method is superior". Appendix F explicitly accommodates
misspecification; the data-dependent normalization/selection caveat also
affects the surrounding benchmark and is not uniquely a Chen problem.

### Suggested Explanation

> We do not use our present implementation of Chen et al.'s Algorithms 4-5
> as a definitive empirical baseline because its finite-sample parameters
> have not been validated against the paper's sufficient conditions. Our
> C=1 instantiation produces indefinite noisy spectral matrices, while the
> analysis requires sufficiently large, unspecified constants. In addition,
> the displayed gamma scaling differs from the appendix parameter regime.
> Retaining only successful runs would condition the evaluation on success
> and would not constitute a matched single-attempt privacy comparison.
> We therefore treat these runs as exploratory implementation diagnostics,
> not evidence of inferiority of Chen et al.'s method. A definitive comparison
> requires clarified calibration, explicit failure handling, and harmonized
> privacy conventions.

This supports deferring or qualifying THESE results, not permanently excluding
a relevant baseline or claiming that a reviewer request has been satisfied.
No wording above was inserted into the manuscript.

## Retry Status and Verification Scope

Slurm526453 ended FAILED with the intentional 2 GiB free-space guard after
02:12:21. No retry or cleanup was launched for this review. Saved progress
indicates 70/72 cells reached 100 successes. The incomplete cells are:

| Cell | Saved attempts | Saved successes |
| --- | ---: | ---: |
| Taxi p5 epsilon1 | 7,600,600 | 12 |
| Taxi p6 epsilon1 | 6,373,600 | 0 |

These retry counts are from saved progress records, not a fresh replay of
14 million attempts. The full success100 audit never ran because training
did not finish. All original 7,200 C=1 records, by contrast, were hash-checked
in this diagnostic and already independently replayed in the original audit.

Reproduce the new checks from this directory with the benchmark interpreter:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
../../probes_baseline_replication_20261103/.venv/bin/python -B -m unittest test_diagnose -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
../../probes_baseline_replication_20261103/.venv/bin/python -B diagnose.py --check
```

The interpreter has NumPy, mpmath and pypdf; pypdf was used for paper review,
not fitting. Two diagnostic tests and byte-exact rerun checks passed. Original
frozen inputs are unchanged. The script performs no optimizer updates and
does not repair, replace, or retune any experiment.