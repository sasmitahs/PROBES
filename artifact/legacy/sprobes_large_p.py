"""
sprobes_p15_p20_p24_cpu.py
==========================
CPU-only S-PROBES benchmark — no CuPy / GPU dependency.

Designs
  p=15 : S(2,4,16)  = AG(2,4)          (Proposition 2, Oruç & Atmaca 2009)
  p=20 : S(2,5,21)  = PG(2,4)          (projective plane over GF(4))
  p=24 : S(2,5,25)  = (25,5,1)-BIBD    (Theorem 2, Oruç & Atmaca 2009, q=5)

Methods per config
  OLS | S-PROBES | AdaSSP | DiffPrivLib | BinAgg
  Ada-PROBES skipped (3^p × 2 >> 200 k cell limit for p ≥ 11)

n           : 10,000 × p
ε grid      : {0.1, 1.0, 10.0}
MC iterations: 50 (default; override with --iters)

Parallelism (CPU-only)
  S-PROBES    — sprobes_mc_batch: all n_iters noise / Gram / eigvalsh / solve
                in ONE vectorised NumPy call; BLAS / LAPACK thread-pool handles
                actual core utilisation automatically (OMP_NUM_THREADS).
  Other methods — ThreadPoolExecutor; NumPy releases GIL during BLAS calls.
  Config-level  — --config-threads N to run N (p,ε) cells simultaneously.

Computations performed once per config (no duplication)
  Z = [1|X]          built once; reused by OLS, AdaSSP
  ZTZ = Z^T Z        precomputed once; passed to every AdaSSP MC iteration
  ZTy = Z^T y        precomputed once; passed to every AdaSSP MC iteration
  phi = compute_cells computed once; all S-PROBES MC draws add fresh noise
  T_A_flat           stored as model attr; no reshape inside the MC loop

Ridge regularisation rho
  rho = max_{k in diag_blocks} noise_std(Ŝ_{x_j²})
      = max_k  2^(k_d/2) · M/ε
  Derivation: Ŝ_{x_j²} sums 2^(k_d−1) iid Lap(0, M/ε) cell-noise terms →
  variance 2^k_d·(M/ε)² → std dev 2^(k_d/2)·M/ε.
  For k_d=4 blocks: rho = 4·M/ε  (≈2.83× the previous √2·M/ε heuristic).

Output
  Per-config table: RMSE mean and relative RMSE (vs OLS) in addition to MSE.
  CSV and pivot include all columns.
"""

# ── stdlib ────────────────────────────────────────────────────────────────────
import os, time, warnings, threading, argparse
from math      import sqrt, log
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── third-party ───────────────────────────────────────────────────────────────
import numpy  as np
import pandas as pd
from scipy.optimize import minimize, brentq
from scipy.stats    import norm

warnings.filterwarnings("ignore")

# ── optional packages ─────────────────────────────────────────────────────────
try:
    from binagg import dp_linear_regression as _binagg_fn
    _BINAGG = True
except ImportError:
    _BINAGG = False

try:
    from diffprivlib.mechanisms import Laplace, LaplaceFolded
    from diffprivlib.utils      import check_random_state
    import diffprivlib.models.linear_regression as _dplr_module
    _DPL = True
except ImportError:
    _DPL = False


# ══════════════════════════════════════════════════════════════════════════════
# GF(4) arithmetic  (used by AG(2,4) and PG(2,4) constructors)
# ══════════════════════════════════════════════════════════════════════════════
_GF4_ADD = [[0,1,2,3],[1,0,3,2],[2,3,0,1],[3,2,1,0]]
_GF4_MUL = [[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
_GF4_INV = [0, 1, 3, 2]

def _fa(x, y): return _GF4_ADD[x][y]
def _fm(x, y): return _GF4_MUL[x][y]

def _pg_canon(v):
    for i, x in enumerate(v):
        if x:
            s = _GF4_INV[x]
            return tuple(_fm(s, xi) for xi in v)
    return None


# ══════════════════════════════════════════════════════════════════════════════
# BIBD verification helper
# ══════════════════════════════════════════════════════════════════════════════
def _verify_bibd(lines, v, k, b):
    assert len(lines) == b and len(set(lines)) == b
    pair_cnt = {}
    for ln in lines:
        assert len(ln) == k
        for pr in combinations(ln, 2):
            pair_cnt[pr] = pair_cnt.get(pr, 0) + 1
    assert len(pair_cnt) == v*(v-1)//2
    assert all(c == 1 for c in pair_cnt.values())


# ══════════════════════════════════════════════════════════════════════════════
# Design 1 — AG(2,4) : S(2,4,16)  for p=15
# ══════════════════════════════════════════════════════════════════════════════
def build_ag24():
    def pt(a, b): return 4*a + b
    lines = []
    for c in range(4):
        lines.append(tuple(sorted(pt(c, b) for b in range(4))))
    for m in range(4):
        for d in range(4):
            lines.append(tuple(sorted(
                pt(a, _fa(_fm(m, a), d)) for a in range(4)
            )))
    _verify_bibd(lines, v=16, k=4, b=20)
    return lines


# ══════════════════════════════════════════════════════════════════════════════
# Design 2 — PG(2,4) : S(2,5,21)  for p=20
# ══════════════════════════════════════════════════════════════════════════════
def build_pg24():
    raw = set()
    for a in range(4):
        for b in range(4):
            for c in range(4):
                if (a, b, c) != (0, 0, 0):
                    raw.add(_pg_canon((a, b, c)))
    pts  = sorted(raw)
    pidx = {p: i for i, p in enumerate(pts)}
    lset = set()
    for u in range(4):
        for v in range(4):
            for w in range(4):
                if (u, v, w) == (0, 0, 0): continue
                ln = tuple(sorted(
                    pidx[pt] for pt in pts
                    if _fa(_fa(_fm(u, pt[0]), _fm(v, pt[1])), _fm(w, pt[2])) == 0
                ))
                if len(ln) == 5:
                    lset.add(ln)
    lines = sorted(lset)
    _verify_bibd(lines, v=21, k=5, b=21)
    return lines


# ══════════════════════════════════════════════════════════════════════════════
# Design 3 — MOLS (q²,q,1)-BIBD : S(2,5,25)  for p=24  [prime q]
# ══════════════════════════════════════════════════════════════════════════════
def build_mols_bibd_prime(q):
    """
    (q²,q,1)-BIBD via MOLS for prime q  (Oruç & Atmaca 2009, Theorem 1+2).
    fa(x,y) = ax+y mod q,  a=1…q−1.
    U[i] = {i·q,…,(i+1)·q−1}.  Two block families:
      (A) q diagonal U-blocks.
      (B) q² MOLS blocks: for each (r,c) in {0…q−1}², block =
          {(a−1)q + (ar+c)%q : a=1…q−1} ∪ {(q−1)q + r}.
    For p=q²−1: last point (index q²−1) = response y.
    """
    blocks = []
    for i in range(q):                                   # (A) diagonal
        blocks.append(tuple(range(i*q, (i+1)*q)))
    for r in range(q):                                   # (B) MOLS
        for c in range(q):
            blk = [(a-1)*q + (a*r + c) % q for a in range(1, q)]
            blk.append((q-1)*q + r)
            blocks.append(tuple(sorted(blk)))
    _verify_bibd(blocks, v=q*q, k=q, b=q*q+q)
    return blocks


# ══════════════════════════════════════════════════════════════════════════════
# Generalised S-PROBES Stage-1
# ══════════════════════════════════════════════════════════════════════════════
class SProbesGeneral:
    """
    S-PROBES for Steiner blocks of size k_s ∈ {3,4,5} and diagonal blocks
    of variable size k_d ∈ {1,2,3,4} (capturing x²_j second moments).

    Cell encoding (big-endian): bit m of cell index c =
        (c >> (k−1−m)) & 1

    Gram recovery
      ZZ = einsum('ijk,k->ij', T_A, φ)
      Zy = T_b @ φ

    Ridge rho = noise std of Ŝ_{x_j²}
      For a k_d-var diagonal block: 2^(k_d-1) cells contribute, each noise
      ~ Lap(0, M/ε).  Variance = 2^k_d·(M/ε)².  Std dev = 2^(k_d/2)·M/ε.
      rho = max over all diagonal blocks.

    DP guarantee
      ℓ1-sensitivity per sample = M = n_steiner + n_diag.
      Laplace(M/ε) per cell → ε-DP.
    """
    def __init__(self, p, steiner_blocks, diag_blocks):
        self.p              = p
        self.steiner_blocks = [tuple(b) for b in steiner_blocks]
        self.diag_blocks    = [tuple(b) for b in diag_blocks]
        self.n_steiner      = len(steiner_blocks)
        self.n_diag         = len(diag_blocks)
        self.M              = self.n_steiner + self.n_diag
        self.D_DIM          = p + 1

        self.k_s      = len(steiner_blocks[0])
        self.k_d_list = [len(b) for b in diag_blocks]
        self.C_s      = 2 ** self.k_s
        self.C_d_list = [2 ** k for k in self.k_d_list]

        self.N_S = self.n_steiner * self.C_s
        self.N_D = sum(self.C_d_list)
        self.N   = self.N_S + self.N_D

        self._doff = np.zeros(self.n_diag + 1, dtype=np.intp)
        for k in range(self.n_diag):
            self._doff[k + 1] = self._doff[k] + self.C_d_list[k]

        self._build_lookups()
        self._build_gram_maps()

        # Precompute flattened T_A for the batch matmul in sprobes_mc_batch.
        # Stored once here so the MC loop never needs to reshape.
        self.T_A_flat = self.T_A.reshape(self.D_DIM * self.D_DIM, self.N)

    def _si(self, ell, c): return ell * self.C_s + c
    def _di(self, k,   c): return self.N_S + int(self._doff[k]) + c

    def _build_lookups(self):
        p, k_s = self.p, self.k_s
        self.pair_to_block = {}
        self.var_to_blocks = {v: [] for v in range(p + 1)}
        for ell, blk in enumerate(self.steiner_blocks):
            blk = list(blk)
            for bp in range(k_s):
                self.var_to_blocks[blk[bp]].append((ell, bp))
            for i in range(k_s):
                for j in range(i + 1, k_s):
                    pr = (min(blk[i], blk[j]), max(blk[i], blk[j]))
                    self.pair_to_block[pr] = (ell, i, j)

    def _build_gram_maps(self):
        p, D, N, k_s = self.p, self.D_DIM, self.N, self.k_s
        T_A = np.zeros((D, D, N), dtype=np.float64)
        T_b = np.zeros((D, N),    dtype=np.float64)

        # 1. n̂ — IVW over diagonal blocks
        for k in range(self.n_diag):
            w = 1.0 / self.n_diag
            for c in range(self.C_d_list[k]):
                T_A[0, 0, self._di(k, c)] += w

        # 2. Ŝ_{x_j} — IVW over Steiner blocks containing j
        for j in range(p):
            bl = self.var_to_blocks[j]
            w  = 1.0 / len(bl)
            for ell, bp in bl:
                for c in range(self.C_s):
                    if (c >> (k_s-1-bp)) & 1:
                        T_A[0,   j+1, self._si(ell, c)] += w
                        T_A[j+1, 0,   self._si(ell, c)] += w

        # 3. Ŝ_{x_j²} — diagonal block containing j
        for k, blk in enumerate(self.diag_blocks):
            k_d = self.k_d_list[k]
            for pos, j in enumerate(blk):
                if j >= p: continue
                for c in range(self.C_d_list[k]):
                    if (c >> (k_d-1-pos)) & 1:
                        T_A[j+1, j+1, self._di(k, c)] = 1.0

        # 4. Ŝ_{x_j x_k} — unique Steiner block for pair (j,k), both < p
        for (j, k), (ell, bj, bk) in self.pair_to_block.items():
            if j < p and k < p:
                for c in range(self.C_s):
                    if ((c >> (k_s-1-bj)) & 1) and ((c >> (k_s-1-bk)) & 1):
                        T_A[j+1, k+1, self._si(ell, c)] = 1.0
                        T_A[k+1, j+1, self._si(ell, c)] = 1.0

        # 5. Ŝ_y — IVW over Steiner blocks containing y=p
        bl_y = self.var_to_blocks[p]
        wy   = 1.0 / len(bl_y)
        for ell, by in bl_y:
            for c in range(self.C_s):
                if (c >> (k_s-1-by)) & 1:
                    T_b[0, self._si(ell, c)] += wy

        # 6. Ŝ_{x_j y} — unique Steiner block containing (j, y=p)
        for j in range(p):
            pr       = (min(j, p), max(j, p))
            ell, bj, by = self.pair_to_block[pr]
            for c in range(self.C_s):
                if ((c >> (k_s-1-bj)) & 1) and ((c >> (k_s-1-by)) & 1):
                    T_b[j+1, self._si(ell, c)] = 1.0

        self.T_A = T_A
        self.T_b = T_b

    def compute_cells(self, X, y):
        """
        Exact cell counts φ  (fully vectorised over n samples).
        X : (n,p) ∈ [0,1];  y : (n,) ∈ [0,1].
        """
        n    = len(y)
        vals = np.concatenate([X, y[:, None]], axis=1)   # (n, p+1)
        phi  = np.zeros(self.N, dtype=np.float64)
        k_s, C_s = self.k_s, self.C_s
        cr   = np.arange(C_s, dtype=np.int64)

        for ell, blk in enumerate(self.steiner_blocks):
            v = vals[:, list(blk)]                        # (n, k_s)
            w = np.ones((n, C_s), dtype=np.float64)
            for m in range(k_s):
                bm = ((cr >> (k_s-1-m)) & 1).astype(np.float64)
                vm = v[:, m, None]
                w *= bm * vm + (1.0 - bm) * (1.0 - vm)
            base = self._si(ell, 0)
            phi[base: base + C_s] = w.sum(axis=0)

        for k, blk in enumerate(self.diag_blocks):
            k_d, C_d = self.k_d_list[k], self.C_d_list[k]
            sq   = X[:, list(blk)] ** 2                   # (n, k_d)
            cr_d = np.arange(C_d, dtype=np.int64)
            w    = np.ones((n, C_d), dtype=np.float64)
            for m in range(k_d):
                bm = ((cr_d >> (k_d-1-m)) & 1).astype(np.float64)
                sm = sq[:, m, None]
                w *= bm * sm + (1.0 - bm) * (1.0 - sm)
            base = self._di(k, 0)
            phi[base: base + C_d] = w.sum(axis=0)

        return phi

    def gram_from_cells(self, phi):
        return np.einsum('ijk,k->ij', self.T_A, phi), self.T_b @ phi

    def noisy_cells(self, phi_exact, epsilon):
        return phi_exact + np.random.laplace(0.0, self.M / epsilon, self.N)

    def ridge_solve(self, ZZ, Zy, rho):
        """Solve (ZZ − λI + ρI)β = Zy  with  λ = min(λ_min(ZZ), 0)."""
        lam = min(float(np.linalg.eigvalsh(ZZ).min()), 0.0)
        A   = ZZ + (-lam + rho) * np.eye(self.D_DIM)
        try:
            b = np.linalg.solve(A, Zy)
            return b if np.isfinite(b).all() else None
        except np.linalg.LinAlgError:
            return None

    def rho_ridge(self, epsilon):
        """
        Ridge parameter = noise std of Ŝ_{x_j²} from the noisiest diagonal block.

        For a k_d-var diagonal block, Ŝ_{x_j²} aggregates 2^(k_d-1) iid
        Lap(0, M/ε) noise terms → variance 2^k_d·(M/ε)² → std 2^(k_d/2)·M/ε.
        We take the maximum over all diagonal blocks.
        """
        scale = self.M / epsilon
        return max(sqrt(2.0 ** k_d) * scale for k_d in self.k_d_list)


# ══════════════════════════════════════════════════════════════════════════════
# Batch MC for S-PROBES  (pure NumPy; BLAS threads handle parallelism)
# ══════════════════════════════════════════════════════════════════════════════
def sprobes_mc_batch(model, phi_exact, epsilon, n_iters, true_beta):
    """
    All n_iters S-PROBES MC iterations in one vectorised NumPy call.

      Step 1  n_iters × N Laplace noise draws            (n_iters, N)
      Step 2  Batch Gram:  ZZ_b = (T_A_flat @ φ_b.T).T  (n_iters, D, D)
                           Zy_b = φ_b @ T_b.T            (n_iters, D)
      Step 3  Batched eigvalsh → ridge shift              (n_iters,)
      Step 4  Batched solve → β_b                        (n_iters, D)
      Step 5  MSE vs true_beta

    T_A_flat is precomputed once in SProbesGeneral.__init__ — no reshape here.
    """
    N, D  = model.N, model.D_DIM
    scale = float(model.M) / epsilon
    rho   = model.rho_ridge(epsilon)

    # Precomputed once at model-build time — use the stored flat view
    T_flat = model.T_A_flat    # (D², N)
    T_b    = model.T_b         # (D,  N)

    # Step 1 — batch Laplace noise
    noise = np.random.laplace(0.0, scale, size=(n_iters, N))
    phi_b = phi_exact[None, :] + noise                              # (B, N)

    # Step 2 — batch Gram (one matmul, one reshape)
    ZZ_b  = (T_flat @ phi_b.T).T.reshape(n_iters, D, D)            # (B, D, D)
    Zy_b  = phi_b @ T_b.T                                           # (B, D)

    # Step 3 — batched ridge regularisation
    lam_b = np.minimum(np.linalg.eigvalsh(ZZ_b)[:, 0], 0.0)        # (B,)
    eye   = np.eye(D, dtype=np.float64)
    A_b   = ZZ_b + (rho - lam_b)[:, None, None] * eye[None, :, :]  # (B,D,D)

    # Step 4 — batched solve (numpy ≥1.14 broadcasts over batch dim)
    try:
        beta_b = np.linalg.solve(A_b, Zy_b[:, :, None])[:, :, 0]   # (B, D)
    except Exception:
        beta_b = np.stack([np.linalg.solve(A_b[i], Zy_b[i])
                           for i in range(n_iters)])

    # Step 5 — MSE
    mse_b  = ((beta_b - true_beta[None, :]) ** 2).mean(axis=1)     # (B,)
    mse_np = np.asarray(mse_b, dtype=np.float64)
    mse_np[~np.isfinite(mse_np)] = np.nan
    return mse_np


# ══════════════════════════════════════════════════════════════════════════════
# Data generation
# ══════════════════════════════════════════════════════════════════════════════
def generate_data(n, p, intercept=0.2, noise_sd=0.03, seed=0):
    """Uniform [0,1] linear regression with explicit clip."""
    rng    = np.random.RandomState(seed)
    slopes = np.full(p, 0.6 / p)
    X      = np.clip(rng.uniform(0, 1, (n, p)), 0.0, 1.0)
    y      = np.clip(intercept + X @ slopes + noise_sd * rng.randn(n), 0.0, 1.0)
    return X, y, np.concatenate([[intercept], slopes])


# ══════════════════════════════════════════════════════════════════════════════
# OLS  (non-private baseline)
# ══════════════════════════════════════════════════════════════════════════════
def ols(Z, y):
    """OLS with prebuilt design matrix Z = [1|X]."""
    return np.linalg.lstsq(Z, y, rcond=None)[0]


# ══════════════════════════════════════════════════════════════════════════════
# AdaSSP  — Wang (2018) Algorithm 2
# ══════════════════════════════════════════════════════════════════════════════
def adassp(Z, y, epsilon, delta, BZ, BY=1.0, rho=0.05,
           ZTZ_pre=None, ZTy_pre=None):
    """
    AdaSSP Algorithm 2.  ZTZ_pre and ZTy_pre are Z^T Z and Z^T y
    precomputed once outside the MC loop — pass them to avoid recomputing
    the O(nd²) products in every iteration.
    """
    n, d = Z.shape
    if delta is None: delta = min(1e-6, 1.0 / n**2)
    eps3 = epsilon / 3.0
    lsd  = log(6.0 / delta)
    eta  = sqrt(d * lsd * log(2*d**2 / rho)) * BZ**2 / eps3

    # Use precomputed matrices if provided; compute only if missing
    ZTy = ZTy_pre if ZTy_pre is not None else Z.T @ y
    ZTZ = ZTZ_pre if ZTZ_pre is not None else Z.T @ Z

    lmin = float(np.linalg.eigvalsh(ZTZ)[0])
    ns_e = sqrt(lsd) * BZ**2 / eps3
    lmp  = max(lmin + ns_e * np.random.randn() - lsd * BZ**2 / eps3, 0.0)
    lam  = max(0.0, eta - lmp)

    ns_c  = sqrt(lsd) * BZ * BY / eps3
    ZTy_h = ZTy + ns_c * np.random.randn(d)

    ns_g  = sqrt(lsd) * BZ**2 / eps3
    W     = np.zeros((d, d))
    ti, tj = np.triu_indices(d)
    W[ti, tj] = np.random.randn(len(ti))
    W         = W + W.T - np.diag(np.diag(W))
    ZTZ_h = ZTZ + ns_g * W

    try:
        th = np.linalg.solve(ZTZ_h + lam * np.eye(d), ZTy_h)
        return th if np.isfinite(th).all() else None
    except np.linalg.LinAlgError:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# BinAgg  — Lin et al. (2025), μ-GDP via Dong et al. (2022) Cor. 2.13
# ══════════════════════════════════════════════════════════════════════════════
def _delta_gdp(mu, eps):
    return float(max(0.0,
        norm.cdf(-eps/mu + mu/2) - np.exp(eps)*norm.cdf(-eps/mu - mu/2)
    ))

def _mu_from_ed(eps, delta):
    return float(brentq(lambda mu: _delta_gdp(mu, eps) - delta, 1e-5, 100.0))

def binagg_linear(X, y, epsilon, delta):
    if not _BINAGG: return None
    n, p = X.shape
    try:
        mu = _mu_from_ed(epsilon, delta)
    except Exception:
        return None
    oc = np.ones(n) + np.random.uniform(-1e-4, 1e-4, n)
    try:
        res = _binagg_fn(np.column_stack([oc, X]), y,
                         x_bounds=[(0.999,1.001)] + [(0.0,1.0)]*p,
                         y_bounds=(0.0,1.0), mu=mu)
        c = res.coefficients
        return np.concatenate([[float(c[0])], np.ravel(c[1:])])
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# DiffPrivLib  — IBM functional mechanism + Cebere et al. (2026) diagonal fix
# ══════════════════════════════════════════════════════════════════════════════
def _proj_psd(M, floor=1e-6):
    M    = 0.5*(M+M.T)
    w, V = np.linalg.eigh(M)
    return (V * np.maximum(w, floor)) @ V.T


def _ibm_regr_obj(X, y, bX, by, epsilon, alpha, rng):
    if y.ndim == 1: y = y[:, None]
    nf, nt = X.shape[1], y.shape[1]
    le = epsilon / (1 + nt*nf + nf*(nf+1)//2)
    coefs = ((y**2).sum(0), np.einsum('ij,ik->jk',X,y), np.einsum('ij,ik->jk',X,X))

    def smm(yl,yu,xl,xu):
        cs=[yl*xl,yl*xu,yu*xl,yu*xu]; return max(cs)-min(cs)

    c0 = np.zeros(nt)
    for i in range(nt):
        s = max(abs(by[0][i]),abs(by[1][i]))**2
        c0[i] = LaplaceFolded(epsilon=le, sensitivity=s, lower=0,
                              upper=float('inf'), random_state=rng).randomise(coefs[0][i])
    c1 = np.zeros((nf, nt))
    for i in range(nt):
        for j in range(nf):
            s = smm(by[0][i],by[1][i],bX[0][j],bX[1][j])
            c1[j,i] = Laplace(epsilon=le,sensitivity=s,random_state=rng).randomise(coefs[1][j,i])
    c2 = np.zeros((nf, nf))
    for i in range(nf):
        s = max(abs(bX[0][i]),abs(bX[1][i]))**2      # Cebere fix
        c2[i,i] = LaplaceFolded(epsilon=le, sensitivity=s, lower=0,
                                upper=float('inf'), random_state=rng).randomise(coefs[2][i,i])
        for j in range(i+1, nf):
            s = smm(bX[0][i],bX[1][i],bX[0][j],bX[1][j])
            c2[i,j] = Laplace(epsilon=le,sensitivity=s,random_state=rng).randomise(coefs[2][i,j])
            c2[j,i] = c2[i,j]
    c2 = _proj_psd(c2)
    nc = (c0, c1, c2)

    def make_obj(idx):
        def inner(om):
            f  = nc[0][idx]
            f -= 2*np.dot(nc[1][:,idx], om)
            f += np.multiply(nc[2], np.tensordot(om,om,0)).sum()
            f += alpha*(om**2).sum()
            g  = -2*nc[1][:,idx] + 2*nc[2]@om + 2*om*alpha
            return f, g
        return inner
    return tuple(make_obj(i) for i in range(nt)), nc

if _DPL:
    _dplr_module._construct_regression_obj = _ibm_regr_obj


def diffprivlib_fn(X, y, epsilon):
    if not _DPL: return None
    X, y = np.asarray(X,float), np.asarray(y,float).ravel()
    n, p = X.shape
    bX   = (np.zeros(p), np.ones(p))
    by   = (np.array([0.0]), np.array([1.0]))
    try:
        rng     = check_random_state(None)
        ei_frac = 1.0/(p+1)
        pre     = _dplr_module._preprocess_data
        X2,y2,Xo,yo,_ = pre(X, y[:,None], fit_intercept=True,
                             bounds_X=bX, bounds_y=by,
                             epsilon=epsilon*ei_frac, copy=True, random_state=rng)
        bXc = (bX[0]-Xo, bX[1]-Xo)
        byc = (by[0]-yo, by[1]-yo)
        objs,_ = _ibm_regr_obj(X2, y2, bXc, byc,
                                epsilon=epsilon*(1-ei_frac), alpha=1e-3, rng=rng)
        coef = np.zeros(p)
        for i, ob in enumerate(objs):
            res  = minimize(ob, np.zeros(p), jac=True, method='L-BFGS-B')
            coef = res.x if np.isfinite(res.x).all() else np.zeros(p)
        intercept = float(yo.item() - float(Xo @ coef))
        beta = np.concatenate([[intercept], coef])
        return beta if np.isfinite(beta).all() else None
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# CPU-parallel MC for other methods
# ══════════════════════════════════════════════════════════════════════════════
def _mse(b, tb):
    if b is None: return np.nan
    b = np.asarray(b, float)
    return float(np.mean((b - tb)**2)) if np.isfinite(b).all() else np.nan


def other_methods_mc(X, y, epsilon, true_beta, n_iters, n_threads,
                     Z, BZ, ZTZ_pre, ZTy_pre):
    """
    Parallel MC for AdaSSP, DiffPrivLib, BinAgg.

    Z, BZ, ZTZ_pre, ZTy_pre must be precomputed by the caller (run_config)
    and are reused across all n_iters iterations — no duplicate O(nd²) work.
    ThreadPoolExecutor: NumPy / LAPACK release the GIL so threads use all cores.
    """
    n     = len(y)
    delta = min(1e-6, 1.0/n**2)
    out   = {m: np.full(n_iters, np.nan)
             for m in ('AdaSSP','DiffPrivLib','BinAgg')}

    def one(seed):
        np.random.seed(seed)
        return {
            'AdaSSP':     _mse(adassp(Z, y, epsilon, delta=delta, BZ=BZ, BY=1.0,
                                      ZTZ_pre=ZTZ_pre, ZTy_pre=ZTy_pre), true_beta),
            'DiffPrivLib':_mse(diffprivlib_fn(X, y, epsilon), true_beta),
            'BinAgg':     _mse(binagg_linear(X, y, epsilon, delta=delta), true_beta),
        }

    workers = max(1, min(n_threads, n_iters))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(one, i): i for i in range(n_iters)}
        for fut in as_completed(futs):
            i, res = futs[fut], fut.result()
            for m in out: out[m][i] = res[m]
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Single benchmark config  (p, n, ε)
# ══════════════════════════════════════════════════════════════════════════════
METHODS = ['OLS','S-PROBES','AdaSSP','DiffPrivLib','BinAgg']
_LOCK   = threading.Lock()


def run_config(model, p, n, eps, n_iters, n_threads, seed=42):
    """
    Run one (p, n, ε) config.

    Computations performed ONCE (no duplication):
      Z        = [1|X]       used by OLS and all AdaSSP iterations
      ZTZ_pre  = Z^T Z       precomputed; passed to every adassp() call
      ZTy_pre  = Z^T y       precomputed; passed to every adassp() call
      phi      = cell counts  precomputed; S-PROBES batch adds fresh noise
    """
    with _LOCK:
        print(f"\n[START] p={p}  n={n:,}  ε={eps:.4g}", flush=True)
    t0 = time.time()

    X, y, tb = generate_data(n, p, seed=seed)
    X, y     = np.clip(X, 0.0, 1.0), np.clip(y, 0.0, 1.0)

    # ── Design matrix and sufficient statistics — computed ONCE ───────────────
    Z   = np.column_stack([np.ones(n), X])   # shared by OLS and AdaSSP
    BZ  = sqrt(p + 1.0)
    ZTZ_pre = Z.T @ Z                        # O(nd²): done once, reused n_iters times
    ZTy_pre = Z.T @ y                        # O(nd):  done once, reused n_iters times

    # ── OLS (deterministic) ───────────────────────────────────────────────────
    ols_beta = ols(Z, y)                     # uses prebuilt Z
    ols_mse  = float(np.mean((ols_beta - tb)**2))
    ols_rmse = float(sqrt(ols_mse)) if ols_mse > 0 else 0.0

    # ── S-PROBES (batch): phi computed once, noise added inside batch ─────────
    phi    = model.compute_cells(X, y)
    sp_mse = sprobes_mc_batch(model, phi, eps, n_iters, tb)

    # ── Other methods: Z, ZTZ_pre, ZTy_pre passed in — no duplicate work ──────
    other  = other_methods_mc(X, y, eps, tb, n_iters, n_threads,
                              Z=Z, BZ=BZ, ZTZ_pre=ZTZ_pre, ZTy_pre=ZTy_pre)

    store = {
        'OLS':         np.full(n_iters, ols_mse),
        'S-PROBES':    sp_mse,
        'AdaSSP':      other['AdaSSP'],
        'DiffPrivLib': other['DiffPrivLib'],
        'BinAgg':      other['BinAgg'],
    }

    # ── Statistics ────────────────────────────────────────────────────────────
    rows = []
    for m in METHODS:
        v  = store[m]
        vf = v[np.isfinite(v)]
        if len(vf):
            rmse_m   = float(np.mean(np.sqrt(vf)))
            rel_rmse = rmse_m / ols_rmse if ols_rmse > 0 else np.nan
            rows.append(dict(
                p=p, n=n, epsilon=eps, method=m,
                n_valid   = int(len(vf)),
                mse_mean  = float(np.mean(vf)),
                mse_std   = float(np.std(vf, ddof=1)) if len(vf) > 1 else 0.0,
                rmse_mean = rmse_m,
                rel_rmse  = rel_rmse,
            ))
        else:
            rows.append(dict(p=p, n=n, epsilon=eps, method=m,
                             n_valid=0, mse_mean=np.nan, mse_std=np.nan,
                             rmse_mean=np.nan, rel_rmse=np.nan))

    df  = pd.DataFrame(rows)
    ela = time.time() - t0

    # ── Per-config table (RMSE mean + Rel RMSE + MSE mean) ───────────────────
    df_i = df.set_index('method').reindex(METHODS)
    with _LOCK:
        sep = '═' * 76
        print(f"\n{sep}")
        print(f"  p={p}  n={n:,}  ε={eps:.4g}  ({n_iters} MC iters, {ela:.1f}s)")
        print(f"  rho = {model.rho_ridge(eps):.4f}  (noise std of Ŝ_{{x²}}, "
              f"k_d_max={max(model.k_d_list)})")
        print(sep)
        hdr = (f"  {'Method':<14} {'Valid':>5} {'RMSE mean':>11} "
               f"{'Rel RMSE':>10} {'MSE mean':>12} {'MSE std':>12}")
        print(hdr)
        print(f"  {'-'*72}")
        for m in METHODS:
            r = df_i.loc[m]
            if r.n_valid:
                rel = f"{r.rel_rmse:>10.3f}" if np.isfinite(r.rel_rmse) else f"{'---':>10}"
                print(f"  {m:<14} {int(r.n_valid):>5}"
                      f" {r.rmse_mean:>11.6f} {rel}"
                      f" {r.mse_mean:>12.6f} {r.mse_std:>12.6f}")
            else:
                print(f"  {m:<14} {'(skipped / not installed)':>56}")

        priv = [m for m in METHODS[1:] if df_i.loc[m,'n_valid'] > 0]
        if priv:
            best  = df_i.loc[priv,'rmse_mean'].idxmin()
            brmse = df_i.loc[best,'rmse_mean']
            brel  = df_i.loc[best,'rel_rmse']
            print(f"\n  Best private: {best}  "
                  f"RMSE={brmse:.6f}  Rel RMSE={brel:.3f}×OLS")
        print(flush=True)

    # Drop per-config intermediates; keep only the summary rows.
    del X, y, tb, Z, BZ, ZTZ_pre, ZTy_pre, phi, sp_mse, other, store, ols_beta
    import gc
    gc.collect()

    return df


# ══════════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════════
def plot_results(full_df, out_dir='results'):
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not found — skipping plots"); return

    cmap = plt.cm.tab10(np.linspace(0, 1, len(METHODS)-1))
    mcol = {m: cmap[i] for i, m in enumerate(METHODS[1:])}

    for p in sorted(full_df['p'].unique()):
        sub = full_df[full_df['p'] == p]
        fig, ax = plt.subplots(figsize=(11, 6))
        ols_rmse = sub[sub['method']=='OLS']['rmse_mean'].mean()
        ax.axhline(ols_rmse, color='gray', ls=':', lw=1.5, label='OLS (baseline)')

        for m in METHODS[1:]:
            msub = sub[sub['method']==m]
            if msub.empty or msub['rmse_mean'].isna().all(): continue
            for n_val in sorted(msub['n'].unique()):
                curve = msub[msub['n']==n_val].sort_values('epsilon')
                if curve.empty: continue
                ax.plot(curve['epsilon'], curve['rmse_mean'],
                        marker='o', lw=2, ms=5, color=mcol[m],
                        ls='-' if n_val==min(msub['n'].unique()) else '--',
                        label=f"{m} (n={n_val:,})")

        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel("Privacy budget ε", fontsize=12)
        ax.set_ylabel("Mean RMSE (vs true β)", fontsize=12)
        ax.set_title(f"Private linear regression — p = {p}", fontsize=13)
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(fontsize=8, ncol=2, loc='best')
        fig.tight_layout()
        path = os.path.join(out_dir, f"rmse_vs_eps_p{p}.png")
        fig.savefig(path, dpi=150); plt.close(fig)
        print(f"  Plot: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
_DEFAULT_EPS   = [0.1, 1.0, 10.0]    # fixed typo from previous version
_DEFAULT_ITERS = 50
_DEFAULT_P     = [15, 20, 24]
_N_PER_P       = 10_000

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='S-PROBES CPU benchmark: p=15 (AG(2,4)), p=20 (PG(2,4)), p=24 (MOLS q=5)'
    )
    parser.add_argument('--iters',          type=int,   default=_DEFAULT_ITERS)
    parser.add_argument('--threads',        type=int,
                        default=max(1, min(64, os.cpu_count() or 4)))
    parser.add_argument('--eps',            type=float, nargs='+', default=_DEFAULT_EPS)
    parser.add_argument('--p',              type=int,   nargs='+', default=_DEFAULT_P)
    parser.add_argument('--config-threads', type=int,   default=1)
    parser.add_argument('--seed',           type=int,   default=42)
    parser.add_argument('--out',            type=str,   default='results')
    args = parser.parse_args()

    ncpu = os.cpu_count() or 1
    blas = os.environ.get('OMP_NUM_THREADS',
           os.environ.get('MKL_NUM_THREADS', f'auto ({ncpu})'))
    print('=' * 76)
    print('  S-PROBES CPU-only benchmark')
    print('  p=15 : S(2,4,16) = AG(2,4)        k_s=4, 16 cells/Steiner block')
    print('  p=20 : S(2,5,21) = PG(2,4)        k_s=5, 32 cells/Steiner block')
    print('  p=24 : S(2,5,25) = (25,5,1)-BIBD  k_s=5, 32 cells/Steiner block')
    print(f'  Methods   : {" | ".join(METHODS)}')
    print(f'  epsilon   : {args.eps}')
    print(f'  MC iters  : {args.iters}   threads: {args.threads}   BLAS: {blas}')
    print(f'  BinAgg    : {"available" if _BINAGG else "not installed (pip install binagg)"}')
    print(f'  DiffPrivL : {"available" if _DPL    else "not installed (pip install diffprivlib)"}')
    print(f'  rho formula: max_k_d 2^(k_d/2)·M/ε  [noise std of Ŝ_{{x²}}]')
    print('=' * 76)

    print('\nConstructing Steiner designs …', end='  ', flush=True)
    _ag24  = build_ag24()
    _pg24  = build_pg24()
    _s2525 = build_mols_bibd_prime(5)
    print('all verified ✓')

    diag_p15 = [(0,1,2,3),(4,5,6,7),(8,9,10,11),(12,13,14)]
    diag_p20 = [(0,1,2,3),(4,5,6,7),(8,9,10,11),(12,13,14,15),(16,17,18,19)]
    diag_p24 = [(0,1,2,3),(4,5,6,7),(8,9,10,11),(12,13,14,15),(16,17,18,19),(20,21,22,23)]

    models_map = {
        15: SProbesGeneral(15, _ag24,  diag_p15),
        20: SProbesGeneral(20, _pg24,  diag_p20),
        24: SProbesGeneral(24, _s2525, diag_p24),
    }

    print('\nDesign summary:')
    for p, m in models_map.items():
        print(f'  p={p:2d}: k_s={m.k_s}  Steiner={m.n_steiner}  diag={m.n_diag}  '
              f'M={m.M}  N={m.N}  D={m.D_DIM}  '
              f'rho@ε=1={m.rho_ridge(1.0):.2f}  '
              f'(old: {m.M*2**0.5:.2f})')

    configs = [
        (models_map[p], p, _N_PER_P*p, eps)
        for p   in args.p
        for eps in args.eps
        if p in models_map
    ]
    print(f'\nTotal configs: {len(configs)}')
    print('=' * 76, flush=True)

    os.makedirs(args.out, exist_ok=True)
    all_dfs = []

    if args.config_threads == 1:
        for model, p, n, eps in configs:
            all_dfs.append(run_config(model, p, n, eps, args.iters, args.threads, args.seed))
    else:
        ct = min(args.config_threads, len(configs))
        with ThreadPoolExecutor(max_workers=ct) as pool:
            futs = [pool.submit(run_config, model, p, n, eps,
                                args.iters, max(1, args.threads//ct), args.seed)
                    for model, p, n, eps in configs]
            for fut in as_completed(futs):
                all_dfs.append(fut.result())

    full = pd.concat(all_dfs, ignore_index=True)
    csv  = os.path.join(args.out, 'sprobes_p15_p20_p24_results.csv')
    full.to_csv(csv, index=False)
    print(f'\nResults → {csv}')

    # ── Grand summary: RMSE mean and Rel RMSE ────────────────────────────────
    print('\n── Grand summary (RMSE mean | Rel RMSE | MSE mean) ──')
    for metric, label in [('rmse_mean','RMSE mean'), ('rel_rmse','Rel RMSE'),
                           ('mse_mean', 'MSE mean')]:
        piv = full.pivot_table(
            index=['p','epsilon'], columns='method', values=metric,
        ).reindex(columns=METHODS)
        fmt = '{:.4f}' if metric == 'rmse_mean' else ('{:.3f}' if metric == 'rel_rmse' else '{:.6f}')
        print(f'\n{label}:')
        with pd.option_context('display.float_format', fmt.format,
                               'display.max_columns', 10, 'display.width', 130):
            print(piv.to_string())

    print('\nGenerating plots (RMSE vs ε) …')
    plot_results(full, out_dir=args.out)
    print('\nDone.')