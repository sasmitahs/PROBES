"""
sprobes_benchmark_p6_p8_p12.py
==============================
Monte Carlo benchmark (uniform [0,1] linear regression):

  p = 1..5  : OLS, Ada-PROBES, AdaSSP, DiffPrivLib, BinAgg
  p = 6,8,12: above + S-PROBES-Naive (Steiner designs)

Sample sizes n ∈ {2000p, 5000p, 10000p}; ε grid below.
"""

import os, time, warnings, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import log
import numpy as np
import pandas as pd
from scipy.optimize import minimize, brentq
from scipy.stats import norm
from scipy.special import comb

# diffprivlib 0.6.x imports DOUBLE/DTYPE from sklearn.tree._tree; sklearn 1.9+
# stopped exporting them from the compiled extension.
import sklearn.tree._tree as _sklearn_tree
if not hasattr(_sklearn_tree, "DOUBLE"):
    _sklearn_tree.DOUBLE = np.float64
    _sklearn_tree.DTYPE = np.float32

from diffprivlib.mechanisms import Laplace, LaplaceFolded
from diffprivlib.utils import check_random_state
import diffprivlib.models.linear_regression as _dplr_module

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Block definitions
# ──────────────────────────────────────────────────────────────────────────────

# p=6: Fano plane S(2,3,7) on points {0,...,6} with point 6 = y
FANO_BLOCKS_P6 = [
    (0, 1, 3), (1, 2, 4), (2, 3, 5), (3, 4, 6),
    (0, 4, 5), (1, 5, 6), (0, 2, 6),
]
DIAG_BLOCKS_P6 = [(0, 1), (2, 3), (4, 5)]

# p=8: AG(2,3)-style resolvable design on 9 points with point 8 = y
AG23_BLOCKS_P8 = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (1, 5, 6), (2, 3, 7),
    (0, 5, 7), (1, 3, 8), (2, 4, 6),
]
DIAG_BLOCKS_P8 = [(0, 1), (2, 3), (4, 5), (6, 7)]

# p=12: Cyclic STS(13) — base blocks {0,1,4} and {0,2,7} developed mod 13.
# 26 blocks, each pair appears once, each point in r=6 blocks. Point 12 = y.
def _build_sts13():
    base_blocks = [(0, 1, 4), (0, 2, 7)]
    blocks = set()
    for base in base_blocks:
        for shift in range(13):
            b = tuple(sorted((x + shift) % 13 for x in base))
            blocks.add(b)
    return sorted(blocks)

STS13_BLOCKS_P12 = _build_sts13()
DIAG_BLOCKS_P12  = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]


# ══════════════════════════════════════════════════════════════════════════════
# S-PROBES model (Stage-1 projection)
# ══════════════════════════════════════════════════════════════════════════════

class SProbesStage1:
    def __init__(self, p, steiner_blocks, diag_blocks):
        self.p              = p
        self.steiner_blocks = steiner_blocks
        self.diag_blocks    = diag_blocks
        self.n_steiner      = len(steiner_blocks)
        self.n_diag         = len(diag_blocks)
        self.M              = self.n_steiner + self.n_diag
        self.D_DIM          = p + 1
        self.N_S            = self.n_steiner * 8
        self.N_D            = self.n_diag    * 4
        self.N              = self.N_S + self.N_D
        self.k_d_list       = [len(b) for b in diag_blocks]
        self._build_lookups()
        self._build_gram_maps()
        self._build_consistency_projector()

    def _s_idx(self, ell, cell): return ell * 8 + cell
    def _d_idx(self, k,   cell): return self.N_S + k * 4 + cell

    def _build_lookups(self):
        p = self.p
        self.pair_to_block = {}
        for ell, (a, b, c) in enumerate(self.steiner_blocks):
            blk = [a, b, c]
            for i in range(3):
                for j in range(i + 1, 3):
                    pair = (min(blk[i], blk[j]), max(blk[i], blk[j]))
                    self.pair_to_block[pair] = (ell, i, j)
        self.var_to_blocks = {v: [] for v in range(p + 1)}
        for ell, (a, b, c) in enumerate(self.steiner_blocks):
            self.var_to_blocks[a].append((ell, 0))
            self.var_to_blocks[b].append((ell, 1))
            self.var_to_blocks[c].append((ell, 2))

    def _build_gram_maps(self):
        p, D, N = self.p, self.D_DIM, self.N
        T_A = np.zeros((D, D, N))
        T_b = np.zeros((D, N))

        # n̂ from diagonal blocks
        for k in range(self.n_diag):
            for cell in range(4):
                T_A[0, 0, self._d_idx(k, cell)] += 1.0 / self.n_diag

        # Ŝ_{xj} (linear moments) — IVW over Steiner blocks
        for j in range(p):
            bl = self.var_to_blocks[j]
            w  = 1.0 / len(bl)
            for (ell, bp) in bl:
                for cell in range(8):
                    bits = [(cell >> 2) & 1, (cell >> 1) & 1, cell & 1]
                    if bits[bp] == 1:
                        T_A[0,   j+1, self._s_idx(ell, cell)] += w
                        T_A[j+1, 0,   self._s_idx(ell, cell)] += w

        # Ŝ_{xj²} from diagonal blocks
        for k, (j1, j2) in enumerate(self.diag_blocks):
            T_A[j1+1, j1+1, self._d_idx(k, 2)] = 1.0
            T_A[j1+1, j1+1, self._d_idx(k, 3)] = 1.0
            T_A[j2+1, j2+1, self._d_idx(k, 1)] = 1.0
            T_A[j2+1, j2+1, self._d_idx(k, 3)] = 1.0

        # Ŝ_{xjxk} from unique Steiner block
        for (j, k), (ell, bj, bk) in self.pair_to_block.items():
            if j < p and k < p:
                for cell in range(8):
                    bits = [(cell >> 2) & 1, (cell >> 1) & 1, cell & 1]
                    if bits[bj] == 1 and bits[bk] == 1:
                        T_A[j+1, k+1, self._s_idx(ell, cell)] = 1.0
                        T_A[k+1, j+1, self._s_idx(ell, cell)] = 1.0

        # Ŝ_y (response mean) — IVW over Steiner blocks containing y
        bl_y = self.var_to_blocks[p]
        w_y  = 1.0 / len(bl_y)
        for (ell, bp) in bl_y:
            for cell in range(8):
                bits = [(cell >> 2) & 1, (cell >> 1) & 1, cell & 1]
                if bits[bp] == 1:
                    T_b[0, self._s_idx(ell, cell)] += w_y

        # Ŝ_{xjy} from unique Steiner block containing (xj, y)
        for j in range(p):
            pair = (min(j, p), max(j, p))
            ell, bj, by = self.pair_to_block[pair]
            for cell in range(8):
                bits = [(cell >> 2) & 1, (cell >> 1) & 1, cell & 1]
                if bits[bj] == 1 and bits[by] == 1:
                    T_b[j+1, self._s_idx(ell, cell)] = 1.0

        self.T_A = T_A
        self.T_b = T_b

    def _build_consistency_projector(self):
        N = self.N
        rows = []

        # (a) Steiner block total-mass contrasts vs B_0
        for ell in range(1, self.n_steiner):
            r = np.zeros(N)
            for cell in range(8):
                r[self._s_idx(ell, cell)] += 1.0
                r[self._s_idx(0,   cell)] -= 1.0
            rows.append(r)

        # (b) Diagonal block total-mass contrasts vs B_0
        for k in range(self.n_diag):
            r = np.zeros(N)
            for cell in range(4):
                r[self._d_idx(k, cell)] += 1.0
            for cell in range(8):
                r[self._s_idx(0, cell)] -= 1.0
            rows.append(r)

        # (c) Marginal-consistency for every variable (incl. y)
        for v in range(self.p + 1):
            bl = self.var_to_blocks[v]
            if len(bl) < 2:
                continue
            ell0, bp0 = bl[0]
            for (ell, bp) in bl[1:]:
                r = np.zeros(N)
                for cell in range(8):
                    bits = [(cell >> 2) & 1, (cell >> 1) & 1, cell & 1]
                    if bits[bp]  == 1: r[self._s_idx(ell,  cell)] += 1.0
                    if bits[bp0] == 1: r[self._s_idx(ell0, cell)] -= 1.0
                rows.append(r)

        C = np.array(rows)
        P = np.eye(N) - C.T @ np.linalg.pinv(C @ C.T) @ C
        self.C    = C
        self.P_eq = P

    def compute_cells(self, X, y):
        n    = len(y)
        vals = np.column_stack([X, y])
        phi  = np.zeros(self.N)
        for ell, (a, b, c) in enumerate(self.steiner_blocks):
            va, vb, vc = vals[:, a], vals[:, b], vals[:, c]
            base = self._s_idx(ell, 0)
            phi[base+0] = np.sum((1-va)*(1-vb)*(1-vc))
            phi[base+1] = np.sum((1-va)*(1-vb)* vc)
            phi[base+2] = np.sum((1-va)* vb   *(1-vc))
            phi[base+3] = np.sum((1-va)* vb   * vc)
            phi[base+4] = np.sum( va   *(1-vb)*(1-vc))
            phi[base+5] = np.sum( va   *(1-vb)* vc)
            phi[base+6] = np.sum( va   * vb   *(1-vc))
            phi[base+7] = np.sum( va   * vb   * vc)
        for k, (j1, j2) in enumerate(self.diag_blocks):
            a2 = X[:, j1] ** 2
            b2 = X[:, j2] ** 2
            base = self._d_idx(k, 0)
            phi[base+0] = np.sum((1-a2)*(1-b2))
            phi[base+1] = np.sum((1-a2)* b2)
            phi[base+2] = np.sum( a2   *(1-b2))
            phi[base+3] = np.sum( a2   * b2)
        return phi

    def noisy_cells(self, phi_exact, epsilon):
        scale = self.M / epsilon
        return phi_exact + np.random.laplace(0.0, scale, size=self.N)

    def gram_from_cells(self, phi):
        return (np.einsum('ijk,k->ij', self.T_A, phi),
                self.T_b @ phi)

    def ridge_solve(self, ZZ, Zy, rho):
        lam = min(float(np.linalg.eigvalsh(ZZ).min()), 0.0)
        A   = ZZ + (-lam + rho) * np.eye(self.D_DIM)
        try:
            b = np.linalg.solve(A, Zy)
            return b if np.isfinite(b).all() else None
        except np.linalg.LinAlgError:
            return None

    def rho_ridge(self, epsilon):
        """Ridge ρ = max_k 2^(k_d/2) · M/ε  (noise std of Ŝ_{x_j²})."""
        from math import sqrt
        scale = self.M / epsilon
        return max(sqrt(2.0 ** k_d) * scale for k_d in self.k_d_list)


# Pre-build models
sprobes_p6  = SProbesStage1(6,  FANO_BLOCKS_P6,   DIAG_BLOCKS_P6)
sprobes_p8  = SProbesStage1(8,  AG23_BLOCKS_P8,   DIAG_BLOCKS_P8)
sprobes_p12 = SProbesStage1(12, STS13_BLOCKS_P12, DIAG_BLOCKS_P12)


# ══════════════════════════════════════════════════════════════════════════════
# Bernstein Utilities (shared by Ada-PROBES)
# ══════════════════════════════════════════════════════════════════════════════

def _bernstein_1d(x, order=2):
    n = x.shape[0]
    B = np.zeros((n, order + 1))
    for k in range(order + 1):
        B[:, k] = comb(order, k) * (x**k) * ((1 - x)**(order - k))
    return B

def _w_mat(order=2):
    W = np.zeros((order + 1, order + 1))
    for m in range(order + 1):
        for k in range(m, order + 1):
            W[m, k] = comb(k, m) / comb(order, m)
    return W

def _tensor_cells(X, order=2):
    n, p = X.shape
    cells = np.ones((n, 1))
    for j in range(p):
        Bj    = _bernstein_1d(X[:, j], order)
        cells = (cells[:, :, None] * Bj[:, None, :]).reshape(n, -1)
    return cells

def _w_vec(alpha, W1d):
    w = np.array([1.0])
    for a in alpha:
        w = np.kron(w, W1d[a])
    return w


# ══════════════════════════════════════════════════════════════════════════════
# Cached PROBES context  —  faithful to Algorithm 1 of the PROBES paper
# ══════════════════════════════════════════════════════════════════════════════
#
# Paper's single-shot release (Algorithm 1, Step 2):
#   The JOINT vector [B_{k,y}; B_{k,ybar}] of size N = 2*3^p has
#   ℓ1-sensitivity = 1 (Lemma 2), so ONE Laplace(1/ε) release suffices for ε-DP.
#
# Bug in original code: A_c and B_c were noised SEPARATELY with Lap(1/ε) each.
#   By sequential composition that costs 2ε, not ε.
#   Per-cell variance (2/ε²) was identical, but the DP guarantee was wrong.
#
# Fix: concatenate [A_c; B_c] into one joint vector of size 2*3^p and add
#   ONE Lap(1/ε) draw.  The per-cell variance is still 2/ε² — no change to
#   the numerical values — but now the release is genuinely ε-DP.

class ProbesCache:
    def __init__(self, X, y, poly_degree=1):
        n, p = X.shape
        self.n, self.p, self.poly_degree = n, p, poly_degree
        order = 2 * poly_degree
        self.order = order

        # x-only tensor cells, shape (n, 3^p)
        cells = _tensor_cells(X, order)
        self.K = cells.shape[1]           # K = 3^p

        # Accumulate y-cells and ybar-cells separately (exact, no noise yet)
        self.A_c = cells.T @ y            # shape (K,) — B_{k,y}
        self.B_c = cells.T @ (1.0 - y)   # shape (K,) — B_{k,ybar}

        # Joint vector size = N = 2*K = 2*3^p  (matches paper's N = 3^p * 2)
        self.N_joint = 2 * self.K

        W1d = _w_mat(order)
        self.W1d = W1d
        D = p + 1
        self.D = D

        def feat_alpha(a, b):
            alpha = np.zeros(p, int)
            if a >= 1: alpha[a - 1] += 1
            if b >= 1: alpha[b - 1] += 1
            return alpha

        # Weight vectors for Gram recovery (unchanged — pure post-processing)
        self._zz_pairs   = []
        self._zy_entries = []
        for a in range(D):
            for b in range(a, D):
                w = _w_vec(feat_alpha(a, b), W1d)
                self._zz_pairs.append((a, b, w))
            self._zy_entries.append((a, _w_vec(feat_alpha(a, 0), W1d)))

    def sample_noise(self, epsilon):
        """
        Single-shot ε-DP release of the joint [A_c; B_c] vector.
        ONE Laplace(1/ε) draw over 2*3^p entries — ℓ1-sensitivity = 1.
        Returns (tA, tB) split back into y-cells and ybar-cells.
        """
        joint_noise = np.random.laplace(0.0, 1.0 / epsilon, size=self.N_joint)
        tA = self.A_c + joint_noise[:self.K]   # noisy B_{k,y}
        tB = self.B_c + joint_noise[self.K:]   # noisy B_{k,ybar}
        return tA, tB

    def assemble(self, tA, tB):
        """Recover Gram matrix ZZ and cross-product Zy from noisy cells."""
        tN = tA + tB    # tN_k = tBcell_{k,y} + tBcell_{k,ybar}
        D = self.D
        ZZ = np.zeros((D, D))
        Zy = np.zeros(D)
        # ZZ entry (a,b): uses tN (sum over both r)  — paper eq (est_x)
        for (a, b, w) in self._zz_pairs:
            v = float(w @ tN)
            ZZ[a, b] = ZZ[b, a] = v
        # Zy entry (a): uses tA only (r=y cells)     — paper eq (est_xy)
        for (a, w) in self._zy_entries:
            Zy[a] = float(w @ tA)
        return ZZ, Zy


# ══════════════════════════════════════════════════════════════════════════════
# Ada-PROBES / R-PROBES (cached) — paper Alg. probes + Alg. rprobes
# ══════════════════════════════════════════════════════════════════════════════
#
# Release: one Laplace(1/ε) draw on the joint Bernstein cell vector (ε-DP).
# Estimate:  θ̃ = (Â - λI + ρI)^{-1} b̂  with
#   λ = min(λ_min(Â), 0),
#   ρ = (2/ε) · (2d+1)^{(p-1)/2} · √(σ_{2,d}^2)  [linear d=1: ρ = (2/ε)·3^{(p-1)/2}].


def probes_rho(p, epsilon, poly_degree=1):
    """Analytical ρ from paper Eq. (rho); σ_{2,d}^2 = 1 for linear regression."""
    order = 2 * poly_degree
    sigma_2_d_sq = 1.0  # Bernstein variance factor at degree 2, order 2d (linear)
    return (2.0 / epsilon) * ((order + 1) ** ((p - 1) / 2.0)) * np.sqrt(sigma_2_d_sq)


def adaprobes_cached(cache, epsilon, poly_degree=1):
    """
    R-PROBES: single-shot ε-DP Bernstein release, then
    (Â - λI + ρI)^{-1} b̂  (post-processing of the release).
    """
    tA, tB = cache.sample_noise(epsilon)
    ZZ, Zy = cache.assemble(tA, tB)
    if not (np.isfinite(ZZ).all() and np.isfinite(Zy).all()):
        return None

    rho = probes_rho(cache.p, epsilon, poly_degree)
    lam = min(float(np.min(np.linalg.eigvalsh(ZZ))), 0.0)
    A_reg = ZZ - lam * np.eye(cache.D) + rho * np.eye(cache.D)
    try:
        b = np.linalg.solve(A_reg, Zy)
        return b if np.isfinite(b).all() else None
    except np.linalg.LinAlgError:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# AdaSSP  —  Wang (2018) Algorithm 2, arXiv:1803.02596
# ══════════════════════════════════════════════════════════════════════════════
#
# Design Z = [1 | X] on clipped [0,1] data (same geometry as OLS / PROBES).
# Row L2 bound: ||z_i||_2 <= sqrt(p+1) when |x_ij| <= 1 and intercept = 1.
# ε split three ways; Gaussian mechanisms with log(6/δ) calibration.


def prepare_adassp_design(X):
    """
    Build AdaSSP design Z = [1 | X] and row bound BZ = sqrt(p+1).
    X should already satisfy coordinate-wise bounds (e.g. clipped to [0, 1]).
    """
    X = np.asarray(X, float)
    n, p = X.shape
    Z = np.column_stack([np.ones(n), X])
    return Z, np.sqrt(p + 1.0)


def adassp(Z, y, epsilon, delta=None, BZ=None, BY=1.0, rho=0.05,
           ZTZ_pre=None, ZTy_pre=None):
    """
    AdaSSP (Algorithm 2).  Z is the n x (p+1) design [1 | X]; BZ = ||Z|| row bound.
    Returns beta in R^{p+1} matching OLS layout [intercept, slopes...].

    ZTZ_pre and ZTy_pre are Z^T Z and Z^T y precomputed once outside the MC loop.
    """
    Z = np.asarray(Z, float)
    y = np.asarray(y, float).ravel()
    n, d = Z.shape

    if BZ is None:
        BZ = np.sqrt(d)   # d = p+1; tight for coordinate-wise [0,1] features + intercept 1
    if delta is None:
        delta = min(1e-6, 1.0 / (n ** 2))

    eps_split = epsilon / 3.0
    lsd = log(6.0 / delta)

    eta = np.sqrt(d * lsd * log(2.0 * d**2 / rho)) * (BZ ** 2) / eps_split

    ZTy = ZTy_pre if ZTy_pre is not None else Z.T @ y
    ZTZ = ZTZ_pre if ZTZ_pre is not None else Z.T @ Z

    lambda_min_exact = float(np.linalg.eigvalsh(ZTZ)[0])
    noise_std_eig = np.sqrt(lsd) * (BZ ** 2) / eps_split
    lm_shift = lsd * (BZ ** 2) / eps_split
    lambda_min_private = max(
        lambda_min_exact + noise_std_eig * np.random.randn() - lm_shift,
        0.0,
    )
    lam = max(0.0, eta - lambda_min_private)

    noise_std_cross = np.sqrt(lsd) * BZ * BY / eps_split
    ZTy_hat = ZTy + noise_std_cross * np.random.randn(d)

    W = np.zeros((d, d))
    triu_i, triu_j = np.triu_indices(d)
    W[triu_i, triu_j] = np.random.randn(len(triu_i))
    W = W + W.T - np.diag(np.diag(W))
    noise_std_gram = np.sqrt(lsd) * (BZ ** 2) / eps_split
    ZTZ_hat = ZTZ + noise_std_gram * W

    try:
        theta = np.linalg.solve(ZTZ_hat + lam * np.eye(d), ZTy_hat)
        return theta if np.isfinite(theta).all() else None
    except np.linalg.LinAlgError:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# BinAgg  —  Lin et al. (2025), arXiv:2510.16974; μ-GDP via Corollary 2.13
# ══════════════════════════════════════════════════════════════════════════════
#
# (ε,δ)-DP ⟺ μ-GDP (Dong et al. 2022, Prop. 2.1(i) / Cor. 2.13):
#   δ(ε) = Φ(-ε/μ + μ/2) - e^ε Φ(-ε/μ - μ/2)
# Invert numerically for μ, then call dp_linear_regression(..., mu=μ).


_BINAGG_AVAILABLE = False
dp_linear_regression = None


def _refresh_binagg_import():
    """Re-attempt binagg import (e.g. after sys.path is updated in a notebook)."""
    global _BINAGG_AVAILABLE, dp_linear_regression
    try:
        from binagg import dp_linear_regression as _dplr
        dp_linear_regression = _dplr
        _BINAGG_AVAILABLE = True
    except ImportError:
        dp_linear_regression = None
        _BINAGG_AVAILABLE = False


_refresh_binagg_import()


def delta_from_gdp(mu, eps):
    """δ(ε) for a μ-GDP mechanism (Corollary 2.13, Dong et al. 2022)."""
    if mu <= 0 or eps < 0:
        raise ValueError("mu must be positive and eps non-negative")
    return float(max(
        0.0,
        norm.cdf(-eps / mu + mu / 2.0)
        - np.exp(eps) * norm.cdf(-eps / mu - mu / 2.0),
    ))


def mu_from_eps_delta(eps, delta, mu_range=(1e-5, 100.0)):
    """Find μ so μ-GDP implies (ε,δ)-DP via Prop. 2.1(i)."""
    if eps <= 0 or not (0.0 < delta < 1.0):
        raise ValueError("need eps > 0 and 0 < delta < 1")
    return float(brentq(lambda mu: delta_from_gdp(mu, eps) - delta, *mu_range))


def binagg_linear(X, y, epsilon, delta=None):
    """
    BinAgg private linear regression (Gaussian DP).
    Bounds: intercept ∈ [0.999,1.001], x_j ∈ [0,1], y ∈ [0,1].
    """
    if not _BINAGG_AVAILABLE:
        _refresh_binagg_import()
    if not _BINAGG_AVAILABLE:
        return None
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    n, p = X.shape
    if delta is None:
        delta = min(1e-6, 1.0 / (n ** 2))
    try:
        mu = mu_from_eps_delta(epsilon, delta)
    except (ValueError, RuntimeError):
        return None
    oc = np.ones(n) + np.random.uniform(-1e-4, 1e-4, n)
    try:
        res = dp_linear_regression(
            np.column_stack([oc, X]), y,
            x_bounds=[(0.999, 1.001)] + [(0.0, 1.0)] * p,
            y_bounds=(0.0, 1.0),
            mu=mu,
        )
        c = res.coefficients
        return np.concatenate([[float(c[0])], np.ravel(c[1:])])
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# DiffPrivLib  —  IBM functional mechanism (Zhang et al., 2012, VLDB)
# ══════════════════════════════════════════════════════════════════════════════
#
# Uses diffprivlib.models.LinearRegression (not a custom Gram-matrix shortcut).
# Cebere et al. (2026, arXiv:2602.17454) found a sensitivity bug in IBM's
# _construct_regression_obj: diagonal x_j^2 terms used bounds_X[0][i] twice
# instead of (bounds_X[0][i], bounds_X[1][i]).  For public bounds [0,1] this
# sets sensitivity to 0 and breaks the DP guarantee.  We patch that line below.


def _construct_regression_obj_fixed(X, y, bounds_X, bounds_y, epsilon, alpha, random_state):
    """IBM _construct_regression_obj with Cebere et al. diagonal-sensitivity fix."""
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    n_features = X.shape[1]
    n_targets = y.shape[1]

    local_epsilon = epsilon / (1 + n_targets * n_features + n_features * (n_features + 1) / 2)
    coefs = ((y ** 2).sum(axis=0), np.einsum('ij,ik->jk', X, y), np.einsum('ij,ik', X, X))

    del X, y

    def get_max_sensitivity(y_lower, y_upper, x_lower, x_upper):
        corners = [y_lower * x_lower, y_lower * x_upper, y_upper * x_lower, y_upper * x_upper]
        return np.max(corners) - np.min(corners)

    mono_coef_0 = np.zeros(n_targets)
    for i in range(n_targets):
        sensitivity = np.abs([bounds_y[0][i], bounds_y[1][i]]).max() ** 2
        mech = LaplaceFolded(epsilon=local_epsilon, sensitivity=sensitivity, lower=0, upper=float("inf"),
                             random_state=random_state)
        mono_coef_0[i] = mech.randomise(coefs[0][i])

    mono_coef_1 = np.zeros((n_features, n_targets))
    for i in range(n_targets):
        for j in range(n_features):
            sensitivity = get_max_sensitivity(bounds_y[0][i], bounds_y[1][i], bounds_X[0][j], bounds_X[1][j])
            mech = Laplace(epsilon=local_epsilon, sensitivity=sensitivity, random_state=random_state)
            mono_coef_1[j, i] = mech.randomise(coefs[1][j, i])

    mono_coef_2 = np.zeros((n_features, n_features))
    for i in range(n_features):
        # FIX (Cebere et al. 2026): was bounds_X[0][i] twice → sensitivity 0 on [0,1]
        sensitivity = np.max(np.abs([bounds_X[0][i], bounds_X[1][i]])) ** 2
        mech = LaplaceFolded(epsilon=local_epsilon, sensitivity=sensitivity, lower=0, upper=float("inf"),
                             random_state=random_state)
        mono_coef_2[i, i] = mech.randomise(coefs[2][i, i])

        for j in range(i + 1, n_features):
            sensitivity = get_max_sensitivity(bounds_X[0][i], bounds_X[1][i], bounds_X[0][j], bounds_X[1][j])
            mech = Laplace(epsilon=local_epsilon, sensitivity=sensitivity, random_state=random_state)
            mono_coef_2[i, j] = mech.randomise(coefs[2][i, j])
            mono_coef_2[j, i] = mono_coef_2[i, j]

    del coefs
    # Post-processing: project noisy x^Tx block to PSD so the private objective stays convex.
    mono_coef_2 = _project_psd(mono_coef_2)
    noisy_coefs = (mono_coef_0, mono_coef_1, mono_coef_2)

    def obj(idx):
        def inner_obj(omega):
            func = noisy_coefs[0][idx]
            func -= 2 * np.dot(noisy_coefs[1][:, idx], omega)
            func += np.multiply(noisy_coefs[2], np.tensordot(omega, omega, axes=0)).sum()
            func += alpha * (omega ** 2).sum()
            grad = - 2 * noisy_coefs[1][:, idx] + 2 * np.matmul(noisy_coefs[2], omega) + 2 * omega * alpha
            return func, grad
        return inner_obj

    return tuple(obj(i) for i in range(n_targets)), noisy_coefs


def _project_psd(M, eig_floor=1e-6):
    """Nearest PSD matrix (post-processing of already-private coefficients)."""
    M = 0.5 * (M + M.T)
    w, V = np.linalg.eigh(M)
    w = np.maximum(w, eig_floor)
    return (V * w) @ V.T


# Patch IBM module so any direct LinearRegression.fit also gets the Cebere fix + PSD projection.
_dplr_module._construct_regression_obj = _construct_regression_obj_fixed


def _diffprivlib_fit(X, y, epsilon, bounds_X, bounds_y, fit_intercept=True,
                     alpha=1e-3, random_state=None):
    """
    IBM LinearRegression.fit logic with stable optimization (ridge + PSD Hessian).
    """
    random_state = check_random_state(random_state)
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    n_features = X.shape[1]
    n_targets = y.shape[1]
    epsilon_intercept_scale = 1.0 / (n_features + 1) if fit_intercept else 0.0

    preprocess = _dplr_module._preprocess_data
    X, y, X_offset, y_offset, X_scale = preprocess(
        X, y, fit_intercept=fit_intercept,
        bounds_X=bounds_X, bounds_y=bounds_y,
        epsilon=epsilon * epsilon_intercept_scale,
        copy=True, random_state=random_state,
    )

    bounds_X_c = (bounds_X[0] - X_offset, bounds_X[1] - X_offset)
    bounds_y_c = (bounds_y[0] - y_offset, bounds_y[1] - y_offset)

    objs, _ = _construct_regression_obj_fixed(
        X, y, bounds_X_c, bounds_y_c,
        epsilon=epsilon * (1.0 - epsilon_intercept_scale),
        alpha=alpha,
        random_state=random_state,
    )

    coef = np.zeros((n_features, n_targets))
    for i, obj in enumerate(objs):
        opt = minimize(obj, np.zeros(n_features), jac=True, method="L-BFGS-B")
        x = opt.x if np.isfinite(opt.x).all() else np.zeros(n_features)
        coef[:, i] = x

    coef = np.ravel(coef) if n_targets == 1 else coef.T
    # y_offset is shape (1,) after preprocess when n_targets == 1
    intercept = float(np.ravel(y_offset - X_offset @ coef)[0])
    return intercept, coef


def diffprivlib(X, y, epsilon, bounds_X=None, bounds_y=None, fit_intercept=True):
    """
    IBM DiffPrivLib linear regression (functional mechanism).
    Public bounds are required (no data-dependent bound leakage).
    Returns beta = [intercept, coef_1, ..., coef_p] to match OLS / AdaSSP layout.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    n, p = X.shape

    if bounds_X is None:
        bounds_X_arr = (np.zeros(p), np.ones(p))
    else:
        lo = np.atleast_1d(np.asarray(bounds_X[0], float))
        hi = np.atleast_1d(np.asarray(bounds_X[1], float))
        bounds_X_arr = (
            np.repeat(lo, p) if lo.size == 1 else lo,
            np.repeat(hi, p) if hi.size == 1 else hi,
        )
    if bounds_y is None:
        bounds_y_arr = (0.0, 1.0)
    else:
        bounds_y_arr = (float(bounds_y[0]), float(bounds_y[1]))

    try:
        intercept, coef = _diffprivlib_fit(
            X, y, epsilon,
            bounds_X=bounds_X_arr,
            bounds_y=bounds_y_arr,
            fit_intercept=fit_intercept,
            alpha=1e-3,
        )
    except Exception:
        return None

    if fit_intercept:
        beta = np.concatenate([[intercept], np.ravel(coef)])
    else:
        beta = np.ravel(coef)

    return beta if np.isfinite(beta).all() else None


# ══════════════════════════════════════════════════════════════════════════════
# OLS
# ══════════════════════════════════════════════════════════════════════════════

def ols(X, y):
    Z = np.column_stack([np.ones(len(y)), X])
    return np.linalg.lstsq(Z, y, rcond=None)[0]


# ══════════════════════════════════════════════════════════════════════════════
# Data generation
# ══════════════════════════════════════════════════════════════════════════════

def generate_data(n, p, intercept=0.2, noise_sd=0.03, seed=0):
    """
    Generate data with EXPLICIT coordinate-wise clipping to [0,1].

    Required for all methods:
      - S-PROBES / Ada-PROBES : cells defined on [0,1]-valued features/response.
      - AdaSSP    : Wang Alg. 2 on Z = [1 | X], BZ = sqrt(p+1), same [0,1] X as OLS.
      - DiffPrivLib: IBM functional mechanism; public bounds [0,1].
      - BinAgg    : μ-GDP via Cor. 2.13 (Dong et al. 2022), δ = min(10⁻⁶,1/n²).

    BX=1, BY=1 are PUBLIC domain constants — no privacy budget is spent.
    """
    rng    = np.random.RandomState(seed)
    slopes = np.full(p, 0.6 / p)
    X_raw  = rng.uniform(0, 1, (n, p))
    y_raw  = intercept + X_raw @ slopes + noise_sd * rng.randn(n)
    # Explicit coordinate-wise clip — establishes public domain bounds
    X = np.clip(X_raw, 0.0, 1.0)   # each x_ij in [0,1]
    y = np.clip(y_raw, 0.0, 1.0)   # y_i in [0,1]
    return X, y, np.concatenate([[intercept], slopes])


# ══════════════════════════════════════════════════════════════════════════════
# METHODS
# ══════════════════════════════════════════════════════════════════════════════

METHODS_LOW_P = ['OLS', 'Ada-PROBES', 'AdaSSP', 'DiffPrivLib', 'BinAgg']
METHODS_STEINER_P = ['OLS', 'Ada-PROBES', 'S-PROBES-Naive', 'AdaSSP', 'DiffPrivLib', 'BinAgg']

P_LOW = [1, 2, 3, 4, 5]
P_STEINER = [6, 8, 12]
P_ALL = P_LOW + P_STEINER

CELL_LIMIT = 200_000  # Ada-PROBES skipped when 3^p * 2 cells exceeds this

# Monte Carlo iterations per config run in parallel (numpy releases the GIL).
# Override: PROBES_N_THREADS=8 python3 sprobes_benchmark_p6_p8_p12.py
def _default_n_threads():
    env = os.environ.get("PROBES_N_THREADS")
    if env is not None:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return max(1, min(32, os.cpu_count() or 4))


N_THREADS = _default_n_threads()


def active_methods(p, use_sprobes):
    return METHODS_STEINER_P if use_sprobes else METHODS_LOW_P


def run_one_iter(X, y, p, epsilon, true_beta, seed,
                 model=None, phi_exact=None,
                 run_adaprobes=True,
                 probes_cache=None, ols_beta=None,
                 Z_adassp=None, BZ_adassp=None):
    np.random.seed(seed)
    use_sprobes = model is not None
    rho_sp = model.rho_ridge(epsilon) if use_sprobes else None

    # ── Defensive coordinate-wise clip ────────────────────────────────────────
    # Guarantees the public domain bounds BX=1, BY=1 hold for every method.
    # generate_data already clips, but re-clipping here is a no-op on clean data
    # and a safety net if this function is ever called with external data.
    #   AdaSSP    : Z = [1 | X] on [0,1] clipped features, BZ = sqrt(p+1)
    #   DiffPrivLib: IBM functional mechanism; public bounds [0,1] on X and y
    #   S-PROBES  : cell counts require x_j, y in [0,1]
    #   Ada-PROBES: Bernstein basis defined on [0,1]
    X = np.clip(X, 0.0, 1.0)
    y = np.clip(y, 0.0, 1.0)
    # ──────────────────────────────────────────────────────────────────────────

    results = {}

    def mse(b):
        if b is None or not np.isfinite(b).all(): return np.nan
        return float(np.mean((b - true_beta)**2))

    # OLS (deterministic given X,y; reuse if precomputed)
    if ols_beta is None:
        ols_beta = ols(X, y)
    results['OLS'] = mse(ols_beta)

    # Ada-PROBES / R-PROBES (paper: full-ε release + (Â - λI + ρI)^{-1} b̂)
    if run_adaprobes:
        if probes_cache is not None:
            results['Ada-PROBES'] = mse(adaprobes_cached(probes_cache, epsilon))
        else:
            results['Ada-PROBES'] = np.nan
    else:
        results['Ada-PROBES'] = np.nan

    # S-PROBES-Naive (Steiner designs: p = 6, 8, 12 only)
    if use_sprobes:
        phi_n = model.noisy_cells(phi_exact, epsilon)
        ZZ, Zy = model.gram_from_cells(phi_n)
        if np.isfinite(ZZ).all() and np.isfinite(Zy).all():
            results['S-PROBES-Naive'] = mse(model.ridge_solve(ZZ, Zy, rho_sp))
        else:
            results['S-PROBES-Naive'] = np.nan

    # AdaSSP — Wang Algorithm 2 on Z = [1 | X] (same design geometry as OLS)
    if Z_adassp is None or BZ_adassp is None:
        Z_adassp, BZ_adassp = prepare_adassp_design(X)
    results['AdaSSP'] = mse(adassp(
        Z_adassp, y, epsilon,
        delta=min(1e-6, 1.0 / len(y) ** 2),
        BZ=BZ_adassp, BY=1.0,
    ))

    # DiffPrivLib — IBM functional mechanism; public bounds (0,1) for X and y
    results['DiffPrivLib'] = mse(diffprivlib(X, y, epsilon,
                                             bounds_X=(0, 1), bounds_y=(0, 1)))

    # BinAgg — μ-GDP (Cor. 2.13 conversion)
    results['BinAgg'] = mse(binagg_linear(
        X, y, epsilon, delta=min(1e-6, 1.0 / len(y) ** 2)))

    return results


def _mc_chunk(it_start, it_end, X, y, p, epsilon, true_beta, base_seed, model,
              phi_exact, run_adaprobes, probes_cache, ols_beta,
              Z_adassp, BZ_adassp):
    """Run a contiguous block of Monte Carlo draws (one task per thread)."""
    out = []
    for it in range(it_start, it_end):
        out.append((
            it,
            run_one_iter(
                X, y, p, epsilon, true_beta,
                seed=base_seed + it + 1,
                model=model, phi_exact=phi_exact,
                run_adaprobes=run_adaprobes,
                probes_cache=probes_cache,
                ols_beta=ols_beta,
                Z_adassp=Z_adassp, BZ_adassp=BZ_adassp,
            ),
        ))
    return out


def run_experiment(p, n, epsilon, model=None, n_iters=1000, base_seed=0,
                   n_threads=None):
    X, y, true_beta = generate_data(n, p, seed=base_seed)

    # Ensure coordinate-wise bounds hold before building any cache.
    # generate_data already clips; this makes the contract explicit here too.
    X = np.clip(X, 0.0, 1.0)
    y = np.clip(y, 0.0, 1.0)

    phi_exact = model.compute_cells(X, y) if model is not None else None

    # AdaSSP: Z = [1 | X] with public coordinate bounds (no row normalization)
    Z_adassp, BZ_adassp = prepare_adassp_design(X)

    cell_count = (3 ** p) * 2
    run_adaprobes = cell_count <= CELL_LIMIT

    probes_cache = ProbesCache(X, y) if run_adaprobes else None
    ols_beta     = ols(X, y)

    methods = active_methods(p, model is not None)
    store = {m: np.full(n_iters, np.nan) for m in methods}

    workers = n_threads if n_threads is not None else N_THREADS
    workers = max(1, min(workers, n_iters))

    if workers == 1:
        chunk_results = _mc_chunk(
            0, n_iters, X, y, p, epsilon, true_beta, base_seed, model, phi_exact,
            run_adaprobes, probes_cache, ols_beta,
            Z_adassp, BZ_adassp,
        )
        for it, res in chunk_results:
            for m in methods:
                store[m][it] = res.get(m, np.nan)
    else:
        chunk_size = (n_iters + workers - 1) // workers
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = []
            for w in range(workers):
                it0 = w * chunk_size
                it1 = min(n_iters, it0 + chunk_size)
                if it0 >= it1:
                    continue
                futures.append(pool.submit(
                    _mc_chunk,
                    it0, it1, X, y, p, epsilon, true_beta, base_seed, model,
                    phi_exact, run_adaprobes, probes_cache, ols_beta,
                    Z_adassp, BZ_adassp,
                ))
            for fut in as_completed(futures):
                for it, res in fut.result():
                    for m in methods:
                        store[m][it] = res.get(m, np.nan)

    return store, true_beta, run_adaprobes


def summarise(store, n_iters, methods):
    rows = []
    for method in methods:
        vals = store[method]
        v = vals[np.isfinite(vals)]
        if len(v) == 0:
            rows.append(dict(method=method, n_valid=0,
                             mse_mean=np.nan, mse_var=np.nan,
                             mse_std=np.nan,  rmse_mean=np.nan))
        else:
            rows.append(dict(
                method    = method,
                n_valid   = len(v),
                mse_mean  = float(np.mean(v)),
                mse_var   = float(np.var(v,  ddof=1)),
                mse_std   = float(np.std(v,  ddof=1)),
                rmse_mean = float(np.mean(np.sqrt(v))),
            ))
    return pd.DataFrame(rows).set_index('method').reindex(methods)


def print_summary(df, label, n_iters, methods):
    print(f"\n{'═'*80}")
    print(f"  {label}   ({n_iters} iterations, data fixed — only Laplace noise varies)")
    print(f"{'═'*80}")
    hdr = (f"  {'Method':<20} {'Valid':>6} {'MSE mean':>12} "
           f"{'MSE var':>14} {'MSE std':>12} {'RMSE mean':>12}")
    print(hdr)
    print(f"  {'-'*76}")
    for m in methods:
        r = df.loc[m]
        if r.n_valid == 0:
            print(f"  {m:<20} {'(skipped)':>50}")
        else:
            print(f"  {m:<20} {int(r.n_valid):>6} "
                  f"{r.mse_mean:>12.6f} {r.mse_var:>14.8f} "
                  f"{r.mse_std:>12.6f} {r.rmse_mean:>12.6f}")

    priv_valid = [m for m in methods
                  if m != 'OLS' and df.loc[m, 'n_valid'] > 0]
    if priv_valid:
        best = df.loc[priv_valid, 'mse_mean'].idxmin()
        ols_mse  = df.loc['OLS', 'mse_mean']
        best_mse = df.loc[best, 'mse_mean']
        print(f"\n  Best private method: {best}  (MSE={best_mse:.6f}, "
              f"overhead vs OLS = {(best_mse/ols_mse - 1)*100:+.1f}%)")

    if 'S-PROBES-Naive' in methods and 'Ada-PROBES' in methods:
        ada_mse = df.loc['Ada-PROBES', 'mse_mean']
        naive_mse = df.loc['S-PROBES-Naive', 'mse_mean']
        if np.isfinite(ada_mse) and np.isfinite(naive_mse) and naive_mse > 0:
            gain = (1 - ada_mse / naive_mse) * 100
            print(f"  Ada-PROBES vs S-PROBES-Naive: {gain:+.2f}% MSE change")


def plot_mse_vs_epsilon(full_df, out_dir="results"):
    """One figure per p: MSE mean vs epsilon, lines per method and sample size n."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    priv_methods = sorted({
        m for m in full_df["method"].unique() if m != "OLS"
    })
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(priv_methods), 1)))
    method_colors = {m: colors[i] for i, m in enumerate(priv_methods)}

    for p in sorted(full_df["p"].unique()):
        sub = full_df[full_df["p"] == p]
        if sub.empty:
            continue

        fig, ax = plt.subplots(figsize=(11, 6))
        for n_val in sorted(sub["n"].unique()):
            ols_rows = sub[(sub["method"] == "OLS") & (sub["n"] == n_val)]
            if len(ols_rows) and np.isfinite(ols_rows["mse_mean"].iloc[0]):
                ax.axhline(
                    float(ols_rows["mse_mean"].iloc[0]),
                    color="gray", linestyle=":", linewidth=1.0, alpha=0.7,
                    label=f"OLS (n={n_val:,})",
                )

        for method in priv_methods:
            msub = sub[sub["method"] == method]
            if msub.empty or msub["mse_mean"].isna().all():
                continue
            for n_val in sorted(msub["n"].unique()):
                curve = (
                    msub[msub["n"] == n_val]
                    .groupby("epsilon", as_index=False)["mse_mean"]
                    .mean()
                    .sort_values("epsilon")
                )
                if curve.empty:
                    continue
                ax.plot(
                    curve["epsilon"], curve["mse_mean"],
                    marker="o", linewidth=2, markersize=5,
                    color=method_colors[method],
                    linestyle="-" if n_val == min(sub["n"]) else "--",
                    label=f"{method} (n={n_val:,})",
                )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Privacy budget ε")
        ax.set_ylabel("Mean MSE (vs true β)")
        ax.set_title(f"Private linear regression benchmark (p = {p})")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="best", fontsize=8, ncol=2)
        fig.tight_layout()
        path = os.path.join(out_dir, f"mse_vs_epsilon_p{p}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Plot saved: {path}")


_PRINT_LOCK = threading.Lock()


def _run_config(model, p, n, eps, n_iters, n_threads, base_seed=42):
    """Run one (p, n, ε) cell; safe to call from a worker thread."""
    methods = active_methods(p, model is not None)
    label = f"p={p}  n={n:,}  ε={eps}"
    with _PRINT_LOCK:
        print(f"\nRunning: {label} ...", flush=True)
    t0 = time.time()
    store, true_beta, ran_adaprobes = run_experiment(
        p, n, eps, model=model, n_iters=n_iters, base_seed=base_seed,
        n_threads=n_threads,
    )
    df = summarise(store, n_iters, methods)
    df.insert(0, 'p', p)
    df.insert(1, 'n', n)
    df.insert(2, 'epsilon', eps)
    elapsed = time.time() - t0
    with _PRINT_LOCK:
        print_summary(df, label, n_iters, methods)
        print(f"  (elapsed: {elapsed:.1f}s)", flush=True)
    return df.reset_index()


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

EPS_VALUES = [10.0]
N_MULTIPLIERS = [5000, 10000]
N_ITERS = 100

MODEL_MAP = {6: sprobes_p6, 8: sprobes_p8, 12: sprobes_p12}

CONFIGS = []
for p_val in P_LOW:
    for mult in N_MULTIPLIERS:
        for eps in EPS_VALUES:
            CONFIGS.append((None, p_val, mult * p_val, eps))
for p_val in P_STEINER:
    for mult in N_MULTIPLIERS:
        for eps in EPS_VALUES:
            CONFIGS.append((MODEL_MAP[p_val], p_val, mult * p_val, eps))

if __name__ == "__main__":
    import argparse
    import sys
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="PROBES Monte Carlo benchmark")
    parser.add_argument(
        "--threads", type=int, default=N_THREADS,
        help=f"worker threads per config for Monte Carlo loop (default {N_THREADS})",
    )
    parser.add_argument(
        "--config-threads", type=int, default=1,
        help="configs (p,n,ε cells) to run in parallel (default 1)",
    )
    args = parser.parse_args()
    n_threads = max(1, args.threads)
    config_threads = max(1, args.config_threads)

    os.makedirs("results", exist_ok=True)
    all_dfs = []

    print("=" * 80)
    print("  PROBES benchmark — Monte Carlo")
    print("  p=1..5 : OLS | Ada-PROBES | AdaSSP | DiffPrivLib | BinAgg")
    print("  p=6,8,12: + S-PROBES-Naive")
    print(f"  n ∈ {{{', '.join(str(m)+'p' for m in N_MULTIPLIERS)}}}")
    print(f"  ε ∈ {EPS_VALUES}")
    print(f"  Iterations: {N_ITERS}")
    print(f"  Monte Carlo threads per config: {n_threads}")
    print(f"  Config-level threads: {config_threads}")
    if config_threads > 1 and n_threads > 1:
        print("  Tip: for config parallelism, try --threads 1 to avoid oversubscription")
    if not _BINAGG_AVAILABLE:
        print("  WARNING: binagg not installed — BinAgg will be NaN")
    print("=" * 80)

    print("\nAda-PROBES cell counts (3^p × 2):")
    for p_val in P_ALL:
        cells = 3 ** p_val * 2
        flag = "SKIP" if cells > CELL_LIMIT else "run"
        print(f"  p={p_val:2d}: {cells:>10,} cells  [{flag}]")

    print("\nSteiner S-PROBES models:")
    for p_val in P_STEINER:
        m = MODEL_MAP[p_val]
        print(f"  p={p_val:2d}: B={m.n_steiner:2d}  diag={m.n_diag:2d}  M={m.M:2d}")

    print(f"\nTotal configs: {len(CONFIGS)}")

    if config_threads == 1:
        for model, p, n, eps in CONFIGS:
            all_dfs.append(_run_config(
                model, p, n, eps, N_ITERS, n_threads,
            ))
    else:
        with ThreadPoolExecutor(max_workers=config_threads) as pool:
            futures = [
                pool.submit(
                    _run_config, model, p, n, eps, N_ITERS, n_threads,
                )
                for model, p, n, eps in CONFIGS
            ]
            for fut in as_completed(futures):
                all_dfs.append(fut.result())

    full = pd.concat(all_dfs, ignore_index=True)
    out_csv = "results/sprobes_benchmark_full_eps_grid.csv"
    full.to_csv(out_csv, index=False)
    print(f"\n\nResults saved to {out_csv}")

    print("\n── Generating plots (one per p) ──")
    plot_mse_vs_epsilon(full, out_dir="results")

    print("\n── Grand summary table (MSE mean) ──")
    method_cols = METHODS_STEINER_P
    pivot = full.pivot_table(
        index=['p', 'n', 'epsilon'],
        columns='method',
        values='mse_mean',
    ).reindex(columns=method_cols)
    with pd.option_context('display.float_format', '{:.6f}'.format,
                           'display.max_columns', 20,
                           'display.width', 160):
        print(pivot.to_string())

    print("\nDone.")