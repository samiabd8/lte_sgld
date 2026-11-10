from __future__ import annotations

EXAMPLE = "ivqr"
N_OBS = 400
DATA_SEED = 2003
SAMPLER_SEED = 1

TAU = 0.5
KERNEL = "gaussian"
BANDWIDTH_CONST = 4.0

IVQR_WEIGHTING = "closed_form"
IVQR_N_REG = 3
IVQR_COVARIATES = "lognormal"

IVQR_COV_CORR = 0.0
IVQR_LOGNORMAL_SCALE = 1.0
IVQR_UNIFORM_UPPER = 2.0
IVQR_HETERO = "ch2003"
IVQR_THETA0 = None

NLGMM_THETA0 = None
NLGMM_N_INSTR = 2
NLGMM_INSTR_DIST = "normal"
NLGMM_N_ENDOG = 1
NLGMM_N_EXOG = 0
NLGMM_FIRST_STAGE = 0.5
NLGMM_ENDOGENEITY = 0.5
NLGMM_NOISE_SD = 0.5

PRIOR = "gaussian"
PRIOR_SD = 10.0
PRIOR_BOX = 10.0

N_CHAINS = 8
N_BURNIN = 10_000
N_KEEP = 20_000
THIN = 1
BATCH_SIZE = 64
BATCH_GROWTH = True

BATCH_MAX = None
NOISE_TOL = 0.05

STEP_SIZE = None

ORACLE = "taylor"

ROWS = "weighted"

ROW_DEFENSIVE = 0.1

ROW_REACH = 4.0

ANCHOR_CACHE = True

UPDATE = "lm"
PROBE = "exact"

PROBE_REPS = 32
INDEPENDENT_BATCHES = True
MIN_BATCH = 16

CH_MH_BURNIN = 4_000
CH_MH_KEEP = 8_000
ABLATION = False

CONTROL_VARIATES = True
PRECONDITION = True
USE_TETHER = True
TETHER_RADIUS_CONST = 4.0

TETHER_STEP = "proximal"

TETHER_C_MU = None

CHAIN_SPREAD = 1.0

PILOT = "gauss_newton"

PILOT_BATCH = None
PILOT_SHUFFLE = True

RUN_MCMC = True
BASELINES = ("mh", "mala", "hmc", "ch-mh")

MCMC_BURNIN = 4_000
MCMC_KEEP = 8_000
MCMC_SCALE = 1.0
MALA_BURNIN = 1_000
MALA_KEEP = 4_000
HMC_BURNIN = 500
HMC_KEEP = 2_000
HMC_PATH_LENGTH = 1.5
COST_TOLERANCE = 0.05

CI_LEVEL = 0.90
HAC_LAGS = 0

RUN_DIAGNOSTICS = True
ID_CHECK = True
ID_CHECK_POINTS = 20_000
ID_CHECK_HALFWIDTH = 2.0
ID_CHECK_FAR = 6.0
ID_CHECK_ALPHA = 0.05
ID_CHECK_MAX_LINDEBERG = 0.05

DEVICE = "auto"
MAKE_PLOTS = False
PLOT_PATH = "sgld_lte_posteriors.png"
SAVE_DRAWS = None


import abc
import argparse
import math
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import torch

DTYPE = torch.float64


def pick_device(choice: str = "auto") -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def norm_ppf(q: float) -> float:
    return float(torch.special.ndtri(torch.tensor(q, dtype=DTYPE)))


def chi2_cdf(x: float, df: float) -> float:
    a = torch.tensor(df / 2.0, dtype=DTYPE)
    return float(torch.special.gammainc(a, torch.tensor(max(x, 0.0) / 2.0,
                                                         dtype=DTYPE)))


def chi2_sf(x: float, df: float) -> float:
    return 1.0 - chi2_cdf(x, df)


def chi2_ppf(q: float, df: float) -> float:
    lo, hi = 0.0, max(10.0, 10.0 * df)
    while chi2_cdf(hi, df) < q:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if chi2_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def long_run_variance(psi: torch.Tensor, lags: int = 0) -> torch.Tensor:
    """Newey-West (Bartlett) long-run variance of the rows of psi (n, p).

    lags = 0 gives the outer-product (i.i.d.) estimator. The rows are used as
    given, so pass centred moments when a centred estimator is wanted.
    """
    n = psi.shape[0]
    S = psi.t() @ psi / n
    for l in range(1, int(lags) + 1):
        w = 1.0 - l / (lags + 1.0)
        G = psi[l:].t() @ psi[:-l] / n
        S = S + w * (G + G.t())
    return 0.5 * (S + S.t())


class Stopwatch:
    """Wall-clock phases, synchronising CUDA so GPU work is counted."""

    def __init__(self, device=None):
        self.cuda = (device is not None and torch.device(device).type == "cuda"
                     and torch.cuda.is_available())
        self.t = self._now()

    def _now(self) -> float:
        if self.cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def lap(self) -> float:
        now = self._now()
        dt, self.t = now - self.t, now
        return dt


def split_rhat(draws: torch.Tensor) -> torch.Tensor:
    """Gelman split-R-hat per parameter. draws: (n_keep, C, k) -> (k,)."""
    n_keep, C, k = draws.shape
    m = n_keep // 2
    x = (draws[: 2 * m].reshape(2, m, C, k).permute(0, 2, 1, 3)
         .reshape(2 * C, m, k))
    means = x.mean(dim=1)
    vars_ = x.var(dim=1, unbiased=True)
    W = vars_.mean(dim=0)
    B = m * means.var(dim=0, unbiased=True)
    var_hat = (m - 1) / m * W + B / m
    return torch.sqrt(var_hat / W)


def effective_sample_size(draws: torch.Tensor) -> torch.Tensor:
    """Per-parameter ESS summed over chains, Geyer initial positive sequence."""
    x = draws.detach().cpu().numpy()
    N, C, K = x.shape
    out = np.empty(K)
    for kk in range(K):
        ess_k = 0.0
        for c in range(C):
            y = x[:, c, kk] - x[:, c, kk].mean()
            v = float(np.dot(y, y) / N)
            if v <= 0:
                ess_k += N
                continue
            f = np.fft.rfft(y, n=2 * N)
            ac = np.fft.irfft(f * np.conj(f), n=2 * N)[:N].real / (N * v)
            s, t = 0.0, 1
            while t + 1 < N:
                pair = ac[t] + ac[t + 1]
                if pair < 0:
                    break
                s += pair
                t += 2
            ess_k += N / max(1.0 + 2.0 * s, 1e-8)
        out[kk] = ess_k
    return torch.tensor(out)


@dataclass
class LTEResult:
    """Posterior draws (n_keep, C, k) on CPU plus diagnostics."""
    draws: torch.Tensor
    param_names: Sequence[str]
    accept: torch.Tensor
    info: dict = field(default_factory=dict)

    @property
    def flat(self) -> torch.Tensor:
        return self.draws.reshape(-1, self.draws.shape[-1])

    @property
    def post_mean(self) -> torch.Tensor:
        return self.flat.mean(dim=0)

    @property
    def post_sd(self) -> torch.Tensor:
        return self.flat.std(dim=0)

    @property
    def rhat(self) -> torch.Tensor:
        return split_rhat(self.draws)

    @property
    def ess(self) -> torch.Tensor:
        return effective_sample_size(self.draws)

    def quantiles(self, probs=(0.05, 0.95)) -> torch.Tensor:
        q = torch.tensor(probs, dtype=self.flat.dtype)
        return torch.quantile(self.flat, q, dim=0)

    def summary(self, truth=None, probs=(0.05, 0.95), title="") -> str:
        mean, sd, rhat, ess = self.post_mean, self.post_sd, self.rhat, self.ess
        lo, hi = self.quantiles(probs)
        n_keep, C, _ = self.draws.shape
        plo, phi = 100 * probs[0], 100 * probs[1]
        head = (f"{'param':>8} {'post.mean':>11} {'post.sd':>9} "
                f"{f'q{plo:g}':>9} {f'q{phi:g}':>9} {'ess':>8} {'rhat':>7}")
        if truth is not None:
            head += f" {'truth':>8}"
        lines = []
        if title:
            lines.append(title)
        lines.append(f"sampler: {self.info.get('sampler', '?')}   chains: {C}"
                     f"   kept/chain: {n_keep}   draws: {n_keep * C}   "
                     f"mean accept: {self.accept.mean():.3f}")
        lines.append(head)
        for j, nm in enumerate(self.param_names):
            row = (f"{nm:>8} {mean[j]:>+11.4f} {sd[j]:>9.4f} "
                   f"{lo[j]:>+9.4f} {hi[j]:>+9.4f} {ess[j]:>8.0f} "
                   f"{rhat[j]:>7.4f}")
            if truth is not None:
                row += f" {float(truth[j]):>+8.3f}"
            lines.append(row)
        out = "\n".join(lines)
        print(out)
        return out


@dataclass(frozen=True)
class Kernel:
    name: str
    cdf: Callable[[torch.Tensor], torch.Tensor]
    pdf: Callable[[torch.Tensor], torch.Tensor]
    order: int = 2
    support: float = float("inf")
    dpdf_sup: float = float("nan")


_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)

GAUSSIAN = Kernel("gaussian",
                  lambda u: 0.5 * torch.erfc(-u * _INV_SQRT2),
                  lambda u: _INV_SQRT2PI * torch.exp(-0.5 * u * u),
                  order=2, dpdf_sup=_INV_SQRT2PI * math.exp(-0.5))


def _epan_cdf(u):
    uc = torch.clamp(u, -1.0, 1.0)
    return 0.5 + 0.75 * (uc - uc.pow(3) / 3.0)


def _epan_pdf(u):
    return 0.75 * (1.0 - u * u) * (u.abs() <= 1.0).to(u.dtype)


EPANECHNIKOV = Kernel("epanechnikov", _epan_cdf, _epan_pdf, order=2,
                      support=1.0, dpdf_sup=1.5)
_KERNELS = {"gaussian": GAUSSIAN, "epanechnikov": EPANECHNIKOV}


def get_kernel(kernel) -> Kernel:
    if isinstance(kernel, Kernel):
        return kernel
    return _KERNELS[str(kernel).lower()]


def bandwidth_rule(n: int, order: int = 2, const: float = 1.0,
                   log_power: float = 0.5) -> float:
    """Undersmoothing h_n = const * n^{-1/(2 order)} (log n)^{-log_power}.

    With order 2 and log_power 1/2: sqrt(n) h^2 = const^2 / log n -> 0
    (Condition R.1) and n h^3 / log n -> inf. (Up to 0.5.0 there was no log
    factor, so sqrt(n) h^2 = const^2 did not vanish: the smoothing bias
    stayed a fixed fraction of a standard error at every n.)"""
    nn = max(float(n), 3.0)
    return const * nn ** (-1.0 / (2.0 * order)) * math.log(nn) ** (-log_power)


class LTEModel(abc.ABC):
    """Base class: implement ``criterion(theta) -> (C,)``, L_n (higher better).

    The prior is Gaussian N(0, prior_sd^2 I) by default, which satisfies
    Assumption Q.2(b) of the paper, or a flat box. ``log_prior_grad`` feeds the
    SGLD oracle.
    """

    def __init__(self, param_names, Y=None, Z=None, prior="gaussian",
                 prior_sd=10.0, prior_box=10.0, device=None, dtype=DTYPE):
        self.param_names = list(param_names)
        self.device = device or pick_device()
        self.dtype = dtype
        self.prior = prior
        self.prior_sd = float(prior_sd)
        self.prior_box = float(prior_box)
        self.Y = None if Y is None else Y.to(self.device, dtype)
        self.Z = None if Z is None else Z.to(self.device, dtype)

    @property
    def n_params(self) -> int:
        return len(self.param_names)

    @property
    def n_obs(self) -> int:
        return int(self.Y.shape[0])

    @abc.abstractmethod
    def criterion(self, theta: torch.Tensor) -> torch.Tensor:
        """L_n(theta): (C, k) -> (C,)."""

    def log_prior(self, theta: torch.Tensor) -> torch.Tensor:
        if self.prior == "gaussian":
            return -0.5 * (theta * theta).sum(-1) / self.prior_sd ** 2
        inside = (theta.abs() <= self.prior_box).all(dim=-1)
        out = torch.zeros(theta.shape[0], dtype=theta.dtype,
                          device=theta.device)
        out[~inside] = float("-inf")
        return out

    def log_prior_grad(self, theta: torch.Tensor) -> torch.Tensor:
        if self.prior == "gaussian":
            return -theta / self.prior_sd ** 2
        return torch.zeros_like(theta)

    def log_posterior(self, theta: torch.Tensor) -> torch.Tensor:
        lp = self.criterion(theta) + self.log_prior(theta)
        return torch.nan_to_num(lp, nan=float("-inf"))

    def start_value(self, idx=None) -> torch.Tensor:
        """Crude start for the pilot on rows ``idx`` (all if None): least
        squares of Y on Z. Override where needed."""
        Y = self.Y if idx is None else self.Y[idx]
        Z = self.Z if idx is None else self.Z[idx]
        return torch.linalg.lstsq(Z, Y.unsqueeze(1)).solution[:, 0]


class GMMModel(LTEModel):
    """GMM: implement ``moment_contributions(theta) -> (C, n, p)``.

    ``weighting`` is "cue" (W(theta) = S(theta)^{-1} at every evaluation) or a
    fixed (p, p) tensor. The SGLD driver fixes W at the pilot, as the theory's
    fixed-weighting conditioning requires, and the reference MCMC uses the
    same fixed W so that both samplers target the identical quasi-posterior.
    """

    def __init__(self, *args, weighting="cue", ridge=1e-8, hac_lags=0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.weighting = weighting
        self.ridge = ridge
        self.hac_lags = int(hac_lags)

    @abc.abstractmethod
    def moment_contributions(self, theta: torch.Tensor) -> torch.Tensor:
        """psi_i(theta): (C, k) -> (C, n, p)."""

    def criterion(self, theta):
        return self._gmm_criterion_from_psi(self.moment_contributions(theta))

    def _gmm_criterion_from_psi(self, psi):
        n = psi.shape[1]
        gbar = psi.mean(dim=1)
        W = self.weight_matrix(psi)
        return -0.5 * n * torch.einsum("ci,cij,cj->c", gbar, W, gbar)

    def weight_matrix(self, psi: torch.Tensor) -> torch.Tensor:
        C, n, p = psi.shape
        if isinstance(self.weighting, torch.Tensor):
            return self.weighting.to(psi.device, psi.dtype).expand(C, p, p)
        if self.hac_lags > 0:
            S = torch.stack([long_run_variance(psi[c], self.hac_lags)
                             for c in range(C)])
        else:
            S = psi.transpose(1, 2) @ psi / n
        if self.ridge:
            S = S + self.ridge * torch.eye(p, dtype=psi.dtype,
                                           device=psi.device)
        return torch.linalg.inv(S)

    def subset_moment_contributions(self, theta, idx):
        """UNSMOOTHED moments on rows idx, (C, b, p). The default computes
        all n rows and gathers. The examples supply O(b) versions."""
        return self.moment_contributions(theta)[:, idx, :]

    def smoothed_moment_contributions(self, theta):
        return self.moment_contributions(theta)

    def smoothed_criterion(self, theta):
        return self._gmm_criterion_from_psi(
            self.smoothed_moment_contributions(theta))

    def batch_moment_and_jacobian(self, theta, idx):
        """(C, p) batch-mean smoothed moment and (C, p, k) batch-mean Jacobian
        on rows ``idx``. Autograd fallback; examples supply analytic ones."""
        t = theta.detach().requires_grad_(True)
        psi_b = self._subset_smoothed_moments(t, idx)
        gbar = psi_b.mean(dim=1)
        cols = []
        for j in range(gbar.shape[1]):
            (gr,) = torch.autograd.grad(gbar[:, j].sum(), t,
                                        retain_graph=j < gbar.shape[1] - 1)
            cols.append(gr)
        return gbar.detach(), torch.stack(cols, dim=1).detach()

    def _subset_smoothed_moments(self, theta, idx):
        return self.smoothed_moment_contributions(theta)[:, idx, :]

    def per_obs_jacobian_sqnorm(self, theta, idx=None):
        """||d m_i^h / d theta'||_F^2 per observation, (C, b). Optional."""
        return None

    def per_obs_hessian_norm(self, theta, idx=None):
        """||d^2 m_i^h(theta)|| per observation at a single theta (k,), shape
        (b,), with the norm defined before the paper's eq. (2.17). Autograd fallback on at
        most 2048 rows, using the Frobenius norm of each component Hessian
        (an upper bound). The examples supply exact analytic versions."""
        from torch.func import jacrev
        if idx is None:
            n = self.n_obs
            if n <= 2048:
                idx = torch.arange(n, device=self.device)
            else:
                gen = torch.Generator(device=self.device).manual_seed(0)
                idx = torch.randperm(n, generator=gen,
                                     device=self.device)[:2048]

        def f(t):
            return self._subset_smoothed_moments(t.unsqueeze(0), idx)[0]

        H = jacrev(jacrev(f))(theta.detach())
        return H.pow(2).sum(dim=(1, 2, 3)).sqrt()

    def hessian_envelope(self, theta) -> float:
        """Lambda_n of Assumption Q.4(a), n^{-1} sum_i sup_theta ||d^2 m_i^h||.
        The supremum over theta is not computable for a general model, so the
        default evaluates at ``theta`` (the pilot), a local proxy. Threshold
        models override this with the exact global envelope."""
        return float(self.per_obs_hessian_norm(theta).mean())

    def moment_bound(self, theta) -> float:
        """Cbar in C_mu >= 2 Cbar w_bar: a bound on sup_theta |g_hat(theta)|.
        The proofs only use sample averages of the moment envelope, so this
        is the sample MEAN of |m_i^h| at ``theta`` (the pilot), a local
        proxy. (Up to 0.5.0: the sample maximum, which diverges with n under
        heavy-tailed instruments.)"""
        psi = self.smoothed_moment_contributions(theta.unsqueeze(0))[0]
        return float(psi.norm(dim=1).mean())


class ThresholdGMMModel(GMMModel):
    """psi_i(theta) = (tau - 1{Y_i <= q_i(theta)}) f_i with a smoothed
    indicator Kbar((q_i - Y_i)/h) and the analytic Jacobian
    -(1/h) k((q_i - Y_i)/h) f_i (dq_i/dtheta')."""

    def __init__(self, *args, kernel="gaussian", bandwidth=None,
                 bandwidth_const=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.kernel = get_kernel(kernel)
        self.bandwidth_info = dict(data_driven=False)
        if bandwidth is None:
            n = self.n_obs
            spread = self._index_spread()
            h_n = bandwidth_rule(n, self.kernel.order)
            bandwidth = bandwidth_const * spread * h_n
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
            halves = [self._index_spread(perm[: n // 2].to(self.device)),
                      self._index_spread(perm[n // 2:].to(self.device))]
            self.bandwidth_info = dict(data_driven=True, h_n=h_n,
                                       scale=spread, const=bandwidth_const,
                                       scale_halves=halves)
        self.bandwidth = float(bandwidth)

    @abc.abstractmethod
    def index(self, theta):
        """q_i(theta): (C, k) -> (C, n)."""

    @abc.abstractmethod
    def index_grad(self, theta, idx=None):
        """dq_i/dtheta' on rows idx: (C, b, k)."""

    @abc.abstractmethod
    def level(self) -> float:
        """tau."""

    @abc.abstractmethod
    def factor(self, idx=None):
        """theta-free multiplier f_i on rows idx: (b, p)."""

    def response(self, idx=None):
        return self.Y if idx is None else self.Y[idx]

    def _index_spread(self, idx=None) -> float:
        """1.4826 MAD of the index gap at the OLS start on rows idx."""
        try:
            b = self.start_value(idx)
            Z = self.Z if idx is None else self.Z[idx]
            Y = self.Y if idx is None else self.Y[idx]
            gap = (b.unsqueeze(0) @ Z.t()).squeeze(0) - Y
            s = float(1.4826 * (gap - gap.median()).abs().median())
            return s if s > 1e-6 else 1.0
        except Exception:
            return 1.0

    def moment_contributions(self, theta):
        a = self.level() - (self.Y.unsqueeze(0) <= self.index(theta)).to(
            theta.dtype)
        return a.unsqueeze(-1) * self.factor().unsqueeze(0)

    def subset_moment_contributions(self, theta, idx):
        a = self.level() - (self.response(idx).unsqueeze(0)
                            <= self.index(theta)[:, idx]).to(theta.dtype)
        return a.unsqueeze(-1) * self.factor(idx).unsqueeze(0)

    def smoothed_moment_contributions(self, theta):
        u = (self.index(theta) - self.Y.unsqueeze(0)) / self.bandwidth
        a = self.level() - self.kernel.cdf(u)
        return a.unsqueeze(-1) * self.factor().unsqueeze(0)

    def _subset_smoothed_moments(self, theta, idx):
        u = (self.index(theta)[:, idx] - self.response(idx).unsqueeze(0)) \
            / self.bandwidth
        a = self.level() - self.kernel.cdf(u)
        return a.unsqueeze(-1) * self.factor(idx).unsqueeze(0)

    def batch_moment_and_jacobian(self, theta, idx):
        h = self.bandwidth
        u = (self.index(theta)[:, idx] - self.response(idx).unsqueeze(0)) / h
        f = self.factor(idx)
        a = self.level() - self.kernel.cdf(u)
        gbar = (a.unsqueeze(-1) * f.unsqueeze(0)).mean(dim=1)
        kval = self.kernel.pdf(u) / h
        dq = self.index_grad(theta, idx)
        Jbar = -torch.einsum("cb,bm,cbk->cmk", kval, f, dq) / idx.shape[0]
        return gbar, Jbar

    def per_obs_jacobian_sqnorm(self, theta, idx=None):
        idx = torch.arange(self.n_obs, device=self.device) if idx is None \
            else idx
        u = (self.index(theta)[:, idx] - self.response(idx).unsqueeze(0)) \
            / self.bandwidth
        kval = self.kernel.pdf(u) / self.bandwidth
        fn = (self.factor(idx) ** 2).sum(-1)
        dqn = (self.index_grad(theta, idx) ** 2).sum(-1)
        return kval ** 2 * fn.unsqueeze(0) * dqn

    def hessian_envelope(self, theta) -> float:
        """Exact global Lambda_n for a linear index. Each component Hessian is
        -h^{-2} k'(u_i) f_ik dq_i dq_i', so ||d^2 m_i^h|| = h^{-2} |k'(u_i)|
        |f_i| |dq_i|^2 <= h^{-2} sup|k'| |f_i| |dq_i|^2 for every theta."""
        f = self.factor()
        dq = self.index_grad(theta.unsqueeze(0))[0]
        return self.kernel.dpdf_sup / self.bandwidth ** 2 * float(
            (f.norm(dim=1) * dq.pow(2).sum(1)).mean())

    def moment_bound(self, theta) -> float:
        """Exact global bound on sup_theta |g_hat(theta)|: Kbar is a CDF, so
        |tau - Kbar| <= max(tau, 1 - tau) and |g_hat(theta)| <=
        max(tau, 1 - tau) n^{-1} sum_i |f_i|. (Up to 0.5.0 the sample
        maximum of |f_i|, which diverges under lognormal regressors.)"""
        tau = self.level()
        return max(tau, 1.0 - tau) * float(self.factor().norm(dim=1).mean())


class QuantileIVSmoothed(ThresholdGMMModel):
    """m_i^h(theta) = (tau - Kbar((Z_i'theta - Y_i)/h)) Z_i, linear index."""

    def __init__(self, Y, Z, tau=0.5, **kwargs):
        self.tau = float(tau)
        names = ["alpha"] + [f"beta{j}" for j in range(1, Z.shape[1])]
        super().__init__(names, Y=Y, Z=Z, **kwargs)

    def index(self, theta):
        return theta @ self.Z.t()

    def index_grad(self, theta, idx=None):
        Zs = self.Z if idx is None else self.Z[idx]
        return Zs.unsqueeze(0).expand(theta.shape[0], *Zs.shape)

    def level(self):
        return self.tau

    def factor(self, idx=None):
        return self.Z if idx is None else self.Z[idx]

    def closed_form_weighting(self) -> torch.Tensor:
        n = self.n_obs
        return torch.linalg.inv(self.tau * (1 - self.tau)
                                * (self.Z.t() @ self.Z) / n)


def _equicorrelated_normals(n, d, corr, g, dtype=DTYPE):
    """n draws of N(0, R), R = (1 - corr) I + corr 11' (d x d)."""
    V = torch.randn(n, d, generator=g, dtype=dtype)
    if d > 1 and corr != 0.0:
        if not -1.0 / (d - 1) < corr < 1.0:
            raise ValueError(f"correlation must lie in (-1/(d-1), 1)")
        R = (1.0 - corr) * torch.eye(d, dtype=dtype) + corr * torch.ones(
            d, d, dtype=dtype)
        V = V @ torch.linalg.cholesky(R).t()
    return V


def simulate_quantile_iv(n=400, seed=2003, device=None, dtype=DTYPE,
                         n_reg=3, covariates="lognormal", corr=0.0,
                         scale=1.0, upper=2.0, hetero="ch2003", theta0=None):
    """CH2003 Section 5.3: Y = alpha_0 + D'beta_0 + sigma(D) eps,
    D = exp N(0, I_3), eps ~ N(0, 1), sigma(D) = (1 + sum D)/5,
    (alpha_0, beta_0) = 0, Z = (1, D). The arguments generalise the
    covariates (see the preamble). The defaults are CH2003's design."""
    device = device or pick_device()
    g = torch.Generator(device="cpu").manual_seed(seed)
    V = _equicorrelated_normals(n, n_reg, corr, g, dtype)
    if covariates == "lognormal":
        D = torch.exp(scale * V)
    elif covariates == "uniform":
        D = upper * torch.special.ndtr(V)
    else:
        raise ValueError("covariates must be 'lognormal' or 'uniform'")
    eps = torch.randn(n, generator=g, dtype=dtype)
    t0 = (torch.zeros(n_reg + 1, dtype=dtype) if theta0 is None
          else torch.as_tensor(theta0, dtype=dtype))
    if t0.numel() != n_reg + 1:
        raise ValueError("IVQR_THETA0 must have IVQR_N_REG + 1 entries")
    if hetero == "ch2003":
        sig = (1.0 + D.sum(dim=1)) / 5.0
    elif hetero == "none":
        sig = torch.ones(n, dtype=dtype)
    else:
        raise ValueError("hetero must be 'ch2003' or 'none'")
    Y = t0[0] + D @ t0[1:] + sig * eps
    Z = torch.cat([torch.ones(n, 1, dtype=dtype), D], dim=1)
    return Y.to(device), Z.to(device)


def population_ivqr_params(tau, n_reg=3, hetero="ch2003", theta0=None):
    """Exact linear-QR coefficients at tau for the design above. D > 0
    keeps sigma(D) > 0, so Q_tau(Y | D) = alpha_0 + q/5 + D'(beta_0 + q/5),
    q = Phi^{-1}(tau), with CH2003 heteroskedasticity, and only the
    intercept shifts (by q) when sigma = 1."""
    q = norm_ppf(tau)
    t = (torch.zeros(n_reg + 1, dtype=DTYPE) if theta0 is None
         else torch.as_tensor(theta0, dtype=DTYPE).clone())
    if hetero == "ch2003":
        return t + q / 5.0
    t[0] = t[0] + q
    return t


class NonlinearIVGMM(GMMModel):
    """m_i(theta) = (Y_i - exp(X_i'theta)) Z_i, X = (1, D), Z = (1, z1, z2).

    Intrinsically smooth, so no kernel smoothing (Example 2.2 of the paper).
    The analytic Jacobian is -exp(X_i'theta) Z_i X_i'.
    """

    def __init__(self, Y, X, Z, **kwargs):
        names = [f"theta{j}" for j in range(X.shape[1])]
        super().__init__(names, Y=Y, Z=Z, **kwargs)
        self.X = X.to(self.device, self.dtype)

    def moment_contributions(self, theta):
        mu = torch.exp(theta @ self.X.t())
        return (self.Y.unsqueeze(0) - mu).unsqueeze(-1) * self.Z.unsqueeze(0)

    def _subset_smoothed_moments(self, theta, idx):
        mu = torch.exp(theta @ self.X[idx].t())
        return ((self.Y[idx].unsqueeze(0) - mu).unsqueeze(-1)
                * self.Z[idx].unsqueeze(0))

    def batch_moment_and_jacobian(self, theta, idx):
        X, Z, Y = self.X[idx], self.Z[idx], self.Y[idx]
        mu = torch.exp(theta @ X.t())
        gbar = ((Y.unsqueeze(0) - mu).unsqueeze(-1) * Z.unsqueeze(0)).mean(1)
        Jbar = -torch.einsum("cb,bp,bd->cpd", mu, Z, X) / idx.shape[0]
        return gbar, Jbar

    def per_obs_jacobian_sqnorm(self, theta, idx=None):
        idx = torch.arange(self.n_obs, device=self.device) if idx is None \
            else idx
        mu = torch.exp(theta @ self.X[idx].t())
        zn = (self.Z[idx] ** 2).sum(-1)
        xn = (self.X[idx] ** 2).sum(-1)
        return mu ** 2 * (zn * xn).unsqueeze(0)

    def per_obs_hessian_norm(self, theta, idx=None):
        """Each component Hessian is -exp(X_i'theta) Z_ik X_i X_i', so
        ||d^2 m_i|| = exp(X_i'theta) |Z_i| |X_i|^2 (exact, at theta)."""
        idx = torch.arange(self.n_obs, device=self.device) if idx is None \
            else idx
        X = self.X[idx]
        return torch.exp(X @ theta) * self.Z[idx].norm(dim=1) \
            * X.pow(2).sum(1)

    def subset_moment_contributions(self, theta, idx):
        return self._subset_smoothed_moments(theta, idx)

    def start_value(self, idx=None):
        X = self.X if idx is None else self.X[idx]
        Y = self.Y if idx is None else self.Y[idx]
        ylog = torch.log(Y.clamp(min=0.05))
        return torch.linalg.lstsq(X, ylog.unsqueeze(1)).solution[:, 0]


def simulate_nonlinear_iv(n=1000, seed=2003, theta0=None, rho=0.5,
                          sigma=0.5, n_instr=2, n_endog=1, n_exog=0,
                          first_stage=0.5, instr_dist="normal", device=None,
                          dtype=DTYPE):
    """Y = exp(X'theta_0) + sigma e, X = (1, D, W), Z = (1, z, W).

    z: n_instr excluded instruments, N(0, 1) or uniform on (-sqrt 3, sqrt 3).
    D_e = first_stage (z_e + sum_{j >= n_endog} z_j) + v_e for the n_endog
    endogenous regressors, W: n_exog exogenous N(0, 1) regressors, and
    e = rho sum v / sqrt(n_endog) + sqrt(1 - rho^2) eta, so E[e | z, W] = 0.
    theta_0 defaults to (0.2, s, ..., s), s = 0.5 / sqrt(#slopes). The
    defaults (p = 3, d = 2, over-identified by one) are the paper's design.
    Returns (Y, X, Z, theta_0).
    """
    if n_instr < n_endog:
        raise ValueError("order condition: need NLGMM_N_INSTR >= NLGMM_N_ENDOG")
    device = device or pick_device()
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(n, n_instr, generator=g, dtype=dtype)
    if instr_dist == "uniform":
        z = math.sqrt(3.0) * (2.0 * torch.special.ndtr(z) - 1.0)
    elif instr_dist != "normal":
        raise ValueError("instr_dist must be 'normal' or 'uniform'")
    v = torch.randn(n, n_endog, generator=g, dtype=dtype)
    e = (rho * v.sum(dim=1) / math.sqrt(n_endog)
         + math.sqrt(1 - rho ** 2) * torch.randn(n, generator=g, dtype=dtype))
    D = first_stage * (z[:, :n_endog]
                       + z[:, n_endog:].sum(dim=1, keepdim=True)) + v
    W = torch.randn(n, n_exog, generator=g, dtype=dtype)
    one = torch.ones(n, 1, dtype=dtype)
    X = torch.cat([one, D, W], dim=1)
    Z = torch.cat([one, z, W], dim=1)
    k = X.shape[1]
    t = (torch.tensor([0.2] + [0.5 / math.sqrt(k - 1)] * (k - 1), dtype=dtype)
         if theta0 is None else torch.as_tensor(theta0, dtype=dtype))
    if t.numel() != k:
        raise ValueError(f"NLGMM_THETA0 must have {k} entries")
    Y = torch.exp(X @ t) + sigma * e
    return Y.to(device), X.to(device), Z.to(device), t


def gmm_gauss_newton(model: GMMModel, theta: torch.Tensor, W: torch.Tensor,
                     iters: int = 50, tol: float = 1e-10, idx=None,
                     counter=None) -> torch.Tensor:
    """Minimise gbar(theta)' W gbar(theta) on rows ``idx`` (all if None) by
    Gauss--Newton with halving. ``counter`` (a one-element list) accumulates
    row evaluations."""
    if idx is None:
        idx = torch.arange(model.n_obs, device=model.device)
    rows = int(idx.numel())
    theta = theta.to(model.device, model.dtype).clone()

    def Q(t):
        if counter is not None:
            counter[0] += rows
        g, _ = model.batch_moment_and_jacobian(t.unsqueeze(0), idx)
        return float(g[0] @ W @ g[0])

    for _ in range(iters):
        if counter is not None:
            counter[0] += rows
        g, J = model.batch_moment_and_jacobian(theta.unsqueeze(0), idx)
        g, J = g[0], J[0]
        H = J.t() @ W @ J + 1e-12 * torch.eye(J.shape[1], dtype=J.dtype,
                                              device=J.device)
        step = torch.linalg.solve(H, J.t() @ W @ g)
        q0, a = float(g @ W @ g), 1.0
        while a > 1e-8:
            cand = theta - a * step
            if Q(cand) < q0:
                break
            a *= 0.5
        else:
            break
        theta = cand
        if float((a * step).norm()) < tol:
            break
    return theta


def _sym_inv(S, ridge=1e-10):
    Wm = torch.linalg.inv(S + ridge * torch.eye(S.shape[0], dtype=S.dtype,
                                                device=S.device))
    return 0.5 * (Wm + Wm.t())


def one_pass_pilot(model: GMMModel, batch_size=None, n_warm=None,
                   shuffle=True, seed=0, max_step_sd=None):
    """Root-n consistent pilot that uses each row once.

    Warm start on n_warm = max(1000, 4 B, 4 sqrt(n)) rows (o(n)): start value,
    two-step Gauss--Newton, initial Jacobian. The remaining rows are then
    processed once, in batches of B, by the recursion

        theta_t = theta_{t-1} - (B / N_t) A_t gbar_t(theta_{t-1}),
        A_t = (G_t' W_t G_t)^{-1} G_t' W_t,

    with N_t the rows seen so far and G_t, W_t^{-1} running means of batch
    Jacobians and moment outer products at the iterates: a Robbins--Monro
    scheme with the optimal (Gauss--Newton) matrix gain, which needs no
    averaging. Each update is capped at max_step_sd (default 4 sqrt(d))
    standard deviations of the current estimate. Returns (theta, info).
    """
    n, dev, dt = model.n_obs, model.device, model.dtype
    gen = torch.Generator(device=dev).manual_seed(seed)
    order = (torch.randperm(n, generator=gen, device=dev) if shuffle
             else torch.arange(n, device=dev))
    B = int(batch_size or min(1024, max(64, round(math.sqrt(n)))))
    nw = min(n, int(n_warm or max(1000, 4 * B, math.ceil(4 * math.sqrt(n)))))
    counter = [0]
    w_idx = order[:nw]
    theta = model.start_value(w_idx).to(dev, dt)
    p = model.batch_moment_and_jacobian(theta.unsqueeze(0), w_idx[:2])[0] \
        .shape[1]
    Zw = model.Z[w_idx]
    W = (torch.linalg.inv(Zw.t() @ Zw / nw) if model.Z.shape[1] == p
         else torch.eye(p, dtype=dt, device=dev))
    theta = gmm_gauss_newton(model, theta, W, idx=w_idx, counter=counter)
    psi = model._subset_smoothed_moments(theta.unsqueeze(0), w_idx)[0]
    W = _sym_inv(psi.t() @ psi / nw)
    theta = gmm_gauss_newton(model, theta, W, idx=w_idx, counter=counter)
    counter[0] += nw

    rest = order[nw:]
    T = int(rest.numel()) // B
    info = dict(method="one_pass", batch_size=B, n_warm=nw, n_batches=T,
                rows_streamed=T * B, clipped=0)
    if T < 4:
        info.update(method="gauss_newton (n too small for the one-pass pilot)",
                    n_batches=0, rows_streamed=0)
        if nw < n:
            theta = gmm_gauss_newton(model, theta, W, counter=counter)
        info["row_evals"] = counter[0]
        return theta, info

    counter[0] += nw
    _, J = model.batch_moment_and_jacobian(theta.unsqueeze(0), w_idx)
    G_sum = J[0] * nw
    psi = model._subset_smoothed_moments(theta.unsqueeze(0), w_idx)[0]
    S_sum = psi.t() @ psi
    N = nw
    cap = float(max_step_sd if max_step_sd is not None
                else 4.0 * math.sqrt(theta.numel()))
    for t in range(T):
        idx = rest[t * B:(t + 1) * B]
        gb, Jb = model.batch_moment_and_jacobian(theta.unsqueeze(0), idx)
        pb = model._subset_smoothed_moments(theta.unsqueeze(0), idx)[0]
        G_sum = G_sum + Jb[0] * B
        S_sum = S_sum + pb.t() @ pb
        counter[0] += B
        N += B
        G = G_sum / N
        W = _sym_inv(S_sum / N)
        GW = G.t() @ W
        H = GW @ G
        step = (B / N) * torch.linalg.solve(H, GW @ gb[0])
        size = float(torch.sqrt((N * (step @ H @ step)).clamp(min=0)))
        if size > cap:
            step = step * (cap / size)
            info["clipped"] += 1
        theta = theta - step
    info["row_evals"] = counter[0]
    return theta, info


def anchor_pass(model: GMMModel, theta: torch.Tensor, hac_lags: int = 0,
                chunk: int = 65_536) -> dict:
    """One chunked pass over the data, in stored order, at theta (the pilot).

    Returns the full-data smoothed moment average ``g`` and Jacobian ``J``
    (the control-variate anchors and the curvature G'WG), and ``V``, the
    centred long-run variance of the UNSMOOTHED moments (Newey--West with
    ``hac_lags`` lags, the outer product if 0). V equals
    ``long_run_variance(psi - psi.mean(0), hac_lags)`` on all rows, but the
    cross products at each lag are accumulated across chunk boundaries, so
    memory is set by the chunk size.
    """
    n, L = model.n_obs, int(hac_lags)
    th = theta.to(model.device, model.dtype).unsqueeze(0)
    g_sum = J_sum = s_sum = None
    C = [None] * (L + 1)
    first = prev = None
    for s0 in range(0, n, chunk):
        idx = torch.arange(s0, min(n, s0 + chunk), device=model.device)
        b = int(idx.numel())
        gb, Jb = model.batch_moment_and_jacobian(th, idx)
        psi = model.subset_moment_contributions(th, idx)[0]
        if g_sum is None:
            g_sum, J_sum, s_sum = gb[0] * b, Jb[0] * b, psi.sum(0)
            first = psi[:L]
        else:
            g_sum, J_sum = g_sum + gb[0] * b, J_sum + Jb[0] * b
            s_sum = s_sum + psi.sum(0)
        ext = psi if prev is None else torch.cat([prev, psi], 0)
        o, E = ext.shape[0] - b, ext.shape[0]
        for lag in range(L + 1):
            start = max(o, lag)
            if start >= E:
                continue
            Cl = ext[start:].t() @ ext[start - lag:E - lag]
            C[lag] = Cl if C[lag] is None else C[lag] + Cl
        prev = ext[-L:] if L > 0 else None
    mbar = s_sum / n
    V = (C[0] - n * torch.outer(mbar, mbar)) / n
    for lag in range(1, L + 1):
        if C[lag] is None:
            continue
        head = s_sum - first[:lag].sum(0)
        tail = s_sum - prev[-lag:].sum(0)
        G = (C[lag] - torch.outer(head, mbar) - torch.outer(mbar, tail)
             + (n - lag) * torch.outer(mbar, mbar)) / n
        V = V + (1.0 - lag / (L + 1.0)) * (G + G.t())
    return dict(g=g_sum / n, J=J_sum / n, V=0.5 * (V + V.t()), row_evals=n)


def compute_pilot(model: GMMModel, mode: str = "two_step", hac_lags: int = 0,
                  method: str = "gauss_newton", batch_size=None, shuffle=True,
                  seed=0):
    """Pilot theta_tilde, and the fixed weighting where the pilot fixes it.

    method = "gauss_newton" (full data). mode = "closed_form": IVQR
    [tau (1 - tau) Z'Z/n]^{-1}, one GN stage. mode = "two_step": first stage
    with (Z'Z/n)^{-1}, then W = V(theta_1)^{-1} from the centred UNSMOOTHED
    moments (Newey--West if hac_lags > 0), second GN stage. mode =
    "cue_at_pilot" is the same with the IVQR closed form as the first-stage
    weighting.

    method = "one_pass": ``one_pass_pilot``. The weighting is then the closed
    form, or None, meaning it is built at the pilot in the anchor pass.

    Returns (pilot, W or None, info) with info["row_evals"].
    """
    if method == "one_pass":
        pilot, info = one_pass_pilot(model, batch_size=batch_size,
                                     shuffle=shuffle, seed=seed)
        W = model.closed_form_weighting() if mode == "closed_form" else None
        return pilot, W, info
    counter = [0]
    start = model.start_value()
    n = model.n_obs
    if mode == "closed_form":
        W = model.closed_form_weighting()
        pilot = gmm_gauss_newton(model, start, W, counter=counter)
        return pilot, W, dict(method="gauss_newton", row_evals=counter[0])
    W1 = torch.linalg.inv(model.Z.t() @ model.Z / n)
    if mode == "cue_at_pilot" and hasattr(model, "closed_form_weighting"):
        W1 = model.closed_form_weighting()
    theta1 = gmm_gauss_newton(model, start, W1, counter=counter)
    psi = model.moment_contributions(theta1.unsqueeze(0))[0]
    counter[0] += n
    W = _sym_inv(long_run_variance(psi - psi.mean(0), hac_lags))
    pilot = gmm_gauss_newton(model, theta1, W, counter=counter)
    return pilot, W, dict(method="gauss_newton", row_evals=counter[0])


def prepare_pilot_and_weighting(model: GMMModel, mode: str = "two_step",
                                hac_lags: int = 0,
                                method: str = "gauss_newton"):
    """Pilot and fixed weighting (kept for backward compatibility)."""
    pilot, W, _ = compute_pilot(model, mode, hac_lags, method)
    if W is None:
        W = _sym_inv(anchor_pass(model, pilot, hac_lags)["V"])
    return pilot, W


def tether_grad(theta, pilot, radius, mu):
    """Gradient of psi(theta) = mu (|theta - pilot| - r/2)_+^2, (C, k)."""
    d = theta - pilot.unsqueeze(0)
    dist = torch.linalg.norm(d, dim=1, keepdim=True)
    excess = torch.clamp(dist - 0.5 * radius, min=0.0)
    scale = torch.where(dist > 0, 2.0 * mu * excess / dist,
                        torch.zeros_like(dist))
    return scale * d


def tether_prox(y, center, half_radius, mu, n, gamma, Q, lam, iters=80):
    """Exact proximal map of gamma * n * psi_n in the metric of M = Q diag(lam) Q'.

        argmin_x  n mu (|x - c| - a)_+^2 + (2 gamma)^{-1} (x - y)' M^{-1} (x - y)

    with a = r_n / 2. Rows with |y - c| <= a are returned unchanged (psi_n is
    zero there). Otherwise the first-order condition gives
    x = c + (I + kappa M)^{-1} (y - c), where kappa >= 0 solves the monotone
    scalar equation kappa = 2 gamma n mu (1 - a / |x - c|), found by bisection
    on [0, 2 gamma n mu]. Returns (x, active_mask).
    """
    v = y - center.unsqueeze(0)
    act = v.norm(dim=1) > half_radius
    if not bool(act.any()):
        return y, act
    vq = v[act] @ Q
    A = 2.0 * gamma * n * mu
    lo = torch.zeros(vq.shape[0], dtype=y.dtype, device=y.device)
    hi = torch.full_like(lo, A)
    for _ in range(iters):
        kap = 0.5 * (lo + hi)
        rho = (vq / (1.0 + kap.unsqueeze(1) * lam.unsqueeze(0))).norm(dim=1)
        over = kap - A * (1.0 - half_radius / rho) > 0
        hi = torch.where(over, kap, hi)
        lo = torch.where(over, lo, kap)
    kap = 0.5 * (lo + hi)
    w = (vq / (1.0 + kap.unsqueeze(1) * lam.unsqueeze(0))) @ Q.t()
    out = y.clone()
    out[act] = center.unsqueeze(0) + w
    return out, act


class TwoBatchOracle:
    """Conditionally unbiased estimate of -grad log p_tilde(theta).

        D_t(theta) = n Jbar_I(theta)' W gbar_J(theta)
                     - grad log pi(theta) + n grad psi_n(theta)

    with independent batches I, J (plain oracle), or with the anchored
    control-variate bracket n [Jbar_I(theta)'W gbar_J(theta)
    - Jbar_I(pilot)'W gbar_J(pilot)] + n Gamma'W g at the pilot.
    ``inv_temp`` multiplies the criterion part (1 = the LTE target).
    """

    def __init__(self, model, pilot, batch_size, W, control_variates=True,
                 radius=0.0, mu=0.0, inv_temp=1.0, generator=None,
                 anchors=None):
        self.model, self.pilot, self.W = model, pilot, W
        self.b = int(batch_size)
        self.cv = control_variates
        self.radius, self.mu = float(radius), float(mu)
        self.inv_temp = float(inv_temp)
        self.g = generator
        self.n = model.n_obs
        self.device = model.device
        if self.cv:
            if anchors is not None:
                gp = anchors["g"].reshape(1, -1)
                Jp = anchors["J"].unsqueeze(0)
            else:
                all_idx = torch.arange(self.n, device=self.device)
                gp, Jp = model.batch_moment_and_jacobian(pilot.unsqueeze(0),
                                                         all_idx)
            self.score_anchor = self.n * torch.einsum("cmk,mj,cj->ck", Jp,
                                                      W, gp)

    def _draw_idx(self):
        return torch.randint(self.n, (self.b,), generator=self.g,
                             device=self.device)

    def score(self, theta, idx_I=None, idx_J=None):
        """D_t(theta) for every row of theta, all rows sharing the batches.

        Passing ``idx_I``/``idx_J`` reuses given batches, which is how the
        mean-square Lipschitz constant of Lemmas 2(iii) and 4(iv) is probed.
        """
        if idx_I is None:
            idx_I = self._draw_idx()
        if idx_J is None:
            idx_J = self._draw_idx()
        _, J_I = self.model.batch_moment_and_jacobian(theta, idx_I)
        g_J, _ = self.model.batch_moment_and_jacobian(theta, idx_J)
        crit = self.n * torch.einsum("cmk,mj,cj->ck", J_I, self.W, g_J)
        if self.cv:
            p = self.pilot.unsqueeze(0)
            _, J_Ip = self.model.batch_moment_and_jacobian(p, idx_I)
            g_Jp, _ = self.model.batch_moment_and_jacobian(p, idx_J)
            crit = crit - self.n * torch.einsum("cmk,mj,cj->ck", J_Ip,
                                                self.W, g_Jp) \
                + self.score_anchor
        score = self.inv_temp * crit - self.model.log_prior_grad(theta)
        if self.mu > 0.0:
            score = score + self.n * tether_grad(theta, self.pilot,
                                                 self.radius, self.mu)
        return score


def _is_linear_threshold(model) -> bool:
    """True for the IVQR model, whose index is Z'theta and factor is Z."""
    return isinstance(model, QuantileIVSmoothed)


def row_probabilities(model, pilot, M, defensive=0.1, reach=4.0):
    """Size-proportional row probabilities (Hansen--Hurwitz), fixed in the
    anchor pass from the cached pilot-side terms.

        p_j = (1 - defensive) a_j / sum_i a_i + defensive / n,
        a_j = |Z_j|^2 k((|u_j| - reach s_j / h)_+) / k(0),

    with u_j = (x_j' pilot - Y_j) / h the kernel argument at the pilot and
    s_j = (x_j' M x_j)^{1/2} the scale of row j's index under the
    preconditioner M = (n J_hat)^{-1}. For every theta with
    (theta - pilot)' M^{-1} (theta - pilot) <= reach^2 the argument
    u_j(theta) stays at least (|u_j| - reach s_j / h)_+ from zero, so the
    kernel factor bounds row j's Taylor remainder there: the rows drawn most
    often are those near the threshold, in proportion to their size, and
    |Z_j|^2 evens out heavy-tailed rows. The defensive share keeps every
    p_j >= defensive / n, so the factors 1 / (n p_j) are at most
    1 / defensive and the gradient estimate stays unbiased everywhere.
    Returns None (uniform rows) for models other than the linear threshold
    model. The kernel must be non-increasing in |v| (Gaussian, biweight).
    """
    if not _is_linear_threshold(model):
        return None
    Z, h = model.Z, model.bandwidth
    u0 = (Z @ pilot - model.Y) / h
    s = torch.sqrt(torch.einsum("bi,ij,bj->b", Z, M, Z).clamp(min=0.0))
    t = (u0.abs() - reach * s / h).clamp(min=0.0)
    k0 = model.kernel.pdf(torch.zeros(1, dtype=Z.dtype, device=Z.device))
    a = Z.pow(2).sum(1) * model.kernel.pdf(t) / k0
    if float(a.sum()) <= 0.0:
        return None
    return (1.0 - defensive) * a / a.sum() + defensive / Z.shape[0]


class TaylorOracle:
    """Conditionally unbiased estimate of -grad log p_tilde(theta) with a
    first-order Taylor control variate on the moment vector, two independent
    batches per chain and size-proportional row sampling.

    Per row j, with D = theta - pilot and full-data anchors (g*, G*) at the
    pilot, the corrections are

        A_j(theta) = dm_j(theta) - dm_j(pilot),
        r_j(theta) = m_j(theta) - m_j(pilot) - dm_j(pilot) D,

    whose full-sample means are Gbar(theta) - G* and
    gbar(theta) - g* - G* D. Two batches I, J of b rows are drawn
    independently, with replacement, row j with probability p_j, and
    independently across chains. The batch means are Hansen--Hurwitz means,

        Xhat_I = G* + (1/b) sum_{s in I} A_s / (n p_s),
        Yhat_J = g* + G* D + (1/b) sum_{t in J} r_t / (n p_t),

    each unbiased for its full-sample counterpart, and the oracle is
    n Xhat_I' W Yhat_J - grad log pi + n grad psi_n. Uniform rows
    (p_j = 1/n) are the special case ``probs=None``. No draw of the sampler
    is reweighted: the factors 1/(n p_j) act only inside the gradient
    estimate.

    "zero" is the draft's zeroth-order control variate (anchor difference),
    n [Jbar_I(theta)' W gbar_J(theta) - Jbar_I(pilot)' W gbar_J(pilot)]
    + n G*' W g*, with the same batches and weights (batches shared by the
    chains), kept for the batch ablation.

    ANCHOR CACHE. The pilot-side row terms m_j(pilot) and dm_j(pilot) are
    computed once, in the anchor pass, and looked up for the sampled rows.
    IVQR stores two numbers per row, Kbar(u0_j) and k(u0_j) / h, the
    nonlinear IV model one, exp(X_j' pilot), and other models the full row
    moments and Jacobians. A step evaluates 2b rows per chain.
    """

    def __init__(self, model, pilot, batch_size, W, anchors, probs=None,
                 radius=0.0, mu=0.0, inv_temp=1.0, generator=None,
                 independent=True, kind="taylor", cache=True):
        if kind == "taylor2":
            kind = "taylor"
        if kind not in ("taylor", "zero"):
            raise ValueError("kind must be 'taylor' or 'zero'")
        self.model, self.pilot, self.W = model, pilot, W
        self.b = int(batch_size)
        self.cv = True
        self.kind = kind
        self.taylor = kind == "taylor"
        self.radius, self.mu = float(radius), float(mu)
        self.inv_temp = float(inv_temp)
        self.g = generator
        self.n = model.n_obs
        self.device = model.device
        self.independent = bool(independent) and kind != "zero"
        self.gd = anchors["g"]
        self.Gd = anchors["J"]
        self.fast = _is_linear_threshold(model)
        self.nlgmm = isinstance(model, NonlinearIVGMM)
        self.score_anchor = self.n * (self.Gd.t() @ W @ self.gd)
        self.set_probs(probs)
        self.generic_rows = False
        self.cache = None
        self.cache_rows = 0
        if cache:
            self._build_cache()

    def set_probs(self, probs):
        """Row probabilities (None: uniform rows), the Hansen--Hurwitz
        factors 1/(n p_j) and the cumulative sums used to draw rows."""
        self.probs = probs
        if probs is None:
            self.wfac = None
            self.cdf = None
        else:
            self.wfac = 1.0 / (self.n * probs)
            cdf = torch.cumsum(probs, 0)
            self.cdf = cdf / cdf[-1]

    @property
    def rows_per_chain_step(self) -> int:
        """Row evaluations per chain per step (lookups are not counted)."""
        return 2 * self.b * (1 if self.cache is not None else 2)

    def _draw_idx(self, rows=1):
        if self.cdf is None:
            return torch.randint(self.n, (rows, self.b), generator=self.g,
                                 device=self.device)
        u = torch.rand(rows, self.b, generator=self.g, device=self.device,
                       dtype=self.cdf.dtype)
        return torch.searchsorted(self.cdf, u).clamp(max=self.n - 1)

    def _w(self, idx, dtype):
        """Hansen--Hurwitz factors 1/(n p_j) of the sampled rows (C, b)."""
        if self.wfac is None:
            return torch.ones(idx.shape, dtype=dtype, device=self.device)
        return self.wfac[idx]

    def _expand(self, idx, C):
        if idx.dim() == 1:
            idx = idx.unsqueeze(0)
        if idx.shape[0] == 1 and C > 1:
            idx = idx.expand(C, -1)
        return idx

    def _rows(self, theta, idx):
        """Row moments (C, b, p) and Jacobians (C, b, p, k) at theta."""
        m = self.model
        if self.fast:
            Zb = m.Z[idx]
            u = (torch.einsum("ck,cbk->cb", theta, Zb) - m.Y[idx]) \
                / m.bandwidth
            mom = (m.tau - m.kernel.cdf(u)).unsqueeze(-1) * Zb
            jac = -(m.kernel.pdf(u) / m.bandwidth).unsqueeze(-1).unsqueeze(-1) \
                * Zb.unsqueeze(-1) * Zb.unsqueeze(-2)
            return mom, jac
        if self.nlgmm:
            Xb, Zb = m.X[idx], m.Z[idx]
            mu = torch.exp(torch.einsum("ck,cbk->cb", theta, Xb))
            mom = (m.Y[idx] - mu).unsqueeze(-1) * Zb
            jac = -mu.unsqueeze(-1).unsqueeze(-1) * Zb.unsqueeze(-1) \
                * Xb.unsqueeze(-2)
            return mom, jac
        from torch.func import jacrev
        moms, jacs = [], []
        for c in range(theta.shape[0]):
            ic = idx[c]

            def f(t, ic=ic):
                return m._subset_smoothed_moments(t.unsqueeze(0), ic)[0]

            moms.append(f(theta[c]).detach())
            jacs.append(jacrev(f)(theta[c]).detach())
        return torch.stack(moms), torch.stack(jacs)

    def _build_cache(self, chunk=131_072):
        m, n = self.model, self.n
        p0 = self.pilot.unsqueeze(0)
        if self.fast:
            u0 = (m.Z @ self.pilot - m.Y) / m.bandwidth
            self.cache = dict(cdf=m.kernel.cdf(u0),
                              pdf=m.kernel.pdf(u0) / m.bandwidth)
        elif self.nlgmm:
            self.cache = dict(mu=torch.exp(m.X @ self.pilot))
        else:
            ms, js = [], []
            for s0 in range(0, n, chunk):
                idx = torch.arange(s0, min(n, s0 + chunk),
                                   device=self.device).unsqueeze(0)
                mo, ja = self._rows(p0, idx)
                ms.append(mo[0]); js.append(ja[0])
            self.cache = dict(m=torch.cat(ms), J=torch.cat(js))
        self.cache_rows = n

    def _anchor_rows(self, idx):
        """Row moments and Jacobians at the pilot, from the cache."""
        m = self.model
        if self.cache is None:
            C = idx.shape[0]
            return self._rows(self.pilot.unsqueeze(0).expand(C, -1), idx)
        if self.fast:
            Zb = m.Z[idx]
            mom = (m.tau - self.cache["cdf"][idx]).unsqueeze(-1) * Zb
            jac = -self.cache["pdf"][idx].unsqueeze(-1).unsqueeze(-1) \
                * Zb.unsqueeze(-1) * Zb.unsqueeze(-2)
            return mom, jac
        if self.nlgmm:
            Xb, Zb = m.X[idx], m.Z[idx]
            mu = self.cache["mu"][idx]
            mom = (m.Y[idx] - mu).unsqueeze(-1) * Zb
            jac = -mu.unsqueeze(-1).unsqueeze(-1) * Zb.unsqueeze(-1) \
                * Xb.unsqueeze(-2)
            return mom, jac
        return self.cache["m"][idx], self.cache["J"][idx]

    def _rank1(self, theta, idx):
        """Rank-one form of the rows for IVQR and the nonlinear IV model.

        Both models have row moments f(index_j) z_j with index_j = x_j' theta,
        so A_j = a_j z_j x_j' and r_j = e_j z_j with scalars a_j, e_j.
        Returns z (C, b, p), x (C, b, k), a and e (C, b).
        """
        m = self.model
        delta = theta - self.pilot.unsqueeze(0)
        if self.fast:
            Zb = m.Z[idx]
            Xb = Zb
            u = (torch.einsum("ck,cbk->cb", theta, Zb) - m.Y[idx]) / m.bandwidth
            cdf, pdf = m.kernel.cdf(u), m.kernel.pdf(u) / m.bandwidth
            if self.cache is not None:
                cdf0, pdf0 = self.cache["cdf"][idx], self.cache["pdf"][idx]
            else:
                u0 = (Zb @ self.pilot - m.Y[idx]) / m.bandwidth
                cdf0, pdf0 = m.kernel.cdf(u0), m.kernel.pdf(u0) / m.bandwidth
            a = pdf0 - pdf
            e = (cdf0 - cdf) + pdf0 * torch.einsum("cbk,ck->cb", Xb, delta)
        else:
            Xb, Zb = m.X[idx], m.Z[idx]
            mu = torch.exp(torch.einsum("ck,cbk->cb", theta, Xb))
            if self.cache is not None:
                mu0 = self.cache["mu"][idx]
            else:
                mu0 = torch.exp(Xb @ self.pilot)
            a = mu0 - mu
            e = (mu0 - mu) + mu0 * torch.einsum("cbk,ck->cb", Xb, delta)
        return Zb, Xb, a, e

    def _taylor_means(self, theta, I, J):
        """Hansen--Hurwitz means Xhat_I (C, p, k) and Yhat_J (C, p)."""
        Gd = self.Gd
        b = I.shape[1]
        delta = theta - self.pilot.unsqueeze(0)
        c = self.gd.unsqueeze(0) + delta @ Gd.t()
        wI, wJ = self._w(I, theta.dtype), self._w(J, theta.dtype)
        if (self.fast or self.nlgmm) and not self.generic_rows:
            zI, xI, aI, _ = self._rank1(theta, I)
            zJ, _, _, eJ = self._rank1(theta, J)
            Xh = Gd.unsqueeze(0) + torch.einsum("cb,cbp,cbk->cpk",
                                                aI * wI, zI, xI) / b
            Yh = c + torch.einsum("cb,cbp->cp", eJ * wJ, zJ) / b
            return Xh, Yh
        momI, jacI = self._rows(theta, I)
        _, jacI0 = self._anchor_rows(I)
        momJ, _ = self._rows(theta, J)
        momJ0, jacJ0 = self._anchor_rows(J)
        A = jacI - jacI0
        r = momJ - momJ0 - torch.einsum("cbpk,ck->cbp", jacJ0, delta)
        Xh = Gd.unsqueeze(0) + (wI.unsqueeze(-1).unsqueeze(-1) * A).mean(1)
        Yh = c + (wJ.unsqueeze(-1) * r).mean(1)
        return Xh, Yh

    def score(self, theta, idx_I=None, idx_J=None):
        """Oracle at every row of theta. ``idx_I`` and ``idx_J`` reuse given
        batches, as the probe does."""
        C, k = theta.shape
        rows = C if self.independent else 1
        I = self._expand(self._draw_idx(rows) if idx_I is None else idx_I, C)
        J = self._expand(self._draw_idx(rows) if idx_J is None else idx_J, C)
        Wm = self.W
        if self.kind == "taylor":
            Xh, Yh = self._taylor_means(theta, I, J)
            crit = self.n * torch.einsum("cpk,pq,cq->ck", Xh, Wm, Yh)
        else:
            wI = self._w(I, theta.dtype)
            wJ = self._w(J, theta.dtype)
            _, jI = self._rows(theta, I)
            mJ, _ = self._rows(theta, J)
            _, jI0 = self._anchor_rows(I)
            mJ0, _ = self._anchor_rows(J)
            wI4 = wI.unsqueeze(-1).unsqueeze(-1)
            wJ3 = wJ.unsqueeze(-1)
            crit = self.n * (
                torch.einsum("cpk,pq,cq->ck", (wI4 * jI).mean(1), Wm,
                             (wJ3 * mJ).mean(1))
                - torch.einsum("cpk,pq,cq->ck", (wI4 * jI0).mean(1), Wm,
                               (wJ3 * mJ0).mean(1))) + self.score_anchor
        score = self.inv_temp * crit - self.model.log_prior_grad(theta)
        if self.mu > 0.0:
            score = score + self.n * tether_grad(theta, self.pilot,
                                                 self.radius, self.mu)
        return score

    @staticmethod
    def noise_of(tA, tB, b):
        """Noise per coordinate at batch b: tA/b + tB/b^2."""
        return tA / b + tB / b ** 2

    def exact_noise_coef(self, points, Mchol, bracket=None, probs="self",
                         chunk=131_072):
        """Exact oracle variance for the IVQR model.

        Given the data, Var(Mchol' D) = A / b + B / b^2 for both brackets,
        "taylor" (D = n Xhat' W Yhat) and "zero" (the anchor-difference
        bracket, written as one bilinear form in stacked batch means). With
        row probabilities p_j, a Hansen--Hurwitz batch mean of rows f_j has
        covariance (1/b) [sum_j f_j f_j' / (n^2 p_j) - fbar fbar'], so every
        row sum below carries the factor 1 / (n^2 p_j) (1/n for uniform
        rows). ``probs`` defaults to the oracle's own probabilities; pass
        None for uniform rows. Returns tr(.)/k of A and B, averaged over
        ``points``, from two chunked passes per point.
        """
        bracket = self.kind if bracket is None else bracket
        if bracket == "taylor2":
            bracket = "taylor"
        pr = self.probs if isinstance(probs, str) else probs
        m, n, W = self.model, self.n, self.W
        k = self.pilot.numel()
        p_dim = W.shape[0]
        h, tau = m.bandwidth, m.tau
        if bracket == "zero":
            q_dim = 2 * p_dim
            B0 = torch.zeros(q_dim, q_dim, dtype=W.dtype, device=W.device)
            B0[:p_dim, :p_dim] = W
            B0[p_dim:, p_dim:] = -W
        else:
            q_dim, B0 = p_dim, W
        tA_all, tB_all = [], []
        for th in points:
            delta = th - self.pilot

            def rows(sl):
                Z, Yv = m.Z[sl], m.Y[sl]
                u = (Z @ th - Yv) / h
                u0 = (Z @ self.pilot - Yv) / h
                k1, k0 = m.kernel.pdf(u) / h, m.kernel.pdf(u0) / h
                ZZ = Z.unsqueeze(2) * Z.unsqueeze(1)
                if bracket != "zero":
                    y = ((m.kernel.cdf(u0) - m.kernel.cdf(u))
                         + k0 * (Z @ delta)).unsqueeze(1) * Z
                    A = -(k1 - k0).view(-1, 1, 1) * ZZ
                else:
                    y = torch.cat([(tau - m.kernel.cdf(u)).unsqueeze(1) * Z,
                                   (tau - m.kernel.cdf(u0)).unsqueeze(1) * Z],
                                  dim=1)
                    A = torch.cat([-k1.view(-1, 1, 1) * ZZ,
                                   -k0.view(-1, 1, 1) * ZZ], dim=1)
                wt = (torch.full((Z.shape[0],), 1.0 / n, dtype=W.dtype,
                                 device=W.device) if pr is None
                      else 1.0 / (n * n * pr[sl]))
                return y, A, wt

            Sy = torch.zeros(q_dim, q_dim, dtype=W.dtype)
            sy = torch.zeros(q_dim, dtype=W.dtype)
            sA = torch.zeros(q_dim, k, dtype=W.dtype)
            for s0 in range(0, n, chunk):
                y, A, wt = rows(slice(s0, min(n, s0 + chunk)))
                Sy += torch.einsum("np,nq,n->pq", y, y, wt)
                sy += y.sum(0)
                sA += A.sum(0)
            ybar, Abar = sy / n, sA / n
            C1 = Sy - torch.outer(ybar, ybar)
            if bracket != "zero":
                Xb = Abar + self.Gd
                yb = ybar + self.gd + self.Gd @ delta
            else:
                Xb, yb = Abar, ybar
            Bc = B0 @ C1 @ B0.t()
            Bv = B0 @ torch.outer(yb, yb) @ B0.t()
            Dv = torch.zeros(k, k, dtype=W.dtype)
            Dc = torch.zeros(k, k, dtype=W.dtype)
            for s0 in range(0, n, chunk):
                _, A, wt = rows(slice(s0, min(n, s0 + chunk)))
                Dv += torch.einsum("npk,pq,nql,n->kl", A, Bv, A, wt)
                Dc += torch.einsum("npk,pq,nql,n->kl", A, Bc, A, wt)
            Dv = Dv - Abar.t() @ Bv @ Abar
            Dc = Dc - Abar.t() @ Bc @ Abar
            Acoef = n * n * (Xb.t() @ Bc @ Xb + Dv)
            Bcoef = n * n * Dc
            tA_all.append(float(torch.trace(Mchol.t() @ Acoef @ Mchol)) / k)
            tB_all.append(float(torch.trace(Mchol.t() @ Bcoef @ Mchol)) / k)
        return sum(tA_all) / len(tA_all), sum(tB_all) / len(tB_all)


def solve_batch(tA, tB, gamma, noise_tol, b_min=1, b_max=None):
    """Smallest b with gamma (tA/b + tB/b^2) <= noise_tol."""
    r = noise_tol / gamma
    b = (tA + math.sqrt(tA * tA + 4.0 * r * max(tB, 0.0))) / (2.0 * r)
    b = max(int(math.ceil(b)), int(b_min), 1)
    return b if b_max is None else min(b, int(b_max))


def curvature_at(model, theta, W, J=None):
    """G'WG at theta (per-observation scale) and its extreme eigenvalues.
    ``J`` is the full-data Jacobian at theta if already known."""
    if J is None:
        all_idx = torch.arange(model.n_obs, device=model.device)
        J = model.batch_moment_and_jacobian(theta.unsqueeze(0), all_idx)[1][0]
    JWJ = J.t() @ W @ J
    eig = torch.linalg.eigvalsh(0.5 * (JWJ + JWJ.t()))
    return J, JWJ, float(eig[0].clamp(min=1e-12)), float(eig[-1])


def run_sgld(model: GMMModel, pilot: torch.Tensor, W: torch.Tensor,
             n_chains=8, n_burnin=10_000, n_keep=10_000, batch_size=64,
             step_size=None, thin=1, precondition=True,
             control_variates=True, use_tether=True, radius_const=4.0,
             c_mu=None, tether_step="proximal", spread=1.0, inv_temp=1.0,
             seed=0, anchors=None, batch_growth=True, max_batch_size=None,
             noise_tol=0.05, oracle_kind="taylor", update="lm",
             probe_kind="exact", independent_batches=True, probe_reps=32,
             min_batch=16, anchor_cache=True, rows="weighted",
             row_defensive=0.1, row_reach=4.0):
    """Ensemble LTE-SGLD (Algorithm 1), batched over a leading chain axis.

    The tether curvature follows the theory, mu_n = C_mu (1 + Lambda_n) with
    C_mu >= 2 max(Cbar w_bar, lambda_J) (paper eq. (2.19)). Lambda_n and Cbar
    come from the model's ``hessian_envelope`` and ``moment_bound`` at the
    pilot, w_bar = lambda_max(W) and lambda_J = lambda_min(G'WG). ``c_mu``
    None uses the theory minimum.

    ``tether_step`` = "explicit" is Algorithm 1 as analysed in Theorem 2: the
    tether gradient enters the oracle and its curvature 2 mu_n n enters the
    global step-size cap of Condition R.2. "proximal" (default) takes the
    explicit step on the criterion and prior only, then applies the exact
    proximal map of gamma n psi_n (``tether_prox``), so the tether's stiffness
    no longer restricts gamma. Both target the same tethered quasi-posterior.

    ``anchors`` is the output of ``anchor_pass`` at the pilot (control-variate
    anchors and the Jacobian for the curvature and preconditioner). The
    result records wall-clock phases and row evaluations in info["timing"]
    and info["cost"].

    AUTOMATIC BATCH GROWTH (``batch_growth=True``, the default). A probe
    measures, in the metric in which the update is isotropic, the
    mean-square Lipschitz constant ell2 of Lemma 4(iv) and the oracle
    variance per coordinate ("noise") at points where the chain lives.
    ``batch_size`` is only the starting value: b doubles, and the probe is
    repeated, while
      * the local half of Condition R.2 bites, 0.5 m / ell2 < gamma
        (stability), or
      * the noise share of Condition R.3 is too large, gamma * noise >
        noise_tol (accuracy: the noise inflates the stationary variance by
        about gamma * noise / 2, so 0.05 allows ~2.5%, ~1.3% in SDs).
    R.3 asks for n gamma sigma_n^2 / m_n -> 0, which no fixed batch delivers
    for the plain oracle, so growing b when the check bites is what the
    theory asks for anyway. The R.2 test alone is not enough: it is a
    stability bound and need not bite when accuracy fails. In CH2003's
    design at n = 400 with the 0.5.0 bandwidth it did not bite at b = 64,
    although the SDs were 8-15% too wide. Growth stops at max_batch_size (default
    n) with a note if a check still bites, since at b = n a full-data
    gradient sampler (MALA, HMC) costs no more per step.

    ROW SAMPLING (``rows``). "weighted" (default) draws the batch rows with
    the size-proportional probabilities of ``row_probabilities`` (IVQR
    model; other models fall back to uniform rows), fixed after the anchor
    pass with M = (n J_hat)^{-1}, defensive share ``row_defensive`` and
    reach ``row_reach`` posterior SDs. "uniform" draws them uniformly.
    """
    if oracle_kind == "taylor2":
        oracle_kind = "taylor"
    if rows not in ("weighted", "uniform"):
        raise ValueError("rows must be 'weighted' or 'uniform'")
    rule_tol = float(noise_tol)
    if tether_step not in ("proximal", "explicit"):
        raise ValueError("tether_step must be 'proximal' or 'explicit'")
    device, dtype, k, n = model.device, model.dtype, model.n_params, \
        model.n_obs
    g = torch.Generator(device=device).manual_seed(seed)
    sw = Stopwatch(device)
    setup_rows = 0 if anchors is not None else 2 * n

    J, JWJ, lam_min, lam_max = curvature_at(
        model, pilot, W, None if anchors is None else anchors["J"])
    radius = radius_const * math.sqrt((k + 2.0 * math.log(max(n, 3)))
                                      / (n * lam_min)) if use_tether else 0.0
    w_bar = float(torch.linalg.eigvalsh(0.5 * (W + W.t()))[-1])
    lam_hat = model.hessian_envelope(pilot)
    c_bar = model.moment_bound(pilot)
    setup_rows += 2 * n
    c_mu_min = 2.0 * max(c_bar * w_bar, lam_min)
    C_mu = c_mu_min if c_mu is None else float(c_mu)
    if c_mu is not None and C_mu < c_mu_min:
        print(f"warning: C_mu = {C_mu:.3g} is below the theory minimum "
              f"2 max(Cbar w_bar, lambda_J) = {c_mu_min:.3g}")
    mu = C_mu * (1.0 + lam_hat) if use_tether else 0.0

    if precondition:
        H = n * JWJ + 1e-6 * torch.eye(k, dtype=dtype, device=device)
        M = torch.linalg.inv(H)
        M = 0.5 * (M + M.t())
        Mchol = torch.linalg.cholesky(M)
        gamma = 0.05 if step_size is None else float(step_size)
    else:
        M = torch.eye(k, dtype=dtype, device=device)
        Mchol = M
        gamma = (0.1 / max(lam_max * n, 1.0)) if step_size is None \
            else float(step_size)
    b_max = int(n if max_batch_size is None else max_batch_size)
    batch_size = int(min(b_max, batch_size))

    prox = use_tether and mu > 0 and tether_step == "proximal"
    if anchors is None:
        anchors = anchor_pass(model, pilot)
        setup_rows += n
    probs = None
    if rows == "weighted":
        Hp = n * JWJ + 1e-6 * torch.eye(k, dtype=dtype, device=device)
        Mp = torch.linalg.inv(Hp)
        probs = row_probabilities(model, pilot, 0.5 * (Mp + Mp.t()),
                                  defensive=row_defensive, reach=row_reach)
        if probs is None:
            print("note: size-proportional rows need the IVQR model; "
                  "drawing rows uniformly")
    oracle = TaylorOracle(model, pilot, max(2, batch_size), W, anchors,
                          probs=probs, radius=radius,
                          mu=0.0 if prox else mu,
                          inv_temp=inv_temp, generator=g,
                          independent=independent_batches,
                          kind=oracle_kind, cache=anchor_cache)
    setup_rows += oracle.cache_rows
    row_info = dict(kind="weighted" if probs is not None else "uniform",
                    defensive=row_defensive if probs is not None else None,
                    reach=row_reach if probs is not None else None)
    if probs is not None:
        pn = probs * n
        row_info.update(
            kish=float(1.0 / (n * probs.pow(2).sum())),
            max_factor=float(1.0 / pn.min()),
            top1=float(torch.topk(probs, max(1, n // 100)).values.sum()))
    lam_M, Q_M = torch.linalg.eigh(M)

    def probe(center, P=16, R=probe_reps):
        """Oracle constants of Conditions R.2 and R.3 at the current b.

        ell2: mean-square Lipschitz constant of Lemma 4(iv), from pairs
        center +/- disp/2 (|disp| = 1 in the update metric) that SHARE their
        batches. noise: tr Var(D | theta) / d at P points drawn from the
        Laplace approximation, where the chain lives. Both in the metric
        phi = Mchol^{-1} theta, where the drift is Mchol' D and m = 1 (m_n
        if not preconditioned). One pair of batches per draw serves all
        3P points."""
        nonlocal setup_rows
        dirs = torch.randn(P, k, generator=g, device=device, dtype=dtype)
        dirs = dirs / dirs.norm(dim=1, keepdim=True)
        z = torch.randn(P, k, generator=g, device=device, dtype=dtype)
        if precondition:
            disp, typ = dirs @ Mchol.t(), z @ Mchol.t()
            denom = torch.ones(P, dtype=dtype, device=device)
        else:
            sd = 1.0 / math.sqrt(max(0.5 * lam_min * n, 1.0))
            disp, typ = sd * dirs, sd * z
            denom = disp.pow(2).sum(1)
        X = torch.cat([center + 0.5 * disp, center - 0.5 * disp,
                       center + typ])
        pair, at_typ = [], []
        with torch.no_grad():
            for _ in range(R):
                setup_rows += oracle.rows_per_chain_step * 3 * P
                iI, iJ = oracle._draw_idx(1)[0], oracle._draw_idx(1)[0]
                D = oracle.score(X, iI, iJ)
                if precondition:
                    D = D @ Mchol
                pair.append((D[:P] - D[P:2 * P]).pow(2).sum(1) / denom)
                at_typ.append(D[2 * P:])
        ell2 = float(torch.cat(pair).mean())
        noise = float(torch.stack(at_typ).var(dim=0).sum(-1).mean()) / k
        return ell2, noise

    m_M = 1.0 if precondition else max(0.5 * lam_min * n, 1.0)
    growth = dict(enabled=bool(batch_growth), initial=int(batch_size),
                  noise_tol=rule_tol, max_batch_size=b_max,
                  history=[])
    ell2 = noise = None
    exact_probe = (batch_growth and probe_kind == "exact"
                   and isinstance(oracle, TaylorOracle)
                   and _is_linear_threshold(model) and precondition)
    if exact_probe:
        gp = torch.Generator(device=device).manual_seed(seed + 1)
        zp = torch.randn(16, k, generator=gp, device=device, dtype=dtype)
        pts = pilot.unsqueeze(0) + zp @ Mchol.t()
        tA, tB = oracle.exact_noise_coef(pts, Mchol)
        setup_rows += 16 * 2 * n
        gamma0 = gamma
        for _ in range(4):
            b_exact = solve_batch(tA, tB, gamma, rule_tol, b_min=1,
                                  b_max=b_max)
            batch_size = max(b_exact, int(min_batch))
            if b_max is not None:
                batch_size = min(batch_size, int(b_max))
            oracle.b = int(batch_size)
            ell2, _ = probe(pilot, R=8)
            noise = TaylorOracle.noise_of(tA, tB, batch_size)
            gamma_r2 = 0.5 * m_M / ell2 if ell2 > 0 else float("inf")
            share = gamma * noise
            growth["history"].append(dict(
                b=int(batch_size), ell2=ell2, noise=noise, gamma=gamma,
                noise_share=share, r2_bites=gamma_r2 < gamma,
                r3_bites=share > rule_tol * 1.0001, exact=True,
                coefA=tA, coefB=tB, b_exact=int(b_exact),
                b_floor=int(min_batch)))
            if step_size is not None or gamma_r2 >= gamma:
                break
            gamma = gamma_r2
    if (batch_growth or step_size is None) and not exact_probe:
        if batch_growth and batch_size < int(min_batch):
            batch_size = max(2, int(min_batch))
            if b_max is not None:
                batch_size = min(batch_size, int(b_max))
            oracle.b = int(batch_size)
        gamma0 = gamma
        while True:
            oracle.b = int(batch_size)
            ell2, noise = probe(pilot)
            gamma_r2 = 0.5 * m_M / ell2 if ell2 > 0 else float("inf")
            gamma_try = gamma0 if step_size is not None \
                else min(gamma0, gamma_r2)
            share = gamma_try * noise
            r2_bites, r3_bites = gamma_r2 < gamma0, share > rule_tol
            growth["history"].append(dict(
                b=int(batch_size), ell2=ell2, noise=noise, gamma=gamma_try,
                noise_share=share, r2_bites=r2_bites, r3_bites=r3_bites))
            if not (batch_growth and (r2_bites or r3_bites)) \
                    or batch_size >= b_max:
                break
            batch_size = min(2 * int(batch_size), b_max)
        gamma = gamma_try
        if batch_growth and (r2_bites or r3_bites):
            why = (f"Condition R.2 still caps the step at {gamma_r2:.3g}"
                   if r2_bites else f"the noise share is {share:.3g} > "
                   f"the target {rule_tol:.3g} (Condition R.3)")
            print(f"note: batch growth stopped at b = {batch_size} "
                  f"(BATCH_MAX) and {why}. At b = n a full-data gradient "
                  "sampler (MALA, HMC) costs no more per step.")
    growth["final"] = int(batch_size)
    oracle.b = int(batch_size)
    if step_size is None:
        L_glob = 1.0 if precondition else lam_max * n
        gamma_local = gamma
        if use_tether and mu > 0 and not prox:
            L_glob = L_glob + 2.0 * mu * n * float(lam_M[-1])
        gamma = min(gamma, 1.0 / (m_M + L_glob))
        if gamma < 0.1 * gamma_local:
            print(f"note: the explicit tether step caps gamma at {gamma:.3g} "
                  f"(local rule {gamma_local:.3g}). The autocorrelation time "
                  f"is about {2.0 / (gamma * m_M):.0f} iterations, so "
                  f"N_KEEP should be a large multiple of it, or use "
                  f"TETHER_STEP = 'proximal'.")

    Hl = n * JWJ + 1e-6 * torch.eye(k, dtype=dtype, device=device)
    Hli = torch.linalg.inv(Hl)
    Lap = torch.linalg.cholesky(0.5 * (Hli + Hli.t()))
    z0 = torch.randn(n_chains, k, generator=g, device=device, dtype=dtype)
    theta = pilot.unsqueeze(0) + 2.0 * spread * (z0 @ Lap.t())
    kern = dict(gamma=gamma, M=M, Mchol=Mchol, Q=Q_M, lam=lam_M)

    xi_prev = [torch.randn(n_chains, k, generator=g, device=device,
                           dtype=dtype)]

    def step(th):
        gm, Mk, Lk = kern["gamma"], kern["M"], kern["Mchol"]
        D = oracle.score(th)
        xi = torch.randn(n_chains, k, generator=g, device=device, dtype=dtype)
        if update == "lm":
            eta = math.sqrt(0.5 * gm) * (xi + xi_prev[0])
            xi_prev[0] = xi
        else:
            eta = math.sqrt(2.0 * gm) * xi
        if precondition:
            th = th - gm * (D @ Mk.t()) + eta @ Lk.t()
        else:
            th = th - gm * D + eta
        if prox:
            th, _ = tether_prox(th, pilot, 0.5 * radius, mu, n, gm,
                                kern["Q"], kern["lam"])
        return th

    t_setup = sw.lap()
    for _ in range(n_burnin):
        theta = step(theta)
    gamma, M, Mchol = kern["gamma"], kern["M"], kern["Mchol"]
    t_burn = sw.lap()
    n_store = n_keep // thin
    draws = torch.empty(n_store, n_chains, k, dtype=dtype)
    active = 0
    j = 0
    for i in range(n_keep):
        theta = step(theta)
        if radius > 0:
            dist = torch.linalg.norm(theta - pilot.unsqueeze(0), dim=1)
            active += int((dist > 0.5 * radius).sum())
        if i % thin == 0 and j < n_store:
            draws[j] = theta.detach().cpu()
            j += 1
    t_samp = sw.lap()
    per_it = oracle.rows_per_chain_step * n_chains
    if oracle.cache is None and not oracle.independent:
        per_it = (oracle.rows_per_chain_step // 2) * (n_chains + 1)

    info = dict(sampler="sgld", pilot=pilot.detach().cpu(), step_size=gamma,
                batch_size=batch_size, control_variates=control_variates,
                precondition=precondition, radius=radius, mu=mu, n=n,
                tether_step=tether_step if mu > 0 else "none",
                C_mu=C_mu, C_mu_min=c_mu_min, Lambda_hat=lam_hat,
                C_bar=c_bar, w_bar=w_bar,
                lam_min=lam_min, lam_max=lam_max, ell2=ell2, noise=noise,
                batch_growth=growth,
                tether_active_frac=(active / (n_keep * n_chains)
                                    if radius > 0 else float("nan")),
                M=M.detach().cpu(), Mchol=Mchol.detach().cpu(),
                inv_temp=inv_temp, seconds=t_burn + t_samp,
                oracle=oracle_kind, update=update,
                independent_batches=oracle.independent,
                anchor_cache=oracle.cache is not None,
                rows_per_chain_step=oracle.rows_per_chain_step,
                rows=row_info,
                timing=dict(setup=t_setup, burnin=t_burn, sampling=t_samp),
                cost=dict(setup=setup_rows, burnin=per_it * n_burnin,
                          sampling=per_it * n_keep))
    return LTEResult(draws[:j], list(model.param_names),
                     torch.ones(n_chains), info), oracle


def run_ensemble_mh(log_target, center, cov, param_names, n_chains=8,
                    n_burnin=4_000, n_keep=8_000, scale=1.0, spread=2.0,
                    seed=0, n_rows=0) -> LTEResult:
    """Independent RWM chains advanced in lockstep (parallel across chains).
    ``n_rows`` (rows per log-target evaluation) feeds the cost ledger."""
    device, dtype, k = center.device, center.dtype, center.numel()
    g = torch.Generator(device=device).manual_seed(seed)
    sw = Stopwatch(device)
    L = torch.linalg.cholesky(scale * (2.38 ** 2 / k) * cov)
    z0 = torch.randn(n_chains, k, generator=g, device=device, dtype=dtype)
    theta = center.unsqueeze(0) + spread * (z0 @ L.t())
    lp = log_target(theta)

    def step(theta, lp):
        prop = theta + torch.randn(n_chains, k, generator=g, device=device,
                                   dtype=dtype) @ L.t()
        lp_prop = log_target(prop)
        acc = torch.log(torch.rand(n_chains, generator=g, device=device,
                                   dtype=dtype)) < (lp_prop - lp)
        return (torch.where(acc.unsqueeze(1), prop, theta),
                torch.where(acc, lp_prop, lp), acc)

    t_setup = sw.lap()
    for _ in range(n_burnin):
        theta, lp, _ = step(theta, lp)
    t_burn = sw.lap()
    draws = torch.empty(n_keep, n_chains, k, dtype=dtype)
    accept = torch.zeros(n_chains, dtype=dtype, device=device)
    for i in range(n_keep):
        theta, lp, acc = step(theta, lp)
        accept += acc.to(dtype)
        draws[i] = theta.detach().cpu()
    t_samp = sw.lap()
    per_it = n_rows * n_chains
    return LTEResult(draws, list(param_names), (accept / n_keep).cpu(),
                     dict(sampler="ensemble-rwm", seconds=t_burn + t_samp,
                          timing=dict(setup=t_setup, burnin=t_burn,
                                      sampling=t_samp),
                          cost=dict(setup=per_it, burnin=per_it * n_burnin,
                                    sampling=per_it * n_keep)))


class FullDataTarget:
    """log p = -(n/2) gbar_h' W gbar_h + log prior and its gradient, on all
    rows in chunks, batched over chains. Counts row evaluations."""

    def __init__(self, model, W, chunk=131_072):
        self.model, self.W, self.n = model, W, model.n_obs
        self.chunks = [torch.arange(s0, min(self.n, s0 + chunk),
                                    device=model.device)
                       for s0 in range(0, self.n, chunk)]
        self.rows = 0

    def __call__(self, theta):
        g_sum = J_sum = None
        for idx in self.chunks:
            gb, Jb = self.model.batch_moment_and_jacobian(theta, idx)
            b = int(idx.numel())
            g_sum = gb * b if g_sum is None else g_sum + gb * b
            J_sum = Jb * b if J_sum is None else J_sum + Jb * b
        self.rows += self.n * theta.shape[0]
        gbar, J = g_sum / self.n, J_sum / self.n
        Wg = gbar @ self.W
        logp = (-0.5 * self.n * (gbar * Wg).sum(-1)
                + self.model.log_prior(theta))
        grad = (-self.n * torch.einsum("cmk,cm->ck", J, Wg)
                + self.model.log_prior_grad(theta))
        return torch.nan_to_num(logp, nan=float("-inf")), grad


class DualAveraging:
    """Step-size adaptation of Hoffman and Gelman (2014), Algorithm 5."""

    def __init__(self, eps0, target, gamma=0.05, t0=10.0, kappa=0.75):
        self.mu, self.target = math.log(10.0 * eps0), target
        self.gamma, self.t0, self.kappa = gamma, t0, kappa
        self.Hbar, self.log_eps, self.log_eps_bar, self.t = \
            0.0, math.log(eps0), math.log(eps0), 0

    def update(self, accept_prob):
        self.t += 1
        eta = 1.0 / (self.t + self.t0)
        self.Hbar = (1 - eta) * self.Hbar + eta * (self.target - accept_prob)
        self.log_eps = self.mu - math.sqrt(self.t) / self.gamma * self.Hbar
        w = self.t ** (-self.kappa)
        self.log_eps_bar = w * self.log_eps + (1 - w) * self.log_eps_bar
        return math.exp(self.log_eps)

    @property
    def final(self):
        return math.exp(self.log_eps_bar)


def run_gradient_baseline(kind, model, W, pilot, M, n_chains=8, n_burnin=1_000,
                          n_keep=4_000, path_length=1.5, spread=2.0, seed=0,
                          jitter=0.2, max_leapfrog=64) -> LTEResult:
    """Preconditioned MALA (kind = "mala") or HMC (kind = "hmc") on the
    full-data smoothed quasi-posterior, with the same W, pilot and
    M = (n G'WG)^{-1} as LTE-SGLD.

    MALA proposes theta + (eps^2/2) M grad log p + eps M^{1/2} xi with the
    Metropolis--Hastings correction, eps adapted in burn-in by dual
    averaging (Hoffman and Gelman 2014) towards acceptance 0.574 (Roberts and
    Rosenthal 1998). HMC uses mass matrix M^{-1}, ceil(path_length / eps)
    leapfrog steps, eps jittered by +/- 20 per cent per iteration, and dual
    averaging towards acceptance 0.8. No tether: the chains start at the
    pilot, where the tether is inactive (LTE-SGLD reports its activity).
    """
    dev, dt, k = model.device, model.dtype, model.n_params
    g = torch.Generator(device=dev).manual_seed(seed)
    sw = Stopwatch(dev)
    W = W.to(dev, dt)
    M = M.to(dev, dt)
    L = torch.linalg.cholesky(0.5 * (M + M.t()))
    target = FullDataTarget(model, W)
    theta = pilot.to(dev, dt).unsqueeze(0) + spread * (torch.randn(
        n_chains, k, generator=g, device=dev, dtype=dt) @ L.t())
    logp, grad = target(theta)
    t_setup = sw.lap()
    rows_setup, target.rows = target.rows, 0
    mala = kind == "mala"
    eps = 0.8 * k ** (-1 / 6) if mala else 0.5
    da = DualAveraging(eps, 0.574 if mala else 0.8)
    leap = [0, 0]

    def finish(theta, logp, grad, prop, lp_p, gr_p, log_a):
        log_a = torch.where(torch.isfinite(log_a), log_a,
                            torch.full_like(log_a, float("-inf")))
        u = torch.rand(n_chains, generator=g, device=dev, dtype=dt)
        acc = torch.log(u) < log_a
        return (torch.where(acc.unsqueeze(1), prop, theta),
                torch.where(acc, lp_p, logp),
                torch.where(acc.unsqueeze(1), gr_p, grad), acc,
                float(torch.exp(log_a.clamp(max=0.0)).mean()))

    def step(theta, logp, grad, eps):
        if mala:
            xi = torch.randn(n_chains, k, generator=g, device=dev, dtype=dt)
            dz = 0.5 * eps ** 2 * (grad @ L) + eps * xi
            prop = theta + dz @ L.t()
            lp_p, gr_p = target(prop)
            rev = -dz - 0.5 * eps ** 2 * (gr_p @ L)
            log_a = (lp_p - logp - (rev ** 2).sum(-1) / (2 * eps ** 2)
                     + (xi ** 2).sum(-1) / 2)
            return finish(theta, logp, grad, prop, lp_p, gr_p, log_a)
        e = eps * (1.0 + jitter * (2.0 * float(torch.rand(
            1, generator=g, device=dev, dtype=dt)) - 1.0))
        nL = int(max(1, min(max_leapfrog, math.ceil(path_length / e))))
        leap[0] += nL
        leap[1] += 1
        p0 = torch.randn(n_chains, k, generator=g, device=dev, dtype=dt)
        p = p0 + 0.5 * e * (grad @ L)
        x, lp_x, gr_x = theta, logp, grad
        for i in range(nL):
            x = x + e * (p @ L.t())
            lp_x, gr_x = target(x)
            if i < nL - 1:
                p = p + e * (gr_x @ L)
        p = p + 0.5 * e * (gr_x @ L)
        log_a = (lp_x - logp) - 0.5 * ((p ** 2).sum(-1) - (p0 ** 2).sum(-1))
        return finish(theta, logp, grad, x, lp_x, gr_x, log_a)

    for _ in range(n_burnin):
        theta, logp, grad, _, ap = step(theta, logp, grad, eps)
        eps = da.update(ap)
    eps = da.final
    t_burn = sw.lap()
    rows_burn, target.rows = target.rows, 0
    leap[:] = [0, 0]
    draws = torch.empty(n_keep, n_chains, k, dtype=dt)
    accept = torch.zeros(n_chains, dtype=dt, device=dev)
    for i in range(n_keep):
        theta, logp, grad, acc, _ = step(theta, logp, grad, eps)
        accept += acc.to(dt)
        draws[i] = theta.detach().cpu()
    t_samp = sw.lap()
    info = dict(sampler=kind, step_size=eps, seconds=t_burn + t_samp,
                mean_leapfrog=(leap[0] / max(1, leap[1])) if not mala else 1,
                timing=dict(setup=t_setup, burnin=t_burn, sampling=t_samp),
                cost=dict(setup=rows_setup, burnin=rows_burn,
                          sampling=target.rows))
    return LTEResult(draws, list(model.param_names),
                     (accept / n_keep).cpu(), info)


def efficiency(res: LTEResult, tol=0.05, shared_s=0.0) -> dict:
    """min/median ESS, ESS per sampling second, sampling row evaluations per
    effective draw, and the projected wall-clock until the Monte Carlo SE of
    every posterior mean is below ``tol`` posterior SDs (min ESS >= 1/tol^2):
    every phase before sampling, plus ``shared_s`` (a pilot shared by all
    samplers), plus the sampling time that ESS needs at the observed rate."""
    ess = res.ess
    tm = res.info.get("timing", {})
    samp = float(tm.get("sampling", float("nan")))
    fixed = shared_s + sum(float(v) for key, v in tm.items()
                           if key != "sampling")
    mn = float(ess.min())
    rate = mn / samp if samp > 0 else float("nan")
    rows = res.info.get("cost", {}).get("sampling")
    return dict(min_ess=mn, median_ess=float(ess.median()), sampling_s=samp,
                total_s=fixed + samp, ess_per_s=rate,
                rows_per_ess=float(rows) / mn if rows and mn > 0
                else float("nan"),
                time_to_tol=fixed + (1.0 / tol ** 2) / rate if rate > 0
                else float("inf"), rhat_max=float(res.rhat.max()))


def print_cost_table(results: dict, tol=0.05, shared_s=0.0):
    print(f"tolerance: Monte Carlo SE <= {tol:g} posterior SD for every "
          f"parameter (min ESS >= {1 / tol ** 2:.0f})")
    print(f"{'sampler':<16}{'total s':>9}{'sampl. s':>10}{'min ESS':>9}"
          f"{'med ESS':>9}{'ESS/s':>9}{'rows/ESS':>11}{'R-hat':>7}"
          f"{'to tol s':>10}")
    for name, res in results.items():
        e = efficiency(res, tol, shared_s)
        print(f"{name:<16}{e['total_s']:>9.1f}{e['sampling_s']:>10.1f}"
              f"{e['min_ess']:>9.0f}{e['median_ess']:>9.0f}"
              f"{e['ess_per_s']:>9.1f}{e['rows_per_ess']:>11.3g}"
              f"{e['rhat_max']:>7.3f}{e['time_to_tol']:>10.1f}")
    print(f"Totals include the shared pilot and anchor pass ({shared_s:.1f}s). "
          "ESS/s is min ESS per\nsampling second. rows/ESS counts "
          "observation-level evaluations in the sampling\nphase per effective "
          "draw, a hardware-free cost. 'to tol' is the projected wall-clock\n"
          "until the tolerance is met.")


def trajectory_inference(model: GMMModel, res: LTEResult, W: torch.Tensor,
                         ci_level=0.90, hac_lags=0) -> dict:
    """Point estimate, quantile intervals, sandwich intervals, IM check, J."""
    n, k = model.n_obs, model.n_params
    flat = res.flat
    theta_hat = flat.mean(0)
    Sigma_hat = torch.cov(flat.t(), correction=0)
    Jinv_hat = n * Sigma_hat
    a = (1.0 - ci_level) / 2.0
    q_lo, q_hi = res.quantiles((a, 1.0 - a))

    th = theta_hat.to(model.device, model.dtype)
    all_idx = torch.arange(n, device=model.device)
    gbar, G = model.batch_moment_and_jacobian(th.unsqueeze(0), all_idx)
    gbar, G = gbar[0], G[0]
    psi = model.moment_contributions(th.unsqueeze(0))[0]
    V = long_run_variance(psi - psi.mean(0), hac_lags)
    Wd = W.to(model.device, model.dtype)
    Omega = (G.t() @ Wd @ V @ Wd @ G).cpu()
    Jmat = (G.t() @ Wd @ G).cpu()
    sand = Jinv_hat @ Omega @ Jinv_hat / n
    se_sand = sand.diag().clamp(min=0).sqrt()
    zq = norm_ppf(1.0 - a)
    se_traj = Sigma_hat.diag().sqrt()
    out = dict(theta_hat=theta_hat, Sigma_hat=Sigma_hat, q_lo=q_lo,
               q_hi=q_hi, se_traj=se_traj, se_sand=se_sand,
               ci_sand_lo=theta_hat - zq * se_sand,
               ci_sand_hi=theta_hat + zq * se_sand,
               Jmat=Jmat, Omega=Omega, im_ratio=se_traj / se_sand)
    p = gbar.numel()
    if p > k:
        Jstat = float(n * gbar @ Wd @ gbar)
        out["J_stat"], out["J_df"] = Jstat, p - k
        out["J_pval"] = chi2_sf(Jstat, p - k)
    return out


def print_inference(inf: dict, names, truth=None, ci_level=0.90):
    pct = int(round(100 * ci_level))
    head = (f"{'param':>8} {'theta_hat':>10} {'traj.sd':>8} "
            f"{'quantile ' + str(pct) + '% CI':>22} {'sand.se':>8} "
            f"{'sandwich ' + str(pct) + '% CI':>22} {'sd ratio':>8}")
    if truth is not None:
        head += f" {'truth':>8}"
    print(head)
    for j, nm in enumerate(names):
        row = (f"{nm:>8} {inf['theta_hat'][j]:>+10.4f} "
               f"{inf['se_traj'][j]:>8.4f} "
               f"[{inf['q_lo'][j]:>+8.4f},{inf['q_hi'][j]:>+8.4f}]   "
               f"{inf['se_sand'][j]:>8.4f} "
               f"[{inf['ci_sand_lo'][j]:>+8.4f},{inf['ci_sand_hi'][j]:>+8.4f}]"
               f"   {inf['im_ratio'][j]:>8.3f}")
        if truth is not None:
            row += f" {float(truth[j]):>+8.3f}"
        print(row)
    print("sd ratio = trajectory sd / sandwich se. Values near 1 are what the "
          "generalised\ninformation equality predicts (quantile intervals "
          "valid). Large departures\npoint at the weighting.")
    if "J_stat" in inf:
        print(f"Hansen J = {inf['J_stat']:.3f} on {inf['J_df']} df, "
              f"p-value {inf['J_pval']:.3f}")


def sample_event_diagnostics(model, res, oracle, pilot, W, theta_hat,
                             seed=0) -> dict:
    """Events on the realised sample under which the sampler theory holds."""
    n, k = model.n_obs, model.n_params
    info = res.info
    out = {}
    _, _, lam_min, lam_max = curvature_at(model, pilot, W)
    out["lambda_min(G'WG) at pilot"] = lam_min
    out["condition number of G'WG"] = lam_max / lam_min
    r = info["radius"]
    th = theta_hat.to(model.device, model.dtype)
    out["sqrt(n)|theta_hat - pilot|"] = math.sqrt(n) * float(
        (th - pilot).norm())
    out["sqrt(n) r_n (tether radius)"] = math.sqrt(n) * r
    out["tether active fraction"] = info["tether_active_frac"]

    with torch.no_grad():
        S = 256
        Ds = torch.stack([oracle.score(th.unsqueeze(0))[0] for _ in range(S)])
        Sig = torch.cov(Ds.t())
        L = info["Mchol"].to(model.device, model.dtype)
        A = L.t() @ Sig @ L
        out["noise-dominance ratio"] = 0.5 * info["step_size"] * float(
            torch.linalg.eigvalsh(0.5 * (A + A.t()))[-1])

    if r > 0:
        g = torch.Generator(device=model.device).manual_seed(seed)
        P = 32
        dirs = torch.randn(P, k, generator=g, device=model.device,
                           dtype=model.dtype)
        dirs = dirs / dirs.norm(dim=1, keepdim=True)
        rad = 2 * r * torch.rand(P, 1, generator=g, device=model.device,
                                 dtype=model.dtype) ** (1.0 / k)
        probes = pilot.unsqueeze(0) + rad * dirs
        sq = model.per_obs_jacobian_sqnorm(probes)
        if sq is not None:
            out["local Jacobian envelope v_n(2 r_n)"] = float(
                sq.max(dim=0).values.mean())
    return out


def s_statistic(model: GMMModel, theta: torch.Tensor, chunk=256):
    """Stock-Wright S-statistic n gbar' S(theta)^{-1} gbar, per row of theta,
    and the Lindeberg ratio max_i |psi_i - gbar|^2 / sum_i |psi_i - gbar|^2.

    Uses the smoothed moments and the continuously updated, centred S. Under
    the hypothesis that theta is a root, and provided no single observation
    dominates (small Lindeberg ratio, the negligibility condition of the
    paper's Section 3.4), it is asymptotically chi-squared with p degrees of
    freedom. When one term dominates, S degenerates towards 1 whatever theta
    is, so the ratio is returned to screen such points out.
    """
    S_out, L_out = [], []
    n = model.n_obs
    for s in range(0, theta.shape[0], chunk):
        psi = model.smoothed_moment_contributions(theta[s:s + chunk])
        gbar = psi.mean(1)
        cpsi = psi - gbar.unsqueeze(1)
        sq = cpsi.pow(2).sum(-1)
        L_out.append(sq.max(1).values / sq.sum(1).clamp(min=1e-300))
        S = cpsi.transpose(1, 2) @ cpsi / n
        S = S + 1e-10 * torch.eye(S.shape[-1], dtype=S.dtype, device=S.device)
        S_out.append(n * torch.einsum("ci,ci->c", gbar,
                                      torch.linalg.solve(S, gbar)))
    return torch.cat(S_out), torch.cat(L_out)


def identification_check(model, theta_hat, Sigma_hat, pilot, n_points=20_000,
                         halfwidth=2.0, far=6.0, alpha=0.05,
                         max_lindeberg=0.05, seed=0) -> dict:
    """Falsification check for global identification (Section 4.2).

    Random search over the box pilot +/- halfwidth for points that are far
    from theta_hat (Mahalanobis distance above ``far`` under the trajectory
    covariance), at which the S-statistic is calibrated (Lindeberg ratio at
    most ``max_lindeberg``), and at which S does not reject at level alpha.
    Such a point is a candidate second root, and finding one falsifies
    global identification. Finding none establishes nothing outside the box,
    nor at points excluded by the Lindeberg screen, which are counted.
    """
    k = model.n_params
    dev, dt = model.device, model.dtype
    g = torch.Generator(device=dev).manual_seed(seed)
    th = theta_hat.to(dev, dt)
    lo = pilot - halfwidth
    hi = pilot + halfwidth
    U = torch.rand(n_points, k, generator=g, device=dev, dtype=dt)
    pts = lo.unsqueeze(0) + (hi - lo).unsqueeze(0) * U
    Sinv = torch.linalg.inv(Sigma_hat.to(dev, dt))

    def maha(x):
        d = x - th.unsqueeze(0)
        return torch.einsum("ci,ij,cj->c", d, Sinv, d).clamp(min=0).sqrt()

    S, lind = s_statistic(model, pts)
    crit = chi2_ppf(1.0 - alpha, model.Z.shape[1])
    far_mask = maha(pts) > far
    ok_mask = far_mask & (lind <= max_lindeberg)
    S_hat = float(s_statistic(model, th.unsqueeze(0))[0][0])
    res = dict(crit=crit, S_at_theta_hat=S_hat, n_far=int(far_mask.sum()),
               n_screened=int((far_mask & ~ok_mask).sum()))
    if int(ok_mask.sum()) == 0:
        res.update(min_far_S=float("nan"), flag=False, candidate=None)
        return res
    order = torch.argsort(S[ok_mask])[:5]
    cands = pts[ok_mask][order]
    best_S, best_t = float("inf"), None
    for c in cands:
        cur = c.clone()
        curS = float(s_statistic(model, c[None])[0][0])
        step = 0.1 * halfwidth
        for _ in range(60):
            prop = cur.unsqueeze(0) + step * torch.randn(
                16, k, generator=g, device=dev, dtype=dt)
            prop = torch.maximum(torch.minimum(prop, hi), lo)
            Sp, Lp = s_statistic(model, prop)
            valid = (maha(prop) > far) & (Lp <= max_lindeberg)
            if valid.any():
                Sv = torch.where(valid, Sp, torch.full_like(Sp, float("inf")))
                jb = int(torch.argmin(Sv))
                if float(Sv[jb]) < curS:
                    cur, curS = prop[jb], float(Sv[jb])
                    continue
            step *= 0.8
        if curS < best_S:
            best_S, best_t = curS, cur
    res.update(min_far_S=best_S, flag=best_S < crit,
               candidate=None if best_t is None else best_t.cpu())
    return res


def plot_overlay(res_sgld, res_mcmc, truth, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("(matplotlib unavailable, skipping plot)")
        return
    k = res_sgld.flat.shape[1]
    fig, axes = plt.subplots(1, k, figsize=(3.2 * k, 3.0), squeeze=False)
    for j, ax in enumerate(axes[0]):
        if res_mcmc is not None:
            ax.hist(res_mcmc.flat[:, j].numpy(), bins=60, density=True,
                    alpha=0.5, label="RW Metropolis")
        ax.hist(res_sgld.flat[:, j].numpy(), bins=60, density=True,
                alpha=0.5, label="LTE-SGLD")
        if truth is not None:
            ax.axvline(float(truth[j]), color="k", lw=1, ls="--")
        ax.set_title(res_sgld.param_names[j])
        if j == 0:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"saved {path}")


def build_example(example, n, device):
    common = dict(prior=PRIOR, prior_sd=PRIOR_SD, prior_box=PRIOR_BOX,
                  device=device, hac_lags=HAC_LAGS)
    if example == "ivqr":
        Y, Z = simulate_quantile_iv(
            n=n, seed=DATA_SEED, device=device, n_reg=IVQR_N_REG,
            covariates=IVQR_COVARIATES, corr=IVQR_COV_CORR,
            scale=IVQR_LOGNORMAL_SCALE, upper=IVQR_UNIFORM_UPPER,
            hetero=IVQR_HETERO, theta0=IVQR_THETA0)
        model = QuantileIVSmoothed(Y, Z, tau=TAU, kernel=KERNEL,
                                   bandwidth_const=BANDWIDTH_CONST, **common)
        truth = population_ivqr_params(TAU, n_reg=IVQR_N_REG,
                                       hetero=IVQR_HETERO, theta0=IVQR_THETA0)
        mode = "closed_form" if IVQR_WEIGHTING == "closed_form" \
            else "cue_at_pilot"
        cov = (f"lognormal(scale {IVQR_LOGNORMAL_SCALE:g})"
               if IVQR_COVARIATES == "lognormal"
               else f"uniform(0, {IVQR_UNIFORM_UPPER:g})")
        desc = (f"smoothed IVQR, tau = {TAU}, n = {n}, kernel = {KERNEL}, "
                f"h = {model.bandwidth:.4f}, weighting = {IVQR_WEIGHTING}\n"
                f"design: {IVQR_N_REG} {cov} regressors, correlation "
                f"{IVQR_COV_CORR:g}, sigma(D) {IVQR_HETERO}")
    elif example == "nlgmm":
        Y, X, Z, truth = simulate_nonlinear_iv(
            n=n, seed=DATA_SEED, theta0=NLGMM_THETA0, rho=NLGMM_ENDOGENEITY,
            sigma=NLGMM_NOISE_SD, n_instr=NLGMM_N_INSTR,
            n_endog=NLGMM_N_ENDOG, n_exog=NLGMM_N_EXOG,
            first_stage=NLGMM_FIRST_STAGE, instr_dist=NLGMM_INSTR_DIST,
            device=device)
        model = NonlinearIVGMM(Y, X, Z, **common)
        mode = "two_step"
        desc = (f"nonlinear IV GMM, exp mean, n = {n}, p = {Z.shape[1]}, "
                f"d = {X.shape[1]}, two-step efficient weighting\n"
                f"design: {NLGMM_N_INSTR} {NLGMM_INSTR_DIST} instruments, "
                f"{NLGMM_N_ENDOG} endogenous and {NLGMM_N_EXOG} exogenous "
                f"regressors, first stage {NLGMM_FIRST_STAGE:g}, "
                f"endogeneity {NLGMM_ENDOGENEITY:g}")
    else:
        raise ValueError("EXAMPLE must be 'ivqr' or 'nlgmm'")
    return model, truth, mode, desc


def main():
    global EXAMPLE, N_OBS, TAU, N_BURNIN, N_KEEP, MCMC_BURNIN, MCMC_KEEP
    global RUN_MCMC, ID_CHECK_POINTS, MAKE_PLOTS, TETHER_STEP, PILOT
    global BASELINES, MALA_BURNIN, MALA_KEEP, HMC_BURNIN, HMC_KEEP
    global DATA_SEED, IVQR_N_REG, IVQR_COVARIATES, IVQR_COV_CORR, IVQR_HETERO
    global IVQR_LOGNORMAL_SCALE, IVQR_UNIFORM_UPPER
    global NLGMM_N_INSTR, NLGMM_N_ENDOG, NLGMM_N_EXOG, NLGMM_FIRST_STAGE
    global NLGMM_ENDOGENEITY, NLGMM_INSTR_DIST
    global BATCH_SIZE, BATCH_GROWTH, NOISE_TOL, BANDWIDTH_CONST
    global ORACLE, UPDATE, PROBE, INDEPENDENT_BATCHES, KERNEL
    global MIN_BATCH, RUN_DIAGNOSTICS, ABLATION, ANCHOR_CACHE
    global CH_MH_BURNIN, CH_MH_KEEP, MCMC_BURNIN, MCMC_KEEP
    global ROWS, ROW_DEFENSIVE, ROW_REACH, SAVE_DRAWS
    ap = argparse.ArgumentParser(description="Standalone LTE-SGLD "
                                 "(preamble values are the defaults)")
    ap.add_argument("--example", choices=["ivqr", "nlgmm"], default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--quick", action="store_true",
                    help="short runs for a smoke test")
    ap.add_argument("--no-mcmc", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--tether-step", choices=["proximal", "explicit"],
                    default=None)
    ap.add_argument("--pilot", choices=["gauss_newton", "one_pass"],
                    default=None)
    ap.add_argument("--baselines", type=str, default=None,
                    help="comma-separated subset of mh,mala,hmc ('none' "
                         "for none)")
    ap.add_argument("--data-seed", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--no-batch-growth", action="store_true")
    ap.add_argument("--noise-tol", type=float, default=None)
    ap.add_argument("--bandwidth-const", type=float, default=None)
    ap.add_argument("--ivqr-n-reg", type=int, default=None)
    ap.add_argument("--ivqr-covariates", choices=["lognormal", "uniform"],
                    default=None)
    ap.add_argument("--ivqr-corr", type=float, default=None)
    ap.add_argument("--ivqr-scale", type=float, default=None)
    ap.add_argument("--ivqr-upper", type=float, default=None)
    ap.add_argument("--ivqr-hetero", choices=["ch2003", "none"],
                    default=None)
    ap.add_argument("--nlgmm-n-instr", type=int, default=None)
    ap.add_argument("--nlgmm-n-endog", type=int, default=None)
    ap.add_argument("--nlgmm-n-exog", type=int, default=None)
    ap.add_argument("--nlgmm-first-stage", type=float, default=None)
    ap.add_argument("--nlgmm-endogeneity", type=float, default=None)
    ap.add_argument("--nlgmm-instr-dist", choices=["normal", "uniform"],
                    default=None)
    ap.add_argument("--oracle", choices=["taylor", "zero", "taylor2"],
                    default=None,
                    help="taylor: Taylor control variate, two batches "
                         "(default); zero: the draft's anchor-difference "
                         "control variate; taylor2 = taylor")
    ap.add_argument("--rows", choices=["weighted", "uniform"], default=None,
                    help="weighted: size-proportional row sampling "
                         "(Hansen--Hurwitz, default); uniform: p_j = 1/n")
    ap.add_argument("--row-defensive", type=float, default=None,
                    help="uniform share of the row probabilities (0.1)")
    ap.add_argument("--row-reach", type=float, default=None,
                    help="reach of the kernel envelope in posterior SDs (4)")
    ap.add_argument("--mala-burnin", type=int, default=None)
    ap.add_argument("--mala-keep", type=int, default=None)
    ap.add_argument("--no-anchor-cache", action="store_true",
                    help="evaluate the pilot-side row terms at every step")
    ap.add_argument("--update", choices=["lm", "euler"], default=None)
    ap.add_argument("--probe", choices=["exact", "mc"], default=None)
    ap.add_argument("--shared-batches", action="store_true")
    ap.add_argument("--min-batch", type=int, default=None,
                    help="floor on the batch (default 16; 0 disables)")
    ap.add_argument("--ablation", action="store_true",
                    help="print the exact-rule batch for the oracles over "
                         "c in {1, 2, 4, 8} and stop")
    ap.add_argument("--hmc-burnin", type=int, default=None)
    ap.add_argument("--hmc-keep", type=int, default=None)
    ap.add_argument("--mh-burnin", type=int, default=None)
    ap.add_argument("--mh-keep", type=int, default=None)
    ap.add_argument("--ch-mh-burnin", type=int, default=None)
    ap.add_argument("--ch-mh-keep", type=int, default=None)
    ap.add_argument("--burnin", type=int, default=None)
    ap.add_argument("--keep", type=int, default=None)
    ap.add_argument("--no-diag", action="store_true",
                    help="skip the sample-event and identification checks")
    ap.add_argument("--save-draws", type=str, default=None,
                    help="directory for draws.pt with every sampler's draws")
    ap.add_argument("--kernel", choices=["gaussian", "epanechnikov"],
                    default=None)
    a = ap.parse_args()
    if a.oracle:
        ORACLE = "taylor" if a.oracle == "taylor2" else a.oracle
    if a.rows:
        ROWS = a.rows
    if a.row_defensive is not None:
        ROW_DEFENSIVE = a.row_defensive
    if a.row_reach is not None:
        ROW_REACH = a.row_reach
    if a.no_anchor_cache:
        ANCHOR_CACHE = False
    if a.update:
        UPDATE = a.update
    if a.probe:
        PROBE = a.probe
    if a.shared_batches:
        INDEPENDENT_BATCHES = False
    if a.min_batch is not None:
        MIN_BATCH = max(0, a.min_batch)
    if a.ablation:
        ABLATION = True
    for flag, name in [("hmc_burnin", "HMC_BURNIN"), ("hmc_keep", "HMC_KEEP"),
                       ("mh_burnin", "MCMC_BURNIN"), ("mh_keep", "MCMC_KEEP"),
                       ("ch_mh_burnin", "CH_MH_BURNIN"),
                       ("ch_mh_keep", "CH_MH_KEEP"),
                       ("mala_burnin", "MALA_BURNIN"),
                       ("mala_keep", "MALA_KEEP")]:
        if getattr(a, flag) is not None:
            globals()[name] = getattr(a, flag)
    if a.no_diag:
        RUN_DIAGNOSTICS = False
    if a.kernel:
        KERNEL = a.kernel
    if a.save_draws:
        SAVE_DRAWS = a.save_draws
    if a.no_batch_growth:
        BATCH_GROWTH = False
    for flag, name in [("data_seed", "DATA_SEED"),
                       ("batch_size", "BATCH_SIZE"),
                       ("noise_tol", "NOISE_TOL"),
                       ("bandwidth_const", "BANDWIDTH_CONST"),
                       ("ivqr_n_reg", "IVQR_N_REG"),
                       ("ivqr_covariates", "IVQR_COVARIATES"),
                       ("ivqr_corr", "IVQR_COV_CORR"),
                       ("ivqr_scale", "IVQR_LOGNORMAL_SCALE"),
                       ("ivqr_upper", "IVQR_UNIFORM_UPPER"),
                       ("ivqr_hetero", "IVQR_HETERO"),
                       ("nlgmm_n_instr", "NLGMM_N_INSTR"),
                       ("nlgmm_n_endog", "NLGMM_N_ENDOG"),
                       ("nlgmm_n_exog", "NLGMM_N_EXOG"),
                       ("nlgmm_first_stage", "NLGMM_FIRST_STAGE"),
                       ("nlgmm_endogeneity", "NLGMM_ENDOGENEITY"),
                       ("nlgmm_instr_dist", "NLGMM_INSTR_DIST")]:
        val = getattr(a, flag)
        if val is not None:
            globals()[name] = val
    if a.example:
        EXAMPLE = a.example
        if a.n is None and EXAMPLE == "nlgmm" and N_OBS == 400:
            N_OBS = 1000
    if a.n:
        N_OBS = a.n
    if a.tau is not None:
        TAU = a.tau
    if a.quick:
        N_BURNIN, N_KEEP, MCMC_BURNIN, MCMC_KEEP = 2_000, 2_000, 1_000, 2_000
        MALA_BURNIN, MALA_KEEP, HMC_BURNIN, HMC_KEEP = 300, 1_000, 200, 500
        ID_CHECK_POINTS = 4_000
    if a.burnin:
        N_BURNIN = a.burnin
    if a.keep:
        N_KEEP = a.keep
    if a.pilot:
        PILOT = a.pilot
    if a.baselines is not None:
        BASELINES = tuple(x.strip() for x in a.baselines.split(",")
                          if x.strip() and x.strip() != "none")
    if a.no_mcmc:
        RUN_MCMC = False
    if a.plot:
        MAKE_PLOTS = True
    if a.tether_step:
        TETHER_STEP = a.tether_step

    device = pick_device(DEVICE)
    torch.manual_seed(SAMPLER_SEED)
    model, truth, mode, desc = build_example(EXAMPLE, N_OBS, device)
    print("=" * 78)
    print("LTE-SGLD standalone:", desc)
    print(f"device: {device}   prior: {PRIOR}   chains: {N_CHAINS}   "
          f"T0 = {N_BURNIN}   T1 = {N_KEEP}   b = {BATCH_SIZE}"
          + (" (start; grows if R.2/R.3 bite)" if BATCH_GROWTH else ""))
    bi = getattr(model, "bandwidth_info", {})
    if bi.get("data_driven"):
        print(f"bandwidth: h = {BANDWIDTH_CONST:g} x s_hat {bi['scale']:.4f}"
              f" x h_n {bi['h_n']:.4f} = {model.bandwidth:.4f}; s_hat on two"
              f" halves {bi['scale_halves'][0]:.4f}, "
              f"{bi['scale_halves'][1]:.4f}")
    print("=" * 78)

    sw = Stopwatch(device)
    pilot, W, pinfo = compute_pilot(model, mode=mode, hac_lags=HAC_LAGS,
                                    method=PILOT, batch_size=PILOT_BATCH,
                                    shuffle=PILOT_SHUFFLE, seed=SAMPLER_SEED)
    t_pilot = sw.lap()
    anc = anchor_pass(model, pilot, HAC_LAGS)
    if W is None:
        W = _sym_inv(anc["V"])
    t_anchor = sw.lap()
    shared_s = t_pilot + t_anchor
    model.weighting = W
    if ABLATION:
        if not _is_linear_threshold(model):
            raise SystemExit("--ablation needs the IVQR model")
        print("\n=== required batch, exact rule (no minimum batch) ===")
        print(f"gamma = 0.05 (preconditioned), noise target {NOISE_TOL:g}, "
              f"16 Laplace points, n = {model.n_obs}; size-proportional rows "
              f"with defensive share {ROW_DEFENSIVE:g} and reach "
              f"{ROW_REACH:g}")
        cs = (1.0, 2.0, 4.0, 8.0)
        kinds = ("zero", "taylor", "oracle")
        rows = {kk: [] for kk in kinds}
        for cc in cs:
            mc = QuantileIVSmoothed(model.Y, model.Z, tau=model.tau,
                                    kernel=model.kernel, bandwidth_const=cc,
                                    prior="gaussian", prior_sd=10.0,
                                    device=model.device)
            pc, Wc, _ = compute_pilot(mc, mode=mode, hac_lags=HAC_LAGS,
                                      method=PILOT)
            if Wc is None:
                Wc = _sym_inv(anchor_pass(mc, pc, HAC_LAGS)["V"])
            mc.weighting = Wc
            ac = anchor_pass(mc, pc, HAC_LAGS)
            Mc = torch.linalg.inv(mc.n_obs * (ac["J"].t() @ Wc @ ac["J"]))
            Mc = 0.5 * (Mc + Mc.t())
            Lc = torch.linalg.cholesky(Mc)
            gp = torch.Generator(device=device).manual_seed(SAMPLER_SEED + 1)
            zp = torch.randn(16, pc.numel(), generator=gp, device=device,
                             dtype=pc.dtype)
            pts = pc.unsqueeze(0) + zp @ Lc.t()
            pr = row_probabilities(mc, pc, Mc, defensive=ROW_DEFENSIVE,
                                   reach=ROW_REACH)
            orc = TaylorOracle(mc, pc, 2, Wc, ac, probs=pr, cache=False)
            for br, prb in (("zero", None), ("taylor", None),
                            ("oracle", "self")):
                tA, tB = orc.exact_noise_coef(
                    pts, Lc, bracket="zero" if br == "zero" else "taylor",
                    probs=prb)
                rows[br].append(solve_batch(tA, tB, 0.05, NOISE_TOL))
        labels = (("zero", "anchor-difference control variate, uniform"),
                  ("taylor", "Taylor control variate, uniform rows"),
                  ("oracle", "the oracle (Taylor, size-proportional rows)"))
        print(f"{'gradient estimate':<46}"
              + "".join(f"{'c = %g' % cc:>10}" for cc in cs))
        for br, lab in labels:
            print(f"{lab:<46}" + "".join(f"{b:>10,d}" for b in rows[br]))
        print("\nrow evaluations per chain per step with the anchor cache: 2b")
        return
    print("pilot theta_tilde:", np.round(pilot.cpu().numpy(), 4))
    extra = ""
    if pinfo["method"] == "one_pass":
        extra = (f", warm start {pinfo['n_warm']} rows, "
                 f"{pinfo['n_batches']} batches of {pinfo['batch_size']}")
    print(f"pilot: {pinfo['method']}{extra}, {pinfo['row_evals']} row "
          f"evaluations, {t_pilot:.2f}s; anchor pass {t_anchor:.2f}s")

    res_sgld, oracle = run_sgld(
        model, pilot, W, n_chains=N_CHAINS, n_burnin=N_BURNIN,
        n_keep=N_KEEP, batch_size=BATCH_SIZE, step_size=STEP_SIZE,
        thin=THIN, precondition=PRECONDITION,
        control_variates=CONTROL_VARIATES, use_tether=USE_TETHER,
        radius_const=TETHER_RADIUS_CONST, c_mu=TETHER_C_MU,
        tether_step=TETHER_STEP,
        spread=CHAIN_SPREAD, seed=SAMPLER_SEED, anchors=anc,
        batch_growth=BATCH_GROWTH, max_batch_size=BATCH_MAX,
        noise_tol=NOISE_TOL, oracle_kind=ORACLE, update=UPDATE,
        probe_kind=PROBE, independent_batches=INDEPENDENT_BATCHES,
        probe_reps=PROBE_REPS, min_batch=MIN_BATCH,
        anchor_cache=ANCHOR_CACHE, rows=ROWS,
        row_defensive=ROW_DEFENSIVE, row_reach=ROW_REACH)
    info = res_sgld.info
    ri = info["rows"]
    if ri["kind"] == "weighted":
        rdesc = (f"size-proportional rows (Hansen--Hurwitz), defensive share "
                 f"{ri['defensive']:g}, reach {ri['reach']:g} SDs; Kish "
                 f"effective rows {100 * ri['kish']:.2f}% of n, top 1% of "
                 f"rows carry {100 * ri['top1']:.1f}% of the probability, "
                 f"factors 1/(n p_j) <= {ri['max_factor']:.3g}")
    else:
        rdesc = "uniform rows"
    print(f"\noracle: {info['oracle']} ({rdesc};\n      "
          f"{'independent' if info['independent_batches'] else 'shared'} "
          f"batches, anchor cache "
          f"{'on' if info['anchor_cache'] else 'off'}, "
          f"{info['rows_per_chain_step']} row evaluations per chain per "
          f"step), update: {info['update']}")
    gr = info["batch_growth"]
    if gr["history"]:
        steps = ", ".join(f"b = {hh['b']}: share {hh['noise_share']:.3f}"
                          + (" (R.2 bites)" if hh["r2_bites"] else "")
                          for hh in gr["history"])
        grown = (f"grown {gr['initial']} -> {gr['final']}"
                 if gr["final"] != gr["initial"] else "not grown")
        print(f"\nbatch growth ({'on' if gr['enabled'] else 'off'}, "
              f"noise share target {gr['noise_tol']:g}): {grown}\n"
              f"      probe: {steps}")
    ex = [hh for hh in gr["history"] if hh.get("exact")]
    if ex:
        hh = ex[-1]
        floor_note = (" (floor binds)" if hh["b"] > hh["b_exact"]
                      else "")
        print(f"      exact rule: b_exact = {hh['b_exact']}, minimum "
              f"batch = {hh['b_floor']}, batch used = {hh['b']}"
              f"{floor_note}; achieved noise share "
              f"{hh['noise_share']:.4f} (target {gr['noise_tol']:g})")
    print(f"\nSGLD: {info['seconds']:.1f}s, step = {info['step_size']:.3e}, "
          f"batch = {info['batch_size']}, tether r = {info['radius']:.4f}, "
          f"mu = {info['mu']:.3g} ({info['tether_step']} tether step)\n"
          f"      mu_n = C_mu (1 + Lambda_n) with "
          f"C_mu = {info['C_mu']:.3g}, Lambda_n = {info['Lambda_hat']:.3g}, "
          f"Cbar = {info['C_bar']:.3g}, lambda_max(W) = {info['w_bar']:.3g}")
    probs = ((1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2)
    res_sgld.summary(truth=truth, probs=probs, title="\n=== LTE-SGLD ===")

    res_mcmc = None
    baselines = {}
    if RUN_MCMC and BASELINES:
        n = model.n_obs
        Jp = anc["J"]
        M_lap = torch.linalg.inv(n * (Jp.t() @ W @ Jp))
        M_lap = 0.5 * (M_lap + M_lap.t())
        if "mh" in BASELINES:
            def log_target(theta):
                lp = model.smoothed_criterion(theta) + model.log_prior(theta)
                return torch.nan_to_num(lp, nan=float("-inf"))

            res_mcmc = run_ensemble_mh(log_target, pilot, M_lap,
                                       model.param_names, n_chains=N_CHAINS,
                                       n_burnin=MCMC_BURNIN, n_keep=MCMC_KEEP,
                                       scale=MCMC_SCALE, seed=SAMPLER_SEED,
                                       n_rows=n)
            baselines["RW Metropolis"] = res_mcmc
        if "mala" in BASELINES:
            baselines["MALA"] = run_gradient_baseline(
                "mala", model, W, pilot, M_lap, n_chains=N_CHAINS,
                n_burnin=MALA_BURNIN, n_keep=MALA_KEEP, seed=SAMPLER_SEED)
        if "hmc" in BASELINES:
            baselines["HMC"] = run_gradient_baseline(
                "hmc", model, W, pilot, M_lap, n_chains=N_CHAINS,
                n_burnin=HMC_BURNIN, n_keep=HMC_KEEP,
                path_length=HMC_PATH_LENGTH, seed=SAMPLER_SEED)
        res_ch = None
        if "ch-mh" in BASELINES:
            def log_target_ch(theta):
                lp = model.criterion(theta) + model.log_prior(theta)
                return torch.nan_to_num(lp, nan=float("-inf"))

            res_ch = run_ensemble_mh(log_target_ch, pilot, M_lap,
                                     model.param_names, n_chains=N_CHAINS,
                                     n_burnin=CH_MH_BURNIN, n_keep=CH_MH_KEEP,
                                     scale=MCMC_SCALE, seed=SAMPLER_SEED + 7,
                                     n_rows=n)
        for name, res_b in baselines.items():
            bi = res_b.info
            note = (f", step {bi['step_size']:.3g}"
                    if "step_size" in bi else "")
            if bi.get("sampler") == "hmc":
                note += f", {bi['mean_leapfrog']:.1f} leapfrog steps"
            print(f"\n{name}: {bi['seconds']:.1f}s, accept "
                  f"{float(res_b.accept.mean()):.3f}{note}")
            res_b.summary(truth=truth, probs=probs,
                          title=f"=== {name}, same target ===")
        if res_ch is not None:
            print(f"\nRW Metropolis on CH's unsmoothed criterion: "
                  f"{res_ch.info['seconds']:.1f}s, accept "
                  f"{float(res_ch.accept.mean()):.3f}")
            res_ch.summary(truth=truth, probs=probs,
                           title="=== CH unsmoothed (full-data RW Metropolis)"
                                 " ===")
            print("\n=== smoothing shift of the estimand ===")
            print("posterior mean minus CH's unsmoothed posterior mean, in "
                  "CH posterior SDs")
            arms = {"LTE-SGLD": res_sgld, **baselines}
            for name, r in arms.items():
                sh = ((r.post_mean - res_ch.post_mean) / res_ch.post_sd)
                print(f"{name:<14} " + "  ".join(
                    f"{nm} {float(v):+.3f}" for nm, v in
                    zip(model.param_names, sh)))
        if not baselines:
            baselines = {}
        print("\n=== agreement with LTE-SGLD (same target) ===")
        qp = torch.tensor(probs, dtype=res_sgld.draws.dtype)

        def _width(r):
            q = torch.quantile(r.flat, qp, dim=0)
            return q[1] - q[0]

        w_sgld = _width(res_sgld)
        for name, res_b in baselines.items():
            diff = (res_sgld.post_mean - res_b.post_mean).abs()
            dmean = diff.max().item()
            dsd = (diff / res_b.post_sd).max().item()
            ratio = res_sgld.post_sd / res_b.post_sd
            wratio = w_sgld / _width(res_b)
            print(f"{name:<14} max |mean diff| = {dmean:.2e} ({dsd:.3f} sd)"
                  f"   sd ratio (SGLD/{name}) = {np.round(ratio.numpy(), 3)}"
                  f"\n{'':<14} {100 * CI_LEVEL:.0f}% interval width ratio "
                  f"(SGLD/{name}) = {np.round(wratio.numpy(), 3)}")
        print("\n=== cost and efficiency ===")
        print_cost_table({"LTE-SGLD": res_sgld, **baselines},
                         tol=COST_TOLERANCE, shared_s=shared_s)
    else:
        res_ch = None
        print("\n=== cost and efficiency ===")
        print_cost_table({"LTE-SGLD": res_sgld}, tol=COST_TOLERANCE,
                         shared_s=shared_s)
    if SAVE_DRAWS:
        os.makedirs(SAVE_DRAWS, exist_ok=True)
        saved = {"LTE-SGLD": res_sgld, **baselines}
        if res_ch is not None:
            saved["CH unsmoothed"] = res_ch
        out = {nm: dict(draws=r.draws, info={kk: vv for kk, vv in r.info.items()
                                             if kk in ("seconds", "cost",
                                                       "timing", "sampler",
                                                       "batch_size",
                                                       "step_size",
                                                       "rows")})
               for nm, r in saved.items()}
        out["meta"] = dict(n=model.n_obs, tau=getattr(model, "tau", None),
                           bandwidth=getattr(model, "bandwidth", None),
                           names=list(model.param_names),
                           version="0.9.0")
        path = os.path.join(SAVE_DRAWS, "draws.pt")
        torch.save(out, path)
        print(f"\ndraws saved to {path}")

    print("\n=== trajectory inference (CH2003 Theorems 3 and 4) ===")
    inf = trajectory_inference(model, res_sgld, W, ci_level=CI_LEVEL,
                               hac_lags=HAC_LAGS)
    print_inference(inf, model.param_names, truth=truth, ci_level=CI_LEVEL)

    if RUN_DIAGNOSTICS:
        print("\n=== sample-event diagnostics (paper Section 4) ===")
        diag = sample_event_diagnostics(model, res_sgld, oracle, pilot, W,
                                        inf["theta_hat"], seed=SAMPLER_SEED)
        for key, val in diag.items():
            print(f"{key:>40}: {val:.4g}")
        print("Read: the tether should be inactive, sqrt(n)|theta_hat - pilot|"
              " well inside\nsqrt(n) r_n, and the noise-dominance ratio "
              "small (injected noise dominates).")
        if diag["tether active fraction"] > 0.01:
            print("WARNING: the tether was active in "
                  f"{100 * diag['tether active fraction']:.1f}% of kept "
                  "iterations, so LTE-SGLD is not sampling the untethered\n"
                  "quasi-posterior. Raise TETHER_RADIUS_CONST or check the "
                  "pilot.")
        if ID_CHECK:
            idc = identification_check(
                model, inf["theta_hat"], inf["Sigma_hat"], pilot,
                n_points=ID_CHECK_POINTS, halfwidth=ID_CHECK_HALFWIDTH,
                far=ID_CHECK_FAR, alpha=ID_CHECK_ALPHA,
                max_lindeberg=ID_CHECK_MAX_LINDEBERG, seed=SAMPLER_SEED)
            print("\n=== global identification: S-set falsification check ===")
            print(f"S at theta_hat = {idc['S_at_theta_hat']:.3f}, critical "
                  f"value chi2_p({1 - ID_CHECK_ALPHA:.2f}) = {idc['crit']:.3f}")
            print(f"far points: {idc['n_far']}, of which "
                  f"{idc['n_screened']} screened out (one observation "
                  f"dominates, S not calibrated)")
            print(f"smallest S among usable far points after polish = "
                  f"{idc['min_far_S']:.3f}")
            if idc["flag"]:
                print("FLAG: a far point is not rejected. Candidate second "
                      "root at", np.round(idc["candidate"].numpy(), 4))
            else:
                print("No far point survives. This falsifies nothing and "
                      "verifies nothing beyond the box.")

    if MAKE_PLOTS:
        plot_overlay(res_sgld, res_mcmc, truth, PLOT_PATH)


if __name__ == "__main__":
    main()