"""CTTHRO (exploration), Kabaddi Optimization Algorithm (exploitation), random search, and a two-phase pipeline.

All algorithms MINIMIZE `func(x)` for x in the box [lb, ub] and stop after a fixed number of
function evaluations (FE), so that different methods can be compared fairly.

Sources
- CTTHRO: Adam et al., "THRO based on convex lens imaging, Tent chaos and Cauchy mutation", Results in Engineering 32 (2026) 111679.
- KOA: Mathpal et al., "Kabaddi optimization algorithm: a new game-inspired meta-heuristic ...", 2025.

Points the papers leave open, and the choice made here
- CTTHRO: x_bar_T and x_bar_K are the mean POSITIONS of the two populations. During a race the candidate replaces the
  horse (as in the paper); training and the three extra strategies only keep improvements.
- CTTHRO: the text says Tent chaos goes to above-average (better) horses and Cauchy mutation to underperforming ones,
  while the flowchart labels look swapped. The text is followed.
- CTTHRO: the lens scaling factor delta is used exactly as printed (it can come close to 0 late in the run). Candidates
  are clipped to the box and kept only if they improve the horse.
- KOA: S is not given by a formula; S = mpsf * U(0, 1) is used. p, S and W are drawn for every player at every iteration.
  Players are all moved at every iteration; the 7 best solutions seen so far form the archive used to build the groups.
"""
import math
from dataclasses import dataclass, field

import numpy as np


# ----------------------------------------------------------------------------- bookkeeping
class Evaluator:
    """Counts function evaluations and records the best-so-far value after each one."""

    def __init__(self, func, max_fe):
        self.func = func
        self.max_fe = int(max_fe)
        self.limit = int(max_fe)            # budget of the current phase (<= max_fe)
        self.n = 0
        self.best_f = np.inf
        self.best_x = None
        self.trace = []                     # best-so-far after every evaluation
        self.pop_mean = []                  # (fe, mean fitness of the current population)
        self.phases = []                    # (name, fe_at_end)

    @property
    def remaining(self):
        return self.limit - self.n

    def __call__(self, x):
        if self.n >= self.max_fe:
            raise RuntimeError("Budget exceeded")
        f = float(self.func(x))
        self.n += 1
        if f < self.best_f:
            self.best_f, self.best_x = f, np.array(x, dtype=float)
        self.trace.append(self.best_f)
        return f


@dataclass
class Result:
    best_x: np.ndarray
    best_f: float
    n_fe: int
    trace: np.ndarray                       # best-so-far per evaluation
    pop_mean: list = field(default_factory=list)
    phases: list = field(default_factory=list)
    final_X: np.ndarray = None
    final_f: np.ndarray = None


def _result(ev, X=None, f=None):
    return Result(ev.best_x, ev.best_f, ev.n, np.array(ev.trace), list(ev.pop_mean), list(ev.phases), X, f)


def _bounds(lb, ub, dim=None):
    lb, ub = np.atleast_1d(np.asarray(lb, float)), np.atleast_1d(np.asarray(ub, float))
    if dim is not None:
        lb, ub = np.broadcast_to(lb, (dim,)).copy(), np.broadcast_to(ub, (dim,)).copy()
    return lb, ub


# ----------------------------------------------------------------------------- random search
def random_search(func, lb, ub, max_fe, dim=None, rng=None):
    rng = np.random.default_rng(rng)
    lb, ub = _bounds(lb, ub, dim)
    ev = Evaluator(func, max_fe)
    for _ in range(max_fe):
        ev(lb + rng.random(lb.shape) * (ub - lb))
    ev.phases.append(("random", ev.n))
    return _result(ev)


# ----------------------------------------------------------------------------- CTTHRO
_B_LEVY = 1.5
_SIGMA = (math.gamma(1 + _B_LEVY) * math.sin(math.pi * _B_LEVY / 2)
          / (math.gamma((1 + _B_LEVY) / 2) * _B_LEVY * 2 ** ((_B_LEVY - 1) / 2))) ** (1 / _B_LEVY)


def _levy(rng, d):
    """L of Eq. (8): Levy step per dimension (Mantegna)."""
    u = rng.normal(0, 1, d) * _SIGMA
    v = np.abs(rng.normal(0, 1, d))
    return u / np.maximum(v, 1e-12) ** (1 / _B_LEVY)


def _R(rng, d):
    """R = L x B of Eq. (7): Levy steps in a random subset of dimensions."""
    k = int(max(1, math.ceil(math.sin(math.pi * rng.random() / 2) * d)))
    mask = np.zeros(d)
    mask[rng.permutation(d)[:k]] = 1.0
    return _levy(rng, d) * mask


def _noise(rng):
    """alpha and beta of Eqs. (4) and (5)."""
    alpha = 1 + round(0.5 * (0.5 + rng.random())) * rng.normal()
    beta = round(0.5 * (0.1 + rng.random())) * rng.normal()
    return alpha, beta


def ctthro_cost(n):
    """Evaluations used by one CTTHRO iteration: races 2n, training n, lens 2n, tent/Cauchy 2n."""
    return 7 * n


def ctthro(func, lb, ub, max_fe, n=4, dim=None, rng=None, ev=None):
    """CTTHRO with two populations of n horses. Returns a Result (final_X holds both populations, 2n x d)."""
    rng = np.random.default_rng(rng)
    lb, ub = _bounds(lb, ub, dim)
    d = lb.size
    ev = ev or Evaluator(func, max_fe)
    T_iter = (ev.remaining - 2 * n) // ctthro_cost(n)
    if T_iter < 1:
        raise ValueError("Budget too small for one CTTHRO iteration")

    clip = lambda x: np.clip(x, lb, ub)
    XT = lb + rng.random((n, d)) * (ub - lb)
    XK = lb + rng.random((n, d)) * (ub - lb)
    fT = np.array([ev(x) for x in XT])
    fK = np.array([ev(x) for x in XK])

    for t in range(1, T_iter + 1):
        p = 1.0 - t / T_iter
        xbarT, xbarK = XT.mean(0), XK.mean(0)

        # sort both populations, best (fastest) first
        o = np.argsort(fT); XT, fT = XT[o], fT[o]
        o = np.argsort(fK); XK, fK = XK[o], fK[o]
        xTf, xKf = XT[0].copy(), XK[0].copy()                     # fastest horse of each team at the start

        Tsi = Ksi = n - 1                                          # slowest pointers
        Tfi = Kfi = 0                                              # fastest pointers

        def cand(x_self, x_guide):
            """(p x_self + (1-p) x_guide + R (x_guide - x_self) + p (xbarT - xbarK)) alpha + beta, as in Eqs. (3)-(22)."""
            a, b = _noise(rng)
            R = _R(rng, d)
            v = (p * x_self + (1 - p) * x_guide + R * (x_guide - x_self) + p * (xbarT - xbarK)) * a + b
            return clip(v)

        # --- competition: n races
        for _ in range(n):
            if fT[Tsi] < fK[Ksi]:                                  # scenario 1
                vT, vK = cand(XT[Tsi], xTf), cand(XK[Ksi], XT[Tsi])
                iT, iK, kind = Tsi, Ksi, "ss"
            elif fT[Tsi] > fK[Ksi]:                                # scenario 2
                vT, vK = cand(XT[Tsi], XT[rng.integers(n)]), cand(XK[Kfi], xKf)
                iT, iK, kind = Tsi, Kfi, "sf"
            elif fT[Tfi] < fK[Kfi]:                                # scenario 3
                vT, vK = cand(XT[Tfi], xTf), cand(XK[Kfi], XT[Tfi])
                iT, iK, kind = Tfi, Kfi, "ff"
            elif fT[Tfi] > fK[Kfi]:                                # scenario 4
                vT, vK = cand(XT[Tsi], XT[rng.integers(n)]), cand(XK[Kfi], xTf)
                iT, iK, kind = Tsi, Kfi, "sf"
            else:                                                  # scenario 5
                vT, vK = cand(XT[Tsi], XT[rng.integers(n)]), cand(XK[Kfi], xKf)
                iT, iK, kind = Tsi, Kfi, "sf"
            XT[iT], fT[iT] = vT, ev(vT)
            XK[iK], fK[iK] = vK, ev(vK)
            # move the pointers
            if kind == "ss":
                Tsi, Ksi = max(Tsi - 1, 0), max(Ksi - 1, 0)
            elif kind == "ff":
                Tfi, Kfi = min(Tfi + 1, n - 1), min(Kfi + 1, n - 1)
            else:
                Tsi, Kfi = max(Tsi - 1, 0), min(Kfi + 1, n - 1)

        # --- training: one team per iteration, improvements only
        train_T = rng.random() > 0.5
        X, f = (XT, fT) if train_T else (XK, fK)
        best = X[np.argmin(f)].copy()
        for i in range(n):
            L = 0.2 * _levy(rng, d)
            M = 0.5 * (1 + (1 / 1000) * (1 - t / T_iter) ** 2 * math.sin(math.pi * rng.random()))
            if rng.random() < 0.5:
                r4, r5 = rng.integers(n), rng.integers(n)
                v = X[i] + L * (X[r4] - X[r5])
            else:
                v = X[i] + M * (best - X[i])
            v = clip(v); fv = ev(v)
            if fv < f[i]:
                X[i], f[i] = v, fv

        # --- convex lens imaging (Eqs. 28-30), improvements only
        delta = 10.0 * ((10.0 - 9.0) - 2.0 * (t / T_iter) ** 2)
        if abs(delta) < 1e-6:
            delta = 1e-6
        for X, f in ((XT, fT), (XK, fK)):
            for i in range(n):
                v = clip((ub + lb) / 2 + (ub + lb) / (2 * delta) - X[i] / delta)
                fv = ev(v)
                if fv < f[i]:
                    X[i], f[i] = v, fv

        # --- Tent chaos (better than average) or Cauchy mutation (worse than average), improvements only
        for X, f in ((XT, fT), (XK, fK)):
            favg = f.mean()
            z = rng.random(d)
            for i in range(n):
                if f[i] < favg:                                    # Tent chaos, Eqs. (31)-(33)
                    z = np.mod(2 * z, 1.0) + rng.random(d) / n
                    y = lb + (ub - lb) * np.clip(z, 0.0, 1.0)
                    v = (X[i] + y) / 2
                else:                                              # Cauchy mutation, Eq. (34)
                    v = X[i] * (1 + np.tan(math.pi * (rng.random(d) - 0.5)))
                v = clip(v); fv = ev(v)
                if fv < f[i]:
                    X[i], f[i] = v, fv

        ev.pop_mean.append((ev.n, float(np.concatenate([fT, fK]).mean())))

    ev.phases.append(("CTTHRO", ev.n))
    X_all, f_all = np.vstack([XT, XK]), np.concatenate([fT, fK])
    return _result(ev, X_all, f_all)


# ----------------------------------------------------------------------------- Kabaddi (KOA)
def koa(func, lb, ub, max_fe, N=10, dim=None, rng=None, ev=None, init=None):
    """Kabaddi Optimization Algorithm. `init=(X, f)` starts from an existing population (no re-evaluation)."""
    rng = np.random.default_rng(rng)
    lb, ub = _bounds(lb, ub, dim)
    d = lb.size
    ev = ev or Evaluator(func, max_fe)
    clip = lambda x: np.clip(x, lb, ub)

    if init is None:
        X = lb + rng.random((N, d)) * (ub - lb)
        f = np.array([ev(x) for x in X])
    else:
        X, f = np.array(init[0], float), np.array(init[1], float)
        N = len(X)
    assert N >= 7, "KOA needs at least 7 players"
    iters = ev.remaining // N
    if iters < 1:
        raise ValueError("Budget too small for one KOA iteration")

    o = np.argsort(f)[:7]
    arch_X, arch_f = X[o].copy(), f[o].copy()                      # the 7 best solutions seen so far

    for it in range(1, iters + 1):
        # groups of the archive: (3, 2, 2)
        Xbg = arch_X[:3].mean(0)
        XG2 = arch_X[3:5].mean(0)
        XG3 = arch_X[5:7].mean(0)
        groups = (Xbg, XG2, XG3)
        mpsf = 2.0 - 2.0 * it / iters                              # Eq. (10)

        Xnew = np.empty_like(X)
        for i in range(N):
            p = rng.random()
            S = mpsf * rng.random()
            W = 2.0 * rng.random(d)
            if p < 0.7:                                            # safe zone: semicircular arc, Eqs. (7)-(9)
                R = np.abs(W * Xbg - X[i])
                a0 = rng.random(d) * math.pi
                al = rng.random(d) * math.pi / 2
                ang = np.where(a0 < math.pi / 2, a0 + al, a0 - al)
                v = Xbg + R * np.cos(ang)
            elif S < 1:                                            # risk zone, grabbing, Eq. (12)
                v = Xbg - S * (W * Xbg - X[i])
            else:                                                  # risk zone, random group, Eq. (11)
                g = groups[rng.integers(3)]
                v = g - S * (W * g - X[i])
            Xnew[i] = clip(v)

        f = np.array([ev(x) for x in Xnew])
        X = Xnew
        # update the archive with the new solutions
        allX, allf = np.vstack([arch_X, X]), np.concatenate([arch_f, f])
        o = np.argsort(allf)[:7]
        arch_X, arch_f = allX[o].copy(), allf[o].copy()
        ev.pop_mean.append((ev.n, float(f.mean())))

    ev.phases.append(("KOA", ev.n))
    return _result(ev, X, f)


# ----------------------------------------------------------------------------- pipeline
def ctthro_koa(func, lb, ub, max_fe, dim=None, rng=None, n=4, exploration_share=0.5):
    """Exploration with CTTHRO, then exploitation with KOA starting from the CTTHRO horses."""
    rng = np.random.default_rng(rng)
    lb, ub = _bounds(lb, ub, dim)
    ev = Evaluator(func, max_fe)
    ev.limit = int(round(exploration_share * max_fe))
    r1 = ctthro(func, lb, ub, max_fe, n=n, rng=rng, ev=ev)
    ev.limit = max_fe                                              # unused exploration budget goes to exploitation
    koa(func, lb, ub, max_fe, rng=rng, ev=ev, init=(r1.final_X, r1.final_f))
    return _result(ev)
