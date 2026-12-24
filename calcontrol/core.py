"""Exact toy model of matched calendar controls for state-conditional
conformal prediction in periodic time series.

Inspired by the abstract of arXiv:2612.38862 (Emanuele Nardone,
submitted 23/12/2026).  Only the abstract was read; nothing here
reproduces the author's system or numbers.  The lab defines its own
small model in which every quantity is a ``fractions.Fraction``:

* A day is split into ``H`` calendar phases.  In phase ``h`` the
  forecast error has a finite rational distribution; the conformal
  score is ``X = |error|``.  A symmetric interval ``[-q, q]`` is
  scored by coverage ``P(X <= q)`` and the Winkler score at level
  ``alpha``: ``2q + (2/alpha) * E[(X - q)+]``.
* A *grouping* partitions calibration data: flat (one group),
  calendar bins (contiguous phase blocks), learned-state clusters
  (an arbitrary partition of phases, or a noisy relabelling), or an
  oracle regime grouping.  Each group gets its own conformal
  quantile from its calibration scores: the
  ``ceil((n+1)(1-alpha))``-th smallest, capped at the maximum.
* Test performance is evaluated exactly against known rational
  test distributions, so coverage/Winkler comparisons between
  groupings with a matched number of groups are exact.
"""

from fractions import Fraction
from itertools import combinations
import math

F = Fraction


# ---------------------------------------------------------------- distributions
def score_dist(scale, shape="uniform"):
    """Distribution of X=|error| for a phase with the given scale.

    uniform: X uniform on {k*scale/16 : k=0..16}.
    twopoint: X = scale/4 w.p. 4/5, X = scale w.p. 1/5 (heavy tail).
    """
    scale = F(scale)
    if shape == "uniform":
        pts = [scale * F(k, 16) for k in range(17)]
        return {p: F(1, 17) for p in pts}
    if shape == "twopoint":
        return {scale / 4: F(4, 5), scale: F(1, 5)}
    raise ValueError(shape)


def mix(dists_weights):
    """Mixture of score distributions with rational weights."""
    out = {}
    total = sum(w for _, w in dists_weights)
    for d, w in dists_weights:
        for x, p in d.items():
            out[x] = out.get(x, F(0)) + p * w / total
    return {x: p for x, p in out.items() if p}


def coverage(dist, q):
    return sum(p for x, p in dist.items() if x <= q)


def winkler(dist, q, alpha=F(1, 10)):
    """Expected Winkler score of interval [-q, q]."""
    excess = sum(p * (x - q) for x, p in dist.items() if x > q)
    return 2 * q + (2 / alpha) * excess


def optimal_q(dist, alpha=F(1, 10)):
    """Winkler-optimal half-width over the support (and 0)."""
    cands = sorted(set(dist) | {F(0)})
    return min(cands, key=lambda q: (winkler(dist, q, alpha), q))


def quantile(dist, level):
    """Smallest support point with CDF >= level."""
    acc = F(0)
    for x in sorted(dist):
        acc += dist[x]
        if acc >= level:
            return x
    return max(dist)


# ---------------------------------------------------------------- conformal
def conformal_q(scores, alpha=F(1, 10)):
    """Split-conformal quantile of a calibration score sample."""
    s = sorted(scores)
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return s[min(k, n) - 1]


def sample_scores(dist, n):
    """Deterministic stratified sample of size n from a discrete dist.

    Uses mid-quantiles so the sample is exact and reproducible:
    the i-th point is the (i+1/2)/n quantile of the distribution.
    """
    return [quantile(dist, F(2 * i + 1, 2 * n)) for i in range(n)]


# ---------------------------------------------------------------- groupings
def evaluate_grouping(calib, test, groups, alpha=F(1, 10)):
    """Exact test coverage/Winkler for a grouping.

    calib: list of calibration score samples, one per phase.
    test:  list of test score distributions, one per phase.
    groups: list of tuples of phase indices (a partition).
    Returns (coverage, winkler, per-phase coverage list, q per group).
    Phases are weighted equally.
    """
    H = len(test)
    qs = {}
    for g in groups:
        pooled = [s for h in g for s in calib[h]]
        q = conformal_q(pooled, alpha)
        for h in g:
            qs[h] = q
    covs = [coverage(test[h], qs[h]) for h in range(H)]
    wink = sum(winkler(test[h], qs[h], alpha) for h in range(H)) / H
    return sum(covs) / H, wink, covs, qs


def flat_groups(H):
    return [tuple(range(H))]


def calendar_groups(H, K):
    """K contiguous calendar bins over H phases (matched count)."""
    assert H % K == 0
    step = H // K
    return [tuple(range(i * step, (i + 1) * step)) for i in range(K)]


def partitions(items, K):
    """All set partitions of items into exactly K non-empty blocks."""
    items = list(items)
    if K == 1:
        yield (tuple(items),)
        return
    if len(items) == K:
        yield tuple((x,) for x in items)
        return
    first, rest = items[0], items[1:]
    for part in partitions(rest, K - 1):
        yield ((first,),) + part
    for part in partitions(rest, K):
        for i in range(K):
            blocks = [list(b) for b in part]
            blocks[i] = [first] + blocks[i]
            yield tuple(tuple(b) for b in blocks)


def noisy_state_groups(H, K, eps):
    """Learned state = calendar bin label corrupted with prob. eps.

    Returns, per true phase, the distribution over state labels;
    evaluation pools calibration by *observed* label.  Modelled as
    fractional membership: calibration pool of label g is the
    eps-mixture of phase samples, and a test point in phase h uses
    label g's interval with the label-noise probability.
    """
    bins = calendar_groups(H, K)
    label_of = {}
    for gi, g in enumerate(bins):
        for h in g:
            label_of[h] = gi
    # P(label = g | phase h)
    P = []
    for h in range(H):
        row = []
        for g in range(K):
            row.append((1 - eps) if g == label_of[h] else eps / (K - 1))
        P.append(row)
    return P


def evaluate_noisy_state(calib_dists, test, P, n_cal, alpha=F(1, 10)):
    """Exact evaluation when group membership is noisy.

    Calibration pool for label g: mixture of phase distributions
    weighted by P(g|h); its conformal quantile is taken from a
    stratified sample of size n_cal of that mixture.  A test point
    in phase h draws label g ~ P(.|h) and uses q_g.
    """
    H = len(test)
    K = len(P[0])
    qs = []
    for g in range(K):
        pool = mix([(calib_dists[h], P[h][g]) for h in range(H)])
        qs.append(conformal_q(sample_scores(pool, n_cal), alpha))
    cov = F(0)
    wink = F(0)
    for h in range(H):
        for g in range(K):
            cov += P[h][g] * coverage(test[h], qs[g])
            wink += P[h][g] * winkler(test[h], qs[g], alpha)
    return cov / H, wink / H, qs


# ---------------------------------------------------------------- regret split
def winkler_regret(dist, q, alpha=F(1, 10)):
    """Regret of half-width q vs the Winkler optimum, split in two.

    Returns (total, over_width, tail): regret from q above the
    optimum (paying width) vs below it (paying tail penalties),
    via the exact identity W(q)-W(q*) = integral of W' where
    W'(t) = 2 - (2/alpha) P(X > t) between q* and q.
    """
    qstar = optimal_q(dist, alpha)
    total = winkler(dist, q, alpha) - winkler(dist, qstar, alpha)
    if q >= qstar:
        return total, total, F(0)
    return total, F(0), total


def grouping_regret(calib, test, groups, alpha=F(1, 10)):
    """Mean per-phase Winkler regret of a grouping vs per-phase oracle."""
    _, wink, _, _ = evaluate_grouping(calib, test, groups, alpha)
    oracle = sum(winkler(test[h], optimal_q(test[h], alpha), alpha)
                 for h in range(len(test))) / len(test)
    return wink - oracle


# ---------------------------------------------------------------- profiles
def phase_dists(scales, shape="uniform"):
    return [score_dist(s, shape) for s in scales]


def calib_samples(dists, n_per_phase):
    return [sample_scores(d, n_per_phase) for d in dists]


def drift_scales(scales, lam):
    """Interpolate a scale profile toward its phase-reversal.

    lam=0: stable profile.  lam=1: fully reversed (maximally
    unstable daily profile).  Models calibration/test mismatch.
    """
    rev = list(reversed(scales))
    return [(1 - lam) * s + lam * r for s, r in zip(scales, rev)]


def profile_stability(calib_scales, test_scales):
    """1 - mean relative scale change between two halves (exact)."""
    rel = [abs(t - c) / c for c, t in zip(calib_scales, test_scales)]
    return 1 - sum(rel) / len(rel)


# ---------------------------------------------------------------- census
def lcg_scales(seed, H, lo=F(1, 2), hi=F(4)):
    """Deterministic pseudo-random rational scale profile."""
    x = seed % (2 ** 31)
    out = []
    steps = 14
    for _ in range(H):
        x = (1103515245 * x + 12345) % (2 ** 31)
        k = x % (steps + 1)
        out.append(lo + (hi - lo) * F(k, steps))
    return out


def census_calendar_vs_state(n_profiles=60, H=6, K=3, n_cal=40,
                             alpha=F(1, 10), shape="uniform"):
    """Over random scale profiles, compare matched-count groupings.

    For each profile: calendar contiguous bins vs the best, median
    and worst arbitrary K-partition (a learned state could in
    principle find any partition; calendar is one specific one),
    and vs flat.  Calibration = test distribution (stable profile),
    stratified samples.
    """
    stats = {"cal_beats_best_state": 0, "cal_beats_median_state": 0,
             "cal_beats_flat": 0, "best_state_beats_cal": 0,
             "cal_rank_sum": F(0), "n": 0,
             "cal_wink": F(0), "best_wink": F(0), "flat_wink": F(0)}
    cal = calendar_groups(H, K)
    all_parts = [list(p) for p in partitions(range(H), K)]
    for seed in range(n_profiles):
        scales = lcg_scales(seed + 1, H)
        dists = phase_dists(scales, shape)
        calib = calib_samples(dists, n_cal)
        _, w_cal, _, _ = evaluate_grouping(calib, dists, cal, alpha)
        _, w_flat, _, _ = evaluate_grouping(calib, dists,
                                            flat_groups(H), alpha)
        state_ws = sorted(
            evaluate_grouping(calib, dists, p, alpha)[1]
            for p in all_parts)
        rank = 1 + sum(1 for w in state_ws if w < w_cal)
        stats["n"] += 1
        stats["cal_rank_sum"] += rank
        stats["cal_wink"] += w_cal
        stats["best_wink"] += state_ws[0]
        stats["flat_wink"] += w_flat
        if w_cal <= state_ws[0]:
            stats["cal_beats_best_state"] += 1
        if w_cal <= state_ws[len(state_ws) // 2]:
            stats["cal_beats_median_state"] += 1
        if w_cal < w_flat:
            stats["cal_beats_flat"] += 1
        if state_ws[0] < w_cal:
            stats["best_state_beats_cal"] += 1
    n = stats["n"]
    for k in ("cal_wink", "best_wink", "flat_wink", "cal_rank_sum"):
        stats[k] /= n
    stats["n_partitions"] = len(all_parts)
    return stats


def selection_bias_census(n_settings=80, H=6, K=3, n_cal=40,
                          alpha=F(1, 10)):
    """Post-hoc stability-threshold selection effect.

    Each setting has a drift lambda (profile instability) and a
    calendar-vs-noisy-state Winkler difference.  Choosing the
    stability threshold *after* seeing outcomes (keep only stable
    settings where calendar wins) inflates the reported win rate
    vs a pre-registered threshold.  Exact counts.
    """
    rows = []
    for seed in range(n_settings):
        scales = lcg_scales(seed + 101, H)
        lam = F(seed % 9, 8)  # drift 0..1
        test_scales = drift_scales(scales, lam)
        calib_dists = phase_dists(scales)
        test = phase_dists(test_scales)
        calib = calib_samples(calib_dists, n_cal)
        _, w_cal, _, _ = evaluate_grouping(
            calib, test, calendar_groups(H, K), alpha)
        P = noisy_state_groups(H, K, F(1, 5))
        _, w_state, _ = evaluate_noisy_state(
            calib_dists, test, P, n_cal * H // K, alpha)
        stab = profile_stability(scales, test_scales)
        rows.append((stab, w_cal < w_state))
    overall = sum(1 for _, w in rows if w)
    # pre-registered: keep stability >= 3/4
    pre = [(s, w) for s, w in rows if s >= F(3, 4)]
    pre_wins = sum(1 for _, w in pre if w)
    # post-hoc: best threshold chosen after seeing all outcomes
    thresholds = sorted(set(s for s, _ in rows), reverse=True)
    best_rate, best_n = F(-1), 0
    for t in thresholds:
        kept = [(s, w) for s, w in rows if s >= t]
        if len(kept) >= 8:
            rate = F(sum(1 for _, w in kept if w), len(kept))
            if rate > best_rate:
                best_rate, best_n = rate, len(kept)
    return {
        "n": len(rows), "overall_wins": overall,
        "pre_n": len(pre), "pre_wins": pre_wins,
        "posthoc_rate": best_rate, "posthoc_n": best_n,
    }


# ------------------------------------------------- exact calibration randomness
def _binom_sf(n, k, p):
    """P(Bin(n,p) >= k) exact."""
    if k <= 0:
        return F(1)
    return sum(F(math.comb(n, j)) * p ** j * (1 - p) ** (n - j)
               for j in range(k, n + 1))


def conformal_q_dist(pool, n, alpha=F(1, 10)):
    """Exact distribution of the split-conformal quantile from an
    iid calibration sample of size n from ``pool``.

    q is the k-th order statistic, k=ceil((n+1)(1-alpha)) capped
    at n; P(q <= x) = P(Bin(n, F(x)) >= k).
    """
    k = min(math.ceil((n + 1) * (1 - alpha)), n)
    out = {}
    prev = F(0)
    acc = F(0)
    for x in sorted(pool):
        acc += pool[x]
        cdf = _binom_sf(n, k, acc)
        if cdf > prev:
            out[x] = cdf - prev
            prev = cdf
    return out


def evaluate_grouping_expected(calib_dists, test, groups, n_per_phase,
                               alpha=F(1, 10)):
    """Expected coverage/Winkler over calibration randomness.

    Each group's pool is the equal mixture of its phases'
    calibration distributions with n_per_phase samples each.
    Returns (coverage, winkler, per-phase coverage, q-dist per group).
    """
    H = len(test)
    qdists = {}
    for g in groups:
        pool = mix([(calib_dists[h], F(1)) for h in g])
        qd = conformal_q_dist(pool, n_per_phase * len(g), alpha)
        for h in g:
            qdists[h] = qd
    covs, wink = [], F(0)
    for h in range(H):
        c = sum(p * coverage(test[h], q) for q, p in qdists[h].items())
        w = sum(p * winkler(test[h], q, alpha)
                for q, p in qdists[h].items())
        covs.append(c)
        wink += w
    return sum(covs) / H, wink / H, covs, qdists
