"""Paired-seed supplementary analysis. The six trajectories are fixed conditions, not iid units.

Primary tests condition on the fixed held-out case suite. Population-of-cases
uncertainty is shown separately with paired crossed seed/context bootstrap.
With eight seeds, inference remains coarse; no bootstrap coverage guarantee is made.
"""
import itertools
import numpy as np

GROUPS = ["fixed", "episode_random", "shock", "projection_masked"]
CONTRASTS = [("shock_vs_fixed", 2, 0), ("shock_vs_episode_random", 2, 1),
             ("projection_increment", 2, 3)]


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p, axis=-1)
    sorted_p = np.take_along_axis(p, order, axis=-1)
    adjusted = np.minimum(1., np.maximum.accumulate(sorted_p * np.arange(p.shape[-1], 0, -1), axis=-1))
    return np.take_along_axis(adjusted, np.argsort(order, axis=-1), axis=-1)


def signs(n):
    return np.array(list(itertools.product([-1., 1.], repeat=n)))


def signflip(seed_differences):
    """Exhaustive paired two-sided sign-flip; assumes exchangeability under each null.

    The observed assignment is included; no Monte Carlo p=0, extra pseudo-seeds,
    or treating case/schedule rows as independently randomized treatments.
    """
    d = np.asarray(seed_differences, dtype=float)
    if d.ndim != 2 or len(d) < 2 or not np.isfinite(d).all(): raise ValueError("Finite [seeds, contrasts] required")
    observed = d.mean(axis=0)
    perm = signs(len(d)) @ d / len(d)
    p = (np.abs(perm) >= np.abs(observed)[None] - 1e-12).mean(axis=0)
    return observed, p, holm(p)


def crossed_intervals(d, strata, resamples=10000, seed=20261210):
    """d[seed,case,contrast]; independently resample seed and stratified case axes.

    Shared row/column draws preserve pairing across all methods/contrasts. This
    is a product/pigeonhole bootstrap, not nesting different cases per seed.
    """
    d = np.asarray(d, float); strata = np.asarray(strata)
    if d.ndim != 3 or d.shape[1] != len(strata) or not np.isfinite(d).all(): raise ValueError("Bad crossed design")
    seed_rng = np.random.default_rng(seed)
    case_rng = np.random.default_rng(seed + 1)
    pools = [np.flatnonzero(strata == x) for x in sorted(set(strata))]
    boot = np.empty((resamples, d.shape[-1]))
    for i in range(resamples):
        si = seed_rng.integers(0, d.shape[0], d.shape[0])
        ci = np.concatenate([case_rng.choice(p, len(p), replace=True) for p in pools])
        boot[i] = d[si][:, ci].mean(axis=(0, 1))
    return np.quantile(boot, [.025, .975], axis=0).T


def analyze(scores, strata, resamples=10000):
    """Score tensor [8 policy seeds, N cases, 6 trajectories, 4 groups].

    The evaluator must separately enforce frozen case IDs, complete coverage,
    BF16, exact checkpoint identities and no pilot substitutes.
    """
    x = np.asarray(scores, dtype=float)
    if x.ndim != 4 or x.shape[0] != 8 or x.shape[2:] != (6, 4) or not np.isfinite(x).all() or not np.isin(x, [0., 1.]).all():
        raise ValueError("Complete binary [8,N,6,4] exact-match tensor required")
    means = x.mean(axis=2)
    d = np.stack([means[:, :, a] - means[:, :, b] for _, a, b in CONTRASTS], axis=-1)
    seed_d = d.mean(axis=1)
    estimate, p, adjusted = signflip(seed_d)
    ci = crossed_intervals(d, strata, resamples)
    return {"schema": "t2-supp-primary-analysis-v1", "groups": GROUPS, "seeds": 8, "cases": x.shape[1],
            "primary_test_scope": "paired training-seed distribution conditional on this fixed held-out case suite",
            "test_assumption": "within-seed A/B label exchangeability under each null; eight seeds limit resolution",
            "population_interval_scope": "paired crossed seed/context bootstrap; approximate with eight seeds",
            "contrasts": [{"name": name, "estimate": float(estimate[j]), "seed_differences": seed_d[:, j].tolist(),
                           "p_two_sided_exact_signflip": float(p[j]), "p_holm": float(adjusted[j]),
                           "ci95_crossed_seed_case": ci[j].tolist(),
                           "benchmark_superiority_supported": bool(estimate[j] > 0 and adjusted[j] < .05),
                           "case_distribution_support": bool(estimate[j] > 0 and adjusted[j] < .05 and ci[j, 0] > 0)}
                          for j, (name, _, _) in enumerate(CONTRASTS)]}
