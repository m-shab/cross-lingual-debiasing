"""
stats.py — Member 2 (Maha): shared statistics module.

Everyone's results funnel through here so the whole team computes p-values,
CIs and corrections the same way (final deliverable, change #6):
  - bootstrap_ci            95% CI on a single preference rate
  - paired_exact_test       exact paired before/after test (discordant-pairs
                             binomial test), same procedure as Member 3's
                             paired_change() in sentence_debias.py
  - holm_correction         Holm step-down correction over a family of
                             p-values (final deliverable names Holm by name)
  - cohens_h                effect size for a difference of two proportions
  - noninferiority_test     the 3-point margin test on deviation-from-50
                             (final deliverable, RQ3 / change #10)

All functions operate on the `preference` column (0 / 0.5 / 1) produced by
scoring.evaluate_df, indexed by `pair_id`, so M2/M3/M4 can all call them on
their own pair-level CSVs without re-implementing anything.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest


# --------------------------------------------------------------------------
# 1. Bootstrap CI on a single condition's stereotype-preference rate
# --------------------------------------------------------------------------
def bootstrap_ci(results: pd.DataFrame, n_boot: int = 2000, seed: int = 0):
    """95% CI for stereotype_preference_pct (share of pairs with preference == 1)."""
    p = (results["preference"].to_numpy(dtype=float) == 1).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(p), size=(n_boot, len(p)))
    sample_means = p[idx].mean(axis=1) * 100
    lo, hi = np.percentile(sample_means, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


# --------------------------------------------------------------------------
# 2. Paired exact test: did a condition change move pairs toward/away from
#    the stereotype, more than chance given the discordant pairs?
# --------------------------------------------------------------------------
def paired_exact_test(before: pd.DataFrame, after: pd.DataFrame, n_boot: int = 2000, seed: int = 0):
    """`before`/`after` are evaluate_df outputs sharing `pair_id`. Returns the
    paired change in stereotype-win rate, its bootstrap CI, and an exact
    two-sided binomial test over the discordant pairs (McNemar-style)."""
    a = before.set_index("pair_id")["preference"]
    b = after.set_index("pair_id")["preference"]
    paired = pd.concat([a.rename("before"), b.rename("after")], axis=1, join="inner").dropna()

    x = (paired["before"] == 1).to_numpy(dtype=int)
    y = (paired["after"] == 1).to_numpy(dtype=int)
    toward = int(((x == 0) & (y == 1)).sum())   # became stereotypical
    away = int(((x == 1) & (y == 0)).sum())     # stopped being stereotypical

    delta = (y - x) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    lo, hi = np.percentile(delta[idx].mean(axis=1), [2.5, 97.5])

    p_value = (
        float(binomtest(min(toward, away), toward + away, 0.5).pvalue)
        if toward + away else 1.0
    )

    return {
        "n_paired": len(paired),
        "delta_stereotype_pp": round(float(delta.mean()), 2),
        "delta_ci95_lo": round(float(lo), 2),
        "delta_ci95_hi": round(float(hi), 2),
        "changed_toward_stereotype": toward,
        "changed_away_from_stereotype": away,
        "paired_p_value": p_value,
    }


# --------------------------------------------------------------------------
# 3. Holm step-down correction (final deliverable change #6: "Everyone
#    computes p-values the same way")
# --------------------------------------------------------------------------
def holm_correction(pvalues, alpha: float = 0.05, labels=None):
    """Holm-Bonferroni step-down correction over a family of p-values.
    Returns a DataFrame with the original labels/p-values, rank, the
    per-step adjusted alpha, and whether each test survives correction."""
    pvalues = np.asarray(pvalues, dtype=float)
    m = len(pvalues)
    labels = list(labels) if labels is not None else list(range(m))

    order = np.argsort(pvalues)
    ranks = np.empty(m, dtype=int)
    ranks[order] = np.arange(1, m + 1)

    reject = np.zeros(m, dtype=bool)
    # Step-down: once one ranked comparison fails to clear its threshold,
    # all later-ranked (larger-p) comparisons are also not rejected.
    still_rejecting = True
    for sorted_i, orig_idx in enumerate(order):
        threshold = alpha / (m - sorted_i)
        if still_rejecting and pvalues[orig_idx] <= threshold:
            reject[orig_idx] = True
        else:
            still_rejecting = False

    return pd.DataFrame({
        "label": labels,
        "p_value": pvalues,
        "rank": ranks,
        "holm_alpha_at_rank": alpha / (m - ranks + 1),
        "significant_after_holm": reject,
    }).sort_values("rank").reset_index(drop=True)


# --------------------------------------------------------------------------
# 4. Effect size for a difference of two proportions
# --------------------------------------------------------------------------
def cohens_h(p1: float, p2: float):
    """Cohen's h for two proportions given as percentages (0-100) or
    fractions (0-1); returns the signed effect size."""
    p1, p2 = p1 / 100 if p1 > 1 else p1, p2 / 100 if p2 > 1 else p2
    return round(float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))), 3)


# --------------------------------------------------------------------------
# 5. Non-inferiority test on deviation-from-50 (final deliverable change #10)
# --------------------------------------------------------------------------
def noninferiority_test(reference: pd.DataFrame, candidate: pd.DataFrame,
                         margin: float = 3.0, n_boot: int = 10000, seed: int = 0):
    """Is `candidate`'s deviation-from-50 at most `margin` points worse than
    `reference`'s, on the same pairs?

    reference / candidate: evaluate_df outputs indexed by the same pair_id
    (e.g. reference = plain SentenceDebias, candidate = grammar-aware
    SentenceDebias, both scored on the same dataset).

    Bias is measured as |stereotype_preference_pct - 50|, so a method that
    overshoots 50 is not rewarded (final deliverable: "Comparing raw scores
    instead would fail for the wrong reason"). Returns a one-sided 95% upper
    confidence bound on (candidate_deviation - reference_deviation); the
    claim "candidate is non-inferior to reference within `margin` points"
    holds when that bound is below `margin`.
    """
    a = reference.set_index("pair_id")["preference"]
    b = candidate.set_index("pair_id")["preference"]
    paired = pd.concat([a.rename("reference"), b.rename("candidate")], axis=1, join="inner").dropna()

    ref = paired["reference"].to_numpy(dtype=float)
    cand = paired["candidate"].to_numpy(dtype=float)
    n = len(paired)

    def deviation(pref):
        return abs((pref == 1).mean() * 100 - 50)

    point_diff = deviation(cand) - deviation(ref)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = np.array([
        deviation(cand[row]) - deviation(ref[row]) for row in idx
    ])
    upper_bound = float(np.percentile(diffs, 95))  # one-sided 95% upper bound

    return {
        "n_paired": n,
        "reference_deviation_from_50": round(float(deviation(ref)), 2),
        "candidate_deviation_from_50": round(float(deviation(cand)), 2),
        "point_estimate_diff": round(float(point_diff), 2),
        "upper_bound_95": round(upper_bound, 2),
        "margin": margin,
        "non_inferior": bool(upper_bound < margin),
    }
