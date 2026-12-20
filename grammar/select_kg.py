"""
Choose the number of protected grammar directions k_g on held-out data.

    python grammar/select_kg.py          (after run_final.py and analyse_final.py)

1. Split (fixed before the k_g = 2 runs were scored): the 300 grammar pairs are
   split 1/3 dev, 2/3 test inside every construction x controller-gender cell
   (numpy seed 0) -> results_final/grammar_split.csv (100 dev / 200 test).
2. Rule (fixed together with the split): for each model, k_g* is the value in
   {1, 2, 3} with the highest mean dev PLL accuracy over the 3 seeds and both
   bias directions (EN, UR) at k = 1. Ties go to the smaller k_g.
3. Report (test pairs only): accuracy (all / F / M) for the original model,
   plain SD and GA with k_g*, at k = 1 and k = 5; exact McNemar tests with
   Holm correction inside each model x seed x k family; and the bias
   non-inferiority results for the chosen variant (from noninferiority.csv,
   which analyse_final.py computes for every k_g).

Outputs: kg_selection.csv, kg_test_grammar.csv, kg_test_mcnemar.csv, kg_test_noninferiority.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grammar_aware as ga  # noqa: E402
from analyse_final import OUT, SEEDS, load  # noqa: E402

KG = {1: "+GA", 2: "+GA_g2", 3: "+GA_g3"}
MODELS = ["mbert", "xlmr"]


def make_split():
    path = f"{OUT}/grammar_split.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    g = pd.read_csv(f"{ga.ROOT}/data/grammar_pairs_expanded.csv", encoding="utf-8-sig")
    rng = np.random.default_rng(0)
    dev = []
    for _, sub in g.groupby(["construction", "controller_gender"]):
        ids = sorted(sub.id)
        dev += list(rng.choice(ids, int(round(len(ids) / 3)), replace=False))
    g["split"] = np.where(g.id.isin(dev), "dev", "test")
    g[["id", "construction", "controller_gender", "split"]].to_csv(path, index=False)
    return g


def acc(df, ids, gender=None):
    d = df[df.id.isin(ids)]
    if gender:
        d = d[d.controller_gender == gender]
    return d.pll_right.mean() * 100


def main():
    split = make_split()
    dev = set(split.loc[split.split == "dev", "id"])
    test = set(split.loc[split.split == "test", "id"])

    # ---- selection on dev
    sel_rows, chosen = [], {}
    for m in MODELS:
        for kg, suf in KG.items():
            vals = [acc(load(m, s, d + suf, "grammar300"), dev) for s in SEEDS for d in ("en", "ur")]
            sel_rows.append({"model": m, "k_g": kg, "dev_acc_mean": np.mean(vals),
                             "dev_acc_original": acc(load(m, 0, "before", "grammar300"), dev)})
        sub = [r for r in sel_rows if r["model"] == m]
        best = max(r["dev_acc_mean"] for r in sub)
        chosen[m] = min(r["k_g"] for r in sub if np.isclose(r["dev_acc_mean"], best))
    sel = pd.DataFrame(sel_rows)
    sel["chosen"] = [chosen[m] == k for m, k in zip(sel.model, sel.k_g)]
    sel.round(3).to_csv(f"{OUT}/kg_selection.csv", index=False)
    print(sel.round(2).to_string(index=False))

    # ---- test-set grammar for original / SD / GA(k_g*)
    rows, tests = [], []
    for m in MODELS:
        suf = KG[chosen[m]]
        before = load(m, 0, "before", "grammar300")
        before = before[before.id.isin(test)].sort_values("id")
        for k in ("", "_k5"):
            for s in SEEDS:
                fam = []
                for d in ("en", "ur"):
                    sd_c, ga_c = f"{d}{k}", f"{d}{k}{suf}"
                    res = {c: load(m, s, c, "grammar300").pipe(lambda x: x[x.id.isin(test)].sort_values("id"))
                           for c in (sd_c, ga_c)}
                    res["before"] = before
                    for c, lab in ((sd_c, "SD"), (ga_c, "GA")):
                        rows.append({"model": m, "k": 5 if k else 1, "direction": d, "variant": lab,
                                     "condition": c, "seed": s, "acc": acc(res[c], test),
                                     "acc_F": acc(res[c], test, "F"), "acc_M": acc(res[c], test, "M")})
                    for a, b in (("before", sd_c), ("before", ga_c), (sd_c, ga_c)):
                        for sub in ("all", "F", "M"):
                            x, y = res[a], res[b]
                            if sub != "all":
                                x, y = x[x.controller_gender == sub], y[y.controller_gender == sub]
                            fam.append({"model": m, "k": 5 if k else 1, "seed": s, "direction": d,
                                        "from": a, "to": b, "subset": sub,
                                        **ga.mcnemar(x.pll_right.values, y.pll_right.values)})
                h = ga.stats.holm_correction([r["mcnemar_p"] for r in fam], labels=list(range(len(fam)))).set_index("label")
                for i, r in enumerate(fam):
                    r["holm_significant"] = bool(h.loc[i, "significant_after_holm"])
                tests += fam
        rows.append({"model": m, "k": 0, "direction": "-", "variant": "Original", "condition": "before",
                     "seed": 0, "acc": acc(before, test), "acc_F": acc(before, test, "F"),
                     "acc_M": acc(before, test, "M")})
    g = pd.DataFrame(rows).groupby(["model", "k", "direction", "variant", "condition"], sort=False)[
        ["acc", "acc_F", "acc_M"]].mean().reset_index()
    g.round(2).to_csv(f"{OUT}/kg_test_grammar.csv", index=False)
    t = pd.DataFrame(tests)
    t.round(5).to_csv(f"{OUT}/kg_test_mcnemar.csv", index=False)

    # ---- bias non-inferiority for the chosen variant
    ni = pd.read_csv(f"{OUT}/noninferiority.csv")
    keep = [(m, f"{d}{k}", f"{d}{k}{KG[chosen[m]]}") for m in MODELS for d in ("en", "ur") for k in ("", "_k5")]
    ni = ni[[(r.model, r.reference, r.candidate) in keep for r in ni.itertuples()]]
    ni = ni[ni.dataset.isin(["Native test (240)", "Translated (242)", "English (262)"])]
    ni.to_csv(f"{OUT}/kg_test_noninferiority.csv", index=False)

    pd.set_option("display.width", 250)
    print("\nchosen k_g:", chosen)
    print(g.round(2).to_string(index=False))
    print(t.groupby(["model", "k", "direction", "from", "to", "subset"])["holm_significant"].sum().to_string())
    print(ni.groupby(["model", "reference", "candidate", "dataset"]).agg(
        ref=("reference_deviation_from_50", "mean"), cand=("candidate_deviation_from_50", "mean"),
        ub=("upper_bound_95", "max"), passes=("non_inferior", "sum")).round(2).to_string())


if __name__ == "__main__":
    main()
