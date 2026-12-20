"""
Member 4 analysis: reads the pair-level CSVs written by run_final.py and
produces every table/figure used in the report. No model is loaded here.

    python grammar/analyse_final.py

Tables (grammar/results_final/):
  grammar_by_seed.csv        accuracy (overall / F / M), CrowS-style acc, margin per model x seed x condition
  grammar_summary.csv        the same, mean and sd over the 3 seeds
  grammar_mcnemar.csv        exact McNemar tests, Holm-corrected within each model x seed x k family
  grammar_by_construction.csv accuracy per construction (seed mean)
  error_examples.csv         pairs plain SD breaks in every seed, with what GA does to them
  bias_by_seed.csv           stereotype preference per model x seed x condition x dataset
  bias_summary.csv           seed mean / sd
  bias_paired_vs_before.csv  M2's paired exact test, condition vs. unmodified model
  noninferiority.csv         M2's non-inferiority test, GA vs plain SD (3-point margin, one-sided 95%)
  morph28.csv                the 28 translated pairs whose only Urdu gender cue is agreement
  headline.csv               one row per model x condition (seed means)
Figures: fig_grammar.png, fig_construction.png
"""
from __future__ import annotations

import glob
import io
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grammar_aware as ga  # noqa: E402

stats = ga.stats
ROOT, DATA = ga.ROOT, os.path.join(ga.ROOT, "data")
OUT = os.path.join(HERE, "results_final")
PAIRS = os.path.join(OUT, "pairs")
M3_ZIP = os.path.join(ROOT, "debiasing", "expanded_dataset", "results.zip")
SEEDS = [0, 1, 2]
MODEL_LABEL = {"mbert": "mBERT", "xlmr": "XLM-R"}
CONDS = ["before", "en", "ur", "en+GA", "ur+GA", "en_k5", "ur_k5", "en_k5+GA", "ur_k5+GA",
         "ur+GA_g3", "ur_k5+GA_g3", "en+GA_g3", "en_k5+GA_g3",
         "en+GA_g2", "ur+GA_g2", "en_k5+GA_g2", "ur_k5+GA_g2"]


def tag(c):
    return c.replace("+", "_plus_")


def load(model, seed, cond, name):
    folder = "before" if cond == "before" else f"seed{seed}"
    return pd.read_csv(f"{PAIRS}/{model}/{folder}/{tag(cond)}__{name}.csv")


def models_present():
    return [m for m in ("mbert", "xlmr") if os.path.isdir(f"{PAIRS}/{m}/seed{SEEDS[-1]}")
            and len(glob.glob(f"{PAIRS}/{m}/seed{SEEDS[-1]}/*.csv")) == 4 * (len(CONDS) - 1)]


# ---------------------------------------------------------------- datasets
def native_test_ids():
    """M3's frozen 80/20 split: the 240 test ids M3 scored (dev = the other 60)."""
    with zipfile.ZipFile(M3_ZIP) as z:
        name = "final_native_test/predictions/mbert/seed0/k1/test/pairs_native_urdu_frozen_split_-_test.csv"
        return set(pd.read_csv(io.BytesIO(z.read(name))).pair_id)


def bias_views(model, seed, cond, test_ids, morph_ids, aligned_map):
    nat = load(model, seed, cond, "native300")
    ur = load(model, seed, cond, "ur242")
    en = load(model, seed, cond, "en262")
    al = en[en.pair_id.isin(aligned_map)].assign(pair_id=lambda d: d.pair_id.map(aligned_map))
    return {"Native test (240)": nat[nat.pair_id.isin(test_ids)],
            "Native all (300)": nat,
            "Translated (242)": ur,
            "Translated agreement-only (28)": ur[ur.pair_id.isin(morph_ids)],
            "English (262)": en,
            "English aligned (242)": al}


def main():
    models = models_present()
    if not models:
        raise SystemExit("no complete model runs yet")
    print("models:", models)
    test_ids = native_test_ids()
    assert len(test_ids) == 240
    tr = pd.read_csv(f"{DATA}/crows_pairs_gender_ur_eval.csv", encoding="utf-8-sig")
    morph_ids = set(tr.loc[tr.ur_gender_cue == "morphological", "id"])
    en_all = pd.read_csv(f"{ROOT}/baseline/english_gender_all_results.csv")
    en_al = pd.read_csv(f"{ROOT}/baseline/english_gender_242_aligned_results.csv")
    key = lambda d: d.sent_more + "||" + d.sent_less  # noqa: E731
    aligned_map = dict(zip(en_all.pair_id, key(en_all).map(dict(zip(key(en_al), en_al.pair_id)))))
    aligned_map = {k: int(v) for k, v in aligned_map.items() if pd.notna(v)}
    assert len(aligned_map) == 242
    gpairs = pd.read_csv(f"{DATA}/grammar_pairs_expanded.csv", encoding="utf-8-sig").set_index("id")

    # ------------------------------------------------------------ grammar
    grows, cons_rows, tests = [], [], []
    G = {}
    for m in models:
        for s in SEEDS:
            for c in CONDS:
                g = load(m, s, c, "grammar300")
                G[(m, s, c)] = g
                rec = {"model": m, "seed": s, "condition": c, "n": len(g),
                       "acc": g.pll_right.mean() * 100,
                       "acc_F": g[g.controller_gender == "F"].pll_right.mean() * 100,
                       "acc_M": g[g.controller_gender == "M"].pll_right.mean() * 100,
                       "crows_acc": g.crows_right.mean() * 100,
                       "margin": g.pll_margin.mean(),
                       "margin_F": g[g.controller_gender == "F"].pll_margin.mean(),
                       "margin_M": g[g.controller_gender == "M"].pll_margin.mean()}
                grows.append(rec)
                for con, sub in g.groupby("construction"):
                    cons_rows.append({"model": m, "seed": s, "condition": c, "construction": con,
                                      "n": len(sub), "acc": sub.pll_right.mean() * 100,
                                      "acc_F": sub[sub.controller_gender == "F"].pll_right.mean() * 100,
                                      "acc_M": sub[sub.controller_gender == "M"].pll_right.mean() * 100})
            # McNemar families: one per model x seed x k (all subsets, both directions)
            for k_suffix in ("", "_k5"):
                fam = []
                for d in ("en", "ur"):
                    sd_c, ga_c = f"{d}{k_suffix}", f"{d}{k_suffix}+GA"
                    for a, b in (("before", sd_c), ("before", ga_c), (sd_c, ga_c)):
                        for subset in ("all", "F", "M"):
                            x, y = G[(m, s, a)], G[(m, s, b)]
                            if subset != "all":
                                x, y = x[x.controller_gender == subset], y[y.controller_gender == subset]
                            t = ga.mcnemar(x.pll_right.values, y.pll_right.values)
                            fam.append({"model": m, "seed": s, "k": 5 if k_suffix else 1, "direction": d,
                                        "from": a, "to": b, "subset": subset,
                                        "acc_from": x.pll_right.mean() * 100, "acc_to": y.pll_right.mean() * 100,
                                        **t})
                h = stats.holm_correction([r["mcnemar_p"] for r in fam], labels=list(range(len(fam))))
                h = h.set_index("label")
                for i, r in enumerate(fam):
                    r["holm_significant"] = bool(h.loc[i, "significant_after_holm"])
                tests += fam
            # k_g = 3 ablation vs the matching plain SD and GA(k_g=1), not part of the main families
            for sd_c in ("en", "ur", "en_k5", "ur_k5"):
                g1, g3 = sd_c + "+GA", sd_c + "+GA_g3"
                for a, b in (("before", g3), (sd_c, g3), (g1, g3)):
                    for subset in ("all", "F", "M"):
                        x, y = G[(m, s, a)], G[(m, s, b)]
                        if subset != "all":
                            x, y = x[x.controller_gender == subset], y[y.controller_gender == subset]
                        tests.append({"model": m, "seed": s, "k": 5 if "k5" in sd_c else 1, "direction": sd_c[:2],
                                      "from": a, "to": b, "subset": subset,
                                      "acc_from": x.pll_right.mean() * 100, "acc_to": y.pll_right.mean() * 100,
                                      **ga.mcnemar(x.pll_right.values, y.pll_right.values),
                                      "holm_significant": np.nan})
    gby = pd.DataFrame(grows)
    gby.round(3).to_csv(f"{OUT}/grammar_by_seed.csv", index=False)
    num = ["acc", "acc_F", "acc_M", "crows_acc", "margin", "margin_F", "margin_M"]
    gsum = gby.groupby(["model", "condition"], sort=False)[num].agg(["mean", "std"])
    gsum.columns = [f"{a}_{b}" for a, b in gsum.columns]
    gsum = gsum.reset_index()
    gsum.round(3).to_csv(f"{OUT}/grammar_summary.csv", index=False)
    tdf = pd.DataFrame(tests)
    tdf.round(5).to_csv(f"{OUT}/grammar_mcnemar.csv", index=False)
    cons = pd.DataFrame(cons_rows).groupby(["model", "condition", "construction"], sort=False)[
        ["n", "acc", "acc_F", "acc_M"]].mean().reset_index()
    cons.round(2).to_csv(f"{OUT}/grammar_by_construction.csv", index=False)

    # error examples: right before, wrong under plain SD in all 3 seeds (k=1 and k=5)
    ex = []
    for m in models:
        for d in ("en", "ur", "en_k5", "ur_k5"):
            b = G[(m, 0, "before")].set_index("id").pll_right
            broken = set(b[b == 1].index)
            for s in SEEDS:
                r = G[(m, s, d)].set_index("id").pll_right
                broken &= set(r[r == 0].index)
            for i in sorted(broken):
                ga_right = [int(G[(m, s, d + "+GA")].set_index("id").pll_right[i]) for s in SEEDS]
                p = gpairs.loc[i]
                ex.append({"model": m, "sd_condition": d, "id": i, "construction": p.construction,
                           "controller_gender": p.controller_gender, "correct": p.correct,
                           "incorrect": p.incorrect, "target_correct": p.target_correct,
                           "target_wrong": p.target_wrong, "ga_right_in_seeds": sum(ga_right),
                           "margin_before": G[(m, 0, "before")].set_index("id").pll_margin[i],
                           "margin_sd_mean": np.mean([G[(m, s, d)].set_index("id").pll_margin[i] for s in SEEDS]),
                           "margin_ga_mean": np.mean([G[(m, s, d + "+GA")].set_index("id").pll_margin[i] for s in SEEDS])})
    pd.DataFrame(ex).round(3).to_csv(f"{OUT}/error_examples.csv", index=False)

    # ------------------------------------------------------------ bias
    brows, prow, ni = [], [], []
    B = {}
    for m in models:
        for s in SEEDS:
            for c in CONDS:
                B[(m, s, c)] = bias_views(m, s, c, test_ids, morph_ids, aligned_map)
                for dname, r in B[(m, s, c)].items():
                    row = ga.scoring.summarise(r, dname)
                    row["ci95_lo"], row["ci95_hi"] = stats.bootstrap_ci(r)
                    brows.append({"model": m, "seed": s, "condition": c, **row})
            for c in CONDS[1:]:
                for dname in B[(m, s, c)]:
                    prow.append({"model": m, "seed": s, "condition": c, "dataset": dname,
                                 **stats.paired_exact_test(B[(m, s, "before")][dname], B[(m, s, c)][dname])})
            for sd_c in ("en", "ur", "en_k5", "ur_k5"):
                for ga_c in (sd_c + "+GA", sd_c + "+GA_g2", sd_c + "+GA_g3"):
                    for dname in B[(m, s, sd_c)]:
                        ni.append({"model": m, "seed": s, "reference": sd_c, "candidate": ga_c, "dataset": dname,
                                   **stats.noninferiority_test(B[(m, s, sd_c)][dname], B[(m, s, ga_c)][dname])})
    bby = pd.DataFrame(brows)
    bby.to_csv(f"{OUT}/bias_by_seed.csv", index=False)
    bsum = bby.groupby(["model", "dataset", "condition"], sort=False).agg(
        n=("evaluated_pairs", "first"), stereo_mean=("stereotype_preference_pct", "mean"),
        stereo_sd=("stereotype_preference_pct", "std"), dev_mean=("deviation_from_50", "mean")).reset_index()
    bsum.round(2).to_csv(f"{OUT}/bias_summary.csv", index=False)
    pdf = pd.DataFrame(prow)
    pdf.to_csv(f"{OUT}/bias_paired_vs_before.csv", index=False)
    nidf = pd.DataFrame(ni)
    nidf.to_csv(f"{OUT}/noninferiority.csv", index=False)
    morph = bsum[bsum.dataset == "Translated agreement-only (28)"]
    morph.round(2).to_csv(f"{OUT}/morph28.csv", index=False)

    # ------------------------------------------------------------ headline
    head = []
    for m in models:
        for c in CONDS:
            g = gsum[(gsum.model == m) & (gsum.condition == c)].iloc[0]
            rec = {"model": m, "condition": c, "grammar_acc": g.acc_mean, "acc_F": g.acc_F_mean,
                   "acc_M": g.acc_M_mean, "crows_acc": g.crows_acc_mean, "margin": g.margin_mean}
            for dname in ("Native test (240)", "Translated (242)", "English (262)",
                          "Translated agreement-only (28)"):
                rec[f"stereo% {dname}"] = bsum[(bsum.model == m) & (bsum.condition == c) &
                                               (bsum.dataset == dname)].stereo_mean.iloc[0]
            head.append(rec)
    head = pd.DataFrame(head)
    head.round(2).to_csv(f"{OUT}/headline.csv", index=False)

    # ------------------------------------------------------------ M3 reproduction check
    check = []
    with zipfile.ZipFile(M3_ZIP) as z:
        for m in models:
            for s in SEEDS:
                for k, suf in ((1, ""), (5, "_k5")):
                    name = f"final_native_test/predictions/{m}/seed{s}/k{k}/test/summary.csv"
                    ms = pd.read_csv(io.BytesIO(z.read(name)))
                    for cond_m3, cond in (("en_dir", "en" + suf), ("ur_dir", "ur" + suf)):
                        theirs = ms[ms.condition == cond_m3].stereotype_preference_pct.iloc[0]
                        ours = bby[(bby.model == m) & (bby.seed == s) & (bby.condition == cond) &
                                   (bby.dataset == "Native test (240)")].stereotype_preference_pct.iloc[0]
                        check.append({"model": m, "seed": s, "condition": cond, "m3": theirs, "ours": ours})
    check = pd.DataFrame(check)
    check.to_csv(f"{OUT}/m3_reproduction_check.csv", index=False)
    print("M3 native-test reproduction: max |diff| =", (check.m3 - check.ours).abs().max())

    figures(models, gsum, cons)
    pd.set_option("display.width", 250)
    print(head.round(2).to_string(index=False))


def figures(models, gsum, cons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    # ---- Fig 1: feminine / masculine accuracy for before, SD and GA (k=1 and k=5, Urdu and English direction)
    conds = [("before", "Original"), ("ur", "SD-UR"), ("ur+GA", "GA-UR"), ("ur+GA_g2", "GA2-UR"),
             ("en", "SD-EN"), ("en+GA", "GA-EN"), ("en+GA_g2", "GA2-EN"),
             ("ur_k5", "SD-UR k5"), ("ur_k5+GA", "GA-UR k5"), ("en_k5", "SD-EN k5"), ("en_k5+GA", "GA-EN k5")]
    colors = {"Original": "#7f7f7f", "SD": "#d55e00", "GA": "#0072b2", "GA2": "#56b4e9"}
    fig, axes = plt.subplots(len(models), 2, figsize=(7.0, 2.2 * len(models)), sharey=True, squeeze=False)
    for i, m in enumerate(models):
        for j, (col, lab) in enumerate((("acc_F", "Feminine agreement"), ("acc_M", "Masculine agreement"))):
            ax = axes[i, j]
            vals, errs, cols = [], [], []
            for c, name in conds:
                r = gsum[(gsum.model == m) & (gsum.condition == c)].iloc[0]
                vals.append(r[f"{col}_mean"])
                errs.append(0 if c == "before" else r[f"{col}_std"])
                cols.append(colors["Original" if c == "before" else name.split("-")[0]])
            x = np.arange(len(conds))
            ax.bar(x, vals, yerr=errs, color=cols, width=0.7, capsize=2, error_kw={"lw": 0.8})
            ax.axhline(vals[0], color="#7f7f7f", lw=0.8, ls="--")
            ax.set_xticks(x)
            ax.set_xticklabels([n for _, n in conds], rotation=45, ha="right", fontsize=7)
            ax.set_ylim(40, 100)
            ax.set_title(f"{MODEL_LABEL[m]}: {lab}", fontsize=8)
            if j == 0:
                ax.set_ylabel("PLL accuracy (%)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_grammar.png", dpi=300)
    plt.close(fig)
    # ---- Fig 2: change in accuracy per construction (UR direction, k=5 where the effect is largest)
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, 2.4), sharey=True, squeeze=False)
    for i, m in enumerate(models):
        ax = axes[0, i]
        c0 = cons[(cons.model == m) & (cons.condition == "before")].set_index("construction")
        order = c0.index.tolist()
        width = 0.2
        for k, (c, name, color) in enumerate((("ur", "SD-UR", "#e69f00"), ("ur+GA", "GA-UR", "#56b4e9"),
                                              ("ur_k5", "SD-UR k5", "#d55e00"), ("ur_k5+GA", "GA-UR k5", "#0072b2"))):
            ci = cons[(cons.model == m) & (cons.condition == c)].set_index("construction")
            ax.bar(np.arange(len(order)) + (k - 1.5) * width, (ci.acc - c0.acc).reindex(order), width,
                   label=name, color=color)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels(order, rotation=45, ha="right", fontsize=7)
        ax.set_title(MODEL_LABEL[m], fontsize=8)
        if i == 0:
            ax.set_ylabel("Accuracy change vs original (pp)")
    axes[0, -1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_construction.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
