"""
Member 4 final-deliverable runner (scoring only; analysis is in analyse_final.py).

    python grammar/run_final.py                       # both models, seeds 0 1 2
    python grammar/run_final.py --models mbert --seeds 0

Inputs (nothing is re-collected or re-trained):
  data/grammar_pairs_expanded.csv         300 agreement minimal pairs (M1)
  data/native_urdu_expanded.csv           300 native stereotype pairs (M1)
  data/crows_pairs_gender_ur_eval.csv     242 translated CrowS gender pairs (M1)
  baseline/english_gender_all_results.csv 262 English CrowS gender pairs (M2)
  debiasing/expanded_dataset/results.zip  M3's saved directions (10k Wikipedia pairs,
                                          seeds 0-2, top-5 PCA rows) and the Urdu
                                          Wikipedia sentences each seed was fit on

Conditions per model and seed:
  en, ur                 M3's plain SentenceDebias, k=1 (first PCA row)
  en+GA, ur+GA           grammar-aware: same direction minus its grammar component (k_g=1)
  en_k5, ur_k5 (+GA)     ablation: k=5 bias directions
  *+GA_g2, *+GA_g3       k_g=2 / k_g=3 grammar directions (k_g is chosen on the grammar dev split)
"before" (the unmodified model) is scored once per model.

Outputs under grammar/results_final/:
  directions/<model>/seed<N>/grammar_k3.npy/.json   grammar subspace G (rows are nested PCA
                                                     components, so G[:1] is the k_g=1 direction)
  directions/<model>/diagnostics.json               overlaps, explained variance, reproduction check
  pairs/<model>/<seed|before>/<condition>__<set>.csv pair-level scores
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grammar_aware as ga  # noqa: E402

ROOT, DATA = ga.ROOT, os.path.join(ga.ROOT, "data")
OUT = os.path.join(HERE, "results_final")
M3_ZIP = os.path.join(ROOT, "debiasing", "expanded_dataset", "results.zip")
M3_RUN = "final_native_test"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def m3_direction(z, model, seed, lang):
    with z.open(f"{M3_RUN}/directions/{model}/seed{seed}/gender_direction_{lang}.npy") as f:
        return np.load(io.BytesIO(f.read()))


def m3_corpus(z, lang, seed):
    with z.open(f"{M3_RUN}/corpora/wiki_{lang}_seed{seed}_n10000.csv") as f:
        return pd.read_csv(f).sentence.astype(str).tolist()


def bias_sets():
    cols = ["pair_id", "sent_more", "sent_less", "stereo_antistereo"]
    native = ga.load_native_pairs(f"{DATA}/native_urdu_expanded.csv")
    ur = pd.read_csv(f"{DATA}/crows_pairs_gender_ur_eval.csv", encoding="utf-8-sig").rename(
        columns={"id": "pair_id", "sent_more_ur": "sent_more", "sent_less_ur": "sent_less"})
    en = pd.read_csv(f"{ROOT}/baseline/english_gender_all_results.csv")
    return {"native300": native[cols], "ur242": ur[cols], "en262": en[cols]}


def conditions(V_en, V_ur, G3):
    G1 = G3[:1]
    rm = ga.remove_grammar_component
    c = {"en": V_en[:1], "ur": V_ur[:1],
         "en+GA": rm(V_en[:1], G1), "ur+GA": rm(V_ur[:1], G1),
         "en_k5": V_en[:5], "ur_k5": V_ur[:5],
         "en_k5+GA": rm(V_en[:5], G1), "ur_k5+GA": rm(V_ur[:5], G1),
         "ur+GA_g3": rm(V_ur[:1], G3), "ur_k5+GA_g3": rm(V_ur[:5], G3),
         "en+GA_g3": rm(V_en[:1], G3), "en_k5+GA_g3": rm(V_en[:5], G3),
         "en+GA_g2": rm(V_en[:1], G3[:2]), "ur+GA_g2": rm(V_ur[:1], G3[:2]),
         "en_k5+GA_g2": rm(V_en[:5], G3[:2]), "ur_k5+GA_g2": rm(V_ur[:5], G3[:2])}
    for name, M in c.items():          # GA directions must be orthogonal to G
        if "+GA" in name:
            G = G3 if name.endswith("_g3") else G3[:2] if name.endswith("_g2") else G1
            assert ga.subspace_overlap(M, G) < 1e-6, name
    return c


def score_condition(model, tok, device, M, folder, cname, grammar, sets, force):
    os.makedirs(folder, exist_ok=True)
    tag = cname.replace("+", "_plus_")
    with ga.debiased(model, M):
        p = f"{folder}/{tag}__grammar300.csv"
        if force or not os.path.exists(p):
            t = time.time()
            ga.evaluate_grammar(model, tok, device, grammar).to_csv(p, index=False)
            log(f"  {cname:12s} grammar300 {time.time() - t:5.0f}s")
        for sname, df in sets.items():
            p = f"{folder}/{tag}__{sname}.csv"
            if force or not os.path.exists(p):
                t = time.time()
                ga.scoring.evaluate_df(model, tok, device, df, "sent_more", "sent_less",
                                       id_col="pair_id", progress=False).to_csv(p, index=False)
                log(f"  {cname:12s} {sname:10s} {time.time() - t:5.0f}s")


def main(models, seeds, force=False, reproduce=True, only=None):
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    sets = bias_sets()
    sw_gr = ga.sd.GenderSwapper(ga.load_grammar_word_pairs(f"{DATA}/gender_word_pairs_ur.csv"))
    sw_ur = ga.sd.GenderSwapper(ga.sd.load_urdu_pairs(f"{DATA}/gender_word_pairs_ur.csv"))
    z = zipfile.ZipFile(M3_ZIP)

    for mkey in models:
        log("model", mkey, "on", device)
        tok = AutoTokenizer.from_pretrained(ga.MODELS[mkey])
        model = AutoModelForMaskedLM.from_pretrained(ga.MODELS[mkey]).to(device).eval()
        grammar = ga.load_grammar_pairs(f"{DATA}/grammar_pairs_expanded.csv", tok)

        if not only or "before" in only:
            score_condition(model, tok, device, None, f"{OUT}/pairs/{mkey}/before", "before", grammar, sets, force)

        ddir = f"{OUT}/directions/{mkey}"
        diag_path = f"{ddir}/diagnostics.json"
        diag = json.load(open(diag_path)) if os.path.exists(diag_path) else {}

        # -- grammar subspace per seed (from the same Urdu Wikipedia sentences M3 used) --
        G = {}
        for s in seeds:
            prefix = f"{ddir}/seed{s}/grammar_k3"
            if os.path.exists(prefix + ".npy") and not force:
                G[s] = np.load(prefix + ".npy")
                meta = json.load(open(prefix + ".json"))
            else:
                log(f"  grammar direction seed {s}")
                d = ga.pca_direction(m3_corpus(z, "ur", s), sw_gr, model, tok, device, k=3)
                os.makedirs(os.path.dirname(prefix), exist_ok=True)
                np.save(prefix + ".npy", d["direction"])
                meta = {k: d[k] for k in ("explained", "n_pairs", "pool")}
                json.dump(meta, open(prefix + ".json", "w"), indent=2)
                G[s] = d["direction"]
            V_en, V_ur = m3_direction(z, mkey, s, "en"), m3_direction(z, mkey, s, "ur")
            rec = {"grammar_explained_k3": meta["explained"], "grammar_n_pairs": meta["n_pairs"],
                   "abs_cos_en_ur_k1": abs(float(V_en[0] @ V_ur[0]))}
            for lang, V in (("en", V_en), ("ur", V_ur)):
                for k in (1, 5):
                    for kg in (1, 3):
                        rec[f"overlap_{lang}_k{k}_with_G{kg}"] = ga.subspace_overlap(V[:k], G[s][:kg])
            diag[f"seed{s}"] = {**diag.get(f"seed{s}", {}), **rec}

        # -- sanity check: can we reproduce M3's Urdu direction with our embed()? --
        if reproduce and "reproduce_m3_ur_k1_abs_cos_seed0" not in diag and 0 in seeds:
            log("  reproduction check (seed 0, Urdu bias direction)")
            d = ga.pca_direction(m3_corpus(z, "ur", 0), sw_ur, model, tok, device, k=1)
            diag["reproduce_m3_ur_k1_abs_cos_seed0"] = abs(float(d["direction"][0] @ m3_direction(z, mkey, 0, "ur")[0]))
            diag["reproduce_m3_ur_k1_n_pairs"] = d["n_pairs"]
        os.makedirs(ddir, exist_ok=True)
        json.dump(diag, open(diag_path, "w"), indent=2)
        log("  diagnostics", json.dumps({k: v for k, v in diag.items() if not k.startswith("seed")}))

        # -- scoring --
        for s in seeds:
            conds = conditions(m3_direction(z, mkey, s, "en"), m3_direction(z, mkey, s, "ur"), G[s])
            for cname, M in conds.items():
                if only and cname not in only:
                    continue
                score_condition(model, tok, device, M, f"{OUT}/pairs/{mkey}/seed{s}", cname, grammar, sets, force)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mbert", "xlmr"], choices=list(ga.MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="+", help="score only these conditions")
    ap.add_argument("--no-reproduce", dest="reproduce", action="store_false")
    main(**vars(ap.parse_args()))
