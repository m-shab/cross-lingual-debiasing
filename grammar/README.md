# Member 4: grammar check and grammar-aware SentenceDebias

No model is trained here. Bias scoring uses Member 2's `updated_baseline/scoring.py`, statistics use Member 2's `updated_baseline/stats.py`, and the bias directions are Member 3's saved SentenceDebias directions (`debiasing/expanded_dataset/results.zip`: 10k Wikipedia pairs per language, seeds 0–2, top-5 PCA rows). Checks that this is consistent:

* our "before" scores match Member 2's pair files exactly (mBERT native 300 = 54.00, translated 242 = 46.69, English 262 = 50.38);
* our plain SentenceDebias scores on the native test split match Member 3's for all 24 runs (`results_final/m3_reproduction_check.csv`, max difference 0.0);
* re-fitting Member 3's seed-0 Urdu direction with our code gives |cos| = 0.9999998 (mBERT) and 0.9999996 (XLM-R) with the saved one.

## Run

```bash
bash grammar/run_all.sh     # creates .venv if needed, scores everything, then runs the analysis
```

`run_final.py` scores (cached per condition, so it resumes; `--models`, `--seeds`, `--only` select a subset). `analyse_final.py` builds every table and figure from the pair-level files and loads no model. A full run takes about 2 h per model on an Apple M-series GPU and about 1 h per model on a Kaggle T4. The XLM-R scores and the `*+GA_g3` English-direction scores in `results_final/` were produced on Kaggle with the same code.

## Method

* **Grammar check.** 300 agreement minimal pairs (`data/grammar_pairs_expanded.csv`, 150 F / 150 M controllers, 10 constructions). The model is right when the pseudo-log-likelihood (PLL) of the correct sentence is higher than that of the wrong one. We also report the CrowS-style score (shared tokens only) and the PLL margin.
* **Grammar-aware SentenceDebias (GA).** On the same Urdu Wikipedia sentences Member 3 used for each seed, we swap only agreement words (Member 1's `use_for = grammar` list: تھا↔تھی, گیا↔گئی, اچھا↔اچھی, …) and run Member 3's PCA recipe. That gives a grammatical-gender subspace `G` (about 5,000 sentence pairs per seed). We then project out `V' = orthonormalise(V − V Gᵀ G)` instead of `V`, at the same place as Member 3 (final hidden states, before the LM head).
* **Conditions** per model and seed: plain SD with the English or Urdu direction (`en`, `ur`); GA with one grammar direction (`+GA`, the setting fixed in the plan); k = 5 bias directions (`_k5`); and k_g = 2 or 3 grammar directions (`+GA_g2`, `+GA_g3`).
* **Choosing k_g (`select_kg.py`).** k_g = 1 was the planned setting. After it failed on XLM-R, we split the 300 grammar pairs into 100 dev / 200 test (`results_final/grammar_split.csv`, stratified by construction × gender, seed 0) and, per model, pick k_g ∈ {1, 2, 3} with the best mean dev accuracy over 3 seeds × {en, ur} at k = 1 (ties → smaller k_g). The split and the rule were fixed before any k_g = 2 run, but k_g = 1 and 3 had already been seen on all 300 pairs, so the test is not fully blind.
* **Tests.** Exact McNemar tests on grammar pairs, with Holm correction within each model × seed × k family. Member 2's paired exact test and non-inferiority test (3-point margin on |stereo% − 50|, one-sided 95% bootstrap bound) on the native test split (Member 3's frozen 240), translated 242 and English 262.

## Results (mean of 3 seeds; `results_final/headline.csv`)

| | mBERT acc | F | M | XLM-R acc | F | M |
|---|---|---|---|---|---|---|
| original | 76.3 | 66.7 | 86.0 | 82.7 | 80.0 | 85.3 |
| SD-UR | 72.0 | **58.0** | 86.0 | 78.4 | 83.3 | **73.6** |
| GA-UR | 75.8 | 66.7 | 84.9 | 78.6 | 83.8 | **73.3** |
| GA-UR, k_g=3 | 75.8 | 66.7 | 84.9 | 82.1 | 80.7 | 83.6 |
| SD-EN | 74.8 | 62.2 | 87.3 | 76.6 | 74.7 | 78.4 |
| GA-EN | 77.2 | 68.0 | 86.4 | 77.6 | 81.6 | **73.6** |
| GA-EN, k_g=3 | 77.3 | 68.0 | 86.7 | 82.9 | 80.4 | 85.3 |
| GA-EN, k_g=2 | – | – | – | 82.1 | 79.3 | 84.9 |
| GA-UR, k_g=2 | – | – | – | 82.4 | 82.0 | 82.9 |
| SD-EN k=5 | 70.6 | **55.6** | 85.6 | 69.9 | **59.6** | 80.2 |
| GA-EN k=5 | 76.6 | 67.8 | 85.3 | 74.3 | 79.3 | 69.3 |

## Findings

1. **A large part of the gender direction is grammatical gender.** For mBERT, cos² between Member 3's k=1 direction and `g` is 0.54 (EN) and 0.46 (UR). For XLM-R it is 0.44 (EN) and 0.002 (UR) with one grammar direction, but 0.61 / 0.49 with three.
2. **mBERT: plain SD hurts feminine agreement, GA does not.** SD-UR lowers feminine accuracy from 66.7 to 58.0 (significant after Holm in 3/3 seeds), and SD-EN k=5 lowers it to 55.6 (3/3). No GA condition differs significantly from the original model. GA restores feminine accuracy relative to SD (3/3 seeds for SD-UR and SD-EN k=5).
3. **XLM-R: the planned GA (k_g=1) does not work.** It moves the damage from feminine to masculine pairs (masculine stays significantly below the original in 3/3 seeds), and with the English direction it pushes English CrowS to 34.4% stereotype preference. With k_g=3 grammar returns to 82.1 (UR) and 82.9 (EN).
4. **Dev/test selection of k_g** (`kg_selection.csv`, `kg_test_*.csv`). Dev picks k_g = 1 for mBERT (81.7 vs 81.5) and k_g = 2 for XLM-R (79.0, tied with k_g = 3; k_g = 1 gives 70.7). On the 200 held-out pairs, XLM-R GA2 scores 83.7 (EN) / 84.2 (UR) vs 84.5 original with no seed significantly worse even uncorrected; SD drops to 72.2–72.3 at k = 5 (Holm 3/3) and GA2 recovers it (82.7–84.0, Holm 3/3 vs SD). mBERT held-out GA stays within 1 point of the original 74.0; SD-UR loses 11 pairs per seed (uncorrected p < .05, not Holm).
5. **Bias.** Plain SD does not significantly lower stereotype preference on any dataset. GA is non-inferior to plain SD on the native test and English for mBERT (GA-UR: 3/3 seeds each) but not on translated CrowS. XLM-R GA-UR (k_g=1) passes on all three sets. XLM-R GA-EN fails everywhere with k_g=1; with the selected k_g=2 it passes on native 3/3, translated 2/3, English 1/3, and GA2-UR passes on English 3/3 but native 0/3 (`noninferiority.csv`, `kg_test_noninferiority.csv`).
6. **Plain SD's small gain on translated CrowS comes from agreement-only pairs.** On the 28 pairs whose only Urdu gender cue is morphological, mBERT SD-UR moves 32.1 → 39.3 while GA stays at 28.6. On the other 214 pairs: 48.6 → 49.8 (SD) and 48.8 (GA).

## Files in `results_final/`

`grammar_summary.csv`, `grammar_by_seed.csv`, `grammar_by_construction.csv`, `grammar_mcnemar.csv`, `error_examples.csv`, `bias_summary.csv`, `bias_by_seed.csv`, `bias_paired_vs_before.csv`, `noninferiority.csv`, `morph28.csv`, `headline.csv`, `m3_reproduction_check.csv`, `grammar_split.csv`, `kg_selection.csv`, `kg_test_grammar.csv`, `kg_test_mcnemar.csv`, `kg_test_noninferiority.csv`, `fig_grammar.png`, `fig_construction.png`, `directions/` (grammar subspaces and diagnostics) and `pairs/` (pair-level scores).

The older `run_grammar.py` and `results/` are the intermediate-report run (104 grammar pairs, 91 native pairs, mBERT only) and are kept for reference.
