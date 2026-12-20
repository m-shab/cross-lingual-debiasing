# Beyond Gender Neutrality: Cross-Lingual Gender Debiasing and Grammatical Preservation in Urdu Language Models

This project extends [Reusens et al. (2023)](https://aclanthology.org/) — *Investigating Bias in Multilingual Language Models: Cross-Lingual Transfer of Debiasing Techniques* — to Urdu. Urdu marks gender grammatically in adjectives and verbs, which raises a question the original paper didn't have to answer: when you debias a model by removing its "gender direction," do you also break its grammar?

We measure gender-stereotype bias in mBERT, XLM-R, and the bloom-1b7 LLM on English, Urdu-translated, and native-Urdu stereotype pairs; apply SentenceDebias; and test a **grammar-aware** variant of SentenceDebias that tries to remove social-stereotype information while leaving grammatical-gender agreement intact.

Full proposal: [`proposal.md`](proposal.md).

## Research questions

1.  Does debiasing transfer from English to Urdu, and how does an English-derived direction compare with an
Urdu-derived one?
2. Do translated and native Urdu data measure the samebias?
3. Does debiasing damage Urdu grammatical agreement, and can a grammar-aware variant avoid it?
**EXTRA: Open-source LLM baseline**: how does a non-fine-tuned decoder LLM (bloom-1b7) compare to the two masked LMs?

## Repository structure

```
.
├── proposal.md                  # Full project proposal
├── data/                        # Evaluation datasets (shared by every stage below)
│   ├── crows_pairs_gender_ur_translated.csv   # 242 CrowS-Pairs gender pairs, EN -> UR
│   ├── crows_pairs_gender_ur_eval.csv         # same 242, aligned by pair ID for scoring
│   ├── native_urdu_stereotypes.csv            # original 91 native-Urdu stereotype pairs
│   ├── native_urdu_expanded.csv               # expanded to 300 pairs
│   ├── urdu_grammar_pairs.csv                 # original 104 grammar agreement pairs
│   ├── grammar_pairs_expanded.csv             # expanded to 300 pairs
│   └── gender_word_pairs_ur.csv               # EN<->UR gender word-pair list used to build
│                                               # counterfactual Wikipedia sentences
│
├── baseline/                    # Intermediate-report baseline: mBERT only, old data
│   ├── baseline.ipynb
│   └── baseline_summary.csv, english_*_results.csv, urdu_gender_results.csv
│
├── updated_baseline/            # Final baseline: mBERT + XLM-R + bloom-1b7,
│   │                             old AND expanded native-Urdu data
│   ├── Baseline_v2.ipynb
│   ├── scoring.py                # shared masked-LM scoring module (mBERT + XLM-R)
│   ├── stats.py                  # shared stats module: bootstrap CI, paired exact test,
│   │                               Holm correction, Cohen's h, non-inferiority test
│   ├── baseline_summary_all_models.csv   # one row per model x dataset
│   ├── pairs__<model>__<dataset>.csv     # pair-level scores, every model x dataset
│   ├── bloom_bias_summary.csv / bloom_grammar_*.csv
│   └── rq2_native_vs_translated.csv      # native vs. translated, Holm-corrected
│
├── debiasing/                   # SentenceDebias
│   ├── sentence_debias.py        # builds EN/UR gender directions from Wikipedia,
│   │                               projects them out at scoring time, reuses the
│   │                               baseline's CrowS-Pairs scoring code exactly
│   ├── debiasing.ipynb           # first-pass mBERT run (English dir vs. Urdu dir)
│   ├── results/                  # single-seed results, legacy 91-pair native set
│   └── expanded_dataset/
│       ├── debiasing_v2.ipynb    # mBERT + XLM-R, 3 seeds, expanded 300-pair native set,
│       │                          k=1 and k=5 PCA directions, frozen dev/test split
│       └── summary.csv, direction_diagnostics.csv, all_paired_comparisons_UNADJUSTED.csv
│
└── grammar/                     # Grammar check + grammar-aware SentenceDebias
    ├── README.md                 # full method/results writeup for this stage
    ├── grammar_aware.py           # grammar-direction construction (agreement-only word
    │                               swaps) + grammar-aware projection, built on the
    │                               saved SentenceDebias directions and the shared
    │                               scoring/stats modules
    ├── run_grammar.py / results/      # intermediate-report run (104 pairs, mBERT only)
    └── run_final.py, run_all.sh, analyse_final.py / results_final/
                                   # final run: 300 grammar pairs, mBERT + XLM-R, 3 seeds,
                                   # non-inferiority tests, McNemar tests, figures
```

## How the pieces depend on each other

```
data/  ──────────────────────────────────────────────────────────────┐
  │                                                                   │
  ▼                                                                   │
updated_baseline/scoring.py, stats.py   (shared modules)              │
  │  used by  ──────────────────┬────────────────────────────────┐   │
  ▼                              ▼                                ▼   │
updated_baseline/*.csv    debiasing/sentence_debias.py   grammar/grammar_aware.py
(baseline, all models)    (bias directions)              (grammar directions, reuses
                                  │                        the saved bias directions)
                                  ▼                                ▼
                           debiasing/expanded_dataset/*    grammar/results_final/*
```

Nothing here trains a model. Every stage either *measures* stereotype/grammar preference with masked-token or log-probability scoring, or *computes a direction* (gender or grammar) by PCA over paired Wikipedia sentences and subtracts it from the model's hidden states at scoring time.

## Key results so far

**Baseline (before any debiasing)**: stereotype preference is close to 50% (no preference) almost everywhere; the clearest exception is bloom-1b7, which shows a real stereotypical bias on English (57.25%, CI excludes 50%) that reverses to anti-stereotypical on Urdu-translated pairs (40.91%, CI excludes 50% on the other side). See `updated_baseline/baseline_summary_all_models.csv`.

An early finding worth flagging: the original 91-pair native-Urdu set made mBERT look clearly biased (63.74%, CI entirely above 50%); on the expanded 300-pair set this drops to 54.0% with a CI spanning 50% — the smaller sample was likely overestimating bias.

**SentenceDebias**: does not significantly lower stereotype preference on any dataset for either model (`debiasing/expanded_dataset/summary.csv`).

**Grammar-aware SentenceDebias (`grammar/README.md`)**:
- A large part of what SentenceDebias treats as "gender direction" is actually grammatical gender (cos² up to 0.54 between the two for mBERT).
- For mBERT, plain SentenceDebias significantly lowers feminine-agreement accuracy (66.7% → 58.0%, Urdu direction); the grammar-aware variant does not, and is statistically non-inferior to plain SentenceDebias on bias reduction for the native and English test sets (not for translated CrowS).
- For XLM-R, the originally planned grammar-aware setup (1 grammar direction) doesn't work as intended — it shifts the damage to masculine agreement instead of fixing it; using 3 grammar directions (an ablation, not pre-registered) resolves this.

Full numbers and discussion: `grammar/README.md`.

## Reproducing results

| Stage | Entry point | Needs |
|---|---|---|
| Original baseline | `baseline/baseline.ipynb` | mBERT, GPU optional |
| Updated baseline | `updated_baseline/Baseline_v2.ipynb` | GPU (T4 tested), internet access to download mBERT/XLM-R/bloom-1b7 |
| SentenceDebias | `debiasing/expanded_dataset/debiasing_v2.ipynb` | GPU, `updated_baseline/scoring.py` + `stats.py` |
| Grammar-aware | `bash grammar/run_all.sh` | GPU; ~2h/model on Apple-silicon GPU, ~1h/model on a Kaggle T4 |

Each notebook/script expects the relevant CSVs from `data/` and the previous stage's outputs (e.g., `grammar/run_final.py` loads the saved SentenceDebias directions from `debiasing/expanded_dataset/results.zip`) — see the per-stage README/docstrings for exact paths.

### Dependencies

install `transformers`, `torch`, `accelerate`, `scipy`, `pandas`, `numpy`, and `tqdm`. GPU (CUDA or Apple MPS) is strongly recommended for every stage past the original baseline.

## References

1. Reusens, M., et al. (2023). *Investigating Bias in Multilingual Language Models: Cross-Lingual Transfer of Debiasing Techniques.* EMNLP.
2. Nangia, N., et al. (2020). *CrowS-Pairs: A Challenge Dataset for Measuring Social Biases in Masked Language Models.* [GitHub](https://github.com/nyu-mll/crows-pairs/tree/master)
