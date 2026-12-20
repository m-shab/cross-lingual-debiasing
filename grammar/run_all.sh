#!/usr/bin/env bash
# Member 4: reproduce every grammar / grammar-aware number in the final report.
#   bash grammar/run_all.sh            (from the repo root)
# Scoring is cached per condition, so re-running only fills in what is missing.
# ~2 h per model on an Apple M-series GPU; ~1 h per model on a Kaggle T4.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
if [ ! -x "$PY" ]; then
  uv venv .venv --python 3.11
  uv pip install --python .venv/bin/python torch 'transformers>=4.40,<5' scikit-learn scipy pandas matplotlib sentencepiece protobuf tqdm
fi

"$PY" grammar/run_final.py --models mbert xlmr --seeds 0 1 2   # scoring (GPU / MPS if available)
"$PY" grammar/analyse_final.py                                 # tables, tests, figures
"$PY" grammar/select_kg.py                                     # dev/test choice of k_g
