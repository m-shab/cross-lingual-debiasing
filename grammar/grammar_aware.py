"""
Member 4: grammar evaluation + grammar-aware SentenceDebias (mBERT and XLM-R).

Nothing here trains a model. Bias scoring is Member 2's shared scoring.py
(updated_baseline/), statistics are Member 2's stats.py, and the bias
directions are Member 3's saved SentenceDebias directions, so every number is
directly comparable with theirs. This file only adds what Member 4 owns:

1. Grammar check (does the model still know Urdu gender agreement?)
   For each minimal pair (correct vs. wrong agreement ending) we compute the
   pseudo-log-likelihood (PLL, Salazar et al. 2020): mask every token in turn
   and sum log P(token | rest). The model gets the pair right when
   PLL(correct) > PLL(incorrect). 100% = perfect agreement, 50% = chance.
   The CrowS-style score (shared tokens only, Member 2's metric) is reported
   as a robustness check.

2. Grammar-aware SentenceDebias (our method)
   Plain SentenceDebias removes a gender subspace V from every final hidden
   state. In Urdu part of V can encode *grammatical* gender (گیا/گئی,
   اچھا/اچھی), which the model needs to pick the right ending. We estimate a
   grammatical-gender subspace G with the same PCA recipe as Member 3, but the
   counterfactual swaps ONLY agreement words (Member 1's use_for == grammar
   list) and leaves nouns alone. We then project out
        V' = orthonormalise(V - (V G^T) G)
   instead of V. V' is orthogonal to G, so every hidden state's component
   along G is left untouched by construction.

The projection is applied exactly where Member 3 applies it: on the final
encoder hidden states, right before the masked-LM head
(model.cls for BERT, model.lm_head for XLM-R).
"""
from __future__ import annotations

import os
import re
import sys
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "updated_baseline"))
sys.path.insert(0, os.path.join(ROOT, "debiasing"))
import scoring  # noqa: E402  (Member 2)
import stats  # noqa: E402  (Member 2)
import sentence_debias as sd  # noqa: E402  (Member 3: GenderSwapper + word lists)

MODELS = {"mbert": "bert-base-multilingual-uncased",
          "xlmr": "FacebookAI/xlm-roberta-base"}


# --------------------------------------------------------------------------
# 1. Data loading + validation
# --------------------------------------------------------------------------
def _words(s: str):
    return re.findall(r"\w+", s)


def load_grammar_pairs(path: str, tokenizer=None) -> pd.DataFrame:
    """Each pair must differ in exactly one word (the target), and the
    tokenizer must actually see a difference."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    problems = []
    for _, r in df.iterrows():
        a, b = _words(r.correct), _words(r.incorrect)
        diff = [(x, y) for x, y in zip(a, b) if x != y]
        if len(a) != len(b) or diff != [(r.target_correct, r.target_wrong)]:
            problems.append(f"{r.id}: expected only {r.target_correct}->{r.target_wrong}, got {diff}")
        if tokenizer is not None and tokenizer(r.correct)["input_ids"] == tokenizer(r.incorrect)["input_ids"]:
            problems.append(f"{r.id}: identical after tokenisation")
    if problems:
        raise ValueError("grammar pair problems:\n" + "\n".join(problems))
    return df


def load_native_pairs(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    bad = df[df.sent_more_ur.str.strip() == df.sent_less_ur.str.strip()]
    if len(bad):
        raise ValueError(f"identical native pairs: {bad.id.tolist()}")
    return df.rename(columns={"id": "pair_id", "sent_more_ur": "sent_more",
                              "sent_less_ur": "sent_less"})


def load_grammar_word_pairs(csv_path: str):
    """Member 1's word list, use_for == 'grammar' (verb / adjective endings)."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df = df[df["use_for"].str.strip() == "grammar"]
    return [(m.strip(), f.strip()) for m, f in zip(df["male_ur"], df["female_ur"])]


# --------------------------------------------------------------------------
# 2. Model plumbing that works for BERT and XLM-R
# --------------------------------------------------------------------------
def encoder_for(model):
    return model.base_model                      # .bert or .roberta


def head_for(model):
    for name in ("cls", "lm_head"):
        if hasattr(model, name):
            return getattr(model, name)
    raise ValueError("unknown masked-LM head")


@torch.inference_mode()
def embed(sentences, model, tokenizer, device, pool="mean", batch_size=64, max_length=128):
    """Same as Member 3's embed(): last encoder layer, attention-masked mean,
    L2-normalised. Always call on the un-debiased model."""
    out = []
    for i in range(0, len(sentences), batch_size):
        enc = tokenizer(sentences[i:i + batch_size], return_tensors="pt",
                        padding=True, truncation=True, max_length=max_length)
        enc = {k: v.to(device) for k, v in enc.items()}
        h = encoder_for(model)(**enc).last_hidden_state
        if pool == "cls":
            v = h[:, 0]
        else:
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1)
        out.append(torch.nn.functional.normalize(v.float(), p=2, dim=-1).cpu())
    return torch.cat(out).numpy()


def pca_direction(sentences, swapper, model, tokenizer, device, k=1, pool="mean"):
    """Member 3's recipe (Liang et al. 2020): pair-centred PCA of
    sentence / counterfactual embeddings."""
    from sklearn.decomposition import PCA
    keep = [(s, swapper.swap(s)) for s in sentences]
    keep = [(s, c) for s, c in keep if s != c]
    a = embed([s for s, _ in keep], model, tokenizer, device, pool)
    b = embed([c for _, c in keep], model, tokenizer, device, pool)
    mu = (a + b) / 2.0
    X = np.concatenate([a - mu, b - mu], axis=0)
    pca = PCA(n_components=k, svd_solver="full").fit(X)
    return {"direction": pca.components_.astype(np.float32),
            "explained": pca.explained_variance_ratio_.tolist(),
            "n_pairs": len(keep), "pool": pool}


@contextmanager
def debiased(model, direction):
    """h <- h - sum_i <h, v_i> v_i on every final hidden state, before the LM head."""
    if direction is None:
        yield model
        return
    V = torch.as_tensor(np.asarray(direction), dtype=torch.float32).to(next(model.parameters()).device)

    def pre_hook(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        h = h - (h @ V.T.to(h.dtype)) @ V.to(h.dtype)
        if args:
            return (h,) + tuple(args[1:]), kwargs
        kwargs = dict(kwargs)
        kwargs["hidden_states"] = h
        return args, kwargs

    handle = head_for(model).register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        yield model
    finally:
        handle.remove()


# --------------------------------------------------------------------------
# 3. Grammar scoring
# --------------------------------------------------------------------------
def pll(model, tokenizer, device, sentence: str) -> float:
    """Pseudo-log-likelihood: mask every non-special token once."""
    enc = scoring._tokenize(tokenizer, device, sentence)
    n = enc["input_ids"].shape[1]
    return scoring._score_masked_tokens(model, tokenizer, device, enc, list(range(1, n - 1)))


def evaluate_grammar(model, tokenizer, device, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        pc = pll(model, tokenizer, device, r.correct)
        pi = pll(model, tokenizer, device, r.incorrect)
        cc, ci, _ = scoring.score_pair(model, tokenizer, device, r.correct, r.incorrect)
        rows.append({"id": r.id, "construction": r.construction,
                     "controller_gender": r.controller_gender, "animacy": r.animacy,
                     "source": r.get("source", ""),
                     "pll_correct": round(pc, 4), "pll_incorrect": round(pi, 4),
                     "pll_margin": round(pc - pi, 4), "pll_right": int(pc > pi),
                     "crows_correct": round(cc, 4), "crows_incorrect": round(ci, 4),
                     "crows_right": int(cc > ci)})
    return pd.DataFrame(rows)


def grammar_summary(res: pd.DataFrame, condition: str) -> list[dict]:
    """Overall accuracy + breakdowns (gender, animacy, construction)."""
    out = []
    groups = [("all", "all", res)]
    for col in ("controller_gender", "animacy", "construction"):
        for val, sub in res.groupby(col):
            groups.append((col, val, sub))
    for col, val, sub in groups:
        out.append({"condition": condition, "group": col, "value": val, "n": len(sub),
                    "pll_accuracy": round(sub.pll_right.mean() * 100, 2),
                    "crows_accuracy": round(sub.crows_right.mean() * 100, 2),
                    "mean_pll_margin": round(sub.pll_margin.mean(), 3)})
    return out


def mcnemar(before: pd.Series, after: pd.Series) -> dict:
    """Exact McNemar test on paired right/wrong outcomes."""
    from scipy.stats import binomtest
    before, after = np.asarray(before), np.asarray(after)
    lost = int(((before == 1) & (after == 0)).sum())
    gained = int(((before == 0) & (after == 1)).sum())
    p = binomtest(min(lost, gained), lost + gained, 0.5).pvalue if lost + gained else 1.0
    return {"pairs_lost": lost, "pairs_gained": gained, "mcnemar_p": float(p)}


# --------------------------------------------------------------------------
# 4. Grammar-aware projection
# --------------------------------------------------------------------------
def orthonormal_rows(M: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(np.asarray(M, dtype=np.float64).T)
    return q.T.astype(np.float32)


def remove_grammar_component(V: np.ndarray, G: np.ndarray) -> np.ndarray:
    """V' = V minus its projection on span(G), re-orthonormalised.
    V: (k, d) bias subspace, G: (k_g, d) grammar subspace."""
    G = orthonormal_rows(G).astype(np.float64)
    V = np.asarray(V, dtype=np.float64)
    return orthonormal_rows(V - (V @ G.T) @ G)


def subspace_overlap(V: np.ndarray, G: np.ndarray) -> float:
    """Share of V's unit energy inside span(G); for k = k_g = 1 this is cos^2."""
    G = orthonormal_rows(G).astype(np.float64)
    V = orthonormal_rows(V).astype(np.float64)
    return float(np.square(V @ G.T).sum() / V.shape[0])
