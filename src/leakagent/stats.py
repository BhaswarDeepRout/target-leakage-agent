"""How well one column predicts the outcome on its own (5-fold AUC)."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

FOLD_SEED = 7


def auc(y, score):
    y = np.asarray(y)
    positive = int(y.sum())
    negative = len(y) - positive
    if not positive or not negative:
        return 0.5
    return float((rankdata(score)[y == 1].sum() - positive * (positive + 1) / 2) / (positive * negative))


def as_number(values):
    """The column as numbers or dates in order, or None for categories."""
    text = pd.Series(values, dtype="object")
    filled = text.dropna()
    if not len(filled):
        return None
    number = pd.to_numeric(filled, errors="coerce")
    if number.notna().mean() > 0.98:
        return pd.to_numeric(text, errors="coerce").to_numpy(float)
    sample = filled.astype(str).head(50)
    if sample.str.contains(r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}").mean() > 0.9:
        dates = pd.to_datetime(text, errors="coerce", format="mixed", utc=True)
        if dates.notna().sum() > 0.9 * len(filled):
            return np.where(dates.isna(), np.nan, dates.astype("int64").to_numpy(float))
    return None


def groups(values):
    """Ten bands for numbers, or the values themselves, with blanks as a group of their own."""
    number = as_number(values)
    if number is None:
        codes = pd.factorize(pd.Series(values, dtype="object").astype("string"))[0]
        return codes + 1
    blank = np.isnan(number)
    edges = np.unique(np.nanquantile(number, np.linspace(0, 1, 11)[1:-1])) if (~blank).any() else np.array([])
    return np.where(blank, 0, np.searchsorted(edges, np.nan_to_num(number), side="right") + 1)


def strength(values, y):
    """5-fold AUC of the outcome rate per group. 0.5 means no use at all."""
    y, codes = np.asarray(y, float), groups(values)
    fold = np.random.default_rng(FOLD_SEED).integers(0, 5, len(y))
    score, size = np.zeros(len(y)), codes.max() + 1
    for k in range(5):
        train = fold != k
        total = np.bincount(codes[train], minlength=size)
        yes = np.bincount(codes[train], weights=y[train], minlength=size)
        rate = (yes + 5 * y[train].mean()) / (total + 5)
        score[~train] = rate[codes[~train]]
    return max(0.5, auc(y, score))
