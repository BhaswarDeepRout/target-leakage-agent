"""Rivals 1 to 3: a scan, hand-written rules and LightGBM. All use only what the tools return.

They may ask about every column without a question limit, which favours them. They
do not use the phrase bank. Their settings are chosen on train tables only.
"""

import random
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .score import case_score
from .tools import Investigation

LATE = """after afterwards final finished closed closes close closing ends end ended over last result outcome settled archive archived
paid resolved completed complete leaves leaving gone signed settles shut wrapped done late later repaired returned departure exit""".split()
EARLY = """first opens open opened starts start new begins begin request application arrives received intake logged log asks arrival initial
enrolment registration signs reports reported created complaint form lands""".split()
STOP = set("the a an of to is are and in on for with has have it its at by when as this that from not no nobody nothing just be been will".split())


def stems(text):
    words = re.findall(r"[a-z]+", text.lower())
    return {re.sub(r"(ing|ed|es|s|ion|ions)$", "", w)[:7] for w in words if w not in STOP and len(w) > 2}


def look(case):
    """Everything the tools say about each column, as numbers and text."""
    moment = case.goal.split("Time of prediction: ")[1]
    ask, rows = Investigation(case), []
    ask._ask = lambda call, answer: answer  # no question limit for the rivals
    listed = {line.split(": ")[0]: line.split(": ", 1)[1] for line in ask.list_columns().splitlines()}
    for position, (name, line) in enumerate(listed.items()):
        type_, blank, has = line.split(", ")
        note, log, profile = ask.column_note(name), ask.filled_when(name), ask.profile(name)
        r = {"case": case.id, "table": case.table, "column": name, "position": position / len(listed), "type": type_, "blank": float(blank.split("%")[0]) / 100,
             "has_note": "note" in has, "has_log": "log" in has, "strength": float(ask.strength(name)[4:]), "note": "" if note == "no description" else note, "moment": moment}
        blanks = [int(v) for v in re.findall(r"(\d+)% blank", profile)]
        r["blank_gap"] = abs(blanks[0] - blanks[1]) / 100
        halves = [tuple(float(x.rstrip(".")) for x in v) for v in re.findall(r"half between ([-\d.e+]+) and ([-\d.e+]+)", profile)]
        r["halves_apart"] = float(len(halves) == 2 and (halves[0][0] > halves[1][1] or halves[1][0] > halves[0][1]))
        parts = profile.split(". Outcome no:")
        top = [{v: int(n) for v, n in re.findall(r"'(.*?)' (\d+)%", part)} for part in parts] if len(parts) == 2 else [{}, {}]
        r["top_difference"] = sum(abs(top[0].get(v, 0) - top[1].get(v, 0)) for v in {**top[0], **top[1]}) / 200
        r["top_shared"] = len(set(top[0]) & set(top[1])) if top[0] and top[1] else -1
        r["id_like"] = float(bool(re.search(r"(^|_)(no|id|key|seq|index|serial)$", name)))
        unit = {"day": 1440, "hour": 60, "minute": 1, "second": 1 / 60}
        events = [(0.0, e) for e in re.findall(r"same time as '(.*?)'", log)]
        events += [(float(n) * unit[u.rstrip("s")] * (1 if way == "after" else -1), e) for n, u, way, e in re.findall(r"(\d+) (\w+) (after|before) '(.*?)'", log)]
        events.sort(key=lambda x: -x[0])
        r["events_after"] = sum(g > 0 for g, _ in events)
        r["events_before"] = sum(g < 0 for g, _ in events)
        r["place"] = (r["events_after"] / (len(events) - 1)) if len(events) > 1 else -1
        match = [len(stems(e) & stems(moment)) / len(stems(e) | stems(moment)) for _, e in events]
        best = int(np.argmax(match)) if events and max(match) > 0 else None
        r["match"] = max(match) if events else -1
        r["after_match"] = np.sign(events[best][0]) if best is not None else 0
        words = re.findall(r"[a-z]+", r["note"].lower())
        r["late_words"], r["early_words"] = sum(w in LATE for w in words), sum(w in EARLY for w in words)
        r["name_late"], r["name_early"] = (sum(w in group for w in re.findall(r"[a-z]+", name.lower())) for group in (LATE, EARLY))
        r["note_match"] = len(stems(r["note"]) & stems(moment)) / max(1, len(stems(moment)))
        moment_words = re.findall(r"[a-z]+", moment.lower())
        r["moment_late"], r["moment_early"] = sum(w in LATE for w in moment_words), sum(w in EARLY for w in moment_words)
        r["events"] = " ; ".join(e for _, e in events)
        r["leak"] = name in case.answer
        rows.append(r)
    return rows


def frame_of(cases):
    frame = pd.DataFrame([r for c in cases for r in look(c)])
    frame["strength_rank"] = frame.groupby("case")["strength"].rank(ascending=False)
    return frame


def answers_from(frame, flagged):
    flagged = pd.Series(np.asarray(flagged, bool), index=frame.index)
    out = {case: ([], 0) for case in frame["case"].unique()}
    for case, group in frame[flagged].groupby("case"):
        out[case] = (group["column"].tolist(), 0)
    return out


def mean_score(frame, flagged):
    """Average case score, computed fast from one row per column."""
    f, leak = np.asarray(flagged, float), frame["leak"].to_numpy(float)
    code, _ = pd.factorize(frame["case"])
    hit, given, real = (np.bincount(code, weights=w) for w in (f * leak, f, leak))
    return float(np.where(real == 0, given == 0, 2 * hit / np.maximum(given + real, 1)).mean())


@dataclass
class Scan:
    limit: float = 0.8

    def fit(self, train):
        limits = np.linspace(0.55, 1.01, 93)
        self.limit = float(max(limits, key=lambda x: mean_score(train, train["strength"] >= x)))
        return self

    def flag(self, frame):
        return frame["strength"] >= self.limit


class Rules:
    """Strength, blanks, split numbers, mirrored codes, fill dates and keywords, with tuned limits."""

    def flag(self, f, p=None):
        p = p or self.settings
        pattern = (f["strength"] >= p["strength"]) | (f["blank_gap"] >= p["blank_gap"]) | (f["top_difference"] >= p["top"])
        pattern |= (f["halves_apart"] > 0) & (f["strength"] >= p["apart"]) | (f["id_like"] > 0) & (f["strength"] >= p["id"])
        matched = f["has_log"] & (f["match"] >= p["match"])
        unmatched = f["has_log"] & ~matched
        dated = matched & (f["after_match"] > 0) | unmatched & (f["place"] >= np.where(f["moment_late"] > f["moment_early"], p["place_late"], p["place_early"]))
        noted = f["has_note"] & ~f["has_log"] & (f["late_words"] - p["early_weight"] * f["early_words"] >= p["words"]) & (f["note_match"] <= p["note_match"])
        named = f["name_late"] - f["name_early"] >= p["name"]
        return pattern | dated & p["use_log"] | noted & p["use_note"] | named

    def fit(self, train, tries=1500, seed=1):
        rng = random.Random(seed)
        space = dict(strength=[0.85, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 2], blank_gap=[0.3, 0.5, 0.7, 0.85, 2], top=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 2], apart=[0.7, 0.8, 0.88, 2],
                     id=[0.6, 0.7, 0.8, 0.9, 2], match=[0.01, 0.1, 0.2, 0.3, 2], place_late=[0.3, 0.4, 0.6, 0.7, 0.9, 1, 2], place_early=[0.3, 0.4, 0.6, 0.7, 0.9, 1, 2],
                     early_weight=[0, 0.5, 1, 2], words=[1, 2, 3, 9], note_match=[0, 0.1, 0.2, 1], name=[1, 2, 9], use_log=[True, True, False], use_note=[True, True, False])
        best = (-1, None)
        for _ in range(tries):
            p = {k: rng.choice(v) for k, v in space.items()}
            best = max(best, (mean_score(train, self.flag(train, p)), p), key=lambda x: x[0])
        for _ in range(4):  # then improve one setting at a time
            for key, options in space.items():
                for value in options:
                    p = {**best[1], key: value}
                    best = max(best, (mean_score(train, self.flag(train, p)), p), key=lambda x: x[0])
        self.settings = best[1]
        return self


class Boosted:
    """LightGBM on every number above, plus simple text features of the goal, notes, names and events."""

    NUMBERS = ["position", "blank", "has_note", "has_log", "strength", "strength_rank", "blank_gap", "halves_apart", "top_difference", "top_shared", "id_like", "events_after",
               "events_before", "place", "match", "after_match", "late_words", "early_words", "name_late", "name_early", "note_match", "moment_late", "moment_early"]
    TEXTS = {"note": 25, "moment": 15, "column": 10, "events": 10}

    def __init__(self, leave_out=()):
        self.numbers = [c for c in self.NUMBERS if c not in leave_out]
        self.texts = {k: v for k, v in self.TEXTS.items() if k not in leave_out}

    def _matrix(self, f, fit=False):
        parts = [f[self.numbers].to_numpy(float), pd.get_dummies(pd.Categorical(f["type"], ["number", "category", "yes/no", "text", "date"])).to_numpy(float)]
        if fit:
            self.tools = {}
        for column, size in self.texts.items():
            text = f[column].str.replace("_", " ")
            if fit and not text.str.strip().any():  # plain cases have no log
                continue
            if fit:
                words = TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True)
                self.tools[column] = (words, TruncatedSVD(size, random_state=0).fit(words.fit_transform(text)))
            if column not in self.tools:
                continue
            words, svd = self.tools[column]
            parts.append(svd.transform(words.transform(text)))
        return np.hstack(parts)

    def _model(self):
        return LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.6, reg_lambda=5, random_state=0, n_jobs=6, verbose=-1)

    def fit(self, train, folds=5, only=None):
        """`only` sets the limit on one kind of case, even when the model learns from both."""
        names = sorted(train["table"].unique())
        held_out = np.zeros(len(train))
        for k in range(folds):  # the limit is chosen on tables the model has not seen
            test = train["table"].isin(names[k::folds]).to_numpy()
            model = self._model().fit(self._matrix(train[~test], fit=True), train.loc[~test, "leak"])
            held_out[test] = model.predict_proba(self._matrix(train[test]))[:, 1]
        used = np.ones(len(train), bool) if only is None else (train["kind"] == only).to_numpy()
        scored = train[used].reset_index(drop=True)
        self.limit = float(max(np.linspace(0.05, 0.95, 91), key=lambda x: mean_score(scored, held_out[used] >= x)))
        self.held_out = held_out
        self.model = self._model().fit(self._matrix(train, fit=True), train["leak"])
        return self

    def probability(self, frame):
        return self.model.predict_proba(self._matrix(frame))[:, 1]

    def flag(self, frame):
        return self.probability(frame) >= self.limit
