"""Rival 6: match the goal, notes and log events by meaning, with a small sentence model.

The matches feed into the rules (rival 2) and LightGBM (rival 3). Everything that is
fitted here is fitted on train tables only.
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge

from .cases import DATA
from .rivals import Boosted, Rules, mean_score

MODELS = {  # name -> exact revision, licence and how the word vectors are pooled
    "all-MiniLM-L6-v2": {"source": "sentence-transformers/all-MiniLM-L6-v2", "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "licence": "Apache 2.0", "pool": "mean"},
    "bge-small-en-v1.5": {"source": "BAAI/bge-small-en-v1.5", "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", "licence": "MIT", "pool": "first"},
}
FOLDER = DATA.parent / "embed"
# Sentences at the two ends of any process. Written before any score, not tuned.
EARLY = ["This is known at the very beginning, before anything has happened.", "It is recorded when the case is opened."]
LATE = ["This is known only at the very end, once everything is over.", "It is recorded after the final result is known."]


class Embedder:
    """Unit-length sentence vectors on the CPU. Each text is embedded once and kept."""

    def __init__(self, name):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.name, self.torch, self.seen = name, torch, {}
        self.tokenizer = AutoTokenizer.from_pretrained(FOLDER / name)
        self.model = AutoModel.from_pretrained(FOLDER / name).eval()
        self.file = Path(FOLDER / f"{name}-vectors.npz")
        if self.file.exists():
            saved = np.load(self.file, allow_pickle=False)
            self.seen = dict(zip(saved["texts"].tolist(), saved["vectors"]))

    def __call__(self, texts):
        texts = [t or "no description" for t in texts]
        new = sorted(set(texts) - set(self.seen), key=len)
        with self.torch.inference_mode():
            for i in range(0, len(new), 128):
                batch = self.tokenizer(new[i : i + 128], padding=True, truncation=True, max_length=128, return_tensors="pt")
                hidden, mask = self.model(**batch).last_hidden_state, batch["attention_mask"][..., None]
                pooled = hidden[:, 0] if MODELS[self.name]["pool"] == "first" else (hidden * mask).sum(1) / mask.sum(1)
                self.seen.update(zip(new[i : i + 128], self.torch.nn.functional.normalize(pooled, dim=1).numpy().astype(np.float32)))
        if len(new) > 500:
            np.savez(self.file, texts=np.array(list(self.seen)), vectors=np.stack(list(self.seen.values())))
        return np.stack([self.seen[t] for t in texts])


def spoken(names):
    import re

    return [" ".join(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n).replace("_", " ").split()).lower() for n in names]


def matches(frame, embed):
    """What can be read off the vectors without fitting anything."""
    moment, note, name = embed(frame["moment"].tolist()), embed(frame["note"].tolist()), embed(spoken(frame["column"]))
    early, late = embed(EARLY).mean(0), embed(LATE).mean(0)
    axis = (late - early) / np.linalg.norm(late - early)
    has_note = frame["has_note"].to_numpy(bool)
    out = pd.DataFrame({"m_note_moment": np.where(has_note, (note * moment).sum(1), 0), "m_name_moment": (name * moment).sum(1), "m_note_axis": np.where(has_note, note @ axis, 0),
                        "m_name_axis": name @ axis, "m_moment_axis": moment @ axis}, index=frame.index)
    out["m_note_gap"] = np.where(has_note, out["m_note_axis"] - out["m_moment_axis"], 0)
    best, sign, soft, lead = np.full(len(frame), -1.0), np.zeros(len(frame)), np.zeros(len(frame)), np.zeros(len(frame))
    rows = [(i, e.split(" ; "), a, b) for i, (e, a, b) in enumerate(zip(frame["events"], frame["events_after"], frame["events_before"])) if e]
    if rows:
        vectors = embed([e for _, events, _, _ in rows for e in events])
        at = 0
        for i, events, after, before in rows:
            likeness = vectors[at : at + len(events)] @ moment[i]
            at += len(events)
            side = np.array([1] * int(after) + [0] * int(len(events) - after - before) + [-1] * int(before))  # events are sorted, latest gap first
            weight = np.exp(20 * (likeness - likeness.max()))
            order = np.sort(likeness)
            best[i], sign[i], soft[i] = likeness.max(), side[likeness.argmax()], (weight * side).sum() / weight.sum()
            lead[i] = order[-1] - order[-2] if len(order) > 1 else 0
    out["m_event_best"], out["m_event_sign"], out["m_event_soft"], out["m_event_lead"] = best, sign, soft, lead
    return out, {"note": note, "name": name, "moment": moment}


class Lateness:
    """How far along its process a sentence sounds, from 0 to 1. Learned from train tables."""

    def fit(self, vectors, place):
        self.note, self.name, self.moment = (Ridge(alpha=3.0).fit(vectors[k][ok], place[p][ok]) for k, p, ok in (
            ("note", "column", place["has_note"]), ("name", "column", np.ones(len(place["column"]), bool)), ("moment", "moment", np.ones(len(place["column"]), bool))))
        return self

    def __call__(self, vectors, has_note):
        note, name, moment = self.note.predict(vectors["note"]), self.name.predict(vectors["name"]), self.moment.predict(vectors["moment"])
        note = np.where(has_note, note, name)
        return pd.DataFrame({"l_note": note, "l_name": name, "l_moment": moment, "l_note_gap": note - moment, "l_name_gap": name - moment})


def places(frame, cases):
    """Where each column and moment lies in its process. Used for train tables only."""
    from .phrases import BANK

    column, moment = [], []
    by_id = {c.id: c for c in cases}
    for id_, name in zip(frame["case"], frame["column"]):
        case = by_id[id_]
        steps = max(max(x.step for x in case.columns), len(BANK[case.table].steps)) if case.columns[0].log is not None or any(x.planted for x in case.columns) else _stages(case.table)
        column.append(min(1.0, next(x.step for x in case.columns if x.name == name) / steps))
        moment.append(case.moment_step / steps)
    return {"column": np.array(column), "moment": np.array(moment), "has_note": frame["has_note"].to_numpy(bool)}


def _stages(table):
    from .cases import _json

    return len(_json("configs/timeline_cards.json")[table]["stages"])


class MeaningRules(Rules):
    """Rival 2, with extra rules that use the matches by meaning."""

    def flag(self, f, p=None):
        p = p or self.settings
        dated = f["has_log"] & (f["m_event_soft"] >= p["soft"]) & (f["m_event_best"] >= p["likeness"])
        noted = f["has_note"] & ~f["has_log"] & (f["l_note_gap"] >= p["note_gap"])
        named = ~f["has_note"] & ~f["has_log"] & (f["l_name_gap"] >= p["name_gap"])
        return super().flag(f, p) | dated | noted | named

    def fit(self, train, tries=1500, seed=1):
        plain = Rules().fit(train, tries, seed).settings
        space = dict(soft=[0.1, 0.3, 0.5, 0.7, 0.9, 2], likeness=[-1, 0.2, 0.3, 0.4, 0.5], note_gap=[-0.1, 0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 2], name_gap=[0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 2],
                     use_log=[True, False], use_note=[True, False], words=[1, 2, 3, 9], name=[1, 2, 9], strength=[0.85, 0.9, 0.94, 0.98, 2])
        start = {**plain, "soft": 2, "likeness": -1, "note_gap": 2, "name_gap": 2}
        best, rng = (mean_score(train, self.flag(train, start)), start), random.Random(seed)
        for _ in range(tries):
            p = {**plain, **{k: rng.choice(v) for k, v in space.items()}}
            best = max(best, (mean_score(train, self.flag(train, p)), p), key=lambda x: x[0])
        for _ in range(3):
            for key, options in space.items():
                for value in options:
                    p = {**best[1], key: value}
                    best = max(best, (mean_score(train, self.flag(train, p)), p), key=lambda x: x[0])
        self.settings = best[1]
        return self


class MeaningBoosted(Boosted):
    """Rival 3, with the matches by meaning and short versions of the vectors as extra columns."""

    EXTRA = ["m_note_moment", "m_name_moment", "m_note_axis", "m_name_axis", "m_moment_axis", "m_note_gap", "m_event_best", "m_event_sign", "m_event_soft", "m_event_lead",
             "l_note", "l_name", "l_moment", "l_note_gap", "l_name_gap"]

    def __init__(self, embed, size=16):
        super().__init__()
        self.numbers, self.embed, self.size = self.numbers + self.EXTRA, embed, size

    def _matrix(self, f, fit=False):
        parts = [super()._matrix(f, fit)]
        if fit:
            self.short = {}
        for key, texts in (("note", f["note"].tolist()), ("name", spoken(f["column"])), ("moment", f["moment"].tolist())):
            vectors = self.embed(texts)
            if fit:
                self.short[key] = TruncatedSVD(self.size, random_state=0).fit(vectors)
            parts.append(self.short[key].transform(vectors))
        return np.hstack(parts)


def add_meaning(train, train_cases, others, embed, folds=5):
    """Return the train frame and the other frames with the meaning columns added.

    Lateness for a train table comes from a model fitted on the other train tables, so
    that rivals see it as rough there as it will be on new tables.
    """
    base, vectors = matches(train, embed)
    place, names = places(train, train_cases), sorted(train["table"].unique())
    late = pd.DataFrame(index=train.index, columns=["l_note", "l_name", "l_moment", "l_note_gap", "l_name_gap"], dtype=float)
    for k in range(folds):
        test = train["table"].isin(names[k::folds]).to_numpy()
        part = lambda d, mask: {key: v[mask] for key, v in d.items()}
        late.loc[test] = Lateness().fit(part(vectors, ~test), part(place, ~test))(part(vectors, test), place["has_note"][test]).to_numpy()
    whole, out = Lateness().fit(vectors, place), [pd.concat([train, base, late], axis=1)]
    for frame in others:
        extra, v = matches(frame, embed)
        found = whole(v, frame["has_note"].to_numpy(bool))
        found.index = frame.index
        out.append(pd.concat([frame, extra, found], axis=1))
    return out
