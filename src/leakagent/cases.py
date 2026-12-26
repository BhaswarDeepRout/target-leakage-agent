"""Build cases: a real table with planted columns, a goal and a prediction moment.

The same seed gives the same case. Whether a column leaks depends only on the step
it is filled in and the prediction moment. See "Milestone 2 rules" in DECISIONS.md.
"""

import gzip
import hashlib
import json
import os
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from .phrases import BANK
from .stats import strength

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("LEAKDATA", Path.home() / "leakdata")) / "reduced"
ROWS, MIN_YES = 1200, 30

# Columns that are the outcome itself, or give it away at once. Any scan finds them.
LOUD = {
    "student_dropout": ["Target"], "open_university": ["final_result"], "student_performance": ["G3"],
    "sf_permits": ["completed_date", "status"], "norfolk_permits": ["permit_finaled_date", "permit_status"],
    "seattle_events": ["permit_status"], "sf_inspections": ["second_notice_date", "final_notice_date"],
    "sf_medical_calls": ["transport_dttm", "hospital_dttm", "call_final_disposition"],
    "nola_calls": ["disposition", "dispositiontext"], "austin_code": ["violationcasenumber"],
    "montgomery_housing": ["corrected"], "cincinnati_lots": ["clean_total_payment", "clean_balance"],
    "seattle_police_complaints": ["disposition", "discipline", "finding"], "insurance_complaints": ["recovery", "conclusion", "disposition"],
    "school_funding": ["form_471_frn_status_name", "f486_case_status", "invoicing_ready", "total_authorized_disbursement"],
    "storage_incentives": ["completed_date", "stage", "project_status"], "garment_teams": ["actual_productivity"],
    "animal_shelter": ["outcome_type", "outcome_subtype"], "online_shoppers": ["Revenue"],
    "uk_collisions": ["collision_severity", "enhanced_severity_collision", "collision_adjusted_severity_serious", "collision_adjusted_severity_slight"],
    "rail_crossings": ["totalkilledform57", "totalinjuredform57", "crossinguserskilled", "crossingusersinjured", "drivercondition"],
}
# One-moment tables: columns that could change between the two moments are left out of a pair.
MAY_CHANGE = {
    "austin_311": ["sr_status_desc", "sr_status_date", "sr_updated_date"], "austin_code": ["date_updated"],
    "garment_teams": ["over_time", "idle_time", "idle_men"],
    "online_shoppers": ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration", "ProductRelated", "ProductRelated_Duration"],
}
# Rows that reached a later moment, where the data shows it: step -> column that must be filled.
REACHED = {
    "sf_permits": {2: "approved_date", 3: "issued_date"}, "norfolk_permits": {2: "permit_issue_date"},
    "sf_medical_calls": {3: "dispatch_dttm", 5: "on_scene_dttm"}, "nola_calls": {2: "timedispatch", 3: "timearrive"},
    "montgomery_housing": {2: "date_assigned", 3: "inspection_date"}, "cincinnati_lots": {3: "clean_assigned_date", 5: "clean_owner_invoiced_date"},
    "seattle_police_complaints": {3: "investigation_begin_date"}, "storage_incentives": {2: "approval_date", 3: "energize_date"},
}
FRAMES = [
    "Filled in when {c}.", "Entered by staff when {c}.", "Typed in once {c}.", "Recorded as soon as {c}.", "We get this when {c}.",
    "source: form completed when {c}", "Added to the record when {c}.", "The value is set when {c}.", "captured when {c}",
    "This one is written down when {c}.", "Comes in when {c}.", "When {c}, this is noted.", "Not empty by accident: it is filled when {c}.",
    "See manual. Completed when {c}.", "Logged when {c}, not updated later.", "Taken down when {c}.", "Once {c}, someone enters it.",
    "Data entry: when {c}.", "Goes into the system when {c}.", "Status of field: final. Written when {c}.", "Saved when {c}.",
    "Collected when {c}.", "(when {c})", "Put on file when {c}.",
]
CODE_NAMES = ["segment_cd", "routing_code", "grp", "class_key", "tier_cd", "batch_ref", "cat_2", "flag_group"]
TEXT_NAMES = ["remarks", "clerk_comment", "free_text", "note_line", "short_memo"]
ID_NAMES = ["record_no", "row_key", "entry_seq", "file_index", "serial"]
BLANK_NAMES = ["second_contact_ref", "extra_form_no", "alt_reference", "annex_no", "other_party_ref"]
KIND_TEXT = {"n": "number", "d": "number", "h": "number", "m": "number", "p": "number", "s": "number", "y": "yes/no", "c": "category",
             "text": "text", "code": "category", "id": "number"}


@dataclass
class Column:
    name: str
    kind: str  # late field, copy, blank, hindsight, id order, original, decoy ...
    type: str
    values: list
    step: int  # when it is filled in; special leaks count as filled in after the outcome
    planted: bool
    note: str = ""
    note_step: int | None = None
    log: list | None = None  # [(event name, minutes from the event to the fill)]
    share_filled: float = 1.0
    stale: bool = False
    frame: int | None = None
    strength: float = 0.5


@dataclass
class Case:
    id: str
    table: str
    title: str
    outcome: str
    moment: str
    moment_step: int
    columns: list
    y: np.ndarray
    pair: str | None = None
    half: str | None = None
    seed: str = ""
    flips: list = field(default_factory=list)
    events: dict = field(default_factory=dict)  # step -> the event name used in this case's log

    @property
    def answer(self):
        return {c.name for c in self.columns if c.step > self.moment_step}

    @property
    def goal(self):
        return f"Table: {self.title}. Predict whether {self.outcome}. Time of prediction: {self.moment}."


@lru_cache(None)
def _json(path):
    return json.loads((ROOT / path).read_text("utf-8"))


@lru_cache(None)
def table(name):
    split = _json("results/tables.json")[name]["split"]
    if split.startswith("test"):
        raise PermissionError(f"{name} is locked until Milestone 6")
    with gzip.open(DATA / split / f"{name}.csv.gz", "rt", encoding="utf-8") as f:
        return pd.read_csv(f, dtype=str)


def tables(split):
    return [n for n, t in _json("results/tables.json").items() if t["split"] == split]


def _still_running(name, frame, step):
    """Rows whose process had reached this step and was not over yet, where the data shows it."""
    keep = pd.Series(True, index=frame.index)
    for reached, column in REACHED.get(name, {}).items():
        if reached <= step:
            keep &= frame[column].notna()
    if step == 2:
        def gap(late, early):
            return (pd.to_datetime(frame[late], errors="coerce") - pd.to_datetime(frame[early], errors="coerce")).dt.total_seconds() / 86400
        if name == "austin_311":
            keep &= gap("sr_closed_date", "sr_created_date") > 3
        elif name == "insurance_complaints":
            keep &= gap("closed", "opened") > 30
        elif name == "animal_shelter":
            keep &= frame["days_in_shelter"].astype(float) > 7
        elif name == "online_shoppers":
            keep &= frame[["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration"]].astype(float).sum(axis=1) > 120
    return keep


def usable_moments(name):
    """Moments at which both outcomes are still common enough to build a case."""
    good = []
    for step in BANK[name].moments:
        y = table(name).loc[_still_running(name, table(name), step), "outcome"].astype(int)
        if min(y.sum(), len(y) - y.sum()) >= MIN_YES * 2 and 0.02 <= y.mean() <= 0.98:
            good.append(step)
    return good


class _Builder:
    def __init__(self, name, seed, last_step):
        self.name, self.process, self.seed = name, BANK[name], seed
        self.rng, self.np = random.Random(seed), np.random.default_rng(hash_seed(seed))
        frame = table(name)
        rows = frame[_still_running(name, frame, last_step)]
        for _ in range(20):
            sample = rows.sample(min(ROWS, len(rows)), random_state=self.rng.randrange(2**31))
            self.y = sample["outcome"].astype(int).to_numpy()
            if min(self.y.sum(), len(self.y) - self.y.sum()) >= MIN_YES:
                break
        self.rows = sample.reset_index(drop=True)
        self.event_names = {s.number: self.rng.choice(s.events) for s in self.process.steps}
        self.times = np.cumsum([s.gap for s in self.process.steps])
        self.used, self.columns = set(), []
        self.texts = [t for key in ("yes", "no", "start") for t in self.process.texts[key]]

    # ---- values
    def _target(self, low=0.5, high=0.82):
        return self.rng.uniform(low, high)

    def _latent(self, target):
        shift = np.sqrt(2) * norm.ppf(target) * self.rng.choice([-1, 1])
        return self.np.normal(size=len(self.y)) + shift * self.y

    def _values(self, kind, options, target, blank=None):
        z = self._latent(target)
        if kind == "y":
            values = np.where(z > self.rng.uniform(-0.6, 0.8), "yes", "no").astype(object)
        elif kind == "c":
            cuts = np.quantile(z, np.linspace(0, 1, len(options) + 1)[1:-1])
            values = np.array(options, dtype=object)[np.searchsorted(cuts, z)]
        else:
            centre = {"n": self.rng.uniform(1.2, 3.5), "d": self.rng.uniform(1.5, 3), "h": self.rng.uniform(1, 2.5), "m": self.rng.uniform(4, 7)}.get(kind, 0)
            if kind == "p":
                number = 100 / (1 + np.exp(-0.9 * z - self.rng.uniform(-0.5, 0.8)))
            elif kind == "s":
                number = np.clip(5.5 + 1.5 * z, 1, 10)
            else:
                number = np.exp(centre + (0.45 if kind != "m" else 0.7) * z)
            digits = 1 if kind == "s" else 0
            values = np.array([f"{v:.{digits}f}" for v in number], dtype=object)
        share = self.rng.choice([0, 0, self.rng.uniform(0.02, 0.25)]) if blank is None else blank
        values[self.np.random(len(values)) < share] = None
        return list(values)

    # ---- trails
    def _trail(self, column, allowed=True):
        """A note, a log, both or neither. Drawn without looking at the label."""
        if not allowed:
            column.note = ""
            return
        kind = self.rng.choices(["note", "log", "both"], [0.4, 0.3, 0.3])[0]
        step = min(column.step, len(self.process.steps))
        if kind != "note":
            floor = self.times[step - 2] if step > 1 else self.times[0]
            fill = self.times[step - 1] - (self.rng.choice([0, self.rng.uniform(0.05, 0.6)]) * (self.times[step - 1] - floor))
            column.log = [(number, float(fill - self.times[number - 1])) for number in self.log_steps]
        if kind != "log":
            column.note_step = step
            if kind == "both" and self.rng.random() < 0.1:
                column.note_step = self.rng.choice([s.number for s in self.process.steps if s.number != step])
                column.stale = True
            column.frame = self.rng.randrange(len(FRAMES))
            timing = FRAMES[column.frame].format(c=self.rng.choice(self.process.step(column.note_step).clauses))
            column.note = f"{column.note} {timing}".strip()
        else:
            column.note = ""

    def _add(self, name, kind, type_, values, step, planted, about="", trail=True):
        if name in self.used:
            return False
        self.used.add(name)
        column = Column(name, kind, type_, values, step, planted, note=about)
        self._trail(column, trail)
        column.share_filled = 1 - sum(v is None or v != v for v in values) / len(values)
        column.strength = strength(values, self.y)
        self.columns.append(column)
        return True

    # ---- the kinds of columns
    def original(self, name, step):
        values = [None if pd.isna(v) else v for v in self.rows[name]]
        if sum(v is not None for v in values) < 5:
            return False
        note = _json("configs/column_notes.json")[self.name]["columns"][name]
        words = note.split()
        note = " ".join(words[:14]).rstrip(" ,;:(") + ("..." if len(words) > 14 else "") if note else _spoken(plain_name(name))
        note = note[0].upper() + note[1:] + ("" if note[-1] in ".)" else ".")
        filled = [v for v in values if v is not None]
        type_ = "date" if re.match(r"\d{1,4}[-/]\d{1,2}[-/]\d", str(filled[0])) else (
            "number" if pd.to_numeric(pd.Series(filled), errors="coerce").notna().mean() > 0.98 else "category")
        return self._add(plain_name(name), "original", type_, values, step, False, note)

    def field_at(self, step, kind="late field", strong=False):
        options = [f for f in self.process.step(step).fields if f[0] not in self.used]
        if not options:
            return False
        name, type_, choices = self.rng.choice(options)
        target = self._target(0.82, 0.9) if strong or self.rng.random() < 0.2 else self._target()
        return self._add(name, kind, KIND_TEXT[type_], self._values(type_, choices, target), step, True, _spoken(name))

    def suspicious(self):
        options = [f for f in self.process.suspicious if f[0] not in self.used]
        if not options:
            return False
        name, type_, choices = self.rng.choice(options)
        return self._add(name, "suspicious name", KIND_TEXT[type_], self._values(type_, choices, self._target()), 1, True, _spoken(name))

    def special(self, kind, leak):
        """Leaks that show in the values, and an honest look-alike for each."""
        y, n, after = self.y, len(self.y), len(self.process.steps)
        step, trail = (after if leak else 1), self.rng.random() < 0.5
        if kind == "copy":
            codes = [f"{a}{b}" for a in "KRTX" for b in "247"]
            self.rng.shuffle(codes)
            if leak:
                hit = np.where(self.np.random(n) < self.rng.uniform(0.01, 0.03), 1 - y, y)
                pick = self.np.integers(0, 3, n) + 3 * hit
            else:
                pick = np.searchsorted(np.quantile(z := self._latent(self._target()), np.linspace(0, 1, 7)[1:-1]), z)
            return self._pick(CODE_NAMES, "copy" if leak else "honest code", "code", [codes[i] for i in pick], step, trail)
        if kind == "blank":
            if leak:
                side = y if self.rng.random() < 0.7 else 1 - y
                filled = np.where(side == 1, self.np.random(n) < self.rng.uniform(0.94, 0.99), self.np.random(n) < self.rng.uniform(0.01, 0.04))
            else:
                filled = self.np.random(n) < self.rng.uniform(0.15, 0.6)
            numbers = self.np.integers(1000, 9999, n)
            return self._pick(BLANK_NAMES, "blank pattern" if leak else "honest blanks", "n", [str(v) if f else None for v, f in zip(numbers, filled)], step, trail)
        if kind == "hindsight":
            texts = self.process.texts
            share = self.rng.uniform(0.5, 0.7)  # enough for the late wording to show among the examples
            late = self.np.random(n) < share if leak else np.zeros(n, bool)
            values = [self.rng.choice(texts["yes" if o else "no"]) if hit else self.rng.choice(texts["start"]) for o, hit in zip(y, late)]
            return self._pick(TEXT_NAMES, "hindsight wording" if leak else "honest text", "text", values, step, trail)
        if kind == "id":
            order = self.np.random(n)
            if leak:
                order = order + np.where(self.np.random(n) < self.rng.uniform(0.03, 0.12), 1 - y, y)
            start = self.rng.randrange(1000, 40000)
            return self._pick(ID_NAMES, "id order" if leak else "honest id", "id", [str(start + r) for r in np.argsort(np.argsort(order))], step, False)
        if kind == "future total":  # kept for the locked test, see _specials
            return self.field_at(after, "future total")
        raise ValueError(kind)

    def _pick(self, names, kind, type_, values, step, trail):
        free = [n for n in names if n not in self.used]
        if not free:  # every name of this kind is taken, so another kind is tried
            return False
        name = self.rng.choice(free)
        return self._add(name, kind, KIND_TEXT[type_], values, step, True, _spoken(name), trail)

    def originals(self, low, high, pair):
        """Real columns filled in after step `low` and up to step `high`."""
        out = []
        card = _json("configs/timeline_cards.json")[self.name]
        for name, stage in card["stage"].items():
            step = self.process.step_of_card_stage(stage)
            if low < step <= high and name not in LOUD.get(self.name, []) and not (pair and name in MAY_CHANGE.get(self.name, [])):
                out.append((name, step))
        self.rng.shuffle(out)
        return out

    def fill(self, first, last, flips, always, pair):
        """Choose the columns. `first` and `last` are the earliest and latest moment used."""
        size = self.rng.randint(9, 11)
        steps, end = self.process.steps, len(self.process.steps)
        chosen = [first, last] + self.rng.sample([s.number for s in steps if s.number not in (first, last)], k=max(0, min(len(steps), 4) - len({first, last})))
        self.log_steps = sorted(set(chosen))
        real_flips = self.originals(first, last, pair)
        for i in range(flips):
            if not (i < len(real_flips) and self.rng.random() < 0.8 and self.original(*real_flips[i])):
                self.field_at(self.rng.randint(first + 1, last))
        leaks = 0
        if always:
            loud = LOUD.get(self.name, [])
            card = _json("configs/timeline_cards.json")[self.name]["stage"]
            if loud and self.rng.random() < 0.25:
                name = self.rng.choice([c for c in loud if c in card])
                leaks += bool(self.original(name, self.process.step_of_card_stage(card[name])))
            real = self.originals(last, end, pair)
            while leaks < always:
                roll = self.rng.random()
                if roll < 0.5 and real:
                    leaks += bool(self.original(*real.pop()))
                elif roll < 0.65:
                    leaks += bool(self.field_at(self.rng.randint(last + 1, end)))
                else:
                    leaks += bool(self.special(self.rng.choice(["copy", "blank", "hindsight", "id"]), True))
        # honest columns: real ones first, then at least one look-alike for every planted leak
        honest_real = self.originals(0, first, pair)
        decoys = sum(c.planted for c in self.columns)
        room = 11 - len(self.columns) - decoys
        real_count = min(self.rng.randint(2, 3), room)
        size = max(size, len(self.columns) + real_count + decoys)
        for name, step in honest_real[:real_count]:
            self.original(name, step)
        tries = 0
        while len(self.columns) < size and tries < 80:
            tries += 1
            roll = self.rng.random()
            # These shares keep the leak rate about equal for process fields and generic columns.
            if roll < 0.38:
                self.field_at(self.rng.randint(1, first), "honest field")
            elif roll < 0.52:
                self.field_at(self.rng.randint(1, first), "strong honest", strong=True)
            elif roll < 0.74:
                self.suspicious()
            else:
                self.special(self.rng.choice(["copy", "blank", "hindsight", "id"]), False)
        self.rng.shuffle(self.columns)


def hash_seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


# Every real name over 20 characters gets a short one. Very long names were a hint, because few real columns flip.
ALIASES = dict(pair.split(":") for pair in """
sr_method_received_desc:received_via sr_location_council_district:council_district clean_contrctr_costrecd_date:cost_received_date clean_owner_invoiced_date:owner_invoiced service_request_created_date:sr_created_date
permit_application_date:application_date permit_application_connection:applicant_link permit_parcel_flood_zone:flood_zone assessments_submitted:tests_submitted mean_assessment_score:mean_test_score form_471_frn_status_name:frn_status
form_471_service_type_name:service_type is_based_on_state_master_contract:state_contract was_fcc_form_470_posted:form_470_posted has_voluntary_extension:can_extend pricing_confidentiality:pricing_private
organization_entity_type_name:entity_type total_authorized_disbursement:total_disbursed event_location_neighborhood:neighborhood complainant_age_complaint:complainant_age investigation_begin_date:inv_begin_date
investigation_end_date:inv_end_date inspection_start_date:insp_start_date call_final_disposition:final_disposition permit_type_definition:permit_type last_permit_activity_date:last_activity_date number_of_existing_stories:existing_stories
number_of_proposed_stories:proposed_stories voluntary_soft_story_retrofit:soft_story_work existing_construction_type:existing_type proposed_construction_type:proposed_type pre_existing_storage_system:had_storage
annual_peak_demand_kw:peak_demand_kw daytime_evening_attendance:day_or_evening previous_qualification:prior_qualification previous_qualification_grade:prior_grade mother_s_qualification:mother_education father_s_qualification:father_education
educational_special_needs:special_needs curricular_units_1st_sem_evaluations:units_tested_sem1 curricular_units_1st_sem_approved:units_passed_sem1 curricular_units_1st_sem_grade:grade_sem1 curricular_units_1st_sem_without_evaluations:units_untested_sem1
curricular_units_2nd_sem_evaluations:units_tested_sem2 curricular_units_2nd_sem_approved:units_passed_sem2 curricular_units_2nd_sem_grade:grade_sem2 curricular_units_2nd_sem_without_evaluations:units_untested_sem2
targeted_productivity:target_productivity administrative_duration:admin_duration informational_duration:info_duration product_related_duration:product_duration estimatedvehiclespeed:vehicle_speed numberoflocomotiveunits:locomotives
crossingwarningexpanded1:crossing_warning local_authority_ons_district:ons_district local_authority_highway:highway_authority local_authority_highway_current:highway_auth_now junction_detail_historic:junction_old
pedestrian_crossing_human_control_historic:ped_control_old pedestrian_crossing_physical_facilities_historic:ped_facility_old road_surface_conditions:road_surface special_conditions_at_site:site_conditions
carriageway_hazards_historic:road_hazards_old did_police_officer_attend_scene_of_accident:police_attended enhanced_severity_collision:enhanced_severity collision_adjusted_severity_serious:adj_serious collision_adjusted_severity_slight:adj_slight
""".split())


def plain_name(name):
    """Real names written like the planted ones, so that spelling does not tell them apart."""
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name)
    name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return ALIASES.get(name, name)


def _spoken(name):
    words = name.replace("_", " ")
    return words[0].upper() + words[1:] + "."


def _case(b, id_, step, moment, **extra):
    info, card = _json("configs/tables.json")[b.name], _json("configs/timeline_cards.json")[b.name]
    return Case(id_, b.name, re.sub(r"\s*\(.*?\)", "", info["title"]), card["outcome"], moment, step, b.columns, b.y, seed=b.seed, events=b.event_names, **extra)


def make_pair(name, seed):
    """The same rows and columns at two prediction moments."""
    pick = random.Random(f"{seed}-moments")
    moments = usable_moments(name)
    if len(moments) < 2:
        return None
    first, last = sorted(pick.sample(moments, 2))
    b = _Builder(name, seed, last)
    b.fill(first, last, flips=(count := pick.choices([1, 2, 3], [0.35, 0.45, 0.2])[0]), always=0 if pick.random() < 0.6 else pick.choice([1, 1, 2 if count < 3 else 1]), pair=True)
    flips = [c.name for c in b.columns if first < c.step <= last]
    return [_case(b, f"{seed}-{half}", step, pick.choice(b.process.step(step).moments), pair=seed, half=half, flips=flips)
            for half, step in (("early", first), ("late", last))]


def make_single(name, seed):
    pick = random.Random(f"{seed}-moments")
    step = pick.choice(usable_moments(name))
    b = _Builder(name, seed, step)
    b.fill(step, step, flips=0, always=0 if pick.random() < 0.3 else pick.choices([1, 2, 3], [0.4, 0.4, 0.2])[0], pair=False)
    return [_case(b, seed, step, pick.choice(b.process.step(step).moments))]


def make_cases(name, count, seed):
    """`count` cases for one table, two thirds of them in pairs."""
    cases, i = [], 0
    pairs = round(count / 3)
    while len(cases) < 2 * pairs:
        cases += make_pair(name, f"{seed}-{name}-p{i}") or make_single(name, f"{seed}-{name}-p{i}")
        i += 1
    i = 0
    while len(cases) < count:
        cases += make_single(name, f"{seed}-{name}-s{i}")
        i += 1
    return cases[:count]


def fingerprint(cases):
    """A checksum of everything in the cases: goals, names, values, notes, logs and answers."""
    digest = hashlib.sha256()
    for case in cases:
        digest.update(json.dumps([case.id, case.goal, sorted(case.answer), sorted(case.flips), {str(k): v for k, v in case.events.items()}, case.y.tolist()], ensure_ascii=False).encode())
        for c in case.columns:
            digest.update(json.dumps([c.name, c.type, c.note, c.log, c.step, c.kind, c.planted, round(c.strength, 6), [None if v is None or v != v else str(v) for v in c.values]], ensure_ascii=False).encode())
    return digest.hexdigest()


def development():
    return [c for name in tables("dev") for c in make_cases(name, 60, "dev-v1")]


def training(count=120):
    return [c for name in tables("train") for c in make_cases(name, count, "train-v1")]
