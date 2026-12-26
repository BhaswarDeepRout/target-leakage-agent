"""Runs on a private Kaggle CPU machine, not on the laptop.

Some sources only publish whole files that contain names, street addresses or
exact coordinates. This script downloads them there, keeps an allow-list of
columns, samples at most 20,000 rows and writes the reduced tables plus a
manifest. Only the output is ever copied to the laptop.

It prints no outcome counts and no relation between any column and an outcome.
"""

import collections
import hashlib
import io
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd

ROWS, SEED = 20_000, 20261226
RAW, OUT = Path("/tmp/raw"), Path("/kaggle/working")
RAW.mkdir(parents=True, exist_ok=True)
manifest = {}

SBA = "https://data.sba.gov/sites/default/files/uploaded_resources/FOIA_7a_FY2010_FY2019_asof_260930.csv"
MSHA = "https://arlweb.msha.gov/OpenGovernmentData/DataSets/Accidents.zip"
STATS19 = "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2023.csv"
STORMS = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
FDA_INDEX = "https://api.fda.gov/download.json"
BPI = "https://data.4tu.nl/file/35ed7122-966a-484e-a0e1-749b64e3366d/864493d1-3a58-47f6-ad6f-27f95f995828"
BPI_MD5 = "4eb909242351193a61e1c15b9c3cc814"  # published on the 4TU page


def fetch(url, name):
    path = RAW / name
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with urllib.request.urlopen(request, timeout=300) as r, open(path, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            sha.update(chunk)
            md5.update(chunk)
    return path, {"source_url": url, "source_bytes": path.stat().st_size,
                  "source_sha256": sha.hexdigest(), "source_md5": md5.hexdigest()}


def save(name, frame, info, header, keep):
    missing = [c for c in keep if c not in frame.columns]
    frame = frame[[c for c in keep if c in frame.columns]]
    info["rows_available"] = len(frame)
    if len(frame) > ROWS:
        frame = frame.sample(ROWS, random_state=SEED).sort_index()
    path = OUT / f"{name}.csv"
    frame.to_csv(path, index=False, lineterminator="\n")
    manifest[name] = {**info, "source_columns": list(header), "missing": missing,
                      "columns_removed": [c for c in header if c not in keep],
                      "rows": len(frame), "columns": list(frame.columns),
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    print(name, len(frame), "rows", len(frame.columns), "columns; missing:", missing, flush=True)


def guarded(job):
    try:
        job()
    except Exception as error:  # one failed source must not lose the others
        manifest[job.__name__] = {"error": repr(error)}
        print("FAILED", job.__name__, repr(error), flush=True)


def sba_loans():
    keep = """Program BorrState GrossApproval SBAGuaranteedApproval ApprovalDate ApprovalFY
        FirstDisbursementDate ProcessingMethod InitialInterestRate FixedorVariableInterestInd
        TermInMonths NaicsCode NaicsDescription FranchiseCode ProjectState SBADistrictOffice
        CongressionalDistrict BusinessType BusinessAge LoanStatus PaidInFullDate ChargeOffDate
        GrossChargeOffAmount RevolverStatus JobsSupported CollateralInd SoldSecMrktInd AsOfDate""".split()
    path, info = fetch(SBA, "sba.csv")
    frame = pd.read_csv(path, dtype=str, encoding="latin-1")
    header = list(frame.columns)
    lower = {c.lower(): c for c in header}
    frame = frame.rename(columns={lower[k.lower()]: k for k in keep if k.lower() in lower})
    header = list(frame.columns)
    status = frame["LoanStatus"].str.strip().str.upper().str.replace(" ", "")
    frame = frame[status.isin(["CHGOFF", "PIF", "P I F"])]
    save("sba_loans", frame, info, header, keep)


def mine_accidents():
    keep = """CAL_YR ACCIDENT_DT ACCIDENT_TIME SHIFT_BEGIN_TIME SUBUNIT DEGREE_INJURY FIPS_STATE_CD
        UG_LOCATION UG_MINING_METHOD MINING_EQUIP CLASSIFICATION ACCIDENT_TYPE NO_INJURIES TOT_EXPER
        MINE_EXPER JOB_EXPER OCCUPATION ACTIVITY INJURY_SOURCE NATURE_INJURY INJ_BODY_PART
        SCHEDULE_CHARGE DAYS_RESTRICT DAYS_LOST TRANS_TERM RETURN_TO_WORK_DT IMMED_NOTIFY
        INVEST_BEGIN_DT COAL_METAL_IND""".split()
    path, info = fetch(MSHA, "msha.zip")
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as f:
            frame = pd.read_csv(f, sep="|", dtype=str, encoding="latin-1", on_bad_lines="skip")
    header = list(frame.columns)
    frame = frame[pd.to_numeric(frame["CAL_YR"], errors="coerce").between(2010, 2024)]
    save("mine_accidents", frame, info, header, keep)


def uk_collisions():
    path, info = fetch(STATS19, "stats19.csv")
    frame = pd.read_csv(path, dtype=str)
    private = re.compile(r"easting|northing|longitude|latitude|lsoa|reference|ref_no|index", re.I)
    save("uk_collisions", frame, info, list(frame.columns), [c for c in frame.columns if not private.search(c)])


def storm_events():
    listing = urllib.request.urlopen(STORMS, timeout=120).read().decode()
    name = sorted(re.findall(r'"(StormEvents_details[^"]*_d2023_[^"]*\.csv\.gz)"', listing))[-1]
    keep = """STATE YEAR MONTH_NAME EVENT_TYPE CZ_TYPE WFO BEGIN_DATE_TIME CZ_TIMEZONE END_DATE_TIME
        INJURIES_DIRECT INJURIES_INDIRECT DEATHS_DIRECT DEATHS_INDIRECT DAMAGE_PROPERTY DAMAGE_CROPS
        SOURCE MAGNITUDE MAGNITUDE_TYPE FLOOD_CAUSE CATEGORY TOR_F_SCALE TOR_LENGTH TOR_WIDTH
        TOR_OTHER_WFO DATA_SOURCE""".split()
    path, info = fetch(STORMS + name, "storms.csv.gz")
    frame = pd.read_csv(path, dtype=str, compression="gzip")
    header = list(frame.columns)
    save("storm_events", frame[frame["DAMAGE_PROPERTY"].notna()], info, header, keep)


def fda(kind, section, name, keep, date, since):
    index = json.load(urllib.request.urlopen(FDA_INDEX, timeout=120))
    rows, info = [], {"source_url": [], "source_bytes": 0, "source_sha256": []}
    header = set()
    for part in index["results"][kind][section]["partitions"]:
        path, one = fetch(part["file"], "fda.zip")
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
            results = json.load(io.TextIOWrapper(f, "utf-8"))["results"]
        for r in results:
            header.update(r)
            if (r.get(date) or "").replace("-", "") >= since:
                rows.append({k: r.get(k) for k in keep})
        info["source_url"].append(one["source_url"])
        info["source_sha256"].append(one["source_sha256"])
        info["source_bytes"] += one["source_bytes"]
    save(name, pd.DataFrame(rows), info, sorted(header), keep)


def drug_recalls():
    fda("drug", "enforcement", "drug_recalls", """state country product_type
        product_quantity reason_for_recall distribution_pattern voluntary_mandated
        initial_firm_notification recall_initiation_date center_classification_date report_date
        termination_date status classification""".split(), "recall_initiation_date", "20120101")


def device_clearances():
    fda("device", "510k", "device_clearances", """state country_code device_name product_code
        advisory_committee advisory_committee_description review_advisory_committee clearance_type
        third_party_flag expedited_review_flag statement_or_summary date_received decision_date
        decision_code decision_description""".split(), "date_received", "20150101")


def purchase_orders():
    path, info = fetch(BPI, "bpi.xes")
    info["md5_matches_publisher"] = info["source_md5"] == BPI_MD5
    case_columns = ["Item Type", "GR-Based Inv. Verif.", "Goods Receipt", "Source", "Doc. Category name",
                    "Company", "Spend classification text", "Spend area text", "Sub spend area text",
                    "Document Type", "Item Category"]
    rows, activities = [], collections.Counter()
    for _, node in ET.iterparse(path):
        if not node.tag.endswith("trace"):
            continue
        case = {c.get("key"): c.get("value") for c in node if not c.tag.endswith("event")}
        events = []
        for e in node:
            if e.tag.endswith("event"):
                a = {c.get("key"): c.get("value") for c in e}
                events.append((a["time:timestamp"], a["concept:name"], float(a.get("Cumulative net worth (EUR)") or 0)))
                activities[a["concept:name"]] += 1
        events.sort(key=lambda x: x[0])

        def first(activity):
            return next((t for t, n, _ in events if n == activity), None)

        def count(activity):
            return sum(n == activity for _, n, _ in events)

        created = next((e for e in events if e[1] == "Create Purchase Order Item"), None)
        if created and first("Record Invoice Receipt"):
            rows.append({**{c: case.get(c) for c in case_columns},
                         "order_created_at": created[0], "order_value": created[2],
                         "vendor_invoice_dated": first("Vendor creates invoice"),
                         "first_goods_receipt_at": first("Record Goods Receipt"),
                         "goods_receipt_count": count("Record Goods Receipt"),
                         "first_invoice_receipt_at": first("Record Invoice Receipt"),
                         "invoice_receipt_count": count("Record Invoice Receipt"),
                         "price_change_count": count("Change Price"),
                         "quantity_change_count": count("Change Quantity"),
                         "invoice_cleared_at": first("Clear Invoice"),
                         "payment_block_removed_at": first("Remove Payment Block"),
                         "last_event_at": events[-1][0], "event_count": len(events)})
        node.clear()
    info["activities"] = dict(activities)
    frame = pd.DataFrame(rows)
    save("purchase_orders", frame, info, list(frame.columns), list(frame.columns))


for job in (sba_loans, mine_accidents, uk_collisions, storm_events, drug_recalls, device_clearances, purchase_orders):
    guarded(job)
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
