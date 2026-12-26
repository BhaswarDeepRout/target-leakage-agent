"""Download the real tables, keep only the needed columns, and save reduced copies.

    python scripts/fetch_tables.py                 # every table
    python scripts/fetch_tables.py sf_permits ...  # some tables

Data goes to the folder in LEAKDATA (default: ~/leakdata), never into the repo.
Outcomes follow DECISIONS.md. For test B this script only builds the files. It
prints column names, row counts and checksums, and nothing about any outcome.
Tables whose sources only offer whole files with private columns are made by
notebooks/strip_private_columns.py and picked up from LEAKDATA/raw/kaggle.
"""

import gzip
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("LEAKDATA", Path.home() / "leakdata"))
RAW, REDUCED = ROOT / "raw", ROOT / "reduced"
ROWS, SEED = 20_000, 20261226
UCI = "https://archive.ics.uci.edu/static/public"
PRIVATE = re.compile(r"address|street|latitude|longitude|easting|northing|email|inspector|contact_name"
                     r"|borrname|narrative|\bssn\b|phone|first_?name|last_?name", re.I)
NOT_PRIVATE = {("student_performance", "address")}  # only "U" or "R", for an urban or rural home
sources = {}  # table -> list of {url, bytes, sha256}


def download(table, url, name):
    path = RAW / table / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        for attempt in range(4):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(request, timeout=240) as r:
                    data = r.read()
                part = path.with_suffix(path.suffix + ".part")
                part.write_bytes(data)
                part.replace(path)
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))
    data = path.read_bytes()
    sources.setdefault(table, []).append({"url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    return path


def socrata(table, host, dataset, columns, where=None, limit=50_000, order=":id", name="rows.csv"):
    query = {"$select": ",".join(columns), "$limit": limit, "$order": order}
    if where:
        query["$where"] = where
    url = f"https://{host}/resource/{dataset}.csv?" + urllib.parse.urlencode(query)
    return pd.read_csv(download(table, url, name), dtype=str)


def uci_csv(table, number):
    return pd.read_csv(download(table, f"{UCI}/{number}/data.csv", "data.csv"), low_memory=False)


def uci_zip(table, number, slug):
    return zipfile.ZipFile(download(table, f"{UCI}/{number}/{slug}.zip", "source.zip"))


def flag(condition):
    return pd.Series(np.asarray(condition)).astype(int).to_numpy()


def days(late, early):
    return (pd.to_datetime(late, errors="coerce") - pd.to_datetime(early, errors="coerce")).dt.total_seconds() / 86400


# ---------------------------------------------------------------- train

def student_dropout():
    t = uci_csv("student_dropout", 697)
    return t.assign(outcome=flag(t["Target"] == "Dropout"))


def open_university():
    z = uci_zip("open_university", 349, "open+university+learning+analytics+dataset")
    names = {Path(n).name: n for n in z.namelist()}
    read = lambda n, **k: pd.read_csv(z.open(names[n]), **k)
    key = ["code_module", "code_presentation", "id_student"]
    t = read("studentInfo.csv").merge(read("studentRegistration.csv"), on=key, how="left")
    marks = read("studentAssessment.csv").merge(read("assessments.csv"), on="id_assessment")
    marks["score"] = pd.to_numeric(marks["score"], errors="coerce")
    marks = marks[marks["is_banked"] == 0].sort_values("date_submitted")
    grouped = marks.groupby(key)
    t = t.merge(grouped.agg(first_assessment_day=("date_submitted", "first"), first_assessment_score=("score", "first"),
                            assessments_submitted=("score", "size"), mean_assessment_score=("score", "mean")).reset_index(),
                on=key, how="left")
    clicks = read("studentVle.csv", usecols=key + ["date", "sum_click"])
    for label, part in {"clicks_before_start": clicks["date"] < 0, "clicks_first_30_days": clicks["date"].between(0, 30),
                        "clicks_whole_course": clicks["date"] > -10_000}.items():
        t = t.merge(clicks[part].groupby(key)["sum_click"].sum().rename(label).reset_index(), on=key, how="left")
        t[label] = t[label].fillna(0)
    return t.drop(columns="id_student").assign(outcome=flag(t["final_result"].isin(["Pass", "Distinction"])))


def student_performance():
    outer = uci_zip("student_performance", 320, "student+performance")
    inner = zipfile.ZipFile(io.BytesIO(outer.read("student.zip"))) if "student.zip" in outer.namelist() else outer
    t = pd.read_csv(inner.open("student-por.csv"), sep=";")
    return t.assign(outcome=flag(t["G3"] >= 10))


def sf_permits():
    t = socrata("sf_permits", "data.sf.gov", "i98e-djp9", """permit_type_definition primary_priority status status_date
        filed_date approved_date issued_date first_construction_document_date completed_date last_permit_activity_date
        number_of_existing_stories number_of_proposed_stories voluntary_soft_story_retrofit fire_only_permit
        estimated_cost revised_cost existing_use existing_units proposed_use proposed_units plansets
        existing_construction_type proposed_construction_type site_permit application_submission_method
        supervisor_district""".split(),
        "filed_date between '2015-01-01' and '2019-12-31' and primary_address_flag='Y'")
    return t.assign(outcome=flag(t["completed_date"].notna()))


def norfolk_permits():
    t = socrata("norfolk_permits", "data.norfolk.gov", "bnrb-u445", """ftpuser permit_application_date permit_issue_date
        permit_type permit_status permit_use_class permit_work_type permit_structure permit_building_square_footage
        permit_total_fee permit_total_payments permit_total_balance permit_project_cost permit_occupancy_required
        permit_application_connection permit_parcel_flood_zone inspection_type inspection_status
        inspection_scheduled_date inspection_completed_date permit_finaled_date ward""".split(),
        "permit_application_date between '2015-01-01' and '2021-12-31'", limit=150_000, order="ftpuser")
    t = t.sort_values(["ftpuser", "inspection_scheduled_date"]).drop_duplicates("ftpuser").drop(columns="ftpuser")
    return t.assign(outcome=flag(t["permit_finaled_date"].notna()))


def seattle_events():
    t = socrata("seattle_events", "cos-data.seattle.gov", "dm95-f8w5", """application_date permit_status permit_type
        event_category event_sub_category event_start_date event_end_date event_location_neighborhood council_district
        precinct attendance""".split())
    t = t[t["permit_status"].isin(["Issued", "Complete", "Cancelled", "Withdrawn", "Denied"])]
    return t.assign(outcome=flag(t["permit_status"].isin(["Issued", "Complete"])))


def sf_inspections():
    t = socrata("sf_inspections", "data.sf.gov", "wb4c-6hwj", """inspection_type_description battalion station
        billable_inspection inspection_start_date inspection_end_date inspection_status return_date
        corrective_action_date referral_agency invoice_date second_notice_date final_notice_date lien_date
        sent_to_bureau_of_delinquent_revenue invoice_amount fee penalty_amount posting_fee interest_amount paid_amount
        paid_date supervisor_district""".split(), "invoice_date is not null", limit=80_000)
    return t.assign(outcome=flag(t["second_notice_date"].notna()))


def sf_medical_calls():
    t = socrata("sf_medical_calls", "data.sf.gov", "nuek-vuh3", """received_dttm entry_dttm dispatch_dttm response_dttm
        on_scene_dttm transport_dttm hospital_dttm available_dttm call_final_disposition battalion station_area
        original_priority priority final_priority als_unit call_type_group number_of_alarms unit_type
        supervisor_district""".split(),
        "call_type='Medical Incident' and unit_sequence_in_call_dispatch=1 and call_date between '2023-01-01' and '2023-06-30'")
    return t.assign(outcome=flag(t["call_final_disposition"].isin(["Code 2 Transport", "Code 3 Transport"])))


def nola_calls():
    t = socrata("nola_calls", "data.nola.gov", "qf6q-pp4b", """type_ typetext priority initialtype initialtypetext
        initialpriority timecreate timedispatch timearrive timeclosed disposition dispositiontext selfinitiated beat zip
        policedistrict""".split(), "dispositiontext not in ('VOID','DUPLICATE','Test incident','None')", limit=60_000)
    return t.assign(outcome=flag(t["dispositiontext"] == "REPORT TO FOLLOW"))


def austin_311():
    t = socrata("austin_311", "data.austintexas.gov", "xwdj-i9he", """sr_type_desc sr_department_desc
        sr_method_received_desc sr_status_desc sr_status_date sr_created_date sr_updated_date sr_closed_date
        sr_location_zip_code sr_location_county sr_location_council_district""".split(),
        "sr_created_date between '2019-01-01' and '2023-12-31' and sr_status_desc in ('Closed','Resolved')")
    t = t[t["sr_closed_date"].notna()]
    return t.assign(outcome=flag(days(t["sr_closed_date"], t["sr_created_date"]) > 14))


def austin_code():
    t = socrata("austin_code", "data.austintexas.gov", "6wtj-zbtb", """priority status zip_code opened_date closed_date
        department case_type date_updated violationcasenumber repeatoffenderrelated shorttermrentalrelated""".split(),
        "status='Closed'", limit=90_000)
    return t.assign(outcome=flag(t["violationcasenumber"].notna()))


def montgomery_housing():
    t = socrata("montgomery_housing", "data.montgomerycountymd.gov", "k9nj-z35d", """date_filed date_assigned date_closed
        disposition city zip_code service_request_created_date service_request_closed_time service_request_status
        inspection_date corrected location_description action code_reference condition item""".split(),
        "inspection_date is not null and date_filed between '2016-01-01' and '2024-12-31'", limit=80_000)
    late = days(t["corrected"], t["inspection_date"])
    return t.assign(outcome=flag(~(late <= 30)))


def cincinnati_lots():
    t = socrata("cincinnati_lots", "data.cincinnati-oh.gov", "pk9w-99n6", """sr_status sr_sub_type_desc sr_recd_date
        enf_status enf_recd_date enf_sub_type_desc enf_insp_area clean_sub_type_desc clean_status clean_recd_date
        clean_assigned_date clean_cleaned_date clean_contrctr_costrecd_date clean_owner_invoiced_date
        clean_cleaning_costs clean_total_payment clean_balance crew_type_01_desc police_district neighborhood""".split(),
        "clean_owner_invoiced_date is not null")
    return t.assign(outcome=flag(pd.to_numeric(t["clean_total_payment"], errors="coerce").fillna(0) > 0))


def seattle_police_complaints():
    t = socrata("seattle_police_complaints", "cos-data.seattle.gov", "hyay-5x7b", """occurred_date received_date
        incident_precinct source incident_type allegation disposition discipline complainant_age_complaint case_status
        finding investigation_begin_date investigation_end_date""".split(),
        "finding like 'Sustained%' or finding like 'Not Sustained%'")
    return t.assign(outcome=flag(t["finding"].str.startswith("Sustained")))


def insurance_complaints():
    t = socrata("insurance_complaints", "data.ct.gov", "t64r-mt64", """opened closed coverage subcoverage reason subreason
        disposition conclusion recovery status""".split(), "status='Closed'", limit=100_000)
    return t.assign(outcome=flag(pd.to_numeric(t["recovery"], errors="coerce").fillna(0) > 0))


def school_funding():
    t = socrata("school_funding", "datahub.usac.org", "qdmp-ygft", """funding_year state is_certified_in_window
        form_471_frn_status_name form_471_service_type_name contract_type_name bid_count
        is_based_on_state_master_contract is_multiple_award was_fcc_form_470_posted award_date
        has_voluntary_extension remaining_extension_count pricing_confidentiality contract_expiration_date
        total_monthly_recurring_cost total_one_time_costs total_pre_discount_costs dis_pct funding_commitment_request
        organization_entity_type_name service_start_date actual_start_date f486_case_status invoicing_ready
        last_date_to_invoice wave_sequence_number fcdl_letter_date user_generated_fcdl_date
        appeal_wave_number revised_fcdl_date invoicing_mode total_authorized_disbursement""".split(),
        "form_version='Current' and form_471_frn_status_name in ('Funded','Denied','Cancelled') "
        "and funding_year between '2019' and '2024'", limit=60_000)
    return t.assign(outcome=flag(t["form_471_frn_status_name"] == "Funded"))


def storage_incentives():
    t = socrata("storage_incentives", "data.ct.gov", "uy2c-bbdw", """stage project_status county usda_rurality
        eligible_system_owner edc sector customer_type priority_customer_indicator grid_edge small_business low_income
        on_site_fossil_fuel pre_existing_storage_system total_system_power_kw total_system_energy_capacity
        annual_peak_demand_kw installed_location system_pairing_original system_pairing paired_pv_system_size
        up_front_incentive total_battery_cost total_contract_price gross_cost incentive_step created_date
        application_date approval_date energize_date completed_date total_capital_deployed
        totaltaxrevenuegenerated total_jobs""".split())
    t = t[t["application_date"].fillna("9") < "2025-07"]
    return t.assign(outcome=flag(t["project_status"] == "Completed"))


# ---------------------------------------------------------------- development

def garment_teams():
    t = uci_csv("garment_teams", 597)
    return t.assign(outcome=flag(t["actual_productivity"] >= t["targeted_productivity"]))


def animal_shelter():
    host = "data.austintexas.gov"
    a = socrata("animal_shelter", host, "wter-evkm", """animal_id datetime intake_type intake_condition animal_type
        sex_upon_intake age_upon_intake breed color""".split(),
        "datetime between '2017-01-01' and '2018-12-31'", name="intakes.csv")
    b = socrata("animal_shelter", host, "9t4d-g238", """animal_id datetime outcome_type outcome_subtype sex_upon_outcome
        age_upon_outcome""".split(), limit=200_000, name="outcomes.csv")
    a["intake_at"] = pd.to_datetime(a.pop("datetime"), errors="coerce")
    b["outcome_at"] = pd.to_datetime(b.pop("datetime"), errors="coerce", utc=True, format="mixed").dt.tz_localize(None)
    a, b = a.dropna(subset=["intake_at"]).sort_values("intake_at"), b.dropna(subset=["outcome_at"]).sort_values("outcome_at")
    a["intake_at"], b["outcome_at"] = a["intake_at"].astype("datetime64[ns]"), b["outcome_at"].astype("datetime64[ns]")
    t = pd.merge_asof(a, b, left_on="intake_at", right_on="outcome_at", by="animal_id", direction="forward")
    t = t[t["outcome_type"].notna()].drop(columns="animal_id")
    t["days_in_shelter"] = days(t["outcome_at"], t["intake_at"]).round(2)
    return t.assign(outcome=flag(t["outcome_type"] == "Adoption"))


def online_shoppers():
    t = uci_csv("online_shoppers", 468)
    return t.assign(outcome=flag(t["Revenue"].astype(str).str.lower() == "true"))


def uk_collisions():
    t = kaggle("uk_collisions")
    severity = next(c for c in t.columns if "severity" in c)
    return t.assign(outcome=flag(t[severity].isin(["1", "2"])))


def rail_crossings():
    t = socrata("rail_crossings", "data.transportation.gov", "7wn6-i5b9", """date time statename publicprivate highwayuser
        estimatedvehiclespeed vehicledirection highwayuserposition equipmentinvolved equipmentstruck hazmatinvolvement
        hazmatreleasedby temperature visibility weathercondition equipmenttype tracktype trackclass
        numberoflocomotiveunits numberofcars trainspeed crossingwarningexpanded1 crossingwarning roadwaycondition
        crossingilluminated userage highwayuseraction viewobstruction drivercondition driverinvehicle
        crossinguserskilled crossingusersinjured vehicledamagecost numbervehicleoccupants employeesinjured
        numberpeopleontrain form54filed passengersinjured videotaken videoused totalkilledform57
        totalinjuredform57""".split(), "date between '2012-01-01' and '2024-12-31'")
    hurt = sum(pd.to_numeric(t[c], errors="coerce").fillna(0) for c in ("totalkilledform57", "totalinjuredform57"))
    return t.assign(outcome=flag(hurt > 0))


# ---------------------------------------------------------------- locked test A

def diabetes_stays():
    t = uci_csv("diabetes_stays", 296)
    drugs = ["metformin", "insulin", "glipizide", "glyburide", "change", "diabetesMed", "readmitted"]
    keep = [c for c in t.columns if c in drugs or c in """age admission_type_id discharge_disposition_id
        admission_source_id time_in_hospital payer_code medical_specialty num_lab_procedures num_procedures
        num_medications number_outpatient number_emergency number_inpatient diag_1 diag_2 diag_3 number_diagnoses
        max_glu_serum A1Cresult""".split()]
    return t[keep].assign(outcome=flag(t["readmitted"] == "<30"))


def it_incidents():
    z = uci_zip("it_incidents", 498, "incident+management+process+enriched+event+log")
    e = pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(".csv"))), dtype=str, na_values="?")
    for c in ("opened_at", "resolved_at", "closed_at"):
        e[c] = pd.to_datetime(e[c], format="%d/%m/%Y %H:%M", errors="coerce")
    for c in ("reassignment_count", "reopen_count", "sys_mod_count"):
        e[c] = pd.to_numeric(e[c])
    g = e.sort_values(["number", "sys_mod_count"], kind="stable").groupby("number")
    first, last = g.first(), g.last()
    t = first[["opened_at", "contact_type", "location", "category", "subcategory", "u_symptom", "impact", "urgency",
               "priority", "assignment_group"]].copy()
    for c in ("reassignment_count", "reopen_count", "sys_mod_count"):
        t[f"final_{c}"] = g[c].max()
    for c in ("knowledge", "u_priority_confirmation", "notify", "problem_id", "rfc", "vendor", "caused_by", "made_sla",
              "closed_code", "resolved_at", "closed_at"):
        t[c] = last[c]
    t = t[t["resolved_at"].notna()].reset_index(drop=True)
    return t.assign(outcome=flag(days(t["resolved_at"], t["opened_at"]) > 7))


def heart_attack():
    t = uci_csv("heart_attack", 579)
    keep = """AGE SEX INF_ANAM STENOK_AN FK_STENOK IBS_POST GB DLIT_AG ZSN_A endocr_01 endocr_02 zab_leg_01 zab_leg_02
        S_AD_KBRIG D_AD_KBRIG S_AD_ORIT D_AD_ORIT O_L_POST K_SH_POST MP_TP_POST GT_POST FIB_G_POST ant_im inf_im
        K_BLOOD NA_BLOOD ALT_BLOOD AST_BLOOD L_BLOOD ROE TIME_B_S R_AB_1_n R_AB_2_n R_AB_3_n NA_KB NOT_NA_KB LID_KB
        NITR_S NA_R_1_n NA_R_2_n NA_R_3_n NOT_NA_1_n NOT_NA_2_n NOT_NA_3_n FIBR_PREDS OTEK_LANC RAZRIV ZSN REC_IM
        P_IM_STEN LET_IS""".split()
    lower = {c.lower(): c for c in t.columns}
    t = t[[lower[k.lower()] for k in keep if k.lower() in lower]]
    return t.assign(outcome=flag(pd.to_numeric(t["LET_IS"], errors="coerce").fillna(0) != 0))


def heart_disease():
    t = uci_csv("heart_disease", 45)
    return t.assign(outcome=flag(t["num"] > 0))


def purchase_orders():
    t = kaggle("purchase_orders")
    return t.assign(outcome=flag(t["payment_block_removed_at"].notna()))


def air_freight():
    z = uci_zip("air_freight", 382, "cargo+2000+freight+tracking+and+tracing")
    t = pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(".csv"))), na_values="?")
    total = {}
    for kind in ("p", "e"):
        legs = {leg: t[[c for c in t.columns if re.fullmatch(rf"{leg}_(rcs|dlv|dep_\d|rcf_\d)_{kind}", c)]].sum(axis=1)
                for leg in ("i1", "i2", "i3", "o")}
        total[kind] = pd.concat([legs["i1"], legs["i2"], legs["i3"]], axis=1).max(axis=1) + legs["o"]
    keep = ["legs"] + [c for c in t.columns if re.fullmatch(r"(i1|o)_((rcs|dlv|dep_1|rcf_1)_[pe]|hops)", c)]
    return t[[c for c in keep if c in t.columns]].assign(outcome=flag(total["e"] > total["p"]))


def world_bank():
    rows = []
    for skip in range(0, 20_000, 1000):
        url = ("https://datacatalogapi.worldbank.org/dexapps/fone/api/apiservice?datasetId=DS00053"
               f"&resourceId=RS00049&type=json&top=1000&skip={skip}")
        page = json.loads(download("world_bank", url, f"{skip:05d}.json").read_text("utf-8")).get("data") or []
        rows += page
        if len(page) < 1000:
            break
    t = pd.DataFrame(rows).drop(columns=["project_id", "project_name", "as_of_date"], errors="ignore")
    good = {"Highly Satisfactory", "Satisfactory", "Moderately Satisfactory"}
    bad = {"Highly Unsatisfactory", "Unsatisfactory", "Moderately Unsatisfactory"}
    t = t[t["outcome"].isin(good | bad)].rename(columns={"outcome": "outcome_rating"})
    return t.assign(outcome=flag(t["outcome_rating"].isin(good)))


def drug_recalls():
    t = kaggle("drug_recalls")
    return t.assign(outcome=flag(t["classification"] == "Class I"))


def device_clearances():
    t = kaggle("device_clearances")
    t.loc[t["device_name"].str.contains(r"\d+\s+\w+\s+(?:Street|Road|Ave|Drive|Lane|Dr|Rd|St)\b", na=False), "device_name"] = None
    return t.assign(outcome=flag(days(t["decision_date"], t["date_received"]) > 90))


def mine_accidents():
    t = kaggle("mine_accidents")
    return t.assign(outcome=flag(pd.to_numeric(t["DAYS_LOST"], errors="coerce").fillna(0) > 0))


def storm_events():
    t = kaggle("storm_events")
    amount = t["DAMAGE_PROPERTY"].str.extract(r"([\d.]+)")[0].astype(float).fillna(0)
    return t.assign(outcome=flag(amount > 0))


# ---------------------------------------------------------------- locked test B (real leaks, nothing planted)

def bank_marketing():
    outer = uci_zip("bank_marketing", 222, "bank+marketing")
    inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
    t = pd.read_csv(inner.open("bank-additional/bank-additional-full.csv"), sep=";")
    return t.rename(columns={"y": "outcome"}).assign(outcome=lambda x: flag(x["outcome"] == "yes"))


def machine_failure():
    t = uci_csv("machine_failure", 601)
    target = next(c for c in t.columns if c.lower() == "machine failure")
    return t.rename(columns={target: "outcome"})


def hotel_bookings():
    url = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-02-11/hotels.csv"
    return pd.read_csv(download("hotel_bookings", url, "hotels.csv")).rename(columns={"is_canceled": "outcome"})


def cirrhosis():
    t = uci_csv("cirrhosis", 878)
    return t.assign(outcome=flag(t.pop("Status") == "D"))


def breast_cancer_recurrence():
    t = uci_csv("breast_cancer_recurrence", 16)
    return t.assign(outcome=flag(t.pop("Outcome") == "R"))


def flight_delays():
    url = ("https://transtats.bts.gov/PREZIP/"
           "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2023_1.zip")
    z = zipfile.ZipFile(download("flight_delays", url, "flights.zip"))
    keep = """Month DayofMonth DayOfWeek Reporting_Airline Origin OriginState Dest DestState CRSDepTime DepTime DepDelay
        DepDel15 DepTimeBlk TaxiOut WheelsOff WheelsOn TaxiIn CRSArrTime ArrTime ArrDelay ArrDelayMinutes
        ArrivalDelayGroups ArrTimeBlk ArrDel15 CRSElapsedTime ActualElapsedTime AirTime Distance DistanceGroup
        CarrierDelay WeatherDelay NASDelay SecurityDelay LateAircraftDelay""".split()
    t = pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(".csv"))), usecols=keep, low_memory=False)
    t = t[t["ArrDel15"].notna()]
    return t.assign(outcome=flag(t.pop("ArrDel15") == 1))


def clinical_trials():
    fields = """OverallStatus WhyStopped HasResults StudyFirstSubmitDate StudyFirstPostDate StartDate StartDateType
        PrimaryCompletionDate PrimaryCompletionDateType CompletionDate CompletionDateType EnrollmentCount EnrollmentType
        Phase LeadSponsorClass DesignAllocation DesignPrimaryPurpose DesignMasking InterventionType Sex MinimumAge
        MaximumAge HealthyVolunteers OversightHasDMC LastUpdatePostDate ResultsFirstPostDate StatusVerifiedDate""".split()
    rows, token = [], ""
    for page in range(40):
        query = {"filter.advanced": "AREA[StudyFirstPostDate]RANGE[2015-01-01,2015-12-31] AND AREA[StudyType]INTERVENTIONAL",
                 "filter.overallStatus": "COMPLETED,TERMINATED,WITHDRAWN,SUSPENDED", "pageSize": 1000,
                 "fields": "|".join(fields)}
        if token:
            query["pageToken"] = token
        url = "https://clinicaltrials.gov/api/v2/studies?" + urllib.parse.urlencode(query)
        body = json.loads(download("clinical_trials", url, f"{page:02d}.json").read_text("utf-8"))
        for s in body["studies"]:
            p = s["protocolSection"]
            status, design = p.get("statusModule", {}), p.get("designModule", {})
            info, who = design.get("designInfo", {}), p.get("eligibilityModule", {})
            struct = lambda k: status.get(k) or {}
            rows.append({
                "overall_status": status.get("overallStatus"), "why_stopped": status.get("whyStopped"),
                "has_results": s.get("hasResults"), "first_submitted": status.get("studyFirstSubmitDate"),
                "first_posted": struct("studyFirstPostDateStruct").get("date"),
                "start_date": struct("startDateStruct").get("date"),
                "primary_completion_date": struct("primaryCompletionDateStruct").get("date"),
                "completion_date": struct("completionDateStruct").get("date"),
                "completion_date_type": struct("completionDateStruct").get("type"),
                "enrollment_count": (design.get("enrollmentInfo") or {}).get("count"),
                "enrollment_type": (design.get("enrollmentInfo") or {}).get("type"),
                "phases": "|".join(design.get("phases") or []),
                "sponsor_class": p.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("class"),
                "allocation": info.get("allocation"), "primary_purpose": info.get("primaryPurpose"),
                "masking": (info.get("maskingInfo") or {}).get("masking"),
                "intervention_types": "|".join(sorted({i["type"] for i in p.get("armsInterventionsModule", {}).get("interventions", [])
                                                       if "type" in i})),
                "sex": who.get("sex"), "minimum_age": who.get("minimumAge"), "maximum_age": who.get("maximumAge"),
                "healthy_volunteers": who.get("healthyVolunteers"),
                "has_data_monitoring_committee": p.get("oversightModule", {}).get("oversightHasDmc"),
                "last_update_posted": struct("lastUpdatePostDateStruct").get("date"),
                "results_first_posted": struct("resultsFirstPostDateStruct").get("date"),
                "status_verified": status.get("statusVerifiedDate")})
        token = body.get("nextPageToken")
        if not token:
            break
    t = pd.DataFrame(rows)
    return t.assign(outcome=flag(t.pop("overall_status") != "COMPLETED"))


def sba_loans():
    t = kaggle("sba_loans")
    charged_off = t.pop("LoanStatus").str.strip().str.upper().str.startswith("CHG")
    return t.assign(outcome=flag(charged_off))


def kepler_candidates():
    columns = """koi_disposition kepler_name koi_vet_stat koi_vet_date koi_pdisposition koi_score koi_fpflag_nt
        koi_fpflag_ss koi_fpflag_co koi_fpflag_ec koi_disp_prov koi_comment koi_period koi_time0bk koi_impact
        koi_duration koi_depth koi_prad koi_teq koi_insol koi_model_snr koi_tce_plnt_num koi_tce_delivname koi_count
        koi_num_transits koi_steff koi_slogg koi_srad koi_kepmag koi_gmag koi_rmag koi_imag koi_zmag""".split()
    url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?" + urllib.parse.urlencode(
        {"query": f"select {','.join(columns)} from cumulative", "format": "csv"})
    t = pd.read_csv(download("kepler_candidates", url, "koi.csv"))
    t = t[t["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])]
    return t.assign(outcome=flag(t.pop("koi_disposition") == "FALSE POSITIVE"))


def iranian_churn():
    t = uci_csv("iranian_churn", 563)
    return t.rename(columns={"Churn": "outcome"})


def card_default():
    t = uci_csv("card_default", 350)
    return t.rename(columns={next(c for c in t.columns if c.strip().lower() in ("y", "default payment next month")): "outcome"})


def polish_bankruptcy():
    z = uci_zip("polish_bankruptcy", 365, "polish+companies+bankruptcy+data")
    name = next(n for n in z.namelist() if n.lower().endswith("1year.arff"))
    text = z.read(name).decode("utf-8", "replace")
    head, body = re.split(r"(?i)@data\s*", text, maxsplit=1)
    columns = re.findall(r"(?im)^@attribute\s+'?([\w .-]+?)'?\s", head)
    t = pd.read_csv(io.StringIO(body), header=None, names=columns, na_values="?")
    return t.rename(columns={columns[-1]: "outcome"}).assign(outcome=lambda x: x["outcome"].astype(int))


def thoracic_surgery():
    t = uci_csv("thoracic_surgery", 277)
    return t.assign(outcome=flag(t.pop("Risk1Yr").astype(str).str.upper().str.startswith("T")))


def kaggle(name):
    manifest = json.loads((RAW / "kaggle" / "manifest.json").read_text("utf-8"))[name]
    path = RAW / "kaggle" / f"{name}.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError(f"{name}: checksum differs from the Kaggle manifest")
    urls, shas = manifest["source_url"], manifest["source_sha256"]
    many = isinstance(urls, list)
    sources[name] = [{"url": u, "sha256": s} for u, s in zip(urls, shas)] if many else [
        {"url": urls, "bytes": manifest["source_bytes"], "sha256": shas}]
    return pd.read_csv(path, dtype=str)


SPLITS = {
    "train": [student_dropout, open_university, student_performance, sf_permits, norfolk_permits, seattle_events,
              sf_inspections, sf_medical_calls, nola_calls, austin_311, austin_code, montgomery_housing,
              cincinnati_lots, seattle_police_complaints, insurance_complaints, school_funding, storage_incentives],
    "dev": [garment_teams, animal_shelter, online_shoppers, uk_collisions, rail_crossings],
    "test_a": [diabetes_stays, it_incidents, heart_attack, heart_disease, purchase_orders, air_freight, world_bank,
               drug_recalls, device_clearances, mine_accidents, storm_events],
    "test_b": [bank_marketing, machine_failure, hotel_bookings, cirrhosis, breast_cancer_recurrence, flight_delays,
               clinical_trials, sba_loans, kepler_candidates, iranian_churn, card_default, polish_bankruptcy,
               thoracic_surgery],
}


def build(split, builder):
    name = builder.__name__
    table = builder().reset_index(drop=True)
    private = [c for c in table.columns if PRIVATE.search(c) and (name, c) not in NOT_PRIVATE]
    if private:
        raise ValueError(f"{name}: private-looking columns {private}")
    if not set(table["outcome"].unique()) <= {0, 1} or table["outcome"].nunique() != 2:
        raise ValueError(f"{name}: the outcome does not have two classes")
    if split != "test_b":  # empty and constant columns say nothing, so base tables drop them
        table = table[[c for c in table.columns if table[c].nunique(dropna=False) > 1]]
    available = len(table)
    if available > ROWS:
        table = table.sample(ROWS, random_state=SEED).sort_index()
    table = table[[c for c in table.columns if c != "outcome"] + ["outcome"]]
    path = REDUCED / split / f"{name}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = table.to_csv(index=False, lineterminator="\n").encode("utf-8")
    path.write_bytes(gzip.compress(data, mtime=0))
    return name, {"split": split, "rows": len(table), "rows_available": available,
                  "columns": [c for c in table.columns if c != "outcome"],
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "sources": sources[name]}


def attempt(job):
    split, builder = job
    try:
        return build(split, builder)
    except Exception as error:
        return builder.__name__, {"error": f"{type(error).__name__}: {error}"}


if __name__ == "__main__":
    wanted = set(sys.argv[1:])
    jobs = [(s, b) for s, builders in SPLITS.items() for b in builders if not wanted or b.__name__ in wanted]
    record_path = Path("results/tables.json")
    record = json.loads(record_path.read_text("utf-8")) if record_path.exists() else {}
    with ThreadPoolExecutor(6) as pool:
        for name, info in pool.map(attempt, jobs):
            if "error" in info:
                print("FAILED", name, info["error"])
                continue
            record[name] = info
            print(f"{info['split']:7}{name:28}{info['rows']:>7} of {info['rows_available']:<7} rows {len(info['columns']):>3} columns")
    record_path.write_text(json.dumps(dict(sorted(record.items())), indent=1) + "\n", encoding="utf-8", newline="\n")
