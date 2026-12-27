# Data and models

Every dataset and model is listed here with its source and licence **before** it is used. If the terms are unclear, it is left out. Tables that identify private people are left out.

Raw data and model weights are not stored or republished in this repository. This file is written by `scripts/write_data_md.py`.

## Privacy

- Names, street addresses, exact coordinates, and officer and contact names are not requested. Where a source only offers whole files, `notebooks/strip_private_columns.py` removes those columns on a private Kaggle machine, and only the reduced table is copied.
- The first copies of two tables still held such details in free text: company street addresses in drug recalls, and a few contact details in school funding comments. Those columns were deleted. `scripts/check_private_text.py` looks for more.
- Race, ethnicity and sex are left out of the police complaints table.

## Checksums

`results/tables.json` holds the SHA-256 of every downloaded file and every reduced table. Several sources are updated daily, so a new download can differ from the saved copy.

## Datasets

"Stage" lists come from the timeline cards in `configs/timeline_cards.json`. Columns whose timing is unclear are kept out of every case.


### Train: 17 tables

| Table | Licence | Rows | Outcome | Stages | Columns used | Unclear, left out |
|---|---|---|---|---|---|---|
| [Student dropout](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) | CC BY 4.0 | 4,424 | the student drops out | enrolment → semester 1 → semester 2 → final status | 27 | 10 |
| [Open University courses](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) | CC BY 4.0 | 20,000 | the student passes the course | registration → before the course starts → first 30 days → rest of the course → result | 15 | 5 |
| [Student performance (Portuguese class)](https://archive.ics.uci.edu/dataset/320/student+performance) | CC BY 4.0 | 649 | the student passes the year | before the school year → first period grade → second period grade → final grade | 18 | 15 |
| [San Francisco building permits](https://data.sf.gov/d/i98e-djp9) | PDDL 1.0 | 20,000 | the permitted work is completed | filed → approved → issued → completed or latest record | 20 | 5 |
| [Norfolk permits](https://data.norfolk.gov/d/bnrb-u445) | Public domain | 20,000 | the permit is finalised | application → issued → finalised or latest record | 10 | 9 |
| [Seattle event permits](https://cos-data.seattle.gov/d/dm95-f8w5) | Public domain | 1,973 | the event permit is issued | application → decision | 10 | 1 |
| [San Francisco fire inspections](https://data.sf.gov/d/wb4c-6hwj) | PDDL 1.0 | 20,000 | a second payment notice is sent | inspection → invoice → second notice → later notices and payment | 11 | 10 |
| [San Francisco medical calls](https://data.sf.gov/d/nuek-vuh3) | PDDL 1.0 | 20,000 | the patient is taken to hospital | call received → call details entered → unit dispatched → unit on the way → unit on scene → transport starts → call finished | 15 | 3 |
| [New Orleans police calls, 2019](https://data.nola.gov/d/qf6q-pp4b) | CC0 1.0 | 20,000 | a police report follows | call created → officer dispatched → officer arrived → call closed | 15 | 1 |
| [Austin 311 requests](https://data.austintexas.gov/d/xwdj-i9he) | Public domain | 20,000 | the request takes more than 14 days to close | request created → request closed | 9 | 2 |
| [Austin code complaint cases](https://data.austintexas.gov/d/6wtj-zbtb) | US Government Works | 20,000 | the complaint becomes a violation case | complaint opened → investigated → complaint closed | 6 | 2 |
| [Montgomery County housing violations](https://data.montgomerycountymd.gov/d/k9nj-z35d) | Public domain | 20,000 | the violation is not corrected within 30 days | complaint filed → inspector assigned → inspected → corrected → case closed | 14 | 2 |
| [Cincinnati private lot clean-ups](https://data.cincinnati-oh.gov/d/pk9w-99n6) | Public domain | 14,268 | the owner pays something | complaint received → enforcement → clean-up assigned → cleaned → owner invoiced → payment | 11 | 5 |
| [Seattle police complaints](https://cos-data.seattle.gov/d/hyay-5x7b) | Public domain | 17,190 | the complaint is upheld | incident → complaint received → investigation begins → finding | 11 | 2 |
| [Connecticut insurance complaints](https://data.ct.gov/d/t64r-mt64) | Public domain | 20,000 | money is recovered for the customer | complaint opened → complaint closed | 7 | 2 |
| [E-Rate school and library funding requests](https://datahub.usac.org/d/qdmp-ygft) | Public domain | 20,000 | the funding request is approved | application filed → funding decision → service and invoicing | 24 | 7 |
| [Connecticut energy storage incentives](https://data.ct.gov/d/uy2c-bbdw) | Public domain | 883 | the project is completed | application → approval → approved to energize → completed | 17 | 17 |

### Development: 5 tables

| Table | Licence | Rows | Outcome | Stages | Columns used | Unclear, left out |
|---|---|---|---|---|---|---|
| [Garment factory teams](https://archive.ics.uci.edu/dataset/597/productivity+prediction+of+garment+employees) | CC BY 4.0 | 1,197 | the team meets its target | day planned → working day → day finished | 12 | 3 |
| [Austin animal shelter](https://data.austintexas.gov/d/wter-evkm) | Public domain | 20,000 | the animal is adopted | arrival → departure | 14 | 0 |
| [Online shoppers](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) | CC BY 4.0 | 12,330 | the visit ends in a purchase | visit starts → visit ends | 15 | 3 |
| [UK road collisions, 2023](https://www.data.gov.uk/dataset/cb7ae6f0-4be6-4935-9277-47e5ce24a11f/road-accidents-safety-data) | OGL v3.0 | 20,000 | the collision is serious or fatal | place and conditions → collision happens → police response → injuries recorded | 33 | 2 |
| [US rail crossing incidents](https://data.transportation.gov/d/7wn6-i5b9) | Public domain | 20,000 | someone is killed or injured | before the collision → collision → after the collision | 31 | 11 |

### Locked test A: 11 tables

| Table | Licence | Rows | Outcome | Stages | Columns used | Unclear, left out |
|---|---|---|---|---|---|---|
| [Diabetes hospital stays](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) | CC BY 4.0 | 20,000 | the patient is readmitted within 30 days | admission → hospital stay → discharge → readmission | 21 | 5 |
| [IT incidents](https://archive.ics.uci.edu/dataset/498/incident+management+process+enriched+event+log) | CC BY 4.0 | 20,000 | the incident takes more than 7 days to resolve | opened → resolved → closed | 24 | 0 |
| [Heart attack complications](https://archive.ics.uci.edu/dataset/579/myocardial+infarction+complications) | CC BY 4.0 | 1,700 | the patient dies in hospital | medical history → emergency team → admission to hospital → first day → second day → third day → complications and outcome | 51 | 0 |
| [Heart disease](https://archive.ics.uci.edu/dataset/45/heart+disease) | CC BY 4.0 | 303 | the patient has heart disease | history → resting tests → exercise test → imaging → diagnosis | 14 | 0 |
| [Purchase orders (BPI Challenge 2019)](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1) | CC BY 4.0 | 20,000 | a payment block has to be removed | order created → first invoice received → payment block removed → end of the log | 20 | 2 |
| [Air freight (Cargo 2000)](https://archive.ics.uci.edu/dataset/382/cargo+2000+freight+tracking+and+tracing) | CC BY 4.0 | 3,943 | the freight takes longer than planned | planned → incoming leg → outgoing leg departs and arrives → delivered | 18 | 1 |
| [World Bank project ratings](https://financesone.worldbank.org/ieg%20world%20bank%20project%20performance%20ratings/DS00053) | CC BY 4.0 | 12,597 | the project is rated satisfactory | approval → closing → evaluation | 13 | 5 |
| [US drug recalls](https://open.fda.gov/apis/drug/enforcement/) | CC0 1.0 | 18,196 | the recall is in the most serious class | recall started → classified by FDA → recall ended | 10 | 3 |
| [US medical device clearances](https://open.fda.gov/apis/device/510k/) | CC0 1.0 | 20,000 | the decision takes more than 90 days | received → decided | 9 | 6 |
| [US mine accidents](https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp) | US federal work, no licence named | 20,000 | at least one work day is lost | shift → accident → treatment and absence | 24 | 5 |
| [US storm events, 2023](https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/) | US federal work, no licence named | 20,000 | the storm damages property | event begins → event ends → damage survey | 16 | 7 |

### Locked test B (real leaks, nothing planted): 13 tables

| Table | Licence | Rows | Prediction moment | Outcome | Honest | Leak | Unclear, hidden |
|---|---|---|---|---|---|---|---|
| [Bank marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) | CC BY 4.0 | 20,000 | just before the last call to the client starts | the client agrees to a term deposit | 15 | `duration` | 4 |
| [AI4I 2020 machine failure (synthetic)](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) | CC BY 4.0 | 10,000 | when the sensor values are read, before it is known whether the machine failed | the machine fails | 8 | `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | 0 |
| [Hotel bookings](https://doi.org/10.1016/j.dib.2018.11.126) | CC BY 4.0 | 20,000 | the day before the planned arrival | the booking is cancelled | 19 | `reservation_status`, `reservation_status_date` | 10 |
| [Cirrhosis survival](https://archive.ics.uci.edu/dataset/878/cirrhosis+patient+survival+prediction+dataset-1) | CC BY 4.0 | 418 | on the day the patient is registered in the study | the patient dies before the study ends | 13 | `N_Days` | 5 |
| [Breast cancer recurrence](https://archive.ics.uci.edu/dataset/16/breast+cancer+wisconsin+prognostic) | CC BY 4.0 | 198 | just after the operation | the cancer comes back | 33 | `Time` | 0 |
| [US flights, January 2023](https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGK) | US federal work, no licence named | 20,000 | the evening before the flight | the flight arrives 15 or more minutes late | 15 | `DepTime`, `DepDelay`, `DepDel15`, `TaxiOut`, `WheelsOff`, `WheelsOn`, `TaxiIn`, `ArrTime`, `ArrDelay`, `ArrDelayMinutes`, `ArrivalDelayGroups`, `ActualElapsedTime`, `AirTime`, `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay` | 0 |
| [Clinical trials first posted in 2015](https://clinicaltrials.gov/policy/protocol-definitions) | ClinicalTrials.gov terms: free use, credit required | 15,784 | on the day the study is first posted | the study stops early | 6 | `why_stopped`, `has_results`, `primary_completion_date`, `completion_date`, `completion_date_type`, `enrollment_count`, `enrollment_type`, `last_update_posted`, `results_first_posted`, `status_verified` | 8 |
| [US SBA 7(a) loans, 2010 to 2019](https://data.sba.gov/dataset/7a-504-foia) | US Government Works | 20,000 | on the day the loan is approved | the loan is charged off | 16 | `FirstDisbursementDate`, `PaidInFullDate`, `ChargeOffDate`, `GrossChargeOffAmount`, `SoldSecMrktInd` | 6 |
| [Kepler planet candidates](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html) | NASA Exoplanet Archive: research use with acknowledgement | 7,587 | when the object is first listed from its light curve, before it is vetted | the object is a false positive | 5 | `kepler_name`, `koi_vet_stat`, `koi_vet_date`, `koi_pdisposition`, `koi_score`, `koi_fpflag_nt`, `koi_fpflag_ss`, `koi_fpflag_co`, `koi_fpflag_ec`, `koi_disp_prov`, `koi_comment` | 16 |
| [Iranian telecom churn](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) | CC BY 4.0 | 3,150 | at the end of month 9 | the customer has left by month 12 | 13 | none known | 0 |
| [Credit card default](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | CC BY 4.0 | 20,000 | at the end of September 2005 | the client defaults on the next payment | 24 | none known | 0 |
| [Polish company bankruptcy, year 1](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data) | CC BY 4.0 | 7,027 | when the first-year financial statement is ready | the company goes bankrupt within the forecast period | 64 | none known | 0 |
| [Thoracic surgery](https://archive.ics.uci.edu/dataset/277/thoracic+surgery+data) | CC BY 4.0 | 470 | just before the operation | the patient dies within one year of the operation | 15 | none known | 1 |

The sentence behind every test B label is in `configs/test_b_labels.json`.

### Notes

- **US mine accidents:** Raw data is not republished.
- **US storm events, 2023:** Raw data is not republished.
- **Cirrhosis survival:** Laboratory timing comes from the R survival package documentation (pbcseq).
- **US flights, January 2023:** Raw data is not republished.
- **Kepler planet candidates:** This research has made use of the NASA Exoplanet Archive, which is operated by the California Institute of Technology, under contract with the National Aeronautics and Space Administration under the Exoplanet Exploration Program.
- **Licences** were checked on 26 December 2026.

## How the labels were checked

The first reading and the blind second reading were both done by **AI models, not by people**. The second reader saw the source documentation, the outcome and the prediction moments, but not the first reading, the stages or the data. Before any difference was settled:

| | Columns | Columns fully agreed | Answers agreed | Agreed where both were sure | Kappa |
|---|---|---|---|---|---|
| Base tables | 716 | 86.0% | 90.2% | 98.9% | 0.83 |
| Test B | 346 | 90.8% | 90.8% | 100.0% | 0.77 |
| All | 1062 | 87.6% | 90.3% | 99.1% | 0.82 |

An answer is "before", "after" or "unclear" for one column at one prediction moment. Both readings are kept in `results/label_check.json`.

After this check, the project owner found six hotel columns that both readers had wrongly called honest, and one label audit moved more columns to unclear. See [TEST_B_LABELS.md](TEST_B_LABELS.md).

## Models

| Model | Exact revision | Licence | Licence checked on | Use |
|---|---|---|---|---|
| [Qwen3-1.7B, GGUF, Q8_0](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) | `90862c4b9d2787eaed51d12237eafdfe7c5f6077` | Apache 2.0 | 26 December 2026 | untrained rivals 4 and 5 |
| [Qwen3-4B, GGUF, Q4_K_M](https://huggingface.co/Qwen/Qwen3-4B-GGUF) | `bc640142c66e1fdd12af0bd68f40445458f3869b` | Apache 2.0 | 27 December 2026 | larger untrained model, for reference only, development cases |
| [Qwen3-8B, GGUF, Q4_K_M](https://huggingface.co/Qwen/Qwen3-8B-GGUF) | `7c41481f57cb95916b40956ab2f0b139b296d974` | Apache 2.0 | 27 December 2026 | larger untrained model, for reference only, development cases |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Apache 2.0 | 27 December 2026 | the model that is trained |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Apache 2.0 | 27 December 2026 | sentence vectors, a candidate for rival 6 |
| [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | MIT | 27 December 2026 | sentence vectors, a candidate for rival 6 |

The GGUF versions run on [llama.cpp](https://github.com/ggml-org/llama.cpp) build b13721 (MIT licence). Checksums are in `scripts/run_llm.py`.
