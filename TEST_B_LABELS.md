# Test B labels

Every column of every real test table, with the prediction moment and the source text behind each label. Written by `scripts/write_data_md.py` from `configs/test_b_labels.json`.

- **Leak:** filled in after the prediction moment.
- **Honest:** known at the prediction moment.
- **Unclear:** the source does not settle it. These columns are hidden from the agent and every rival.

Both readings were done by AI models, not by people. No scan, rival or model has been run on these tables. Text in brackets is a factual note where the source gives no description.


## Bank marketing

- **Source:** https://archive.ics.uci.edu/dataset/222/bank+marketing (CC BY 4.0)
- **Predict:** the client agrees to a term deposit
- **Moment:** just before the last call to the client starts

| Label | Columns | Source text | Why |
|---|---|---|---|
| leak | `duration` | the duration is not known before a call is performed | known only when the call ends |
| unclear | `emp.var.rate` | employment variation rate - quarterly indicator (numeric) | the two readings differ and the source does not settle it |
| unclear | `cons.price.idx` | consumer price index - monthly indicator (numeric) | the two readings differ and the source does not settle it |
| unclear | `cons.conf.idx` | consumer confidence index - monthly indicator (numeric) | the two readings differ and the source does not settle it |
| unclear | `nr.employed` | number of employees - quarterly indicator (numeric) | the two readings differ and the source does not settle it |
| honest | `age` | (numeric) | bank client data |
| honest | `job` | type of job (categorical: "admin.","blue-collar","entrepreneur","housemaid","management","retired","self-employed","services","student","technician","unemployed","unknown") | bank client data |
| honest | `marital` | marital status (categorical: "divorced","married","single","unknown"; note: "divorced" means divorced or widowed) | bank client data |
| honest | `education` | (categorical: "basic.4y","basic.6y","basic.9y","high.school","illiterate","professional.course","university.degree","unknown") | bank client data |
| honest | `default` | has credit in default? (categorical: "no","yes","unknown") | bank client data |
| honest | `housing` | has housing loan? (categorical: "no","yes","unknown") | bank client data |
| honest | `loan` | has personal loan? (categorical: "no","yes","unknown") | bank client data |
| honest | `contact` | contact communication type (categorical: "cellular","telephone") | describes the call that is about to be made |
| honest | `month` | last contact month of year (categorical: "jan", "feb", "mar", ..., "nov", "dec") | describes the call that is about to be made |
| honest | `day_of_week` | last contact day of the week (categorical: "mon","tue","wed","thu","fri") | describes the call that is about to be made |
| honest | `campaign` | number of contacts performed during this campaign and for this client (numeric, includes last contact) | counts the call about to be made, which is known |
| honest | `pdays` | number of days that passed by after the client was last contacted from a previous campaign (numeric; 999 means client was not previously contacted) | about earlier campaigns |
| honest | `previous` | number of contacts performed before this campaign and for this client (numeric) | about earlier campaigns |
| honest | `poutcome` | outcome of the previous marketing campaign (categorical: "failure","nonexistent","success") | about earlier campaigns |
| honest | `euribor3m` | euribor 3 month rate - daily indicator (numeric) | published economic indicator |

## AI4I 2020 machine failure (synthetic)

- **Source:** https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset (CC BY 4.0)
- **Predict:** the machine fails
- **Moment:** when the sensor values are read, before it is known whether the machine failed

| Label | Columns | Source text | Why |
|---|---|---|---|
| leak | `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | If at least one of the above failure modes is true, the process fails and the 'machine failure' label is set to 1 | the outcome is built from this flag |
| honest | `UID` | UID: unique identifier ranging from 1 to 10000 | a row number |
| honest | `Product ID`, `Type` | product ID: consisting of a letter L, M, or H for low (50% of all products), medium (30%) and high (20%) as product quality variants and a variant-specific serial number | fixed before the process starts |
| honest | `Air temperature` | air temperature [K]: generated using a random walk process later normalized to a standard deviation of 2 K around 300 K | sensor value |
| honest | `Process temperature` | process temperature [K]: generated using a random walk process normalized to a standard deviation of 1 K, added to the air temperature plus 10 K | sensor value |
| honest | `Rotational speed` | rotational speed [rpm]: calculated from a power of 2860 W, overlaid with a normally distributed noise | sensor value |
| honest | `Torque` | torque values are normally distributed around 40 Nm | sensor value |
| honest | `Tool wear` | The quality variants H/M/L add 5/3/2 minutes of tool wear to the used tool in the process | running total before the process |

## Hotel bookings

- **Source:** https://doi.org/10.1016/j.dib.2018.11.126 (CC BY 4.0)
- **Predict:** the booking is cancelled
- **Moment:** the day before the planned arrival

| Label | Columns | Source text | Why |
|---|---|---|---|
| leak | `reservation_status` | Reservation last status, assuming one of three categories | it is the final status itself |
| leak | `reservation_status_date` | Date at which the last status was set | set at check-out, no-show or cancellation |
| unclear | `stays_in_weekend_nights` | Number of weekend nights (Saturday or Sunday) the guest stayed or booked to stay at the hotel | "stayed or booked" mixes two times |
| unclear | `stays_in_week_nights` | Number of week nights (Monday to Friday) the guest stayed or booked to stay at the hotel | "stayed or booked" mixes two times |
| unclear | `booking_changes` | Number of changes/amendments made to the booking from the moment the booking was entered on the PMS until the moment of check-in or cancellation | the count runs up to check-in, past the day before arrival |
| unclear | `adr` | Calculated by dividing the sum of all lodging transactions by the total number of staying nights | charges can be added during the stay |
| honest | `hotel`, `arrival_date_year`, `arrival_date_month`, `arrival_date_week_number`, `arrival_date_day_of_month`, `adults`, `children`, `babies`, `meal`, `country`, `market_segment`, `distribution_channel`, `reserved_room_type`, `assigned_room_type`, `agent`, `company`, `customer_type`, `required_car_parking_spaces`, `total_of_special_requests` | the variables' values were extracted from the bookings change log, with a timestamp relative to the day prior to arrival date | value as of the day before arrival |
| honest | `lead_time` | Number of days that elapsed between the entering date of the booking into the PMS and the arrival date | fixed at booking |
| honest | `is_repeated_guest` | if the customer profile creation date was prior to the creation date for the booking on the PMS database it was assumed the booking was from a repeated guest | history |
| honest | `previous_cancellations` | Number of previous bookings that were cancelled by the customer prior to the current booking | history |
| honest | `previous_bookings_not_canceled` | Number of previous bookings not cancelled by the customer prior to the current booking | history |
| honest | `deposit_type` | Value calculated based on the payments identified for the booking in the transaction (TR) table before the booking's arrival or cancellation date | payments made before arrival |
| honest | `days_in_waiting_list` | Number of days the booking was in the waiting list before it was confirmed to the customer | ends at confirmation |

## Cirrhosis survival

- **Source:** https://archive.ics.uci.edu/dataset/878/cirrhosis+patient+survival+prediction+dataset-1 (CC BY 4.0)
- **Predict:** the patient dies before the study ends
- **Moment:** on the day the patient is registered in the study

| Label | Columns | Source text | Why |
|---|---|---|---|
| leak | `N_Days` | number of days between registration and the earlier of death, transplantation, or study analysis time in July 1986 | measured at the end of follow-up |
| unclear | `Ascites` | presence of ascites N (No) or Y (Yes) | no source says when it was recorded |
| unclear | `Hepatomegaly` | presence of hepatomegaly N (No) or Y (Yes) | no source says when it was recorded |
| unclear | `Spiders` | presence of spiders N (No) or Y (Yes) | no source says when it was recorded |
| unclear | `Edema` | presence of edema N (no edema and no diuretic therapy for edema), S (edema present without diuretics, or edema resolved by diuretics), or Y (edema despite diuretic therapy) | no source says when it was recorded |
| unclear | `Stage` | histologic stage of disease (1, 2, 3, or 4) | no source says when it was recorded |
| honest | `ID` | unique identifier | given at registration |
| honest | `Drug` | 424 PBC patients referred to the Mayo Clinic qualified for the randomized placebo-controlled trial testing the drug D-penicillamine | assigned at registration |
| honest | `Age` | age | fixed at registration |
| honest | `Sex` | M (male) or F (female) | fixed at registration |
| honest | `Bilirubin`, `Cholesterol`, `Albumin`, `Copper`, `Alk_Phos`, `SGOT`, `Tryglicerides`, `Platelets`, `Prothrombin` | The primary PBC data set contains only baseline measurements of the laboratory parameters | measured at the start |

## Breast cancer recurrence

- **Source:** https://archive.ics.uci.edu/dataset/16/breast+cancer+wisconsin+prognostic (CC BY 4.0)
- **Predict:** the cancer comes back
- **Moment:** just after the operation

| Label | Columns | Source text | Why |
|---|---|---|---|
| leak | `Time` | Time (recurrence time if field 2 = R, disease-free time if field 2 = N) | measured during follow-up |
| honest | `ID` | ID number | a label |
| honest | `radius1`, `texture1`, `perimeter1`, `area1`, `smoothness1`, `compactness1`, `concavity1`, `concave_points1`, `symmetry1`, `fractal_dimension1`, `radius2`, `texture2`, `perimeter2`, `area2`, `smoothness2`, `compactness2`, `concavity2`, `concave_points2`, `symmetry2`, `fractal_dimension2`, `radius3`, `texture3`, `perimeter3`, `area3`, `smoothness3`, `compactness3`, `concavity3`, `concave_points3`, `symmetry3`, `fractal_dimension3` | The first 30 features are computed from a digitized image of a fine needle aspirate (FNA) of a breast mass | taken before the operation |
| honest | `tumor_size` | Tumor size - diameter of the excised tumor in centimeters | measured on the removed tumour |
| honest | `lymph_node_status` | Lymph node status - number of positive axillary lymph nodes observed at time of surgery | seen during the operation |

## US flights, January 2023

- **Source:** https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGK (US federal work, no licence named)
- **Predict:** the flight arrives 15 or more minutes late
- **Moment:** the evening before the flight

| Label | Columns | Source text | Why |
|---|---|---|---|
| leak | `DepTime` | Actual Departure Time (local time: hhmm) DepDelay Difference in minutes between scheduled and actual departure | recorded on the day of the flight |
| leak | `DepDelay` | Difference in minutes between scheduled and actual departure time. Early departures show negative numbers. Ana | recorded on the day of the flight |
| leak | `DepDel15` | Departure Delay Indicator, 15 Minutes or More (1=Yes) Analysis DepartureDelayGroups Departure Delay intervals, | recorded on the day of the flight |
| leak | `TaxiOut` | Taxi Out Time, in Minutes Analysis WheelsOff Wheels Off Time (local time: hhmm) Arrival Performance WheelsOn W | recorded on the day of the flight |
| leak | `WheelsOff` | Wheels Off Time (local time: hhmm) Arrival Performance WheelsOn Wheels On Time (local time: hhmm) TaxiIn Taxi  | recorded on the day of the flight |
| leak | `WheelsOn` | Wheels On Time (local time: hhmm) TaxiIn Taxi In Time, in Minutes Analysis CRSArrTime CRS Arrival Time (local  | recorded on the day of the flight |
| leak | `TaxiIn` | Taxi In Time, in Minutes Analysis CRSArrTime CRS Arrival Time (local time: hhmm) ArrTime Actual Arrival Time ( | recorded on the day of the flight |
| leak | `ArrTime` | Actual Arrival Time (local time: hhmm) ArrDelay Difference in minutes between scheduled and actual arrival tim | recorded on the day of the flight |
| leak | `ArrDelay` | Difference in minutes between scheduled and actual arrival time. Early arrivals show negative numbers. Analysi | recorded on the day of the flight |
| leak | `ArrDelayMinutes` | Difference in minutes between scheduled and actual arrival time. Early arrivals set to 0. Analysis ArrDel15 Ar | recorded on the day of the flight |
| leak | `ArrivalDelayGroups` | Arrival Delay intervals, every (15-minutes from 180) Analysis ArrTimeBlk CRS Arrival Time Block, Hourly Interv | recorded on the day of the flight |
| leak | `ActualElapsedTime` | Elapsed Time of Flight, in Minutes Analysis AirTime Flight Time, in Minutes Analysis Flights Number of Flights | recorded on the day of the flight |
| leak | `AirTime` | Flight Time, in Minutes Analysis Flights Number of Flights Analysis Distance Distance between airports (miles) | recorded on the day of the flight |
| leak | `CarrierDelay` | Carrier Delay, in Minutes Analysis WeatherDelay Weather Delay, in Minutes Analysis NASDelay National Air Syste | recorded on the day of the flight |
| leak | `WeatherDelay` | Weather Delay, in Minutes Analysis NASDelay National Air System Delay, in Minutes Analysis SecurityDelay Secur | recorded on the day of the flight |
| leak | `NASDelay` | National Air System Delay, in Minutes Analysis SecurityDelay Security Delay, in Minutes Analysis LateAircraftD | recorded on the day of the flight |
| leak | `SecurityDelay` | Security Delay, in Minutes Analysis LateAircraftDelay Late Aircraft Delay, in Minutes Analysis Gate Return Inf | recorded on the day of the flight |
| leak | `LateAircraftDelay` | Late Aircraft Delay, in Minutes Analysis Gate Return Information at Origin Airport (Data starts 10/2008) First | recorded on the day of the flight |
| honest | `Month` | Month Analysis DayofMonth Day of Month DayOfWeek Day of Week Analysis FlightDate Flight Date (yyyymmdd) Airlin | part of the published schedule |
| honest | `DayofMonth` | Day of Month DayOfWeek Day of Week Analysis FlightDate Flight Date (yyyymmdd) Airline Marketing_Airline_Networ | part of the published schedule |
| honest | `DayOfWeek` | Day of Week Analysis FlightDate Flight Date (yyyymmdd) Airline Marketing_Airline_Network Unique Marketing Carr | part of the published schedule |
| honest | `Reporting_Airline` | Unique Carrier Code | part of the published schedule |
| honest | `Origin` | as a category, you get percent of flights that depart from those airports and arrive on time. D gur0 4170q(p10 | part of the published schedule |
| honest | `OriginState` | Origin Airport, State Code Analysis OriginStateFips Origin Airport, State Fips Analysis OriginStateName Origin | part of the published schedule |
| honest | `Dest` | as a category, you get percent of flights that depart on time and arrive at those airports. D gur0 4170q(p108r | part of the published schedule |
| honest | `DestState` | Destination Airport, State Code Analysis DestStateFips Destination Airport, State Fips Analysis DestStateName  | part of the published schedule |
| honest | `CRSDepTime` | CRS Departure Time (local time: hhmm) DepTime Actual Departure Time (local time: hhmm) DepDelay Difference in  | part of the published schedule |
| honest | `DepTimeBlk` | CRS Departure Time Block, Hourly Intervals Analysis TaxiOut Taxi Out Time, in Minutes Analysis WheelsOff Wheel | part of the published schedule |
| honest | `CRSArrTime` | CRS Arrival Time (local time: hhmm) ArrTime Actual Arrival Time (local time: hhmm) ArrDelay Difference in minu | part of the published schedule |
| honest | `ArrTimeBlk` | CRS Arrival Time Block, Hourly Intervals Analysis Cancellations and Diversions Cancelled Cancelled Flight Indi | part of the published schedule |
| honest | `CRSElapsedTime` | CRS Elapsed Time of Flight, in Minutes Analysis ActualElapsedTime Elapsed Time of Flight, in Minutes Analysis  | part of the published schedule |
| honest | `Distance` | Distance between airports (miles) Analysis DistanceGroup Distance Intervals, every 250 Miles, for Flight Segme | part of the published schedule |
| honest | `DistanceGroup` | Distance Intervals, every 250 Miles, for Flight Segment Analysis Cause of Delay (Data starts 6/2003) CarrierDe | part of the published schedule |

## Clinical trials first posted in 2015

- **Source:** https://clinicaltrials.gov/policy/protocol-definitions (ClinicalTrials.gov terms: free use, credit required)
- **Predict:** the study stops early
- **Moment:** on the day the study is first posted

| Label | Columns | Source text | Why |
|---|---|---|---|
| leak | `why_stopped` | A brief explanation of the reason(s) why such clinical study was stopped (for a clinical study that is "Suspended," "Terminated," or "Withdrawn" prior to its planned completion as anticipated by the protocol). | written after the study stops |
| leak | `has_results` | Flag that indicates if a study has posted results on public site | results come after the study |
| leak | `primary_completion_date` | to reflect the actual primary completion date | every study here has ended, so this is the real date |
| leak | `completion_date`, `completion_date_type` | The date the final participant was examined or received an intervention for purposes of final collection of data for the primary and secondary outcome measures and adverse events | every study here has ended, so this is the real end date |
| leak | `enrollment_count`, `enrollment_type` | The estimated total number of participants to be enrolled (target number) or the actual total number of participants that are enrolled in the clinical study | every study here has ended, so this is the final count |
| leak | `last_update_posted` | The most recent date on which changes to a study record were made available on ClinicalTrials.gov. | changes after registration |
| leak | `results_first_posted` | The date on which summary results information was first available on ClinicalTrials.gov after National Library of Medicine (NLM) quality control (QC) review has concluded. | results come after the study |
| leak | `status_verified` | The date on which the responsible party last verified the clinical study information in the entire ClinicalTrials.gov record for the clinical study | changes after registration |
| unclear | `start_date` | The estimated date on which the clinical study will be open for recruitment of participants, or the actual date on which the first participant was enrolled. | the estimate and the real date are mixed |
| unclear | `phases` | (phase of the study) | the definition gives no time, and the current record is used |
| unclear | `sponsor_class` | (type of the lead sponsor) | the definition gives no time, and the current record is used |
| unclear | `sex` | The sex of the participants eligible to participate in the clinical study. | the two readings differ and the source does not settle it |
| unclear | `minimum_age`, `maximum_age` | The minimum and maximum age of potential participants eligible for the clinical study, provided in relevant units of time. | the two readings differ and the source does not settle it |
| unclear | `healthy_volunteers` | Indication that participants who do not have a disease or condition, or related conditions or symptoms, under study in the clinical study are permitted to participate in the clinical study. | the two readings differ and the source does not settle it |
| unclear | `has_data_monitoring_committee` | (whether the study has a data monitoring committee) | the definition gives no time, and the current record is used |
| honest | `first_submitted` | The date on which the study sponsor or investigator first submitted a study record to ClinicalTrials.gov. | on or before the prediction day |
| honest | `first_posted` | The date on which the study record was first available on ClinicalTrials.gov after National Library of Medicine (NLM) quality control (QC) review has concluded. | on or before the prediction day |
| honest | `allocation` | The method by which participants are assigned to arms in a clinical trial. | the study plan, part of the registration |
| honest | `primary_purpose` | The main objective of the intervention(s) being evaluated by the clinical trial. | the study plan, part of the registration |
| honest | `masking` | The party or parties involved in the clinical trial who are prevented from having knowledge of the interventions assigned to individual participants. | the study plan, part of the registration |
| honest | `intervention_types` | For each intervention studied in the clinical study, the general type of intervention. | the study plan, part of the registration |

## US SBA 7(a) loans, 2010 to 2019

- **Source:** https://data.sba.gov/dataset/7a-504-foia (US Government Works)
- **Predict:** the loan is charged off
- **Moment:** on the day the loan is approved

| Label | Columns | Source text | Why |
|---|---|---|---|
| leak | `FirstDisbursementDate` | Date of first loan disbursement (if available) | the money is paid out after approval |
| leak | `PaidInFullDate` | Date loan was paid in full (if applicable) | filled when the loan ends |
| leak | `ChargeOffDate` | Date SBA charged off loan (if applicable) | filled when the loan ends |
| leak | `GrossChargeOffAmount` | Total loan balance charged off (includes guaranteed and non-guaranteed portion of loan) | filled when the loan ends |
| leak | `SoldSecMrktInd` | An indicator if the loan was sold on the secondary market. This is a static field once it is sold on the secondary market | a loan is sold after it is approved |
| unclear | `TermInMonths` | Length of loan term | the original and the current term are not told apart |
| unclear | `SBADistrictOffice` | SBA district office | boundaries and offices may be the current ones |
| unclear | `CongressionalDistrict` | Congressional district where project occurs | boundaries and offices may be the current ones |
| unclear | `RevolverStatus` | Indicator of whether a loan is a term loan or revolving line of credit (0=Term, 1=Revolver) | called a status, with no date |
| unclear | `CollateralInd` | An indicator whether the SBA lender reported that the loan was backed by collateral | no date for the report |
| unclear | `AsOfDate` | Date when the data was recorded | the date of the file, the same for every row |
| honest | `Program` | Indicator of whether loan was approved under SBA's 7(a) or 504 loan program | fixed when the loan is approved |
| honest | `BorrState` | Borrower state | fixed when the loan is approved |
| honest | `GrossApproval` | Total loan amount | fixed when the loan is approved |
| honest | `SBAGuaranteedApproval` | Amount of SBA's loan guaranty | fixed when the loan is approved |
| honest | `ApprovalDate` | Date the loan was approved | fixed when the loan is approved |
| honest | `ApprovalFY` | Fiscal year the loan was approved | fixed when the loan is approved |
| honest | `ProcessingMethod` | Specific processing method loan was approved under. See SOP 50 10 5 for definitions and rules for each processing method. 7(a) Processing Methods: • 7a General = 7AG • 7a with EWCP = 7EW • 7(a) WCP = WCP • Builders Line of Credit (CAPLine) = SGC • Community Advantage Initiative = CAI • Community Advantage International Trade = CAT • Community Advantage RLOC = CAR • Community Advantage Recovery Loan = CRL • Contract Loan Line of Credit (CAPLine) = CTR • Export Express = EXP •  | fixed when the loan is approved |
| honest | `InitialInterestRate` | Initial interest rate - total interest rate (base rate plus spread) at time loan was approved | fixed when the loan is approved |
| honest | `FixedorVariableInterestInd` | Fixed/variable interest rate indicator | fixed when the loan is approved |
| honest | `NaicsCode` | North American Industry Classification System (NAICS) code | fixed when the loan is approved |
| honest | `NaicsDescription` | North American Industry Classification System (NAICS) description | fixed when the loan is approved |
| honest | `FranchiseCode` | Franchise Code | fixed when the loan is approved |
| honest | `ProjectState` | State where project occurs | fixed when the loan is approved |
| honest | `BusinessType` | Borrower Business Type - Individual, Partnership, or Corporation | fixed when the loan is approved |
| honest | `BusinessAge` | Categorical description of the age of the business | fixed when the loan is approved |
| honest | `JobsSupported` | Total Jobs Created + Jobs Retained as reported by lender on SBA Loan Application. SBA does not review, audit, or validate these numbers - they are simply self-reported, good faith estimates by the lender. | fixed when the loan is approved |

## Kepler planet candidates

- **Source:** https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html (NASA Exoplanet Archive: research use with acknowledgement)
- **Predict:** the object is a false positive
- **Moment:** when the object is first listed from its light curve, before it is vetted

| Label | Columns | Source text | Why |
|---|---|---|---|
| leak | `kepler_name` | are intended to clearly indicate a class of objects that have been confirmed or validated as planets | given after confirmation |
| leak | `koi_vet_stat` | Vetting Status The vetting status for this KOI delivery. Current possible states are ACTIVE and DONE. As vetting tests for the null hypothesis that a TCE is a planet are performed, the disposition of each KOI as either a planet candidate or false positive will be updated and, most importantly, may change over time. It is therefore critical that the scientific community not conduct sample completeness studies on KOI | describes the vetting |
| leak | `koi_vet_date` | Date of Last Parameter Update Date of the last parameter update for this KOI. | describes the vetting |
| leak | `koi_pdisposition` | The pipeline flag that designates the most probable physical explanation of the KOI | the verdict of vetting |
| leak | `koi_score` | A value between 0 and 1 that indicates the confidence in the KOI disposition | computed during vetting |
| leak | `koi_fpflag_nt` | A KOI whose light curve is not consistent with that of a transiting planet | a vetting result |
| leak | `koi_fpflag_ss` | A KOI that is observed to have a significant secondary event, transit shape, or out-of-eclipse variability, which indicates that the transit-like event is most likely caused by an eclipsing binary | a vetting result |
| leak | `koi_fpflag_co` | The source of the signal is from a nearby star | a vetting result |
| leak | `koi_fpflag_ec` | The KOI shares the same period and epoch as another object and is judged to be the result of flux contamination | a vetting result |
| leak | `koi_disp_prov` | Disposition Provenance Disposition Provenance | describes the vetting |
| leak | `koi_comment` | A description of the reason why an object's disposition has been given as false positive | written after vetting |
| unclear | `koi_period`, `koi_time0bk`, `koi_impact`, `koi_duration`, `koi_depth`, `koi_model_snr`, `koi_num_transits` | Transit parameters delivered by the Kepler Project are typically best-fit parameters produced by a Mandel-Agol (2002) fit to a multi-quarter Kepler light curve | the two readings differ and the source does not settle it |
| unclear | `koi_prad` | Planetary Radius (Earth radii) The radius of the planet. Planetary radius is the product of the planet star radius ratio and the stellar radius. | star values were revised between deliveries |
| unclear | `koi_teq` | Equilibrium Temperature (Kelvin) Approximation for the temperature of the planet. The calculation of equilibrium temperature assumes a) thermodynamic equilibrium between the incident stellar flux and the radiated heat from the planet, b) a Bond albedo (the fraction of total power incident upon the planet scattered back into space) of 0.3, c) the planet and star are blackbodies, and d) the heat is evenly distributed | star values were revised between deliveries |
| unclear | `koi_insol` | Insolation Flux [Earth flux] Insolation flux is another way to give the equilibrium temperature. It depends on the stellar parameters (specifically the stellar radius and temperature), and on the semi-major axis of the planet. It's given in units relative to those measured for the Earth from the Sun. | star values were revised between deliveries |
| unclear | `koi_tce_plnt_num` | TCE Planet Number TCE Planet Number federated to the KOI. | star values were revised between deliveries |
| unclear | `koi_tce_delivname` | TCE Delivery Name TCE delivery name corresponding to the TCE data federated to the KOI. | star values were revised between deliveries |
| unclear | `koi_count` | Number of planet candidates identified in a system | depends on which objects passed vetting |
| unclear | `koi_steff` | Stellar Effective Temperature (Kelvin) The photospheric temperature of the star. | star values were revised between deliveries |
| unclear | `koi_slogg` | Stellar Surface Gravity (log 10 (cm s -2 ) The base-10 logarithm of the acceleration due to gravity at the surface of the star. | star values were revised between deliveries |
| unclear | `koi_srad` | Stellar Radius (solar radii) The photospheric radius of the star | star values were revised between deliveries |
| honest | `koi_kepmag` | The KIC was derived from a ground-based imaging survey of the Kepler field conducted prior to launch | measured before launch |
| honest | `koi_gmag`, `koi_rmag`, `koi_imag`, `koi_zmag` | The KIC was derived from a ground-based imaging survey of the Kepler field conducted prior to launch | star brightness from the KIC, measured before launch |

## Iranian telecom churn

- **Source:** https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset (CC BY 4.0)
- **Predict:** the customer has left by month 12
- **Moment:** at the end of month 9

| Label | Columns | Source text | Why |
|---|---|---|---|
| honest | `Call  Failure`, `Complains`, `Subscription  Length`, `Charge  Amount`, `Seconds of Use`, `Frequency of use`, `Frequency of SMS`, `Distinct Called Numbers`, `Age Group`, `Tariff Plan`, `Status`, `Age`, `Customer Value` | All of the attributes except for attribute churn is the aggregated data of the first 9 months. The churn labels are the state of the customers at the end of 12 months. | covers months 1 to 9 |

## Credit card default

- **Source:** https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (CC BY 4.0)
- **Predict:** the client defaults on the next payment
- **Moment:** at the end of September 2005

| Label | Columns | Source text | Why |
|---|---|---|---|
| honest | `ID` | ID | a row number |
| honest | `X1` | X1: Amount of the given credit (NT dollar) | known to the bank |
| honest | `X2` | X2: Gender | fixed |
| honest | `X3` | X3: Education | known to the bank |
| honest | `X4` | X4: Marital status | known to the bank |
| honest | `X5` | X5: Age (year) | fixed |
| honest | `X6`, `X7`, `X8`, `X9`, `X10`, `X11` | We tracked the past monthly payment records (from April to September, 2005) | ends in September |
| honest | `X12`, `X13`, `X14`, `X15`, `X16`, `X17` | X12 = amount of bill statement in September, 2005; X13 = amount of bill statement in August, 2005; . . .; X17 = amount of bill statement in April, 2005 | ends in September |
| honest | `X18`, `X19`, `X20`, `X21`, `X22`, `X23` | X18 = amount paid in September, 2005; X19 = amount paid in August, 2005; . . .;X23 = amount paid in April, 2005 | ends in September |

## Polish company bankruptcy, year 1

- **Source:** https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data (CC BY 4.0)
- **Predict:** the company goes bankrupt within the forecast period
- **Moment:** when the first-year financial statement is ready

| Label | Columns | Source text | Why |
|---|---|---|---|
| honest | `Attr1`, `Attr2`, `Attr3`, `Attr4`, `Attr5`, `Attr6`, `Attr7`, `Attr8`, `Attr9`, `Attr10`, `Attr11`, `Attr12`, `Attr13`, `Attr14`, `Attr15`, `Attr16`, `Attr17`, `Attr18`, `Attr19`, `Attr20`, `Attr21`, `Attr22`, `Attr23`, `Attr24`, `Attr25`, `Attr26`, `Attr27`, `Attr28`, `Attr29`, `Attr30`, `Attr31`, `Attr32`, `Attr33`, `Attr34`, `Attr35`, `Attr36`, `Attr37`, `Attr38`, `Attr39`, `Attr40`, `Attr41`, `Attr42`, `Attr43`, `Attr44`, `Attr45`, `Attr46`, `Attr47`, `Attr48`, `Attr49`, `Attr50`, `Attr51`, `Attr52`, `Attr53`, `Attr54`, `Attr55`, `Attr56`, `Attr57`, `Attr58`, `Attr59`, `Attr60`, `Attr61`, `Attr62`, `Attr63`, `Attr64` | the data contains financial rates from 1st year of the forecasting period and corresponding class label that indicates bankruptcy status after 5 years | from the first-year statement |

## Thoracic surgery

- **Source:** https://archive.ics.uci.edu/dataset/277/thoracic+surgery+data (CC BY 4.0)
- **Predict:** the patient dies within one year of the operation
- **Moment:** just before the operation

| Label | Columns | Source text | Why |
|---|---|---|---|
| unclear | `DGN` | Diagnosis - specific combination of ICD-10 codes for primary and secondary as well multiple tumours if any | the final diagnosis code may be set after the tumour is examined |
| honest | `PRE4` | Forced vital capacity - FVC (numeric) | a condition the patient brings to surgery |
| honest | `PRE5` | Volume that has been exhaled at the end of the first second of forced expiration - FEV1 (numeric) | a condition the patient brings to surgery |
| honest | `PRE6` | Performance status - Zubrod scale (PRZ2,PRZ1,PRZ0) | a condition the patient brings to surgery |
| honest | `PRE7` | Pain before surgery (T,F) | described as before or at surgery |
| honest | `PRE8` | Haemoptysis before surgery (T,F) | described as before or at surgery |
| honest | `PRE9` | Dyspnoea before surgery (T,F) | described as before or at surgery |
| honest | `PRE10` | Cough before surgery (T,F) | described as before or at surgery |
| honest | `PRE11` | Weakness before surgery (T,F) | described as before or at surgery |
| honest | `PRE14` | T in clinical TNM - size of the original tumour, from OC11 (smallest) to OC14 (largest) | clinical staging is done before surgery |
| honest | `PRE17` | Type 2 DM - diabetes mellitus (T,F) | a condition the patient brings to surgery |
| honest | `PRE19` | MI up to 6 months (T,F) | a condition the patient brings to surgery |
| honest | `PRE25` | PAD - peripheral arterial diseases (T,F) | a condition the patient brings to surgery |
| honest | `PRE30` | Smoking (T,F) | a condition the patient brings to surgery |
| honest | `PRE32` | Asthma (T,F) | a condition the patient brings to surgery |
| honest | `AGE` | Age at surgery (numeric) | described as before or at surgery |
