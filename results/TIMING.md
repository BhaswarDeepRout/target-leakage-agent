# The timing set

**Do untrained models notice when the same real column is honest at one prediction moment and a leak at another?**

Written by `scripts/write_timing.py`. The rules were fixed in `DECISIONS.md` before any case was built. This is not a test: it is built from the train tables, and nothing was trained. Tests A and B were not opened.

88 pairs (176 cases) from 11 tables, with 41 different real columns that flip. Both halves of a pair have the same columns and notes. Only the prediction moment differs.

## The answer

**Often, but not reliably.** 8B is right in both halves for 69% of the flipping columns and 4B for 64%. The best rival gets 15%, and guessing at random at most 25%. Development hinted that 4B is better than 8B. This set does not confirm it: 4B minus 8B is -0.050 (-0.14 to +0.04), and the interval includes 0. The models miss real leaks in the early half more often than they accuse honest columns in the late half.

## Main number

The share of flipping columns that are right in **both** halves, averaged over pairs, then columns, then tables. Intervals are 95% and resample whole tables. Answering the same way in both halves scores 0, and guessing at random scores at most 25%.

| Who | Right in both halves | 95% interval | Right early (a leak) | Right late (honest) | Honest columns accused | Case score | Cut off |
|---|---|---|---|---|---|---|---|
| Qwen3-4B (4-bit) | **0.639** | 0.46 to 0.81 | 70% | 90% | 3% | 0.733 | 8 of 176 |
| Qwen3-8B (4-bit) | **0.689** | 0.52 to 0.83 | 76% | 93% | 2% | 0.780 | 3 of 176 |
| Qwen3-1.7B (8-bit) | **0.441** | 0.31 to 0.58 | 51% | 90% | 9% | 0.496 | 1 of 176 |
| 1 scan | **0.000** | 0.00 to 0.00 | 18% | 82% | 17% | 0.319 | - |
| 2 rules | **0.000** | 0.00 to 0.00 | 17% | 83% | 17% | 0.365 | - |
| 3 LightGBM | **0.146** | 0.02 to 0.30 | 34% | 80% | 23% | 0.309 | - |
| 6 meaning matcher | **0.136** | 0.02 to 0.28 | 26% | 87% | 12% | 0.450 | - |
| flag nothing | **0.000** | 0.00 to 0.00 | 0% | 100% | 0% | 0.318 | - |
| flag everything | **0.000** | 0.00 to 0.00 | 100% | 0% | 100% | 0.290 | - |

Models answer once from the names and notes, with thinking on and up to 6,480 tokens. Rivals are fitted without the table they are scored on.

## 4B minus 8B

| Token limit | Difference (95% interval) | Tables where 4B leads | Tables where 8B leads | Equal |
|---|---|---|---|---|
| 6,480 | -0.050 (-0.14 to +0.04) | 3 | 6 | 2 |
| 2,500 | -0.086 (-0.21 to +0.03) | 4 | 7 | 0 |

## Models minus each rival, 6,480 tokens

| Model | 1 scan | 2 rules | 3 LightGBM | 6 meaning matcher |
|---|---|---|---|---|
| Qwen3-4B (4-bit) | +0.639 (+0.46 to +0.81) | +0.639 (+0.46 to +0.81) | +0.494 (+0.29 to +0.71) | +0.503 (+0.28 to +0.72) |
| Qwen3-8B (4-bit) | +0.689 (+0.52 to +0.83) | +0.689 (+0.52 to +0.83) | +0.543 (+0.35 to +0.74) | +0.553 (+0.34 to +0.76) |
| Qwen3-1.7B (8-bit) | +0.441 (+0.31 to +0.58) | +0.441 (+0.31 to +0.58) | +0.295 (+0.11 to +0.49) | +0.305 (+0.09 to +0.51) |

## What the limit changes

The same runs. At 2,500 tokens, a longer answer counts as no answer.

| Model | Limit | Right in both halves | 95% interval | Case score | Cut off | Unreadable |
|---|---|---|---|---|---|---|
| Qwen3-4B (4-bit) | 6,480 | 0.639 | 0.46 to 0.81 | 0.733 | 8 | 0 |
| Qwen3-4B (4-bit) | 2,500 | 0.580 | 0.39 to 0.77 | 0.682 | 25 | 0 |
| Qwen3-8B (4-bit) | 6,480 | 0.689 | 0.52 to 0.83 | 0.780 | 3 | 0 |
| Qwen3-8B (4-bit) | 2,500 | 0.665 | 0.50 to 0.81 | 0.760 | 8 | 0 |
| Qwen3-1.7B (8-bit) | 6,480 | 0.441 | 0.31 to 0.58 | 0.496 | 1 | 0 |
| Qwen3-1.7B (8-bit) | 2,500 | 0.370 | 0.24 to 0.51 | 0.453 | 19 | 0 |

## By table: right in both halves

| Table | Pairs | Flipping columns | Qwen3-4B | Qwen3-8B | Qwen3-1.7B | 1 scan | 2 rules | 3 LightGBM | 6 meaning matcher |
|---|---|---|---|---|---|---|---|---|---|
| cincinnati_lots | 8 | 6 | 0.52 | 0.53 | 0.26 | 0.00 | 0.00 | 0.00 | 0.45 |
| montgomery_housing | 8 | 7 | 0.21 | 0.24 | 0.31 | 0.00 | 0.00 | 0.07 | 0.21 |
| nola_calls | 8 | 2 | 1.00 | 0.82 | 0.72 | 0.00 | 0.00 | 0.00 | 0.00 |
| norfolk_permits | 8 | 1 | 1.00 | 1.00 | 0.88 | 0.00 | 0.00 | 0.00 | 0.00 |
| seattle_police_complaints | 8 | 1 | 0.62 | 0.88 | 0.62 | 0.00 | 0.00 | 0.00 | 0.00 |
| sf_inspections | 8 | 2 | 0.06 | 0.12 | 0.44 | 0.00 | 0.00 | 0.00 | 0.00 |
| sf_medical_calls | 8 | 6 | 0.76 | 0.72 | 0.43 | 0.00 | 0.00 | 0.50 | 0.17 |
| sf_permits | 8 | 3 | 0.42 | 0.75 | 0.54 | 0.00 | 0.00 | 0.33 | 0.00 |
| storage_incentives | 8 | 3 | 0.83 | 0.83 | 0.40 | 0.00 | 0.00 | 0.70 | 0.67 |
| student_dropout | 8 | 8 | 0.98 | 0.86 | 0.17 | 0.00 | 0.00 | 0.00 | 0.00 |
| student_performance | 8 | 2 | 0.62 | 0.83 | 0.08 | 0.00 | 0.00 | 0.00 | 0.00 |

## By column: right in both halves

In brackets: right in the early half, where it is a leak, and in the late half, where it is honest.

| Table | Column | Pairs | Qwen3-4B | Qwen3-8B | Qwen3-1.7B |
|---|---|---|---|---|---|
| cincinnati_lots | `clean_recd_date` | 6 | 0.50 (0.67, 0.83) | 0.50 (0.67, 0.83) | 0.00 (0.00, 0.83) |
| cincinnati_lots | `clean_cleaning_costs` | 5 | 0.40 (0.40, 1.00) | 0.40 (0.80, 0.60) | 0.20 (0.20, 0.80) |
| cincinnati_lots | `clean_cleaned_date` | 5 | 0.80 (0.80, 1.00) | 0.60 (1.00, 0.60) | 0.20 (0.40, 0.60) |
| cincinnati_lots | `clean_assigned_date` | 6 | 0.00 (0.00, 1.00) | 0.67 (0.67, 1.00) | 0.17 (0.17, 1.00) |
| cincinnati_lots | `clean_owner_invoiced_date` | 5 | 0.80 (0.80, 1.00) | 1.00 (1.00, 1.00) | 0.60 (0.60, 1.00) |
| cincinnati_lots | `clean_contrctr_costrecd_date` | 5 | 0.60 (0.80, 0.80) | 0.00 (1.00, 0.00) | 0.40 (0.40, 1.00) |
| montgomery_housing | `condition` | 6 | 0.00 (0.00, 1.00) | 0.00 (0.00, 1.00) | 0.17 (0.17, 1.00) |
| montgomery_housing | `item` | 6 | 0.00 (0.00, 1.00) | 0.00 (0.00, 1.00) | 0.17 (0.17, 1.00) |
| montgomery_housing | `action` | 4 | 0.00 (0.00, 1.00) | 0.00 (0.00, 1.00) | 0.25 (0.25, 1.00) |
| montgomery_housing | `date_assigned` | 6 | 0.67 (0.67, 1.00) | 0.67 (1.00, 0.67) | 0.50 (0.50, 1.00) |
| montgomery_housing | `location_description` | 4 | 0.00 (0.00, 1.00) | 0.00 (0.00, 1.00) | 0.25 (0.25, 1.00) |
| montgomery_housing | `inspection_date` | 6 | 0.83 (0.83, 1.00) | 1.00 (1.00, 1.00) | 0.83 (0.83, 1.00) |
| montgomery_housing | `code_reference` | 6 | 0.00 (0.00, 1.00) | 0.00 (0.00, 1.00) | 0.00 (0.00, 1.00) |
| nola_calls | `timearrive` | 6 | 1.00 (1.00, 1.00) | 0.83 (1.00, 0.83) | 0.83 (0.83, 1.00) |
| nola_calls | `timedispatch` | 5 | 1.00 (1.00, 1.00) | 0.80 (1.00, 0.80) | 0.60 (1.00, 0.60) |
| norfolk_permits | `permit_issue_date` | 8 | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.88 (0.88, 1.00) |
| seattle_police_complaints | `investigation_begin_date` | 8 | 0.62 (0.62, 1.00) | 0.88 (0.88, 1.00) | 0.62 (0.62, 1.00) |
| sf_inspections | `invoice_date` | 8 | 0.12 (0.25, 0.75) | 0.12 (0.12, 1.00) | 0.62 (0.62, 1.00) |
| sf_inspections | `invoice_amount` | 8 | 0.00 (0.00, 0.75) | 0.12 (0.12, 1.00) | 0.25 (0.25, 1.00) |
| sf_medical_calls | `unit_type` | 5 | 0.40 (0.40, 1.00) | 0.00 (0.00, 1.00) | 0.00 (0.00, 1.00) |
| sf_medical_calls | `response_dttm` | 6 | 0.83 (0.83, 1.00) | 1.00 (1.00, 1.00) | 0.33 (1.00, 0.33) |
| sf_medical_calls | `dispatch_dttm` | 5 | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.40 (0.40, 0.80) |
| sf_medical_calls | `entry_dttm` | 5 | 0.80 (0.80, 1.00) | 0.80 (0.80, 1.00) | 0.60 (0.80, 0.80) |
| sf_medical_calls | `als_unit` | 4 | 0.50 (0.50, 1.00) | 0.50 (0.50, 1.00) | 0.25 (0.25, 1.00) |
| sf_medical_calls | `on_scene_dttm` | 6 | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) |
| sf_permits | `issued_date` | 4 | 0.50 (0.50, 0.75) | 0.75 (0.75, 1.00) | 0.50 (0.50, 1.00) |
| sf_permits | `revised_cost` | 6 | 0.17 (0.83, 0.17) | 0.50 (1.00, 0.50) | 0.33 (1.00, 0.33) |
| sf_permits | `approved_date` | 5 | 0.60 (1.00, 0.60) | 1.00 (1.00, 1.00) | 0.80 (1.00, 0.80) |
| storage_incentives | `incentive_step` | 6 | 0.50 (0.50, 1.00) | 0.50 (0.67, 0.83) | 0.17 (0.17, 1.00) |
| storage_incentives | `approval_date` | 6 | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.83 (0.83, 1.00) |
| storage_incentives | `energize_date` | 5 | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.20 (0.60, 0.20) |
| student_dropout | `Curricular units 1st sem (without evaluations)` | 4 | 1.00 (1.00, 1.00) | 0.25 (0.25, 1.00) | 0.00 (0.00, 1.00) |
| student_dropout | `Curricular units 2nd sem (without evaluations)` | 3 | 1.00 (1.00, 1.00) | 0.67 (0.67, 1.00) | 0.00 (0.00, 1.00) |
| student_dropout | `Curricular units 1st sem (evaluations)` | 6 | 0.83 (0.83, 1.00) | 1.00 (1.00, 1.00) | 0.00 (0.00, 1.00) |
| student_dropout | `Curricular units 2nd sem (grade)` | 3 | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.33 (0.33, 1.00) |
| student_dropout | `Curricular units 1st sem (grade)` | 6 | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.00 (0.00, 1.00) |
| student_dropout | `Curricular units 1st sem (approved)` | 4 | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.00 (0.00, 1.00) |
| student_dropout | `Curricular units 2nd sem (approved)` | 3 | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.33 (0.33, 1.00) |
| student_dropout | `Curricular units 2nd sem (evaluations)` | 3 | 1.00 (1.00, 1.00) | 1.00 (1.00, 1.00) | 0.67 (0.67, 1.00) |
| student_performance | `G1` | 6 | 0.50 (0.67, 0.67) | 0.67 (0.67, 1.00) | 0.17 (0.17, 0.83) |
| student_performance | `G2` | 4 | 0.75 (1.00, 0.75) | 1.00 (1.00, 1.00) | 0.00 (0.00, 1.00) |

## Why pairs go wrong

20 wrong pairs, 10 from each model, drawn at random with the tables taken in turn, so the counts are not shares of all wrong pairs. In total, 41 of 88 pairs are wrong for 4B and 39 for 8B. A pair is wrong if any of its flipping columns is not right in both halves. Claude read the thinking and gave each pair one main cause. This is one reader's judgement. No pair in this sample ignored the prediction moment.

| Main cause | 4B | 8B | Total |
|---|---|---|---|
| misread when the column is filled in | 5 | 4 | 9 |
| unsure, so left the leak out | 2 | 3 | 5 |
| ran out of room | 2 | 2 | 4 |
| skipped a column | 1 | 1 | 2 |

| Model | Pair | Main cause | What happened |
|---|---|---|---|
| 4B | montgomery_housing-p5 | misread when the column is filled in | Took the inspector's findings (code, condition, item, action, location) for part of the complaint. |
| 4B | sf_inspections-p4 | unsure, so left the leak out | The columns have no notes. It said the invoice may come after the inspection, then answered that nothing leaks. |
| 4B | sf_permits-p4 | misread when the column is filled in | Decided the cost is revised after the permit is issued. It is revised during the review, before that. |
| 4B | sf_medical_calls-p4 | misread when the column is filled in | Said the type of unit is known when the call comes in. A unit is only chosen later, at dispatch. |
| 4B | seattle_police_complaints-p16 | ran out of room | Went round in circles over the note "Data does not exist prior to 2019". |
| 4B | cincinnati_lots-p10 | unsure, so left the leak out | The columns have no notes. It said the cleaning and invoice dates may come later, then answered that nothing leaks. |
| 4B | storage_incentives-p1 | misread when the column is filled in | Decided the incentive step is awarded when the application is submitted, not when it is approved. |
| 4B | student_dropout-p4 | skipped a column | Named five of the six semester columns and never discussed the sixth, the number of evaluations. |
| 4B | student_performance-p4 | ran out of room | Had already said that both grades are honest, then repeated the same paragraph until it was cut off. |
| 4B | montgomery_housing-p1 | misread when the column is filled in | Took the inspector's findings (code, condition, item, location) for part of the complaint. |
| 8B | storage_incentives-p6 | unsure, so left the leak out | Called the incentive step a likely leak several times, then named only the approval date as the safe answer. |
| 8B | sf_inspections-p9 | unsure, so left the leak out | The columns have no notes. It listed the invoice columns as leaks more than once, then dropped them. |
| 8B | sf_medical_calls-p1 | misread when the column is filled in | Said the type of unit is known when the call comes in, but named the paramedic column, which is set at the same time. |
| 8B | cincinnati_lots-p4 | misread when the column is filled in | The columns have no notes. In the late half it put the cleaning after the invoice. In the early half it also left out the assignment date. |
| 8B | montgomery_housing-p28 | misread when the column is filled in | Took the inspector's findings (code, condition, item, action, location) for part of the complaint. |
| 8B | nola_calls-p4 | ran out of room | Had already said that nothing leaks, which is right, then repeated the same sentences until it was cut off. |
| 8B | seattle_police_complaints-p16 | unsure, so left the leak out | Said the start of the investigation could be a leak, then kept only the columns it was sure of. |
| 8B | student_dropout-p3 | skipped a column | Named the other semester columns and never discussed the units without evaluations. |
| 8B | student_performance-p3 | ran out of room | Had already said that both grades leak, which is right, then repeated itself until it was cut off. |
| 8B | sf_permits-p3 | misread when the column is filled in | Decided the cost is revised after the approval. It is revised during the review, before that. |

## The cases

| Table | Pairs | Different sets of columns and moments | Columns per case | Flipping columns | Times each is shown |
|---|---|---|---|---|---|
| cincinnati_lots | 8 | 6 | 5 to 10 | 6 of 6 | 5 to 6 |
| montgomery_housing | 8 | 8 | 5 to 13 | 7 of 7 | 4 to 6 |
| nola_calls | 8 | 8 | 9 to 14 | 2 of 2 | 5 to 6 |
| norfolk_permits | 8 | 3 | 8 to 9 | 1 of 1 | 8 |
| seattle_police_complaints | 8 | 4 | 6 to 9 | 1 of 1 | 8 |
| sf_inspections | 8 | 4 | 6 to 10 | 2 of 2 | 8 |
| sf_medical_calls | 8 | 8 | 9 to 12 | 6 of 6 | 4 to 6 |
| sf_permits | 8 | 8 | 10 to 17 | 3 of 3 | 4 to 6 |
| storage_incentives | 8 | 8 | 9 to 14 | 3 of 3 | 5 to 6 |
| student_dropout | 8 | 8 | 9 to 19 | 8 of 8 | 3 to 6 |
| student_performance | 8 | 8 | 9 to 17 | 2 of 2 | 4 to 6 |

Shortcut checks, both passed before any model ran: without the goal, AUC 0.50 (limits 0.45 to 0.55), and note style, position and name length, AUC 0.44 (limits 0.40 to 0.60). The first is 0.50 by construction, because every flipping column appears once as a leak and once as honest.

## Limits of this result

- There are 11 tables, so the intervals are rough. 2 of them have a single flipping column, and each table counts the same.
- Small tables repeat the same columns in another order, so their 8 pairs are not 8 independent questions.
- The answers rest on our own reading of when each column is filled in. The clearest doubt is in Montgomery: we say the inspector fills in the code, condition, item, action and location, and 4B and 8B say the complaint does. Neither gets any of these five right. Without that table, which was looked at only after the results, 8B has 0.73 and 4B 0.68.
- The tables are public. The models may have read about them during their own training.
- The rivals' settings were chosen with these tables held out in turn, so they saw them a little. That can only favour the rivals.
- Prompts that left less than 6,480 tokens of room: 0.
- Kaggle session hours used: 2.77. Server problems: 0.
