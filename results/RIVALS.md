# Rivals on the development cases

Written by `scripts/write_rivals_table.py`. 300 cases on 5 tables. Intervals are 95% and resample whole tables, so with 5 tables they are rough. The cases were read by an AI model, not by a person.

| System | Cases | Case score | 95% interval | Leaks found | Honest accused | Questions | Flip score | Flip, planted | Flip, original |
|---|---|---|---|---|---|---|---|---|---|
| 1 Scan | 300 | 0.459 | 0.42 to 0.50 | 21% | 1% | all | 0% | 0% | 0% |
| **2 Rules** | 300 | 0.632 | 0.55 to 0.71 | 41% | 0% | all | 5% | 4% | 9% |
| 3 LightGBM | 300 | 0.581 | 0.50 to 0.67 | 46% | 2% | all | 9% | 11% | 4% |
| 4 Untrained model, one shot | 300 | 0.160 | 0.10 to 0.20 | 18% | 14% | 0.0 | 5% | 6% | 4% |
| Scripted expert | 300 | 1.000 | 1.00 to 1.00 | 100% | 0% | 11.1 | 100% | 100% | 100% |
| Flag nothing | 300 | 0.290 | 0.28 to 0.31 | 0% | 0% | 0.0 | 0% | 0% | 0% |
| Flag everything | 300 | 0.227 | 0.22 to 0.24 | 100% | 100% | 0.0 | 0% | 0% | 0% |

Best rival: **Rules**. Rivals 1 to 3 may look at every column without a question limit. Their settings were chosen on train tables only.

Flip scores rest on 145 planted columns in 5 tables and 46 original columns in 2 tables.

## Difference from the best rival

| System | Difference | 95% interval |
|---|---|---|
| 1 Scan | -0.173 | -0.22 to -0.09 |
| 3 LightGBM | -0.051 | -0.09 to -0.01 |
| 4 Untrained model, one shot | -0.472 | -0.61 to -0.35 |
| Scripted expert | +0.368 | +0.29 to +0.45 |

## Case score by table

| System | animal_shelter | garment_teams | online_shoppers | rail_crossings | uk_collisions |
|---|---|---|---|---|---|
| 1 Scan | 0.49 | 0.47 | 0.52 | 0.38 | 0.43 |
| 2 Rules | 0.68 | 0.49 | 0.76 | 0.59 | 0.63 |
| 3 LightGBM | 0.69 | 0.49 | 0.70 | 0.48 | 0.54 |
| 4 Untrained model, one shot | 0.16 | 0.21 | 0.05 | 0.20 | 0.18 |

## Leaks found by kind

| Kind | Columns | 1 Scan | 2 Rules | 3 LightGBM | 4 Untrained model, one shot |
|---|---|---|---|---|---|
| blank pattern | 19 | 100% | 100% | 100% | 0% |
| copy | 15 | 100% | 100% | 100% | 7% |
| hindsight wording | 12 | 92% | 67% | 100% | 0% |
| id order | 21 | 90% | 100% | 95% | 0% |
| late field | 214 | 0% | 23% | 30% | 25% |
| original | 141 | 17% | 45% | 46% | 16% |

## Shortcut checks

| Check | AUC | Limit | Result |
|---|---|---|---|
| without the goal, flipping columns | 0.500 | 0.45 to 0.55 | pass |
| note style, position and name length | 0.562 | at most 0.60 | pass |
| planted or real | 0.513 | at most 0.60 | pass |

## How big a lead locked test A can detect

Estimated from the spread between train and development tables, for 11 tables with 36 cases each. The lead is one whose 95% interval stays above zero in 8 of 10 repeats. The plan's limit is 0.15.

| Comparison | Tables | Spread between tables | Lead needed |
|---|---|---|---|
| scan minus rules | 22 | 0.125 | 0.12 |
| LightGBM minus rules | 22 | 0.125 | 0.12 |
| scripted expert minus rules | 22 | 0.126 | 0.12 |
