# Rivals on the development cases

Written by `scripts/write_rivals_table.py`. The two kinds of case are scored apart and never averaged. Intervals are 95% and resample whole tables, so with 5 tables they are rough. The cases were read by an AI model, not by a person.

**Scores of the untrained model here: 4 at once, laptop.** Run that way, the same case does not always get the same answer. Final model scores come only from Kaggle: see [KAGGLE.md](KAGGLE.md).

## Original cases

300 cases on 5 tables, with planted columns, notes about timing and logs.

| System | Cases | Case score | 95% interval | Leaks found | Honest accused | Questions | Flip score | Flip, planted | Flip, original |
|---|---|---|---|---|---|---|---|---|---|
| 1 Scan | 300 | 0.459 | 0.42 to 0.50 | 21% | 1% | all | 0% | 0% | 0% |
| 2 Rules | 300 | 0.632 | 0.55 to 0.71 | 41% | 0% | all | 5% | 4% | 9% |
| 3 LightGBM | 300 | 0.581 | 0.50 to 0.67 | 46% | 2% | all | 9% | 11% | 4% |
| 4 Untrained model, one shot | 300 | 0.160 | 0.10 to 0.20 | 18% | 14% | 0.0 | 5% | 6% | 4% |
| 4 with thinking | 40 (sample) | 0.284 | 0.17 to 0.41 | 46% | 16% | 0.0 | - | - | - |
| 5 Untrained model, agent | 300 | 0.188 | 0.18 to 0.20 | 39% | 37% | 9.9 | 11% | 10% | 13% |
| 5 with thinking | 40 (sample) | 0.255 | 0.21 to 0.31 | 32% | 23% | 7.1 | - | - | - |
| **6 Meaning matcher** | 300 | 0.672 | 0.59 to 0.76 | 52% | 1% | all | 19% | 23% | 9% |
| Scripted expert | 300 | 1.000 | 1.00 to 1.00 | 100% | 0% | 11.1 | 100% | 100% | 100% |
| Flag nothing | 300 | 0.290 | 0.28 to 0.31 | 0% | 0% | 0.0 | 0% | 0% | 0% |
| Flag everything | 300 | 0.227 | 0.22 to 0.24 | 100% | 100% | 0.0 | 0% | 0% | 0% |

Best rival on this slice: **Meaning matcher**. Rivals 1, 2, 3 and 6 may look at every column without a question limit. They were fitted and chosen on train tables only.

Flip scores rest on 145 planted columns in 5 tables and 46 original columns in 2 tables.

Model cases without an answer score 0: agent 9 of 300, one-shot thinking 4 of 40. Some were cut off by the limit on answer length (one-shot 300 tokens, agent 300 tokens, agent thinking 2500 tokens, one-shot thinking 2500 tokens).

### Difference from the best rival

| System | Difference | 95% interval |
|---|---|---|
| 1 Scan | -0.213 | -0.27 to -0.16 |
| 2 Rules | -0.040 | -0.09 to +0.01 |
| 3 LightGBM | -0.092 | -0.10 to -0.08 |
| 4 Untrained model, one shot | -0.512 | -0.65 to -0.39 |
| 4 with thinking (same sample) | -0.464 | -0.70 to -0.26 |
| 5 Untrained model, agent | -0.484 | -0.57 to -0.40 |
| 5 with thinking (same sample) | -0.493 | -0.59 to -0.42 |
| Scripted expert | +0.328 | +0.24 to +0.41 |

### Does thinking help the untrained model?

The same cases with thinking on and off. Samples were drawn at random. A flip needs both cases of a pair, and the 40-case samples hold too few complete pairs to score it.

| System | Cases | Thinking off | Thinking on | Difference | 95% interval |
|---|---|---|---|---|---|
| one-shot | 40 | 0.135 | 0.284 | +0.149 | -0.01 to +0.29 |
| agent | 40 | 0.176 | 0.255 | +0.079 | -0.01 to +0.17 |

### Case score by table

| System | animal_shelter | garment_teams | online_shoppers | rail_crossings | uk_collisions |
|---|---|---|---|---|---|
| 1 Scan | 0.49 | 0.47 | 0.52 | 0.38 | 0.43 |
| 2 Rules | 0.68 | 0.49 | 0.76 | 0.59 | 0.63 |
| 3 LightGBM | 0.69 | 0.49 | 0.70 | 0.48 | 0.54 |
| 4 Untrained model, one shot | 0.16 | 0.21 | 0.05 | 0.20 | 0.18 |
| 4 with thinking | 0.16 | 0.19 | 0.38 | 0.17 | 0.50 |
| 5 Untrained model, agent | 0.18 | 0.20 | 0.18 | 0.17 | 0.20 |
| 5 with thinking | 0.34 | 0.26 | 0.21 | 0.28 | 0.18 |
| 6 Meaning matcher | 0.78 | 0.59 | 0.80 | 0.57 | 0.61 |
| Flag nothing | 0.32 | 0.28 | 0.27 | 0.30 | 0.28 |

### Leaks found by kind

| Kind | Columns | 1 Scan | 2 Rules | 3 LightGBM | 4 Untrained model, one shot | 5 Untrained model, agent | 6 Meaning matcher |
|---|---|---|---|---|---|---|---|
| blank pattern | 19 | 100% | 100% | 100% | 0% | 21% | 100% |
| copy | 15 | 100% | 100% | 100% | 7% | 13% | 100% |
| hindsight wording | 12 | 92% | 67% | 100% | 0% | 25% | 100% |
| id order | 21 | 90% | 100% | 95% | 0% | 14% | 95% |
| late field | 214 | 0% | 23% | 30% | 25% | 38% | 40% |
| original | 141 | 17% | 45% | 46% | 16% | 49% | 48% |

## Plain cases

100 cases on 5 tables. Real columns and published notes only, with no log and no added timing. 28% have no leak. They show 96 different real columns. The scripted expert cannot solve these from its phrase bank, so it has no row.

| System | Cases | Case score | 95% interval | Leaks found | Honest accused | Questions | Flip score | Flip, planted | Flip, original |
|---|---|---|---|---|---|---|---|---|---|
| 1 Scan | 100 | 0.422 | 0.20 to 0.66 | 15% | 1% | all | 0% | - | 0% |
| **2 Rules** | 100 | 0.540 | 0.35 to 0.78 | 25% | 0% | all | 0% | - | 0% |
| 3 LightGBM | 100 | 0.419 | 0.27 to 0.59 | 11% | 0% | all | 0% | - | 0% |
| 4 Untrained model, one shot | 100 | 0.263 | 0.20 to 0.32 | 10% | 6% | 0.0 | 12% | - | 12% |
| 4 with thinking | 100 | 0.499 | 0.35 to 0.68 | 26% | 1% | 0.0 | 0% | - | 0% |
| 5 Untrained model, agent | 100 | 0.265 | 0.17 to 0.36 | 20% | 15% | 10.2 | 0% | - | 0% |
| 5 with thinking | 40 (sample) | 0.350 | 0.25 to 0.45 | 0% | 0% | 8.9 | - | - | - |
| 6 Meaning matcher | 100 | 0.326 | 0.24 to 0.43 | 9% | 1% | all | 0% | - | 0% |
| Flag nothing | 100 | 0.280 | 0.21 to 0.35 | 0% | 0% | 0.0 | 0% | - | 0% |
| Flag everything | 100 | 0.282 | 0.19 to 0.38 | 100% | 100% | 0.0 | 0% | - | 0% |

Best rival on this slice: **Rules**. Rivals 1, 2, 3 and 6 may look at every column without a question limit. They were fitted and chosen on train tables only.

Flip scores rest on 17 original columns in 2 tables, counted once for each pair they appear in.

Model cases without an answer score 0: agent 5 of 100, one-shot thinking 7 of 100, agent thinking 1 of 40. Some were cut off by the limit on answer length (one-shot 300 tokens, agent 300 tokens, one-shot thinking 2500 tokens, agent thinking 2500 tokens).

### Difference from the best rival

| System | Difference | 95% interval |
|---|---|---|
| 1 Scan | -0.119 | -0.33 to +0.02 |
| 3 LightGBM | -0.122 | -0.27 to +0.00 |
| 4 Untrained model, one shot | -0.277 | -0.53 to -0.10 |
| 4 with thinking | -0.042 | -0.12 to +0.05 |
| 5 Untrained model, agent | -0.276 | -0.56 to -0.05 |
| 5 with thinking (same sample) | -0.312 | -0.50 to -0.04 |
| 6 Meaning matcher | -0.214 | -0.51 to -0.01 |

### Does thinking help the untrained model?

The same cases with thinking on and off. Samples were drawn at random. A flip needs both cases of a pair, and the 40-case samples hold too few complete pairs to score it.

| System | Cases | Thinking off | Thinking on | Difference | 95% interval |
|---|---|---|---|---|---|
| one-shot | 100 | 0.263 | 0.499 | +0.235 | +0.07 to +0.43 |
| agent | 40 | 0.326 | 0.350 | +0.024 | -0.07 to +0.10 |

### Case score by table

| System | animal_shelter | garment_teams | online_shoppers | rail_crossings | uk_collisions |
|---|---|---|---|---|---|
| 1 Scan | 0.87 | 0.05 | 0.31 | 0.35 | 0.53 |
| 2 Rules | 1.00 | 0.57 | 0.28 | 0.35 | 0.50 |
| 3 LightGBM | 0.75 | 0.21 | 0.28 | 0.35 | 0.50 |
| 4 Untrained model, one shot | 0.25 | 0.32 | 0.25 | 0.15 | 0.35 |
| 4 with thinking | 0.83 | 0.49 | 0.28 | 0.49 | 0.40 |
| 5 Untrained model, agent | 0.22 | 0.16 | 0.15 | 0.38 | 0.41 |
| 5 with thinking | 0.30 | 0.33 | 0.20 | 0.29 | 0.56 |
| 6 Meaning matcher | 0.25 | 0.53 | 0.28 | 0.35 | 0.22 |
| Flag nothing | 0.25 | 0.15 | 0.25 | 0.35 | 0.40 |

### Leaks found by kind

| Kind | Columns | 1 Scan | 2 Rules | 3 LightGBM | 4 Untrained model, one shot | 4 with thinking | 5 Untrained model, agent | 6 Meaning matcher |
|---|---|---|---|---|---|---|---|---|
| original | 199 | 12% | 23% | 8% | 10% | 26% | 20% | 8% |
| outcome column | 10 | 80% | 70% | 70% | 10% | 30% | 30% | 30% |

### Real columns in the plain training cases

776 training cases use 226 different real columns from 17 tables. No column appears more than 40 times (the cap is 40), and the average is 34.0. 41 columns are honest in some cases and leaking in others, 132 are always honest and 53 always leak.

## Shortcut checks

Original cases:

| Check | AUC | Limit | Result |
|---|---|---|---|
| without the goal, flipping columns | 0.500 | 0.45 to 0.55 | pass |
| note style, position and name length | 0.562 | at most 0.60 | pass |
| planted or real | 0.513 | at most 0.60 | pass |

Plain cases:

| Check | AUC | Limit | Result |
|---|---|---|---|
| without the goal, flipping columns | 0.500 | 0.45 to 0.55 | pass |
| note style, position and name length | 0.730 | at most 0.60 | **fail** |
| planted or real | does not apply | - | nothing is planted in a plain case, so every column is real |

On plain cases the style check gives 0.516 when it learns from train tables and 0.730 when it learns from the other development tables. The published notes of leaking columns are longer in development (119 against 19 characters) but not in train (57 against 69). So nothing trained on train tables can use it there, and real notes cannot be reworded.

The check without the goal rests on only 4 different columns in 2 tables, so it says little.

## How the rivals were chosen

Average case score on train tables that each rival was not fitted on. The highest version of each rival is used.

| Cases | Version | Held-out train score |
|---|---|---|
| original | 1 scan, original | 0.480 |
| original | 2 rules, original | 0.582 |
| original | 3 LightGBM, original | 0.684 |
| original | 6 LightGBM, all-MiniLM-L6-v2, original | 0.699 |
| original | 6 LightGBM, bge-small-en-v1.5, original | 0.701 |
| original | 6 rules, all-MiniLM-L6-v2, original | 0.598 |
| original | 6 rules, bge-small-en-v1.5, original | 0.598 |
| plain | 1 scan, plain only | 0.356 |
| plain | 2 rules, plain only | 0.461 |
| plain | 3 LightGBM, both kinds | 0.379 |
| plain | 3 LightGBM, plain only | 0.381 |
| plain | 6 LightGBM, all-MiniLM-L6-v2, both kinds | 0.419 |
| plain | 6 LightGBM, all-MiniLM-L6-v2, plain only | 0.413 |
| plain | 6 LightGBM, bge-small-en-v1.5, both kinds | 0.461 |
| plain | 6 LightGBM, bge-small-en-v1.5, plain only | 0.477 |
| plain | 6 rules, all-MiniLM-L6-v2, plain only | 0.431 |
| plain | 6 rules, bge-small-en-v1.5, plain only | 0.399 |

## How big a lead locked test A can detect

For the original kind of case, estimated from the spread between train and development tables, for 11 tables with 36 cases each. The lead is one whose 95% interval stays above zero in 8 of 10 repeats. The plan's limit is 0.15.

| Comparison | Tables | Average difference | Spread between tables | Lead needed |
|---|---|---|---|---|
| scan minus rules | 22 | -0.118 | 0.125 | 0.12 |
| LightGBM minus rules | 22 | +0.067 | 0.125 | 0.12 |
| scripted expert minus rules | 22 | +0.406 | 0.126 | 0.12 |
| one-shot minus rules | 5 | -0.472 | 0.180 | 0.17 |
| agent minus rules | 5 | -0.444 | 0.133 | 0.12 |
| agent thinking minus rules | 5 | -0.517 | 0.118 | 0.11 |
| one-shot thinking minus rules | 5 | -0.435 | 0.262 | 0.24 |
| scan minus meaning matcher | 22 | -0.219 | 0.124 | 0.12 |
| rules minus meaning matcher | 22 | -0.101 | 0.125 | 0.12 |
| LightGBM minus meaning matcher | 22 | -0.034 | 0.086 | 0.08 |
| scripted expert minus meaning matcher | 22 | +0.306 | 0.114 | 0.11 |
| one-shot minus meaning matcher | 5 | -0.512 | 0.186 | 0.17 |
| agent minus meaning matcher | 5 | -0.484 | 0.138 | 0.13 |
| agent thinking minus meaning matcher | 5 | -0.566 | 0.151 | 0.14 |
| one-shot thinking minus meaning matcher | 5 | -0.484 | 0.292 | 0.27 |

Language model rows rest on the 5 development tables only, and the thinking rows on a sample of about 8 original cases per table, so those leads are rough. The trained agent's own spread is not known yet.

On test A the agent has to beat every rival, not only the one that is best on development.
