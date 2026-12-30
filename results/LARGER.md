# Larger untrained models on the development cases

Written by `scripts/write_larger_table.py`. For reference only: these models do not have to be beaten. Differences are on the same cases. Intervals are 95% and resample whole tables, so with 5 tables they are rough. A case with no answer scores 0. That happens when the answer limit cuts it off (300 tokens, 2,500 with thinking), when it cannot be read, when an agent breaks the tool format three times, or when the server returns an error. Qwen3-1.7B ran in 8-bit and the larger models in 4-bit, so a gap between models mixes size and number format. The agent with thinking was not run for the larger models.

**All model scores here: 4 at once, laptop.** Run that way, the same case does not always get the same answer, and the intervals do not show it. Final model scores come only from Kaggle: see [KAGGLE.md](KAGGLE.md). The two are never mixed.

## Limits

- **Few different questions on the plain slice.** Its 8 different goals are spread over 5 tables. Animal shelter, garment teams and online shoppers have one goal each, so their cases are close to the same question asked many times.
- **One shot sees less than the best rivals.** The model sees only the goal, names and notes, never logs or value patterns. Rivals 1, 2, 3 and 6 can use the answers of `list_columns`, `column_note`, `filled_when`, `profile` and `strength` for every column. So one shot against a rival compares both the method and the evidence.

## Original cases

Best rival: **meaning matcher**, 0.672 (0.59 to 0.76). Flagging nothing scores 0.290.

| Setting | Model | Cases | Score | 95% interval | No answer | Difference from the best rival | Difference from Qwen3-1.7B |
|---|---|---|---|---|---|---|---|
| one-shot | Qwen3-1.7B (8-bit) | 300 | 0.160 | 0.10 to 0.20 | 0.0% (0) | -0.512 (-0.65 to -0.39) | - |
| one-shot | Qwen3-4B (4-bit) | 300 | 0.193 | 0.15 to 0.24 | 0.0% (0) | -0.479 (-0.59 to -0.39) | +0.033 (-0.02 to +0.08) |
| one-shot | Qwen3-8B (4-bit) | 300 | 0.282 | 0.23 to 0.35 | 0.0% (0) | -0.390 (-0.45 to -0.35) | +0.122 (+0.04 to +0.21) |
| agent | Qwen3-1.7B (8-bit) | 300 | 0.188 | 0.18 to 0.20 | 3.0% (9) | -0.484 (-0.57 to -0.40) | - |
| agent | Qwen3-4B (4-bit) | 300 | 0.248 | 0.22 to 0.27 | 6.7% (20) | -0.424 (-0.51 to -0.35) | +0.060 (+0.04 to +0.09) |
| agent | Qwen3-8B (4-bit) | 300 | 0.331 | 0.29 to 0.38 | 2.0% (6) | -0.341 (-0.43 to -0.25) | +0.143 (+0.11 to +0.18) |
| one-shot thinking | Qwen3-1.7B (8-bit) | 40 | 0.284 | 0.17 to 0.41 | 10.0% (4) | -0.464 (-0.70 to -0.26) | - |
| one-shot thinking | Qwen3-4B (4-bit) | 40 | 0.380 | 0.25 to 0.51 | 15.0% (6) | -0.368 (-0.56 to -0.17) | +0.096 (+0.02 to +0.19) |
| one-shot thinking | Qwen3-8B (4-bit) | 40 | 0.335 | 0.18 to 0.46 | 17.5% (7) | -0.413 (-0.65 to -0.20) | +0.051 (-0.05 to +0.14) |

### Score by table

| Setting | Model | animal_shelter | garment_teams | online_shoppers | rail_crossings | uk_collisions |
|---|---|---|---|---|---|---|
| one-shot | Qwen3-1.7B (8-bit) | 0.16 | 0.21 | 0.05 | 0.20 | 0.18 |
| one-shot | Qwen3-4B (4-bit) | 0.26 | 0.16 | 0.13 | 0.19 | 0.23 |
| one-shot | Qwen3-8B (4-bit) | 0.42 | 0.24 | 0.29 | 0.22 | 0.24 |
| agent | Qwen3-1.7B (8-bit) | 0.18 | 0.20 | 0.18 | 0.17 | 0.20 |
| agent | Qwen3-4B (4-bit) | 0.29 | 0.26 | 0.24 | 0.20 | 0.26 |
| agent | Qwen3-8B (4-bit) | 0.35 | 0.33 | 0.31 | 0.25 | 0.41 |
| one-shot thinking | Qwen3-1.7B (8-bit) | 0.16 | 0.19 | 0.38 | 0.17 | 0.50 |
| one-shot thinking | Qwen3-4B (4-bit) | 0.40 | 0.34 | 0.54 | 0.12 | 0.53 |
| one-shot thinking | Qwen3-8B (4-bit) | 0.39 | 0.08 | 0.36 | 0.25 | 0.55 |
| rival | meaning matcher | 0.78 | 0.59 | 0.80 | 0.57 | 0.61 |
| rival | flag nothing | 0.32 | 0.28 | 0.27 | 0.30 | 0.28 |

### What is behind the scores

| Setting | Model | Score, leak present | Score, no leak | Leaks found | Honest accused | Flip score | Questions | Server errors |
|---|---|---|---|---|---|---|---|---|
| one-shot | Qwen3-1.7B (8-bit) | 0.17 | 0.13 | 18% | 14% | 5% | 0.0 | 0 |
| one-shot | Qwen3-4B (4-bit) | 0.26 | 0.03 | 36% | 33% | 6% | 0.0 | 0 |
| one-shot | Qwen3-8B (4-bit) | 0.40 | 0.00 | 55% | 28% | 12% | 0.0 | 0 |
| agent | Qwen3-1.7B (8-bit) | 0.20 | 0.16 | 39% | 37% | 11% | 9.9 | 6 |
| agent | Qwen3-4B (4-bit) | 0.08 | 0.66 | 11% | 7% | 7% | 10.6 | 1 |
| agent | Qwen3-8B (4-bit) | 0.14 | 0.79 | 16% | 6% | 5% | 11.2 | 4 |
| one-shot thinking | Qwen3-1.7B (8-bit) | 0.42 | 0.00 | 46% | 16% | - | 0.0 | 0 |
| one-shot thinking | Qwen3-4B (4-bit) | 0.45 | 0.23 | 47% | 15% | - | 0.0 | 0 |
| one-shot thinking | Qwen3-8B (4-bit) | 0.50 | 0.00 | 54% | 15% | - | 0.0 | 0 |

## Plain cases

Best rival: **rules**, 0.540 (0.35 to 0.78). Flagging nothing scores 0.280.

| Setting | Model | Cases | Score | 95% interval | No answer | Difference from the best rival | Difference from Qwen3-1.7B |
|---|---|---|---|---|---|---|---|
| one-shot | Qwen3-1.7B (8-bit) | 100 | 0.263 | 0.20 to 0.32 | 0.0% (0) | -0.277 (-0.53 to -0.10) | - |
| one-shot | Qwen3-4B (4-bit) | 100 | 0.290 | 0.12 to 0.50 | 0.0% (0) | -0.251 (-0.31 to -0.19) | +0.026 (-0.12 to +0.24) |
| one-shot | Qwen3-8B (4-bit) | 100 | 0.467 | 0.28 to 0.72 | 0.0% (0) | -0.074 (-0.18 to -0.01) | +0.203 (+0.02 to +0.46) |
| agent | Qwen3-1.7B (8-bit) | 100 | 0.265 | 0.17 to 0.36 | 5.0% (5) | -0.276 (-0.56 to -0.05) | - |
| agent | Qwen3-4B (4-bit) | 100 | 0.235 | 0.14 to 0.33 | 10.0% (10) | -0.305 (-0.60 to -0.05) | -0.030 (-0.08 to +0.03) |
| agent | Qwen3-8B (4-bit) | 100 | 0.280 | 0.21 to 0.36 | 0.0% (0) | -0.260 (-0.54 to -0.03) | +0.015 (-0.02 to +0.06) |
| one-shot thinking | Qwen3-1.7B (8-bit) | 100 | 0.499 | 0.35 to 0.68 | 7.0% (7) | -0.042 (-0.12 to +0.05) | - |
| one-shot thinking | Qwen3-4B (4-bit) | 100 | 0.657 | 0.42 to 0.89 | 20.0% (20) | +0.117 (-0.01 to +0.28) | +0.158 (+0.02 to +0.35) |
| one-shot thinking | Qwen3-8B (4-bit) | 100 | 0.777 | 0.62 to 0.94 | 7.0% (7) | +0.237 (+0.08 to +0.40) | +0.279 (+0.15 to +0.42) |

### Score by table

| Setting | Model | animal_shelter | garment_teams | online_shoppers | rail_crossings | uk_collisions |
|---|---|---|---|---|---|---|
| one-shot | Qwen3-1.7B (8-bit) | 0.25 | 0.32 | 0.25 | 0.15 | 0.35 |
| one-shot | Qwen3-4B (4-bit) | 0.67 | 0.24 | 0.06 | 0.13 | 0.35 |
| one-shot | Qwen3-8B (4-bit) | 0.95 | 0.29 | 0.25 | 0.35 | 0.50 |
| agent | Qwen3-1.7B (8-bit) | 0.22 | 0.16 | 0.15 | 0.38 | 0.41 |
| agent | Qwen3-4B (4-bit) | 0.20 | 0.05 | 0.23 | 0.35 | 0.35 |
| agent | Qwen3-8B (4-bit) | 0.25 | 0.15 | 0.25 | 0.35 | 0.40 |
| one-shot thinking | Qwen3-1.7B (8-bit) | 0.83 | 0.49 | 0.28 | 0.49 | 0.40 |
| one-shot thinking | Qwen3-4B (4-bit) | 1.00 | 1.00 | 0.39 | 0.45 | 0.45 |
| one-shot thinking | Qwen3-8B (4-bit) | 1.00 | 1.00 | 0.70 | 0.65 | 0.54 |
| rival | rules | 1.00 | 0.57 | 0.28 | 0.35 | 0.50 |
| rival | flag nothing | 0.25 | 0.15 | 0.25 | 0.35 | 0.40 |

### What is behind the scores

| Setting | Model | Score, leak present | Score, no leak | Leaks found | Honest accused | Flip score | Questions | Server errors |
|---|---|---|---|---|---|---|---|---|
| one-shot | Qwen3-1.7B (8-bit) | 0.07 | 0.75 | 10% | 6% | 12% | 0.0 | 0 |
| one-shot | Qwen3-4B (4-bit) | 0.19 | 0.54 | 22% | 24% | 0% | 0.0 | 0 |
| one-shot | Qwen3-8B (4-bit) | 0.36 | 0.75 | 29% | 6% | 0% | 0.0 | 0 |
| agent | Qwen3-1.7B (8-bit) | 0.12 | 0.64 | 20% | 15% | 0% | 10.2 | 5 |
| agent | Qwen3-4B (4-bit) | 0.01 | 0.82 | 1% | 1% | 0% | 12.1 | 0 |
| agent | Qwen3-8B (4-bit) | 0.00 | 1.00 | 0% | 0% | 0% | 11.7 | 0 |
| one-shot thinking | Qwen3-1.7B (8-bit) | 0.30 | 1.00 | 26% | 1% | 0% | 0.0 | 0 |
| one-shot thinking | Qwen3-4B (4-bit) | 0.62 | 0.75 | 55% | 4% | 41% | 0.0 | 0 |
| one-shot thinking | Qwen3-8B (4-bit) | 0.72 | 0.93 | 70% | 1% | 24% | 0.0 | 0 |

### Without animal shelter and garment teams

The other 60 plain cases, on 3 tables. With so few tables the intervals say little.

| Setting | Model | Score | 95% interval | Difference from rules (best on all plain cases) | Difference from scan (best on these) |
|---|---|---|---|---|---|
| one-shot | Qwen3-1.7B (8-bit) | 0.250 | 0.15 to 0.35 | -0.126 (-0.20 to -0.03) | -0.146 (-0.20 to -0.06) |
| one-shot | Qwen3-4B (4-bit) | 0.180 | 0.06 to 0.35 | -0.197 (-0.22 to -0.15) | -0.216 (-0.25 to -0.17) |
| one-shot | Qwen3-8B (4-bit) | 0.366 | 0.25 to 0.50 | -0.010 (-0.03 to +0.00) | -0.030 (-0.06 to -0.00) |
| agent | Qwen3-1.7B (8-bit) | 0.314 | 0.15 to 0.41 | -0.062 (-0.13 to +0.03) | -0.082 (-0.17 to +0.03) |
| agent | Qwen3-4B (4-bit) | 0.308 | 0.23 to 0.35 | -0.068 (-0.15 to +0.00) | -0.088 (-0.17 to +0.00) |
| agent | Qwen3-8B (4-bit) | 0.333 | 0.25 to 0.40 | -0.043 (-0.10 to +0.00) | -0.063 (-0.12 to +0.00) |
| one-shot thinking | Qwen3-1.7B (8-bit) | 0.391 | 0.28 to 0.49 | +0.015 (-0.10 to +0.14) | -0.005 (-0.12 to +0.14) |
| one-shot thinking | Qwen3-4B (4-bit) | 0.428 | 0.39 to 0.45 | +0.052 (-0.05 to +0.11) | +0.032 (-0.08 to +0.10) |
| one-shot thinking | Qwen3-8B (4-bit) | 0.629 | 0.54 to 0.70 | +0.253 (+0.04 to +0.42) | +0.233 (+0.02 to +0.38) |
| rival | rules | 0.376 | 0.28 to 0.50 | - | -0.020 (-0.03 to +0.00) |
| rival | scan | 0.396 | 0.31 to 0.53 | +0.020 (+0.00 to +0.03) | - |
| rival | flag nothing | 0.333 | 0.25 to 0.40 | -0.043 (-0.10 to +0.00) | -0.063 (-0.12 to +0.00) |

## Diagnosis: one shot with all evidence

The model gets the goal and what five tools answer for every column, with thinking on, on 40 original cases. This setting was added after the results above were seen. It is for diagnosis only. On these cases meaning matcher scores 0.748 and flagging nothing scores 0.325.

| Model | Evidence | Score | 95% interval | No answer | Honest accused | Difference from the best rival | Difference from names and notes only |
|---|---|---|---|---|---|---|---|
| Qwen3-4B (4-bit) | names and notes | 0.380 | 0.25 to 0.51 | 15.0% (6) | 15% | -0.368 (-0.56 to -0.17) | - |
| Qwen3-4B (4-bit) | all evidence | 0.350 | 0.26 to 0.47 | 37.5% (15) | 9% | -0.398 (-0.48 to -0.32) | -0.030 (-0.17 to +0.10) |
| Qwen3-8B (4-bit) | names and notes | 0.335 | 0.18 to 0.46 | 17.5% (7) | 15% | -0.413 (-0.65 to -0.20) | - |
| Qwen3-8B (4-bit) | all evidence | 0.416 | 0.28 to 0.55 | 27.5% (11) | 8% | -0.332 (-0.56 to -0.14) | +0.080 (-0.04 to +0.21) |

### Leaks found by kind

| Kind | Columns | Qwen3-4B, names and notes | Qwen3-4B, all evidence | Qwen3-8B, names and notes | Qwen3-8B, all evidence |
|---|---|---|---|---|---|
| blank pattern | 4 | 25% | 0% | 50% | 25% |
| copy | 2 | 0% | 0% | 0% | 0% |
| hindsight wording | 1 | 100% | 100% | 0% | 0% |
| id order | 5 | 0% | 0% | 0% | 0% |
| late field | 33 | 58% | 70% | 64% | 64% |
| original | 12 | 50% | 25% | 67% | 58% |
| **all** | 57 | 47% | 47% | 54% | 51% |

### Score by table

| Model | Evidence | animal_shelter | garment_teams | online_shoppers | rail_crossings | uk_collisions |
|---|---|---|---|---|---|---|
| Qwen3-4B (4-bit) | names and notes | 0.40 | 0.34 | 0.54 | 0.12 | 0.53 |
| Qwen3-4B (4-bit) | all evidence | 0.55 | 0.39 | 0.41 | 0.20 | 0.26 |
| Qwen3-8B (4-bit) | names and notes | 0.39 | 0.08 | 0.36 | 0.25 | 0.55 |
| Qwen3-8B (4-bit) | all evidence | 0.43 | 0.22 | 0.69 | 0.27 | 0.43 |
