# Untrained models with thinking, scored on Kaggle

Written by `scripts/write_kaggle_table.py`. Development cases only. Two T4 cards, one case at a time on each, llama.cpp b13721 built for CUDA, temperature 0. The 9 of 9 pilot cases that ran again in the full run gave the same words. Intervals are 95% and resample whole tables, so with 5 tables they are rough.

The two limits come from the same runs: at 2,500 tokens, a longer answer counts as no answer. A case with no answer scores 0. **The old laptop scores ran 4 at once, which does not give the same answers twice. They are shown for reference and are never mixed with these.**

## Original cases

40 cases. On these cases the best rival, **meaning matcher**, scores 0.748 and flagging nothing scores 0.325.

| Model | Evidence | Limit | Score | 95% interval | Cut off | Difference from the best rival | Old score: 4 at once, laptop, 2,500 | Old cut off |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B (8-bit) | names and notes | 6,480 | **0.357** | 0.30 to 0.45 | 0 (0%) | -0.391 (-0.53 to -0.23) |  |  |
| Qwen3-1.7B (8-bit) | names and notes | 2,500 | 0.357 | 0.30 to 0.45 | 3 (8%) | -0.391 (-0.53 to -0.23) | 0.284 | 4 |
| Qwen3-4B (4-bit) | names and notes | 6,480 | **0.406** | 0.25 to 0.56 | 0 (0%) | -0.342 (-0.58 to -0.12) |  |  |
| Qwen3-4B (4-bit) | names and notes | 2,500 | 0.377 | 0.23 to 0.52 | 3 (8%) | -0.371 (-0.59 to -0.15) | 0.380 | 6 |
| Qwen3-8B (4-bit) | names and notes | 6,480 | **0.418** | 0.25 to 0.56 | 2 (5%) | -0.330 (-0.57 to -0.14) |  |  |
| Qwen3-8B (4-bit) | names and notes | 2,500 | 0.393 | 0.25 to 0.53 | 3 (8%) | -0.355 (-0.59 to -0.18) | 0.335 | 7 |
| Qwen3-4B (4-bit) | all evidence | 6,480 | **0.488** | 0.44 to 0.54 | 4 (10%) | -0.260 (-0.41 to -0.13) |  |  |
| Qwen3-4B (4-bit) | all evidence | 2,500 | 0.395 | 0.34 to 0.46 | 12 (30%) | -0.353 (-0.46 to -0.23) | 0.350 | 15 |
| Qwen3-8B (4-bit) | all evidence | 6,480 | **0.466** | 0.38 to 0.56 | 2 (5%) | -0.282 (-0.46 to -0.10) |  |  |
| Qwen3-8B (4-bit) | all evidence | 2,500 | 0.394 | 0.29 to 0.49 | 8 (20%) | -0.354 (-0.53 to -0.23) | 0.416 | 11 |

### What the limit alone changes

The same runs, scored at both limits. Only answers longer than 2,500 tokens differ.

| Model | Evidence | Longer than 2,500 | Of these, finished by 6,480 | Average score of all the longer answers | Change in score |
|---|---|---|---|---|---|
| Qwen3-1.7B (8-bit) | names and notes | 3 | 3 | 0.000 | +0.000 (+0.00 to +0.00) |
| Qwen3-4B (4-bit) | names and notes | 3 | 3 | 0.389 | +0.029 (+0.00 to +0.08) |
| Qwen3-8B (4-bit) | names and notes | 3 | 1 | 0.333 | +0.025 (+0.00 to +0.07) |
| Qwen3-4B (4-bit) | all evidence | 12 | 8 | 0.312 | +0.093 (+0.03 to +0.14) |
| Qwen3-8B (4-bit) | all evidence | 8 | 6 | 0.359 | +0.072 (+0.01 to +0.16) |

### What is behind the scores

| Model | Evidence | Limit | Leaks found | Honest accused | Score, leak present | Score, no leak | Flipping columns right in both halves | Unreadable answers |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B (8-bit) | names and notes | 6,480 | 42% | 13% | 0.45 | 0.15 | 0 of 3 | 0 |
| Qwen3-1.7B (8-bit) | names and notes | 2,500 | 42% | 12% | 0.45 | 0.15 | 0 of 3 | 0 |
| Qwen3-4B (4-bit) | names and notes | 6,480 | 51% | 16% | 0.53 | 0.15 | 2 of 3 | 0 |
| Qwen3-4B (4-bit) | names and notes | 2,500 | 47% | 16% | 0.48 | 0.15 | 2 of 3 | 0 |
| Qwen3-8B (4-bit) | names and notes | 6,480 | 60% | 16% | 0.55 | 0.15 | 1 of 3 | 0 |
| Qwen3-8B (4-bit) | names and notes | 2,500 | 60% | 16% | 0.55 | 0.08 | 1 of 3 | 0 |
| Qwen3-4B (4-bit) | all evidence | 6,480 | 53% | 11% | 0.50 | 0.46 | 3 of 3 | 0 |
| Qwen3-4B (4-bit) | all evidence | 2,500 | 40% | 4% | 0.40 | 0.38 | 0 of 3 | 0 |
| Qwen3-8B (4-bit) | all evidence | 6,480 | 72% | 15% | 0.58 | 0.23 | 1 of 3 | 0 |
| Qwen3-8B (4-bit) | all evidence | 2,500 | 54% | 11% | 0.47 | 0.23 | 1 of 3 | 0 |

### Leaks found by kind, 6,480 tokens

| Kind | Columns | Qwen3-1.7B, names and notes | Qwen3-4B, names and notes | Qwen3-8B, names and notes | Qwen3-4B, all evidence | Qwen3-8B, all evidence |
|---|---|---|---|---|---|---|
| blank pattern | 4 | 25% | 50% | 50% | 25% | 50% |
| copy | 2 | 0% | 0% | 0% | 0% | 0% |
| hindsight wording | 1 | 100% | 100% | 0% | 100% | 100% |
| id order | 5 | 0% | 0% | 0% | 0% | 0% |
| late field | 33 | 52% | 64% | 73% | 70% | 91% |
| original | 12 | 42% | 42% | 67% | 42% | 67% |

### Score by table, 6,480 tokens

| Model | Evidence | animal_shelter | garment_teams | online_shoppers | rail_crossings | uk_collisions |
|---|---|---|---|---|---|---|
| Qwen3-1.7B (8-bit) | names and notes | 0.37 | 0.34 | 0.32 | 0.26 | 0.52 |
| Qwen3-4B (4-bit) | names and notes | 0.50 | 0.17 | 0.54 | 0.21 | 0.60 |
| Qwen3-8B (4-bit) | names and notes | 0.54 | 0.15 | 0.58 | 0.25 | 0.55 |
| Qwen3-4B (4-bit) | all evidence | 0.47 | 0.47 | 0.56 | 0.41 | 0.54 |
| Qwen3-8B (4-bit) | all evidence | 0.50 | 0.36 | 0.53 | 0.33 | 0.61 |

## Plain cases

100 cases. On these cases the best rival, **rules**, scores 0.540 and flagging nothing scores 0.280.

| Model | Evidence | Limit | Score | 95% interval | Cut off | Difference from the best rival | Old score: 4 at once, laptop, 2,500 | Old cut off |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B (8-bit) | names and notes | 6,480 | **0.522** | 0.42 to 0.64 | 0 (0%) | -0.019 (-0.19 to +0.17) |  |  |
| Qwen3-1.7B (8-bit) | names and notes | 2,500 | 0.474 | 0.36 to 0.61 | 8 (8%) | -0.066 (-0.21 to +0.08) | 0.499 | 7 |
| Qwen3-4B (4-bit) | names and notes | 6,480 | **0.746** | 0.56 to 0.93 | 10 (10%) | +0.205 (+0.09 to +0.31) |  |  |
| Qwen3-4B (4-bit) | names and notes | 2,500 | 0.689 | 0.46 to 0.91 | 18 (18%) | +0.148 (+0.05 to +0.27) | 0.657 | 20 |
| Qwen3-8B (4-bit) | names and notes | 6,480 | **0.838** | 0.69 to 0.99 | 1 (1%) | +0.298 (+0.11 to +0.51) |  |  |
| Qwen3-8B (4-bit) | names and notes | 2,500 | 0.798 | 0.65 to 0.95 | 7 (7%) | +0.258 (+0.11 to +0.41) | 0.777 | 7 |

### What the limit alone changes

The same runs, scored at both limits. Only answers longer than 2,500 tokens differ.

| Model | Evidence | Longer than 2,500 | Of these, finished by 6,480 | Average score of all the longer answers | Change in score |
|---|---|---|---|---|---|
| Qwen3-1.7B (8-bit) | names and notes | 8 | 8 | 0.594 | +0.048 (+0.01 to +0.08) |
| Qwen3-4B (4-bit) | names and notes | 18 | 8 | 0.316 | +0.057 (+0.02 to +0.10) |
| Qwen3-8B (4-bit) | names and notes | 7 | 6 | 0.571 | +0.040 (+0.00 to +0.12) |

### What is behind the scores

| Model | Evidence | Limit | Leaks found | Honest accused | Score, leak present | Score, no leak | Flipping columns right in both halves | Unreadable answers |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B (8-bit) | names and notes | 6,480 | 31% | 1% | 0.34 | 1.00 | 0 of 17 | 0 |
| Qwen3-1.7B (8-bit) | names and notes | 2,500 | 25% | 1% | 0.28 | 0.96 | 0 of 17 | 0 |
| Qwen3-4B (4-bit) | names and notes | 6,480 | 62% | 5% | 0.69 | 0.89 | 12 of 17 | 0 |
| Qwen3-4B (4-bit) | names and notes | 2,500 | 55% | 3% | 0.62 | 0.86 | 6 of 17 | 0 |
| Qwen3-8B (4-bit) | names and notes | 6,480 | 81% | 2% | 0.79 | 0.96 | 4 of 17 | 0 |
| Qwen3-8B (4-bit) | names and notes | 2,500 | 71% | 1% | 0.73 | 0.96 | 4 of 17 | 0 |

### Leaks found by kind, 6,480 tokens

| Kind | Columns | Qwen3-1.7B, names and notes | Qwen3-4B, names and notes | Qwen3-8B, names and notes |
|---|---|---|---|---|
| original | 199 | 30% | 63% | 82% |
| outcome column | 10 | 40% | 50% | 60% |

### Score by table, 6,480 tokens

| Model | Evidence | animal_shelter | garment_teams | online_shoppers | rail_crossings | uk_collisions |
|---|---|---|---|---|---|---|
| Qwen3-1.7B (8-bit) | names and notes | 0.72 | 0.43 | 0.42 | 0.63 | 0.42 |
| Qwen3-4B (4-bit) | names and notes | 1.00 | 0.95 | 0.47 | 0.56 | 0.75 |
| Qwen3-8B (4-bit) | names and notes | 1.00 | 1.00 | 0.95 | 0.61 | 0.64 |
