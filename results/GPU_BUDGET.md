# Training test and GPU budget

Written by `scripts/write_gpu_budget.py` from `results/training_test.json`.

## What was measured

One Tesla T4 card with 14.6 GB, `Qwen/Qwen3-1.7B` at revision `70d244cc86cc`, LoRA in fp32 on fp16 weights. torch 2.11.0+cu130, trl 1.17.1, transformers 5.27.1, peft 0.22.0, accelerate 1.16.0, datasets 5.2.0. Both kinds of case were used, 40% of them plain.

| | Worked examples | Reinforcement learning |
|---|---|---|
| Steps | 30 | 4 |
| One step | 4 examples | 2 cases, 4 tries each |
| Time for a step | 8.3 s | 143 s usual, 628 s slowest |
| Speed | 29 examples a minute | 3.3 investigations a minute |
| Peak memory | 6.5 GB | 11.6 GB |
| NaN or infinite weights | none | none |
| Loss, first to last | 1.27 to 0.06 | not meaningful over so few steps |

Scoring takes 14 s per case. The 20 development cases scored 0.28 on original and 0.20 on plain cases after 30 steps. That only shows that the machinery works. It is not a result.

## Save, reload and score in a new session

| Model | Cases | Every word identical | Same answer |
|---|---|---|---|
| after worked examples | 20 | 20 | 20 |
| after reinforcement learning | 20 | 20 | 20 |

## Hours used so far

Kaggle counts the hours of a session, which has two T4 cards.

| What | Hours used | How |
|---|---|---|
| 3: training test | 0.73 | two sessions |
| Untrained models, 500 thinking cases | 3.02 | failed start 0.02 h, all cases 2.33 h, pilot 0.66 h. Approved apart, up to 10 h |
| Untrained models, timing set | 2.77 | 528 answers, 3 models. Approved apart, up to 4 h |
| **Used so far** | **6.52** |  |

## Hours planned for the training route

None of these hours has been used. Training is on hold.

| Milestone | Hours planned | How |
|---|---|---|
| 4: worked examples | 5.4 | 2 settings, each 1,940 examples x 3 passes (1.9 h) and 400 development cases (0.9 h) |
| 5: reinforcement learning | up to 10 | about 3,615 investigations at the usual speed, 1,960 if slow steps stay as common as in the test |
| 6: locked tests | 2.4 or more | 548 cases for the final model and the Milestone 4 model. Qwen3-8B on these cases is not planned in and comes on top. The untrained rivals can run on the laptop |
| **Planned** | **about 17.8** |  |

## Does the plan fit?

**No. The plan no longer fits the 20-hour cap.** 6.5 hours are used and about 17.8 are planned, which makes about 24. Under the cap, 13.5 hours are left, about 4 too few. Before any training starts, the plan has to shrink or the cap has to change.

## Assumed, not measured

- Two cards do the work of 1.8. The test used one.
- 3 passes over the worked examples and 2 settings.
- 1,940 worked examples: the cap allows 776 plain ones, and they should be about 40%.
- The time Kaggle needs to start a session and install packages is not included.
