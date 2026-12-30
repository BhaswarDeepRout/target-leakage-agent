<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-target-leakage-agent-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-target-leakage-agent-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-target-leakage-agent-dark.svg">
  <img src="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-target-leakage-agent-light.svg" width="100%" alt="Target Leakage Agent: Can a small language model learn to find columns that leak the answer?">
</picture>

**Can a small language model notice that the same column is honest at one moment and a leak at another?**

Target leakage is when a column in the training data gives away the answer because it was only filled in after the outcome, such as `recovery_fee` when predicting loan default. The model looks excellent in testing and fails in real use. Whether a column leaks depends on the **prediction moment**: what is already known when the prediction is made.

<!-- results: written by scripts/write_readme.py -->

**Example from the timing set.** In San Francisco's building permits, the column `approved_date` has the note "Date permit was approved". The goal is to predict whether the permitted work is completed.

| Time of prediction | `approved_date` is |
|---|---|
| on the day the permit application is filed | **a leak**: nobody knows it yet |
| on the day the permit is approved | **honest**: it is already filled in |

The name and note are the same both times. Only the moment changes. This is one of the easier columns: Qwen3-8B got both halves right in 5 of 5 pairs and Qwen3-4B in 3 of 5.

## Interim result: the timing set

**Often, but not reliably.** The timing set has 88 pairs of cases from 11 public tables, with 41 real columns that flip like the one above. A column counts only if the answer is right at **both** moments. Guessing at random scores at most 25%.

| Who | Right at both moments | 95% interval |
|---|---|---|
| Qwen3-8B (4-bit), untrained | **69%** | 52% to 83% |
| Qwen3-4B (4-bit), untrained | **64%** | 46% to 81% |
| Qwen3-1.7B (8-bit), untrained | **44%** | 31% to 58% |
| LightGBM | 15% | 2% to 30% |
| meaning matcher | 14% | 2% to 28% |
| simple rules | 0% | 0% to 0% |
| single-column scan | 0% | 0% to 0% |

There is no clear winner between the two larger models: 4B minus 8B is -5 points (-14 to +4). The usual mistake is a missed leak. Qwen3-8B missed 24% of the flipping columns when they were leaks and accused 7% of them when they were honest.

**What this does not show:**

- **The models are untrained.** They are the Qwen3 files as published, and nothing was trained for this result.
- **There are only 11 tables**, so the intervals are rough, and 2 of the tables have a single flipping column.
- **The answer key is our own reading** of when each column is filled in. For Montgomery's housing table the labels are debatable: we say the inspector fills in five of its columns, and the two larger models treat them as part of the complaint. We keep our labels.
- **The tables are public**, so the models may have read about them before.

All tables, columns and mistakes: [results/TIMING.md](results/TIMING.md).

## Development scores

Development cases were used while building the project. A case scores 1 when the named columns are exactly right and 0 when none of the leaks is found, with part of a point in between. In a case without a leak, any accused column gives 0. The same untrained models answer from names and notes, and are compared with the best of the simpler systems on the same cases.

| Cases | Who | Score | 95% interval | Difference from the best rival |
|---|---|---|---|---|
| 40 with planted leaks | Qwen3-8B (4-bit) | 0.42 | 0.25 to 0.56 | **loses:** -0.33 (-0.57 to -0.14) |
| 40 with planted leaks | Qwen3-4B (4-bit) | 0.41 | 0.25 to 0.56 | **loses:** -0.34 (-0.58 to -0.12) |
| 40 with planted leaks | Qwen3-1.7B (8-bit) | 0.36 | 0.30 to 0.45 | **loses:** -0.39 (-0.53 to -0.23) |
| 40 with planted leaks | best rival: meaning matcher | 0.75 |  |  |
| 100 real columns only | Qwen3-8B (4-bit) | 0.84 | 0.69 to 0.99 | +0.30 (+0.11 to +0.51) |
| 100 real columns only | Qwen3-4B (4-bit) | 0.75 | 0.56 to 0.93 | +0.21 (+0.09 to +0.31) |
| 100 real columns only | Qwen3-1.7B (8-bit) | 0.52 | 0.42 to 0.64 | **loses:** -0.02 (-0.19 to +0.17) |
| 100 real columns only | best rival: rules | 0.54 |  |  |

**With planted leaks, every model loses clearly to the best rival.** That rival also reads logs and value patterns, which the models did not see here. The larger models still lost when they were given the same evidence. On real columns, Qwen3-1.7B is slightly behind the best rival, with an interval that includes 0, and the two larger models are ahead. There are only 5 development tables. Details: [results/KAGGLE.md](results/KAGGLE.md) and [results/RIVALS.md](results/RIVALS.md).

<!-- end of results -->

## Status

- **Both locked tests are unopened.** No model and no rival has been scored on them.
- **Training is on hold.** The first plan was to train a small model to investigate a table with tools. Only a short test of the training setup has run, and nothing from it is used here.
- **The main result is still to come.** The timing set is an interim result, built from tables that were set aside for training.
- The training plan no longer fits its GPU budget: [results/GPU_BUDGET.md](results/GPU_BUDGET.md).

The rules for building cases, the data splits and the definition of success are in [DECISIONS.md](DECISIONS.md). Each was written before the result it decides, and later changes are logged with their dates. [EXAMPLE_CASES.md](EXAMPLE_CASES.md) shows six full cases.

## Try it on a table

```powershell
.\.venv\Scripts\python.exe -m leakagent audit examples/loans.csv --target defaulted --moment "the day the loan is approved" --notes examples/loans_notes.csv
```

The tool asks the untrained Qwen3-8B once and prints each suspect column with a reason. Everything runs on your own computer, and the model sees only column names and notes, never the values. A table takes a few minutes on a laptop.

- **The reasons come from the model and may be wrong.** They are sentences picked from its thinking.
- **A clean report does not prove that the table is clean.** The model misses leaks more often than it accuses honest columns.
- If the answer is cut off or unreadable, the tool says that there is no answer.
- Notes can steer the model. The tool cleans them and warns about text that reads like an order, but it cannot catch every trick.
- `--notes` is optional: a CSV file with the headers `column` and `note`. Tables must be UTF-8 CSV files with commas.
- It needs Windows, the model file and llama.cpp from [DATA.md](DATA.md), in the subfolders `llm` and `llm/vulkan` of the folder named by `LEAKDATA` (without it, `leakdata` in your home folder). It stops at 20% battery.

[examples/loans_output.txt](examples/loans_output.txt) shows the full output for a made-up loan table. That is a demonstration, not a result.

## Setup

Needs Python 3.12. In PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pytest
```

Set `PYTHONUTF8=1` for every run. PyTorch is the CPU build. Raw data and model weights are not stored in this repository.

To rebuild the tables, run `scripts/fetch_tables.py`. It saves them outside the repository, in the folder named by `LEAKDATA`. The tables made on Kaggle come from `notebooks/strip_private_columns.py`.

## Files

| Path | Contents |
|---|---|
| [DECISIONS.md](DECISIONS.md) | rules and limits, fixed before the results are known |
| [DATA.md](DATA.md) | every dataset and model used, with its source and licence |
| [TEST_B_LABELS.md](TEST_B_LABELS.md) | every column of the real test tables, with its label and source text |
| `src/` | the code, with the command-line tool in `src/leakagent/audit.py` |
| `examples/` | a small made-up loan table to try the tool on, and what it printed |
| `scripts/` | scripts that build data, run experiments and make tables |
| `configs/` | settings for each run |
| `notebooks/` | Kaggle notebooks |
| `results/` | saved results that the README numbers are read from |
| `tests/` | tests |

## Licence

The code is under the [MIT licence](LICENSE). Datasets, models and the source descriptions quoted in `configs/` keep their own licences, listed in [DATA.md](DATA.md).
