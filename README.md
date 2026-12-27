<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-target-leakage-agent-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-target-leakage-agent-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-target-leakage-agent-dark.svg">
  <img src="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-target-leakage-agent-light.svg" width="100%" alt="Target Leakage Agent: Can a small language model learn to find columns that leak the answer?">
</picture>

**Can a small language model learn to investigate a table, find the leaking columns, and leave honest strong columns alone?**

Target leakage is when a column in the training data gives away the answer because it was only filled in after the outcome, such as `recovery_fee` when predicting loan default. The model looks excellent in testing and fails in real use.

The agent gets a table, a goal and a **prediction moment** ("on the day the loan is approved, predict whether it will default"). It asks questions about the columns, under a limit, then names the ones that leak. The same column can be honest in one case and a leak in another, depending on the prediction moment.

## Status

**The main result is pending: no model has been trained yet.** The real tables are collected, each column has been placed on its timeline from the source documentation, and the training and development cases are built. There are two kinds: cases with planted columns, notes about timing and logs, and **plain cases** with real columns and published notes only, which look like the real test tables. The systems the agent must beat have been scored on the development cases only. Both locked tests are unopened.

- [results/RIVALS.md](results/RIVALS.md): scores with intervals, shortcut checks, and how big a lead locked test A can detect
- [EXAMPLE_CASES.md](EXAMPLE_CASES.md): six full cases, three of each kind
- [results/GPU_BUDGET.md](results/GPU_BUDGET.md): the training test on a Kaggle T4, and the time it says the training will need

The rules for building cases, the data splits, the systems the agent must beat and the definition of success were written down before any result. They are in [DECISIONS.md](DECISIONS.md).

## Setup

Needs Python 3.12. In PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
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
| `src/` | the code |
| `scripts/` | scripts that build data, run experiments and make tables |
| `configs/` | settings for each run |
| `notebooks/` | Kaggle notebooks |
| `results/` | saved results that the README numbers are read from |
| `tests/` | tests |

## Licence

The code is under the [MIT licence](LICENSE). Datasets, models and the source descriptions quoted in `configs/` keep their own licences, listed in [DATA.md](DATA.md).
