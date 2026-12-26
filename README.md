# Target Leakage Agent

**Can a small language model learn to investigate a table, find the leaking columns, and leave honest strong columns alone?**

Target leakage is when a column in the training data gives away the answer because it was only filled in after the outcome, such as `recovery_fee` when predicting loan default. The model looks excellent in testing and fails in real use.

The agent gets a table, a goal and a **prediction moment** ("on the day the loan is approved, predict whether it will default"). It asks questions about the columns, under a limit, then names the ones that leak. The same column can be honest in one case and a leak in another, depending on the prediction moment.

## Status

**Results are pending.** Only the project setup exists so far. No cases have been built and no model has been trained.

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

## Files

| Path | Contents |
|---|---|
| [DECISIONS.md](DECISIONS.md) | rules and limits, fixed before the results are known |
| [DATA.md](DATA.md) | every dataset and model used, with its source and licence |
| `src/` | the code |
| `scripts/` | scripts that build data, run experiments and make tables |
| `configs/` | settings for each run |
| `notebooks/` | Kaggle notebooks |
| `results/` | saved results that the README numbers are read from |
| `tests/` | tests |

## Licence

The code is under the [MIT licence](LICENSE). Datasets and models keep their own licences, listed in [DATA.md](DATA.md).
