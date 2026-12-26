# Decisions

Rules and limits are written here before the result they affect is known. Later changes are added to the change log at the end, with a date and a reason. Nothing above the log is edited silently.

**Fixed on 26 December 2026**, before any table was collected, case built or model trained.

## Known before the start

A small pilot on 26 December 2026 scored single columns by AUC on four public tables: hotel bookings, Titanic, bank marketing and standard telco churn. These are also candidates for locked test B. No agent was run on them. Test B will be reported with and without these four tables. The pilot's leak labels were set by the planner.

## How a case works

### The timeline rule decides every label

Each base table gets a **timeline card**: the ordered stages of its real process, and the stage at which each column is filled in.

```
loan table:  1 application -> 2 approval -> 3 repayment -> 4 outcome known
income          stage 1
interest_rate   stage 2
late_payments   stage 3
recovery_fee    stage 4
```

A case picks a prediction moment. **A column leaks if it is filled in after that moment.** With the moment at approval, `late_payments` leaks. With the moment during repayment, it is honest.

- Cards are written from the table's own documentation, with the source noted.
- If a column's stage is not clear, leave that column out of every case. Do not guess.
- The one exception to the timeline rule is an ID or row-order leak, described below. Label it separately.

### What gets planted

Plant new columns into real public tables, using names and values that fit the subject.

| Kind of leak | Example |
|---|---|
| Late field | `recovery_fee`, filled in after default |
| Disguised copy | a code or banded version of the outcome |
| Blank pattern | blank unless the outcome happened |
| Hindsight wording | a text note written after the outcome is known |
| ID or row order | ID ranges that differ by outcome because of how the file was put together |
| **Future total** | a count that runs past the prediction moment. **Never used in training. Kept for the test.** |

For every planted leak, plant a decoy that is honest:

- a strong honest predictor
- an honest column with a suspicious name (`final_grade_last_year`)
- an honest column that is often blank for a harmless reason

Also leave about 30% of cases with **no leak at all**, where the right answer is "none".

### Paired cases

At least half of all cases come in pairs: the **same table and values, with a different prediction moment**, so one or more columns flip between leak and honest. Anything that ignores the goal gives both halves the same answer and must get at least one wrong.

### The agent's tools

| Tool | Returns |
|---|---|
| `list_columns()` | names, types, share blank |
| `column_note(column)` | its description in the data dictionary, or "no description" |
| `profile(column)` | example values, and how values and blanks differ by outcome |
| `strength(column)` | how well it predicts the outcome alone |
| `filled_when(column)` | how its fill dates compare with named events, or "no log" |
| `compare(column_a, column_b)` | how often two columns match or are blank together |
| `submit(columns, reasons)` | ends the case |

- At most **12 questions** before `submit`. Each answer is at most about 120 tokens.
- **No tool may say "leak", "stage 3" or anything else that hands over the verdict.** It reports facts, and the agent draws the conclusion.
- Every planted leak needs at least one trail of evidence that the tools can reveal. Vary which trail: some columns have a note, some a log, some only a pattern in the values.
- In the hardest cases, a note is out of date and disagrees with the log. The log is right.
- Notes must be written in many styles, so no fixed phrase gives the answer away.

### Scoring

- **Case score:** the F1 score of the submitted columns. If the table has no leak, the score is 1 for submitting none and 0 otherwise. No submission scores 0.
- **Main number:** the average case score.
- **Always report beside it:** leaks found, honest columns accused, questions used, **flip score** (share of flipping columns judged correctly in *both* halves of the pair), and each leak kind on its own.
- **Intervals:** 95% bootstrap, resampling whole **base tables**, not cases. Compare systems on the same cases.

## Splits (locked before any training)

Split by base table, so no table appears on two sides. Keep related tables (two loan tables, say) on the same side.

| Split | Contents | Use |
|---|---|---|
| Train | about 20 base tables, generated cases | worked examples and reinforcement learning |
| Development | about 6 tables, 300 cases | all choices, prompts and limits |
| **Locked test A** | about 10 tables, 400 cases, includes the unseen "future total" kind | opened once, Milestone 6 |
| **Locked test B** | at least 12 **real** tables, nothing planted | opened once, Milestone 6 |

If 36 good base tables cannot be found, 24 is the minimum (14 / 4 / 6). Tell me if you fall short of that.

### Locked test B: real tables

- **At least 8 with a leak confirmed by a written source** (the table's own documentation, a paper, or a column definition that shows it was recorded later), and **at least 4 with no known leak**.
- The agent sees the real column names, published descriptions and data. Nothing is invented. If there is no log, `filled_when` says so.
- **Run each table twice:** with its real names, and with the table and columns reworded. A big drop means the model remembered a famous dataset instead of investigating.
- With so few tables, report every table on its own row. Do not claim a win unless the interval supports it.

Candidates to check. **These come from the planner's general knowledge. Confirm each leak and licence from a source before using it:**

| Table | Likely leak |
|---|---|
| Bank marketing (UCI) | `duration` |
| Titanic, full version | `boat`, `body` |
| Hotel booking demand | `reservation_status`, `reservation_status_date` |
| AI4I 2020 predictive maintenance (UCI) | the separate failure-type flags |
| Lending Club loans | `recoveries`, `total_pymnt` |
| US SBA loans | charge-off date and amount |
| Kickstarter projects | `pledged`, `backers` |
| Telco churn, extended version | `Churn Reason`, `Churn Score` |
| US flight delays | actual arrival and elapsed times |
| Heart failure records (UCI) | `time` (follow-up length). Debatable, so check carefully. |

The pilot already scanned four of these tables (hotel, Titanic, bank, standard telco). No agent was run on them. Say so in `DECISIONS.md`, and report test B with and without them.

## The rivals

The agent must beat the best of these, picked on the development set:

1. **Scan:** flag columns whose own AUC passes a tuned limit.
2. **Rules:** scan, plus blank patterns, keywords in names and notes, and fill dates. Make an honest effort to make this strong.
3. **LightGBM** on everything the tools can return, for all columns at once, plus simple text features of the goal and notes.
4. **The same language model, untrained, in one shot:** sees the goal, column names and notes, and answers.
5. **The same language model, untrained, as an agent** with the tools.

For reference only, also run a larger untrained model (Qwen3-8B, 4-bit). It does not have to be beaten, but the result is reported.

## What counts as success

- **Minimum:** on locked test A, the trained agent's average case score beats the best rival, with the 95% interval of the difference above zero.
- **Strong:** also at least 0.10 ahead of the best rival on the flip score, and ahead of it on test B's average.
- **Neither:** publish it honestly, with an analysis of which leaks it misses and why.

## Change log

| Date | Change | Reason |
|---|---|---|
