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
| 26 Dec 2026 | `assigned_room_type` in the hotel table is not a leak. The pilot had 5 known leaks, not 6. | The hotel paper says values were taken as of the day before arrival. |
| 26 Dec 2026 | New test B rule: **label every column**. Each table gets one fixed prediction moment, and every column is marked honest, leak or unclear, with the source text behind it. Unclear columns are hidden from the agent and every rival. Clean tables get the same treatment. | Otherwise the agent would be marked wrong for finding a second real leak. |
| 26 Dec 2026 | New test B rule: **count kinds, not only tables**. At most 2 leaky tables may rely on a follow-up or survival time. | Several tables with the same kind of leak would count one skill many times. |
| 26 Dec 2026 | Test B: Titanic and standard telco churn are not used, so only 2 of the 4 pilot tables remain (hotel, bank). Results are still reported with and without them. | Titanic names its passengers, and no clear licence was found for either table. |
| 26 Dec 2026 | Test B: bone marrow transplant and echocardiogram dropped. US SBA loans and Kepler candidates added. | The two dropped tables were small and relied on survival time. The two added ones have documented leaks of other kinds and terms that allow this use. |
| 26 Dec 2026 | Base tables: hepatitis C, police stops and Cincinnati police complaints dropped. | Decided by the project owner. |
| 26 Dec 2026 | Base tables: diabetes stays and IT incidents moved from train to test A. Garment teams moved from train to development. | Decided by the project owner, to give 14 / 5 / 11 before additions. |
| 26 Dec 2026 | Three training tables about money or customers added: insurance complaints, school funding requests and energy storage incentives. The split is now 17 / 5 / 11. | Train had no such table. None is a version of a test B table. |
| 26 Dec 2026 | Purchase orders: the outcome is a payment block that had to be removed, not late payment. | The source has no due date, so "paid late" cannot be defined. Its documentation does describe blocked invoices. |
| 26 Dec 2026 | Names, street addresses, exact coordinates, and officer and contact names are never downloaded. Where a source only offers whole files, those columns are removed on a private Kaggle machine first. Race, ethnicity and sex are left out of the police complaints table. | Privacy. |
| 26 Dec 2026 | Timeline cards and test B labels: a column is kept only if the first reading and the blind second reading agree, or if the source text decides it. Otherwise it is marked unclear and left out. | The plan says not to guess. The rule was applied before any score. |
| 26 Dec 2026 | Heart attack table: the prediction moments are now admission, end of day one and end of day three. | The source names these moments and lists the columns known at each one. |
| 26 Dec 2026 | Norfolk permits: the "first inspection" stage and moment are removed. | The table does not show which inspection a row describes. |
| 26 Dec 2026 | Kepler: four star brightness columns added after the label check. | Only one honest column was left. These four are documented as measured before launch, and the second reader judged them blind as well. |
| 26 Dec 2026 | Four economic indicators in the bank table are hidden, among them `cons.price.idx`, the strongest honest column in the pilot. | The source does not say whether each figure was published before the call. |
| 26 Dec 2026 | Free-text columns with contact details removed: product descriptions in drug recalls and two comment columns in school funding. | They held company street addresses, and a few emails and phone numbers. |
| 26 Dec 2026 (second entry) | **Correction to the first row of this log:** `assigned_room_type` is neither a leak nor honest. Its timing cannot be settled, so it is unclear and hidden. | The hotel paper aims for values from the day before arrival, but also names this column among those that differ between cancelled and other bookings, because guests change details at check-in. |
| 26 Dec 2026 | Hotel: `adults`, `children`, `meal`, `country`, `assigned_room_type` and `required_car_parking_spaces` moved from honest to unclear. Found by the project owner. Both AI readers had missed them. | The paper names the first five in the same passage. None of the 7,416 bookings with a parking space was cancelled or a no-show. |
| 26 Dec 2026 | **One label audit**, run once, before any agent or rival. It covers every honest column of test B and every base-table column that is honest at the table's first prediction moment. A hit is a single value, a blank, or "not blank" that covers at least 1% of rows and has one outcome in at least 99% of them. A hit that chance explains (one-sided binomial p of 0.001 or more at the table's own outcome rate) stays as it is. For every other hit the source is read again, and the column becomes unclear unless the source rules out late filling. The audit only moves columns to unclear, and every hit is logged in `results/label_audit.json`. | Two AI readers can agree and both be wrong. The cutoffs were written before the audit ran. |
| 26 Dec 2026 | Column notes: each note describes its own column only. Modelling advice that states the verdict is removed and logged in `results/note_changes.json`. | A note must not hand the agent the answer or another column's text. |
| 27 Dec 2026 | **All rows dated 27 Dec 2026 were added after seeing the Milestone 2 development results, and before any training.** The project owner made these changes to the plan. | So that readers can tell them from rules fixed before any result. |
| 27 Dec 2026 | A second kind of case, the **plain case**: real columns only, the published note only, no timing sentence and no log. 100 development cases as a separate slice, about 40% of training cases, and 10 per table in test A as a separate slice. The main number stays the average over the original kind of case. This is not one of the two "harder versions". | Every Milestone 2 case says somewhere when a column was filled in, or shows it in the values. Real tables in test B have no logs and few timing notes, so there the agent must judge from what a column means. |
| 27 Dec 2026 | The question limit is 12, **or the number of columns plus 2 if that is larger**. | With 12 questions a real table of 20 columns could not be checked in full. This also gives 13 questions in the existing cases with 11 columns. |
| 27 Dec 2026 | New **rival 6, the meaning matcher**: a small sentence embedding model matches the goal, notes and log events by meaning, and feeds the matches into rivals 2 and 3. It is tuned on train tables only. | Rivals 1 to 3 compare shared words, so they could lose only because of wording. |
| 27 Dec 2026 | On test A the agent must beat **every** rival, not only the best one on development. | Rules lead on the 5 development tables, but LightGBM leads over all 22 train and development tables. |
| 27 Dec 2026 | The test A wordings are written and frozen with a checksum before any training, by a sub-agent that sees only the timeline cards. | Nobody can then fit them to a trained model or to the training wordings. |
| 27 Dec 2026 | The Milestone 2 stop conditions apply again, to each development slice on its own: rival 1, 2, 3 or 6 at 0.85 or more, or the untrained model at 0.80 or more. Work also stops if **every** rival scores below 0.35 on the plain slice. | A slice that is too easy needs no agent. A slice that nobody can score on may have labels that cannot be guessed from the notes. |
| 27 Dec 2026 (second entry) | **Plain cases rebuilt once.** Notes that this project had written or paraphrased are replaced by the published text, or by nothing if the source has none (animal shelter, online shoppers, one rail crossing column). Columns that this project computed or renamed are left out (three in animal shelter, five in Open University). The list is in `configs/plain_columns.json`. The 300 original cases keep their notes. | The rule says real columns and published notes only, and the first build broke it. It was found by reading example cases. By then the untrained model had been scored on the first build (0.308 in one shot, 0.318 as an agent) and rivals had been compared on held-out train tables. Rivals 1, 2, 3 and 6 had not been scored on any plain development case. Those first scores are not used. |
| 27 Dec 2026 | The GPU budget is replaced by `results/GPU_BUDGET.md`, worked out from the speeds measured in the training test. The caps stay: 10 hours for reinforcement learning, 20 in all. | The first budget was a guess made before anything was measured. |
| 27 Dec 2026 (after the training test) | **The seven rows below were added after the Milestone 3 training test, and before any real training run.** The project owner rewrote Milestone 4, the start of Milestone 5 and the GPU budget. | So that readers can tell them from rules fixed before that test. |
| 27 Dec 2026 (after the training test) | **Worked examples are rewritten.** Each one places the goal in the process, then for each column states the evidence, compares it with the time of prediction, and only then gives the verdict. Honest columns need a real reason too. No fixed sentence may cover more than 2% of the verdicts. The leaking columns are listed before submitting. Tests check this. | After the training test the model said "Nothing late about..." for almost every column. The first examples used that one fixed sentence for honest columns, gave no reason, and never said what the time of prediction means. |
| 27 Dec 2026 (after the training test) | **About 80 invented processes are added, for training only.** They are text with simulated values, and `DATA.md` will say that an AI invented them. None may share a subject with a development, test A or test B table. Sub-agents write them without seeing the development wordings, the test A wordings or any results. A second, blind sub-agent places every column and wording, and only what both agree on is kept. The agreement rate is reported. | The train tables have only 71 process steps and 226 usable plain columns, so the model could memorise them. |
| 27 Dec 2026 (after the training test) | The invented data is offered to rivals 3 and 6 as well. Each is fitted with and without it, and the version that scores better on held-out train tables is kept. | Otherwise the agent would have training data that the rivals did not. |
| 27 Dec 2026 (after the training test) | **Scoring may move to the laptop.** The same 40 development cases are scored on Kaggle and on the laptop with the merged 8-bit model. The laptop is used for all scoring if the averages differ by 0.03 or less and at least 36 of 40 submitted answers are the same. Otherwise scoring stays on Kaggle. | Scoring 400 cases on Kaggle costs about half as much GPU time as a training run. |
| 27 Dec 2026 (after the training test) | **Two training runs** with the same settings, seed and number of examples: 2,400 examples, 2 passes, about 40% plain. Run A uses real train tables only. In run B about half come from invented processes. If run A cannot reach 40% plain under the cap of 40 uses per column, it uses what fits and says so. Work stops if the better run scores under 0.45 on the original development cases. | This shows whether the extra variety helps, and it is reported either way. |
| 27 Dec 2026 (after the training test) | **Reinforcement learning starts with a pilot of at most 3 GPU hours.** It goes on only if the development score has risen and the project owner agrees. Otherwise the Milestone 4 model is final. | One step takes about 143 seconds, so 10 hours is only about 2,000 to 3,600 investigations. |
| 27 Dec 2026 (after the training test) | GPU budget: at most 4 hours for the two training runs, 3 for the pilot and 10 for all reinforcement learning, none for the locked tests if the laptop check passes. The hard cap stays at 20. Qwen3-8B runs on the laptop in 4-bit, or is left out and reported as not done. | The measured budget came to about 19 of 20 hours before Qwen3-8B. |
| 27 Dec 2026 | **The laptop scoring check is postponed.** The full 40-case check runs once, on the first trained Milestone 4 model, with the same pass mark. Until it passes, no laptop score counts as final. | On the Milestone 3 model the laptop matched Kaggle on 20 of 20 cases, but that model answered "none" in 17 of them. |
| 27 Dec 2026 | The work moved from Opus 5.6 to Opus 5.5. | Safety filters stopped the worked examples twice on Opus 5.6, and a combined request that included them once on Opus 5.5. The cause is not confirmed. Anthropic's published guidance says blocked work can continue on an earlier Claude model: https://www.anthropic.com/news/expanding-safeguards-ai-research |
| 27 Dec 2026 | **Two larger untrained models are added for reference: Qwen3-4B and Qwen3-8B**, both in 4-bit (Q4_K_M, the only 4-bit file Qwen publishes), on the laptop and on development cases only. Exact revisions: `Qwen/Qwen3-4B-GGUF` at `bc640142c66e1fdd12af0bd68f40445458f3869b` and `Qwen/Qwen3-8B-GGUF` at `7c41481f57cb95916b40956ab2f0b139b296d974`, both Apache 2.0. Prompts, tools, question limit, answer limits (300 tokens, or 2,500 with thinking), context (8,192 tokens) and temperature (0) are those used for Qwen3-1.7B. They do not have to be beaten, they do not count in the stop conditions, and their scores go in their own file, `results/llm_larger.json`. | Written before either model was downloaded or run. The plan named only Qwen3-8B. The project owner added Qwen3-4B. **Known difference:** Qwen3-1.7B ran in 8-bit, so a gap between the models mixes size and number format. |
| 27 Dec 2026 | Each larger model is first timed on 5 development cases for each of four settings: one shot and agent, with and without thinking. These are the first 5 cases of the fixed order used for Qwen3-1.7B. They give time estimates only, and no score is reported from them. Full runs start only after the project owner agrees. The wait for one server reply goes up from 15 minutes to 2 hours. | Larger models are slower, and a reply that hits the wait limit is dropped and run again. The wait does not change any answer. |
| 27 Dec 2026 | **Full runs of the larger models, in this order:** (1) one shot and agent without thinking, Qwen3-4B and then Qwen3-8B, on all 300 original and 100 plain development cases; (2) one shot with thinking for Qwen3-4B, on the same 40 original and 100 plain cases as Qwen3-1.7B; (3) the same for Qwen3-8B. The 2,500-token answer limit stays. The share of cases with no answer is reported beside every score. Work stops if a larger model scores 0.80 or more on a slice. **The agent with thinking is not run.** | Decided by the project owner after the timing runs and before any full run. The agent with thinking is the slowest setting, and for Qwen3-1.7B it scored below one shot with thinking: 0.255 against 0.284 on the same 40 original cases, and 0.350 against 0.601 on the same 40 plain cases. The limit stays so that the settings match Qwen3-1.7B. |
| 27 Dec 2026 | **Which model wrote this work:** the session that evaluates the larger untrained models ran on Opus 5.6. Only the training work was moved to Opus 5.5. | This makes the earlier row about the move to Opus 5.5 exact. |
| 29 Dec 2026 | **New setting, for diagnosis only: "one shot, all evidence".** The prompt gives the goal and, for every column, the exact answers of `list_columns`, `column_note`, `filled_when`, `profile` and `strength`, with the tools' own descriptions. Qwen3-4B and Qwen3-8B run it with thinking on, on the same 40 original development cases. The files, temperature, context (8,192 tokens) and answer limit (2,500 tokens) stay the same. The system prompt changes in two places: it says what evidence is given, and it repeats the agent prompt's sentence "A log is more reliable than a note." It runs only if both runs together are estimated at 6 hours or less. A score of 0.80 or more does not stop it, but is reported. | **Added after seeing the larger-model results** and written before this setting was run on any case. In plain one shot the model sees only names and notes, while the best rivals see all of these answers. This shows whether the models fail for lack of evidence or cannot use it. It is not a rival and does not count in any stop condition. |
| 29 Dec 2026 | **Cut-off thinking answers are rerun with a higher limit.** The 2,500-token limit cut off 77 answers with thinking on: 51 with names and notes (Qwen3-1.7B 11, Qwen3-4B 26, Qwen3-8B 14, on original and plain cases) and 26 with all evidence (Qwen3-4B 15, Qwen3-8B 11, on original cases). Only these cases are rerun, from the start, with the same prompts and settings. The new limit is **6,480 tokens** for every setting and model. It is the highest that fits the 8,192-token context with the longest prompt (1,707 tokens), less 5 tokens of margin. First, 3 finished cases per model are rerun with the new limit: the first finished case, in the fixed order, of each setting and slice, and for Qwen3-1.7B, which has only two, also the second original one. If a submitted answer differs, work stops. Everything runs only if it is estimated at 8 hours or less. A score of 0.80 or more does not stop it, but is reported. | **Added after seeing the 2,500-token results** and before any rerun. A cut-off answer scores 0, so the limit and the model's ability were mixed. **Both limits are always reported, and the 2,500-token scores stay.** Rerunning only the cut-off cases can raise a score but hardly lower it, because those cases scored 0. |
| 30 Dec 2026 | **The plan to rerun only the cut-off cases is replaced. First, a test of whether answers repeat.** In the check from the row above, 5 of 9 finished answers changed with the 6,480-token limit (Qwen3-1.7B 2 of 3, Qwen3-4B 1 of 3, Qwen3-8B 2 of 3), and the number of answer tokens changed in all 9. No cut-off case was rerun. The same 9 cases now run at the 2,500-token limit: **A**, once as in the check (four server slots, the three cases of a model side by side), compared with the saved answers; **B**, twice one at a time (one slot, 8,192 context, prompt caching off, a fresh server for each model in each run), the two runs compared with each other. **Rule, fixed before running:** if both B runs match exactly on all 9 cases, in the full output text with the thinking and in the submitted answer, one at a time becomes the setting for all later runs. If not, 4 at once stays, and every reported model score needs 3 full runs, shown as the average and the range. No full rerun starts before its time estimate is approved. | Rerunning only the cut-off cases gives only those cases a second try, which favours the model if answers vary between runs. All 9 answers ended well below 2,500 tokens both times, so the higher limit is not the likely cause, but this was not tested. The earlier runs saved the final answer and the token count, not the thinking, so A can compare only those. |
| 30 Dec 2026 | **All 500 thinking cases of the untrained models run on Kaggle.** Same model files (sha256 checked), prompts, temperature 0, seed 0 and 8,192 context as on the laptop, and the same llama.cpp commit (b13721, `9835ebd03`), built for CUDA. Two T4 cards, one server per card, one slot, prompt caching off, so one case at a time on each card. The answer limit is 6,480 tokens. First a pilot: the 9 cases of the repeat test on both cards. If the two cards do not match word for word on all 9, or the whole job with the pilot is estimated at more than 10 session hours with every earlier cut-off answer running to the limit, work stops. The same runs give two scores: the full one, and one at 2,500 tokens, where a longer answer counts as no answer. A score of 0.80 or more does not stop the run. **From now on, final model scores come only from Kaggle and are never mixed with laptop scores.** The old scores stay, marked "4 at once, laptop". | In the repeat test, one at a time gave the same words twice on all 9 cases, and 4 at once changed 6 of 9 answers. One at a time takes about 31 hours on the laptop. This replaces the plan of 27 Dec to move scoring to the laptop if a check passes. The project owner approved up to 10 session hours. |
| 30 Dec 2026 (timing set) | **The rows marked "timing set" were added after seeing the Kaggle scores on development, and before any timing case was built or any model ran on one.** The timing set asks one question: do untrained models notice when the same real column is honest at one prediction moment and a leak at another? It is built from the train tables, and it is never called a test. Nothing is trained. A model that is later trained on these tables is never scored on this set. | Development cannot answer the question: its 17 flipping plain columns are only 4 different columns from 2 tables. The 17 train tables have 41 real columns that can flip, on 11 tables. No case from them has been used to train or score these models. The tables are public, so the models may have read about them elsewhere. |
| 30 Dec 2026 (timing set) | **Cases.** Plain cases only: real columns, published notes, no log and no added timing sentence. Only pairs: the same table, rows and columns at two prediction moments. The generator of the plain cases is unchanged, with the new seed name `plain-timing-v1`. The cap of 40 does not apply, because it is for training sets. For each of the 11 tables, 40 pairs are drawn, going through the possible pairs of moments in turn, and 8 are kept one by one: first the draw that adds the most flipping columns still shown in fewer than 2 kept pairs, then a set of columns and moments not kept yet, then the earlier draw. The number of different sets per table is reported, because small tables repeat them in another order. | About 176 cases, with every column that can flip in at least 2 pairs where the table allows it. |
| 30 Dec 2026 (timing set) | **Checks before any model runs.** The two shortcut checks for plain cases run on the timing set with their old limits: without the goal, on the flipping columns, 0.45 to 0.55, and note style, position and name length, 0.40 to 0.60. The training cases come from the same tables, so each table is checked by a model that did not see it, once trained on the plain training cases and once on the rest of the timing set. The value further from 0.5 counts, as before. **Work stops if a check fails, or if fewer than 8 tables or 30 different flipping columns are left.** | In plain development cases a style check outside the limits was only reported. Here the project owner made passing a condition for the runs. |
| 30 Dec 2026 (timing set) | **Main number:** the share of flipping columns that are right in **both** halves: named as a leak in the early half and not named in the late half. An answer that is missing or cut off is wrong in its half. The pairs are averaged for each column, then the columns for each table, then the tables. The interval is 95% and resamples whole tables. Every table and every column gets its own row with its number of pairs. Answering the same way in both halves scores 0, and guessing at random scores at most 25%. Side numbers: right in the early half, right in the late half, honest columns accused, case score, answers cut off. | One table with many flipping columns cannot decide the result. |
| 30 Dec 2026 (timing set) | **Models:** Qwen3-1.7B, 4B and 8B, untrained, one shot with names and notes, with the Kaggle setup of 30 Dec: same files, prompt, build, seed and temperature, thinking on, one case at a time, 6,480 tokens. If a prompt leaves less than that in the 8,192-token context, the answer gets what is left, and the number of such cases is reported. The score at 2,500 tokens comes from the same runs. At most 4 session hours. **Main comparison: 4B minus 8B**, on the same tables, with an interval that resamples tables. Development hints that 4B is better. Whatever comes out is reported. 1.7B is a side result. | Set before any result. |
| 30 Dec 2026 (timing set) | **Rivals:** scan, rules, LightGBM and meaning matcher, with the plain choices already in `results/rival_choices.json`. They learned from train tables, so each table is scored by a version fitted without any case of that table. | Those choices were made with all 17 train tables held out in turn, so they saw these tables a little. That can only favour the rivals. |
| 30 Dec 2026 (timing set) | **Reading wrong answers:** 20 wrong pairs, 10 from 4B and 10 from 8B, drawn at random with a fixed seed, going through the tables in turn. A pair is wrong if any of its flipping columns is not right in both halves. Claude reads the thinking and sorts each pair by its main cause. If there are fewer, all are read. | The sorting is one reader's judgement, and the report says so. |
| 30 Dec 2026 (timing set) | **Tests A and B stay locked** until the project owner chooses between training and a benchmark without training. | The training route stays open while the project owner waits for Anthropic's support. |
| 30 Dec 2026 (timing set) | **No training starts until the project owner has decided what the 0.80 rule means now.** Qwen3-8B, untrained, scored 0.838 on the plain development cases. Read strictly, this meets the rule of 27 Dec that work stops if the untrained model reaches 0.80 on a development slice. | When the rule was written, only Qwen3-1.7B had been scored. It now has 0.522 there. The row above on the Kaggle runs only said that such a score does not stop those runs. |

## Outcomes and cutoffs

Written on 26 December 2026, **before any table was downloaded** and before any score. The only data seen were counts of status values in the city tables and two sample records.

### Cutoffs chosen for this project

| Table | Outcome is "yes" when | Reason for the cutoff |
|---|---|---|
| Student performance | final grade is 10 or more out of 20 | the usual pass mark on this scale |
| Austin 311 requests | closed more than 14 days after it was created | two weeks is a plain meaning of "slow" for a city request |
| Montgomery housing violations | not corrected within 30 days of the inspection | one month is a plain meaning of "late" for a repair |
| IT incidents | resolved more than 7 days after it was opened | one week is a plain meaning of "slow" for support |
| Air freight | total actual time is longer than total planned time | any overrun is late, so no margin is chosen |
| Garment teams | actual productivity is at or above the target | the target is set in the data |
| Diabetes stays | readmitted within 30 days | the source records this group separately |
| Drug recalls | classified as Class I | FDA's most serious class |
| Device clearances | decision more than 90 days after it was received | FDA's review goal is 90 days |
| World Bank projects | rated moderately satisfactory or better | the upper half of the rating scale |
| UK collisions | severity is serious or fatal | the two upper levels of the source's three |

### Outcomes with no cutoff

| Table | Outcome is "yes" when |
|---|---|
| Student dropout | the final status is dropout |
| Open University | the result is pass or distinction |
| SF building permits | a completion date exists, for permits filed from 2015 to 2019 |
| Norfolk permits | a finalised date exists, for applications from 2015 to 2021 |
| Seattle event permits | issued or complete, against cancelled, withdrawn or denied |
| SF fire inspections | a second payment notice was sent, among inspections that were invoiced |
| SF medical calls | the final disposition is a transport to hospital |
| New Orleans police calls | the disposition is "report to follow" |
| Austin code cases | a violation case number exists |
| Cincinnati lot clean-ups | the owner paid something, among clean-ups that were invoiced |
| Seattle police complaints | the finding is sustained |
| Insurance complaints | money was recovered |
| School funding requests | funded, against denied or cancelled |
| Energy storage incentives | completed, for applications up to June 2025 |
| Austin animal shelter | the stay ended in adoption |
| Online shoppers | the visit ended in a purchase |
| US rail crossings | at least one person was killed or injured |
| Heart attack complications | the patient died in hospital |
| Heart disease | any level of disease was diagnosed |
| Purchase orders | a payment block was removed at least once |
| US mine accidents | at least one work day was lost |
| US storm events | property damage above zero |

Rows with no final outcome yet, such as open cases, are left out. If an outcome proves unusable once the data is loaded, the change and its reason are added to the log.

## Milestone 2 rules

Written on 26 December 2026, **before any case was built**.

### Second moments for the 11 tables that had one

Each new moment lies inside the same process. Planted columns are filled in between the two moments. Where the data has the dates, a pair keeps only rows whose process was still running at the second moment. Where it has no date for the end of the process, the moment is defined as lying before that end, so it holds for every row. Original columns that could change between the two moments are left out of that pair.

| Table | First moment | Second moment | Rows kept in a pair | Original columns left out of a pair |
|---|---|---|---|---|
| Seattle event permits | application received | the review meeting, before the city decides | all: the source has no decision date | none |
| Austin 311 | request created | 3 days later, while the request is still open | closed more than 3 days after creation | last status, last update |
| Austin code cases | complaint opened | an inspector is assigned, before the first visit | all: the source has no visit date | last inspector update |
| Insurance complaints | complaint opened | 30 days later, while it is still open | closed more than 30 days after opening | none |
| School funding | application filed | the reviewer's questions are answered, before the decision | all: the source has no filing date | none |
| Garment teams | before the working day starts | midday, before the day's output is counted | all: the output is counted at the end of the day | overtime, idle time, idle workers |
| Animal shelter | the animal arrives | 7 days later, while it is still in the shelter | stay longer than 7 days | none |
| Online shoppers | first page opened | 2 minutes later, while the visitor is still on the site | total time on pages over 2 minutes | page counts and page times |
| IT incidents (test A) | incident opened | 1 day later, while it is unresolved | resolved more than 1 day after opening | every column taken from the last log record, except the resolution and closing fields |
| Drug recalls (test A) | recall starts | 14 days later, before FDA has classified it | classified more than 14 days after the start | none |
| Device clearances (test A) | submission received | 30 days later, while it is under review | decided more than 30 days after receipt | none |

The other 22 tables keep the moments on their timeline cards. A case at a later moment keeps only rows that reached that moment, where the data shows it.

### Columns per case

- No case shows more than **20 columns**.
- **Real tables wider than 20:** the labelled columns are shuffled with seed 20261226 and dealt into the fewest parts of at most 20. Each labelled column appears once. The parts are fixed in `configs/test_b_parts.json`, made from column names alone. A table's score is the average of its parts, so each table counts once. A part with no leak has the right answer "none".
- **Generated cases have 9 to 11 columns.** With 12 questions, one for the list leaves 11, so a perfect investigator can check every column once. Real tables can be wider than that, so there the agent must choose what to check. This difference between training and test B is a known limit.
- `list_columns()` also says whether a column has a note, a log, both or neither. Without this, half the questions would be spent finding out. It is an addition to the tool table in this file.

### How cases are built

- About two thirds of cases come in pairs. Both halves share the same rows, columns, values, notes and logs. Only the goal text differs. About 30% of all cases have no leak.
- Whether a column leaks depends only on its stage and the moment. Trail, note style, position, name and strength are drawn without looking at the label.
- The goal, the notes and the event names in the log describe the same step in **different words**, written separately for every table, so matching words is not enough.
- A log entry compares the fill date with named events. It never names the prediction moment.
- About 1 in 10 columns that have both a note and a log has an out-of-date note. This happens to honest and leaking columns alike. The log is right.
- Logs for original columns are simulated from the timeline card, because the sources publish none. Values of original columns are never changed.
- Columns that are the outcome itself are used in at most 1 case in 8, because any scan finds them.
- "Future total" columns never appear in train or development cases.
- **Development:** 60 cases for each of 5 tables, 300 in all. **Train:** cases for tuning rivals 1 to 3, with their settings chosen on train tables only.

### Checks and stop conditions

- Shortcut limits, stop conditions and the limit of two harder versions are those in the plan. Nothing is made harder without asking.
- Intervals resample whole development tables (10,000 draws). With 5 tables they are rough.
- **Flip scores are reported separately** for planted and original columns. In development only the two crash tables have original columns that flip.
- Test A and test B data are not opened in this milestone.

## Milestone 3 rules

Written on 27 December 2026, after the Milestone 2 development results and **before any plain case was built and before any training**.

### Plain cases

- **Columns:** real columns with their original names and unchanged values, labelled by the timeline card. Unclear columns stay out. 9 to 20 columns. A table with fewer than 9 usable columns shows what it has.
- **Note:** the published description, cut at 300 characters. Nothing is added. A column without one says "no description".
- **Log:** none, so `filled_when` always says "no log".
- **Moment:** the words on the timeline card. The added second moments of one-moment tables are not used, because their cards do not contain them.
- **Leaks:** about 30% of cases have none. The others have at least one, as many as the draw gives. The outcome's own columns appear in at most 1 case in 8.
- **Pairs:** half of the cases of a table with two or more moments come in early and late pairs where at least one column flips. One-moment tables cannot have pairs.
- **Development:** 20 cases for each of the 5 tables. The 300 existing cases keep their contents, checked by a checksum of every goal, name, value, note, log and answer.
- **Training cap: no real column appears in more than 40 plain cases of one training set.** The train tables have only 239 usable real columns. If the cap leaves too few plain cases for 40% of the training set, the set shrinks. The cap is not raised.
- Plain scores are always reported apart from the original cases, never averaged with them.

### Rivals on two kinds of case

- An investigator can see which kind a case is, because plain cases have no log at all. So each rival is fitted for each kind, on train tables only. For plain cases it may learn from plain training cases alone or from both kinds, whichever scores better on train tables held out in turn.
- Rival 6 tries the meaning features in rules and in LightGBM, and keeps the version that scores better on held-out train tables.
- The untrained model runs with the same prompts as in Milestone 2, except for the new question limit.

### Shortcut checks on plain cases

- **Without the goal:** runs on the columns that flip. Few real columns flip in development, so it says little there.
- **Style, position and name length:** runs with the same limit of 0.60. Names and notes are real, so a high value cannot be repaired by rewording. It is reported.
- **Planted or real:** cannot apply, because nothing is planted.
