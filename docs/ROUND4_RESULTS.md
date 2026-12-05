# SixAxis round 4 — the scale ladder and a reference design (subscription path)

**Status (2026-12-05): final for the subscription path.** Every cell that can run on this path has run. H10 and H11
were not run, and GraphRAG has no 50K cell. This file has had one independent
review; the corrections it led to are listed at the end.

Pre-registration: [`experiments/prereg_round4.md`](../experiments/prereg_round4.md), with seven amendments. Records:
`results/round4_cli/<system>_s<seed>_t<rung>.json` and `results/round4_cli/lme/<system>.json`. Analysis:
`R4_DIR=results/round4_cli python -m tools.analyze_round4` → `results/round4_cli/analysis.json`.

## The question, and what this path can answer

Round 4 asks: at what store size does an agent need a memory system, and what is the least machinery that works there?
The design was a ladder of five store sizes (10K, 50K, 200K, 800K and 3.2M tokens of dated notes), four readers, full
context as the baseline, and a reference design (MinMem: hybrid retrieval, entity expansion, date-ordered context with a
"newest wins" cue) specified before data.

Provider credit ran out at the 10K rung (amendment 2), so the round moved to the `claude -p` subscription path
(amendment 3). On that path:

- **Ran:** the ten retrieval arms on all five rungs; full context at 10K and 50K; the LLM-write systems at 10K and 50K;
  LongMemEval-S; three seeds; Sonnet 5.5 and Haiku 5.5 as readers, Haiku as the write model, Sonnet as the judge.
- **Did not run:** full context above 50K (so H10 and H11, the crossover hypotheses), the Gemini and GPT readers, the GPT
  re-judge, and the LLM-write systems above 50K. Amendment 3 ruled out full context at 200K and above on this path
  without trying it; the largest prompt actually sent was 174K tokens (LongMemEval).

So this document can say how retrieval designs hold up as the store grows and how the write-heavy systems compare at
50K. It cannot say where full context stops being enough for Sonnet, which was the round's first question.

**Scope of every number:** synthetic worlds of dated notes about people, projects and events; 96, 92 and 91 questions for
seeds 42, 7 and 2026 (279 per cell); accuracy is the task-macro mean over five task types under the strict judge, with
the item mean beside it where the two differ; FAMA is current minus stale on update questions. MinMem was developed on
this ladder, so the ladder is not a held-out test of it; LongMemEval is. Every prompt on this path carries one added
sentence telling the model to ignore the real calendar date (the fix for erratum 9), which the registered prompts do not
have. No call failed in any cell. Two answers in one guarded memory-tool cell are the adapter's "turn limit reached"
string and are scored as wrong (see that section).

## Retrieval as the store grows

Accuracy (item mean) / FAMA, Sonnet reader, three seeds per cell.

| system | 10K | 50K | 200K | 800K | 3.2M |
|---|---|---|---|---|---|
| full context | 1.00 (1.00) / 1.00 | 0.98 (0.99) / 1.00 | not run | not run | not run |
| full context + date headers | 0.99 (1.00) / 1.00 | 0.99 (0.99) / 1.00 | not run | not run | not run |
| **MinMem** | 0.97 (0.98) / 0.99 | 1.00 (1.00) / 1.00 | 1.00 (1.00) / 1.00 | 1.00 (1.00) / 1.00 | 0.98 (0.99) / 0.98 |
| MinMem without headers | 0.99 (1.00) / 1.00 | 0.99 (0.99) / 0.99 | 1.00 (1.00) / 1.00 | 1.00 (1.00) / 1.00 | 0.99 (0.99) / 0.98 |
| MinMem without entity expansion | 0.97 (0.98) / 0.99 | 1.00 (1.00) / 1.00 | 1.00 (1.00) / 1.00 | 0.97 (0.94) / 0.84 | 0.90 (0.87) / 0.72 |
| hybrid, top 20 | 0.99 (1.00) / 1.00 | 0.99 (0.99) / 0.99 | 1.00 (1.00) / 1.00 | 0.95 (0.93) / 0.84 | 0.90 (0.87) / 0.72 |
| hybrid + reranker, top 5 | 0.98 (0.99) / 1.00 | 0.98 (0.99) / 1.00 | 0.98 (0.99) / 1.00 | 0.95 (0.93) / 0.85 | 0.87 (0.86) / 0.73 |
| vector, top 20 | 1.00 (1.00) / 1.00 | 0.99 (1.00) / 1.00 | 0.99 (1.00) / 1.00 | 0.93 (0.87) / 0.68 | 0.85 (0.70) / 0.40 |
| vector, top 5 | 0.98 (0.96) / 0.90 | 0.95 (0.91) / 0.78 | 0.91 (0.81) / 0.57 | 0.79 (0.64) / 0.31 | 0.72 (0.57) / 0.20 |
| BM25, top 20 | 0.97 (0.98) / 0.99 | 0.97 (0.94) / 0.92 | 0.97 (0.95) / 0.94 | 0.77 (0.80) / 0.60 | 0.55 (0.70) / 0.59 |
| BM25, top 5 | 0.85 (0.83) / 0.67 | 0.79 (0.84) / 0.80 | 0.63 (0.71) / 0.56 | 0.55 (0.69) / 0.57 | 0.54 (0.67) / 0.54 |

The Haiku reader's table is in `analysis.json`; 40 of these 54 cells are within two points of the Sonnet figure and the
largest gap is 4.3. The macro and the item mean part company at the top rungs because update questions are two thirds
of the items: vector top-20 at 3.2M is 0.85 on the macro and 0.70 on the item mean.

- **Up to 200K tokens, hybrid and vector retrieval at k = 20 are at the ceiling** (0.99 to 1.00, FAMA 0.99 to 1.00).
  BM25 at k = 20 is a little behind on updates from 50K (FAMA 0.92 to 0.94).
- **Between 200K and 800K the plain retrievers start losing updates.** At 800K hybrid top-20 has FAMA 0.84 and vector
  top-20 0.68; at 3.2M they are at 0.72 and 0.40. The gold notes are no longer all retrieved: evidence-in-context for
  hybrid top-20 is 261 of 261 questions at 200K, 244 at 800K (0.93) and 223 at 3.2M (0.85).
- **Entity expansion is the part that holds.** From 50K up, MinMem and MinMem without headers stay at 0.98 to 1.00
  through 3.2M, with all evidence in context in 257 of 261 questions there. MinMem without expansion is the same as
  hybrid top-20 at 3.2M with the Sonnet reader. The expansion index is a capitalised-span match that suits these
  synthetic notes (see Limits).
- **The whole scale effect is on questions about people** (exploratory; my split of the questions by wording, abstention
  items left out). At 3.2M hybrid top-20 scores 1.00 on the 86 project questions and 0.79 on the 175 person questions;
  vector top-20 0.97 and 0.54; MinMem 1.00 and 0.98. Many people share a project or a city in these worlds, and a
  project name is unique.
- **k = 5 is too small from the start** for update questions: vector top-5 has FAMA 0.90 at 10K and 0.20 at 3.2M.
- False abstention (refusing an answerable question) at 3.2M with Sonnet: MinMem 0.8%, hybrid top-20 4.5%, vector
  top-20 17.5%, vector top-5 27.2%. The Haiku rates are within a point of these.

### Against full context, where both ran

| reader | rung | MinMem − full context with headers | hybrid top-20 − full context with headers | MinMem − plain full context |
|---|---|---|---|---|
| Sonnet | 10K | −0.021 [−0.050, 0.006] | 0.000 [−0.019, 0.019] | **−0.028 [−0.055, −0.007]** |
| Sonnet | 50K | +0.013 [0.000, 0.034] | +0.006 [−0.016, 0.029] | +0.020 [0.000, 0.044] |
| Haiku | 10K | −0.017 [−0.051, 0.011] | −0.024 [−0.063, 0.007] | −0.001 [−0.038, 0.034] |
| Haiku | 50K | **+0.040 [0.008, 0.074]** | +0.030 [−0.005, 0.066] | **+0.035 [0.006, 0.067]** |

These are descriptive and uncorrected. With Sonnet at 10K, MinMem is slightly *below* plain full context (it misses four
of thirty single-fact questions that the others get); at 50K they are level. With Haiku, MinMem is four points ahead of
full context with headers at 50K on all three seeds, which is the registered "crossover rung" for that reader. Whether
the gap is larger for Haiku than for Sonnet, which is what H11 asks at 200K, is not established at 50K: the difference
between the two readers' gaps is +0.026 [−0.007, 0.061].

## Hypotheses

Holm counts six primary tests, as amendment 3 says. A test that was not run, or a conjunction that is incomplete, keeps
its slot with p = 1.

| | claim | result | seeds agreeing | verdict |
|---|---|---|---|---|
| H10 | at 800K, Sonnet: MinMem beats full context with headers | — | — | **not run** |
| H11 | at 200K the gap is larger for Haiku than for Sonnet | — | — | **not run** |
| H12 | at 50K, Sonnet: MinMem is within 0.05 of every LLM-write system | see below | | **unresolved as registered** (GraphRAG has no 50K cell); the five parts that ran all hold |
| H13 | vector top-5 loses FAMA from 10K to 3.2M | 0.90 → 0.20; drop 0.699 [0.578, 0.823], p < 0.0001 | 3 of 3 | **holds** |
| H14 | at 3.2M, MinMem without headers beats hybrid top-20 | +0.091 [0.047, 0.137], p < 0.0001 | 3 of 3 | **holds**, on two readers pooled where four were registered |
| H15 | LongMemEval-S, Sonnet: MinMem is within 0.03 of hybrid top-20 | +0.027 [−0.023, 0.081], p = 0.012, Holm 0.049 | one sample | **holds, at the threshold** |

- **H15 sits on the line.** With H12's slot kept, Holm is 4 × 0.0122 = 0.049. Over 20 resampling seeds p ranges from
  0.0103 to 0.0131, so the corrected value is at or above 0.05 in 9 of 20. The interval's lower bound (−0.024 to −0.022)
  stays inside the −0.03 margin on the registered macro. On the item mean the difference is +0.025 [−0.033, 0.083],
  which crosses the margin. (An earlier version of the analysis gave H12 a p-value from its finished parts and reported
  Holm 0.037; that was wrong for an incomplete conjunction.)
- **H13, secondary.** The same drop for the other fixed-window arms: vector top-20 0.602 [0.487, 0.719], BM25 top-20
  0.403 [0.290, 0.520], hybrid top-20 0.280 [0.186, 0.380]; BM25 top-5 0.129 [−0.005, 0.261], not established. MinMem's
  drop is 0.011 [−0.011, 0.040], and it is smaller than vector top-20's by 0.591 [0.476, 0.709].

### H12: MinMem against the LLM-write systems at 50K

MinMem scores 1.00 at 50K on all three seeds. Positive differences favour MinMem; the claim for each system is a lower
bound above −0.05. Accuracy is macro (item mean).

| system | accuracy at 50K | MinMem − system | by seed (42, 7, 2026) | hybrid top-20 − system | at 10K: MinMem − system |
|---|---|---|---|---|---|
| Mem0 | 0.985 (0.986) | +0.015 [0.001, 0.036] holds | +0.026, +0.020, 0.000 | +0.008 [−0.015, 0.032] | −0.008 [−0.037, 0.021] |
| Mastra OM | 0.987 (0.993) | +0.013 [0.000, 0.034] holds | 0.000, 0.000, +0.040 | +0.006 [−0.016, 0.030] | −0.013 [−0.046, 0.018] |
| memory tool (registered adapter) | 0.959 (0.939) | +0.041 [0.017, 0.069] holds | +0.012, +0.076, +0.033 | +0.033 [0.004, 0.065] | +0.100 [0.048, 0.153] |
| Generative Agents | 0.225 (0.096) | +0.775 [0.755, 0.791] holds | +0.781, +0.764, +0.782 | +0.768 [0.743, 0.787] | +0.548 [0.486, 0.608] |
| Zep / Graphiti | 0.825 (0.659) | +0.175 [0.129, 0.222] holds | +0.180, +0.192, +0.153 | +0.167 [0.119, 0.216] | +0.127 [0.075, 0.180] |
| GraphRAG | **no 50K cell** | not run | | not run | +0.023 [−0.007, 0.054] |

- **For the five systems with 50K cells, MinMem is not inferior, and neither is plain hybrid top-20.** Mem0 and
  Mastra OM are within two points of both; nothing here separates them from a retriever that writes nothing. Graphiti
  is 17 points below both and Generative Agents far below.
- **GraphRAG did not finish indexing a 50K store** within the adapter's own one-hour limit (`index_timeout = 3600`), on
  any of the three seeds. Its 10K indexes took 26 to 32 minutes, so a store five times larger was out of reach of that
  limit whatever else the machine was doing. Because the conjunction needs every system, H12 cannot come out as
  "holds" on this path.
- **Graphiti** scored 0.845 (item mean 0.688) at 10K with FAMA 0.56, and 0.825 (0.659) at 50K with FAMA 0.50; the
  three 50K seeds are 0.82, 0.81 and 0.85. Its weak task is updates: it gets 59% of them right at 10K and 56% at 50K.
  It refuses a fifth of the answerable questions at both rungs. The judge-free signal (the reference string appears
  in the answer) is 0.76 on answerable questions at 10K against a mean judged score of 0.67, and 0.74 against 0.64 at
  50K. No second judge ran here, so some of its low score may be the strict judge marking hedged answers.
- **Generative Agents** abstains on 72% of the answerable questions at 10K and 96% at 50K with these settings; its score
  is mostly the abstention task.
- Mem0 lost three notes of 4,098 at 50K to extraction replies it could not parse.
- FAMA, with the registered −0.10 margin, gives the same picture for every system with a complete cell.

### H14: which part of MinMem matters

At 3.2M, entity expansion at matched k adds 9.1 points [4.7, 13.7] over hybrid top-20, pooled over the two Claude
readers. The registered secondary test looks at the other part, the date-ordered context and its cue, at 800K with the
Haiku reader on FAMA:

| step | FAMA difference |
|---|---|
| MinMem − MinMem without headers (both steps) | +0.016 [0.000, 0.037], p = 0.052 |
| order step (date order, no cue) | −0.005 [−0.028, 0.017] |
| cue step ("newest wins") | +0.022 [0.005, 0.044] |

So the expansion earns its place clearly. The header's contribution is not established: the registered secondary just
misses, only the cue sub-step is positive (four items of 186, uncorrected), and at 10K with Sonnet the header costs
accuracy (MinMem − MinMem without headers = −0.021 [−0.045, −0.001]). Without expansion the header adds nothing at 3.2M.

## LongMemEval-S (held out)

120 questions sampled by type, each with its own haystack; memory unit = one round; strict judge. The haystacks average
124K tokens by the runner's character count and about 170K as the reader's prompt. The two full-context arms were run
with the Sonnet reader only; none of the 240 calls failed.

Three ways of averaging are shown, because they order the middle of the table differently. The **registered metric** is
the macro over the five ladder task classes that `run_lme.py` maps the questions to; that mapping merges the three
single-session types and gives the eight abstention items a class of their own, so eight questions carry a fifth of the
weight. The pre-registration did not spell the mapping out. The item mean is what the published comparison uses.

| system | Sonnet: registered macro | Sonnet: item mean | Sonnet: macro over the six question types | Haiku: registered macro (item mean) |
|---|---|---|---|---|
| MinMem without headers | 0.844 | 0.833 | 0.758 | 0.771 (0.733) |
| full context + date headers | 0.827 | 0.808 | 0.748 | not run |
| **MinMem** | 0.814 | 0.808 | 0.757 | 0.815 (0.775) |
| BM25, top 20 | 0.788 | 0.758 | 0.715 | 0.748 (0.692) |
| hybrid, top 20 | 0.787 | 0.783 | 0.719 | 0.768 (0.733) |
| full context | 0.786 | 0.775 | 0.722 | not run |
| hybrid + reranker, top 5 | 0.757 | 0.742 | 0.697 | 0.713 (0.667) |
| vector, top 20 | 0.718 | 0.708 | 0.684 | 0.726 (0.675) |

- **H15 holds on the registered metric, at the threshold** (see above): MinMem is not worse than hybrid top-20 on data
  it was not designed on. It is not shown to be better; the interval includes zero.
- **Lean context against the full history** (Sonnet; registered macro, then item mean):

| retriever | minus plain full context | minus full context with date headers |
|---|---|---|
| MinMem | +0.028 [−0.057, 0.105]; +0.033 [−0.042, 0.108] | −0.013 [−0.095, 0.060]; 0.000 [−0.075, 0.075] |
| MinMem without headers | **+0.058 [0.002, 0.118]**; +0.058 [−0.008, 0.125] | +0.017 [−0.040, 0.074]; +0.025 [−0.042, 0.092] |
| hybrid, top 20 | +0.001 [−0.079, 0.072]; +0.008 [−0.058, 0.075] | −0.040 [−0.130, 0.041]; −0.025 [−0.100, 0.050] |

  The study this compares with (arXiv 2606.09900) reports 83.6% against 73.2% on the item mean. Here the best retriever
  is about six points ahead of the plain full history, which is the published direction at roughly half the size and
  only just clear of zero on one of the two metrics. Against a full history whose sessions carry their dates, no
  retriever is ahead.
- Date headers raise the full-context reader by +0.041 [−0.014, 0.100] overall, which is not established. By type the
  changes are three questions each: knowledge-update 14 → 17 of 19, temporal 23 → 26 of 32, single-session-user 17 → 14
  of 17. For MinMem the header effect is −0.029 [−0.104, 0.032] with Sonnet and +0.043 [−0.019, 0.106] with Haiku;
  neither is established.
- Every system scores 0 or 1 of 7 on the preference questions under this judge; that question type is a floor here, not
  a comparison.

## The memory tool: two adapters

The memory tool works through tool calls, which this path emulates. The emulation failed twice (errata 10 and 12;
amendments 5 and 7), after an earlier fault that hit every arm (the calendar-date leak, erratum 9, amendment 4). The
figures here are from cells run after the last fix. A review of the first results also found that the registered
adapter lacks two guards the documented tool has (it lets `create` overwrite an existing file, and it does not tell the
model to view its directory first). Amendment 6 added a guarded adapter as a sensitivity row.

Task-macro accuracy, Sonnet reader, seeds 42, 7, 2026; pooled macro (item mean) in the last column of each pair.

| adapter | 10K by seed | 10K pooled | 50K by seed | 50K pooled |
|---|---|---|---|---|
| registered | 0.958, 0.964, 0.692 | 0.872 (0.831) | 0.988, 0.924, 0.967 | 0.959 (0.939) |
| guarded | 0.912, 0.970, 0.997 | 0.959 (0.939) | 0.839, 0.973, 0.933 | 0.915 (0.904) |

- **The low seed at 10K fits the missing guard.** A replay of that cell's ingest from the prompt cache shows the write
  model overwriting its index file without having viewed it, which drops files from the index the reader starts from.
  In the three guarded 10K ingests the adapter refused all ten overwrite attempts, and that seed scores 0.997.
- **Two of the three guarded 10K cells are not new draws.** For seeds 7 and 2026 the re-run replayed entirely from the
  cache (ingest took two seconds) and the answers are identical to the cells set aside under erratum 12, because no
  junk reply had occurred in them. So the 0.997 is the same draw that first suggested the guard, not a replication.
- **The guards are not a uniform gain.** At 50K the guarded adapter is lower: −0.044 [−0.098, +0.007] with Sonnet and
  −0.103 [−0.148, −0.061] with Haiku. About two points of the Sonnet figure are two answers in the seed-42 cell that are
  the adapter's "(turn limit reached)" string: the guarded adapter's view-first instruction also applies to queries and
  uses up one of the reader's eight turns. Each cell is one draw of a non-deterministic filing process, and the spread
  across seeds (0.69 to 1.00) is larger than the difference between adapters.
- At 50K the registered memory tool (0.959) is four points below MinMem and level with BM25 top-20 (0.966); the guarded
  one is eight points below MinMem.
- **Path-dependent, as amendment 5 requires it to be labelled.** On the seed-42 10K cell that exists on both paths the
  memory tool's answers agree 88% (Sonnet) and 92% (Haiku), outside the 95 to 100% of the other zero-write arms.
- All 156 ingest loops in the six 10K cells end on the model's "DONE" when replayed. For the 50K cells I checked only
  the ledgers: no reply was flagged unreadable, and no ingest loop hit its turn limit.

## What writing costs

Two figures per store, because they differ. **List price from token counts** uses the write model's prompt and
completion tokens at the repository's Haiku rate ($0.10 and $0.50 per million; I have not checked that against a
current price list). **As reported by the CLI** is what the subscription path's own cost field says, which includes
its prompt-cache discounts and surcharges. Means over three seeds unless noted. Read cost per query was not captured on
this path. Ingest times are not reported because the machine was heavily shared.

| system | LLM calls per note | 10K: token counts / CLI | 50K: token counts / CLI |
|---|---|---|---|
| retrieval arms, MinMem, full context | 0 | $0 | $0 |
| Generative Agents | 0.12 | $0.01 / $0.02 | $0.05 / $0.08 |
| Mastra OM | 0.10 | $0.01 / $0.02 | $0.07 / $0.10 |
| Mem0 | 1.0 | $0.42 / $0.20 | $2.18 / $0.99 |
| memory tool, registered | 0.43 | $0.14 / $0.20 | $1.69 / $4.13 (by seed $2.54, $2.13, $7.72) |
| memory tool, guarded | 0.44 | $0.15 / $0.21 | $1.54 / $4.27 (by seed $1.81, $2.40, $8.60) |
| GraphRAG | 2.8 | $0.56 / $0.84 | did not finish |
| Zep / Graphiti | 3.7–3.9 | $0.93 / $1.06 | $4.62 / $5.27 |

On token counts Mem0 is the second most expensive writer at 50K, because every note is sent with a long prompt; the
CLI figure hides that behind cache discounts. The memory tool's cost grows twelve-fold for five times the notes,
because each batch re-reads files that keep growing.

## The two paths agree

The 10K cells that exist on both the OpenRouter path and this one give the same verdict on 5,826 of 5,998 answers
(97.1%). Pooled over seeds, system-by-reader item accuracy differs by 1.4 points on average and 3.3 at most; for single
seed cells on the macro it is 1.6 on average and 5.7 at most. Agreement is lowest for the two systems whose stores are
rebuilt by a model on each path: Generative Agents (87% over both readers) and the memory tool (90%), both on seed 42
only.

## Limits

1. **The round's first question is unanswered.** Without full context above 50K there is no crossover for Sonnet to
   report. What exists is a ceiling result at 10K and 50K and a four-point gap for Haiku at 50K.
2. **Two readers from one family, one judge.** The Gemini and GPT readers and the GPT re-judge did not run. Where the
   judge-free signal sits well above the judged score (Graphiti, GraphRAG with Haiku), there is no second judge to say
   which is right.
3. **MinMem was built on this ladder.** Its expansion index matches capitalised names, which the synthetic notes use
   consistently. Its ladder scores are an upper bound for that design. On LongMemEval the same code is level with plain
   hybrid retrieval, which is the honest size of the effect on outside data.
4. **The synthetic questions saturate.** Most arms are at 0.97 to 1.00 below 800K, so the ladder separates systems only
   at the top two rungs, on update questions, and on questions about people.
5. **H12 cannot be completed as registered** on this path: GraphRAG does not index a 50K store within its adapter's
   one-hour limit.
6. **The memory-tool rows needed three attempts** and run through emulated tool calls; two of the guarded cells are
   replays. A run through native tool calling would be the clean measurement.
7. **LongMemEval is one sample of 120 questions**; intervals there are about ±8 points, and the choice of average moves
   the ranking.
8. **Every prompt carries an added sentence about the date**, and two of 37,386 ladder answers still state the real
   date; one of those is scored wrong.
9. **Not reported:** truncated outputs (the CLI path logs no finish reason), read cost per query, and most of the
   exploratory analyses the pre-registration lists (cost–accuracy frontier, entity-collision degree).

## What this adds to the project's conclusion, so far

- Up to 50K tokens of notes, sending everything to a strong reader is as good as any memory system tested. On
  LongMemEval, at about 125K, a full history that carries its dates is level with the best retriever; without dates the
  best retriever is about six points ahead.
- With the weaker reader, retrieval is four points ahead of full context at 50K. That the weaker reader needs retrieval
  *earlier* than the stronger one is not shown.
- Above 200K, what a retriever needs is recall of every note about the person asked about. Plain top-20 retrieval then
  loses updates; adding entity expansion held to 3.2M on this ladder.
- None of the LLM-write systems measured at 50K did better than a retriever that writes nothing, and they cost between
  $0.05 and $5 a store to write.
- The reference design's advantage is established on data it was built on and is not reproduced as an advantage on
  LongMemEval, where it is not worse, by a margin that only just survives correction.

## Corrections after the first independent review

The first version of this file (commit `f2c4b3d`) was reviewed against the records. What changed:

- H15's corrected p-value was 0.037 because the incomplete H12 had been given a p-value; it is 0.049, and the verdict is
  now described as sitting at the threshold.
- The LongMemEval table called its macro "over question types"; it is over the five mapped task classes. The six-type
  macro and the item mean are now shown, with the full set of registered contrasts against full context.
- The memory-tool table mixed per-seed item means with pooled macros. It is now one metric, with the Haiku contrast,
  the two turn-limit answers and the two replayed cells stated.
- The cost table was labelled as list price from token counts and was the CLI's cost field. Both are now shown; on token
  counts Mem0 costs more than the memory tool at 50K.
- Claims softened: the header's contribution, the weaker reader benefiting "earlier", and the cause of GraphRAG's
  failure.
- Added: item means, H13's secondary tests, seed directions for H12, false-abstention rates, the person/project split,
  the path-dependence label for the memory tool, and limits 8 and 9.
- Nine table cells were off by 0.01 from rounding twice.

After that review, the last two Graphiti cells at 50K finished (2026-12-05). The Graphiti row, its cost and the H12
text were updated; no verdict changed. The judge-free comparison for Graphiti and the count of answers that state the
real date were recomputed from the records at the same time (the earlier figures were 0.81 against 0.65, and three of
37,020). This final version has not had a second review.
