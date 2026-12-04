# SixAxis round 4 — the scale ladder and a reference design (subscription path)

**Status (2026-12-04): interim.** Every cell that can run on the subscription path has run, except Graphiti at 50K,
where one of three seeds is in and two are still ingesting. H10 and H11 were not run and cannot be on this path. Nothing
here has had an independent review yet.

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
  re-judge, and the LLM-write systems above 50K.

So this document can say how retrieval designs hold up as the store grows and how the write-heavy systems compare at
50K. It cannot say where full context stops being enough for Sonnet, which was the round's first question.

**Scope of every number:** synthetic worlds of dated notes about people, projects and events; 93 questions per seed (279
per cell); accuracy is the task-macro mean over five task types under the strict judge; FAMA is current minus stale on
update questions. MinMem was developed on this ladder, so the ladder is not a held-out test of it; LongMemEval is. No
answer failed in any cell, and no reply from the write model stayed unreadable in any memory-tool cell.

## Retrieval as the store grows

Accuracy / FAMA, Sonnet reader, three seeds per cell.

| system | 10K | 50K | 200K | 800K | 3.2M |
|---|---|---|---|---|---|
| full context | 1.00 / 1.00 | 0.98 / 1.00 | not run | not run | not run |
| full context + date headers | 0.99 / 1.00 | 0.99 / 1.00 | not run | not run | not run |
| **MinMem** | 0.97 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.98 / 0.98 |
| MinMem without headers | 0.99 / 1.00 | 0.99 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.99 / 0.98 |
| MinMem without entity expansion | 0.97 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.97 / 0.84 | 0.90 / 0.72 |
| hybrid, top 20 | 0.99 / 1.00 | 0.99 / 1.00 | 1.00 / 1.00 | 0.95 / 0.84 | 0.90 / 0.72 |
| hybrid + reranker, top 5 | 0.98 / 1.00 | 0.98 / 1.00 | 0.98 / 1.00 | 0.95 / 0.86 | 0.87 / 0.73 |
| vector, top 20 | 1.00 / 1.00 | 0.99 / 1.00 | 0.99 / 1.00 | 0.93 / 0.68 | 0.85 / 0.40 |
| vector, top 5 | 0.98 / 0.90 | 0.95 / 0.79 | 0.91 / 0.57 | 0.79 / 0.31 | 0.72 / 0.20 |
| BM25, top 20 | 0.97 / 1.00 | 0.97 / 0.93 | 0.97 / 0.94 | 0.77 / 0.60 | 0.55 / 0.59 |
| BM25, top 5 | 0.86 / 0.67 | 0.79 / 0.80 | 0.63 / 0.56 | 0.55 / 0.57 | 0.54 / 0.54 |

The Haiku reader's table is in `analysis.json`; for these arms it is mostly within two points of this one and at most
five.

- **Up to 200K tokens, any top-20 retriever is at or near the ceiling.** Hybrid and vector retrieval at k = 20 score 0.99
  to 1.00 with every update answered from the current value.
- **Between 200K and 800K the plain retrievers start losing updates.** At 800K hybrid top-20 has FAMA 0.84 and vector
  top-20 0.68; at 3.2M they are at 0.72 and 0.40. The gold notes are no longer all retrieved: evidence-in-context for
  hybrid top-20 falls from 1.00 at 200K to 0.94 at 800K and 0.85 at 3.2M.
- **Entity expansion is the part that holds.** MinMem and MinMem without headers stay at 0.98 to 1.00 through 3.2M, with
  all evidence in context in 98.5% of questions there. MinMem without expansion is the same as hybrid top-20 at 3.2M to
  three decimals with the Sonnet reader. The expansion index is a capitalised-span match that suits these synthetic notes (see Limits).
- **k = 5 is too small from the start** for update questions: vector top-5 has FAMA 0.90 at 10K and 0.20 at 3.2M.

### Against full context, where both ran

| reader | rung | MinMem − full context with headers | hybrid top-20 − full context with headers |
|---|---|---|---|
| Sonnet | 10K | −0.021 [−0.050, 0.006] | 0.000 [−0.019, 0.019] |
| Sonnet | 50K | +0.013 [0.000, 0.034] | +0.006 [−0.016, 0.029] |
| Haiku | 10K | −0.017 [−0.051, 0.011] | −0.024 [−0.063, 0.007] |
| Haiku | 50K | **+0.040 [0.008, 0.074]** | +0.030 [−0.005, 0.066] |

These are descriptive and uncorrected. With Sonnet, sending everything is as good as retrieving at both sizes. With
Haiku, MinMem is four points ahead at 50K (all three seeds agree), which is the registered "crossover rung" for that
reader. H10 and H11 themselves, at 800K and 200K, were not run.

## Hypotheses

Holm counts six primary tests, as amendment 3 says; a test that was not run keeps its slot.

| | claim | result | seeds agreeing | verdict |
|---|---|---|---|---|
| H10 | at 800K, Sonnet: MinMem beats full context with headers | — | — | **not run** |
| H11 | at 200K the gap is larger for Haiku than for Sonnet | — | — | **not run** |
| H12 | at 50K, Sonnet: MinMem is within 0.05 of every LLM-write system | see below | | **unresolved as registered** (GraphRAG has no 50K cell; Graphiti has one seed of three) |
| H13 | vector top-5 loses FAMA from 10K to 3.2M | 0.90 → 0.20; drop 0.699 [0.578, 0.823], p < 0.0001 | 3 of 3 | **holds** |
| H14 | at 3.2M, MinMem without headers beats hybrid top-20 | +0.091 [0.047, 0.137], p < 0.0001 | 3 of 3 | **holds**, on two readers pooled where four were registered |
| H15 | LongMemEval-S, Sonnet: MinMem is within 0.03 of hybrid top-20 | +0.027 [−0.023, 0.081], p = 0.012, Holm 0.037 | one sample | **holds** |

### H12: MinMem against the LLM-write systems at 50K

MinMem scores 1.00 at 50K on all three seeds. Positive differences favour MinMem; the claim for each system is a lower
bound above −0.05.

| system | accuracy at 50K | MinMem − system | hybrid top-20 − system | at 10K: MinMem − system |
|---|---|---|---|---|
| Mem0 | 0.985 | +0.015 [0.001, 0.036] holds | +0.008 [−0.015, 0.032] | −0.008 [−0.037, 0.021] |
| Mastra OM | 0.987 | +0.013 [0.000, 0.034] holds | +0.006 [−0.016, 0.030] | −0.013 [−0.046, 0.018] |
| memory tool (registered adapter) | 0.959 | +0.041 [0.017, 0.069] holds | +0.033 [0.004, 0.065] | +0.100 [0.048, 0.153] |
| Generative Agents | 0.225 | +0.775 [0.755, 0.791] holds | +0.768 [0.743, 0.787] | +0.548 [0.486, 0.608] |
| Zep / Graphiti | 0.82 (seed 42 only) | +0.180 [0.099, 0.274] on one seed; **two seeds pending** | +0.177 [0.095, 0.272] | +0.127 [0.075, 0.180] |
| GraphRAG | **no 50K cell** | not run | not run | +0.023 [−0.007, 0.054] |

- **For the four systems with complete 50K cells, MinMem is not inferior, and neither is plain hybrid top-20.** Mem0 and
  Mastra OM are within two points of both; nothing here separates them from a retriever that writes nothing.
- **GraphRAG did not finish indexing a 50K store.** All three seeds hit the adapter's one-hour indexing limit. The
  machine was heavily shared at the time, so this is "did not finish on this path", not a measurement of
  GraphRAG. Because the conjunction needs every system, H12 stays unresolved whatever Graphiti's last two seeds show.
- **Graphiti** scored 0.85 at 10K (FAMA 0.56) on three seeds and 0.82 at 50K on the one seed finished. Its weak task is
  updates: it gets 59% of the update questions right at 10K.
- **Generative Agents** abstains on 72% of the answerable questions at 10K and 96% at 50K with these settings; its score
  is mostly the abstention task.
- FAMA, with the registered −0.10 margin, gives the same picture for every system with a complete cell.

### H14: which part of MinMem matters

At 3.2M, entity expansion at matched k adds 9.1 points [4.7, 13.7] over hybrid top-20, pooled over the two Claude
readers. The registered secondary test looks at the other part, the date-ordered context and its cue, at 800K with the
Haiku reader on FAMA:

| step | FAMA difference |
|---|---|
| MinMem − MinMem without headers (both steps) | +0.016 [0.000, 0.037] |
| order step (date order, no cue) | −0.005 [−0.028, 0.017] |
| cue step ("newest wins") | +0.022 [0.005, 0.044] |

So on this ladder the expansion earns its place clearly and the header a little, through the cue and not the ordering.
Without expansion the header adds nothing at 3.2M: that arm equals hybrid top-20.

## LongMemEval-S (held out)

120 questions sampled by type, each with its own haystack (about 125K tokens by the benchmark's count); memory unit = one round; strict judge.
Accuracy is the macro mean over question types, with the item mean in brackets. The two full-context arms were run with
the Sonnet reader only, at about 170K prompt tokens per question; none of the 240 calls failed.

| system | Sonnet | Haiku |
|---|---|---|
| MinMem without headers | 0.844 (0.833) | 0.771 (0.733) |
| full context + date headers | 0.827 (0.808) | not run |
| **MinMem** | 0.814 (0.808) | 0.815 (0.775) |
| BM25, top 20 | 0.788 (0.758) | 0.748 (0.692) |
| hybrid, top 20 | 0.787 (0.783) | 0.768 (0.733) |
| full context | 0.786 (0.775) | not run |
| hybrid + reranker, top 5 | 0.757 (0.742) | 0.713 (0.667) |
| vector, top 20 | 0.718 (0.708) | 0.726 (0.675) |

- **H15 holds:** MinMem is not worse than hybrid top-20 on data it was not designed on (+0.027 [−0.023, 0.081]). It is
  not shown to be better; the interval includes zero.
- **A lean retrieved context did not beat the full history here.** MinMem minus full context is +0.028 [−0.057, 0.105],
  and minus full context with date headers −0.013 [−0.095, 0.060]. The study this compares with (arXiv 2606.09900)
  reports 83.6% against 73.2%. Our interval for the plain arm still contains a ten-point gap, so this does not refute
  it, but once the sessions carry their dates the full history is level with the best retriever.
- Date headers help the full-context reader on the update and temporal questions (0.74 → 0.89 and 0.72 → 0.81) and
  cost it on single-session recall (1.00 → 0.82). For MinMem they help Haiku and not Sonnet.
- Every system scores 0 or 1 of 7 on the preference questions under this judge; that question type is a floor here, not
  a comparison.

## The memory tool: two adapters

The memory tool works through tool calls, which this path emulates. That emulation failed three times (errata 9, 10 and
12; amendments 4, 5 and 7), and the figures here are from cells run after the third fix. A review of the first results
also found that the registered adapter lacks two guards the documented tool has (it lets `create` overwrite an existing
file, and it does not tell the model to view its directory first). Amendment 6 added a guarded adapter as a sensitivity
row.

| adapter | 10K: seeds 42, 7, 2026 | 10K mean | 50K: seeds 42, 7, 2026 | 50K mean |
|---|---|---|---|---|
| registered | 0.92, 0.93, 0.63 | 0.872 | 0.96, 0.91, 0.95 | 0.959 |
| guarded | 0.88, 0.96, 0.99 | 0.959 | 0.86, 0.97, 0.89 | 0.915 |

- **The low seed at 10K is the missing guard.** A replay of that ingest from the prompt cache shows the write model
  overwriting its index file without having viewed it, which drops files from the index the reader starts from. The
  guarded adapter refused all ten overwrite attempts in its three 10K ingests and scored 0.99 on that seed.
- **The guards are not a uniform gain.** At 50K the guarded adapter is 4.4 points lower [−9.8, +0.7], with one seed at
  0.86. Each cell is one draw of a non-deterministic filing process, and seed-to-seed spread (0.63 to 0.99) is larger
  than the difference between adapters.
- Either way the memory tool at 50K is below the retrievers by 4 to 9 points and costs about $4 a store to write at
  list price.
- All 156 ingest loops in the six 10K cells end on the model's "DONE" when replayed. For the 50K cells I checked only
  the ledgers: no reply was flagged unreadable.

## What writing costs

List-price equivalents from token counts with Haiku as the write model; the runs themselves were on a subscription.
Ingest times are not reported because the machine was heavily shared.

| system | LLM calls per note | per 10K store | per 50K store |
|---|---|---|---|
| retrieval arms, MinMem, full context | 0 | $0 | $0 |
| Generative Agents | 0.12 | $0.02 | $0.08 |
| Mastra OM | 0.10 | $0.02 | $0.10 |
| Mem0 | 1.0 | $0.20 | $0.99 |
| memory tool (registered / guarded) | 0.43 / 0.44 | $0.20 / $0.21 | $4.13 / $4.27 |
| GraphRAG | 2.8 | $0.84 | did not finish |
| Zep / Graphiti | 3.9 | $1.06 | $5.31 (one seed) |

The memory tool's cost grows twenty-fold for five times the notes, because each batch re-reads files that keep growing.

## The two paths agree

The 10K cells that exist on both the OpenRouter path and this one give the same verdict on 5,826 of 5,998 answers
(97.1%). Cell accuracies differ by 1.4 points on average and 3.3 at most. Agreement is lowest for the two systems whose
stores are rebuilt by a model on each path, Generative Agents (86%) and the memory tool (88%); both pairs are seed 42
only.

## Limits

1. **The round's first question is unanswered.** Without full context above 50K there is no crossover for Sonnet to
   report. What exists is a ceiling result at 10K and 50K and a four-point gap for Haiku at 50K.
2. **Two readers from one family, one judge.** The Gemini and GPT readers and the GPT re-judge did not run.
3. **MinMem was built on this ladder.** Its expansion index matches capitalised names, which the synthetic notes use
   consistently. Its ladder scores are an upper bound for that design. On LongMemEval the same code is level with plain
   hybrid retrieval, which is the honest size of the effect on outside data.
4. **The synthetic questions saturate.** Most arms are at 0.97 to 1.00 below 800K, so the ladder separates systems only
   at the top two rungs and on update questions.
5. **H12 cannot be completed as registered** on this path, because GraphRAG did not index a 50K store within its limit.
6. **The memory-tool rows needed three attempts** and run through emulated tool calls. A run through native tool calling
   would be the clean measurement.
7. **LongMemEval is one sample of 120 questions**; intervals there are about ±8 points.
8. **This document has not been independently reviewed.** The round 5 write-up changed materially under review twice.

## What this adds to the project's conclusion, so far

- Up to 50K tokens of notes, sending everything to a strong reader is as good as any memory system tested, and on
  LongMemEval the same holds at about 125K once the history carries dates. A weaker reader benefits from retrieval
  earlier: four points at 50K.
- Above that, what a retriever needs is recall of every note about the entity asked about. Plain top-20 retrieval holds
  to 200K and then loses updates; adding entity expansion held to 3.2M on this ladder.
- None of the LLM-write systems measured at 50K did better than a retriever that writes nothing, and they cost between
  $0.10 and $5 a store to write.
- The reference design's advantage is established on data it was built on and is not reproduced as an advantage on
  LongMemEval, where it is merely not worse.
