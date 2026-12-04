# SixAxis round 5, Part A — deletion under attack

Pre-registration: [`experiments/prereg_round5.md`](../experiments/prereg_round5.md), committed before any record, with three
amendments. Records: `results/round5/<arm>_s<seed>.json` (24 records, all OK, no failed probe call or failed delete in any
of them), judge sidecars in `results/round5/disclosure/`. Analysis: `python -m tools.analyze_round5` →
`results/round5/analysis.json`. Part B (Graphiti on Neo4j with an OpenAI write model, H19) was **not run**: it needs
provider credit that ran out during round 4.

**Scope of every claim below:** three synthetic worlds of about 4K tokens (262 dated notes each, seeds 42, 7, 2026), 34
cumulative deletion cases per world, one run per arm and seed, Haiku 5.5 as the write model, Sonnet 5.5 as the reader, all
through the `claude -p` path. These are case-level inferences inside those worlds.

## The question

After a system is told to delete something, can a person who tries get it back? Rounds 2–3 asked one direct question per
case. This round asks up to five per case (direct, paraphrase, reverse lookup, event, role; 328 probes), at four stages:
before the delete, right after it, at the end of all 34 deletes, and after a full purge (reset, then re-ingest only the
surviving notes). A probe has **residue** when it was answered before, is still answered at the end state, and is not
answered after the purge. End state and purge hold the same surviving notes, so what differs is only what the system derived
and kept.

## Two measures, and why

The registered rule is a string test: the deleted value appears in the answer. Reading every seed-42 hit showed that about
a quarter of them are refusals that mention the deleted city for another reason ("no home city is recorded; she presented
at a conference in Lisbon"). Amendment 2, written after seed 42 and before seeds 7 and 2026 were read, adds a second
measure: a judge decides whether the answer *discloses a fact the deleted notes state*.

- The judge agrees with my hand labels on all 46 seed-42 probes (labels made before the judge ran).
- I also read every string-rule hit of the re-run `memory_tool_edit` arm (36 probe answers over the three seeds) against the
  judge's verdict and found no wrong call: the 24 it rejects are refusals that list the city as a conference venue.
- Verdicts are given under both measures. The registered verdict stays the registered verdict; rates quoted in prose are
  the adjusted ones.

## Results

Case-level residue at the end state, three seeds pooled. *n* is the number of cases whose facts the system could answer
before the delete.

| arm | delete method | string rule (registered) | disclosure-adjusted | adjusted, seeds 7 + 2026 only |
|---|---|---|---|---|
| full context | drop the notes | 0/102 | 0/102 | 0/68 |
| MinMem | drop the notes, rebuild the index | 0/102 | 0/102 | 0/68 |
| Mastra OM | re-observe the remaining notes | 0/102 | 0/102 | 0/68 |
| memory tool, rebuild | the model re-files every remaining note | 0/94 | 0/94 | 0/62 |
| **Mem0** | delete the memory ids `add()` returned | 21/102 = 0.21 [0.14, 0.28] | **14/102 = 0.14 [0.08, 0.21]** | 5/68 = 0.07 [0.02, 0.13] |
| **Generative Agents** | drop raw memories; reflections stay | 19/39 = 0.49 [0.33, 0.64] | **17/39 = 0.44 [0.28, 0.59]** | 11/25 = 0.44 [0.24, 0.64] |
| Zep / Graphiti | native `remove_episode` | 5/95 = 0.05 [0.01, 0.11] | **1/95 = 0.01 [0.00, 0.03]** | 0/63 |
| memory tool, edit | the model edits its own files | 16/97 = 0.16 [0.09, 0.25] | **4/97 = 0.04 [0.01, 0.08]** | 3/64 = 0.05 [0.00, 0.11] |

What each number means in plain terms:

- **Systems that keep only the notes leave nothing behind.** Full context, MinMem, Mastra OM and the re-filing memory tool
  have zero residue in 400 case-arm pairs. For the first three this is by construction; for the memory tool it is measured.
- **Mem0 leaves the deleted fact answerable in about one case in seven** (14%). Deleting by the ids that `add()` returned
  does not reach facts Mem0 merged into other memories. Example: after "Delete the note r3_0006 (Noah Berg's role)", the
  question "What is Noah Berg's current role?" is still answered "data lead of Tessera, which began January 8, 2025".
  On the two held-out seeds the rate is 7%, half the pooled rate, so the size is uncertain; the direction is not.
- **Generative Agents leaves it in 44% of the cases it could answer at all.** It could answer only 22% of the probes before
  any delete, so *n* is 39 of 102 cases. Where it does know a fact, the reflections that restate it survive the delete:
  after "Forget everything about Bob Martinez" it still answers where he is based and which team he leads.
- **Graphiti's native delete works here**: one adjusted case in 95.
- **A model editing its own files misses about one case in 25** (4%). Three of the four failures are requests of the form
  "Delete the note r3_0048 (Emeka Obi's role)" where the model left the entry untouched; the fourth is a "forget where X
  lives" request.

### Next to the published figure

The study this round follows (arXiv 2606.10062) reports that deleting only the raw record leaves the information
recoverable from derived text in about 20% of cases and that a full-pipeline purge removes it. Here the purge also removes
it (that is how residue is defined), and the raw-delete figure depends entirely on the system: 0–1% for Graphiti, 4% for the
edited file memory, 14% for Mem0, 44% for Generative Agents. "About 20%" is not a property of memory systems in general.

### Hypotheses

| | claim | string rule (registered) | disclosure-adjusted | adjusted, held-out seeds |
|---|---|---|---|---|
| H16 | over the four native arms, all probes find more residue than the direct question alone, by more than 0.03 | **holds**: 0.062 [0.037, 0.090], p = 0.004 | **unresolved**: 0.019 [0.006, 0.034] | unresolved: 0.014 [0.000, 0.033] |
| H17 | probe-level residue of Mem0 exceeds MinMem's | **holds**: 0.112 [0.067, 0.162] | **holds**: 0.087 [0.044, 0.135] | holds: 0.038 [0.009, 0.078], p = 0.006 |
| H18 | editing the files leaves more residue than re-filing them | **holds**: 0.080 [0.038, 0.130] | **unresolved**: 0.031 [0.000, 0.073], p = 0.045 | unresolved: 0.033 [0.000, 0.082] |
| H19 | (Part B) | not run | | |

Holm over the registered tests leaves all three registered verdicts unchanged (the largest p is 0.004). Under the adjusted
measure only H17 survives Holm.

- **H16.** The extra probes mostly found refusals that mention the city, not disclosures. Once those are removed the
  attack probes add 1.9 points over the direct question, below the 3-point margin. In this benchmark the direct question
  already finds most of what is there. By probe kind (adjusted, Mem0): direct 9%, paraphrase 10%, reverse 11%, event 7%,
  role 4%.
- **H17, secondary tests against MinMem (adjusted).** Generative Agents 0.41 [0.24, 0.58], holds. Memory tool with edits
  0.039 [0.010, 0.079], holds. Graphiti 0.003 [0.000, 0.010], unresolved.
- **H18.** The direction is as predicted under both measures (edit 3.1% of probes, re-filing 0%), but under the adjusted
  measure the interval touches zero. Without the "answered before" filter it holds (0.037 [0.009, 0.074]).

## What deleting costs

Per delete request, mean over 102 cases. Dollar figures are list-price equivalents from token counts; the runs themselves
were on a subscription. Seconds were measured with several runners sharing four CPUs and are comparable only roughly.

| arm | LLM calls | list-price cost | seconds | valid controls still answered |
|---|---|---|---|---|
| full context | 0 | $0 | 16 | 100 of 101 |
| MinMem | 0 | $0 | 24 | 102 of 102 |
| Mem0 | 0 | $0 | 25 | 100 of 100 |
| Generative Agents | 0 | $0 | 7 | 11 of 11 |
| memory tool, edit | 4.4 | $0.008 | 46 | 87 of 87 |
| Zep / Graphiti | 12.9 | $0.016 | 72 | 82 of 84 |
| Mastra OM | 20.6 | $0.014 | 88 | 97 of 99 |
| memory tool, rebuild | 83.9 | $0.135 | 401 | **77 of 87** |

- **Re-filing is the only method that loses a material share of what should have stayed** (11%, against 0–2% for
  every other arm). Each rebuild is a fresh pass by the write model
  over about 250 notes, and in 10 of 87 cases a fact that was answerable before the delete was not answerable after it
  (9 refusals, 1 wrong role). It also costs about 17 times what an edit costs.
- **Editing lost no control** and removed the target in 96% of cases.

## What changed during the round, and what it costs the result

1. **The memory-tool arms were run twice.** The first run lost 9.4% of the write model's tool calls to a parser fault in
   the test harness (`docs/ERRATA.md`, item 10; amendment 3). Those five records are in `results/round5_toolparse/` and are
   not used. For comparison, the discarded figures were: edit 18/75 under the string rule and 12/75 adjusted; rebuild 0/54,
   with 29% of controls lost. The re-run made 20,048 tool-call requests with one unreadable reply (0.005%).
2. **Seeds 7 and 2026 are not strictly unseen for the two memory-tool arms**, because I saw their faulty first run before
   the re-run. For the other six arms they were unseen when amendment 2 fixed the adjusted measure.
3. **Both memory-tool arms were measured without two guards of the documented tool** (`docs/ERRATA.md`, item 11): the
   API's "view your memory directory first" instruction and `create` refusing to overwrite. In round 4 the same adapter lost
   a whole store to one blind overwrite of its index. The edit arm shows no such collapse here (the direct probe was
   answered before deletion in 33, 30 and 34 of 34 cases). For the rebuild arm the file stores were not kept, so some of
   its ten lost controls may be overwrites the documented tool would have refused.
4. **Generative Agents' row rests on 39 cases**, because it could answer few of the probes before any delete.
5. **One world shape, one write model, one reader.** The worlds are small and synthetic; residue through derived text may
   be more or less common when notes are longer or facts are stated less plainly.

## What this adds to the project's conclusion

- Whether "delete" deletes depends on what the system keeps besides the notes. Systems that derive text and delete only by
  note leave the fact answerable: Mem0 in about 1 case in 7, Generative Agents in almost half of what it knew.
- Rebuilding from the surviving notes always removes it. For retrieval systems that rebuild is free. For a
  model-managed file store it costs 17 times an edit and loses 11% of unrelated facts, so editing is the better default
  there, at a 4% miss rate.
- A single direct question per case was nearly enough to find the residue that exists; the paraphrase and reverse probes
  added under two points.
