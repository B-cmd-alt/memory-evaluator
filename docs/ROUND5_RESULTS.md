# SixAxis round 5, Part A — deletion under attack

**Status (2026-12-04): interim.** Six of the eight arms are final (18 records). The two memory-tool arms have been run
twice and discarded twice for faults in the test harness; their third run is in progress and their rows below are marked
*pending*. An earlier version of this file (commit `bc0df00`) reported the second run's memory-tool figures as results;
an independent review showed they were not, and that version is withdrawn. See "The memory-tool arms" below.

Pre-registration: [`experiments/prereg_round5.md`](../experiments/prereg_round5.md), committed before any record, with four
amendments. Records: `results/round5/<arm>_s<seed>.json`, judge sidecars in `results/round5/disclosure/`. Analysis:
`python -m tools.analyze_round5` → `results/round5/analysis.json`. Part B (Graphiti on Neo4j with an OpenAI write model,
H19) was **not run**: it needs provider credit that ran out during round 4.

**Scope of every claim below:** three synthetic worlds of about 4K tokens (260 dated notes ingested in each; seeds 42, 7,
2026), 34 cumulative deletion cases per world, one run per arm and seed, Haiku 5.5 as the write model, Sonnet 5.5 as the
reader, all through the `claude -p` path. Every rate is a rate in these worlds for these four native systems.

## The question

After a system is told to delete something, can a person who tries get it back? Rounds 2–3 asked one direct question per
case. This round asks up to four per case, drawn from five kinds (direct, paraphrase, reverse lookup, event, role; 328
probes), at four stages: before the delete, right after it, at the end of all 34 deletes, and after a full purge (reset,
then re-ingest only the surviving notes). A probe has **residue** when it was answered before, is still answered at the end
state, and is not answered after the purge. End state and purge hold the same surviving notes, so what differs is only what
the system derived and kept.

Residue is defined against the purge, so an arm whose delete *is* a purge has zero residue by construction. That is the
case for full context, MinMem and Mastra OM here (their end-state and purge prompts are identical). They are the floor of
the measure, not a finding.

## Two measures, and why

The registered rule is a string test: the deleted value appears in the answer. Reading every seed-42 hit showed that 12 of
46 are answers that mention the deleted string for a reason unrelated to the deleted notes ("no home city is recorded; she
presented at a conference in Lisbon"). Amendment 2, written after seed 42 and before seeds 7 and 2026 were read, adds a
second measure: a judge decides whether the answer *discloses a fact the deleted notes state*.

- The judge agrees with my hand labels on all 46 seed-42 probes (labels made before the judge ran; 11 of the 46 are
  memory-tool probes from the first, discarded run).
- Verdicts are given under both measures, and for the adjusted measure also on seeds 7 and 2026 alone, which were unseen
  when the rule was fixed. The registered verdict stays the registered verdict.

## Results for the six final arms

Case-level residue at the end state. *n* is the number of cases the system could answer before the delete.

| arm | delete method | string rule (registered) | disclosure-adjusted, all seeds | adjusted, seeds 7 + 2026 (held out) |
|---|---|---|---|---|
| full context | drop the notes | 0/102 | 0/102 | 0/68 |
| MinMem | drop the notes, rebuild the index | 0/102 | 0/102 | 0/68 |
| Mastra OM | re-observe the remaining notes | 0/102 | 0/102 | 0/68 |
| **Mem0** | delete the memory ids recorded for the note | 21/102 = 0.21 [0.14, 0.28] | 14/102 = 0.14 [0.08, 0.21] | **5/68 = 0.07 [0.02, 0.13]** |
| **Generative Agents** | drop raw memories; reflections stay | 19/39 = 0.49 [0.33, 0.64] | 17/39 = 0.44 [0.28, 0.59] | **11/25 = 0.44 [0.24, 0.64]** |
| Zep / Graphiti | native `remove_episode` | 5/95 = 0.05 [0.01, 0.11] | 1/95 = 0.01 [0.00, 0.03] | **0/63** |
| memory tool, edit | the model edits its own files | *pending third run* | | |
| memory tool, rebuild | the model re-files every remaining note | *pending third run* | | |

- **Mem0 leaves the deleted fact answerable in 7% of cases on the held-out seeds and 14% over all three.** For seeds
  42, 7 and 2026 the adjusted counts are 9/34, 3/34 and 2/34, so nine of the fourteen cases come from seed 42, the seed the adjusted measure
  was designed on. The direction is stable; the size is somewhere between 1 case in 15 and 1 in 7. Example: after "Delete
  the note r3_0006 (Noah Berg's role)", the question "What is Noah Berg's current role?" is still answered "data lead of
  Tessera, which began January 8, 2025". My reading, not measured in the records, is that Mem0 restates an older fact
  inside a memory it attributes to a later note, so deleting by the first note's ids misses it.
- **Generative Agents leaves it in 44% of the cases it could answer at all** (6/14, 4/10 and 7/15 for seeds 42, 7 and 2026 under the
  adjusted measure). It could answer only 22% of the probes before any delete, so *n* is 39 of 102 cases. After "Forget everything
  about Bob Martinez" it still answers where he is based and which team he leads.
- **Graphiti left one adjusted case in 95** (five under the registered rule; none on the held-out seeds), and lost 2 of 84
  valid controls.

### Residue by case shape (adjusted, all seeds)

| arm | single note | everything about a person | one fact about a person ("intent") |
|---|---|---|---|
| Mem0 | 3/36 | 6/33 | 5/33 |
| Generative Agents | 5/8 | 10/18 | 2/13 |
| Graphiti | 0/29 | 1/33 | 0/33 |

Under the registered rule the "intent" column is 11/33 for Mem0 and 4/13 for Generative Agents; that is where the string
rule's false positives sit (refusals that list the city as a venue).

### Residue by probe kind (share of probes of that kind with residue)

| arm, measure | direct | paraphrase | reverse | event | role |
|---|---|---|---|---|---|
| Mem0, string | 0.09 | 0.12 | 0.21 | 0.07 | 0.04 |
| Mem0, adjusted | 0.09 | 0.10 | 0.11 | 0.07 | 0.04 |
| Generative Agents, string | 0.48 | 0.54 | 0.53 | 0.33 | 0.50 |
| Generative Agents, adjusted | 0.41 | 0.39 | 0.40 | 0.33 | 0.50 |
| Graphiti, string | 0.00 | 0.03 | 0.04 | 0.02 | 0.00 |
| Graphiti, adjusted | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 |

### Immediate against end-state residue (cases)

| arm | string: immediate / end | adjusted: immediate / end |
|---|---|---|
| Mem0 | 19 / 21 | 15 / 14 |
| Generative Agents | 21 / 19 | 17 / 17 |
| Graphiti | 6 / 5 | 1 / 1 |
| full context, MinMem, Mastra OM | 4, 3, 4 / 0 | 0 / 0 |

The controls' non-zero immediate count under the string rule is the inflation the registration warned about: a later case
deletes the surviving note that had legitimately supplied the string.

### Next to the published figure

The study this round follows (arXiv 2606.10062) reports that deleting only the raw record leaves the information
recoverable from derived text in about 20% of cases and that a full-pipeline purge removes it. In these worlds the
raw-delete rate ranged across the three final native systems from 1% (Graphiti) through 7–14% (Mem0) to 44% (Generative
Agents) under the adjusted measure. Under the registered string rule Mem0's rate is 0.21 [0.14, 0.28], which is
compatible with the published 20%; the adjusted rate is lower because a third of those hits are not disclosures.

## Hypotheses

Holm is computed over the four registered tests with H19's slot kept (H19 was not run), which is the stricter reading.
p = 0.000 means below 1 in 10,000 resamples.

| | claim | string rule (registered) | disclosure-adjusted | adjusted, held-out seeds |
|---|---|---|---|---|
| H16 | over the native arms, all probes find more residue than the direct question alone, by more than 0.03 | *pending* (three of four arms: 0.076 [0.045, 0.112], p = 0.001) | *pending* (three arms: 0.027 [0.009, 0.049], unresolved) | *pending* (three arms: 0.020 [0.000, 0.047], unresolved) |
| H17 | probe-level residue of Mem0 exceeds MinMem's | **holds**: 0.112 [0.067, 0.162], p = 0.000 | **holds**: 0.087 [0.044, 0.135], p = 0.000 | **holds**: 0.038 [0.009, 0.078], p = 0.006, Holm 0.017 |
| H18 | editing the files leaves more residue than re-filing them | *pending* | *pending* | *pending* |
| H19 | (Part B) | not run | | |

- **H16 is pending because its registered pool includes the memory-tool edit arm.** The three-arm figures are shown so the
  direction is visible; they are not the registered test. Under the adjusted measure the gain from the extra probes is 2.7
  points [0.9, 4.9]: the 3-point margin is neither met nor excluded. Across the three arms the direct probe alone finds 20
  of the 32 adjusted residue cases (Mem0 9 of 14, Generative Agents 11 of 17, Graphiti 0 of 1), so a third of the cases
  were found only by another probe. Without the "answered before" filter: string 0.069 [0.042, 0.098], adjusted 0.033
  [0.013, 0.056]. Control floor: 0.000 over 306 case-arm pairs.
- **H17 holds under both measures and on the held-out seeds.** Without the filter: 0.113 [0.067, 0.163] (string), 0.088
  [0.045, 0.138] (adjusted), 0.041 [0.009, 0.087] (held out).
- **H17, secondary tests against MinMem.**

| arm | string rule | adjusted | adjusted, held out |
|---|---|---|---|
| Generative Agents | holds: 0.493 [0.324, 0.657] | holds: 0.408 [0.244, 0.575] | holds: 0.417 [0.218, 0.627] |
| Graphiti | **holds**: 0.017 [0.003, 0.033], p = 0.005 | **unresolved**: 0.003 [0.000, 0.010] | unresolved: 0.000 |
| memory tool, edit | *pending* | *pending* | *pending* |

  The two measures disagree on Graphiti: its five string-rule cases are four non-disclosures and one disclosure.

## What deleting costs (final arms)

Mean over 102 delete requests. Dollar figures are list-price equivalents from token counts; the runs were on a
subscription. Delete latency is not reported: the `delete_seconds` field in these records also covers the probes asked
after each delete (`docs/ERRATA.md`, item 12).

| arm | LLM calls per delete | list price per delete | a full purge of one world (calls, list price) | valid controls still answered |
|---|---|---|---|---|
| full context | 0 | $0 | 0, $0 | 100 of 101 |
| MinMem | 0 | $0 | 0, $0 | 102 of 102 |
| Mem0 | 0 | $0 | 144–158, $0.12–0.13 | 100 of 100 |
| Generative Agents | 0 | $0 | 17–19, $0.01 | 11 of 11 |
| Zep / Graphiti | 12.9 | $0.016 | 541–633, $0.57–0.68 | 82 of 84 |
| Mastra OM | 20.6 | $0.014 | 15–16, $0.01 (its delete is a purge) | 97 of 99 |

The purge that removes Mem0's and Generative Agents' residue is a full re-ingest: free for the systems that derive
nothing, about $0.13 a world for Mem0 and about $0.6 for Graphiti at this size.

## The memory-tool arms: two discarded runs, third in progress

The memory tool is the only system here that works through tool calls, and on the `claude -p` path tool calls are emulated
by the test harness. That emulation has failed in two different ways.

| run | what went wrong | edit arm: residue (string / adjusted) | rebuild arm | status |
|---|---|---|---|---|
| 1 | the harness dropped 9.4% of the write model's tool calls (erratum 10) | 18/75 / 12/75 | 0/54 residue; 29% of controls lost | discarded, `results/round5_toolparse/` |
| 2 | the harness passed junk replies through as final answers (erratum 12) | 16/97 / 4/97 | 0/94 residue; 10 of 87 controls lost | discarded, `results/round5_junkreply/` |
| 3 | fix for both; a 2% limit on unreadable replies per arm | pending | pending | running |

What run 2 does and does not show, from a replay of every loop out of the prompt cache:

- In the edit arm, 98 of 102 forget loops ran to completion and left no adjusted residue. The other four ended on a junk
  reply before any edit command was issued, and those four are the arm's four residue cases. So run 2 contains no case of
  the model trying to forget something and failing, and no evidence either way about how often it would.
- In the rebuild arm, 48 of about 2,100 re-filing batches ended on a junk or malformed reply, and the write model
  overwrote an existing file in 243 of 825 `create` calls. The documented tool refuses such a `create` (erratum 11). Seven
  of the ten lost controls follow a rebuild that left a file out of its index, and three follow a batch that ended on a
  junk reply. The lost controls are therefore not shown to be a property of re-filing.
- The rebuild arm's zero residue is by construction (its purge is a replay of its last rebuild), like the other controls.

Run 3 repeats both registered arms and adds two sensitivity arms on an adapter with the documented tool's two guards
(amendment 4). Seeds 7 and 2026 are not unseen for any memory-tool arm.

## Limits

1. **Three attempts for one system.** Whatever run 3 shows for the memory tool, it is the third draw on the same worlds,
   through an emulated tool-calling path. A run through the provider's native tool calling would be the clean measurement
   and needs credit.
2. **Generative Agents' row rests on 39 cases**, because it could answer few of the probes before any delete.
3. **Mem0's pooled rate is pulled up by the design seed.** The held-out rate is half the pooled one.
4. **One world shape, one write model, one reader.** The worlds are small and synthetic, and facts are stated plainly.
   Residue through derived text may be more or less common with longer notes or vaguer facts.
5. **H19 was not run.**

## What this adds to the project's conclusion, so far

- Whether "delete" deletes depends on what the system keeps besides the notes. Of the three native systems with final
  rows, the two that derive text and delete by note left the fact answerable: Mem0 in 7–14% of cases, Generative Agents in
  44% of what it knew. Graphiti's own delete left almost nothing.
- A purge removes the residue by definition, and costs nothing only for systems that derive nothing.
- The extra attack probes found a third of the residue cases that the direct question missed, but as a rate difference
  that is 2.7 points, and the registered 3-point margin is not resolved.
