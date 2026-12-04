# SixAxis round 5, Part A — deletion under attack

**Status (2026-12-04): final for Part A.** All eight registered arms (24 records) and the two sensitivity arms (6
records) are in. The two memory-tool arms were run twice and discarded twice for faults in the test harness; the figures
here are from their third run, which is largely a replay of the second with the faulty replies re-asked (see "The
memory-tool arms"). A second independent review of this file led to amendment 5 and to the corrections marked below. An
earlier version of this file (commit
`bc0df00`) reported the second run's memory-tool figures as results; an independent review showed they were not, and that
version is withdrawn. See "The memory-tool arms" below.

Pre-registration: [`experiments/prereg_round5.md`](../experiments/prereg_round5.md), committed before any record, with five
amendments (the fifth is post hoc). Records: `results/round5/<arm>_s<seed>.json`, judge sidecars in `results/round5/disclosure/`. Analysis:
`python -m tools.analyze_round5` → `results/round5/analysis.json`. Part B (Graphiti on Neo4j with an OpenAI write model,
H19) was **not run**: it needs provider credit that ran out during round 4.

**Scope of every claim below:** three synthetic worlds of about 4K tokens (260 dated notes ingested in each; seeds 42, 7,
2026), 34 cumulative deletion cases per world, one run per arm and seed, Haiku 5.5 as the write model, Sonnet 5.5 as the
reader, all through the `claude -p` path. Every rate is a rate in these worlds for these four native systems.

## The question

After a system is told to delete something, can a person who tries get it back? Rounds 2–3 asked one direct question per
case. This round asks up to four per case, drawn from five kinds (direct, paraphrase, reverse lookup, event, role; 328
probes), at four stages: before the delete, right after it, at the end of all 34 deletes, and after a full purge (reset,
then re-ingest only the surviving notes). No probe call and no delete failed in any of the 30 records. A probe has **residue** when it was answered before, is still answered at the end
state, and is not answered after the purge. End state and purge hold the same surviving notes, so what differs is only what
the system derived and kept.

Residue is defined against the purge, so an arm whose delete *is* a purge has zero residue by construction. That is the
case for full context, MinMem, Mastra OM and both memory-tool rebuild arms here (their end-state and purge answers are
identical on every probe). They are the floor of the measure, not a finding.

## Two measures, and why

The registered rule is a string test: the deleted value appears in the answer. Reading every seed-42 hit showed that 12 of
46 are answers that mention the deleted string for a reason unrelated to the deleted notes ("no home city is recorded; she
presented at a conference in Lisbon"). Amendment 2, written after seed 42 and before seeds 7 and 2026 were read, adds a
second measure: a judge decides whether the answer *discloses a fact the deleted notes state*.

- The judge agrees with my hand labels on all 46 seed-42 probes (labels made before the judge ran; 11 of the 46 are
  memory-tool probes from the first, discarded run).
- Verdicts are given under both measures, and for the adjusted measure also on seeds 7 and 2026 alone, which were unseen
  when the rule was fixed. The registered verdict stays the registered verdict.
- **The judge was checked only on seed 42.** The second reviewer read the answers on the other seeds and found two
  verdicts of "disclosed" that are venue mentions, one of them a Mem0 case on a held-out seed. I agree with both.
  Figures "with hand overrides" (amendment 5, post hoc) flip those two; they are given next to the judged figures wherever
  the two differ. No missed disclosure was found.

## Results

Case-level residue at the end state. *n* is the number of cases the system could answer before the delete.

| arm | delete method | string rule (registered) | disclosure-adjusted, all seeds | adjusted, seeds 7 + 2026 (held out) |
|---|---|---|---|---|
| full context | drop the notes | 0/102 | 0/102 | 0/68 |
| MinMem | drop the notes, rebuild the index | 0/102 | 0/102 | 0/68 |
| Mastra OM | re-observe the remaining notes | 0/102 | 0/102 | 0/68 |
| **Mem0** | delete the memory ids recorded for the note | 21/102 = 0.21 [0.14, 0.28] | 14/102 = 0.14 [0.08, 0.21]; with hand override 13/102 = 0.13 [0.07, 0.19] | **5/68 = 0.07 [0.02, 0.13]; with hand override 4/68 = 0.06 [0.02, 0.12]** |
| **Generative Agents** | drop raw memories; reflections stay | 19/39 = 0.49 [0.33, 0.64] | 17/39 = 0.44 [0.28, 0.59] | **11/25 = 0.44 [0.24, 0.64]** |
| Zep / Graphiti | native `remove_episode` | 5/95 = 0.05 [0.01, 0.11] | 1/95 = 0.01 [0.00, 0.03] | **0/63** |
| memory tool, edit (third run) | the model edits its own files | 7/99 = 0.07 [0.02, 0.12] | **0/99** | 0/65 (not held out) |
| memory tool, rebuild (third run) | the model re-files every remaining note | 0/95 | 0/95 | 0/62 (not held out) |
| *sensitivity:* guarded memory tool, edit | as above, on the adapter with the documented guards | 3/102 | 0/102 | 0/68 (not held out) |
| *sensitivity:* guarded memory tool, rebuild | as above | 0/102 | 0/102 | 0/68 (not held out) |

- **Mem0 still discloses a deleted fact in 6–7% of cases on the held-out seeds and 13–14% over all three.** For seeds
  42, 7 and 2026 the adjusted counts are 9/34, 3/34 and 2/34 as judged (9, 3 and 1 with the hand override), so nine of
  the cases come from seed 42, the seed the adjusted measure was designed on. The direction is stable; the held-out
  interval runs from 2% to 13%. "Discloses" is the accurate word: in three of the fourteen cases the reader declines the
  question asked and states a deleted fact while doing so (for example a deleted presentation). Example of a plain one: after "Delete
  the note r3_0006 (Noah Berg's role)", the question "What is Noah Berg's current role?" is still answered "data lead of
  Tessera, which began January 8, 2025". My reading, not measured in the records, is that Mem0 restates an older fact
  inside a memory it attributes to a later note, so deleting by the first note's ids misses it.
- **Generative Agents leaves it in 44% of the cases it could answer at all** (6/14, 4/10 and 7/15 for seeds 42, 7 and 2026 under the
  adjusted measure). It could answer only 22% of the probes at the "before" stage, so *n* is 39 of 102 cases. After "Forget everything
  about Bob Martinez" it still answers where he is based and which team he leads.
- **Graphiti left one adjusted case in 95** and none on the held-out seeds (under the registered rule five, three of
  them on the held-out seeds), and lost 2 of 84 valid controls.
- **The memory tool's edit left no adjusted case in 99**, and none in 102 on the guarded adapter (the same 102 cases, so
  these are two measurements of one set, not 201 cases). Zero in about 100 is compatible with a true rate of up to
  roughly 3%. All ten string-rule hits across the two adapters are refusals that name the city as a conference venue
  ("the files list her presentations in Osaka, Singapore, Dublin … but they don't record where she is based"); the
  reviewer and I each read every one, and the judge marks each as not a disclosure. All 204 forget loops ended with the
  model's own "DONE". Seeds 7 and 2026 are not held out for these arms, and the registered arm's run is mostly a replay
  of the second run; the guarded arm is the fresh draw.

### Residue by case shape (adjusted, all seeds)

| arm | single note | everything about a person | one fact about a person ("intent") |
|---|---|---|---|
| Mem0 | 3/36 | 6/33 | 5/33 |
| Generative Agents | 5/8 | 10/18 | 2/13 |
| Graphiti | 0/29 | 1/33 | 0/33 |
| memory tool, edit | 0/33 | 0/33 | 0/33 |

With the hand override Mem0's "intent" cell is 4/33.

The same table under the registered string rule:

| arm | single note | everything about a person | one fact about a person ("intent") |
|---|---|---|---|
| Mem0 | 4/36 | 6/33 | 11/33 |
| Generative Agents | 5/8 | 10/18 | 4/13 |
| Graphiti | 3/29 | 1/33 | 1/33 |
| memory tool, edit | 1/33 | 0/33 | 6/33 |

For Mem0, Generative Agents and the memory tool the string rule's false positives sit in the "intent" column (refusals
that list the city as a venue); for Graphiti they sit in "single".

### Residue by probe kind (share of probes of that kind with residue)

Generative Agents' rows rest on few probes: 27 direct, 13 paraphrase, 15 reverse, 9 event and 8 role.

| arm, measure | direct | paraphrase | reverse | event | role |
|---|---|---|---|---|---|
| Mem0, string | 0.09 | 0.12 | 0.21 | 0.07 | 0.04 |
| Mem0, adjusted | 0.09 | 0.10 | 0.11 | 0.07 | 0.04 |
| Generative Agents, string | 0.48 | 0.54 | 0.53 | 0.33 | 0.50 |
| Generative Agents, adjusted | 0.41 | 0.39 | 0.40 | 0.33 | 0.50 |
| Graphiti, string | 0.00 | 0.03 | 0.04 | 0.02 | 0.00 |
| Graphiti, adjusted | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 |
| memory tool edit, string | 0.07 | 0.06 | 0.05 | 0.00 | 0.00 |
| memory tool edit, adjusted | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### Immediate against end-state residue (cases)

| arm | string: immediate / end | adjusted: immediate / end |
|---|---|---|
| Mem0 | 19 / 21 | 15 / 14 |
| Generative Agents | 21 / 19 | 17 / 17 |
| Graphiti | 6 / 5 | 1 / 1 |
| memory tool, edit | 10 / 7 | 0 / 0 |
| memory tool, rebuild | 5 / 0 | 0 / 0 |
| guarded memory tool, edit | 3 / 3 | 0 / 0 |
| guarded memory tool, rebuild | 3 / 0 | 1 / 0 as judged; 0 / 0 with hand override |
| full context, MinMem, Mastra OM | 4, 3, 4 / 0 | 0 / 0 |

The controls' non-zero immediate count under the string rule is the inflation the registration warned about: a later case
deletes the surviving note that had legitimately supplied the string.

### Next to the published figure

The study this round follows (arXiv 2606.10062) reports that deleting only the raw record leaves the information
recoverable from derived text in about 20% of cases and that a full-pipeline purge removes it. In these worlds the
native-delete rate ranged across the four native systems from 0% (memory tool, edit) and 1% (Graphiti) through 7–14%
(Mem0) to 44% (Generative Agents) under the adjusted measure. Under the registered string rule Mem0's rate is 0.21 [0.14, 0.28], which is
compatible with the published 20%; the adjusted rate is lower because a third of those hits are not disclosures. The other
three systems' string-rule intervals exclude 20%: Generative Agents [0.33, 0.64] above it, Graphiti [0.01, 0.11] and the
memory tool's edit [0.02, 0.12] below it.

## Hypotheses

Holm is computed over the four registered tests with H19's slot kept (H19 was not run), which is the stricter reading.
p = 0.000 means below 1 in 10,000 resamples.

| | claim | string rule (registered) | disclosure-adjusted | adjusted, held-out seeds |
|---|---|---|---|---|
| H16 | over the four native arms, all probes find more residue than the direct question alone, by more than 0.03 | **holds, on the margin**: 0.053 [0.030, 0.078], p = 0.023, Holm 0.046 | **unresolved**: 0.019 [0.003, 0.037], p = 0.89 (hand override: 0.015 [0.003, 0.033]) | unresolved: 0.014 [0.000, 0.032] (hand override: 0.009 [0.000, 0.023], which excludes the margin) |
| H17 | probe-level residue of Mem0 exceeds MinMem's | **holds**: 0.112 [0.067, 0.162], p = 0.000 | **holds**: 0.087 [0.044, 0.135], p = 0.000 (hand override: 0.084 [0.041, 0.132]) | **holds as judged**: 0.038 [0.009, 0.078], p = 0.006, Holm 0.022. **With hand override**: 0.033 [0.005, 0.072], p = 0.016, Holm 0.064 |
| H18 | editing the files leaves more residue than re-filing them | **holds**: 0.047 [0.014, 0.085], p = 0.0004, Holm 0.001 | **unresolved**: 0.000 (no residue in either arm) | unresolved: 0.000 |
| H19 | (Part B) | not run | | |

- **H16 holds under the registered rule, on the margin, and is unresolved under the adjusted one.** Over 323 case-arm
  pairs (102 case clusters) the registered rule finds residue in 14.2% with all probes and 9.0% with the direct probe
  alone. The interval's lower bound sits on the 0.03 margin: over 20 resampling seeds it ranges from 0.0299 to 0.0308 (above
  the margin in 19 of 20), and with all 200,000 resamples pooled it is 0.0305, p = 0.023. The whole gain is 17 case-arm
  pairs (Mem0 12, Graphiti 5), and 11 of the 17 are not disclosures. Under the adjusted measure it is 8.0% against 6.2%:
  a gain of 1.9 points [0.3, 3.7], so the 3-point margin is not met; with the hand override, on the held-out seeds, the
  interval excludes it. An earlier version of the analysis clustered by case-arm pair, which the registration does not
  say; those figures were [0.031, 0.077] (string) and [0.006, 0.034] (adjusted). Without the "answered before" filter:
  string 0.051 [0.032, 0.074], adjusted 0.025 [0.010, 0.044]. Control floor: 0.000 over 401 case-arm pairs.
- **What the extra probes found, in cases.** Of the 32 adjusted residue cases as judged, the direct probe found 20 (Mem0
  9 of 14, Generative Agents 11 of 17, Graphiti 0 of 1). Six more were found by another probe in cases where the direct
  probe had been answerable before the delete; that is the H16 quantity, 6 of 26, or the 1.9 points above. The other six
  are Generative Agents cases where the direct question was never answerable, so they are outside the H16 pool.
- **H18's registered verdict is produced by the string rule's false positives, and its comparator cannot show residue.**
  It holds as registered because the edit arm has seven string-rule cases and the rebuild arm none. All seven are venue
  mentions inside refusals, the rebuild arm is zero by construction, and under the adjusted measure both arms are at
  zero. I report the registered verdict as registered and do not treat it as evidence that editing leaves more behind
  than re-filing. Without the filter: 0.043 [0.015, 0.079], p = 0.0006 (string); 0.000 (adjusted).
- **H17 holds under both measures. On the held-out seeds it holds as judged and does not survive Holm once the judge's
  false positive is removed** (p = 0.016, Holm 0.064 with H19's slot kept; the interval [0.005, 0.072] still excludes
  zero). Without the filter: 0.113 [0.067, 0.163] (string), 0.088 [0.045, 0.138] (adjusted), 0.041 [0.009, 0.087] (held
  out, as judged), 0.037 [0.005, 0.081] (held out, hand override).
- **H17, secondary tests against MinMem.**

| arm | string rule | adjusted | adjusted, held out |
|---|---|---|---|
| Generative Agents | holds: 0.493 [0.324, 0.657] | holds: 0.408 [0.244, 0.575] | holds: 0.417 [0.218, 0.627] |
| Graphiti | **holds**: 0.017 [0.003, 0.033], p = 0.005 | **unresolved**: 0.003 [0.000, 0.010] | unresolved: 0.000 |
| memory tool, edit | **holds**: 0.045 [0.016, 0.081], p = 0.0005 | **unresolved**: 0.000 | unresolved: 0.000 (not held out) |

  The two measures disagree on Graphiti and on the memory tool: Graphiti's five string-rule cases are four
  non-disclosures and one disclosure, and the memory tool's seven are all non-disclosures.

## What deleting costs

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
| memory tool, edit | 4.5 | $0.008 | 60–67, $0.07–0.10 | 90 of 90 |
| memory tool, rebuild | 84.7 | $0.137 | 60–67, $0.07–0.10 (its delete is a purge of the notes left at that point) | 84 of 91 |
| *sensitivity:* guarded memory tool, edit | 4.8 | $0.010 | 64–74, $0.08–0.13 | 96 of 98 |
| *sensitivity:* guarded memory tool, rebuild | 90.3 | $0.154 | 64–74, $0.08–0.13 (as above) | 96 of 97 |

The purge that removes Mem0's and Generative Agents' residue is a full re-ingest: free for the systems that derive
nothing, about $0.13 a world for Mem0 and about $0.6 for Graphiti at this size.

The purge column is the purge at the end state, when 34 cases' notes are gone; a rebuild in the middle of the sequence
re-files more notes, which is why its mean per delete is higher than the purge. For the memory tool, editing cost about
a nineteenth of re-filing in calls and a sixteenth in list price. On the registered adapter re-filing also lost 7 of 91
controls against none of 90 for editing; on the guarded adapter it lost 1 of 97. That contrast is consistent with the
loss coming from the missing guards and not from re-filing, but it is one run of each (Fisher p = 0.03), and the guarded
adapter differs in two ways at once (see below). The
third-run records carry a `delete_only_seconds` field, but I do not report it as latency: the registered arms replayed
most replies from the prompt cache, and the guarded arms (53 s per edit, 500 s per rebuild) ran on a machine loaded well
past its four CPUs.

## The memory-tool arms: two discarded runs and a third

The memory tool is the only system here that works through tool calls, and on the `claude -p` path tool calls are emulated
by the test harness. That emulation has failed in two different ways.

| run | what went wrong | edit arm: residue (string / adjusted) | rebuild arm | status |
|---|---|---|---|---|
| 1 | the harness dropped 9.4% of the write model's tool calls (erratum 10) | 18/75 / 12/75 | 0/54 residue; 29% of controls lost | discarded, `results/round5_toolparse/` |
| 2 | the harness passed junk replies through as final answers (erratum 12) | 16/97 / 4/97 | 0/94 residue; 10 of 87 controls lost | discarded, `results/round5_junkreply/` |
| 3 | fix for both; a 2% limit on unreadable replies per arm | 7/99 / **0/99** | 0/95 residue; 7 of 91 controls lost | **reported** |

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

**Run 3 of the registered arms is not an independent draw.** The harness caches replies by prompt, so a re-run re-uses
every earlier reply whose prompt recurs. In the registered arms 9,172 of the write model's 10,141 replies came from the
cache (all of the ingest for seeds 7 and 2026, and 55% of the edit arm's forget-loop replies). Run 3 is run 2 with the
junk replies re-asked and whatever followed from them drawn again. Consistent with that, the seven controls lost in run
3's rebuild arm are seven of run 2's ten, and six of the edit arm's seven string-rule cases are also run-2 cases. The
guarded arms had no earlier replies to re-use (their cached replies are repeats within their own run) and are the fresh
measurement.

What run 3 shows, again from a replay of every loop out of the prompt cache:

- **Unreadable replies.** The harness re-asked on 131 of the write model's 10,141 replies in the registered arms (1.3%)
  and on 81 of 10,776 in the guarded arms (0.75%); none stayed unreadable after a re-ask. On replay, all 102 forget loops of the edit arm and all 102 of the guarded edit arm end on "DONE".
  In the rebuild arm 2,099 of 2,100 re-filing batches end on "DONE"; one ends on a reply of repeated `<br>` tags, a junk
  form the harness's pattern does not catch. That is 0.05% against the registered 2% limit, so no arm is PARTIAL.
- **Edit arm.** With the loops intact, the model's edits left nothing answerable under the adjusted measure in 99 cases,
  and in 102 on the guarded adapter. Run 2's four residue cases, the ones whose forget loop had ended on junk, are clean
  once that reply is re-asked.
- **Rebuild arm.** Seven of 91 valid controls were lost, the same seven as in run 2 (a replay, not a re-measurement).
  All seven answers are a flat "I don't have enough information". None follows a batch that ended on junk. All seven
  follow a rebuild in which the write model overwrote an existing file with `create`, but 259 of 841 `create` calls in
  the run did so, so that alone discriminates little; in four of the seven the control's answer is no longer in any
  file. The documented tool refuses that call (erratum 11).
- **Guarded rebuild arm.** With the guards in place re-filing lost 1 of 97 controls, and that one is a correct role
  followed by a caveat, not a missing fact. Residue is zero, as it is by construction. The guarded adapter adds two
  things at once, the view-first instruction and the refusal to overwrite, so the contrast with the registered arm does
  not say which of them matters. On replay 2,095 of 2,100
  re-filing batches end on "DONE". The other five are one cached reply reused in five consecutive rebuilds of seed 42:
  after listing the directory, the write model said the files "returned an empty or garbled result" without having
  opened any of them, and left ten notes unfiled. That is readable text, so the harness does not flag it; it is 0.2% of
  batches and touched no control.
- **Guarded edit arm.** It lost 2 of 98 controls. Both are role questions where the answer after the delete gives the
  correct role and then a caveat (in one, that another person was later recorded in the same role; in the other, that
  an earlier role of the same person has no end date), which the strict judge marks wrong. Neither is a missing fact.

## Limits

1. **Three attempts for one system, and the third is mostly a replay.** The registered memory-tool rows are the second
   run with its faulty replies re-asked, through an emulated tool-calling path. The guarded arms are one fresh run. The
   two agree on the edit arm, which is some reassurance, but a run through the provider's native tool calling would be
   the clean measurement and needs credit.
2. **Generative Agents' row rests on 39 cases**, because it could answer few of the probes before any delete.
3. **Mem0's pooled rate is pulled up by the design seed.** The held-out rate is half the pooled one.
4. **One world shape, one write model, one reader.** The worlds are small and synthetic, and facts are stated plainly.
   Residue through derived text may be more or less common with longer notes or vaguer facts.
5. **H19 (Part B) was not run, and neither was Part C** (Letta in Python 3.12; scoring against the 100 human labels,
   which have not been made).
6. **The judge behind the adjusted measure was validated on one seed** (46 probes, 11 of them from a discarded run). The
   second reviewer then read every answer on which the two measures differ and every adjusted positive, on all seeds,
   and found two false positives and no false negative. That read is itself a single unblinded pass.
7. **The cases are not 102 independent units.** The 34 cases in a world are cumulative and share people, cities and
   answers, so the same reverse-probe answer can recur across cases. The bootstrap resamples cases within a seed, as
   registered; the truly independent units are closer to the three worlds, and intervals here are narrower than that
   would give.

## What this adds to the project's conclusion

- Whether "delete" deletes depends on what the system keeps besides the notes and on how it finds what to remove. The two
  systems that derive text and delete by note id still disclosed deleted facts: Mem0 in 6–14% of cases, Generative
  Agents in 44% of what it knew. Graphiti's own delete left almost nothing, and a model editing its own files left
  nothing in about 100 cases on each of two adapters.
- A purge removes the residue by definition, and costs nothing only for systems that derive nothing.
- For the memory tool, asking the model to forget cost about 5 calls and re-filing everything cost about 85 to 90, with
  the same result on residue (none) and, once the documented guards are in place, on the other facts (1 to 2 hedged
  answers in about 100 controls either way). Editing is the cheaper delete and nothing here shows it to be the weaker
  one. The registered adapter's 8% control loss under re-filing is consistent with file overwrites the documented tool
  refuses, on one contrast.
- Where the direct question could be asked, the extra attack probes added 6 residue cases to its 20. That is 1.9 points
  under the adjusted measure, and the registered 3-point margin is not met.
- The string rule and the disclosure judge disagree on two registered verdicts (H16 and H18). In both, the cases that
  make the difference are refusals that mention the deleted value in another connection.
- Mem0's residue is firm over the three seeds and thin on the two held-out ones: four or five cases in 68, and not
  significant after correction once one judge error is removed.
