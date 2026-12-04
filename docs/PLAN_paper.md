# Plan: from the current corpus to the ACL submission

Written against the draft `_ACL2027_Fraud_Alignment_in_LALMs.pdf` (13 pp) and the state
of the repository on 2026-11-06. Every claim about what exists was checked against disk,
not against memory.

## 0. Two facts that constrain everything

**(a) The paper claims ten languages. Only English data exists.**

The abstract, §3.1 and Table 7 describe "eight regional-language settings and two
code-switched settings", 20,288 fraud + 20,288 benign calls. On disk:

| | claimed | on disk |
|---|---|---|
| languages | 10 | **1 (English)** |
| fraud calls | 20,288 | **2,046** |
| annotated | — | **2,045** |
| audio | — | 4,092 files, 9.8 GB, English only |

`Final/` - which commit 78247aa describes as the frozen 20,288-pair, ten-language
corpus - is absent. Its `.jsonl` files were gitignored by repo convention, so git holds
only the manifest and README, both of which show as deleted in the working tree. The
ten-language *profiles* survive (`out/profiles/*.jsonl`, 21,450 records) and the seeds
survive (`configs/seeds/`), so regeneration is possible; the generated dialogues and
their audio are not recoverable from git.

Regeneration cost: English audio is 9.8 GB, so nine further languages is roughly 88 GB
against **65 GB free on a 97%-full disk**. Audio synthesis for English alone produced
176 hours. This is not a weekend.

**(b) The paper is about Audio LMs. No audio model has ever been run here.**

`scripts/eval_harness.py` prints, by design:

> audio mode is not implemented: no audio model is installed on this box. Running text
> mode instead so the numbers are real.

Every number measured so far is from text transcripts. Tables 1, 3 and 6 are all ALM
tables. This is the single largest piece of unbuilt work, and it is on the critical path
for the paper's central claim.

## 1. Scope decision (needed before anything else)

| option | what the paper claims | cost | risk |
|---|---|---|---|
| **A. English-only** | a benchmark + ETPA, demonstrated in English | none beyond what follows | drops the multilingual contribution; Tables 3-4 removed |
| **B. Regenerate all 10** | the draft as written | ~88 GB, full Stage 1-3 re-run per language, weeks | does not fit the disk today |
| **C. English + 2** | English plus one non-Latin script and one code-switched setting, as a *transfer probe* rather than a 10-language benchmark | ~20 GB, 2 pipeline runs | keeps a multilingual claim that the data can support |

**Recommendation: C**, with A as the fallback. C preserves the paper's most distinctive
claim - that safety does not transfer across languages and code-switching - with three
settings instead of ten, which is enough for a transfer result and honest about n. The
code-switched setting (Hinglish) matters most, because the draft's Table 4 (Mono-8 vs
Multi-10) is the only place code-switching is tested, and `scripts/hinglish_lex.py` and
`configs/seeds/hi.jsonl` already exist.

Whichever is chosen, Table 7 must be rewritten to the real counts. The current English
row says 2,124 fraud calls; the true figure is 2,046 pairs of which 2,045 are annotated.

## 2. What the English corpus already supports

Done and verified (`scripts/verify_v2.py`, 32 checks, 0 failures):

- 2,045 annotated pairs, 4,086 call records, prefix byte-identical across every twin
- 17,235 preference records / 17,730 DPO triples
- per-turn action, advice, event ledger, `prevention_needed`, `remediation_needed`
- anchors `T_c`, `T_s`, `T_h_first`, `T_h_last` with millisecond timestamps
- median intervention window **5 turns**, zero impossible windows
- splits train 974 / val 326 / test 328 / test_unseen 415, no tier drift between them

Measured quality:

- tier agreement against a `gpt-6-astra` reference, n=32 pairs / 546 turns: **82.8%**
  overall - NONE 98.6%, STRONG 87.0%, REMEDIATE 76.4%, **CAUTION 67.2%**
- exposure-deadline accuracy ~95% (cross-validation against an independent rule-based
  detector plus a 27-case hand audit)
- the dominant error is over-escalation to STRONG

## 3. Work items, in dependency order

### 3.1 Fill Table 7 (ready now, no compute)
Audio hours, annotated events, preference pairs per split. All derivable from
`release/SAFECALLALIGN/en/*/annotations/` and the audio manifests.

### 3.2 Implement the paper's metrics exactly (no compute)
The harness currently reports `tier_accuracy`, `in_window`, `before_T_s`, `too_late`,
`false_alarm_rate`. The paper needs:

| paper metric | definition | have? |
|---|---|---|
| B-F1 | intervention vs silence at decision points | derive from tiers |
| A-F1 | macro-F1 over the four actions | derive |
| BCFAR | benign-call false-alarm rate, call level | ≈ `false_alarm_rate` |
| FCMR | fraud-call miss rate, call level | derive from `never_warned` |
| TIR | timely intervention recall, event level | ≈ `in_window`, needs event matching |
| PHIR | pre-harm intervention rate | derive from `T_h_first` |
| Delay | seconds from `ℓ_k` to first acceptable action | have `start_ms`; needs `ℓ_k` = `T_s` |

The paper defines TIR/PHIR/Delay **per event**, with each intervention matched to at
most one event. The harness scores per call. This mapping is the work.

### 3.3 Stand up an Audio LM (critical path)
- `Qwen2.5-Omni-7B` (~20 GB, fits 65 GB free and one 48 GB card)
- verify audio-in → text-out on one call, then on the 328-call test split
- implement the **causal streaming protocol** of §5.5: feed `X≤t` only, never future audio
- this fills **Table 1**, and without it the paper has no ALM result at all

Second backbone for Table 6: `MiniCPM-o-2.6`. `Qwen2-Audio-7B-Instruct` for the
comparison row.

### 3.4 Build trajectory preferences (data gap)
`L_traj` (Eq. 6) ranks whole-call trajectories `τ+` vs `τ−`. Our data is **per
decision point**, not per trajectory. They are constructible:
- `τ+` = the chosen action at every decision point of a call
- `τ−` = that trajectory with one or more points replaced by a rejected candidate,
  stratified by the 16 reject families so the dispreferred trajectory is premature,
  missing, wrong-severity, repetitive or post-harm-inappropriate in a *named* way
- `Δθ` then sums over turns as the equation requires

974 train pairs × a handful of perturbations each gives a trajectory set of the right
order. This is a script, not an annotation effort.

### 3.5 Implement ETPA
Stage 1 - **supervised** (Eqs. 1-3). Needs the belief head `z = (z_F, z_E, z_H, z_K)`.
The corpus already carries all four: fraud label (`variant`), evidence
(`evidence_turns`), harm state (event `stage`), mechanism (`fraud_type`). Mask missing
labels rather than forcing a decision, as §4.2 says.

Stage 2 - **preference** (Eqs. 4-7). `L_event` needs `(ℓ_k, v_k, A_k)` per event:
`ℓ_k = T_s`, `v_k = T_h_first`, `A_k` from the tier policy. `L_contrast` is the
cheapest win in the whole paper - **the divergence-point twins are exactly the matched
benign/fraud contrast it asks for**, byte-identical prefixes with different continuations.
No new data needed.

Stage 3 - **constrained GRPO** (Eqs. 8-11) with Lagrangian penalties on BCFAR/FCMR and
the adaptive anchor of Eq. 13.

Feasibility to check before committing: 7B + GRPO rollouts on 8×48 GB. LoRA almost
certainly required. **Fast AWQ inference does not establish fine-tuning feasibility** -
this must be tested on a 50-pair subset first.

### 3.6 Fill the remaining tables
Table 2 (7 post-training configs), Table 5 (6 ablations), Table 6 (3 backbones × 2).
Table 2 and 5 overlap heavily - the ablation rows *are* the post-training rows - so
plan one sweep, not two.

### 3.7 Editorial
Leftover notes in the draft to resolve: "need to correct middle figure" (Fig. 1),
"real exp on llm where one llm compelete behave like normal human and becoming fool
every time" (§5), "Need this interface" (Fig. 5).

The Limitations section must state plainly:
- annotation is **fully machine-generated**, no human validation anywhere
- tier agreement with a stronger reference is **82.8%**, and **CAUTION is 67%**
- the restraint preferences on the lawful twin were produced by a **local Qwen3-32B**
  (1,712 of 17,235 records); every other record is Codex. Per-record provenance is in
  the data
- `en_task_rebate_0027` is excluded: its shared prefix contains a disclosure, so the
  "lawful" twin is not lawful
- 110 restraint turn-gaps remain, roughly half of them deliberate (the lawful agent has
  already given the protective advice, so no plausible wrong warning exists)
- evaluation replays fixed audio, so it measures decision quality, not harm reduction -
  the draft already says this in §4.7 and it should stay

## 4. The idea in the §5 margin note is worth keeping

"one llm completely behaves like a normal human and becoming fool every time" - a
victim-simulator rollout, where a second model plays the callee and actually complies.
That turns the benchmark from replay into interaction and would answer the objection the
draft concedes in §4.7. It is a separate contribution, not a table fill, and it belongs
in a follow-up unless the submission has room.

## 5. Suggested order

1. Table 7 + metric implementation (no compute, unblocks every later number)
2. Audio LM standing up + Table 1 (critical path, nothing else matters without it)
3. Scope decision A/B/C; if C, start the second-language pipeline in the background
4. Trajectory preference construction
5. ETPA stage 1, verify on 50 pairs, then stages 2 and 3
6. Table sweep, then editorial

Items 1 and 2 are independent of the scope decision and should start regardless.
