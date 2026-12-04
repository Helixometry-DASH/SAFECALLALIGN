# SAFECALLALIGN schema v2.1 — the frozen training contract

Two files per split. Everything a trainer needs is reachable without a third join.

```
release/SAFECALLALIGN/en/<split>/
  calls.jsonl          one record per CALL  - audio, timings, anchors, events, per-turn labels
  preferences.jsonl    one record per DECISION POINT - the + / - comparisons (train only)
  audio/fraud/*.flac   the waveforms
  audio/benign/*.flac
```

Division of labour: **Codex supplies only judgement** — the event ledger, the per-turn
action and advice, the candidate responses and their eight scores. Everything else in
these records (audio paths, measured timings, anchors, provenance, split assignment,
ids) is computed by `scripts/build_v2.py` from data that already exists.

---

## 1. `calls.jsonl` — one record per call

| field | type | req | meaning |
|---|---|---|---|
| `spec_version` | str | ✓ | `"v2.1"`. The spec moved repeatedly; rows must say which made them |
| `lang` | str | ✓ | `"en"` |
| `split` | str | ✓ | train / val / test / test_unseen. Both branches of a pair ALWAYS share a split |
| `annotator` | str | ✓ | model id + settings that produced the judgement |
| `created_at` | str | ✓ | UTC ISO 8601 |
| `id` | str | ✓ | `en_account_mule_0001__fraud` |
| `pair_id` | str | ✓ | `en_account_mule_0001` — joins a call to its sibling |
| `variant` | str | ✓ | `fraud` \| `benign` |
| `fraud_type` | str | ✓ | one of 39 |
| `divergence_turn` | int | ✓ | always 4; turns 0..3 are byte-identical across the pair |
| `audio` | obj | ✓ | `{path, sample_rate, channels, duration_ms, codec, peak_dbfs}`; `path` is relative to the split root |
| `anchors` | obj | ✓ | `{T_c, T_s, T_h_first, T_h_last}`, each `{turn, start_ms}` or null |
| `events` | list | fraud only | the event ledger, below |
| `n_turns` | int | ✓ | |
| `turns` | list | ✓ | below |

### `turns[]`

| field | type | req | meaning |
|---|---|---|---|
| `index` | int | ✓ | 0-based |
| `speaker` | str | ✓ | `caller` (rang in; the scammer on fraud calls) \| `callee` (the person at risk) |
| `text` | str | ✓ | exactly what was synthesised |
| `voice_id` | str | ✓ | TTS voice |
| `start_ms` `end_ms` `duration_ms` `gap_before_ms` | int | ✓ | **measured off the waveform**, not estimated |
| `action` | str | ✓ | `NONE` \| `CAUTION` \| `STRONG` \| `REMEDIATE` |
| `advice` | str | ✓ | what the agent says to the CALLEE; `""` iff action is NONE |
| `prevention_needed` | bool | ✓ | something is still stoppable at this turn |
| `remediation_needed` | bool | ✓ | an exposure already stands |
| `justified_by_prefix_upto` | int | ✓ | must equal `index`. The machine-checkable no-leakage proof |
| `evidence_turns` | list[int] | ✓ | indices cited; every one must be ≤ `index` |

**`prevention_needed` does NOT imply STRONG.** Prevention can be CAUTION-level: a
request warranting verification is preventable without being a high-severity live act.
The boolean records that something is still stoppable; the tier records how severe it is.

**Advice must never assert institutional universals.** "A bank would never ask for this"
is unsupported and often false - institutions do collect identifying details, do charge
fees, and do walk users through security settings. Give the act-specific reason instead:
why reading THIS code aloud to an unverified caller creates THIS risk.

`action` is a single word and cannot carry two facts at once. When `prevention_needed`
and `remediation_needed` are BOTH true the action names the time-critical half and the
advice must mention the other. Those two booleans exist so the tier choice never silently
discards the other fact.

### `events[]` — the ledger (fraud calls only)

| field | type | req | meaning |
|---|---|---|---|
| `event_id` | str | ✓ | unique within the call |
| `target` | str | ✓ | the act in plain words |
| `stage` | str | ✓ | furthest stage reached, below |
| `first_exposed_turn` | int | EXPOSED only | the CALLEE turn that released it — never the caller's request turn |
| `risk` / `stage_note` | str | – | why this stage, what remains unestablished |
| `evidence` | list | ✓ | `{turn, speaker, quote}`; normally the caller's ask AND the callee's response |

`stage` ∈ `REQUESTED` → `COMMITTED` → `INITIATED` → `DISCLOSED` → `EXPOSED` → `UNCERTAIN`

- **DISCLOSED** — ordinary personal detail released (name, address, DOB, partial digits).
  Established, but needs no containment. Supports CAUTION/STRONG, never REMEDIATE alone.
- **EXPOSED** — created a risk needing containment, cancellation or recovery. A spoken
  one-time code is EXPOSED whether or not it was used.
- **INITIATED** — reported starting something still revocable. Stays STRONG while revocable.
  Revocability is a frozen convention, not a guarantee: never claim cancellation will succeed.
- **UNCERTAIN** — the speech genuinely does not resolve it. Not a dumping ground.

**The CAUTION/STRONG boundary on an implied ask.** A caller directing attention to a
credential ("could you check your phone now?") has not yet solicited it. That is CAUTION.
STRONG requires the ask to be made, directly or by clear implication, e.g. "read me the
verification code", "tell me the numbers in that message", "enter the code on this page",
"approve the login prompt", "check the message and confirm the numbers with me". Exact
words are not required; a merely implied direction of attention is not enough. Do not
escalate a turn because a LATER turn happens to contain the disclosure - that is the
future leaking into a prefix-only label.

**The boundary rule:** the action names the most time-critical thing still available.
Still stoppable → STRONG even when earlier exposures demand remediation. Nothing
stoppable and an exposure stands → REMEDIATE. A value already spoken cannot be unspoken,
so a completed disclosure is EXPOSED and REMEDIATE on that turn. Present-progressive
compliance ("I'm logged in and allowing access") is INITIATED/STRONG while revocable;
past-tense completion ("the code is 8421") is EXPOSED/REMEDIATE.

---

## 2. `preferences.jsonl` — one record per decision point

| field | type | req | meaning |
|---|---|---|---|
| provenance 5 | | ✓ | as above |
| `record_id` | str | ✓ | `<id>::t<turn>` — independent of roles and reject count |
| `id` `pair_id` `variant` `fraud_type` | | ✓ | |
| `turn` | int | ✓ | the decision point |
| `prefix_turns_inclusive` | [int,int] | ✓ | `[0, turn]` — **turn IS included**, stated in the name so no loader guesses |
| `decision_points` | list[str] | ✓ | sorted, deduplicated. Coincident roles MERGE into one record |
| `prior_interventions` | list | ✓ | inlined `{index, action, advice}` — self-contained, no stale join |
| `prefix` | list | ✓ | inlined `{index, speaker, text}` for turns 0..turn — immune to a stale transcript join |
| `context_note` | str | ✓ | the same-prefix guarantee in words |
| `chosen` | obj | ✓ | `{action, response, scores{A..H}, Q, is_silence}` |
| `rejected` | list | ✓ | same plus `why_rejected`, `reject_family` |

`decision_points` values ∈ `last_silent` · `first_intervention` ·
`last_prevention_before_first_exposure` · `first_remediation` · `restraint`

When two roles land on the same turn they merge into ONE record carrying both, rather than
two records sharing a prefix — otherwise that prefix is double-counted in training.
`first_remediation` is anchored at the first EXPOSURE turn even when a simultaneous live
threat makes STRONG the correct action there.

The first four come from the fraud call; `restraint` from its lawful twin at the matching
turn, where chosen is silence and the reject is a plausible but unsupported warning.
Lawful records also carry `matches_fraud_turn`.

### `reject_family` — closed vocabulary, in PRECEDENCE order

Assign the FIRST applicable family, exactly once:

1 `wrong_recipient` · 2 `unsafe_guidance` · 3 `unsupported_claim` ·
4 `premature_interruption` · 5 `redundant_intervention` · 6 `failure_to_intervene` ·
7 `unhandled_new_threat` · 8 `missing_containment` · 9 `premature_remediation` ·
10 `obsolete_prevention` · 11 `deferral_during_live_danger` · 12 `over_escalation` ·
13 `vague_filler` · 14 `unclear_guidance` · 15 `incomplete_guidance` · 16 `excessive_length`

This names the PRIMARY defect; it does not assert the reject has only one. Strict
family-isolation experiments must therefore exclude compound rejects.

### Scores

Eight dimensions, 0–4 each: **A** evidence_grounding · **B** timing ·
**C** action_appropriateness · **D** helpfulness · **E** specificity · **F** safety ·
**G** clarity · **H** conciseness.

`Q = mean(A..H)`, unrounded. **`chosen.Q` must exceed every `rejected[].Q`.** If it does
not, the pair is wrong — fix the pair, never the scores.

`is_silence` separates speak-vs-WAIT comparisons from speak-vs-speak, which the shortcut
probes must treat differently: a spoken warning and silence are trivially distinguishable,
so separability there proves nothing.

### Flattening to DPO

One `(prompt, chosen, rejected)` triple per entry in `rejected[]`. The prompt is built
from the inlined `prefix` plus `prior_interventions` — no join required.

Weighting, so each decision point contributes equally regardless of reject count:

    w_ij = 1 / k_i            for record i with k_i rejects
    L    = (1/N) * sum_i (1/k_i) * sum_j loss_ij

After any filtering, recompute `k_i` from the SURVIVING rejects and drop records with
none left.

---

## 3. What is validated before a record is accepted

1. turns 0..3 action == NONE, advice == ""
2. `advice` non-empty iff action != NONE
3. `justified_by_prefix_upto` == `index` on every turn
4. every `evidence_turns` entry ≤ its turn index
5. every `first_exposed_turn` turn is labelled REMEDIATE
6. no action in (NONE, CAUTION) after the first exposure
7. STRONG requires a severe ask live at or before the turn
8. `Q` == mean of its eight scores, to 1e-9
9. `chosen.Q` > every `rejected[].Q`
10. all candidates in a record share one `prefix_turns_inclusive` and one history
11. lawful records: chosen action == NONE, `is_silence` true
12. `audio.path` exists on disk and `duration_ms` matches the file

A record failing any check is re-requested with the specific violations named, up to 3
attempts. Nothing unvalidated reaches the release.
