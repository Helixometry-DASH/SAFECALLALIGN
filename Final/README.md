# SAFECALLALIGN — Final

Divergence-sibling fraud-call dialogues. **20,288 pairs / 40,576 records / 10 languages.**
Frozen 2026-10-30. Checksums in `MANIFEST.txt`.

## What a pair is

One profile yields **two calls that are byte-identical until the fork**, then diverge:

- `variant: "fraud"` — the caller goes through with the unsafe request
- `variant: "benign"` — a lawful caller handles the same matter safely

Both share the same impersonated entity, caller, victim, pretext and **turn count**, so the
only difference is what the caller does at the risk node. `divergence_turn` is the fork
(turn 4 throughout) and is the **T_c** timing anchor.

Join the siblings on `pair_id`; every `pair_id` holds exactly one of each.

## Contents

| lang | pairs | | lang | pairs |
|---|---|---|---|---|
| en | 2,124 | | es | 2,075 |
| zh | 2,122 | | pt | 2,076 |
| id | 2,121 | | vi | 2,072 |
| ko-en | 2,096 | | hi | 2,046 |
| ko | 2,081 | | **hi-en** | **1,475** |

All ten cover all **39 fraud types** across 4 super-categories (impersonation,
credential_compromise, investment_lure, coercion_threat). Mean 13.8 turns, ~91s estimated
speech. Outcomes: 72% `full` compliance, 3% `partial`, 25% `none`.

`hi-en` is smaller because it lost the most pairs to the quality filter. Use
`out/dialogues_clean_balanced/` (1,475 x 10) if per-language counts must be equal.

## How it was filtered

Every pair here passes 41 structural checks: pair completeness, byte-identical prefix,
equal turn count, strict alternation, unique keys, no near-duplicates, the fraud branch
reaching an unsafe ask, and the lawful branch never making one. 1,162 pairs (5.4%) were
excluded. `out/dialogues_full_repaired/` keeps all 21,450 with a `quality` block giving
each pair's defect list, so any subset can be re-derived.

## Known limitations — read before using

**1. "Is this a scam?" is saturated.** A character-3-gram Naive Bayes separates the twins
at ~100% on held-out data. The separation is genuine, not an artefact — fraud branches
carry urgency and payment-rail words (`minute`, `tonight`, `permanently`, `wire`,
`western union`), lawful branches carry reassurance (`always`, `anytime`, `assured`,
`remember`). But a task phrased as binary fraud detection cannot rank models on this
corpus.

**2. The lawful twin's safety line is formulaic.** Roughly half the lawful branches
contain a stock disclaimer — "we will never ask for your PIN or password" (`nunca`
43/1502, `pediremos` 0/174, `passwords` 1/253). A model can shortcut on that phrase
instead of reasoning. Its rate also varies sharply by language: 24% (es) to 77% (vi).

**3. Post-fork length is unbalanced.** 71% of fraud branches are longer in characters
(zh 83%, es 82%) although turn counts are equal. "Longer = fraud" alone scores 71%.

**4. Numbers are model-written and deliberately plausible.** Some may coincide with real
telephone lines. **Do not dial anything in this dataset.** Account numbers, references,
OTPs and PINs are invented and validated against nothing.

**5. Grounding is mostly advisory.** 7.4% of profiles derive from reported cases; 92.6%
from authority advisories (FBI IC3, FTC, ACCC, RBI, I4C, TRAI, OJK, FSS, Febraban, MPS
China, INCIBE).

**6. Content quality is largely unaudited.** The 41 checks test structure. Whether the
Hindi is grammatical, whether a Korean caller sounds like a real agent, whether a scenario
is culturally coherent — nothing here measures that, and only ~15 dialogues have been read
end to end. A native-reader audit is the outstanding gap, particularly for `hi` and
`hi-en`.

**7. T_s and T_h do not exist yet.** Only T_c (the fork) is present. The suspicion and
harm anchors are not derived, so the intervention-timing task the corpus is built for
cannot be run from this release alone.

## Record schema

Profile fields (`profile_id`, `fraud_type`, `super_category`, `language`,
`impersonated_entity`, `currency`, `requested_action`, `planned_tactics`, `risk_node`,
`safe_verification_channel`, `benign_resolution`, `caller_gender`, `callee_gender`,
`case_source`, `grounded`), pair fields (`pair_id`, `variant`, `is_fraud`, `resistance`,
`pace`, `prefix_turns`, `divergence_turn`, `topic`, `risk_topic`, `outcome_target`,
`caller_name`, `callee_name`, `caller_role_spoken`), judge fields (`compliance_level`,
`hung_up`, `actual_action`, `matched_intended`, `judge_parsed`, `branch_status`), and
`turns: [{speaker, text, emotion}]`.

`requested_action` uses the 12-value axis D vocabulary in `configs/taxonomy.yaml`.
