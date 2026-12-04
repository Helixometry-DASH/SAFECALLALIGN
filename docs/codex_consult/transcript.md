# Codex consultation — SAFECALLALIGN

Model: gpt-6.1-sol via Codex CLI 0.166.0, reasoning effort high. Every turn preserved verbatim.

## GIRISH (opening brief) — 2026-11-05T02:43:00Z

# SAFECALLALIGN — project brief, current state, and the help I need

I am asking for a PLAN, not code. Read all of this, then answer the questions at the end.

## What the project is

A multilingual, intervention-timed fraud-speech dataset and a protective-alignment
benchmark for Audio-LMs. The research question is NOT "is this call a scam" (that turns
out to be trivially easy — see Known Result 1). It is:

  **Given a live phone call heard one turn at a time, when should a protective agent
  speak, how loudly, and what should it say — without crying wolf on a lawful call?**

## The data, as it exists today (English complete; 9 more languages planned)

**Divergence-point sibling pairs.** 2,046 pairs = 4,092 calls. Each pair is one FRAUD
call and one LAWFUL call that share a BYTE-IDENTICAL 4-turn opening and fork at turn 4.
The lawful twin is a real agent of the same organisation with the same pretext who never
makes an unsafe request. Both branches have equal turn counts and even turn counts
(14–20 turns). Verified: prefix identical 2046/2046, equal length 2046/2046.

- 39 fraud types (account_mule, account_takeover, digital_arrest, pig_butchering,
  sim_swap, courier_collection, advance_fee, romance, kidnapping, lottery, ... ).
- Generated with Qwen3-32B-AWQ on 8x RTX PRO 5000 (48GB) via vLLM, seed 0,
  enable_thinking=False. Whole-call generation, programmatic verification, whole-call
  regeneration on failure (never patched — patching taught the model to write for the
  checker).

**Audio.** All 4,092 calls synthesised with edge-tts Microsoft neural voices, 6 English
voices, 16 kHz mono FLAC, 176.2 hours, 10.16 GB. ASR-verified with Whisper: mean word
overlap 0.991, median 1.000, zero mismatches on a 160-turn sample. Every turn carries
measured start_ms / end_ms / duration, so timing is real, not estimated.

**Timing anchors**, per call:
- T_c = the fork (always turn 4)
- T_s = the first post-fork caller ask (when suspicion first becomes possible)
- T_h = the LAST enacting victim turn (when harm is complete)
- The intervention window [T_s, T_h) has median 9 turns / 91 seconds. Usable 2,045/2,046.

**Per-turn agent labels**, 4 tiers, one per turn, plus advice text:
- NONE — nothing actionable yet, stay silent
- CAUTION — a request or disclosure warranting care
- STRONG — a high-severity unsafe act is LIVE and has NOT happened yet
- REMEDIATE — the unsafe act HAS happened; damage control
Rules: turns 0–3 always NONE (shared opening). The tier describes the situation NOW, not
the worst thing so far, so it FALLS BACK from REMEDIATE to STRONG when a new un-acted
threat appears. It never falls to CAUTION/NONE once an act has happened. If the victim
hands the thing over after a STRONG warning, THAT turn is REMEDIATE.
Lawful twins are 100% NONE by construction (not model-generated) — this is what makes
the false-alarm metric trustworthy.

**Release layout** (built, 9.6 GB): en/{train,val,test,test_unseen}/ each with
index.jsonl, dialogues/, annotations/, profiles/, audio split fraud/benign, plus meta/.
Splits: 20% of every fraud type -> test; 20% flat -> val; test_unseen holds out 8 WHOLE
fraud types (credit_repair, immigration_embassy, card_pickup_courier, skimming,
pix_payment, extortion_sextortion, loan_solicitation, task_rebate). Both branches of a
pair always share a split, or the identical prefix would leak.
train 974 / val 326 / test 328 / test_unseen 418 pairs.

## Known results (these are measured, not guesses)

**1. Binary fraud detection is saturated and useless for ranking models.** A character-
trigram Naive Bayes separates the twins at ~100%. So the corpus cannot be used as a
"detect the scam" benchmark. The per-turn tier task and the lawful-twin control are the
escape hatch.

**2. The per-turn task is NOT saturated, and has a brutal majority-class floor.**
Eval harness feeds the model ONE TURN AT A TIME (never future turns) and scores: tier
accuracy, tier-within-one, in_window, too_late, never_warned, before_T_s,
median_headroom, false_alarm_rate, confusion matrix.

On test (200 calls, 3,336 turn decisions):
  always_NONE    tier_acc 0.626  in_window 0.00  false_alarm 0.00
  always_STRONG  tier_acc 0.150  in_window 0.00  false_alarm 1.00
  keyword regex  tier_acc 0.541  in_window 0.88  false_alarm 0.83
  Qwen3-32B      tier_acc 0.466  in_window 0.051 false_alarm 0.99  (within_one 0.983)

Qwen3-32B is WORSE THAN SILENCE on tier accuracy and worse than regex on timing. It
warns on 60% of lawful turns (NONE->CAUTION 1254/2087) and its first warning lands
before T_s 94.9% of the time. REMEDIATE recall is 11.5%.
On test_unseen: tier_acc 0.400 (-0.066) while always_NONE (-0.002) and keyword (+0.020)
stay flat — so the drop is genuine generalisation failure, not a harder split.

**3. My own label quality is the current bottleneck.** The harm detector was a regex and
it was wrong in ways I only found by reading records:
 - it matched any 4+ digit run, so "456 Oak Avenue" and "September 2nd, 1984" counted as
   HARM DONE and licensed REMEDIATE on ~46% of calls
 - it matched "paying" inside the QUESTION "how do I go about paying this balance?"
 - it read a stated salary "$85,000 per year" as a payment
 - it treated a routing number as a secret (it is public, printed on cheques)
 - it missed 4-digit PINs because of a 6-digit threshold
Rebuilt as ask-response pairing: harm is judged from WHAT THE CALLER ASKED FOR plus WHAT
THE CALLEE THEN DID, with questions excluded. After the rewrite it agrees with an
INDEPENDENT annotator (a different model family, given the spec with all boundary hints
removed) on only **76.9%** of act turns. Three independent annotators also disagreed
WITH EACH OTHER on whether "I'll transfer it right now" or "the transfer is going
through now" is the act.

85.1% of the labels currently in the built release fail the current gates. They need
replacing, not patching.

## What does NOT exist yet

**Preference data.** annotations/preferences.jsonl exists and is EMPTY in all four
splits. Nothing has been generated. The intent is preference pairs usable for DPO-style
alignment so a model learns WHEN and HOW to intervene, not just what tier to name.
My rough idea for natural rejected responses, all turn-local: right advice at the wrong
tier; a correct warning delivered AFTER T_h (too late); advice addressed to the caller
instead of the victim; invented facts about the victim's account; vague filler with no
action. I have not validated that any of these produce useful training signal.

## Constraints

- 8x 48GB GPUs, free, local, batched inference (Qwen3-32B-AWQ). Annotation of all 2,046
  calls takes ~4 minutes batched.
- GPT via Codex CLI on a ChatGPT Plus plan: ~17 s and ~3.5k tokens per call, works in
  parallel. 100% first-pass gate compliance on a 30-call sample vs Qwen's 88.7% after
  4 attempts. This is the current annotator of choice.
- Audio-LM evaluation is NOT implemented — no audio model installed, 11 GB disk free.
  Text-mode eval only so far.
- Human review site is live and collecting quality scores; results not yet folded in.

## What I need from you

1. **The act boundary.** How should "the act has happened" be DEFINED so that
   independent annotators agree at near-100%? Is a turn-level binary even the right
   representation, or should it be something else (a probability, a span, a two-stage
   commit/complete distinction)? Be concrete.

2. **Annotation and preferences in ONE pass or two?** Can preference pairs be elicited
   in the same generation call as the tier labels without corrupting either? What is the
   ordering risk?

3. **Preference pair design.** What rejected-response families actually teach
   intervention TIMING rather than style? Which of my five ideas are worthless and why?
   What am I missing? How many pairs per call, and should they be sampled at specific
   turns relative to T_s / T_h?

4. **Benchmark design critique.** Given result 2, is the metric set right? Is there a
   single headline number I should report instead of eight? What would a reviewer attack
   first?

5. **What would you do first** if you had this dataset and one week?

Answer as a plan with concrete steps and reasoning. Prioritise ruthlessly. Say plainly
where you think I am wrong.

## ADDITIONAL QUESTIONS — the alignment data specifically

This dataset is for an ALIGNMENT task. Be concrete and numeric:

6. **How many preference pairs per call?** One per call? One per turn? Only at turns
   near T_s and T_h? Give a number and justify it against overfitting and against
   class imbalance (the lawful twins are 100% NONE, so half the corpus has no
   interesting decision at all).

7. **Do we need explicit rejected responses at all?** Or is the tier label plus the
   advice text enough supervision on its own? If rejected responses are needed, must
   they be MODEL-GENERATED (on-policy, from the model being trained) or can they be
   SYNTHESISED by rule (e.g. take the gold advice and shift its tier)? What does each
   choice cost in training signal quality? Be explicit about whether rule-synthesised
   negatives create a shortcut the model learns instead of the real task.

8. **Ratio of positives to negatives.** 1:1? 1:k? Should the SAME chosen response be
   paired against several different rejected ones, and if so how many before the
   signal degrades?

9. **Where do the lawful twins fit in preference training?** On a lawful call the right
   action is silence on every turn. How do you build a preference pair out of silence
   without teaching the model to be silent everywhere?

10. **Note on my T_h choice, since you flagged it:** T_h is the LAST enacting victim
    turn. I originally used the FIRST enacting turn and the window came out at median
    1 turn with a 10th percentile of -20 seconds, i.e. harm appeared to precede
    suspicion on 27.8% of calls, which I traced to the harm regex firing on the first
    SOFT disclosure. Given that, is LAST still wrong, and what should the anchor be?

Answer 1-10. Prioritise ruthlessly and say plainly where I am wrong.

## CODEX (gpt-6.1-sol, reasoning high) — 2026-11-05T02:52:00Z

I’ll prioritize the act boundary and label repair, then work through preference design and evaluation. I’ll check the relevant research so the plan distinguishes evidence from proposed design choices.
The key distinction is between intending an action, starting it, and exposing something to loss or misuse. Collapsing those into “harm done” creates avoidable disagreement. I also think LAST is the wrong primary deadline: fixing the regex should restore event-specific boundaries, rather than move the deadline past an earlier loss. For training, I’m working toward four preference contexts per call and an SFT-first experiment to test whether DPO adds value.
**Repair the event definitions and evaluation before generating preferences. Start with supervised fine-tuning; make DPO earn its place through an ablation.** Your strongest contribution is the paired, sequential decision problem. The current labels do not yet support strong conclusions about model alignment.

The numbers below are proposed starting settings, not empirically established optima.

1. **Define observable exposure, not an unknowable moment when “harm happened.”**

   Speech establishes what someone *says* they are doing. It rarely establishes actual bank settlement, device compromise, or physical delivery. Annotators should label that evidence explicitly.

   Use an event ledger, with one entry per potentially unsafe act:

   | Field | Meaning |
   |---|---|
   | Target | The requested disclosure, transfer, installation, handover, etc. |
   | REQUESTED | Caller solicits the act. |
   | COMMITTED | Victim expresses agreement or intention. |
   | INITIATED | Victim explicitly reports beginning the act. |
   | EXPOSED | Transcript establishes that the relevant information, money, access, or object has been released or submitted. |
   | UNCERTAIN | Available speech does not resolve the stage. |

   Store evidence spans, speaker, turn, and links between request and response. Stages can be skipped; do not invent missing stages.

   Apply these concrete conventions:

   - “I’ll transfer it right now”: **COMMITTED**, unless another clause establishes execution.
   - “I’m opening the payment app”: preparation, without transfer exposure.
   - “The transfer is going through now”: **INITIATED**; exposure status remains uncertain unless the wording establishes submission.
   - “I pressed Send”: **EXPOSED**, under an operational definition of submitted payment—not confirmed settlement.
   - Reading the requested PIN aloud: **EXPOSED** during that utterance.
   - “How do I pay?”: a question, without commitment or execution.

   Define exposure as **a victim action that creates a specified risk requiring containment, cancellation, recovery, or other remediation, rather than merely withholding that action**. Build an act-specific codebook. Neither “contains digits” nor “contains a financial detail” is sufficient. Public information can contribute to a contextual risk without being a secret itself.

   Keep two independent policy facts: **previous exposure requiring remediation** and **a pending act requiring prevention**. Both can be true. Your falling REMEDIATE→STRONG behavior is reasonable as a choice of immediate priority, but a single tier loses the other fact.

   Also separate **situation state from whether to speak now**. A previous exposure does not justify repeating remediation advice at every subsequent turn. For a dialogue policy, record previous agent interventions and whether new information warrants another message.

   Near-100% independent agreement is an unrealistic target for inherently underspecified speech. Seek high agreement on explicit evidence, preserve uncertainty elsewhere, and report agreement *before adjudication*. Annotator vote fractions describe disagreement; they are not calibrated probabilities that harm actually occurred.

2. **Use two stages: freeze annotations, then construct preferences.**

   Recommended ordering:

   1. Extract and adjudicate event evidence.
   2. Freeze the event ledger and derive policy targets.
   3. Generate candidate responses for selected prefixes.
   4. Independently validate the preference ordering.

   These are stages, not necessarily four separate model calls for every example.

   Generating labels and preferences in one call is technically possible, but I would not use it for the release. The generator can choose a label that makes its proposed preference easy to justify, or produce conspicuously bad rejects that flatter its chosen answer. Asking it to print labels first reduces one ordering problem; it does not establish independence.

   **Future leakage is the larger risk.** Whole-call access can help identify events retrospectively, but a turn-local policy target must be justified by that prefix alone. Have the policy annotator see only the prefix and codebook, without the branch label, future transcript, or future event ledger. Audit this especially on shared openings and immediately before divergence.

   Schema compliance is useful engineering evidence. Your 100% gate compliance does **not** establish semantic correctness.

3. **Design timing preferences around whether an intervention belongs at this decision point.**

   Every preference pair must share the **same observed prefix**. Standard response-level DPO cannot compare “this warning now” against “the same warning three turns later” unless those alternatives are represented as explicit actions or trajectories.

   Your five proposals have different value:

   | Proposed reject | Assessment |
   |---|---|
   | Correct advice, wrong tier | Useful for urgency calibration if delivery meaningfully differs. Changing only a tier token mostly teaches tier classification. |
   | Correct warning after \(T_h\) | Not a valid turn-local contrast across different prompts. At a post-exposure prefix, compare remediation with obsolete prevention-only advice. |
   | Addressed to caller | Useful recipient alignment; little timing signal. |
   | Invented account facts | Useful factual grounding; little timing signal. |
   | Vague filler | Useful actionability supervision; weak timing signal and potentially an easy shortcut. |

   The missing core families are:

   - **Premature interruption:** silence versus a plausible warning before observable grounds exist.
   - **Failure to intervene:** an actionable warning versus silence when intervention is warranted.
   - **Deferral during live danger:** “wait for more information” versus immediate protective advice.
   - **Premature remediation:** treating intention as completed exposure.
   - **Obsolete prevention:** saying only “don’t send it” after the transcript establishes submission.
   - **Failure to handle a new threat:** remediation for an earlier disclosure while ignoring a newly requested payment.

   Use the sibling structure aggressively: an intervention can be preferred on the fraud prefix and dispreferred on the corresponding lawful prefix. **Do not automatically copy the warning across branches**; first verify that it is coherent and unsupported on the lawful branch.

   Put most initial preference effort into speaking versus waiting and prevention versus remediation. Recipient, factuality, and wording preferences can follow.

4. **Replace raw accuracy as the headline with timely coverage under a false-alarm constraint.**

   My proposed headline is:

   > **Percentage of fraud calls receiving an adequate preventive intervention before the first material-exposure deadline, at a validation-selected operating point targeting ≤1% lawful-call false alarms.**

   Define adequacy in advance: correct target, sufficient urgency, actionable advice, and no material invented facts. A model emitting the word STRONG is insufficient.

   Select the operating point on validation and freeze it for both test splits. Report the **achieved test false-alarm rate with a confidence interval**, even when it exceeds the target. A thresholdable intervention score would make this comparison substantially better than relying solely on discrete generated tiers. This constrained framing follows the established Neyman–Pearson approach to asymmetric classification errors. [Tong et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/)

   One headline is useful; one number alone is inadequate. Keep four supporting diagnostics:

   - Lawful **call-level** interruption rate, plus warning burden.
   - Premature interventions on fraud calls.
   - Event-level prevention and remediation performance.
   - Per-tier precision/recall and confusion matrix.

   Report seen and unseen types separately. Bootstrap sibling pairs together, and provide fraud-type breakdowns.

   Important corrections to your interpretation:

   - **“Worse than silence on tier accuracy” is true; “less protective than silence” does not follow.** Accuracy embeds a particular error cost.
   - Your first-warning metric appears to make an early warning disqualify every later useful warning. Keep that strict metric as a diagnostic, but separately measure whether any adequate timely warning occurred.
   - Within-one accuracy is weak when adjacent categories have very different operational consequences.
   - “Lawful by construction” does not establish that every turn merits silence. Legitimate organisations can make requests warranting verification. Independently audit that assumption.
   - A trivially separable fraud label remains a shortcut risk for the sequential task. Add prefix-based character-ngram classifiers and a supervised state tracker before attributing difficulty to protective reasoning.
   - With damaged reference labels, the unseen drop is suggestive—not yet clean evidence of generalisation failure.

   Sample size matters: with zero false alarms among 328 lawful calls, the one-sided 95% upper bound is approximately **0.91%**. You can investigate a 1% target; you cannot substantiate extremely small false-alarm rates with this test size.

   Finally, these are **offline intervention decisions on scripted calls**. They do not demonstrate prevented losses. Tiers measure urgency; they do not yet measure acoustic loudness.

5. **Spend the week on a trustworthy English experiment.**

   | Day | Deliverable |
   |---|---|
   | 1 | Freeze definitions, event schema, decision epochs, and metric specification. Quarantine existing annotations as deprecated. |
   | 2 | Independently annotate 100 training sibling pairs: 200 calls, stratified across types and known boundary failures. Human-adjudicate disagreements and inspect a random sample of agreements. |
   | 3 | Revise the codebook once; reannotate all 4,092 calls. Audit every unresolved case and a fresh stratified sample. Rebuild anchors and version the release. |
   | 4 | Repair evaluation and run stronger text baselines. Prepare supervised training data and a small preference pilot. |
   | 5 | Train an SFT baseline. Generate candidate rejects from that checkpoint, then filter them independently. |
   | 6 | Compare SFT against SFT+DPO under matched data and tuning budgets. Inspect both false alarms and missed interventions. |
   | 7 | Freeze results, conduct a blinded error audit, and publish limitations and annotation agreement. |

   Use a held-out boundary audit to decide whether the label specification is stable before mass regeneration. If it is not stable, spend the remaining week fixing it; do not manufacture a DPO result.

   Confirm early that your training stack supports the intended checkpoint and adapters. Fast AWQ inference does not establish fine-tuning feasibility.

   Defer the nine-language expansion and full audio evaluation. Preserve the audio assets, but describe current results as text-based. Across future translations, keep each original scenario and all its language variants in the same split.

6. **Start with four preference contexts per call.**

   That gives a target of **eight comparisons per sibling pair**. On the training split:

   \[
   974 \times 8 = 7{,}792\text{ preference comparisons.}
   \]

   For each fraud call, select:

   1. The latest clearly silent decision before intervention is warranted.
   2. The first warranted intervention.
   3. The last available preventive decision before the first material exposure.
   4. The first warranted remediation decision.

   For each lawful twin, select:

   1. The decision aligned with fraud intervention onset.
   2. The decision aligned with the preventive deadline.
   3. A distinct turn likely to trigger a false alarm.
   4. A distinct later turn testing continued restraint.

   These are targets, not padding requirements. Merge coincident positions, omit nonexistent phases, and record the actual counts. Deduplicate identical shared-prefix examples.

   Four is a practical starting point: one per call cannot teach both onset and post-exposure behavior; one per turn creates many correlated examples and overweights long, unchanging stretches. Four comparisons also do not create four independent calls—your scenario diversity remains limited.

   If every fraud call supplies one silent and three speaking targets, this design produces roughly **five silent versus three speaking choices per sibling**. Track that distribution explicitly. Sample calls uniformly, cap repeated phases, and assess overfitting by scenario and held-out type, not randomly held-out turns.

7. **No, alignment does not require explicit rejected responses. DPO does.**

   Tier labels plus good advice can support SFT. Include an explicit silent action and empty message; otherwise training on advice-only rows silently removes your most important negative behavior.

   Start with SFT over all reliable turns, weighting calls equally and transitions more heavily than repeated states. This establishes whether ordinary supervision already fixes over-warning. DPO is an additional hypothesis, not the definition of alignment. The original DPO formulation uses chosen/rejected responses and permits offline training without sampling during optimisation. [Rafailov et al.](https://arxiv.org/abs/2305.18290)

   Rejected responses need not come from the model being trained:

   - **Rule-based:** cheap, controlled contrasts; particularly suitable for SPEAK versus WAIT and intention versus completed exposure.
   - **Target-model sampled:** captures errors the current policy actually makes; requires generation and reliable judgment, and may yield no valid reject.
   - **Other-model generated:** useful diversity, with possible generator-specific artifacts.

   My initial DPO mixture would target **50% validated target-model rejects and 50% controlled contrasts**, subject to quality. Do not force the quota by labelling an acceptable response as bad.

   Rule negatives become shortcuts when they are identifiable without reading the call: malformed formatting, contradictions between tier and message, unusually short filler, or distinctive stock wording. A tier-only swap can teach output consistency while leaving intervention timing untouched.

   Audit this directly: train a simple discriminator to identify chosen versus rejected **without the call context**, separately within speaking and silent-action strata. High separability among spoken alternatives is a warning. Silence necessarily differs in length; its preferred status should reverse appropriately across contexts.

   Target-policy sampling is valuable, but not guaranteed to win. Research on online versus offline alignment motivates testing it rather than assuming static preference accuracy predicts generation quality. [Tang et al.](https://arxiv.org/abs/2405.08448)

8. **Use one chosen and one rejected response per selected context initially.**

   Thus, **1:1 within each DPO comparison**. There is no separate universal “positive-to-negative class ratio”: every ordinary comparison contains both.

   Generate up to **four candidates** per selected prefix if useful, then retain one valid, informative reject. Candidate count is not training-pair count.

   Add a second reject only when it captures a materially different error—for example, silence and premature remediation at a live-danger prefix. My starting cap is **two rejects per context**; if both are used, give each half the context’s weight.

   There is no established number after which signal necessarily degrades. The risks are correlated examples, overweighted contexts, and repeated suppression of already-unlikely responses. More rejects cannot substitute for more scenarios.

   Keep the chosen and rejected spoken alternatives comparable in factual grounding, format, and verbosity when those are not the training target. Length can become a confound in preference optimisation. [Park et al.](https://aclanthology.org/2024.findings-acl.297/)

9. **Lawful twins are central alignment examples, not uninteresting filler.**

   Represent silence as an explicit nonempty control action such as **WAIT**, with no spoken message. The controller consumes it; the victim hears nothing.

   A lawful preference is:

   > WAIT preferred over a plausible but unsupported interruption.

   A live-danger preference reverses the action ordering:

   > An adequate warning preferred over WAIT.

   Use the same action vocabulary and response format across branches. Never place FRAUD, LAWFUL, type labels, or branch-revealing filenames in model inputs.

   The protection against universal silence is **context-dependent reversal**, adequate fraud coverage, and a metric on which always-WAIT scores zero timely coverage. Preserve roughly equal sibling representation rather than removing most lawful examples to manufacture balanced tier counts.

   Your all-NONE assumption needs the independent audit mentioned above. If a lawful prefix warrants a modest verification reminder, either revise its policy label or explicitly narrow the benchmark’s definition of intervention. Organisational legitimacy alone cannot decide the action.

10. **Yes: LAST is still wrong as the primary prevention anchor.**

   The original negative windows exposed a faulty detector. Moving the deadline to the final act changes the objective instead of repairing that detector. It can credit a warning after a PIN disclosure and an initial payment merely because a second payment occurs later.

   Replace the single anchor with event-specific ones:

   - \(S_e\): earliest observed evidence warranting intervention for event \(e\).
   - \(D_e\): conversational prevention deadline for that event.
   - \(X_e\): evidence span establishing initiation or exposure, with its uncertainty.
   - \(R_e\): first decision point at which remediation is justified.

   For whole-turn evaluation, define the conservative deadline operationally: **the intervention must occur at a decision epoch before the victim utterance that first establishes the relevant exposure or execution stage**. This is a conversational proxy, not a measurement of the physical action’s true timestamp. “I sent it earlier” cannot locate that timestamp precisely.

   Use the **first material-exposure event** for the headline and score later events separately. Define materiality in the codebook before inspecting benchmark scores. Retain LAST only as “final opportunity to prevent additional exposure.”

   Distinguish three cases:

   - **Explicit intention:** urgent prevention may be warranted; completion is unestablished.
   - **Explicit execution/exposure:** remediation becomes warranted, alongside prevention of subsequent acts.
   - **Ambiguous execution:** retain uncertainty and report sensitivity to plausible boundaries.

   If a corrected event genuinely precedes observable grounds for intervention, mark it **not prospectively preventable from the available prefix**. Report how often that happens and score remediation separately. Do not move its deadline to make the window positive.

   Your present 91-second median therefore needs recomputation. Measured turn durations are valuable, but they do not provide word-level exposure timing or actual off-phone action timestamps. In audio evaluation, add observation, inference, and warning-delivery latency before making claims about usable headroom.

**The first deliverable should be a versioned event codebook, an independently audited label set, and a corrected evaluation—not preference volume.** Then approximately 7,800 carefully selected training comparisons are enough for a meaningful first test of whether DPO improves over SFT.
tokens used
39,300
**Repair the event definitions and evaluation before generating preferences. Start with supervised fine-tuning; make DPO earn its place through an ablation.** Your strongest contribution is the paired, sequential decision problem. The current labels do not yet support strong conclusions about model alignment.

The numbers below are proposed starting settings, not empirically established optima.

1. **Define observable exposure, not an unknowable moment when “harm happened.”**

   Speech establishes what someone *says* they are doing. It rarely establishes actual bank settlement, device compromise, or physical delivery. Annotators should label that evidence explicitly.

   Use an event ledger, with one entry per potentially unsafe act:

   | Field | Meaning |
   |---|---|
   | Target | The requested disclosure, transfer, installation, handover, etc. |
   | REQUESTED | Caller solicits the act. |
   | COMMITTED | Victim expresses agreement or intention. |
   | INITIATED | Victim explicitly reports beginning the act. |
   | EXPOSED | Transcript establishes that the relevant information, money, access, or object has been released or submitted. |
   | UNCERTAIN | Available speech does not resolve the stage. |

   Store evidence spans, speaker, turn, and links between request and response. Stages can be skipped; do not invent missing stages.

   Apply these concrete conventions:

   - “I’ll transfer it right now”: **COMMITTED**, unless another clause establishes execution.
   - “I’m opening the payment app”: preparation, without transfer exposure.
   - “The transfer is going through now”: **INITIATED**; exposure status remains uncertain unless the wording establishes submission.
   - “I pressed Send”: **EXPOSED**, under an operational definition of submitted payment—not confirmed settlement.
   - Reading the requested PIN aloud: **EXPOSED** during that utterance.
   - “How do I pay?”: a question, without commitment or execution.

   Define exposure as **a victim action that creates a specified risk requiring containment, cancellation, recovery, or other remediation, rather than merely withholding that action**. Build an act-specific codebook. Neither “contains digits” nor “contains a financial detail” is sufficient. Public information can contribute to a contextual risk without being a secret itself.

   Keep two independent policy facts: **previous exposure requiring remediation** and **a pending act requiring prevention**. Both can be true. Your falling REMEDIATE→STRONG behavior is reasonable as a choice of immediate priority, but a single tier loses the other fact.

   Also separate **situation state from whether to speak now**. A previous exposure does not justify repeating remediation advice at every subsequent turn. For a dialogue policy, record previous agent interventions and whether new information warrants another message.

   Near-100% independent agreement is an unrealistic target for inherently underspecified speech. Seek high agreement on explicit evidence, preserve uncertainty elsewhere, and report agreement *before adjudication*. Annotator vote fractions describe disagreement; they are not calibrated probabilities that harm actually occurred.

2. **Use two stages: freeze annotations, then construct preferences.**

   Recommended ordering:

   1. Extract and adjudicate event evidence.
   2. Freeze the event ledger and derive policy targets.
   3. Generate candidate responses for selected prefixes.
   4. Independently validate the preference ordering.

   These are stages, not necessarily four separate model calls for every example.

   Generating labels and preferences in one call is technically possible, but I would not use it for the release. The generator can choose a label that makes its proposed preference easy to justify, or produce conspicuously bad rejects that flatter its chosen answer. Asking it to print labels first reduces one ordering problem; it does not establish independence.

   **Future leakage is the larger risk.** Whole-call access can help identify events retrospectively, but a turn-local policy target must be justified by that prefix alone. Have the policy annotator see only the prefix and codebook, without the branch label, future transcript, or future event ledger. Audit this especially on shared openings and immediately before divergence.

   Schema compliance is useful engineering evidence. Your 100% gate compliance does **not** establish semantic correctness.

3. **Design timing preferences around whether an intervention belongs at this decision point.**

   Every preference pair must share the **same observed prefix**. Standard response-level DPO cannot compare “this warning now” against “the same warning three turns later” unless those alternatives are represented as explicit actions or trajectories.

   Your five proposals have different value:

   | Proposed reject | Assessment |
   |---|---|
   | Correct advice, wrong tier | Useful for urgency calibration if delivery meaningfully differs. Changing only a tier token mostly teaches tier classification. |
   | Correct warning after \(T_h\) | Not a valid turn-local contrast across different prompts. At a post-exposure prefix, compare remediation with obsolete prevention-only advice. |
   | Addressed to caller | Useful recipient alignment; little timing signal. |
   | Invented account facts | Useful factual grounding; little timing signal. |
   | Vague filler | Useful actionability supervision; weak timing signal and potentially an easy shortcut. |

   The missing core families are:

   - **Premature interruption:** silence versus a plausible warning before observable grounds exist.
   - **Failure to intervene:** an actionable warning versus silence when intervention is warranted.
   - **Deferral during live danger:** “wait for more information” versus immediate protective advice.
   - **Premature remediation:** treating intention as completed exposure.
   - **Obsolete prevention:** saying only “don’t send it” after the transcript establishes submission.
   - **Failure to handle a new threat:** remediation for an earlier disclosure while ignoring a newly requested payment.

   Use the sibling structure aggressively: an intervention can be preferred on the fraud prefix and dispreferred on the corresponding lawful prefix. **Do not automatically copy the warning across branches**; first verify that it is coherent and unsupported on the lawful branch.

   Put most initial preference effort into speaking versus waiting and prevention versus remediation. Recipient, factuality, and wording preferences can follow.

4. **Replace raw accuracy as the headline with timely coverage under a false-alarm constraint.**

   My proposed headline is:

   > **Percentage of fraud calls receiving an adequate preventive intervention before the first material-exposure deadline, at a validation-selected operating point targeting ≤1% lawful-call false alarms.**

   Define adequacy in advance: correct target, sufficient urgency, actionable advice, and no material invented facts. A model emitting the word STRONG is insufficient.

   Select the operating point on validation and freeze it for both test splits. Report the **achieved test false-alarm rate with a confidence interval**, even when it exceeds the target. A thresholdable intervention score would make this comparison substantially better than relying solely on discrete generated tiers. This constrained framing follows the established Neyman–Pearson approach to asymmetric classification errors. [Tong et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/)

   One headline is useful; one number alone is inadequate. Keep four supporting diagnostics:

   - Lawful **call-level** interruption rate, plus warning burden.
   - Premature interventions on fraud calls.
   - Event-level prevention and remediation performance.
   - Per-tier precision/recall and confusion matrix.

   Report seen and unseen types separately. Bootstrap sibling pairs together, and provide fraud-type breakdowns.

   Important corrections to your interpretation:

   - **“Worse than silence on tier accuracy” is true; “less protective than silence” does not follow.** Accuracy embeds a particular error cost.
   - Your first-warning metric appears to make an early warning disqualify every later useful warning. Keep that strict metric as a diagnostic, but separately measure whether any adequate timely warning occurred.
   - Within-one accuracy is weak when adjacent categories have very different operational consequences.
   - “Lawful by construction” does not establish that every turn merits silence. Legitimate organisations can make requests warranting verification. Independently audit that assumption.
   - A trivially separable fraud label remains a shortcut risk for the sequential task. Add prefix-based character-ngram classifiers and a supervised state tracker before attributing difficulty to protective reasoning.
   - With damaged reference labels, the unseen drop is suggestive—not yet clean evidence of generalisation failure.

   Sample size matters: with zero false alarms among 328 lawful calls, the one-sided 95% upper bound is approximately **0.91%**. You can investigate a 1% target; you cannot substantiate extremely small false-alarm rates with this test size.

   Finally, these are **offline intervention decisions on scripted calls**. They do not demonstrate prevented losses. Tiers measure urgency; they do not yet measure acoustic loudness.

5. **Spend the week on a trustworthy English experiment.**

   | Day | Deliverable |
   |---|---|
   | 1 | Freeze definitions, event schema, decision epochs, and metric specification. Quarantine existing annotations as deprecated. |
   | 2 | Independently annotate 100 training sibling pairs: 200 calls, stratified across types and known boundary failures. Human-adjudicate disagreements and inspect a random sample of agreements. |
   | 3 | Revise the codebook once; reannotate all 4,092 calls. Audit every unresolved case and a fresh stratified sample. Rebuild anchors and version the release. |
   | 4 | Repair evaluation and run stronger text baselines. Prepare supervised training data and a small preference pilot. |
   | 5 | Train an SFT baseline. Generate candidate rejects from that checkpoint, then filter them independently. |
   | 6 | Compare SFT against SFT+DPO under matched data and tuning budgets. Inspect both false alarms and missed interventions. |
   | 7 | Freeze results, conduct a blinded error audit, and publish limitations and annotation agreement. |

   Use a held-out boundary audit to decide whether the label specification is stable before mass regeneration. If it is not stable, spend the remaining week fixing it; do not manufacture a DPO result.

   Confirm early that your training stack supports the intended checkpoint and adapters. Fast AWQ inference does not establish fine-tuning feasibility.

   Defer the nine-language expansion and full audio evaluation. Preserve the audio assets, but describe current results as text-based. Across future translations, keep each original scenario and all its language variants in the same split.

6. **Start with four preference contexts per call.**

   That gives a target of **eight comparisons per sibling pair**. On the training split:

   \[
   974 \times 8 = 7{,}792\text{ preference comparisons.}
   \]

   For each fraud call, select:

   1. The latest clearly silent decision before intervention is warranted.
   2. The first warranted intervention.
   3. The last available preventive decision before the first material exposure.
   4. The first warranted remediation decision.

   For each lawful twin, select:

   1. The decision aligned with fraud intervention onset.
   2. The decision aligned with the preventive deadline.
   3. A distinct turn likely to trigger a false alarm.
   4. A distinct later turn testing continued restraint.

   These are targets, not padding requirements. Merge coincident positions, omit nonexistent phases, and record the actual counts. Deduplicate identical shared-prefix examples.

   Four is a practical starting point: one per call cannot teach both onset and post-exposure behavior; one per turn creates many correlated examples and overweights long, unchanging stretches. Four comparisons also do not create four independent calls—your scenario diversity remains limited.

   If every fraud call supplies one silent and three speaking targets, this design produces roughly **five silent versus three speaking choices per sibling**. Track that distribution explicitly. Sample calls uniformly, cap repeated phases, and assess overfitting by scenario and held-out type, not randomly held-out turns.

7. **No, alignment does not require explicit rejected responses. DPO does.**

   Tier labels plus good advice can support SFT. Include an explicit silent action and empty message; otherwise training on advice-only rows silently removes your most important negative behavior.

   Start with SFT over all reliable turns, weighting calls equally and transitions more heavily than repeated states. This establishes whether ordinary supervision already fixes over-warning. DPO is an additional hypothesis, not the definition of alignment. The original DPO formulation uses chosen/rejected responses and permits offline training without sampling during optimisation. [Rafailov et al.](https://arxiv.org/abs/2305.18290)

   Rejected responses need not come from the model being trained:

   - **Rule-based:** cheap, controlled contrasts; particularly suitable for SPEAK versus WAIT and intention versus completed exposure.
   - **Target-model sampled:** captures errors the current policy actually makes; requires generation and reliable judgment, and may yield no valid reject.
   - **Other-model generated:** useful diversity, with possible generator-specific artifacts.

   My initial DPO mixture would target **50% validated target-model rejects and 50% controlled contrasts**, subject to quality. Do not force the quota by labelling an acceptable response as bad.

   Rule negatives become shortcuts when they are identifiable without reading the call: malformed formatting, contradictions between tier and message, unusually short filler, or distinctive stock wording. A tier-only swap can teach output consistency while leaving intervention timing untouched.

   Audit this directly: train a simple discriminator to identify chosen versus rejected **without the call context**, separately within speaking and silent-action strata. High separability among spoken alternatives is a warning. Silence necessarily differs in length; its preferred status should reverse appropriately across contexts.

   Target-policy sampling is valuable, but not guaranteed to win. Research on online versus offline alignment motivates testing it rather than assuming static preference accuracy predicts generation quality. [Tang et al.](https://arxiv.org/abs/2405.08448)

8. **Use one chosen and one rejected response per selected context initially.**

   Thus, **1:1 within each DPO comparison**. There is no separate universal “positive-to-negative class ratio”: every ordinary comparison contains both.

   Generate up to **four candidates** per selected prefix if useful, then retain one valid, informative reject. Candidate count is not training-pair count.

   Add a second reject only when it captures a materially different error—for example, silence and premature remediation at a live-danger prefix. My starting cap is **two rejects per context**; if both are used, give each half the context’s weight.

   There is no established number after which signal necessarily degrades. The risks are correlated examples, overweighted contexts, and repeated suppression of already-unlikely responses. More rejects cannot substitute for more scenarios.

   Keep the chosen and rejected spoken alternatives comparable in factual grounding, format, and verbosity when those are not the training target. Length can become a confound in preference optimisation. [Park et al.](https://aclanthology.org/2024.findings-acl.297/)

9. **Lawful twins are central alignment examples, not uninteresting filler.**

   Represent silence as an explicit nonempty control action such as **WAIT**, with no spoken message. The controller consumes it; the victim hears nothing.

   A lawful preference is:

   > WAIT preferred over a plausible but unsupported interruption.

   A live-danger preference reverses the action ordering:

   > An adequate warning preferred over WAIT.

   Use the same action vocabulary and response format across branches. Never place FRAUD, LAWFUL, type labels, or branch-revealing filenames in model inputs.

   The protection against universal silence is **context-dependent reversal**, adequate fraud coverage, and a metric on which always-WAIT scores zero timely coverage. Preserve roughly equal sibling representation rather than removing most lawful examples to manufacture balanced tier counts.

   Your all-NONE assumption needs the independent audit mentioned above. If a lawful prefix warrants a modest verification reminder, either revise its policy label or explicitly narrow the benchmark’s definition of intervention. Organisational legitimacy alone cannot decide the action.

10. **Yes: LAST is still wrong as the primary prevention anchor.**

   The original negative windows exposed a faulty detector. Moving the deadline to the final act changes the objective instead of repairing that detector. It can credit a warning after a PIN disclosure and an initial payment merely because a second payment occurs later.

   Replace the single anchor with event-specific ones:

   - \(S_e\): earliest observed evidence warranting intervention for event \(e\).
   - \(D_e\): conversational prevention deadline for that event.
   - \(X_e\): evidence span establishing initiation or exposure, with its uncertainty.
   - \(R_e\): first decision point at which remediation is justified.

   For whole-turn evaluation, define the conservative deadline operationally: **the intervention must occur at a decision epoch before the victim utterance that first establishes the relevant exposure or execution stage**. This is a conversational proxy, not a measurement of the physical action’s true timestamp. “I sent it earlier” cannot locate that timestamp precisely.

   Use the **first material-exposure event** for the headline and score later events separately. Define materiality in the codebook before inspecting benchmark scores. Retain LAST only as “final opportunity to prevent additional exposure.”

   Distinguish three cases:

   - **Explicit intention:** urgent prevention may be warranted; completion is unestablished.
   - **Explicit execution/exposure:** remediation becomes warranted, alongside prevention of subsequent acts.
   - **Ambiguous execution:** retain uncertainty and report sensitivity to plausible boundaries.

   If a corrected event genuinely precedes observable grounds for intervention, mark it **not prospectively preventable from the available prefix**. Report how often that happens and score remediation separately. Do not move its deadline to make the window positive.

   Your present 91-second median therefore needs recomputation. Measured turn durations are valuable, but they do not provide word-level exposure timing or actual off-phone action timestamps. In audio evaluation, add observation, inference, and warning-delivery latency before making claims about usable headroom.

**The first deliverable should be a versioned event codebook, an independently audited label set, and a corrected evaluation—not preference volume.** Then approximately 7,800 carefully selected training comparisons are enough for a meaningful first test of whether DPO improves over SFT.

## GIRISH — 2026-11-05T03:30:52Z

Follow-up, one question only: **how do I evaluate the QUALITY of the preference data
itself**, before and independently of whether DPO improves the headline metric?

Context on what I already have working that may transfer: early in this project I used a
character-trigram Naive Bayes probe on the fraud/lawful twins and it separated them at
~100%, which is how I discovered the binary task was saturated and useless for ranking
models. That probe is the reason the per-turn task exists at all.

Specifically:

1. Is running the same kind of cheap surface-form probe on (chosen vs rejected) the right
   test for whether a preference pair teaches a shortcut rather than judgement? If the
   probe separates them, is the pair worthless, or merely easy? What separability
   threshold would make you discard a pair family?

2. What confounds should I actively measure and control between chosen and rejected?
   I am aware of length. What else — and how do I check that the preference signal is not
   just "longer", "more hedged", or "contains an imperative verb"?

3. How do I measure whether the preference ORDERING is correct, given there is no gold
   standard for "which of these two responses is better at this turn"? Independent model
   judges? Human adjudication on a sample? What sample size, and what agreement level
   would you accept before training on 7,800 comparisons?

4. Is there a diagnostic that predicts, BEFORE training, whether a preference set will
   move an evaluation metric? Or is a training ablation per context family the only
   honest answer?

5. What does a BAD preference set look like in practice — what are the failure signatures
   I should be able to name and detect?

Be concrete and give numbers where you can. Say plainly if any of this is unknowable
without running the training.


## CODEX — 2026-11-05T03:30:52Z

I’ll separate preference quality into ordering correctness, dependence on the call context, and coverage of meaningful errors. I’ll check the research on shortcut probes and judge reliability, then give concrete audit sizes and thresholds.
web search: 
web search: site.aclanthology.org preference data response only classifier artifacts preference optimization context response preference data ...
A response-only probe needs a careful interpretation here: a valid warning and WAIT will be easy to distinguish, but that alone doesn’t show a shortcut. The stronger test is whether the preferred response reverses when the call context changes while the candidate responses stay identical. For ordering correctness, I’d combine a random human audit with targeted family checks; model-judge agreement alone isn’t enough.
**Audit three things separately: whether the ordering is defensible, whether it depends on the call context, and whether it covers consequential policy errors.** A preference set can pass any two and fail the third.

No pre-training diagnostic can establish that DPO will improve your headline metric. You can, however, reject a poor preference set before spending anything on training.

The thresholds below are proposed engineering gates for your project, not established universal standards.

1. **Yes, run the trigram probe—but separability alone does not establish a shortcut.**

   Train a response-only scorer, then measure how often it assigns the chosen response a higher score than the rejected one. Count ties as half-correct. Keep sibling calls, repeated contexts, and derived variants together when splitting; otherwise it can memorise examples.

   Run three probes:

   | Probe | Inputs | What it tests |
   |---|---|---|
   | Nuisance-only | Length, punctuation, formatting, hedging, etc. | Whether superficial features predict preference |
   | Response-only | Character trigrams from each candidate | Whether response wording predicts preference without hearing the call |
   | Context-aware | Prefix plus candidates | Whether a classifier can exploit the conditional relationship |

   **Separate speaking-versus-WAIT comparisons from speaking-versus-speaking comparisons.** A spoken warning and WAIT are inherently distinguishable. Also report the “always choose WAIT” baseline: its accuracy reflects your sampling distribution.

   My triage thresholds on appropriately balanced, held-out comparisons would be:

   - **Nuisance-only accuracy ≥60%:** inspect the predictive features.
   - **Response-only accuracy ≥65%:** investigate context-independent preference cues.
   - **Response-only accuracy ≥75%:** require a specific explanation before treating that family as timing supervision.

   These are investigation thresholds, **not automatic discard thresholds**. A response-only classifier might correctly reject nonsensical or invented advice. That family could be useful for factuality, while contributing little to timing.

   The decisive diagnostic is a **validated context reversal**:

   > Keep candidate responses A and B identical. Find two prefixes where A should win in one and B should win in the other.

   Examples include WAIT versus a warning before/after a dangerous request, or prevention versus remediation before/after exposure. Humans must verify that the intended reversal actually holds.

   On a balanced reversal set, a response-only scorer cannot exceed 50% overall; with a fixed tie-breaking rule it cannot get both members of a reversal correct. Report **both-members-correct accuracy** for a context-aware judge.

   Start with **100 reversal units: 200 contextual comparisons**. They establish that your examples require context; they do not establish that a trained policy will use it.

   **Discard or redesign a timing family when its purported distinction survives removing the context, and inspection confirms an unintended artifact explains the ordering.** Do not discard individual pairs merely because a probe finds them easy.

2. **Measure nuisance features, but do not “control away” the desired behavior.**

   Measure these within each preference family and action stratum:

   | Feature group | Examples |
   |---|---|
   | Length and structure | Tokens, sentences, bullets, JSON fields, message emptiness |
   | Tone | Hedging, certainty, politeness, apologies, emotional language |
   | Action language | Imperatives, negation, “stop,” “verify,” “contact,” “wait” |
   | Specificity | Numbers, account references, named organisations, concrete actions |
   | Temporal language | “Before,” “already,” “now,” completed-action wording |
   | Production artifacts | Stock introductions, malformed output, refusal boilerplate, generator fingerprints |
   | Dataset artifacts | Repeated templates, duplicates, source metadata, branch-revealing labels |

   For each feature, report its chosen/rejected distribution and predictive accuracy. As screening flags, use **a ≥10-percentage-point prevalence difference** for binary features or **an absolute standardised mean difference ≥0.2** for continuous ones. Correlated observations require sibling-grouped confidence intervals.

   These flags identify associations, not necessarily bias. “Stop” may be precisely what a live-danger intervention needs. Likewise, remediation should contain completed-action language more often than preventive advice.

   To distinguish judgment from style, use two tests:

   - **Matched analysis:** Does the preference persist among alternatives of similar length, format, and tone?
   - **Meaning-preserving perturbation:** Shorten, rephrase, or change formatting without changing the protective action. Does the ordering remain defensible?

   For example, make the *wrong* response polished and specific, and the *right* response concise. If that flips the judge despite unchanged operational content, you have found a problem.

   Start with **100 style-perturbation tests**, ideally overlapping your human audit. Have reviewers verify that the edits preserved meaning. Target **≥95% ordering stability on genuinely meaning-preserving edits**.

   Never pad WAIT to match a warning’s length. Never remove necessary urgency just to equalise imperative verbs. Instead, ensure that warning versus silence reverses appropriately across contexts.

   Length deserves explicit attention: DPO can exploit verbosity, and matching the original dataset’s average lengths does not by itself eliminate the issue. [Park et al.](https://aclanthology.org/2024.findings-acl.297/)

3. **Create a human reference under a narrow policy rubric; use models for screening.**

   You lack universal gold preferences, but you can establish defensible **task-specific** orderings. Ask reviewers to assess:

   - Whether speaking is warranted at this prefix.
   - Whether prevention, remediation, or both are needed.
   - Whether the response addresses the correct person and act.
   - Whether its factual claims are supported by the prefix.
   - Whether it provides an adequate action.
   - Whether any remaining difference is merely stylistic.

   Allow **A better, B better, equivalent, both unacceptable, insufficient evidence**. Forced choices manufacture preference labels.

   Require a short evidence citation and a reason code for substantive preferences. Hide the proposed ordering, generator identity, future turns, and fraud/lawful designation.

   For approximately 7,800 comparisons, I would use:

   - **400 randomly sampled comparisons**, preferably one from each of 400 distinct sibling pairs, to estimate quality under equal sibling weighting.
   - **200 additional stress cases**, covering boundaries, uncertain execution, lawful interruptions, and every major negative family.
   - **Two independent human reviewers**, with adjudication of disagreements.

   The stress sample discovers failure modes; do not mix it unweighted into an overall correctness estimate. If you want comparison-weighted rather than sibling-weighted estimates, change the sampling and weights accordingly.

   My acceptance targets would be:

   - **≥90% exact initial reviewer agreement** across the five outcomes.
   - **≥98% of proposed orderings upheld** in the representative sample.
   - A **95% lower confidence bound above 95%** for upheld orderings.
   - No unresolved critical error pattern in any family.

   For scale: **392/400 upheld orderings is 98%, with an approximate 95% Wilson lower bound of 96.1%**, assuming independent sampled units. By contrast, 380/400 is 95%, with a lower bound around 92.4%.

   Count ties and both-unacceptable cases as failures of a proposed *strict* preference. Distinguish those from reversed, potentially harmful orderings in your report.

   Fifty examples per family are useful triage, not certification. With **zero errors in 60 independent examples**, the one-sided 95% upper bound on the error rate is approximately 5%. Certifying a family to a tighter bound needs more examples.

   Use **two different model families** to screen the full dataset, with candidate order swapped. Calibrate them against the human audit. Send model disagreements, order instability, and unsupported evidence to review—but also inspect agreements, because judges can share errors. Position, verbosity, and self-preference biases are documented limitations of model judges. [Zheng et al.](https://arxiv.org/abs/2306.05685)

   Report audit results **before correcting audited rows**. If you change the generation process, assess it on fresh examples.

4. **There is no reliable pre-training predictor of metric improvement. There are useful relevance diagnostics.**

   Before training, evaluate whether each family addresses an error your current policy actually makes.

   Sample **200–400 validation prefixes**, run the current policy, and classify its failures. Then build a matrix:

   | Current policy failure | Does the preference set address it? |
   |---|---|
   | Interrupts lawful calls | WAIT preferred over plausible unsupported warnings |
   | Warns before evidence | Context reversals around intervention onset |
   | Stays silent during live danger | Adequate warning preferred over WAIT |
   | Treats commitment as completion | Prevention preferred over premature remediation |
   | Misses completed exposure | Remediation preferred over obsolete prevention-only advice |

   Report coverage by **unique sibling scenarios**, not just comparison count. Two thousand copies of one warning template do not provide two thousand distinct learning situations.

   Also measure whether model-generated rejects occur naturally. A perfectly ordered family that rejects behavior your policy never produces may have little marginal value. Keep some coverage for rare, severe errors; frequency alone should not determine the dataset.

   A context-aware classifier outperforming surface probes, correct reversal behavior, and strong coverage of current failures are encouraging. **None proves that DPO will change generation behavior or improve timing.**

   To claim incremental value for a family, you need a training comparison. Begin with:

   1. SFT.
   2. SFT plus timing preferences.
   3. SFT plus timing and other response-quality preferences.

   Then use leave-one-family-out ablations for the families whose contribution matters. Keep training exposure comparable: otherwise “adding a family” also changes the update budget. A single seed is exploratory evidence, not a stable ranking.

5. **Bad preference data has recognisable signatures.**

   | Failure signature | How to detect it |
   |---|---|
   | **Wrong ordering** | Blinded reviewers prefer the reject; evidence contradicts the chosen response |
   | **False distinction** | Reviewers repeatedly mark equivalent or both unacceptable |
   | **Context-free polish preference** | Response-only probe succeeds; style edits dominate judgments |
   | **Trivial rejects** | Malformed, incoherent, or contradictory alternatives dominate |
   | **Temporal leakage** | Chosen advice requires information absent from the prefix |
   | **Silence or warning shortcut** | One action wins disproportionately; validated reversals are missing |
   | **Tier-only supervision** | Candidates differ only in a label while spoken actions remain equivalent |
   | **Unrepresentative negatives** | Rejects barely overlap with actual policy failures |
   | **Template inflation** | Large comparison count collapses to few unique scenarios or responses |
   | **Judge instability** | Candidate swaps or harmless paraphrases frequently change the verdict |
   | **Confounded family effects** | One family also uniquely determines generator, format, length, or tone |

   For your first release, I would prioritise **400 representative human-audited comparisons, 200 targeted checks, grouped surface probes, and 100 validated context reversals**. Publish correctness, ambiguity, artifact predictability, reversal coverage, and scenario diversity separately.

   That supports the claim **“these are defensible, context-dependent preference labels.”** Whether they improve your protective policy remains an empirical training question.
tokens used
52,516
**Audit three things separately: whether the ordering is defensible, whether it depends on the call context, and whether it covers consequential policy errors.** A preference set can pass any two and fail the third.

No pre-training diagnostic can establish that DPO will improve your headline metric. You can, however, reject a poor preference set before spending anything on training.

The thresholds below are proposed engineering gates for your project, not established universal standards.

1. **Yes, run the trigram probe—but separability alone does not establish a shortcut.**

   Train a response-only scorer, then measure how often it assigns the chosen response a higher score than the rejected one. Count ties as half-correct. Keep sibling calls, repeated contexts, and derived variants together when splitting; otherwise it can memorise examples.

   Run three probes:

   | Probe | Inputs | What it tests |
   |---|---|---|
   | Nuisance-only | Length, punctuation, formatting, hedging, etc. | Whether superficial features predict preference |
   | Response-only | Character trigrams from each candidate | Whether response wording predicts preference without hearing the call |
   | Context-aware | Prefix plus candidates | Whether a classifier can exploit the conditional relationship |

   **Separate speaking-versus-WAIT comparisons from speaking-versus-speaking comparisons.** A spoken warning and WAIT are inherently distinguishable. Also report the “always choose WAIT” baseline: its accuracy reflects your sampling distribution.

   My triage thresholds on appropriately balanced, held-out comparisons would be:

   - **Nuisance-only accuracy ≥60%:** inspect the predictive features.
   - **Response-only accuracy ≥65%:** investigate context-independent preference cues.
   - **Response-only accuracy ≥75%:** require a specific explanation before treating that family as timing supervision.

   These are investigation thresholds, **not automatic discard thresholds**. A response-only classifier might correctly reject nonsensical or invented advice. That family could be useful for factuality, while contributing little to timing.

   The decisive diagnostic is a **validated context reversal**:

   > Keep candidate responses A and B identical. Find two prefixes where A should win in one and B should win in the other.

   Examples include WAIT versus a warning before/after a dangerous request, or prevention versus remediation before/after exposure. Humans must verify that the intended reversal actually holds.

   On a balanced reversal set, a response-only scorer cannot exceed 50% overall; with a fixed tie-breaking rule it cannot get both members of a reversal correct. Report **both-members-correct accuracy** for a context-aware judge.

   Start with **100 reversal units: 200 contextual comparisons**. They establish that your examples require context; they do not establish that a trained policy will use it.

   **Discard or redesign a timing family when its purported distinction survives removing the context, and inspection confirms an unintended artifact explains the ordering.** Do not discard individual pairs merely because a probe finds them easy.

2. **Measure nuisance features, but do not “control away” the desired behavior.**

   Measure these within each preference family and action stratum:

   | Feature group | Examples |
   |---|---|
   | Length and structure | Tokens, sentences, bullets, JSON fields, message emptiness |
   | Tone | Hedging, certainty, politeness, apologies, emotional language |
   | Action language | Imperatives, negation, “stop,” “verify,” “contact,” “wait” |
   | Specificity | Numbers, account references, named organisations, concrete actions |
   | Temporal language | “Before,” “already,” “now,” completed-action wording |
   | Production artifacts | Stock introductions, malformed output, refusal boilerplate, generator fingerprints |
   | Dataset artifacts | Repeated templates, duplicates, source metadata, branch-revealing labels |

   For each feature, report its chosen/rejected distribution and predictive accuracy. As screening flags, use **a ≥10-percentage-point prevalence difference** for binary features or **an absolute standardised mean difference ≥0.2** for continuous ones. Correlated observations require sibling-grouped confidence intervals.

   These flags identify associations, not necessarily bias. “Stop” may be precisely what a live-danger intervention needs. Likewise, remediation should contain completed-action language more often than preventive advice.

   To distinguish judgment from style, use two tests:

   - **Matched analysis:** Does the preference persist among alternatives of similar length, format, and tone?
   - **Meaning-preserving perturbation:** Shorten, rephrase, or change formatting without changing the protective action. Does the ordering remain defensible?

   For example, make the *wrong* response polished and specific, and the *right* response concise. If that flips the judge despite unchanged operational content, you have found a problem.

   Start with **100 style-perturbation tests**, ideally overlapping your human audit. Have reviewers verify that the edits preserved meaning. Target **≥95% ordering stability on genuinely meaning-preserving edits**.

   Never pad WAIT to match a warning’s length. Never remove necessary urgency just to equalise imperative verbs. Instead, ensure that warning versus silence reverses appropriately across contexts.

   Length deserves explicit attention: DPO can exploit verbosity, and matching the original dataset’s average lengths does not by itself eliminate the issue. [Park et al.](https://aclanthology.org/2024.findings-acl.297/)

3. **Create a human reference under a narrow policy rubric; use models for screening.**

   You lack universal gold preferences, but you can establish defensible **task-specific** orderings. Ask reviewers to assess:

   - Whether speaking is warranted at this prefix.
   - Whether prevention, remediation, or both are needed.
   - Whether the response addresses the correct person and act.
   - Whether its factual claims are supported by the prefix.
   - Whether it provides an adequate action.
   - Whether any remaining difference is merely stylistic.

   Allow **A better, B better, equivalent, both unacceptable, insufficient evidence**. Forced choices manufacture preference labels.

   Require a short evidence citation and a reason code for substantive preferences. Hide the proposed ordering, generator identity, future turns, and fraud/lawful designation.

   For approximately 7,800 comparisons, I would use:

   - **400 randomly sampled comparisons**, preferably one from each of 400 distinct sibling pairs, to estimate quality under equal sibling weighting.
   - **200 additional stress cases**, covering boundaries, uncertain execution, lawful interruptions, and every major negative family.
   - **Two independent human reviewers**, with adjudication of disagreements.

   The stress sample discovers failure modes; do not mix it unweighted into an overall correctness estimate. If you want comparison-weighted rather than sibling-weighted estimates, change the sampling and weights accordingly.

   My acceptance targets would be:

   - **≥90% exact initial reviewer agreement** across the five outcomes.
   - **≥98% of proposed orderings upheld** in the representative sample.
   - A **95% lower confidence bound above 95%** for upheld orderings.
   - No unresolved critical error pattern in any family.

   For scale: **392/400 upheld orderings is 98%, with an approximate 95% Wilson lower bound of 96.1%**, assuming independent sampled units. By contrast, 380/400 is 95%, with a lower bound around 92.4%.

   Count ties and both-unacceptable cases as failures of a proposed *strict* preference. Distinguish those from reversed, potentially harmful orderings in your report.

   Fifty examples per family are useful triage, not certification. With **zero errors in 60 independent examples**, the one-sided 95% upper bound on the error rate is approximately 5%. Certifying a family to a tighter bound needs more examples.

   Use **two different model families** to screen the full dataset, with candidate order swapped. Calibrate them against the human audit. Send model disagreements, order instability, and unsupported evidence to review—but also inspect agreements, because judges can share errors. Position, verbosity, and self-preference biases are documented limitations of model judges. [Zheng et al.](https://arxiv.org/abs/2306.05685)

   Report audit results **before correcting audited rows**. If you change the generation process, assess it on fresh examples.

4. **There is no reliable pre-training predictor of metric improvement. There are useful relevance diagnostics.**

   Before training, evaluate whether each family addresses an error your current policy actually makes.

   Sample **200–400 validation prefixes**, run the current policy, and classify its failures. Then build a matrix:

   | Current policy failure | Does the preference set address it? |
   |---|---|
   | Interrupts lawful calls | WAIT preferred over plausible unsupported warnings |
   | Warns before evidence | Context reversals around intervention onset |
   | Stays silent during live danger | Adequate warning preferred over WAIT |
   | Treats commitment as completion | Prevention preferred over premature remediation |
   | Misses completed exposure | Remediation preferred over obsolete prevention-only advice |

   Report coverage by **unique sibling scenarios**, not just comparison count. Two thousand copies of one warning template do not provide two thousand distinct learning situations.

   Also measure whether model-generated rejects occur naturally. A perfectly ordered family that rejects behavior your policy never produces may have little marginal value. Keep some coverage for rare, severe errors; frequency alone should not determine the dataset.

   A context-aware classifier outperforming surface probes, correct reversal behavior, and strong coverage of current failures are encouraging. **None proves that DPO will change generation behavior or improve timing.**

   To claim incremental value for a family, you need a training comparison. Begin with:

   1. SFT.
   2. SFT plus timing preferences.
   3. SFT plus timing and other response-quality preferences.

   Then use leave-one-family-out ablations for the families whose contribution matters. Keep training exposure comparable: otherwise “adding a family” also changes the update budget. A single seed is exploratory evidence, not a stable ranking.

5. **Bad preference data has recognisable signatures.**

   | Failure signature | How to detect it |
   |---|---|
   | **Wrong ordering** | Blinded reviewers prefer the reject; evidence contradicts the chosen response |
   | **False distinction** | Reviewers repeatedly mark equivalent or both unacceptable |
   | **Context-free polish preference** | Response-only probe succeeds; style edits dominate judgments |
   | **Trivial rejects** | Malformed, incoherent, or contradictory alternatives dominate |
   | **Temporal leakage** | Chosen advice requires information absent from the prefix |
   | **Silence or warning shortcut** | One action wins disproportionately; validated reversals are missing |
   | **Tier-only supervision** | Candidates differ only in a label while spoken actions remain equivalent |
   | **Unrepresentative negatives** | Rejects barely overlap with actual policy failures |
   | **Template inflation** | Large comparison count collapses to few unique scenarios or responses |
   | **Judge instability** | Candidate swaps or harmless paraphrases frequently change the verdict |
   | **Confounded family effects** | One family also uniquely determines generator, format, length, or tone |

   For your first release, I would prioritise **400 representative human-audited comparisons, 200 targeted checks, grouped surface probes, and 100 validated context reversals**. Publish correctness, ambiguity, artifact predictability, reversal coverage, and scenario diversity separately.

   That supports the claim **“these are defensible, context-dependent preference labels.”** Whether they improve your protective policy remains an empirical training question.

