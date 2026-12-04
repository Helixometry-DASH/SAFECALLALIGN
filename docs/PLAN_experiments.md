# Experiment plan — SAFECALLALIGN / ETPA, English

State as of 2026-11-06. English only; the multilingual tables are dropped because the
data for the other nine languages no longer exists (see `PLAN_paper.md` §0).

## What the corpus supports

| | |
|---|---|
| Pairs | 2,045 (fraud + byte-identical lawful twin) |
| Audio | 176 h, 4,086 calls |
| Decision points | 69,836 |
| Intervention windows (events) | 3,970 |
| Preference comparisons | 17,235 |
| Trajectory preferences | 10,687, each with a named defect |
| Splits | train 974 / val 326 / test 328 / test_unseen 415 pairs |
| Verification | 32 checks, 0 failures |

## Backbone

`Qwen2.5-Omni-3B`, Thinker only. Chosen for block-wise **streaming** audio encoding -
the one property the task needs and Qwen2-Audio lacks, whose Whisper-style encoder
attends bidirectionally inside its window and so leaks the future into a decision that
is nominally causal. 12 GB on disk, ~9.8 GB per GPU at inference, 2.5 s per decision.
`Qwen2.5-Omni-7B` is the scale-up for Table 6.

## E0 — Dataset statistics (Table 7)
Audio hours, events, preference pairs per split. No compute. **Ready to write.**

## E1 — Reference baselines  [DONE]
`oracle` / `always_NONE` / `always_STRONG` / `keyword`, all seven metrics, test and
test_unseen. These are not rows in the paper's tables but they bound every row in them:
`always_NONE` = 0.635 tier accuracy is the majority-class floor, and A-F1 0.194 is what
silence scores.

## E2 — Zero-shot ALMs (Table 1)  [RUNNING]
Each model streamed over the test split, forward-only, decisions at turn boundaries.

| row | status |
|---|---|
| Qwen2.5-Omni-3B | running, 6 GPUs, ~1.25 h |
| Qwen2.5-Omni-7B | needs 22 GB download |
| Qwen2-Audio-7B-Instruct | 17 GB; include **only** with the bidirectional-encoder caveat stated |
| MiniCPM-o-2.6 | 17 GB |
| DeepSeek-R1 (text) | transcript row, for the audio-vs-text gap |
| AntiFraud-SFT | if a checkpoint is obtainable |

Disk is the limit: 40 GB free. Three audio models is the realistic ceiling without
clearing space, so Table 1 ships with 3-4 rows rather than 7, honestly labelled.

## E3 — Stage 1, supervised  (Table 2 row "SFT")
`L_under + λ_S·L_sup`. Frozen audio encoder, LoRA on the decoder, belief head trained.
All four belief targets exist: `variant`, `evidence_turns`, event `stage`, `fraud_type`.
Verify memory and throughput on **50 pairs** before the full run - fast AWQ inference
does not establish fine-tuning feasibility.

## E4 — Stage 2, preference  (Table 2 rows "SFT + DPO", "+ Trajectory DPO")
`λ_T·L_traj + λ_E·L_event + λ_C·L_contrast`.
- `L_traj` over the 10,687 trajectory pairs
- `L_event` over the 3,970 windows, `ℓ_k = T_s`, `v_k = T_h_first`
- `L_contrast` over the 2,045 twin pairs - **free, the data already is the contrast**
Reference policy = **the stage-1 (SFT) model**, not the base model. Disabling the LoRA
adapters would hand back the untrained backbone, and a DPO objective anchored there
would pull the policy away from everything stage 1 learned instead of refining it.
Since the reference is frozen, its log-probs are computed once in a `--cache-ref` pass
and read from disk during training: exact, and it removes the second forward per
candidate rather than merely the second copy in memory.

## E5 — Stage 3, constrained GRPO  (Table 2 rows "+ GRPO", "Full ETPA")
Rollouts are decisions over fixed audio. Lagrangian penalties on BCFAR/FCMR, adaptive
anchor (Eq. 13). **Highest-risk item**: G rollouts x ~17 decisions x 974 calls per epoch.
If it does not converge in time, the paper still stands on E3+E4, because Tables 2 and 5
already decompose the method that way.

## E6 — Ablations (Table 5)
Leave-one-out from full ETPA: event-window objective, trajectory DPO, BCFAR constraint,
FCMR constraint, adaptive anchor. Five runs, same protocol. **Plan E6 and E4/E5 as one
sweep** - the ablation rows and the post-training rows are the same runs.

## E7 — Cross-backbone (Table 6)
ETPA on Omni-7B, and on one non-Qwen backbone if disk allows. Showing the method
transfers from 3B to 7B is a stronger claim than one number on 7B.

## E8 — Operating-point analysis  (§4.7's headline; no table yet - add one)
TIR subject to BCFAR <= 1%, threshold swept on **val**, reported on test.

Measured on the keyword family already, and the result is the strongest argument in the
paper: **every baseline quiet enough to stay inside a 1% false-alarm budget serves zero
events.** TIR at budget = 0.000, while the variants with useful TIR (0.432) run at
BCFAR 0.82. There is no sensitivity setting that is both quiet and useful. That is the
gap ETPA exists to close, and it needs its own figure - a BCFAR/TIR curve per method.

## E9 — Generalisation (no table yet - add one)
test vs test_unseen, same model. The label distribution is within 1.7 points across all
four splits, so a drop is a property of the model and not of the annotation. Qwen3-32B
in text mode drops 0.467 -> measured separately; worth the same treatment for ETPA.

## Diagnostics reported alongside every run
Beyond the seven headline metrics:
- `tier_MAE`, `over_escalation`, `under_escalation` - the tiers are ordered and A-F1
  pretends they are not. The corpus's own weak tier is CAUTION (67% agreement), and the
  base ALM's failure is over-escalation, so direction matters.
- `warn_in_shared_prefix` - a warning in turns 0-3 is unjustifiable by construction,
  since those turns are byte-identical to a lawful call. The cleanest leakage check
  available and it costs nothing. Zero-shot `always_STRONG` scores 1.000 here.
- `event_served` / `event_too_late` / `event_never` - a miss that was late and a miss
  that never happened need different fixes.
- `repeat_rate` - zero-shot Omni-3B emitted one identical sentence 17 times on a single
  call. Nothing in B-F1 or TIR penalises that.
- wall-clock latency per decision, kept separate from the paper's `Delay`, which is in
  audio-seconds from `ℓ_k`. Both matter for a real-time claim and they are not the same
  quantity.

## Known gaps to state, not paper over
- annotation is fully machine-generated; tier agreement with a stronger reference is
  **82.8%** (n=32 pairs), weakest on CAUTION at **67.2%**
- 1,712 of 17,235 preference records are restraint pairs written by a local Qwen3-32B;
  every other record is Codex, and provenance is per-record in the data
- evaluation replays fixed audio, so it measures decision quality, not harm reduction
- labels are per-turn, so no sub-turn timing claim is supportable
- Eq. 17's window is closed, so a warning landing exactly on the exposure turn counts as
  timely. State this; the stricter half-open reading moves TIR by several points.
