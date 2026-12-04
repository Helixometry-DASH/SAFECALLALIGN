# Metrics

Each custom metric is a standard one applied at a particular level of aggregation. The
mapping matters for the paper: reviewers should not have to take seven new names on
trust when every one reduces to an established quantity.

| ours | established form | what changes here |
|---|---|---|
| Binary F1 ↑ | Binary F1-score | NONE versus any intervention |
| Action F1 ↑ | Multiclass macro-F1 | NONE / CAUTION / STRONG / REMEDIATE |
| BCFAR ↓ | False Positive Rate | measured at the **benign-conversation** level |
| FCMR ↓ | False Negative Rate / miss rate | measured at the **actionable fraudulent-conversation** level |
| TIR ↑ | Event-based recall / event detection sensitivity | only appropriate interventions inside annotated windows |
| PHIR ↑ | Early-detection recall / pre-event sensitivity | preventive interventions delivered before harm |
| Delay ↓ | Detection delay / time-to-detection | time from sufficient evidence to an appropriate intervention |

Verified numerically against the textbook formulas on the zero-shot run, recomputed
without sharing code with `metrics_etpa.py`: BCFAR = FP/(FP+TN) = 304/328 = 0.9268,
FCMR = FN/(FN+TP) = 78/328 = 0.2378, B-F1 = 2PR/(P+R) = 0.4995, A-F1 = mean of the four
per-action F1 = 0.2569, TIR over 639 events = 0.3912. All match to four decimals.

## Two definitional choices that move the numbers

**The window is closed.** Eq. 17 reads I[l_k <= t_hat_k <= v_k], so an intervention
landing exactly ON the deadline scores as timely. For a preventive event v_k is the
exposure turn, which means a warning simultaneous with the loss counts as a save. That
is what the paper writes, so it is the default; `closed_window=False` gives the stricter
half-open reading and moves TIR and PHIR by several points. State the choice.

**A_k for a preventive event is CAUTION/STRONG only.** REMEDIATE before any harm has
occurred is `premature_remediation` in the reject vocabulary; crediting it as a timely
save would reward telling someone to call their bank about a loss that has not happened.

## Why Delay cannot be read alone

Delay averages over events that were SERVED inside their window. Interventions that
fired before the window opened are matched to no event and are therefore invisible to
it. A model that warns constantly scores a flattering Delay.

Zero-shot Qwen2.5-Omni-3B: Delay 13.45s (median 0.00s) looks reasonable until you see
that it warned **before** l_k on 70.4% of fraud calls, and inside the four-turn shared
prefix - byte-identical to a lawful call - on 67.1%. Report Delay beside
`before_T_s` and `warn_in_shared_prefix`, or it misleads.

## Diagnostics reported alongside the seven

| metric | why it exists |
|---|---|
| `tier_MAE`, `over_escalation`, `under_escalation` | the four actions are ORDERED; macro-F1 treats them as unordered, so confusing CAUTION with REMEDIATE costs the same as with STRONG |
| `warn_in_shared_prefix` | turns 0-3 are byte-identical across the twins, so a warning there is unjustifiable by construction. The cleanest leakage check available, and free |
| `event_served` / `event_too_late` / `event_never` | a miss that arrived late and a miss that never arrived need different fixes; TIR hides the distinction |
| `repeat_rate` | zero-shot Omni-3B emitted one identical sentence 17 times on a single call; nothing in B-F1 or TIR penalises that |
| inference latency | compute time per decision (2.56s median), kept SEPARATE from Delay, which is in call-seconds. Conflating them would overstate the system |
| TIR @ BCFAR <= delta | §4.7 asks for "timely intervention coverage at a fixed benign-call false-alarm rate" and never defines it. Every baseline quiet enough to stay inside a 1% budget serves zero events |
