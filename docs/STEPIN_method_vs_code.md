# STEP-IN: paper method section vs. the implemented model (no streaming alignment)

Checked on 2026-12-02 against the code and run artefacts. The streaming (distilled one-pass)
encoder is REMOVED, so the model is: prefix-encoding Stage-1 model -> Stage-2 TIPO head on
prefix features (`runs/stepin_v2/feat`).

## 1. What the model actually is

| Part | Implementation | Source |
|---|---|---|
| Backbone | Qwen2.5-Omni-3B | `checkpoints/etpa_final_v1/manifest.json` |
| Input at turn t | the audio PREFIX 0..end of turn t as ONE clip + text prompt "What do you do after the last turn?" | `stepin_v2/extract_etpa.py`, `scripts/etpa_final.py` |
| z_t | last hidden state at the last prompt token | `extract_etpa.py` (`hidden_states[-1][:, -1, :]`) |
| Passes per call | T forward passes (prefix re-encoded every turn, O(T^2) audio tokens) | same |
| Stage 1a SFT | LoRA on LLM (q,k,v,o,...) + 4-way action head + aux heads z_fraud, z_evid, z_harm; CE on labels. Audio-tower base weights frozen, but its LoRA adapters WERE trained (run predates `--freeze-audio-lora`) | `scripts/etpa_sft.py`, `checkpoints/etpa_stage1_v1/manifest.json` |
| Stage 1b DPO | trajectory / event / contrast pairs over (action, utterance); reference = Stage-1 SFT (cached log-probs); utterance log-probs length-normalised; checkpoint step 50 | `scripts/etpa_dpo.py`, manifest provenance |
| Message generator in the final bundle | separate advice adapter: SFT on reference messages, on the merged Stage-1 base | manifest: `advice_adapter = runs/etpa_advice_v1 (stage 1b advice SFT)` |
| Intervention state in Stage 1 | NONE (action head = classifier on z_t only) | `etpa_sft.py` |
| Stage 2 | head pi(a given z_t, s, kappa) = softmax(W z_t + U[h_t; e_s; e_kappa] + b); W,b = DPO action head, U = 0; encoder frozen, z_t cached; TIPO lattice; 12 epochs, batch 32, lr 3e-4, beta 0.1, delta 0.04, eta 0.05; CPU | `stepin_v2/train_head.py`, `runs/stepin_v2/b0_tipo` |
| Lagrange multiplier | mu stayed 0.0 in every epoch (benign P_alarm ~1.1%, below delta = 4%) | `runs/stepin_v2/b0_tipo/log.jsonl` |
| Reward | earliest-deadline matching; omega = exp(-gamma (t-l)/(v-l+1)); c_u 0.5, c_miss 1.0, c_type 1.0, gamma 1 | `stepin_v2/lattice2.py` |
| Max open events S | 8 (train), 6 (devsel), 7 (test), 7 (test_unseen) | computed with `slot_events` |
| Inference rule | intervene iff log-odds(1 - pi(NONE)) > tau_s (same as 1 - pi(NONE) > threshold) | `train_head.py deploy()` |
| Calibration | tau_s0 conformal on 100 English benign calibration calls, eps 5%, k = ceil((n+1)(1-eps)) = 96; tau_s0 may be raised on Dev-select (`--tune-s0`); tau_C,W,R tuned on Dev-select | `stepin/common.py load_split`, `train_head.py` |
| Languages | English only (Stage-1 bundle trained on English; Stage 2 data = `release/SAFECALLALIGN/en`) | `extract_etpa.py` docstring, `common.py` |

## 2. Claim-by-claim check of the pasted section

| # | Paper claim | Status | Fact |
|---|---|---|---|
| 1 | Each audio turn encoded by a frozen audio encoder | WRONG (2 ways) | the whole prefix is one clip, not per-turn; audio-tower LoRA was trained in Stage 1 |
| 2 | Decision token after each turn, one forward pass per call | WRONG | prompt-last-token per prefix, T passes |
| 3 | Masked attention, positions ignore decision tokens | WRONG | not implemented (no decision tokens) |
| 4 | z_t = f(X_<=t), identical to encoding the prefix | CORRECT | it IS prefix encoding |
| 5 | At deployment each new turn encoded once, cached | WRONG | prefix re-encoded every turn: 0.53 s/turn, 8.98 s/call (40 calls, `results/stepin_v2/speed.json`) |
| 6 | Training and deployment compute the same representations | CORRECT | both prefix |
| 7 | sigma = (s, kappa), 4 x 4 = 16, transition g, sigma_0 = (s0, 3+) | CORRECT | |
| 8 | Policy equation with h_t aux probabilities | CORRECT | |
| 9 | Stage 1 trains the head with teacher-forced states | WRONG | no state in Stage 1 |
| 10 | Stage 2 initialises from pi_ref | CORRECT | W, b copied, U = 0 |
| 11 | Messages not fed back into decisions | CORRECT | |
| 12 | Reward definition, c_miss > c_u, mask m only for reward | CORRECT | |
| 13 | Lattice, exact J, exact P_alarm, S <= 8, O(T 16 2^S 4) | CORRECT | |
| 14 | Lagrangian + dual ascent on mu | IMPLEMENTED, NEVER ACTIVE | mu = 0 throughout |
| 15 | "receives a gradient from every benign call" | WRONG in practice | mu = 0 -> benign calls only touch the KL term |
| 16 | "no group normalisation that can cancel mu" | CONTRADICTED | in the fair runs GRPO (std-normalised) had the LOWEST BCFAR |
| 17 | Stage 1 = SFT of LoRA, heads AND response module, then DPO | ORDER WRONG | actions: SFT -> DPO; messages: separate advice SFT adapter after DPO |
| 18 | DPO on messages (length-normalised) | PARTLY | DPO used utterance log-probs, but the bundle's message generator is the SFT advice adapter |
| 19 | Trajectory pairs "each sequence uses its own teacher-forced states, a defect affects later decisions" | WRONG | no states in DPO; each turn is scored on its own prefix |
| 20 | Event pairs, contrast pairs | CORRECT | |
| 21 | Stage 2: frozen encoder, cached z_t, head + state embeddings, balanced batches, no rollouts | CORRECT | |
| 22 | Neither stage needs a reward model or rollouts | CORRECT | |
| 23 | Inference rule, conformal k, delta < eps, tau_s0 may be raised | CORRECT | |
| 24 | 500 calibration calls / five-language main table | WRONG for STEP-IN | STEP-IN is English, n = 100 (500 = 100 x 5 languages applies only to the multilingual Stage-1 models) |

## 3. The important differences (in order of severity)

1. **Encoding.** The paragraph "Causal Turn Encoding" describes the removed streaming design.
   The real model re-encodes the audio prefix at each turn. This also changes any speed /
   live-call claim: 0.53 s per turn, 8.98 s per call, cost grows with T^2.
2. **No intervention state in Stage 1.** The state is added only in Stage 2 (U = 0 init),
   so pi_ref is state-independent and trajectory DPO pairs have no state.
3. **The false-alarm budget never became active.** mu = 0, so the constraint did nothing;
   false alarms are controlled by the reward and by calibration. Claims 15 and 16 must go.
4. **English only.** STEP-IN (Stage 2 + TIPO) exists only for English, calibrated on 100 calls.
5. **Message module.** Messages come from a separately SFT-trained advice adapter.
6. **Audio encoder not fully frozen** (its LoRA adapters were trained).

## 4. Results that match THIS model (prefix features, seed 0, English, calibrated at eps 5%)

`runs/stepin_v2/b0_tipo`:

| Split | B-F1 | A-F1 | BCFAR | TIR | PHIR | NID | PIR | Red. |
|---|---|---|---|---|---|---|---|---|
| seen test | 98.4 | 88.4 | 3.4 | 95.1 | 96.4 | 9.6 | 7.3 | 24.7 |
| unseen test | - | 87.9 | 1.9 | 93.5 | - | 10.2 | 6.8 | 27.2 |

The 3-seed TIPO-vs-GRPO fair comparison (`runs/stepin_v2_fair`) used the STREAMING features
(`feat_stream`). With streaming removed it does not describe this model; it would have to be
rerun on `--feat runs/stepin_v2/feat` (CPU only, ~1.5 h).
