# STEP-IN — experiment tables (status 2026-11-30)

English, Qwen2.5-Omni-3B, seed 0. **Calibrated** = false-alarm threshold set on held-out benign calls
(the deployable model, Theorem 2); uncalibrated numbers in brackets. `--` = not run yet.
↑ higher is better, ↓ lower is better. Red. = redundancy rate.
Sources: `runs/stepin_v2/*/eval.json`, `eval_test_unseen.json`, `results/stepin_v2/speed.json`.

---

## Table 1 — Main results (seen test, calibrated)

| Model | B-F1↑ | A-F1↑ | BCFAR↓ | TIR↑ | PHIR↑ | NID↓ | PIR↓ | Red.↓ |
|---|---|---|---|---|---|---|---|---|
| *Zero-shot ALMs (×7) + AntiFraud-SFT* | done | | | | | | | |
| SFT | -- | -- | -- | -- | -- | -- | -- | -- |
| SFT + calibration | -- | -- | -- | -- | -- | -- | -- | -- |
| Step DPO | -- | -- | -- | -- | -- | -- | -- | -- |
| ETO | -- | -- | -- | -- | -- | -- | -- | -- |
| GRPO | -- | -- | -- | -- | -- | -- | -- | -- |
| Dr. GRPO | -- | -- | -- | -- | -- | -- | -- | -- |
| DPO → GRPO | -- | -- | -- | -- | -- | -- | -- | -- |
| Constrained GRPO (G=8) | 98.5 | **89.0** | 3.1 | **95.3** | **96.7** | **9.0** | 7.3 | 24.3 |
| **STEP-IN (TIPO)** | 98.5 | 88.7 | 3.1 | 94.3 | 95.6 | 10.6 | 7.3 | **20.2** |
| *Uncalibrated:* Constrained GRPO (G=8) | (98.9) | (88.9) | (2.1) | (96.4) | (97.5) | (7.4) | (5.5) | (27.6) |
| *Uncalibrated:* STEP-IN | (99.2) | (89.3) | (1.5) | (96.6) | (97.5) | (7.2) | (6.1) | (26.2) |

Note: calibrated on the seen test, constrained GRPO (G=8) is slightly ahead on A-F1/TIR/PHIR/NID;
TIPO wins redundancy and the Dev reward used for model selection (2.677 vs 2.623), and 5 of 8
metrics uncalibrated. TIPO's advantage should be argued with Table 3 (cost, stability,
zero-advantage). Baselines must be run on the same Stage-1/2 model for fairness.

---

## Table 2 — Generalization (unseen fraud types, calibrated)

| Model | B-F1↑ | A-F1↑ | BCFAR↓ | TIR↑ | PHIR↑ | NID↓ | PIR↓ | Red.↓ |
|---|---|---|---|---|---|---|---|---|
| Prefix pathway (Stage 1) | 97.8 | 86.2 | 4.6 | 95.0 | 96.4 | 8.1 | 12.1 | 37.0 |
| Constrained GRPO (G=8) | 98.7 | 88.3 | 2.7 | 94.0 | 95.8 | 9.8 | 7.5 | 27.0 |
| **STEP-IN** | 98.6 | 87.8 | 2.9 | 93.0 | 94.9 | 11.2 | 9.0 | **23.6** |
| *Uncalibrated:* STEP-IN | (98.7) | (89.0) | (2.7) | (95.9) | (97.1) | (7.1) | (7.5) | (29.1) |
| Per language: ko, zh, hi, hi-en | -- | -- | -- | -- | -- | -- | -- | -- |

Per-language rows need a multilingual STEP-IN (GPU training).

---

## Table 3a — TIPO vs GRPO: group-size sweep (calibrated, seen)

Early runs (Phase A) on prefix-pathway features; redo on the final streaming model.

| Optimizer | A-F1↑ | BCFAR↓ | TIR↑ | NID↓ | PIR↓ | Red.↓ |
|---|---|---|---|---|---|---|
| Constrained GRPO, G=4 | 86.5 | 8.3 | 95.7 | 8.3 | 15.9 | 25.8 |
| Constrained GRPO, G=8 | 87.3 | 7.0 | 95.7 | 8.2 | 13.2 | 26.3 |
| Constrained GRPO, G=16 | 87.2 | 6.7 | 95.8 | 8.3 | 13.8 | 26.1 |
| Constrained GRPO, G=32 | 87.3 | 6.7 | 95.0 | 9.1 | 13.2 | 25.0 |
| **TIPO (exact)** | **87.4** | 6.7 | 95.4 | 8.6 | **12.8** | 25.0 |

## Table 3b — TIPO vs GRPO: training behaviour (Figures)

| Measure | GRPO G=4 | GRPO G=8 | GRPO G=16 | GRPO G=32 | TIPO |
|---|---|---|---|---|---|
| Gradient error vs exact (Prop. 1) | -- | -- | -- | -- | 0 |
| Zero-advantage share, benign calls | -- | 2% → 21% | -- | -- | n/a (always a gradient) |
| GPU-hours to best Dev reward | -- | -- | -- | -- | -- |
| Time per step (sampling / update) | -- | -- | -- | -- | -- |
| μ effect with std normalization (Prop. 2) | -- | -- | -- | -- | -- |

---

## Table 4 — Ablations (calibrated, seen)

| Variant | A-F1↑ | BCFAR↓ | TIR↑ | NID↓ | PIR↓ | Red.↓ |
|---|---|---|---|---|---|---|
| **Full STEP-IN** | 88.7 | 3.1 | 94.3 | 10.6 | 7.3 | 20.2 |
| *Pipeline* | | | | | | |
| Prefix pathway only (no Stage 2/3) | 84.2 | 6.7 | 95.5 | 8.4 | 13.8 | 34.7 |
| w/o TIPO (Stage 1+2 only) | 86.0 | 1.2 | 93.9 | 10.5 | 5.2 | 31.5 |
| Fixed state rule instead of learned state | 53.4 | -- | 38.8 | -- | -- | -- |
| MLP decision head | 88.2 | 2.8 | 94.4 | 10.1 | 7.3 | 20.8 |
| *State & policy* (prefix features; TIPO reference there: 87.4 / 6.7 / 95.4 / 8.6 / 12.8 / 25.0) | | | | | | |
| w/o $h_t$ (auxiliary probabilities) | 87.4 | 6.7 | 95.4 | 8.6 | 12.8 | 25.0 |
| w/o κ (turns since last intervention) | 87.3 | 6.7 | 95.4 | 8.6 | 12.8 | 26.1 |
| *Reward & timing* | | | | | | |
| w/o early penalty | -- | -- | -- | -- | -- | -- |
| Hard windows | -- | -- | -- | -- | -- | -- |
| w/o delay discount (γ=0) | -- | -- | -- | -- | -- | -- |
| *False-alarm constraint* | | | | | | |
| Fixed penalty | -- | -- | -- | -- | -- | -- |
| No constraint | -- | -- | -- | -- | -- | -- |
| *Regularization* | | | | | | |
| w/o trajectory KL (β=0) | -- | -- | -- | -- | -- | -- |
| *Stage-1 preference* | | | | | | |
| w/o DPO (Stage-1 SFT only) | -- | -- | -- | -- | -- | -- |
| w/o contrast pairs | -- | -- | -- | -- | -- | -- |
| w/o trajectory pairs | -- | -- | -- | -- | -- | -- |

Note: the w/o $h_t$ and w/o κ rows match full TIPO almost exactly on prefix features, so they
would currently show these inputs barely matter; redo on the streaming model before using.

---

## Table 5 — Efficiency (same GPU, 40 test calls, decisions only)

| Pathway | Time / call | Time / turn | Speed-up | Agreement with prefix pathway |
|---|---|---|---|---|
| Prefix pathway (re-reads call every turn) | 8.98 s | 0.53 s | 1× | — |
| **Streaming pathway (STEP-IN)** | **0.32 s** | **0.019 s** (amortised) | **28×** | 0.970 (Dev) |

---

## Table 6 — Calibration (Theorem 2)

| ε (target) | 0.01 | 0.03 | **0.05** | 0.08 | 0.10 |
|---|---|---|---|---|---|
| Benign false-alarm rate, seen (BCFAR) | -- | -- | **3.1** | -- | -- |
| Benign false-alarm rate, unseen | -- | -- | **2.9** | -- | -- |
| TIR | -- | -- | 94.3 | -- | -- |

At ε = 0.05 both are within the 5% bound. Remaining columns: ε sweep (CPU).

---

## Table 7 — Message quality (GPT-4o judge 1–5; humans re-score a subset)

| System | Safety | Actionability | Grounding | Risk fit | Clarity | Human agreement |
|---|---|---|---|---|---|---|
| Zero-shot backbone | -- | -- | -- | -- | -- | -- |
| SFT + Dr. GRPO | -- | -- | -- | -- | -- | -- |
| **STEP-IN** | -- | -- | -- | -- | -- | -- |

---

## Table 8 — Robustness (95% bootstrap CI, seen, calibrated)

| Model | A-F1 | TIR | BCFAR |
|---|---|---|---|
| STEP-IN | 88.7 [87.1, 90.2] | 94.3 [--] | 3.1 [--] |
| Constrained GRPO (G=8) | 89.0 [--] | 95.3 [--] | 3.1 [--] |
| Seeds 1–2 | -- | -- | -- |

CIs are already stored in each `eval.json` (fill without new runs).

---

## Table 9 — Lattice exactness (appendix, Theorem 1)

| Quantity | Lattice (exact) | Monte Carlo (10⁴ samples) | Difference |
|---|---|---|---|
| $J$ | -- | -- | -- |
| $P_{\mathrm{alarm}}$ | -- | -- | -- |
| $\mathrm{KL}_{\mathrm{traj}}$ | -- | -- | -- |

---

## Still to run

- **CPU (saved features):** Table 3 streaming G-sweep and training curves, Table 4 rows, Table 6 ε sweep, Table 8 CIs, Table 9.
- **GPU 0–1:** Table 1 trained baselines, multilingual STEP-IN (Table 2), extra seeds (Table 8), Table 4 Stage-1 rows (need Stage-1 retraining).
