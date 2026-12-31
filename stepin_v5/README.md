# STEP-IN (final, 5 languages: en, ko, zh, hi, hi-en)

Perception ("ears": Qwen2.5-Omni-3B + LoRA + heads) -> cached per-turn features -> intervention policy
("brain": state-aware linear head over NONE / CAUTION / STRONG / REMEDIATE) -> calibrated thresholds.
All scripts read the dataset with `common4.load_split` and score with `scripts/metrics_v2.py` + `stepin_v3/metrics_tip.py`.
CPU jobs: `OMP_NUM_THREADS=2`, niced. Selection is always on Dev (`devsel`); test sets are only scored.

## Pipeline
| Step | Script | What it does |
|---|---|---|
| 1. Perception | `train_perc.py` | trains the ears (heads F, E, H, K, S, R, A); `--drop-k` removes the fraud-type head, `--hold-types` holds out types |
| 2. Features | `extract4.py` | caches the decision-token state z_t and head outputs for every turn (sharded, resumable) |
| 3. Policy | `policy4.py` | BC / SFT / TIPO / sampled TIPO / GRPO / C-GRPO / Dr. GRPO / trajectory DPO / step DPO, Dev selection, conformal calibration (`--eps`, `--calib-ceiling`, `--calib-heldfam`), `--retune`, `--curve` |
| 3'. End-to-end | `tipo_e2e.py` | TIPO-E2E: trains ears + policy head together with the exact TIPO objective (final model) |
| Lattice | `lattice4.py` | exact intervention lattice used by TIPO |
| Responses | `train_resp.py` | warning-message model |
| Drivers | `run_all5.sh`, `run_policy5.py`, `run_ablation5.py`, `run_abl5.sh` | full runs and ablations |

## Baselines and analysis
- `text_fraud_clf.py` - transcript-only n-gram fraud classifier (streaming baseline)
- `zs_antifraud_native.py`, `score_antifraud_native.py` - TeleAntiFraud AntiFraud-SFT with its native prompt
- `pseudo_unseen_families.py` - pseudo-unseen held-out families from training types (text similarity)
- `collect_results5.py`, `summ5.py`, `error_analysis5.py`, `window_analysis5.py`, `first_event5.py`, `latency_*5.py`, `stream_*5.py`
- `plot_*.py` - paper figures (`plot_fig_tipo_b.py --final`: training curves of the final model)
