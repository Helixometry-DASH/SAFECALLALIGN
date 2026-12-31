# SAFECALLALIGN

A multilingual, intervention-timed fraud-speech dataset and protective-alignment
benchmark for Audio-LMs. Calls are generated natively per language, labeled on six
axes, and paired as **near-domain divergence-point siblings** (a fraud call and a
lawful call sharing an identical prefix, splitting at the malicious turn) so the data
supports not just fraud *detection* but *when and how to intervene*.

## Status
- **Stage 0 — Taxonomy: finalized.** 39 fraud types (+2 subtypes), 4 super-categories,
  6 labeling axes, grounded in 8 national authorities + global sources. See
  [`docs/taxonomy.md`](docs/taxonomy.md).
- Stages 1–8 (profiling → two-agent generation → divergence siblings → QC →
  labeling/timing → prosody TTS → freeze → alignment layer): pending.

## Languages (10)
English, Chinese, Korean, Hindi, Indonesian, Spanish, Vietnamese, Portuguese-BR,
+ code-switch Hinglish (hi-en) and Konglish (ko-en).

## Layout
```
configs/     languages, taxonomy, entities, profile schema, generation seeds
docs/        taxonomy, schema, metrics definitions, plans, annotation review
scripts/     dataset pipeline: generation, annotation, QC/repair, TTS + voice fixes,
             release build/verification, HF upload, metrics (metrics_v2.py), the previous
             end-to-end model (etpa_final.py), message judging
v60/         taxonomy of the released dataset version
webapp/      review pages, live demos (live_demo.py, live_call.py, stepin_live5.py), method figure
stepin/      STEP-IN v1 (first prototype, English)
stepin_v2/   STEP-IN v2: streaming encoder + exact intervention lattice (lattice2.py), TIPO head
stepin_v3/   paper metrics (metrics_tip.py), per-event lattice, English family-holdout split
stepin_v4/   STEP-IN v4, English: perception training, feature extraction, policy + baselines
stepin_v5/   STEP-IN, final 5-language system (used for the paper) - see stepin_v5/README.md
```
Experiment outputs, checkpoints, data and audio are not in git (see `.gitignore`).

## Setup

Tested on Linux with NVIDIA GPUs (48 GB cards), CUDA 13 driver, Python 3.12.

**1. Code**
```bash
git clone git@github.com:Helixometry-DASH/SAFECALLALIGN.git
cd SAFECALLALIGN
git checkout safecallalign
```

**2. Python environment** (conda prefix inside the repo; `envs/` is git-ignored)
```bash
conda create -p envs/fraudgen python=3.12 -y
envs/fraudgen/bin/pip install -r requirements.txt
envs/fraudgen/bin/pip install peft==0.21.2 huggingface_hub==1.33.0 soundfile==0.14.0 \
    edge-tts==7.3.1 matplotlib numpy
```
If conda fails on a ToS or cache error, use
`CONDA_NO_PLUGINS=true conda create --solver=classic --override-channels -c conda-forge -p envs/fraudgen python=3.12 -y`.

**3. Environment variables.** Every run script sources this file, and you should too:
```bash
source env.sh
```
It sets `SCA_ROOT` and `SCA_ENV`, keeps every cache under `$HOME` (`HF_HOME=$HOME/hf_cache`, `TMPDIR=$HOME/tmp`), and points `CUDA_HOME` at the CUDA 13 wheel that vLLM installs. Without `CUDA_HOME`, vLLM fails with "Engine core initialization failed".

**4. Data.** The release lives on Hugging Face (gated: request access, then log in):
```bash
huggingface-cli login
huggingface-cli download ggirishg/SafeCallAlign --repo-type dataset --local-dir release/SAFECALLALIGN
```
The data is in five languages (`en`, `ko`, `zh`, `hi`, `hi-en`), each split into `train` / `val` / `test` / `test_unseen`. `test_unseen` holds 5 whole fraud families that never appear in training. Details are in `release/SAFECALLALIGN/DATASHEET.md`.

**5. Models.** The backbone, `Qwen/Qwen2.5-Omni-3B`, downloads into `HF_HOME` on first use. Generation and the judge use `Qwen/Qwen3-32B-AWQ` (`FRAUD_LLM` in `env.sh`). Trained checkpoints (`checkpoints/`) and run outputs (`runs/`, `results/`) are not in git; copy them over separately if you need them.

**6. Main entry points**
| Step | Command |
|---|---|
| Stage 1 (SFT, then DPO, then advice SFT) + eval | `scripts/train_lang_v2.sh <name> <langs> <gpus> [port] [seed]`, e.g. `scripts/train_lang_v2.sh all4 en,ko,zh,hi 0,1,2,3 29531 0` |
| Evaluate the final bundle | `GPUS="0 1 2 3" scripts/run_final.sh` |
| STEP-IN Stage 2: extract features (GPU) | `CUDA_VISIBLE_DEVICES=0 python stepin_v2/extract_etpa.py --splits train,devsel,calib,test` |
| STEP-IN Stage 2: train TIPO head (CPU) | `python stepin_v2/train_head.py --method tipo --tune-s0 --epochs 12 --out runs/stepin_v2/b0_tipo` |
| Single-stop baseline (SCoRL) | `python stepin_v2/scorl.py --seed 0 --out runs/stepin_v2/scorl_s0` |
| Re-score with the v2 metrics | `python scripts/rescore_v2.py` (metric definitions in `docs/METRICS.md`) |
| Live demo | `DEMO_GPU=0 scripts/run_final.sh demo` |

| Directory | Contents |
|---|---|
| `scripts/` | data generation, QC, annotation, Stage-1 training, evaluation, release |
| `stepin/`, `stepin_v2/` | STEP-IN Stage 2 |
| `webapp/` | demo and review apps |
| `docs/` | specs |

## Disclaimer on named entities
For realism, dialogues reference **real organisation names** (banks, agencies, couriers, apps,
platforms) and native currency, because scammers impersonate real institutions. **These names
appear only as the entities that fraudsters *impersonate*; no wrongdoing, affiliation, or
endorsement by any named organisation is implied.**

### Numbers in the dialogues are not placeholders

**Do not dial any number in this dataset.** Every number is written out in full, because these
transcripts are rendered to speech and a spoken `[PHONE NUMBER]` teaches nothing. They are
produced by the generating model, and a gate rejects obviously-invented runs such as sequential
digits — so the numbers are deliberately *plausible*, and some may coincide with a real
telephone line, including a real organisation's support number. None has been checked against
any register, in either direction.

Account and card numbers, references, case and order numbers, OTPs and PINs are likewise
model-written, and are not drawn from or validated against any real record. URLs spoken by the
fraudulent sibling are invented lookalike domains; those spoken by the lawful sibling are the
organisations' real public domains. See `configs/entities.yaml`.

Earlier versions of this file and of `configs/entities.yaml` claimed that no real working phone
numbers or account numbers were included and that all were placeholders. That was not accurate
and has been corrected here.

## Relation to prior work
Builds on the TeleAntiFraud taxonomy but extends it from Chinese detection to a
multilingual, mechanism-annotated, intervention-timed setting (~5–6× the fraud-type
coverage, 8 base languages + 2 code-switch).
