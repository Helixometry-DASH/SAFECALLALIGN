# SAFECALLALIGN — Setup

How to stand up the generation pipeline and continue the work.

Two environments are documented:
- **§A — this machine** (local multi-GPU box). Verified working 2026-10-21.
- **§B — a Slurm cluster** (how the work ran originally, kept for portability).

---

# §A. This machine (local, 8× GPU, no scheduler)

Verified host: 8× NVIDIA RTX PRO 5000 Blackwell (48 GB each, **sm_120**),
driver 595.91.07 / CUDA 13.2, 48 cores, 251 GB RAM.

## A0. Read this first — three traps on this host

Each one silently breaks the pipeline. All three are handled by `env.sh`.

1. **`XDG_CACHE_HOME` points at an unreliable NAS.** The host exports
   `XDG_CACHE_HOME=/media/NAS/cacheDir/girish`, and that mount returns
   `Input/output error`. HuggingFace derives `HF_HOME` from `XDG_CACHE_HOME`, so an
   unguarded download aims **tens of GB at a dead mount**; conda's Terms-of-Service
   plugin also crashes trying to stat a cache file there.
2. **`CUDA_HOME` is unset and vLLM needs it.** vLLM ships CUDA 13.4 as a pip wheel but
   exports no location. Without `CUDA_HOME`, vLLM's bundled `deep_gemm` fails
   `assert cuda_home is not None`, and FlashInfer cannot JIT its sampling kernels —
   the engine then dies at warm-up with `Engine core initialization failed`.
   *(This is the "benign deep_gemm CUDA-home warning" seen on the old cluster. It was
   never benign — it was an unset variable.)*
3. **conda needs non-default flags here.** `CONDA_NO_PLUGINS=true` is needed to dodge the
   NAS-reading ToS plugin, but it also disables the libmamba solver — so pass
   `--solver=classic`. Use `-c conda-forge --override-channels` to avoid the Anaconda
   `defaults` channel and its ToS entirely.

## A1. Clone

```bash
git clone git@github.com:Helixometry-DASH/SAFECALLALIGN.git
cd SAFECALLALIGN
```

## A2. Create the env

conda lives at `/home/girish/miniconda3` (conda 26.9.3). The env is created **inside the
repo** at `envs/fraudgen` and is git-ignored.

```bash
/home/girish/miniconda3/bin/conda create -y \
  --solver=classic --override-channels -c conda-forge \
  --prefix "$PWD/envs/fraudgen" python=3.12 pip
```

## A3. Source the environment (mandatory, every shell)

```bash
source /home/girish/Girish/SAFECALLALIGN/env.sh
```

`env.sh` is **not optional** — it fixes all three traps in §A0. It sets:

| Variable | Purpose |
|---|---|
| `XDG_CACHE_HOME`, `TMPDIR`, `PIP_CACHE_DIR` | force every cache inside `/home/girish` (never the NAS) |
| `HF_HOME=/home/girish/hf_cache` | where the 39 GiB model lives |
| `CUDA_HOME`, `CUDA_PATH`, `PATH` | point at `envs/fraudgen/lib/python*/site-packages/nvidia/cu13` (nvcc 13.4) |
| `VLLM_USE_FLASHINFER_SAMPLER=0` | skip FlashInfer's JIT-at-startup sampler |
| `CONDA_NO_PLUGINS`, `CONDA_PKGS_DIRS` | keep conda off the NAS |
| `SCA_ROOT`, `SCA_ENV`, `PATH` | the repo and the env prefix |
| `FRAUD_LLM` | `Qwen/Qwen2.5-72B-Instruct-AWQ` |
| `PYTORCH_CUDA_ALLOC_CONF`, `TOKENIZERS_PARALLELISM` | GPU hygiene |

It is deliberately **not** added to `~/.bashrc`, so a fresh shell has the broken NAS
cache path and no `CUDA_HOME`. Always source it before GPU work.

## A4. Install the stack

```bash
source env.sh
"$SCA_ENV/bin/python" -m pip install -r requirements.txt
"$SCA_ENV/bin/python" -m pip check          # expect: No broken requirements found.
```

Verified versions: `vllm 0.28.0`, `torch 2.13.0+cu130`, `transformers 5.16.1`,
`accelerate 1.14.0`, `setuptools 80.10.2`, Python 3.12.15.

**On the setuptools range** (`>=77.0.3,<81.0.0` in `requirements.txt`): do not pin it to a
single old version. Too *new* (83.x) breaks `torch.utils.cpp_extension` so
`from vllm import LLM` fails with `cannot import name 'LLM'`; too *old* breaks the other
way, because torch 2.13.0 and vllm 0.28.0 both require `>=77.0.3`. The former
`==75.8.0` pin was an unsatisfiable constraint on this stack.

## A5. Download the model

`Qwen/Qwen2.5-72B-Instruct-AWQ` is **public and ungated** (no HF token needed):
21 files, 11 safetensors shards, **41.6 GB** (39 GiB on disk).

```bash
source env.sh
"$SCA_ENV/bin/python" - <<'PY'
import os
from huggingface_hub import snapshot_download
print(snapshot_download(os.environ["FRAUD_LLM"], max_workers=8))
PY
```

Takes ~6 min on a fast link. Resumable — just re-run. Note `hf_transfer` is deprecated in
`huggingface_hub` 2.x; Xet transfer is used instead (set `HF_XET_HIGH_PERFORMANCE=1` if
you want to push it).

Verify the download before trusting it:

```bash
SNAP=$(find "$HF_HOME" -type d -path '*Qwen2.5-72B-Instruct-AWQ*/snapshots/*' | head -1)
find "$HF_HOME" -name '*.incomplete' | wc -l     # must be 0
ls "$SNAP"/*.safetensors | wc -l                 # must be 11
du -shL "$SNAP"                                  # ~39G (follow symlinks: the cache uses blobs/)
```

`ls -l` shows 52/76-byte files — those are the HF cache's symlinks into `blobs/`, not the
real weights. Always follow links (`-L`) when checking size.

## A6. Verify the GPUs before loading 39 GB

```bash
source env.sh
"$SCA_ENV/bin/python" -c "
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.device_count())
print(torch.cuda.get_arch_list())
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print((torch.randn(1024,1024,device='cuda',dtype=torch.float16) @
       torch.randn(1024,1024,device='cuda',dtype=torch.float16)).mean().item())
"
```

Expect `sm_120` present in the arch list and a real matmul result. The stock
`torch 2.13.0+cu130` wheel ships
`['sm_75','sm_80','sm_86','sm_90','sm_100','sm_120']`, so Blackwell needs no custom build.

## A7. Measured load behaviour

With `LLM(model=FRAUD_LLM, max_model_len=4096, gpu_memory_utilization=0.92, quantization="awq")`
on a **single** card:

- loads in **~140 s**, picks the `FLASH_ATTN` backend
- leaves only **~4.8 GB free of 50.8 GB** — the 39 GB of weights consume most of the card,
  so **KV-cache headroom is thin**

For throughput on batched stages, prefer **one worker per GPU across languages**
(`CUDA_VISIBLE_DEVICES=<n>` per process) over one card at a time; with 8 cards and 10
languages that is roughly an 8× wall-clock win. `tensor_parallel_size=2` is the
alternative if you need more KV cache per request.

## A8. Run the stages

```bash
source env.sh
PY="$SCA_ENV/bin/python"

# Stage 1 — profiles (resume-safe; re-run to top up to --target)
$PY scripts/run_profile_generation.py --langs en hi zh ko hi-en id es vi pt ko-en --target 2000

# Stage 1 QC — near-dup (no GPU) + 72B quality judge; --apply removes flagged
$PY scripts/qc_profiles.py --langs en            # report only, no GPU
$PY scripts/qc_profiles.py --langs en hi ... --judge --apply --target 2000

# Stage 2 — two-agent dialogues (fraud + benign divergence siblings)
$PY scripts/run_dialogue_generation.py --langs en --limit 10 --smoke   # validate first
$PY scripts/run_dialogue_generation.py --langs en hi zh ko hi-en id es vi pt ko-en
```

Example of pinning one language to one GPU:

```bash
for i in 0 1 2 3; do
  L=(en hi zh ko); CUDA_VISIBLE_DEVICES=$i nohup $PY scripts/run_profile_generation.py \
    --langs ${L[$i]} --target 2000 > /home/girish/tmp/prof_${L[$i]}.log 2>&1 &
done
```

## A9. Continue straight from Stage 2 (no profile regeneration)

The **profiles are committed** (`out/profiles/*.jsonl`, 19,027 QC-clean, 10 languages), so
after cloning you can skip Stages 0–1 entirely. Stage 2 still needs a GPU + the 72B.

Current state: profiles sit at the QC-clean counts (en 1826 … hi 1743 … id 1970), **not yet
topped back up to 2,000/lang**.

> ⚠️ Before running the top-up, note that `run_profile_generation.py` numbers
> `profile_id` as `count(existing of that type) + 1`. After a QC `--apply` has removed
> records, that counter **re-issues ids that still exist**, producing duplicate
> `profile_id`s — which Stage 2 turns into colliding dialogue ids. Fix the id scheme
> first, or top up before applying QC.

---

# §B. Slurm cluster (the original environment)

Kept for portability. Not applicable to §A, which has no scheduler.

```bash
sbatch --partition=<gpu-part> --gres=gpu:a100:1 --time=08:00:00 \
       slurm/scalign_pipeline.sh en hi zh ko hi-en
```

`slurm/scalign_pipeline.sh` has **hardcoded paths** (`/users/msingh/...`, a `fraudgen`
conda prefix, `HF_HOME` on scratch) — edit them for the target cluster.

Lessons that cost real GPU time:
- Use **short walls (8 h)**; the backfill scheduler slots them in hours sooner than 3-day holds.
- Make the job **do the work itself**. A login-session watcher can be killed, and then an
  allocated GPU idles until it times out.
- Do **not** wrap the pipeline in `set -e`. A non-fatal glitch (e.g. a bad `json.dump`
  argument while writing a report) kills the job, and Slurm hands the GPU to someone else
  mid-run.
- Clear GPU zombies after a killed run:
  ```bash
  srun --jobid=<J> --overlap bash -lc \
    'for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p; done'
  ```

---

# §C. Layout

```
configs/
  languages.yaml        the 10 languages (locked)
  taxonomy.yaml         39 fraud types + 2 subtypes + 6 axes
  profile_schema.yaml   profile fields + the "guides, never scripts" guard
  entities.yaml         real entities per region + currency + fraud_type->category map
  seeds/<lang>.jsonl    per-language REAL-case abstracts (with source URLs)
  seeds/_generic.jsonl  advisory-cited generic seed for each of the 39 types
docs/taxonomy.md        human-readable taxonomy
scripts/
  run_profile_generation.py   Stage 1 — profiles
  qc_profiles.py              Stage 1 QC — near-dup + 72B judge + --apply
  run_dialogue_generation.py  Stage 2 — two-agent dialogues + divergence siblings
env.sh                  local environment (source this first)
out/profiles/<lang>.jsonl   generated profiles (committed)
out/dialogues/<lang>.jsonl  generated dialogues (not yet produced)
```

# §D. Data

Profiles (`out/profiles/*.jsonl`, ~24 MB) **are committed**, so they arrive with
`git clone` — no transfer or regeneration needed. The broader `out/` is git-ignored so
future **audio** never bloats the repo; move audio with `rsync`. `envs/` and `tmp/` are
also ignored.

# §E. Rules

- **Stay inside `/home/girish`.** Never read, write or cache on `/media/NAS` (see §A0).
- Keep any HF token in a file outside the repo (`.hf_token`); never commit it.
- Commits are authored by **Girish only** — no co-authors, no tool attribution.
