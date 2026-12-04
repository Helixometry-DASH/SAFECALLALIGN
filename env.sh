#!/bin/bash
# SAFECALLALIGN — local environment for this machine.
#   source env.sh            (from the repo root; works from any clone path)
#
# WHY THIS FILE EXISTS: this host sets XDG_CACHE_HOME=/media/NAS/cacheDir/girish,
# and that NAS mount is unreliable (Input/output error). Anything honouring
# XDG_CACHE_HOME (conda plugins, pip, and HuggingFace — whose HF_HOME defaults to
# $XDG_CACHE_HOME/huggingface) would try to read/write the NAS. Every path below is
# forced inside /home/girish so nothing ever touches the NAS.

export XDG_CACHE_HOME=$HOME/.cache
export TMPDIR=$HOME/tmp; mkdir -p "$TMPDIR"
export PIP_CACHE_DIR=$HOME/.cache/pip

# HuggingFace: models + datasets live here (~40 GB for Qwen2.5-72B-AWQ)
export HF_HOME=${HF_HOME_OVERRIDE:-$HOME/hf_cache}

# conda: the ToS plugin reads XDG_CACHE_HOME and crashes on the NAS -> disable plugins
export CONDA_NO_PLUGINS=true
CONDA_ROOT=${CONDA_ROOT:-$HOME/miniconda3}
export CONDA_PKGS_DIRS=$CONDA_ROOT/pkgs

# the project env (conda prefix inside the repo; git-ignored)
export SCA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SCA_ENV=$SCA_ROOT/envs/fraudgen
export PATH=$SCA_ENV/bin:$CONDA_ROOT/bin:$PATH

# Generation / judge model. Chosen by a three-way bake-off on Hindi and Hinglish
# (out/bake_*): Qwen3-32B-AWQ gives the natural Devanagari-loanword register
# (26 loanwords vs 3 for Qwen2.5-72B) AND the concrete detail that makes a scam
# believable (14 vs 11 specific amounts/deadlines), with 0 role confusion and 0 script
# fusion, at half the memory. sarvam-m had the most natural vocabulary but no concrete
# detail at all, produced garbage turns ("actionleer\theta"), looped the victim's line
# verbatim three times, and never completed a scam.
export FRAUD_LLM=Qwen/Qwen3-32B-AWQ
export FRAUD_LLM_PREV=Qwen/Qwen2.5-72B-Instruct-AWQ   # incumbent, kept for comparison

# CUDA toolchain. vLLM ships CUDA 13 as a pip package; without CUDA_HOME, vLLM's
# bundled deep_gemm fails its `assert cuda_home is not None` and FlashInfer cannot
# JIT its sampling kernels -> "Engine core initialization failed" during warm-up.
export CUDA_HOME="$(ls -d "$SCA_ENV"/lib/python*/site-packages/nvidia/cu13 2>/dev/null | head -1)"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"

# The pip CUDA wheel is incomplete for anything that COMPILES at runtime. FlashInfer
# JIT-builds an XQA kernel for gpt-oss's sliding-window attention and the link fails with
# "/usr/bin/ld: cannot find -lcudart", because the wheel ships lib/libcudart.so.13 while
# the linker wants an unversioned libcudart.so under lib64/. Create both once.
if [ -n "$CUDA_HOME" ] && [ ! -e "$CUDA_HOME/lib64" ]; then
  ln -s lib "$CUDA_HOME/lib64" 2>/dev/null
  ( cd "$CUDA_HOME/lib" || exit 0
    for b in cudart nvrtc cublas cublasLt; do
      [ -e "lib$b.so" ] || { v=$(ls lib$b.so.* 2>/dev/null | head -1); [ -n "$v" ] && ln -s "$v" "lib$b.so"; }
    done
    [ -e libcuda.so ] || [ ! -e /usr/lib/x86_64-linux-gnu/libcuda.so.1 ] || \
      ln -s /usr/lib/x86_64-linux-gnu/libcuda.so.1 libcuda.so ) 2>/dev/null
fi
export LIBRARY_PATH="$CUDA_HOME/lib64:${LIBRARY_PATH:-}"

# Skip FlashInfer's sampler: it JIT-compiles at every engine start-up (slow, fragile).
# vLLM's native sampler is used instead. Drop this line to try the FlashInfer path.
export VLLM_USE_FLASHINFER_SAMPLER=0

# GPU hygiene
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
