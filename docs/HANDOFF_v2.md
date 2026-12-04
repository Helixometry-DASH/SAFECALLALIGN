# v2 annotation — state at handoff (2026-11-05 ~05:00 UTC)

## CAUSE FOUND: the Codex / ChatGPT Plus usage limit, not a schema bug

The full run showed 27 ok / 258 failed. **My v2.1 schema changes were fine.** The first 27
pairs annotated correctly, then the ChatGPT Plus quota was spent and every subsequent call
returned nothing:

    ERROR: You've hit your usage limit. ... try again at 6:54 AM.

My four earlier suspects (merge_coincident, the prefix check, prompt length, untested
fraud types) were **all wrong**. The error was on **stderr**, which `ask()` discarded,
returning `""`; the caller then recorded only `no_turns_returned`. An invisible error was
read as a 90% quality failure.

### Fixed

- `ask()` now captures and INSPECTS stderr, raises `QuotaExhausted` on a usage-limit
  message, and raises on empty-stdout-with-stderr instead of returning "".
- `main()` aborts the whole run on the first quota failure, cancels outstanding work, and
  prints the `--offset` to resume from. No more burning a queue against a dead quota.
- Each failure is written to `failures.jsonl` as it happens, not only at completion.

### The quota arithmetic — this changes the plan

Observed Codex usage: median **~85,600 tokens per annotation call** (range 47k-248k).

- 27 pairs consumed ~2.3 M tokens and exhausted one 5-hour Plus window.
- 2,046 pairs need **~175 M tokens**.
- At ~27 pairs per window that is **76 windows, about 16 days**.

**Codex on ChatGPT Plus cannot annotate the full corpus in one pass.** Options:

1. **Hybrid (recommended).** Local Qwen3-32B annotates all 2,046 against the v2.1 spec -
   free, unlimited, batched, minutes not days. Codex annotates ~150 stratified calls as
   the GOLD set. Measure Qwen against that gold set and report the agreement. This is what
   Codex itself recommended: a strong-model-adjudicated reference plus bulk annotation,
   rather than one annotator doing everything.
2. **Spread Codex over ~16 days**, 27 pairs per window, resuming with `--offset`.
3. **Lower reasoning effort** to cut tokens per call (quality effect unmeasured).
4. **Pay for OpenAI API credits** instead of using the Plus quota.

## What IS done and good

- `docs/SCHEMA_V2.md` — the frozen contract, v2.1, with all of Codex's decisions applied
  (merged decision_points, inlined prefix, 1/k weighting, 16-family precedence vocabulary,
  prevention!=STRONG, no institutional universals, the implied-ask escalation test).
- `scripts/build_v2.py` — 440 lines. Codex supplies judgement only; audio paths, timings,
  anchors, provenance, ids and split are computed here.
- `out/v2_sample5/` — 10 calls, 40 preference records, 47 pairs, VERIFIED CLEAN at v2.0.
  Caveat: all five pairs are account_mule, so it proves plumbing, not cross-type judgement.
- `out/v2_full/` — 27 pairs (54 calls, 203 preference records) accepted at v2.1. Usable as
  a second verified sample; NOT the full corpus.
- `docs/annotation_review/batch1.md` and `SCHEMA_EXAMPLE.json` — readable review material.
- `docs/codex_consult/transcript.md` — the full design consultation, 663 lines.
- `docs/PLAN_alignment.md` — the plan, with Codex's corrections to my seven wrong claims.

## Known open items

1. **Turn-6 instability.** The same turn got CAUTION in one run and STRONG in the next.
   Codex's escalation test is now in the spec; unverified whether it fixes it.
1b. **Annotator choice is now an open decision** - see the four options above. Nothing
   should be launched at scale until it is made.
2. **Release transfer: option A vs B, NOT YET DECIDED BY THE USER.**
   A = write calls.jsonl/preferences.jsonl into each split, strip v1 agent_label/
   agent_advice from index.jsonl and audio_meta, leave DEPRECATED.md. Recommended.
   B = full rebuild. Riskier: see the audio warning below.
3. **`release/` holds the ONLY copy of the 176 h of audio.** The last build ran with
   `--move`, so `out/verification/audio/en` is EMPTY (0 flac). 107 GB is now free, so make
   a second copy before any destructive rebuild.
4. **v1 labels are still live in the release** and 85.1% of them fail the current gates.
   Anything training off `index.jsonl` today is reading bad labels.
5. **Preference audit not started.** Codex's spec: 100 context reversals, 400
   representative + 200 stress comparisons, surface probes (nuisance / response-only /
   context-aware), accept at >=98% orderings upheld.
6. **Fine-tuning feasibility unverified.** "Fast AWQ inference does not establish
   fine-tuning feasibility" - check the training stack supports the checkpoint and adapters.
7. **Eval numbers withdrawn:** every `in_window` figure was measured against the old
   9-turn window (T_h = LAST act). T_h is now the FIRST act, median 5 turns. Rerun needed.
   Still standing: always_NONE floor 0.625, Qwen3-32B 0.466 / 0.99 false alarms.

## Environment notes

- Codex CLI 0.166.0 at ~/.local/bin/codex, authenticated, model gpt-6.1-sol.
- **Codex cannot run shell commands here**: bwrap is installed but AppArmor blocks
  unprivileged user namespaces (`kernel.apparmor_restrict_unprivileged_userns = 1`).
  It must be driven via stdin and answer inline.
- Only one `codex exec resume` per session at a time, or it errors with
  "thread already has an active writer".
- Killing a vLLM run means killing `VLLM::EngineCore` children too, not just the python
  entrypoint, or they orphan and hold ~46 GB of GPU memory each.
