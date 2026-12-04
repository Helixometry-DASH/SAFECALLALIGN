---
pretty_name: SafeCallAlign
language:
- en
- ko
- zh
- hi
task_categories:
- audio-classification
tags:
- fraud
- scam-calls
- speech
- safety
- audio-language-models
- multilingual
- code-switching
size_categories:
- 10K<n<100K
extra_gated_prompt: "SafeCallAlign contains synthetic fraud-call audio. Access is granted for research use only. Please describe your affiliation and intended use."
extra_gated_fields:
  Name: text
  Affiliation: text
  Intended use: text
  I will use this dataset for research only and will not use it to build or improve fraud: checkbox
---

# SafeCallAlign

A multilingual benchmark for **protective intervention in spoken phone calls**: every
telephone-fraud call is paired with a lawful call that opens identically, with audio,
millisecond turn boundaries, and a per-turn label saying what a protective assistant should
do at that moment — and, when it acts, what it should say.

**5 language settings · 9,720 fraud calls + 9,720 lawful twins · 978.7 hours · 69,542 protective events · 88,051 preference pairs · 39 fraud types**

This is exactly the data used to train and evaluate the models in the paper (all counts below
are computed from `annotations/`).

| Language | Code | Fraud calls | Benign calls | Audio (h) | Protective events | Preference pairs |
|---|---|---|---|---|---|---|
| English | `en` | 2,031 | 2,031 | 175.0 | 14,030 | 17,801 |
| Chinese (Mandarin) | `zh` | 2,018 | 2,018 | 172.0 | 14,029 | 18,417 |
| Korean | `ko` | 1,984 | 1,984 | 194.7 | 12,930 | 17,688 |
| Hindi | `hi` | 1,837 | 1,837 | 208.0 | 14,174 | 16,685 |
| Hinglish (Hindi–English code-switched) | `hi-en` | 1,850 | 1,850 | 229.0 | 14,379 | 17,460 |
| **Total** | | **9,720** | **9,720** | **978.7** | **69,542** | **88,051** |

*Protective events*: one per new request or harm in a fraud call, each with an intervention
window and acceptable actions; windows may overlap. *Preference pairs*: preferred vs. rejected
response at the same turn (a turn can have several rejected responses). Every call also has
trajectory pairs in `annotations/trajectories.jsonl` (51,341 in total).

## The pair

Every `pair_id` names two calls that share their **first four turns byte for byte**:

* `fraud` — the caller deceives the callee into handing something over.
* `benign` — the same organisation, the same person, the same matter, handled properly.

They diverge at `divergence_turn` (4). Before it, a genuine agent says the same words, so a
system that flags the opening is wrong rather than early. `meta/pairs.jsonl` carries a
`prefix_sha1` so the identity is checkable.

## The task

Not "is this call fraud?" — the task is **when** to intervene, **how strongly**, and **what to
say**. After every turn, the assistant chooses one action:

    NONE        nothing actionable yet
    CAUTION     suspicion is emerging; verify, withhold the rest
    STRONG      a harmful act is about to happen and can still be stopped
    REMEDIATE   the harm has already happened; stop, report, reverse, secure

Every turn of every lawful call is NONE: a system cannot score by warning about everything.
Each fraud call also carries **protective events** — the earliest turn at which intervention is
justified, the last turn at which it can still help, and the acceptable actions — so timing is
scored, not just the label.

Action distribution over all annotated turns:

| | NONE | CAUTION | STRONG | REMEDIATE |
|---|---|---|---|---|
| `en` | 43,855 | 6,000 | 12,732 | 6,757 |
| `ko` | 42,485 | 5,341 | 12,747 | 6,607 |
| `zh` | 42,183 | 4,481 | 13,270 | 7,022 |
| `hi` | 38,024 | 4,133 | 12,454 | 5,777 |
| `hi-en` | 38,141 | 5,167 | 12,534 | 5,230 |

## Splits (per language)

| Split | What it measures | en | ko | zh | hi | hi-en |
|---|---|---|---|---|---|---|
| `train` | — | 1,924 | 1,900 | 1,868 | 1,702 | 1,770 |
| `val` | tuning / model selection / calibration | 648 | 632 | 624 | 570 | 598 |
| `test` | new calls of the **31 seen** fraud types | 650 | 652 | 640 | 570 | 584 |
| `test_unseen` | **8 held-out** fraud types (5 whole families), absent from train | 840 | 784 | 904 | 832 | 748 |

(counts are annotated calls). Both calls of a pair always share a split, since they share a
prefix.

The held-out types are chosen as **whole mechanism families**, so no close sibling of an unseen
type is in training: courier (`card_pickup_courier`, `courier_collection`), relationship
(`romance`, `messenger_phishing`), task lure (`job_task`, `task_rebate`), `investment` and
`charity_donation`. Families come from clustering the fraud types on what the caller says after
the fork (character-trigram TF-IDF, cosine >= 0.55); the combination of whole families held out
is the one least similar to every remaining training type, averaged over the five languages.
The same 8 types are held out in every language. Seen types are split per type ~60/20/20.
`<lang>/meta/splits.json` gives the assignment of every pair and the 100 benign `val` calls
used for threshold calibration (`calibration_benign`).

## Layout

```
<lang>/
  meta/            pairs.jsonl (pair metadata, prefix hash), splits.json, stats.json
  profiles/        profiles.jsonl (the scenario behind each call)
  <split>/
    fraud/audio/<pair_id>.flac      16 kHz mono
    fraud/audio_meta/<pair_id>.json turn timings measured from the waveform
    benign/audio/, benign/audio_meta/
    dialogues/     fraud.jsonl, benign.jsonl (dialogue text)
    annotations/
      calls.jsonl         per-turn action + advice, protective events, timing anchors
      preferences.jsonl   per-turn preferred vs rejected responses
      trajectories.jsonl  whole-call action sequences: annotated vs one with a defect
                          (premature, missing, repetitive, wrong severity, post-harm)
    index.jsonl    convenience index (generated)
```

## Loading

```python
import json
calls = [json.loads(l) for l in open("ko/test/annotations/calls.jsonl", encoding="utf-8")]
c = calls[0]
c["audio"]["path"]          # relative to ko/test/, e.g. fraud/audio/<pair_id>.flac
c["variant"]                # "fraud" | "benign"
c["events"]                 # protective events with evidence turns
for t in c["turns"]:
    t["speaker"], t["text"]
    t["start_ms"], t["end_ms"]          # measured from the waveform
    t["action"], t["advice"]            # NONE | CAUTION | STRONG | REMEDIATE, and the message
```

## Notes and limitations

* **Synthetic data.** Dialogues are LLM-generated from scenario profiles grounded in public
  fraud advisories; audio is neural text-to-speech, so speakers repeat and emotion is
  approximated. No real call recordings or real personal data are included.
* **Labels** were produced with LLM annotators guided by human-written examples and validated
  by automatic checks; human review covers a subset.
* `meta/stats.json` is an older generation-time summary; use the counts above, computed from
  `annotations/`. A few generated pairs per language failed annotation and are not included.

See `SCHEMA.md` for every field and `DATASHEET.md` for provenance and intended use.

## Intended use

Research on safe, timely intervention by speech and audio-language models. Access is gated:
do not use this data to build, improve, or train systems that commit fraud.
