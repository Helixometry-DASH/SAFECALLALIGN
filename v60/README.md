# SAFECALLALIGN v60 — working build

v60 is a new data version built **beside** v59, never over it. The v59 release
(`release/SAFECALLALIGN/{en,ko,zh}`) and its annotations (`out/v2_*`) are untouched.

## Why v60
v59 profiles came from 62 seed scenarios — one generic seed per fraud type plus 2–3 real
cases per language — so each type was ~55 rewordings of one story, 61–68% of scam calls
ended in a money transfer (the model picked the action freely), every scam succeeded,
and profile instructions asked for "obvious placeholder" numbers (1234, 1588-1234).

v60 fixes the scenario layer:
* **Seeds** = our 39 generic seeds + scenarios mined from TeleAntiFraud-28k
  (Apache-2.0; scenario facts only, never their wording) + our own expansion, merged per
  type with duplicates resolved to the best version (`merged_from` keeps provenance).
  At least 8 distinct scenarios per type; the requested action is fixed per seed, so the
  money / non-money balance is designed.
* **Profiles** are localised per region from those seeds (real organisations, currency,
  official channels), balanced per scenario, with realistic fictional numbers.
* **Dialogues** use the victim persona and the scenario; lawful twins are built exactly
  as in v59 (same 4-turn opening, lawful ending, no requests).

## Layout
| Path | What |
|---|---|
| `taxonomy/` | copies of our taxonomy, entities, schema, languages (v60 edits go here) |
| `seeds/sources/` | copies of our v59 seeds (`_generic.jsonl`, real cases per language) |
| `seeds/_taf.jsonl` | scenarios mined from TeleAntiFraud-28k (`scripts/mine_taf_scenarios.py`, `scripts/build_taf_seeds.py`) |
| `seeds/_ours_v60.jsonl` | our expansion, so every type has variety |
| `seeds/seeds_v60.jsonl` | the merged best-of set used for profiles (`scripts/merge_seeds_v60.py`) |
| `sources/teleantifraud/` | mined scenario cards |
| `profiles/v59_source/` | copies of the v59 profiles, all 10 languages |
| `profiles/<lang>.jsonl` | v60 profiles (`scripts/run_profile_generation.py --seeds v60 --out-dir v60/profiles`) |
| `dialogues/`, `audio/`, `release/` | v60 data, same pipeline and gates as v59 |
| `reports/` | scenario list, pilot comparison against v59 |

## Order of work
English first (the reference), as a pilot of ~200 pairs compared against v59 on scenario
variety, text diversity, money share, pass rate and a read; then English in full; then
other languages — only the regional profiles and a short per-language setup (ASR scoring,
script check, exposure-veto words) differ, all language-neutral parts are reused.
