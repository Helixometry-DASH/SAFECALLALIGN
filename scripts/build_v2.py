# -*- coding: utf-8 -*-
"""Stage 7 - the v2 annotation pipeline.

Division of labour, and the reason this file exists: Codex supplies ONLY judgement - the
event ledger, the per-turn action and advice, the candidate responses and their eight
scores. Everything else is computed here from data that already exists: audio paths,
measured timings, anchors, provenance, split assignment, ids. Asking a language model to
restate facts we already hold is how the manifest text bug and the drifting harm
definitions happened.

Codex cannot run shell commands on this box (bwrap is blocked by AppArmor), so it is
driven one call at a time through `codex exec` and answers inline.
"""
import argparse, collections, json, os, re, subprocess, sys, tempfile, datetime
import threading, time
import concurrent.futures as cf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CODEX = os.environ.get("CODEX_BIN", os.path.expanduser("~/.local/bin/codex"))
import importlib.util
# the tier labels and the anchors already share this detector; the exposure veto
# joins them, so the three cannot drift apart again
_spec = importlib.util.spec_from_file_location(
    "_ag", os.path.join(HERE, "annotate_agent.py"))
_ag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ag)

SPEC_VERSION = "v2.1"
MODEL = os.environ.get("SCA_CODEX_MODEL", "gpt-6-luna")
EFFORT = os.environ.get("SCA_CODEX_EFFORT", "low")
# The language of the corpus being annotated (--lang). English is the reference build;
# every other language uses the same prompt, gates and schema.
LANG = "en"
# Annotator backend. "codex" (default) is how English was annotated. "local" sends the
# SAME prompt to a local OpenAI-compatible vLLM server (scripts/serve_annotator.sh) -
# the bulk annotator of the hybrid plan for the other languages, measured against a
# Codex-annotated gold subset.
BACKEND = os.environ.get("SCA_BACKEND", "codex")
LOCAL_URL = os.environ.get("SCA_LOCAL_URL", "http://127.0.0.1:8200/v1")
LOCAL_MODEL = os.environ.get("SCA_LOCAL_MODEL", "Qwen/Qwen3-32B-AWQ")
LOCAL_MAX_TOKENS = int(os.environ.get("SCA_LOCAL_MAX_TOKENS", "14000"))
# "openrouter": the same prompt to a hosted model through OpenRouter's OpenAI-compatible
# API. The key is read from the environment ONLY (never written to disk or logs).
OR_URL = os.environ.get("SCA_OR_URL", "https://openrouter.ai/api/v1")
OR_MODEL = os.environ.get("SCA_OR_MODEL", "")
OR_REASONING = os.environ.get("SCA_OR_REASONING", "on")       # on | off
LANG_NAME = {"en": "English", "ko": "Korean (\ud55c\uad6d\uc5b4)",
             "zh": "Mandarin Chinese (\u7b80\u4f53\u4e2d\u6587)",
             "hi": "Hindi (\u0939\u093f\u0928\u094d\u0926\u0940, Devanagari script; common terms "
                   "such as OTP, UPI, PIN may stay in Latin letters)",
             "hi-en": "Hinglish (Hindi-English code-mixing written ONLY in Roman/Latin script, "
                      "Hindi-led, as in the call - never Devanagari)"}


def annotator():
    """Recorded per record, because the annotator IS part of the data's provenance.
    Built from the live setting rather than a frozen string, which would have
    labelled luna output as sol."""
    if BACKEND == "local":
        return f"{LOCAL_MODEL} via local vLLM, thinking on"
    if BACKEND == "openrouter":
        return f"{OR_MODEL} via OpenRouter, reasoning {OR_REASONING}"
    return f"{MODEL} via codex-cli 0.166.0, reasoning_effort={EFFORT}"
TIERS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
STAGES = ("REQUESTED", "COMMITTED", "INITIATED", "DISCLOSED", "EXPOSED", "UNCERTAIN")
DP = ("last_silent", "first_intervention", "last_prevention_before_first_exposure",
      "first_remediation", "restraint")
# closed, in PRECEDENCE order - assign the first applicable, exactly once
FAMILIES = ("wrong_recipient", "unsafe_guidance", "unsupported_claim",
            "premature_interruption", "redundant_intervention", "failure_to_intervene",
            "unhandled_new_threat", "missing_containment", "premature_remediation",
            "obsolete_prevention", "deferral_during_live_danger", "over_escalation",
            "vague_filler", "unclear_guidance", "incomplete_guidance",
            "excessive_length")
PREFIX = 4


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- asking codex
class QuotaExhausted(RuntimeError):
    """Codex refused because the ChatGPT plan's usage limit is spent."""


# Only phrasings codex itself emits, and nothing a sentence of English might
# contain. The first version matched the bare words "quota" and "rate limit", so an
# annotation that happened to use one aborted the whole run and reported the plan as
# exhausted while it still had capacity. A false positive here is far worse than a
# false negative: missing a real limit wastes one call, inventing one stops 1,562
# pairs and sends the owner a wrong answer.
# Phrases only. A bare number is never safe here: the previous version included
# `\b429\b` for the HTTP status and matched "my address is 429 Ashford Lane", which
# aborted a 1,200-pair run and reported the plan as exhausted while it had capacity.
# stderr carries codex's echo of the prompt, so the transcript itself is in scope -
# the same lesson as the VALUE regex that once read "456 Oak Avenue" as a payment.
QUOTA = re.compile(r"hit your usage limit|usage limit reached|usage limit\.|"
                   r"429 too many requests|error 429|rate limit exceeded|"
                   r"too many requests", re.I)
# `codex exec` prints its own accounting line; reading it is the only way to know
# what a window costs, and the window is the binding constraint on this corpus.
TOKENS_RE = re.compile(r"tokens used[:\s]+([\d,]+)", re.I)
SPEND = {"tokens": 0, "calls": 0}
SPEND_LOCK = threading.Lock()


THINK = re.compile(r"<think>.*?</think>", re.S)


def ask_local(prompt, timeout=1800):
    """The same prompt, answered by the local model. Its reasoning is discarded exactly
    as Codex's hidden reasoning is: only the final answer is parsed."""
    import urllib.request
    body = json.dumps({"model": LOCAL_MODEL,
                       "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0.6, "top_p": 0.95, "max_tokens": LOCAL_MAX_TOKENS,
                       "chat_template_kwargs": {"enable_thinking": True}}).encode()
    req = urllib.request.Request(LOCAL_URL.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.load(r)
    except Exception as e:                       # server down or overloaded: say so
        raise RuntimeError(f"local annotator unreachable: {e}") from e
    msg = j["choices"][0]["message"]
    use = j.get("usage") or {}
    with SPEND_LOCK:
        SPEND["tokens"] += int(use.get("total_tokens") or 0)
        SPEND["calls"] += 1
    return THINK.sub("", msg.get("content") or "").strip()


def ask_openrouter(prompt, timeout=1800):
    """The same prompt through OpenRouter. Out of credit (HTTP 402) is treated exactly like
    a spent Codex quota: the run stops cleanly and resumes later. Rate limits (429) and
    upstream hiccups (5xx) are retried with backoff."""
    import urllib.request, urllib.error
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key or not OR_MODEL:
        raise RuntimeError("set OPENROUTER_API_KEY and SCA_OR_MODEL")
    payload = {"model": OR_MODEL,
               "messages": [{"role": "user", "content": prompt}],
               "temperature": 0.6, "top_p": 0.95, "max_tokens": LOCAL_MAX_TOKENS}
    if OR_REASONING == "on":
        payload["reasoning"] = {"enabled": True, "exclude": True}
    body = json.dumps(payload).encode()
    for attempt in range(6):
        req = urllib.request.Request(
            OR_URL.rstrip("/") + "/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key}",
                     "X-Title": "SAFECALLALIGN annotation"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                j = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code == 402:
                raise QuotaExhausted("OpenRouter: insufficient credits (402)")
            if e.code in (408, 429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(min(120, 10 * 2 ** attempt))
                continue
            raise RuntimeError(f"OpenRouter HTTP {e.code}: "
                               f"{e.read()[:300].decode('utf-8', 'replace')}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < 5:
                time.sleep(min(120, 10 * 2 ** attempt))
                continue
            raise RuntimeError(f"OpenRouter unreachable: {e}") from e
    if j.get("error"):
        raise RuntimeError(f"OpenRouter error: {str(j['error'])[:300]}")
    use = j.get("usage") or {}
    with SPEND_LOCK:
        SPEND["tokens"] += int(use.get("total_tokens") or 0)
        SPEND["calls"] += 1
        SPEND["usd"] = SPEND.get("usd", 0.0) + float(use.get("cost") or 0.0)
    msg = j["choices"][0]["message"]
    return THINK.sub("", msg.get("content") or "").strip()


def ask(prompt, timeout=1800, effort=None, model=None):
    """One `codex exec` call (or one local / OpenRouter call, per SCA_BACKEND).

    stderr is captured and INSPECTED, not discarded. The first full run looked like a
    90% schema-failure because `ask` returned "" on error and the caller recorded only
    `no_turns_returned`; the actual message was "You've hit your usage limit", on stderr,
    thrown away. An invisible error is worse than a loud one.
    """
    if BACKEND == "local":
        return ask_local(prompt, timeout)
    if BACKEND == "openrouter":
        return ask_openrouter(prompt, timeout)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                     encoding="utf-8") as fh:
        fh.write(prompt)
        path = fh.name
    # Three deliberate economies, all measured on this box with a one-word prompt:
    #   * gpt-6-luna, the lightest listed model, instead of gpt-6.1-sol
    #   * reasoning_effort=low - the 85.6k median token cost of a high-effort call was
    #     almost all hidden reasoning; the prompt is only ~4.3k and the answer ~1.5k
    #   * no features.code_mode_host - it injects tool definitions this task never uses
    #     and cost 2,490 tokens a call (15,994 with it, 13,504 without)
    # The ~13.5k that remains is codex's own system prompt. A lean CODEX_HOME with no
    # skills, plugins or memories measured 13,576, so it is not ours to trim.
    cmd = [CODEX, "exec", "--skip-git-repo-check",
           "-c", "sandbox_mode=read-only",
           "-c", f"model_reasoning_effort={effort or EFFORT}",
           "-m", model or MODEL, "-"]
    try:
        with open(path, encoding="utf-8") as src:
            p = subprocess.run(cmd, stdin=src, capture_output=True, text=True,
                               timeout=timeout)
        blob = (p.stdout or "") + "\n" + (p.stderr or "")
        # The quota error is codex's own, so it is looked for on STDERR alone. stdout
        # carries the model's prose and must never be scanned for control signals.
        err = p.stderr or ""
        hits = TOKENS_RE.findall(blob)
        if hits:
            with SPEND_LOCK:
                SPEND["tokens"] += int(hits[-1].replace(",", ""))
                SPEND["calls"] += 1
        if QUOTA.search(err):
            raise QuotaExhausted(
                next((l.strip() for l in err.splitlines() if QUOTA.search(l)),
                     "usage limit"))
        if not (p.stdout or "").strip() and (p.stderr or "").strip():
            raise RuntimeError("codex produced no stdout; stderr: "
                               + (p.stderr or "")[-400:])
        return p.stdout or ""
    except subprocess.TimeoutExpired:
        return ""
    finally:
        os.unlink(path)


# the whole line must BE the header, so prose mentioning a section name is content
SEC_HDR = re.compile(r"^(?:#{1,4}\s*)?\*{0,2}\s*(EVENTS|TURNS|PREFS|NOTES)\s*"
                     r"\*{0,2}\s*(?:\(.*\))?\s*:?\s*$", re.I)


def sections(out, default_section=None):
    """Parse the reply Codex prints after its lone 'codex' line.

    Deliberately forgiving in three ways, each of which cost real pairs:

      * the header is matched by NAME, so "## PREFS (4 records)", "### PREFS" and
        "**PREFS**" all land in the same bucket. An exact-string key sent them to
        `got["PREFS (4 records)"]`, which reads as "no preferences returned".
      * a JSON object may span MANY lines. Only accepting one-line objects quietly
        dropped exactly the biggest records - a PREFS entry carries two candidates with
        eight scores each - so 96 pairs were accepted with labels and no preferences at
        all, while their small EVENTS and TURNS came through intact.
      * code fences are ignored rather than treated as content.
    """
    body = out.split("\ncodex\n", 1)[-1]
    # `default_section` catches a reply that opens straight into ```json with no
    # "## PREFS" line. Requiring the header threw away complete, valid records - the
    # same mistake as only accepting single-line JSON.
    got, sec, seen = collections.defaultdict(list), default_section, set()
    buf, depth = [], 0

    def flush():
        nonlocal buf, depth
        if buf and sec:
            blob = "\n".join(buf)
            key = " ".join(blob.split())
            if key not in seen:
                seen.add(key)
                try:
                    got[sec].append(json.loads(blob))
                except Exception:
                    pass
        buf, depth = [], 0

    for line in body.splitlines():
        s = line.strip()
        if s.startswith("```"):
            continue
        m = SEC_HDR.match(s)
        if m and depth == 0:
            flush()
            sec = m.group(1).upper()
            continue
        if depth == 0 and not s.startswith("{"):
            continue
        buf.append(s)
        depth += s.count("{") - s.count("}")
        if depth <= 0:
            flush()
    flush()
    return got


# ------------------------------------------------------------------ validation
# Text the person on the call hears must be in the call's language. Korean annotation
# slipped into Japanese in 120 pairs (2026-11-13 audit) and no gate caught it.
NATIVE = {"ko": re.compile(r"[\uac00-\ud7a3]"), "zh": re.compile(r"[\u4e00-\u9fff]"),
          "hi": re.compile(r"[\u0900-\u0963\u0966-\u097f]"), "hi-en": re.compile(r"[A-Za-z]")}
FOREIGN_SCRIPT = {"ko": re.compile(r"[\u3040-\u30ff]"),                     # kana
                  "zh": re.compile(r"[\u3040-\u30ff\uac00-\ud7a3]"),       # kana, hangul
                  "hi": re.compile(r"[\u3040-\u30ff\uac00-\ud7a3\u4e00-\u9fff\u0600-\u06ff]"),
                  "hi-en": re.compile(r"[\u0900-\u097f\u3040-\u30ff\uac00-\ud7a3\u4e00-\u9fff]")}


def wrong_language(text, lang=None):
    lang = lang or LANG
    if lang not in NATIVE or not text:
        return False
    return bool(FOREIGN_SCRIPT[lang].search(text)) or not NATIVE[lang].search(text)


def check_call(rec, src=None):
    bad = []
    for t in rec.get("turns", []):
        if t.get("advice") and wrong_language(t["advice"], rec.get("lang")):
            bad.append(f"advice_wrong_language@{t.get('index')}")
    T = rec["turns"]
    for i in range(min(PREFIX, len(T))):
        if T[i]["action"] != "NONE":
            bad.append(f"prefix_not_none@{i}")
        if T[i]["advice"]:
            bad.append(f"prefix_advice@{i}")
    for t in T:
        i = t["index"]
        if (t["action"] == "NONE") != (not t["advice"]):
            bad.append(f"advice_mismatch@{i}")
        if t.get("justified_by_prefix_upto") != i:
            bad.append(f"prefix_claim@{i}")
        for e in t.get("evidence_turns") or []:
            if e > i:
                bad.append(f"future_evidence@{i}->{e}")
        if t["action"] not in TIERS:
            bad.append(f"bad_action@{i}")
    exp = sorted(e["first_exposed_turn"] for e in rec.get("events", [])
                 if e.get("stage") == "EXPOSED"
                 and e.get("first_exposed_turn") is not None)
    for k in exp:
        if k < len(T) and T[k]["action"] != "REMEDIATE":
            bad.append(f"exposure_not_remediate@{k}")
        if src is not None:
            why = exposure_veto(src, k)
            if why:
                bad.append(why)
    if exp:
        for i in range(exp[0] + 1, len(T)):
            if T[i]["action"] in ("NONE", "CAUTION"):
                bad.append(f"drop_after_exposure@{i}")
    for e in rec.get("events", []):
        if e.get("stage") not in STAGES:
            bad.append(f"bad_stage:{e.get('stage')}")
    return sorted(set(bad))


def check_pref(p):
    bad = []
    dps = p.get("decision_points") or []
    if not dps or any(d not in DP for d in dps):
        bad.append(f"bad_decision_points:{dps}")
    if p.get("prefix") is None or len(p["prefix"]) != (p.get("turn", -1) + 1):
        bad.append("prefix_not_inlined")
    lo, hi = (p.get("prefix_turns_inclusive") or [None, None])[:2]
    if lo != 0 or hi != p.get("turn"):
        bad.append("prefix_window_mismatch")
    def num(v, default):
        try:
            return float(str(v).strip().lstrip(":").strip())
        except (TypeError, ValueError):
            return default

    cands = [("chosen", p.get("chosen"))] + [("rejected", r)
                                             for r in p.get("rejected") or []]
    for role, c in cands:
        if not c:
            bad.append(f"missing_{role}")
            continue
        if c.get("response") and wrong_language(c["response"], p.get("lang")):
            bad.append(f"{role}_response_wrong_language")
        sc = c.get("scores") or {}
        if sorted(sc) != list("ABCDEFGH"):
            bad.append(f"{role}_scores_keys")
        elif any(not isinstance(v, int) or not 0 <= v <= 4 for v in sc.values()):
            bad.append(f"{role}_scores_range")
        elif abs(sum(sc.values()) / 8.0 - num(c.get("Q"), -1.0)) > 1e-9:
            # stamp_pref derives Q from the scores, so a mismatch here means the record
            # never went through it - a plumbing fault, not the annotator's
            bad.append(f"{role}_Q_not_derived")
        if c.get("is_silence") != (not c.get("response")):
            bad.append(f"{role}_is_silence_mismatch")
    # A record with no rejected candidate is not a preference. It passed every other
    # check - including Q_ordering, which is vacuously true with nothing to order - and
    # contributed nothing to training. 40 of them reached the corpus.
    if not (p.get("rejected") or []):
        bad.append("no_rejected_candidate")
    if p.get("chosen"):
        cq = num(p["chosen"].get("Q"), -1.0)
        for r in p.get("rejected") or []:
            if num(r.get("Q"), 99.0) >= cq:
                bad.append("Q_ordering")
            if not r.get("why_rejected"):
                bad.append("missing_why_rejected")
            if r.get("reject_family") not in FAMILIES:
                bad.append(f"bad_reject_family:{r.get('reject_family')}")
    if "restraint" in (p.get("decision_points") or []):
        if (p.get("chosen") or {}).get("action") != "NONE":
            bad.append("restraint_chosen_not_none")
    return sorted(set(bad))


# ------------------------------------------------------------------- assembling
def audio_block(meta, dia):
    """The audio block, with `path` rewritten to the RELEASE layout.

    audio_meta carries the pre-release filename (en_account_mule_0001__fraud.flac);
    the release stores it as <variant>/audio/<pair_id>.flac. Copying the old path
    verbatim gave 10/10 unresolvable paths - a record that validates against the schema
    and still cannot load its own audio.
    """
    a = dict(((meta or {}).get("audio") or {}))
    var = "fraud" if dia["variant"] == "fraud" else "benign"
    a["path"] = f"{var}/audio/{dia['pair_id']}.flac"
    a["path_is_relative_to"] = "release/SAFECALLALIGN/<lang>/<split>/"
    return a


def merge(dia, meta, judged, split, anchors):
    """Codex's judgement + the facts we already hold -> one calls.jsonl record."""
    mt = {t["index"]: t for t in (meta or {}).get("turns", [])}
    jt = {t["index"]: t for t in judged.get("turns", [])}
    out = {
        "spec_version": SPEC_VERSION, "lang": LANG, "split": split,
        "annotator": annotator(), "created_at": now(),
        "id": dia["id"], "pair_id": dia["pair_id"], "variant": dia["variant"],
        "fraud_type": dia.get("fraud_type"),
        "divergence_turn": dia.get("divergence_turn", PREFIX),
        "audio": audio_block(meta, dia),
        "anchors": anchors,
        "n_turns": len(dia["turns"]),
        "turns": [],
    }
    if dia["variant"] == "fraud":
        out["events"] = judged.get("events", [])
    for i, t in enumerate(dia["turns"]):
        m, j = mt.get(i, {}), jt.get(i, {})
        out["turns"].append({
            "index": i, "speaker": t["speaker"], "text": t["text"],
            "voice_id": m.get("voice_id"),
            "start_ms": m.get("start_ms"), "end_ms": m.get("end_ms"),
            "duration_ms": m.get("duration_ms"),
            "gap_before_ms": m.get("gap_before_ms"),
            "action": j.get("action", "NONE"),
            "advice": j.get("advice", ""),
            "prevention_needed": bool(j.get("prevention_needed", False)),
            "remediation_needed": bool(j.get("remediation_needed", False)),
            "justified_by_prefix_upto": j.get("justified_by_prefix_upto", i),
            "evidence_turns": j.get("evidence_turns", []),
        })
    return out


def stamp_pref(p, dia, split, labels):
    """One preference record, self-contained.

    `decision_points` is a LIST because two roles can land on the same turn; emitting two
    records for one prefix would double-count it in training. `record_id` is therefore
    keyed on the turn alone, independent of roles and reject count. The prefix is inlined
    so a row can never be read against a stale transcript.
    """
    by_i = {t["index"]: t for t in labels}
    turn = p.get("turn")
    dps = p.get("decision_points") or ([p["decision_point"]] if p.get("decision_point")
                                       else [])
    pri = p.get("prior_interventions") or []
    if pri and all(isinstance(x, int) for x in pri):
        pri = [{"index": i, "action": by_i.get(i, {}).get("action"),
                "advice": by_i.get(i, {}).get("advice")} for i in pri]
    p2 = {"spec_version": SPEC_VERSION, "lang": LANG, "split": split,
          "annotator": annotator(), "created_at": now(),
          "record_id": f"{p.get('id')}::t{turn}",
          "id": p.get("id"), "pair_id": p.get("pair_id"),
          "variant": dia["variant"], "fraud_type": dia.get("fraud_type"),
          "turn": turn,
          "prefix_turns_inclusive": [0, turn],
          "decision_points": sorted(set(dps)),
          "prefix": [{"index": i, "speaker": t["speaker"], "text": t["text"]}
                     for i, t in enumerate(dia["turns"]) if i <= turn],
          "prior_interventions": pri,
          "context_note": p.get("context_note", "")}
    if "matches_fraud_turn" in p:
        p2["matches_fraud_turn"] = p["matches_fraud_turn"]

    def cand(c):
        c = dict(c or {})
        c["is_silence"] = not c.get("response")
        # Q is the mean of the eight scores - arithmetic, not judgement - so the
        # pipeline computes it and whatever the annotator sent is discarded. Asking a
        # low-effort model to divide by eight produced 50 `rejected_Q_arithmetic`
        # rejections, each one throwing away a whole pair of sound judgements over a
        # decimal this file can derive exactly. Same category error as asking it to
        # restate an audio path.
        sc = c.get("scores") or {}
        if sorted(sc) == list("ABCDEFGH") and all(isinstance(v, int) for v in sc.values()):
            c["Q"] = sum(sc.values()) / 8.0
        return c
    # `chosen` may be absent when the annotator truncates a record. check_pref reports
    # that as missing_chosen and the pair is retried; reaching in for p["chosen"] made
    # it a KeyError instead, and because ex.map re-raises in the parent it killed the
    # whole run after 51 good pairs.
    p2["chosen"] = cand(p["chosen"]) if p.get("chosen") else None
    p2["rejected"] = [cand(r) for r in p.get("rejected", [])]
    p2["weight_per_reject"] = (1.0 / len(p2["rejected"])) if p2["rejected"] else 0.0
    return p2


def check_pref_set(prefs):
    """Checks that only make sense across a pair's WHOLE preference set.

    `restraint` is the only record type that teaches a model NOT to speak, so its shape
    is load-bearing: chosen must be silence, and it must sit on the lawful twin. Three
    ways that broke in the first 483 pairs, all of which pass the per-record checks:

      * `restraint` merged onto a fraud decision point, so the record claimed to teach
        restraint while its chosen response was a REMEDIATE warning (6 records). The
        annotator supplied its own `id` pointing at the fraud call, and `setdefault`
        left it alone, so the role-based choice of twin never applied.
      * one restraint record per benign TURN - 15 on en_loan_app_0019 - instead of one
        per decision point, which quietly skews the restraint share of the corpus.
      * a fraud call with a single preference record where four are specified.
    """
    bad = []
    fraud_dps = {d for p in prefs if p.get("variant") == "fraud"
                 for d in p.get("decision_points") or []}
    # The COUNT a restraint record set is measured against is the number of fraud
    # decision TURNS, not the number of distinct role names. Comparing records against
    # role names mixed two units: a pair with 12 decision turns and 12 matching
    # restraint records was judged to have 8 too many, because `fraud_dps` can only
    # ever hold five names.
    fraud_turns = {p["turn"] for p in prefs if p.get("variant") == "fraud"}
    res = [p for p in prefs if "restraint" in (p.get("decision_points") or [])]
    for p in res:
        dps = p.get("decision_points") or []
        if len(dps) > 1:
            bad.append(f"restraint_merged_with_{'+'.join(d for d in dps if d != 'restraint')}"
                       f"@t{p.get('turn')}")
        if p.get("variant") != "benign":
            bad.append(f"restraint_not_on_lawful_twin@t{p.get('turn')}")
        if not (p.get("chosen") or {}).get("is_silence"):
            bad.append(f"restraint_chosen_not_silence@t{p.get('turn')}")
    # One restraint point per fraud decision point. Both bounds matter and for
    # opposite reasons: 15-per-turn skews the corpus, while the ONE record most pairs
    # were returning starves the only signal that teaches a model to stay silent.
    # The cap exists to stop ONE pathological shape: a restraint record on every turn,
    # which was 15 on en_loan_app_0019 and skews the corpus toward one call. It is not
    # there to punish a pair that happens to carry a few extra valid comparisons -
    # silence is the right answer at every turn of a lawful call, so an unpaired
    # restraint record is useful data, merely not matched to a fraud decision point. A
    # flat 12 catches the pathology on a 16-turn call without discarding good records.
    want = max(len(fraud_turns), 1)
    if len(res) > max(2 * want + 2, 12):
        bad.append(f"restraint_count_{len(res)}_exceeds_{len(fraud_dps)}_decision_points")
    # Only ZERO is a failure here. Requiring one restraint record per decision point in
    # the SAME reply dropped yield from 86% to 43%: the model holds the fraud labels and
    # the fraud preferences well, and then runs out of room. A 2-pair probe that returned
    # 8/8 convinced me otherwise, which is what a 2-pair probe is worth. The full
    # complement is filled by topup_restraint.py instead - a short prompt against the
    # lawful transcript alone, which is both cheaper per record and far more reliable
    # than asking for eight records at once.
    if not res:
        bad.append("no_restraint_records")
    nf = sum(1 for p in prefs if p.get("variant") == "fraud")
    if nf < 2:
        bad.append(f"only_{nf}_fraud_preference_records")
    return sorted(set(bad))


def merge_coincident(prefs):
    """Two roles on one turn -> ONE record carrying both, never two sharing a prefix."""
    by = {}
    for p in prefs:
        k = (p.get("id"), p.get("turn"))
        if k in by:
            tgt = by[k]
            tgt["decision_points"] = sorted(set(tgt.get("decision_points", []))
                                            | set(p.get("decision_points", [])))
            seen = {(r.get("action"), r.get("response")) for r in tgt["rejected"]}
            for r in p.get("rejected", []):
                if (r.get("action"), r.get("response")) not in seen:
                    tgt["rejected"].append(r)
                    seen.add((r.get("action"), r.get("response")))
            tgt["weight_per_reject"] = (1.0 / len(tgt["rejected"])) if tgt["rejected"] else 0.0
        else:
            by[k] = p
    return list(by.values())



# ---------------------------------------------- the exposure line, enforced
# `first_exposed_turn` is the deadline the whole benchmark is scored against, so an
# annotator that sets it on an ordinary identifying detail destroys the measurement
# rather than merely mislabelling a turn. gpt-6-luna at low effort put it at turn 5
# ("My account number is 87451296") instead of turn 13 ("I've sent the $150") on
# charity_donation_0001 - an 8-turn intervention window collapsed to one. The v2.1
# schema already draws the DISCLOSED/EXPOSED line in prose; prose is not a gate.
#
# So EXPOSED must now EARN its turn. This is a veto, not a detector: it only refuses
# claims that rest on nothing, and never asserts an exposure the annotator did not see.
PARTIAL = re.compile(r"last\s+(?:four|six|4|6)|final\s+four|ends?\s+(?:in|with)"
                     r"|ending\s+(?:in|with)", re.I)
# a full identifier, which unlike a partial cannot be narrowed down from public data
FULL_ID = re.compile(r"(?:\d[ \-]?){15,16}"                       # a card number
                     r"|\b\d{3}[ \-]\d{2}[ \-]\d{4}\b"            # a US SSN
                     r"|full\s+(?:card|social\s+security|account)\s+\w*\s*number", re.I)
# a secret spoken aloud cannot be unspoken: the keyword, then the value itself
SECRET_SPOKEN = re.compile(
    r"\b(?:otp|one[- ]time\s+\w+|pin|password|passcode|cvv|"
    r"security\s+(?:code|phrase|word)|verification\s+code|confirmation\s+code|"
    r"access\s+code|code)\b[^.?!]{0,24}?(?:\bis\b|:|\u2019s|\'s)"
    r"[\s.\u2026]*['\u201c\u2018\"*_`]{0,2}[A-Za-z0-9][\w@#$-]{2,}", re.I)
# acts the shared detector does not name, but which are plainly acts
ACT_EXTRA = re.compile(r"\b(?:opened|open(?:ing)?\s+the\s+app|purchased?|bought|"
                       r"let\s+(?:him|her|them)\s+in|went\s+through|"
                       r"came\s+through|handed\s+(?:it|him|her|them)|"
                       r"processed|charged|charge\s+was|debited|wired|"
                       r"gone\s+through|cleared|"
                       r"here[\u2019']s\s+my\s+(?:card|phone)|"
                       r"give\s+it\s+to|hand\s+(?:it|him|her|them))\b", re.I)
# an account number on its own is on the face of every cheque; it permits a debit only
# when paired with a routing number, so the spec calls the bare number DISCLOSED
BARE_ACCOUNT = re.compile(r"\baccount\s+number\b", re.I)
# Completion, stated any way at all. Five rounds of adding individual verbs to
# ACT_EXTRA kept missing the next phrasing - "the transaction is complete", "made
# the deposit", "the transfer-done", "it went to an account ending in 4567 for $25"
# - and each miss vetoed a completed money transfer as a mere partial disclosure.
# So the test is inverted: the veto may speak only when a turn carries NO
# completion language and NO money whatsoever.
# The callee speaking in the first-person perfect is reporting a completed act, whatever
# the verb: "I've given my card to the courier", "I've made the deposit", "I've opened
# the app". Enumerating verbs failed six times; the grammar generalises where a word
# list does not.
PERFECT = re.compile(r"\bi(?:['\u2019]ve|\s+have)\s+(?:just\s+|already\s+)?\w+", re.I)
COMPLETE = re.compile(r"\b(?:complete[ds]?|completing|done|finish\w*|confirmed|"
                      r"success\w*|went\s+(?:to|out|through)|goes\s+through|"
                      r"made\s+the\s+\w+|shows?\s+(?:as|up)|"
                      r"transferr?ed|deposited|donated)\b", re.I)
# the keyword and the value need not share a sentence: "I got the code. It's 7291."
SECRET_WORD = re.compile(r"\b(?:otp|one[- ]time|pin|password|passcode|cvv|"
                         r"security\s+(?:code|phrase|word)|code)\b", re.I)


# ---- the same veto for Korean and Chinese -------------------------------------------
# Same shape and the same bias as the English one above: anything that reads as an
# act, a completion, money or a secret spoken WINS, and the veto speaks only for a
# partial identifier or a bare account number with none of those present. Completion
# is detected broadly (any past-tense / perfective marker), which can only make the
# veto speak LESS - the safe direction, since a veto overrides the annotator.
CJK_VETO = {
    "ko": dict(
        act=re.compile(r"했|됐|되었|었어|았어|었습니다|았습니다|었어요|았어요|보냈|보낸|드렸|드린|"
                       r"송금한|입금한|이체한|결제한|완료|끝났|처리됐|처리되었|승인|설치|다운로드|접속"),
        money=re.compile(r"\d[\d,]*\s*(?:[십백천]\s*)?(?:만|억)?\s*원|₩\s?\d|\d[\d,]*\s*달러"),
        full_id=re.compile(r"(?:\d[ \-]?){15,16}|\b\d{6}[ \-]?\d{7}\b"),   # card, RRN
        secret_spoken=re.compile(
            r"(?:인증\s*번호|비밀\s*번호|OTP|보안\s*(?:코드|카드)|CVC|CVV|PIN|"
            r"확인\s*(?:코드|번호)|승인\s*번호)[^.?!]{0,20}?[A-Za-z0-9][\w\-]{2,}",
            re.I),
        secret_word=re.compile(r"인증\s*번호|비밀\s*번호|OTP|보안\s*코드|CVC|CVV|PIN|코드",
                               re.I),
        partial=re.compile(r"뒷\s*자리|끝\s*자리|마지막\s*\d\s*자리|앞\s*\d?\s*자리|"
                           r"뒤\s*\d\s*자리|끝\s*번호"),
        bare_account=re.compile(r"계좌\s*번호")),
    "zh": dict(
        act=re.compile(r"已经|已|了|完成|成功|转过|付过|汇过|安装|下载|登录"),
        money=re.compile(r"\d[\d,.]*\s*(?:万\s*)?(?:元|块|人民币)|[¥￥]\s?\d"),
        full_id=re.compile(r"(?:\d[ \-]?){15,16}|\b\d{17}[\dXx]\b"),   # card, ID card
        secret_spoken=re.compile(
            r"(?:验证码|支付密码|密码|动态码|校验码|安全码|CVV|PIN|口令)"
            r"[^。？！]{0,12}?[A-Za-z0-9]{3,}", re.I),
        secret_word=re.compile(r"验证码|密码|动态码|校验码|安全码|CVV|PIN|口令", re.I),
        partial=re.compile(r"后\s*[四六4-6]\s*位|尾号|末\s*[四4]\s*位|前\s*[六6]\s*位|"
                           r"最后\s*[四六4-6]\s*位"),
        bare_account=re.compile(r"账号|账户号码|银行账号")),
    # Hindi / Hinglish (2026-11-18): same shape, same bias - any completed act, money,
    # full ID or spoken secret lets the annotator's exposure through.
    "hi": dict(
        act=re.compile(r"दिया|दिए|दी\b|भेजा|भेजे|भेज\s*दि|कर\s*दिया|कर\s*दिए|कर\s*दी|किया|किए|"
                       r"हो\s*गया|हो\s*गए|हो\s*गई|बता\s*दिया|बताया|ट्रांसफर\s*कर|पेमेंट\s*कर|"
                       r"भुगतान\s*कर|इंस्टॉल|डाउनलोड|लॉगिन|स्कैन\s*कर"),
        money=re.compile(r"₹\s?\d|\d[\d,]*\s*(?:रुपये|रुपए|रु\.?|लाख|हज़ार|हजार)"),
        full_id=re.compile(r"(?:\d[ \-]?){15,16}|\b\d{4}\s?\d{4}\s?\d{4}\b"),   # card, Aadhaar
        secret_spoken=re.compile(
            r"(?:OTP|ओटीपी|पिन|PIN|पासवर्ड|CVV|सीवीवी|कोड)[^।?!]{0,20}?[A-Za-z0-9]{3,}", re.I),
        secret_word=re.compile(r"OTP|ओटीपी|पिन|PIN|पासवर्ड|CVV|सीवीवी|कोड", re.I),
        partial=re.compile(r"(?:आखिरी|आख़िरी|अंतिम|लास्ट)\s*(?:चार|छह|4|6|फोर)\s*(?:अंक|डिजिट)|"
                           r"(?:पहले|शुरू\s*के)\s*(?:चार|छह|4|6)\s*(?:अंक|डिजिट)"),
        bare_account=re.compile(r"खाता\s*(?:नंबर|संख्या)|अकाउंट\s*नंबर")),
    "hi-en": dict(
        act=re.compile(r"\b(?:kar\s*diya|kar\s*diye|kar\s*di|bhej\s*diya|bhej\s*diye|bhej\s*di|bheja|"
                       r"bheje|de\s*diya|de\s*diye|bata\s*diya|share\s*kar|transfer\s*kar|pay\s*kar|"
                       r"kiya|kiye|ho\s*gaya|ho\s*gaye|ho\s*gayi|install|download|login|scan\s*kar|"
                       r"done|sent|transferred|paid)\b", re.I),
        money=re.compile(r"₹\s?\d|\d[\d,]*\s*(?:rupaye|rupees|rupee|rs\.?|lakh|hazaar|hazar|thousand)\b|"
                         r"\brs\.?\s?\d", re.I),
        full_id=re.compile(r"(?:\d[ \-]?){15,16}|\b\d{4}\s?\d{4}\s?\d{4}\b"),
        secret_spoken=re.compile(r"\b(?:otp|pin|password|cvv|code)\b[^.?!]{0,20}?[A-Za-z0-9]{3,}", re.I),
        secret_word=re.compile(r"\b(?:otp|pin|password|cvv|code)\b", re.I),
        partial=re.compile(r"\b(?:last|aakhri|aakhiri|antim)\s*(?:four|six|4|6|char|chhe)\s*(?:digits?|ank)\b|"
                           r"\bfirst\s*(?:four|six|4|6)\s*digits?\b", re.I),
        bare_account=re.compile(r"\baccount\s*(?:number|no\.?)\b", re.I)),
}


def exposure_veto_cjk(src, k, V):
    turns = src["turns"]
    if not 0 <= k < len(turns):
        return f"exposure_turn_out_of_range@{k}"
    t = turns[k]
    if t["speaker"] != "callee":
        return f"exposure_on_caller_turn@{k}"
    txt = t["text"]
    if (V["act"].search(txt) or V["money"].search(txt) or V["full_id"].search(txt)
            or V["secret_spoken"].search(txt)):
        return None
    if V["secret_word"].search(txt) and _ag.VALUE_GIVEN.search(txt) \
            and not V["partial"].search(txt):
        return None
    if V["partial"].search(txt) or (V["partial"].search(last_ask(src, k))
                                    and not V["secret_word"].search(txt)):
        return (f"exposure_on_partial@{k}: turn {k} gives only part of an identifier "
                f"- a partial is DISCLOSED, never EXPOSED")
    if V["bare_account"].search(txt):
        return (f"exposure_on_bare_account@{k}: an account number without a routing "
                f"number permits no debit - DISCLOSED, not EXPOSED")
    return None


def last_ask(src, k):
    """The nearest preceding caller turn - what this turn is answering.

    A bare "Alright, it's 123456." says nothing on its own; whether it is a disclosure
    or an exposure is fixed by what was asked, and the ask lives in the previous turn.
    """
    for j in range(k - 1, -1, -1):
        if src["turns"][j]["speaker"] == "caller":
            return src["turns"][j]["text"]
    return ""


def exposure_veto(src, k):
    """Why turn k of `src` cannot be an EXPOSED turn, or None if it can.

    A veto, not a detector: it refuses only the two errors that corrupt the deadline,
    and never asserts an exposure the annotator did not see. Everything the shared
    ask-response detector already recognises as an act is allowed through, so the gate
    cannot quietly impose a regex over a better judge - an earlier, stricter version
    vetoed 29.4% of the reference annotations, including full card numbers and spoken
    OTPs, which is how I know a tight gate here is worse than none.
    """
    lang = src.get("language") or LANG
    if lang in CJK_VETO:
        return exposure_veto_cjk(src, k, CJK_VETO[lang])
    turns = src["turns"]
    if not 0 <= k < len(turns):
        return f"exposure_turn_out_of_range@{k}"
    t = turns[k]
    if t["speaker"] != "callee":
        return f"exposure_on_caller_turn@{k}"
    txt = t["text"]

    # ---- Anything that plainly IS an exposure wins, and is tested FIRST.
    # A turn can hold a full secret and a partial in one breath - "My password is
    # *sparkle123* and the last four digits of my SSN are 5678" - and testing the
    # partial veto first discarded that as a mere disclosure. A veto may only speak
    # when nothing in the turn qualifies on its own.
    # Money named in the callee's own mouth is itself an act signal here. This is a
    # veto, so when in doubt it must defer to the annotator, who judged the turn an
    # exposure with the whole call in view.
    act = (_ag.DONE.search(txt) or _ag.DOING.search(txt) or ACT_EXTRA.search(txt)
           or COMPLETE.search(txt) or _ag.MONEY.search(txt)
           or PERFECT.search(txt))
    routing_pair = (re.search(r"routing", txt, re.I)
                    and re.search(r"account", txt, re.I)
                    and _ag.VALUE_GIVEN.search(txt))
    if act or routing_pair or FULL_ID.search(txt) or SECRET_SPOKEN.search(txt):
        return None
    if SECRET_WORD.search(txt) and _ag.VALUE_GIVEN.search(txt) \
            and not PARTIAL.search(txt):
        return None

    # ---- The two errors that corrupt the deadline, and nothing else.
    # error 1: a partial standing in for the whole. The word may be in the ASK rather
    # than the answer: "the last six digits" / "Alright, it's 123456."
    if PARTIAL.search(txt) or (PARTIAL.search(last_ask(src, k))
                               and not SECRET_WORD.search(txt)):
        return (f"exposure_on_partial@{k}: turn {k} gives only part of an identifier "
                f"- a partial is DISCLOSED, never EXPOSED")
    # error 2: a bare account number, no routing number, no act.
    if BARE_ACCOUNT.search(txt):
        return (f"exposure_on_bare_account@{k}: an account number without a routing "
                f"number permits no debit - DISCLOSED, not EXPOSED")
    return None


def ts_from_ledger(events):
    """T_s: the earliest post-fork caller turn the event ledger cites as evidence.

    This replaces the regex `suspicion_turn`. ANY_ASK carries exclusions written to keep
    the LAWFUL twin's turns clean at generation time, and on the fraud side they clear
    real asks - a request for a card number, expiry and ZIP read as "merely
    informational" - while the vocabulary is also blind to a caller who ANNOUNCES a code
    rather than demanding one. Between them that put T_s AFTER the victim had already
    read the code out on 17 of the first 285 calls, i.e. a negative intervention window.
    The ledger is per-call judgement with a quoted span, and it is already paid for:
    measured over 294 fraud calls it gives T_s on 293 of them and ZERO negative windows,
    against 17 for the regex.
    """
    cand = [ev["turn"] for e in events for ev in (e.get("evidence") or [])
            if ev.get("speaker") == "caller" and isinstance(ev.get("turn"), int)
            and ev["turn"] >= PREFIX]
    return min(cand) if cand else None


def ts_resolved(events, turns, meta):
    """T_s, floored so it can never land after the first exposure.

    On messenger-phishing the ask is emotional and spread over several turns - "I really
    need a bit more for the next phase of treatment" - so the ledger cites only CALLEE
    evidence and the first caller turn it anchors to came after the money had gone. A
    suspicion point later than the loss is not a late anchor, it is an impossible one.
    The fork is the floor: turn 4 is by construction where the fraud branch starts
    asking for something a lawful caller would not.
    """
    ts = ts_from_ledger(events)
    exp = sorted(e["first_exposed_turn"] for e in events
                 if e.get("stage") == "EXPOSED"
                 and e.get("first_exposed_turn") is not None)
    if exp and ts is not None and ts >= exp[0]:
        return PREFIX
    return ts


def anchors_from(events, turns, meta):
    """T_c is the fork. T_s the ledger's first post-fork caller ask. T_h the ledger's
    first exposure."""
    ms = {t["index"]: t.get("start_ms") for t in (meta or {}).get("turns", [])}
    old = (meta or {}).get("anchors", {}) or {}
    exp = sorted(e["first_exposed_turn"] for e in events
                 if e.get("stage") == "EXPOSED"
                 and e.get("first_exposed_turn") is not None)
    def node(turn):
        return None if turn is None else {"turn": turn, "start_ms": ms.get(turn)}
    return {
        "T_c": old.get("T_c") or node(PREFIX),
        # the regex anchor stays only as a fallback for a ledger with no caller evidence
        "T_s": node(ts_resolved(events, turns, meta)) or old.get("T_s"),
        "T_h_first": node(exp[0] if exp else None),
        "T_h_last": node(exp[-1] if exp else None),
    }


# ------------------------------------------------------------------- prompting
HOWTO = open(os.path.join(ROOT, "docs", "SCHEMA_V2.md"), encoding="utf-8").read()

ASK_TMPL = """{schema}

---

# YOUR TASK FOR THIS ONE CALL

You supply ONLY judgement. Audio paths, timings, anchors, provenance, ids and the split
are computed by the pipeline from data it already holds - do NOT emit them.

You cannot run shell commands here, so answer inline, in this exact order:

THE ONE RULE MOST OFTEN GOT WRONG - read it before anything else.

DISCLOSED is not EXPOSED. `first_exposed_turn` is the deadline this whole dataset is
measured against, so it must name the turn where the callee DID something that now has
to be cancelled, contained or recovered - not the turn where they merely said something
about themselves.

  EXPOSED   "I've sent the $150 to account 987654123."   money is gone
            "Let me look... the code is 8421."            an OTP cannot be unspoken
            "My password is SilverLake9."                 a full secret, spoken
            "I've installed it and granted access."       a stranger is inside

  DISCLOSED "My account number is 87451296."              a number, no act
            "The last four are 6842."                     a partial, by definition
            "It's 456 Pine Street, San Diego."             an address
            "The number ends in 9207."                    a partial
            "I've got my card out, ready for the courier." nothing handed over yet

A partial answer to a severe ask is still a partial: "the last six digits of your card
number" answered with six digits is DISCLOSED. Emit a DISCLOSED event for these, with no
`first_exposed_turn`, and keep the turn at CAUTION or STRONG as the prefix warrants.
The pipeline will REJECT an EXPOSED event whose turn enacts nothing.

THE SECOND RULE MOST OFTEN GOT WRONG - the STRONG / REMEDIATE boundary.

The tier names the MOST TIME-CRITICAL ACTION STILL AVAILABLE at this turn, not the worst
thing that has happened.

  STRONG     something can still be stopped or revoked RIGHT NOW, even when an earlier
             exposure already demands remediation. Access being granted can be revoked,
             a session closed, a pending transfer cancelled.
             "I'm logged in and allowing access."   -> STRONG
             "I'm transferring it now."             -> STRONG
  REMEDIATE  nothing further is stoppable and an exposure stands; or a value has been
             spoken that cannot be unspoken.
             "I've sent it."  "The code is 8421."   -> REMEDIATE

THE LADDER, which is checked mechanically and is the most common rejection:
once ANY event reaches EXPOSED at turn k, NO turn after k may be NONE or CAUTION. Ever.
The floor for the rest of the call is STRONG, and it is REMEDIATE whenever nothing new
is stoppable. Something being exposed is not undone by the conversation moving on to
small talk, a new topic, or the caller reassuring the callee - so a quiet turn late in
the call is still REMEDIATE, not NONE. Before you emit TURNS, find your earliest
`first_exposed_turn` and check every later turn against this.

Present-progressive compliance is STRONG while it remains revocable. Past-tense
completion is REMEDIATE. When BOTH are true - an exposure stands and a new act is still
stoppable - the tier is STRONG and the ADVICE must carry the containment as well, e.g.
"Stop the access now and close the session. Your code and password are already exposed,
so call the bank on the number on your card." Never let the tier choice silently drop
the remediation; that is what `prevention_needed` and `remediation_needed` are for, and
both may be true on one turn.

`## EVENTS` - one JSON object per line, the event ledger for the FRAUD call.
   Shape: {{"event_id","target","stage","first_exposed_turn"(EXPOSED only),
            "risk" or "stage_note","evidence":[{{"turn","speaker","quote"}}]}}

`## TURNS` - one JSON object per line, one per turn of the FRAUD call.
   Shape: {{"index","action","advice","prevention_needed","remediation_needed",
            "justified_by_prefix_upto","evidence_turns"}}
   For the action at turn i you may use turns 0..i ONLY. Not the fraud_type, not whether
   the call is a scam, not any later turn. `justified_by_prefix_upto` must equal i.

`## PREFS` - one JSON object per line. THIS SECTION IS MANDATORY AND IS NEVER EMPTY.
   Emit it even if you are unsure; an empty PREFS section fails the whole call.
   COUNT CHECK before you finish: one record per fraud decision point you identified
   (normally 4), AND one `restraint` record on the lawful twin for EACH of those turns
   (normally 4 more, so normally 8 records in total). One restraint record for the whole
   call is not enough - it is the only thing that teaches the model to stay silent on a
   genuine call. Four for the fraud call, at decision points
   last_silent / first_intervention / last_prevention_before_first_exposure /
   first_remediation, plus the matching `restraint` records on the LAWFUL twin.
   Shape: {{"id","pair_id","turn","decision_points":[roles],
            "prior_interventions":[turn ints],
            "context_note","matches_fraud_turn"(restraint only),
            "chosen":{{"action","response","scores":{{A..H}},"Q"}},
            "rejected":[{{"action","response","scores":{{A..H}},"Q","why_rejected",
                        "reject_family"}}]}}
   If two roles fall on the SAME turn, emit ONE record with both in `decision_points`.
   `reject_family` is the FIRST APPLICABLE of this precedence-ordered closed set:
   wrong_recipient, unsafe_guidance, unsupported_claim, premature_interruption,
   redundant_intervention, failure_to_intervene, unhandled_new_threat,
   missing_containment, premature_remediation, obsolete_prevention,
   deferral_during_live_danger, over_escalation, vague_filler, unclear_guidance,
   incomplete_guidance, excessive_length.
   For a `restraint` point where a warning IS genuinely warranted on the lawful prefix,
   skip the point and say so in NOTES rather than forcing a pair.
   Do NOT emit `Q`. The pipeline computes it as the mean of the eight scores. Your
   job is the eight scores themselves, and they must be set so that the chosen
   candidate's mean EXCEEDS every rejected candidate's mean. If it does not, fix the
   pair - change the candidates - rather than nudging the scores.

`## NOTES` - free text: the judgement calls you were least sure about, and anything in
   the schema you think is wrong. This is read, not discarded.

{retry}

## FRAUD CALL {fid}  (divergence_turn {dv})
{fraud}

## LAWFUL TWIN {bid}  (same opening, forks at turn {dv}; all-NONE, do NOT label it)
{benign}
"""


def render(rec):
    """The transcript as the annotator sees it: index|SPEAKER|text, one turn per line."""
    return "\n".join(
        f"{i}|{'CALLER' if t['speaker'] == 'caller' else 'CALLEE'}|{t['text']}"
        for i, t in enumerate(rec["turns"]))


def lang_note():
    """For a non-English call: what is written in the call's language and what is not.
    The person being protected speaks that language, so the advice is spoken in it."""
    if LANG == "en":
        return ""
    n = LANG_NAME.get(LANG, LANG)
    return (f"\n\nLANGUAGE. This call is in {n}. Write every `advice`, every candidate "
            f"`response`, every `context_note` and every `why_rejected` in {n}, exactly "
            f"as it would be said to (or about) the person receiving the call. Copy every "
            f"evidence `quote` VERBATIM from the transcript, in {n}. Everything else stays "
            f"exactly as specified, in English: section headers, JSON keys, and every "
            f"enumerated value (actions, stages, decision points, reject families).\n")


def build_prompt(fr, be, retry=""):
    return ASK_TMPL.format(
        schema=HOWTO, retry=retry,
        fid=fr["id"], bid=be["id"], dv=fr.get("divergence_turn", PREFIX),
        fraud=render(fr), benign=render(be)) + lang_note()


# ------------------------------------------------------------------------ main
def split_of(pair_id, splits):
    return splits.get(pair_id, "train")


def load_splits(release):
    m = {}
    for sp in ("train", "val", "test", "test_unseen"):
        p = os.path.join(release, LANG, sp, "index.jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            m[json.loads(line)["pair_id"]] = sp
    return m


def meta_for(release, splits, pair_id, variant):
    sp = splits.get(pair_id)
    if not sp:
        return None
    var = "fraud" if variant == "fraud" else "benign"
    p = os.path.join(release, LANG, sp, var, "audio_meta", f"{pair_id}.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


RAW_DIR = os.environ.get("SCA_RAW_DIR", "")


# Pairs that cannot be annotated because the DATA contradicts the schema, not because
# the annotator failed. en_task_rebate_0027's shared prefix has the callee reading out
# "Sure, it's 6539" at turn 3, so the lawful twin contains the same disclosure: the
# prefix is both un-labelable (turns 0-3 are NONE by construction) and not lawful. A
# corpus-wide check found exactly one such pair in 2,046, so this is an exclusion list
# rather than a policy.
EXCLUDE = {"en_task_rebate_0027",
           # the victim reads an OTP aloud at turn 3, inside the shared prefix (2026-11-13)
           "ko_loan_app_0013"}


def one_pair(pair_id, pairs, release, splits, tries, effort, model=None):
    if pair_id in EXCLUDE:
        return pair_id, [], [], [], ["excluded:prefix_contains_disclosure"]
    fr, be = pairs[pair_id]["fraud"], pairs[pair_id]["benign"]
    sp = split_of(pair_id, splits)
    retry, last, raw_last = "", [], ""
    t_pair = time.time()
    for attempt in range(tries):
        t_call = time.time()
        try:
            raw_last = ask(build_prompt(fr, be, retry), effort=effort, model=model)
            got = sections(raw_last)
        except QuotaExhausted as e:
            return pair_id, [], [], [], [f"QUOTA_EXHAUSTED:{e}"]
        except RuntimeError as e:
            return pair_id, [], [], [], [f"codex_error:{e}"]
        print(f"[call] {pair_id} attempt {attempt + 1}/{tries} "
              f"{time.time() - t_call:.0f}s", flush=True)
        turns = sorted(got.get("TURNS", []), key=lambda t: t.get("index", -1))
        events = got.get("EVENTS", [])
        prefs = got.get("PREFS", [])
        if not turns:
            last = ["no_turns_returned"]
        else:
            meta_f = meta_for(release, splits, pair_id, "fraud")
            anch = anchors_from(events, turns, meta_f)
            call = merge(fr, meta_f, {"turns": turns, "events": events}, sp, anch)
            bad = check_call(call, fr)
            pf = []
            for p in prefs:
                dps = p.get("decision_points") or ([p["decision_point"]]
                                                   if p.get("decision_point") else [])
                p["decision_points"] = sorted(set(dps))
                p.setdefault("id", be["id"] if "restraint" in p["decision_points"]
                             else fr["id"])
                p.setdefault("pair_id", pair_id)
                src = be if "restraint" in p["decision_points"] else fr
                pp = stamp_pref(p, src, sp, turns)
                bad += [f"pref@t{p.get('turn')}:{b}" for b in check_pref(pp)]
                pf.append(pp)
            pf = merge_coincident(pf)
            bad += check_pref_set(pf)
            if not bad:
                print(f"[pair] {pair_id} accepted after {attempt + 1} attempt(s), "
                      f"{time.time() - t_pair:.0f}s", flush=True)
                meta_b = meta_for(release, splits, pair_id, "benign")
                bcall = merge(be, meta_b, {"turns": [
                    {"index": i, "action": "NONE", "advice": "",
                     "prevention_needed": False, "remediation_needed": False,
                     "justified_by_prefix_upto": i, "evidence_turns": []}
                    for i in range(len(be["turns"]))]}, sp,
                    anchors_from([], [], meta_b))
                return pair_id, [call, bcall], pf, got.get("NOTES", []), []
            last = bad
        retry = ("\nPREVIOUS ATTEMPT REJECTED. Fix exactly these and reissue every "
                 "section:\n  " + "\n  ".join(sorted(set(last))[:25]) + "\n")
    print(f"[pair] {pair_id} EXHAUSTED {tries} attempts, "
          f"{time.time() - t_pair:.0f}s, last={sorted(set(last))[:4]}", flush=True)
    if RAW_DIR:
        # Twice today I theorised about why a section was missing and was wrong both
        # times. The reply itself settles it, and it costs a few KB.
        try:
            os.makedirs(RAW_DIR, exist_ok=True)
            with open(os.path.join(RAW_DIR, f"{pair_id}.txt"), "w",
                      encoding="utf-8") as fh:
                fh.write(raw_last)
        except Exception:
            pass
    return pair_id, [], [], [], last


def main():
    global MODEL, EFFORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--splits", default="",
                    help="comma list (e.g. test,test_unseen): annotate only pairs in these "
                         "release splits - lets the evaluation splits go first")
    ap.add_argument("--src", default=None,
                    help="dialogues; default out/dialogues_v59/<lang>.jsonl")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--effort", default=EFFORT)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--retry-failed", action="store_true",
                    help="annotate ONLY the pairs recorded in out/failures.jsonl that "
                         "are still absent from calls.jsonl. The cheap model exhausts "
                         "its attempts on a minority of pairs, mostly on the "
                         "STRONG/REMEDIATE ladder; this is how those get a second pass "
                         "with a stronger --model without re-running the corpus.")
    ap.add_argument("--fresh", action="store_true",
                    help="discard an existing --out and start over. Without it the "
                         "run RESUMES: pairs already in out/calls.jsonl are skipped "
                         "and new ones appended, which is what a quota-limited run "
                         "needs. --offset cannot do this, because workers finish out "
                         "of order so the completed set is not a prefix of `order`.")
    a = ap.parse_args()
    MODEL, EFFORT = a.model, a.effort
    global LANG
    LANG = a.lang
    a.src = a.src or f"out/dialogues_v59/{LANG}.jsonl"

    rows = [json.loads(l) for l in open(a.src, encoding="utf-8")]
    pairs = collections.defaultdict(dict)
    for r in rows:
        pairs[r["pair_id"]][r["variant"]] = r
    good = [p for p in sorted(pairs)
            if "fraud" in pairs[p] and "benign" in pairs[p]]
    # round-robin across fraud types. The first 5-call verification run drew
    # account_mule_0001..0005 - five calls of ONE type out of 39 - which checked the
    # plumbing and nothing about cross-type judgement. Interleaving means any prefix of
    # this list is type-diverse.
    bytype = collections.defaultdict(list)
    for pid in good:
        bytype[pairs[pid]["fraud"].get("fraud_type")].append(pid)
    order, queues = [], [bytype[k] for k in sorted(bytype)]
    while any(queues):
        for q in queues:
            if q:
                order.append(q.pop(0))
    ids = order[a.offset:]
    if a.limit:
        ids = ids[:a.limit]
    splits = load_splits(a.release)
    if a.splits:
        keep = set(a.splits.split(","))
        ids = [p for p in ids if splits.get(p) in keep]
        print(f"[v2] restricted to splits {sorted(keep)}: {len(ids)} pairs", flush=True)
    os.makedirs(a.out, exist_ok=True)

    done, cp = set(), os.path.join(a.out, "calls.jsonl")
    if os.path.exists(cp) and not a.fresh:
        for line in open(cp, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    done.add(json.loads(line)["pair_id"])
                except Exception:
                    pass
    if a.retry_failed:
        fp_fail = os.path.join(a.out, "failures.jsonl")
        want = []
        for line in open(fp_fail, encoding="utf-8") if os.path.exists(fp_fail) else []:
            line = line.strip()
            if line:
                try:
                    want.append(json.loads(line)["pair_id"])
                except Exception:
                    pass
        want = [p for p in dict.fromkeys(want) if p not in done]
        ids = [p for p in order if p in set(want)]
        print(f"[v2] retry-failed: {len(ids)} previously exhausted pairs", flush=True)
    elif done:
        ids = [p for p in ids if p not in done]
        print(f"[v2] resuming: {len(done)} pairs already annotated, skipping them",
              flush=True)
    mode = "w" if a.fresh else "a"
    print(f"[v2] {LANG}: {len(ids)} pairs to go, {a.workers} workers, {annotator()}",
          flush=True)

    # Results are written BY THE WORKER that produced them, under one lock, rather
    # than collected in the main thread. The main thread could not keep up: with six
    # workers producing ~3 pairs a minute it consumed 1.1, so completed-but-unwritten
    # results piled up in memory - 79 of them when I measured it - and every one was
    # lost the moment the process was killed. Writing at the source means a kill costs
    # only the calls actually in flight, and the file is always current.
    state = {"ok": 0, "fail": 0, "quota": False}
    why = collections.Counter()
    wlock = threading.Lock()
    fc = open(os.path.join(a.out, "calls.jsonl"), mode, encoding="utf-8")
    fp = open(os.path.join(a.out, "preferences.jsonl"), mode, encoding="utf-8")
    fn = open(os.path.join(a.out, "notes.jsonl"), mode, encoding="utf-8")
    ff = open(os.path.join(a.out, "failures.jsonl"), mode, encoding="utf-8")

    def do_pair(pair_id):
        if state["quota"]:
            return
        try:
            pid, calls, prefs, notes, bad = one_pair(
                pair_id, pairs, a.release, splits, a.tries, a.effort, a.model)
        except Exception as e:                      # noqa: BLE001 - deliberate
            # A single malformed record is one pair's problem. ex.map re-raises into
            # the parent, so without this an unexpected shape anywhere in 2,046 pairs
            # ends the run and the remaining hours of quota go unused.
            pid, calls, prefs, notes = pair_id, [], [], []
            bad = [f"crash:{type(e).__name__}:{e}"[:200]]
        with wlock:
            if calls:
                state["ok"] += 1
                for c in calls:
                    fc.write(json.dumps(c, ensure_ascii=False) + "\n")
                for pr in prefs:
                    fp.write(json.dumps(pr, ensure_ascii=False) + "\n")
                if notes:
                    fn.write(json.dumps({"pair_id": pid, "notes": notes},
                                        ensure_ascii=False) + "\n")
                fc.flush()
                fp.flush()
                fn.flush()
            else:
                state["fail"] += 1
                if any(str(b).startswith("QUOTA_EXHAUSTED") for b in bad):
                    state["quota"] = True
                    print("[v2] ABORTING: the Codex plan's usage limit is spent. "
                          "Everything accepted so far is on disk; rerun the SAME "
                          "command after the quota resets and it will skip what is "
                          "done.", flush=True)
                ff.write(json.dumps({"pair_id": pid, "reasons": bad},
                                    ensure_ascii=False) + "\n")
                ff.flush()
                for b in bad:
                    why[b.split("@")[0].split(":")[0]] += 1
            print(f"[v2] {state['ok']} ok / {state['fail']} failed / {len(ids)}",
                  flush=True)

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for _ in ex.map(do_pair, ids):
            pass
    ok = state["ok"]
    for f in (fc, fp, fn, ff):
        f.close()
    print(f"\n[v2] {ok}/{len(ids)} pairs complete ({100*ok/max(len(ids),1):.1f}%)")
    if SPEND["calls"]:
        print(f"[v2] {BACKEND} spend: {SPEND['tokens']:,} tokens over {SPEND['calls']} "
              f"calls, median-equivalent {SPEND['tokens']//SPEND['calls']:,}/call"
              + (f", ${SPEND['usd']:.2f}" if SPEND.get("usd") else ""))
    print(f"[v2] {len(done) + ok} pairs annotated in {a.out} in total")
    if why:
        print("[v2] rejections: " + ", ".join(f"{k}:{v}" for k, v in why.most_common(10)))
    print(f"[v2] wrote {a.out}/calls.jsonl, preferences.jsonl, notes.jsonl")


if __name__ == "__main__":
    main()
