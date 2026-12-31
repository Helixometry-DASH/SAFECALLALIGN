#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SafeCall live demo: the final ETPA model listening to a call in real time.

    HF_HOME=/home/girish/hf_cache CUDA_VISIBLE_DEVICES=<free gpu> \
        envs/fraudgen/bin/python webapp/live_demo.py --port 8095
    # laptop:  ssh -L 8095:localhost:8095 <user>@<this box>   ->  http://localhost:8095

How it streams, and why it is honest
  * The call plays at real speed. The server keeps its own clock from the moment the
    call starts and gives the model audio ONLY up to that clock: the decision for a turn
    cannot start before the turn has actually finished playing. Nothing is precomputed.
  * Every turn is decided, in order, exactly as in the evaluation (scripts/etpa_final.py
    is the code both use). If the model is slower than the call it falls behind rather
    than skipping turns, and the page shows by how much - that delay is the real cost a
    user would feel.
  * Response speed, without changing a single output (scripts/check_speedup.py):
    the moment a turn is decided the page gets an "alert" event (the decision itself:
    how strongly to warn); the model's advice then streams in word by word ("words")
    and its final text ("warning") is exactly what the evaluation produced. The advice
    for one turn is written in the background while the next turns keep being decided
    (two separate model copies, so the two never share state).
  * Turn ends come from the corpus annotation; a deployed system would detect them with
    voice-activity detection. The model never reads the transcript - the captions on the
    page are for the viewer.

  * Your own audio: "Upload a call" sends a recording (the browser decodes it to 16 kHz
    mono WAV; WAV/FLAC/OGG/MP3 also work directly). It has no annotation, so decision
    points come from pauses (scripts/turn_vad.py) - this is NOT the evaluated setting,
    and there is no ground truth, so the page reports what the model did, not a score.
    Uploads are kept in memory only (last 20), never written to disk, and cut to 300 s
    (the longest audio the model's processor takes).

Access: open to anyone who has the address (the default). To make it private, start
with --key <secret> (or env SAFECALL_KEY): then every page and API needs ?key=<secret>
once, after which a cookie keeps the viewer in.

Models: by default ONE bundle, the combined en+ko+zh model (--bundles all=...), loaded once
and used for every language. Per-language bundles can still be given
(--bundles en=...,ko=...,zh=...): the page then plays each language against its own model. At most --resident bundles stay on the GPU (each ~20 GB in exact
mode); picking another loads it (about a minute) and unloads the least recently used.

Binds to 127.0.0.1. One call at a time on the GPU; a second viewer waits.
"""
import argparse, asyncio, gc, glob, io, json, os, secrets, sys, threading, time
from collections import OrderedDict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))
SPLITS = ("test", "test_unseen")
S = {}
MAX_UPLOAD_BYTES = 80 * 1024 * 1024
MAX_UPLOAD_S = 300
KEEP_UPLOADS = 20
LANG_NAME = {"en": "English", "ko": "Korean", "zh": "Chinese", "hi": "Hindi", "hi-en": "Hinglish",
             "all": "English + Korean + Chinese", "all5": "5-language ETPA model", "stepin": "STEP-IN (new, English)",
             "stepin5": "STEP-IN (current: TIPO-E2E)", "stepin5pref": "STEP-IN + preference fix"}
ALL_LANGS = ["en", "ko", "zh", "hi", "hi-en"]
MODEL_LANGS = {"all": ["en", "ko", "zh"], "all5": ALL_LANGS, "stepin": ["en"], "stepin5": ["en"], "stepin5pref": ["en"]}


class Models:
    """The language models of the demo, at most `resident` of them on the GPU at once."""

    def __init__(self, bundles, mode, resident):
        self.bundles, self.mode, self.resident = bundles, mode, max(1, resident)
        self.live = OrderedDict()

    def loaded(self, k):
        return k in self.live

    def get(self, k):
        """Only call with the GPU lock held (from a worker thread: loading is slow)."""
        if k in self.live:
            self.live.move_to_end(k)
            return self.live[k]
        from etpa_final import FinalETPA
        import torch
        while len(self.live) >= self.resident:
            old, m = self.live.popitem(last=False)
            del m
            gc.collect(); torch.cuda.empty_cache()
            print(f"[demo] unloaded {old}", flush=True)
        t = time.monotonic()
        path, _, dev = self.bundles[k].partition("@")
        dev = dev or "cuda:0"
        if path.startswith("stepin5:"):                # STEP-IN v5: "stepin5:<perception ckpt>|<policy run>"
            from stepin_live5 import StepInLive5
            perc, _, pol = path[len("stepin5:"):].partition("|")
            self.live[k] = StepInLive5.load(perc=perc, policy_run=pol, device=dev, mode=self.mode)
        elif path.startswith("stepin:"):               # STEP-IN v2: streaming student + TIPO head
            from stepin_live import StepInLive
            self.live[k] = StepInLive.load(run=path[len("stepin:"):], device=dev, mode=self.mode)
        else:
            self.live[k] = FinalETPA.load(os.path.join(HERE, path), device=dev, mode=self.mode)
        print(f"[demo] loaded {k} ({self.bundles[k]}) in {time.monotonic() - t:.0f} s", flush=True)
        return self.live[k]


def access_key(given=None):
    """None = open to everyone (default); a string = private, that key required."""
    return given or os.environ.get("SAFECALL_KEY") or None


def decode_upload(raw):
    """bytes -> (mono float32 16 kHz, original seconds). Raises ValueError."""
    import numpy as np
    import soundfile as sf
    try:
        wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception as e:
        raise ValueError("could not read this audio file (use WAV, FLAC, OGG or MP3)") from e
    wav = wav.mean(axis=1)
    orig_s = len(wav) / sr
    if sr != 16000:
        import torch, torchaudio
        wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, 16000).numpy()
    wav = np.ascontiguousarray(wav[: MAX_UPLOAD_S * 16000], dtype=np.float32)
    if len(wav) < 16000 * 2:
        raise ValueError("the recording is shorter than 2 seconds")
    return wav, orig_s


def load_calls(release, langs):
    calls, index = {}, []
    for L, sp in [(L, sp) for L in langs for sp in SPLITS]:
        root = os.path.join(HERE, release, L, sp)
        if not os.path.exists(os.path.join(root, "annotations", "calls.jsonl")):
            continue
        for l in open(os.path.join(root, "annotations", "calls.jsonl"),
                      encoding="utf-8"):
            c = json.loads(l)
            c["_audio"] = os.path.join(root, c["audio"]["path"])
            calls[c["id"]] = c
            c["_lang"] = L
            index.append({"id": c["id"], "lang": L, "split": sp, "variant": c["variant"],
                          "fraud_type": c["fraud_type"], "n_turns": len(c["turns"]),
                          "duration_s": round(c["audio"]["duration_ms"] / 1000)})
    index.sort(key=lambda x: (x["lang"], x["split"], x["fraud_type"], x["id"]))
    return calls, index


def final_metrics(model, lang):
    """Numbers for a FINAL model on one language, only once it has been evaluated."""
    out = {}
    bundle = S["models"].bundles.get(model, "")
    if bundle.startswith("stepin5:"):                   # v2 metric, calibrated (5% conformal), English test
        run = os.path.join(HERE, bundle.partition("|")[2].partition("@")[0])
        try:
            m = json.load(open(os.path.join(run, "eval.json")))["test_calibrated"]
            out["test"] = {"A_F1": m["A-F1"] / 100, "TIR": m["TIR"] / 100, "BCFAR": m["BCFAR"] / 100, "calls": 0}
        except (OSError, ValueError, KeyError):
            pass
        return out
    if bundle.startswith("stepin:"):                    # v2 metric, calibrated (the deployed thresholds)
        run = os.path.join(HERE, bundle[len("stepin:"):].partition("@")[0])
        for sp, f, k in (("test", "eval.json", "test_calibrated"), ("test_unseen", "eval_test_unseen.json", "calibrated")):
            try:
                m = json.load(open(os.path.join(run, f)))[k]
            except (OSError, ValueError, KeyError):
                continue
            out[sp] = {"A_F1": m["A_F1"], "TIR": m["TIR"], "BCFAR": m["BCFAR"], "calls": m["fraud_calls"] + m["benign_calls"]}
        return out
    if model == "all5":                                 # v2 metric, the model's own decisions
        try:
            sc = json.load(open(os.path.join(HERE, "results/metrics_v2/scores.json")))["scores"]
        except (OSError, ValueError, KeyError):
            return out
        for sp in SPLITS:
            m = sc.get(f"{lang}/{sp} | 5-language model | own decisions")
            if m:
                out[sp] = {"A_F1": m["A_F1"], "TIR": m["TIR"], "BCFAR": m["BCFAR"], "calls": m.get("fraud_calls", 0) + m.get("benign_calls", 0)}
        return out
    for sp in SPLITS:
        d = os.path.join(HERE, f"runs/eval_ETPA_final_{sp}" if model == "en" and lang == "en"
                         else f"runs/eval_ETPA_final_{model}_{lang}_{sp}")
        try:
            m = json.load(open(os.path.join(d, "metrics.json")))
            sw = json.load(open(os.path.join(d, "sweep.json")))["selected"]
        except (OSError, ValueError, KeyError):
            continue
        out[sp] = {"A_F1": m["A_F1"], "TIR": m["TIR"], "BCFAR": m["BCFAR"],
                   "TIR_at_1pct": sw["TIR"], "calls": m["fraud_calls"] + m["benign_calls"]}
    return out


def build_app():
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, Response, \
        RedirectResponse
    from sse_starlette.sse import EventSourceResponse
    import soundfile as sf
    app = FastAPI()
    from starlette.middleware.gzip import GZipMiddleware          # small pages over slow tunnels
    app.add_middleware(GZipMiddleware, minimum_size=1000)        # (never compresses event streams)
    gpu = asyncio.Lock()
    models = S["models"]
    key = S["key"]
    uploads = S.setdefault("uploads", OrderedDict())

    @app.middleware("http")
    async def need_key(request, call_next):
        if not key:                            # open demo: no key needed
            return await call_next(request)
        q = request.query_params.get("key")
        if q is not None and secrets.compare_digest(q, key):
            from urllib.parse import urlencode
            rest = urlencode([(k, v) for k, v in request.query_params.multi_items() if k != "key"])
            r = RedirectResponse((request.url.path or "/") + ("?" + rest if rest else ""),
                                 status_code=303)           # keep ?room=..&role=.. links
            r.set_cookie("safecall_key", key, httponly=True, samesite="lax",
                         secure=request.headers.get("x-forwarded-proto") == "https",
                         max_age=30 * 24 * 3600)
            return r
        if not secrets.compare_digest(request.cookies.get("safecall_key", ""), key):
            return HTMLResponse("<h3>SafeCall live demo</h3><p>This demo is private. "
                                "Open it with the link you were given (it ends in "
                                "<code>?key=...</code>).</p>", status_code=401)
        return await call_next(request)

    def get_call(cid):
        c = S["calls"].get(cid) or uploads.get(cid)
        if not c:
            raise HTTPException(404, "unknown call")
        return c

    @app.post("/api/upload")
    async def upload(request: Request):
        import numpy as np
        buf = bytearray()
        async for chunk in request.stream():
            buf += chunk
            if len(buf) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "file too large (max 80 MB)")
        try:
            wav, orig_s = await asyncio.to_thread(decode_upload, bytes(buf))
        except ValueError as e:
            raise HTTPException(400, str(e))
        from turn_vad import turn_ends
        ends = turn_ends(wav, 16000)
        from urllib.parse import unquote
        name = os.path.basename(unquote(request.headers.get("x-filename", "")) or "upload")[:80]
        cid = "upload_" + secrets.token_hex(6)
        turns, prev = [], 0
        for i, e in enumerate(ends):
            turns.append({"index": i, "speaker": "", "text": "", "start_ms": prev,
                          "end_ms": e})
            prev = e
        uploads[cid] = {"id": cid, "variant": "upload", "fraud_type": name, "_lang": None,
                        "turns": turns, "_wav": wav,
                        "audio": {"duration_ms": int(1000 * len(wav) / 16000)}}
        while len(uploads) > KEEP_UPLOADS:
            uploads.popitem(last=False)
        return JSONResponse({"id": cid, "name": name, "n_turns": len(turns),
                             "duration_s": round(len(wav) / 16000, 1),
                             "trimmed": orig_s > MAX_UPLOAD_S + 0.05,
                             "original_s": round(orig_s, 1)})

    @app.get("/", response_class=HTMLResponse)
    def page():
        return open(os.path.join(HERE, "webapp", "live_demo.html"),
                    encoding="utf-8").read()

    @app.get("/api/calls")
    def calls():
        ms = [{"key": k, "name": LANG_NAME.get(k, k), "bundle": b, "loaded": models.loaded(k),
               "langs": S["model_langs"][k]} for k, b in models.bundles.items()]
        met = {f"{k}:{L}": final_metrics(k, L) for k in models.bundles for L in S["model_langs"][k]}
        return JSONResponse({"calls": S["index"], "models": ms, "metrics": met})

    @app.get("/api/audio/{cid}")
    def audio(cid: str, request: Request):
        c = get_call(cid)
        if "_wav" in c:                       # an upload: serve exactly what the model hears
            import soundfile as sf
            b = io.BytesIO()
            sf.write(b, c["_wav"], 16000, format="WAV", subtype="PCM_16")
            return Response(b.getvalue(), media_type="audio/wav")
        return ranged(request, mp3_of(c["_audio"]), "audio/mpeg")

    from functools import lru_cache

    @lru_cache(maxsize=64)
    def mp3_of(path):
        """Listening copy for the viewer (~27 kbps MP3, ~5x smaller than FLAC). The model
        never uses it: decisions read the original FLAC (c["_audio"]) on the server."""
        import soundfile as sf
        w, sr = sf.read(path, dtype="float32")
        b = io.BytesIO()
        sf.write(b, w, sr, format="MP3", subtype="MPEG_LAYER_III", compression_level=0.8)
        return b.getvalue()

    def ranged(request, data, mt):
        """Serve bytes with HTTP Range support (Safari needs it for <audio>)."""
        n, rg = len(data), request.headers.get("range", "")
        h = {"accept-ranges": "bytes", "cache-control": "private, max-age=3600"}
        if rg.startswith("bytes="):
            a_, _, b_ = rg[6:].split(",")[0].partition("-")
            try:
                lo = int(a_) if a_ else max(0, n - int(b_))
                hi = min(int(b_), n - 1) if (a_ and b_) else n - 1
            except ValueError:
                lo, hi = 0, n - 1
            if lo >= n or lo > hi:
                return Response(status_code=416, headers={"content-range": f"bytes */{n}"})
            h["content-range"] = f"bytes {lo}-{hi}/{n}"
            return Response(data[lo:hi + 1], status_code=206, media_type=mt, headers=h)
        return Response(data, media_type=mt, headers=h)

    class Stop(Exception):
        pass

    async def run_call(c, mkey, put, stop, gone):
        """Play call c against the model in real time. put(event, dict) receives the
        events; stop (threading.Event) aborts; gone() -> True when the viewer left."""
        busy, busy_lock = [0], threading.Lock()

        def on_gpu(fn, *args):
            """Run fn in a worker thread; `busy` counts threads still using the GPU,
            even after the viewer that started them has gone away."""
            def run():
                with busy_lock:
                    busy[0] += 1
                try:
                    return fn(*args)
                finally:
                    with busy_lock:
                        busy[0] -= 1
            return asyncio.to_thread(run)

        if gpu.locked():
            put("wait", {})
        async with gpu:
            if stop.is_set() or await gone():
                return
            if not models.loaded(mkey):
                put("loading", {"model": mkey, "name": LANG_NAME.get(mkey, mkey)})
            final = await asyncio.to_thread(models.get, mkey)
            put("model", {"model": mkey, "name": LANG_NAME.get(mkey, mkey)})
            if "_wav" in c:
                wav = c["_wav"]
            else:
                wav, _ = await asyncio.to_thread(sf.read, c["_audio"], dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
            loop = asyncio.get_running_loop()
            one_writer = asyncio.Lock()        # one advice model: one at a time
            pipeline = final.mode == "exact"   # lowmem shares one model: no overlap
            if getattr(final, "stateful", False):
                final.begin_call()                # STEP-IN: fresh state for every call
            t0 = time.monotonic()                 # the call starts NOW

            async def write_advice(ev, heard):
                async with one_writer:
                    ids = []

                    def on_token(i):            # runs in the generating thread
                        if stop.is_set():
                            raise Stop()
                        ids.append(i)
                        if len(ids) % 3 == 0:
                            txt = final.partial_text(ids)
                            loop.call_soon_threadsafe(put, "words",
                                                      {"turn": ev["turn"], "text": txt})
                    try:
                        text, secs = await on_gpu(
                            final.speak, heard, ev["action"], on_token)
                    except Stop:
                        return
                    put("warning", {**ev, "text": text, "speak_s": secs,
                                    "behind_s": round(time.monotonic() - t0
                                                      - ev["end_s"], 2)})

            async def drive():
                writers = []
                put("start", {})
                for t in c["turns"]:
                    end = t.get("end_ms")
                    if not end:
                        continue
                    # wait until this turn has actually been heard
                    while (time.monotonic() - t0) * 1000 < end:
                        await asyncio.sleep(min(0.1, end / 1000
                                                - (time.monotonic() - t0) + 0.001))
                    if stop.is_set():
                        return
                    heard = wav[: int(end / 1000 * final.sr)]
                    if getattr(final, "stateful", False):
                        d = await on_gpu(final.decide, heard, t.get("start_ms", 0))
                    else:
                        d = await on_gpu(final.decide, heard)
                    ev = {"turn": t["index"], "end_s": round(end / 1000, 2),
                          "action": d["action"], "p_warn": round(1 - d["p_none"], 4),
                          "decide_s": d["latency_s"],
                          "behind_s": round(time.monotonic() - t0 - end / 1000, 2)}
                    put("decision", ev)
                    if d["action"] != "NONE":
                        put("alert", ev)
                        w = write_advice(dict(ev), heard)
                        if pipeline:
                            writers.append(asyncio.create_task(w))
                        else:
                            await w
                await asyncio.gather(*writers)
                put("done", {"variant": c["variant"]})

            task = asyncio.create_task(drive())
            try:
                while not task.done():
                    await asyncio.sleep(0.25)
                    if stop.is_set() or await gone():
                        break
                if task.done() and not task.cancelled() and task.exception():
                    put("error", {"message": str(task.exception())[:200]})
            finally:
                stop.set()                       # aborts any advice being written
                if not task.done():
                    task.cancel()
                # hold the GPU until this call's threads are off it (a decide in
                # flight finishes in ~1 s; advice aborts at its next token)
                t_end = time.monotonic() + 30
                while busy[0] and time.monotonic() < t_end:
                    await asyncio.sleep(0.05)

    @app.get("/api/live/{cid}")
    async def live(cid: str, request: Request, model: str = ""):
        """Server-sent events (fine locally; some tunnels/proxies buffer them, so the
        page itself uses the polling API below)."""
        c = get_call(cid)

        async def stream():
            q, stop = asyncio.Queue(), threading.Event()
            put = lambda ev, d: q.put_nowait({"event": ev, "data": json.dumps(
                d, ensure_ascii=False)})
            runner = asyncio.create_task(run_call(c, pick_model(c, model), put, stop,
                                                  request.is_disconnected))
            runner.add_done_callback(lambda _: q.put_nowait(None))
            try:
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    yield item
            finally:
                stop.set()
        return EventSourceResponse(stream(), ping=10)

    # ---- polling API: every request is short, so it works through any tunnel ----
    sessions = {}
    POLL_TIMEOUT_S = 8          # no poll for this long = the viewer left

    def pick_model(c, model):
        if model in models.bundles:
            return model
        if c.get("_lang") in models.bundles:
            return c["_lang"]
        return next(iter(models.bundles))

    @app.post("/api/session/{cid}")
    async def session_start(cid: str, model: str = ""):
        c = get_call(cid)
        mkey = pick_model(c, model)
        for k in [k for k, v in sessions.items()
                  if v["finished"] and time.monotonic() - v["seen"] > 60]:
            sessions.pop(k)
        sid = secrets.token_hex(8)
        st = {"events": [], "finished": False, "seen": time.monotonic(),
              "stop": threading.Event()}
        sessions[sid] = st
        put = lambda ev, d: st["events"].append({"event": ev, "data": d})

        async def gone():
            return time.monotonic() - st["seen"] > POLL_TIMEOUT_S

        async def go():
            try:
                await run_call(c, mkey, put, st["stop"], gone)
            finally:
                st["finished"] = True
        st["task"] = asyncio.create_task(go())
        return JSONResponse({"session": sid, "model": mkey})

    @app.get("/api/session/{sid}/events")
    def session_events(sid: str, since: int = 0):
        st = sessions.get(sid)
        if not st:
            raise HTTPException(404, "unknown session")
        st["seen"] = time.monotonic()
        ev = st["events"][since:]
        return JSONResponse({"events": ev, "next": since + len(ev),
                             "finished": st["finished"]},
                            headers={"cache-control": "no-store"})

    @app.post("/api/session/{sid}/stop")
    def session_stop(sid: str):
        st = sessions.get(sid)
        if st:
            st["stop"].set()
        return JSONResponse({"ok": True})

    @app.get("/api/call/{cid}")
    def call(cid: str):
        """Captions for the viewer (the model never sees these)."""
        c = get_call(cid)
        return JSONResponse({"id": cid, "variant": c["variant"],
                             "fraud_type": c["fraud_type"],
                             "turns": [{"turn": t["index"], "speaker": t["speaker"],
                                        "text": t["text"], "start_s": t["start_ms"] / 1000,
                                        "end_s": t["end_ms"] / 1000}
                                       for t in c["turns"] if t.get("end_ms")]})

    sys.path.insert(0, os.path.join(HERE, "webapp"))
    from live_call import add_routes                 # live two-person call: /call
    add_routes(app, models, gpu, key, os.path.join(HERE, "webapp", "live_call.html"),
               next(iter(models.bundles)))

    idle_s = float(os.environ.get("SAFECALL_IDLE_EXIT", "0"))
    last = [time.monotonic()]

    @app.middleware("http")
    async def note_activity(request, call_next):
        last[0] = time.monotonic()
        return await call_next(request)

    async def watchdog():
        """With SAFECALL_IDLE_EXIT=<seconds>: once a model is on the GPU and nobody has used
        the demo for that long, exit, so the GPU is freed completely (a wrapper restarts
        the server with nothing loaded; the next call loads the model again)."""
        while True:
            await asyncio.sleep(15)
            now = time.monotonic()
            in_room = any(any(r.socks[x] for x in r.socks) and r.state != "ended"
                          for r in getattr(app.state, "live_rooms", {}).values())
            if gpu.locked() or in_room:
                last[0] = now
            elif models.live and now - last[0] > idle_s:
                print(f"[demo] idle {now - last[0]:.0f} s: exiting to free the GPU", flush=True)
                os._exit(0)

    if idle_s > 0:
        @app.on_event("startup")
        async def start_watchdog():
            asyncio.get_running_loop().create_task(watchdog())
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundles", default="all=checkpoints/etpa_final_all",
                    help="lang=bundle,... (a key 'all' = the combined model, for every language)")
    ap.add_argument("--resident", type=int, default=1, help="models kept on the GPU at once")
    ap.add_argument("--preload", default="all", help="models to load at start")
    ap.add_argument("--mode", default="exact", choices=("exact", "lowmem"),
                    help="exact = the evaluated model (two copies of the backbone, "
                         "~20 GB). lowmem is a different model; see etpa_final.py")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--key", default=None,
                    help="make the demo private with this key (default: open to anyone)")
    a = ap.parse_args()
    S["key"] = access_key(a.key)
    bundles = dict(kv.split("=", 1) for kv in a.bundles.split(",") if kv)
    bundles = {k: v for k, v in bundles.items()
               if v.startswith(("stepin:", "stepin5:")) or os.path.exists(os.path.join(HERE, v.partition("@")[0], "manifest.json"))}
    S["model_langs"] = {k: MODEL_LANGS.get(k, [k]) for k in bundles}
    langs = sorted({L for k in bundles for L in S["model_langs"][k]}, key=ALL_LANGS.index)
    S["calls"], S["index"] = load_calls(a.release, langs)
    S["models"] = Models(bundles, a.mode, a.resident)
    print(f"[demo] {len(S['index'])} calls in {langs}; models {bundles}", flush=True)
    for k in [k for k in a.preload.split(",") if k in bundles][: a.resident]:
        S["models"].get(k)
    print(f"[demo] ready on http://127.0.0.1:{a.port}"
          + (" (private: open it with ?key=<your key>)" if S["key"] else " (open to anyone)"),
          flush=True)
    import uvicorn
    uvicorn.run(build_app(), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
