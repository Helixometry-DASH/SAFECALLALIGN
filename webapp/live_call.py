# -*- coding: utf-8 -*-
"""Live two-person call for the SafeCall demo (added to live_demo.py's app).

Two browsers join one room: the CALLER and the CALLEE (the person being protected);
an optional WATCH view (for an audience) hears both and sees everything. Each browser
streams its microphone to the server (16 kHz, 8-bit mu-law, 40 ms frames over a
WebSocket); the server relays each side to the other (and to watchers) and keeps both
tracks. The model hears the MIX of the two tracks, as in the corpus (mono call audio).

Decision points: the server knows who is talking (one track per person), so a turn
ends when its speaker has been silent for TURN_GAP_S, or when the other person takes
over. At each turn end the model decides on the call so far (FinalETPA.decide, the
same call as for recorded calls); a non-NONE action is sent at once to the callee
(and watchers) and the advice text (FinalETPA.speak) streams in after it. The caller
never sees warnings.

Limits: one live call (or recorded call) on the GPU at a time; a call ends at
MAX_CALL_S (the longest audio the model's processor takes). Audio is kept in memory
only and dropped when the room closes. Not the evaluated setting: real voices and
microphones, pause-based turn ends.
"""
import asyncio, json, secrets, threading, time

import numpy as np

SR = 16000
FRAME = 320                      # 20 ms energy frames
TURN_GAP_S = 0.7                 # silence that ends a turn
TAKEOVER_S = 0.25                # other person speaking this long (current one silent) ends it
MIN_TURN_SPEECH_S = 0.4          # shorter bursts are not turns
FORCE_EVERY_S = 15.0             # decide inside very long monologues too
MAX_CALL_S = 295.0
ROOM_TTL_S = 3600
ROLES = ("caller", "callee", "watch")
import re as _re
CODE_RE = _re.compile(r"^[0-9]{4,8}$")   # call codes people type (e.g. 1234): the room is made on first join
TAG = {"caller": 0, "callee": 1}

_MU = None


def mulaw_decode(b):
    """8-bit mu-law (G.711) bytes -> float32 in [-1, 1]."""
    global _MU
    if _MU is None:
        u = ~np.arange(256, dtype=np.uint8)
        sign = (u & 0x80) != 0
        exp = (u >> 4) & 0x07
        man = u & 0x0F
        mag = ((man.astype(np.int32) << 3) + 0x84) << exp
        val = (mag - 0x84).astype(np.float32) / 32768.0
        _MU = np.where(sign, -val, val).astype(np.float32)
    return _MU[np.frombuffer(b, dtype=np.uint8)]


class Track:
    """One person's audio, plus incremental speech detection on 20 ms frames."""

    def __init__(self):
        self.chunks, self.n = [], 0
        self.db = []                      # per-frame energy (dBFS)
        self._rest = np.zeros(0, np.float32)
        self.floor = -60.0

    def add(self, x):
        self.chunks.append(x)
        self.n += len(x)
        x = np.concatenate([self._rest, x])
        k = len(x) // FRAME
        if k:
            fr = x[: k * FRAME].reshape(k, FRAME).astype(np.float64)
            self.db.extend((10 * np.log10(np.mean(fr * fr, axis=1) + 1e-10)).tolist())
        self._rest = x[k * FRAME:]

    def speech(self, i):
        """Frame i is speech: clearly above this mic's own noise floor."""
        recent = self.db[max(0, i - 500): i + 1]
        if len(recent) > 50:
            self.floor = float(np.percentile(recent, 15))
        return self.db[i] > max(-50.0, self.floor + 12.0)

    def audio(self, n):
        a = np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float32)
        self.chunks = [a]
        if len(a) < n:
            a = np.concatenate([a, np.zeros(n - len(a), np.float32)])
        return a[:n]


class Room:
    def __init__(self, rid):
        self.id, self.created = rid, time.time()
        self.socks = {r: set() for r in ROLES}
        self.tracks = {"caller": Track(), "callee": Track()}
        self.t0 = None                    # set when both people are connected
        self.state = "waiting"            # waiting -> live -> ended
        self.events = []                  # everything the callee/watchers were shown
        self.turns = 0
        self.task = None
        self.stop = threading.Event()
        self.model = None                 # bundle key chosen when the room was made

    def both(self):
        return bool(self.socks["caller"]) and bool(self.socks["callee"])


def add_routes(app, models, gpu, key, html_path, model_key):
    from fastapi import HTTPException, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse, JSONResponse

    rooms = {}
    app.state.live_rooms = rooms          # the idle watchdog looks at these

    def prune():
        now = time.time()
        for rid in [r for r, x in rooms.items() if now - x.created > ROOM_TTL_S
                    and not any(x.socks.values())]:
            rooms.pop(rid, None)

    async def send(ws, obj):
        try:
            if isinstance(obj, (bytes, bytearray)):
                await ws.send_bytes(obj)
            else:
                await ws.send_text(json.dumps(obj, ensure_ascii=False))
        except Exception:
            pass

    async def tell(room, roles, ev, data):
        msg = {"event": ev, "data": data}
        if ev not in ("level",):
            room.events.append(msg)
        for r in roles:
            for ws in list(room.socks[r]):
                await send(ws, msg)

    async def status(room):
        st = {"state": room.state, "caller": bool(room.socks["caller"]),
              "callee": bool(room.socks["callee"]),
              "watchers": len(room.socks["watch"]),
              "elapsed_s": round(time.monotonic() - room.t0, 1) if room.t0 else 0,
              "max_s": MAX_CALL_S}
        for r in ROLES:
            for ws in list(room.socks[r]):
                await send(ws, {"event": "status", "data": st})

    async def run_room(room):
        """Wait for the GPU, then decide at every turn end until the call ends."""
        if gpu.locked():
            await tell(room, ROLES, "wait_gpu", {})
        async with gpu:
            if room.stop.is_set():
                room.state = "ended"
                await tell(room, ROLES, "ended", {"turns": 0})
                return
            mkey = room.model if room.model in models.bundles else model_key
            final = await asyncio.to_thread(models.get, mkey)
            stateful = getattr(final, "stateful", False)
            if stateful:
                final.begin_call()                # STEP-IN: fresh state (last action, turns since) for this call
            await tell(room, ROLES, "model", {"model": mkey})
            loop = asyncio.get_running_loop()
            one_writer = asyncio.Lock()
            pipeline = final.mode == "exact"
            busy = [0]
            writers = []

            def on_gpu(fn, *a):
                def run():
                    busy[0] += 1
                    try:
                        return fn(*a)
                    finally:
                        busy[0] -= 1
                return asyncio.to_thread(run)

            async def write_advice(ev, heard):
                async with one_writer:
                    if room.stop.is_set():
                        return
                    ids = []

                    def on_token(i):
                        if room.stop.is_set():
                            raise InterruptedError()
                        ids.append(i)
                        if len(ids) % 3 == 0:
                            txt = final.partial_text(ids)
                            asyncio.run_coroutine_threadsafe(
                                tell(room, ("callee", "watch"), "words",
                                     {"turn": ev["turn"], "text": txt}), loop)
                    try:
                        text, secs = await on_gpu(final.speak, heard, ev["action"], on_token)
                    except InterruptedError:
                        return
                    await tell(room, ("callee", "watch"), "warning",
                               {**ev, "text": text, "speak_s": secs})

            room.state = "live"
            room.t0 = time.monotonic()
            for t in room.tracks.values():      # the call starts now: drop pre-call audio
                t.chunks, t.n, t.db, t._rest = [], 0, [], np.zeros(0, np.float32)
            await tell(room, ROLES, "start", {"max_s": MAX_CALL_S})
            await status(room)

            cur, last = None, {"caller": -10 ** 9, "callee": -10 ** 9}
            run_other, turn_speech, turn_start, last_dec = 0, 0, 0, 0
            f = 0                                # next frame to examine
            last_status = 0.0
            try:
                while not room.stop.is_set():
                    await asyncio.sleep(0.05)
                    el = time.monotonic() - room.t0
                    if el > MAX_CALL_S:
                        await tell(room, ROLES, "notice",
                                   {"text": f"The call reached {int(MAX_CALL_S)} s, the longest "
                                            "audio the model takes, and was ended."})
                        break
                    if not room.both():
                        await tell(room, ROLES, "notice", {"text": "The other person left."})
                        break
                    if el - last_status > 1.0:
                        last_status = el
                        await status(room)
                    ready = min(len(room.tracks["caller"].db), len(room.tracks["callee"].db))
                    due = None
                    while f < ready and due is None:
                        sp = {r: room.tracks[r].speech(f) for r in TAG}
                        for r in TAG:
                            if sp[r]:
                                last[r] = f
                        if cur is None:
                            if sp["caller"] or sp["callee"]:
                                cur = "caller" if sp["caller"] >= sp["callee"] else "callee"
                                turn_speech, turn_start, run_other = 0, f, 0
                        else:
                            oth = "callee" if cur == "caller" else "caller"
                            turn_speech += sp[cur]
                            run_other = run_other + 1 if (sp[oth] and not sp[cur]) else 0
                            gap = (f - last[cur]) * FRAME / SR
                            long_turn = (f - turn_start) * FRAME / SR >= FORCE_EVERY_S
                            if (gap >= TURN_GAP_S or run_other * FRAME / SR >= TAKEOVER_S
                                    or long_turn):
                                if turn_speech * FRAME / SR >= MIN_TURN_SPEECH_S:
                                    due = (cur, f, turn_start)
                                if long_turn and gap < TURN_GAP_S and not run_other:
                                    turn_speech, turn_start = 0, f      # same speaker goes on
                                else:
                                    cur = oth if sp[oth] else None
                                    turn_speech, turn_start, run_other = 0, f, 0
                        f += 1
                    if due is None:
                        continue
                    speaker, fe, fs = due
                    n = (fe + 1) * FRAME
                    a = room.tracks["caller"].audio(n)
                    b = room.tracks["callee"].audio(n)
                    heard = np.clip(a + b, -1.0, 1.0).astype(np.float32)
                    room.turns += 1
                    t_end = round(n / SR, 2)
                    if stateful:                         # STEP-IN hears each turn as its own segment: give its start
                        d = await on_gpu(final.decide, heard, fs * FRAME / SR * 1000)
                    else:
                        d = await on_gpu(final.decide, heard)
                    ev = {"turn": room.turns, "speaker": speaker, "end_s": t_end,
                          "action": d["action"], "p_warn": round(1 - d["p_none"], 4),
                          "decide_s": d["latency_s"],
                          "behind_s": round(time.monotonic() - room.t0 - t_end, 2)}
                    await tell(room, ("callee", "watch"), "decision", ev)
                    await tell(room, ("caller",), "turn", {"turn": room.turns, "speaker": speaker})
                    if d["action"] != "NONE":
                        await tell(room, ("callee", "watch"), "alert", ev)
                        w = write_advice(dict(ev), heard)
                        if pipeline:
                            writers.append(asyncio.create_task(w))
                        else:
                            await w
            finally:
                room.state = "ended"
                if writers and not room.stop.is_set():
                    try:
                        await asyncio.wait_for(asyncio.gather(*writers), 20)
                    except Exception:
                        pass
                room.stop.set()
                t_wait = time.monotonic() + 30
                while busy[0] and time.monotonic() < t_wait:
                    await asyncio.sleep(0.05)
                await tell(room, ROLES, "ended", {"turns": room.turns})
                await status(room)

    @app.get("/call", response_class=HTMLResponse)
    def call_page():
        return open(html_path, encoding="utf-8").read()

    @app.post("/api/room")
    def new_room(model: str = ""):
        prune()
        if len(rooms) > 50:
            raise HTTPException(429, "too many rooms")
        rid = secrets.token_hex(4)
        rooms[rid] = Room(rid)
        rooms[rid].model = model if model in models.bundles else model_key
        return JSONResponse({"room": rid, "key": key or "", "model": rooms[rid].model})   # links for the other people

    @app.get("/api/room/{rid}")
    def room_info(rid: str):
        r = rooms.get(rid)
        if not r:
            raise HTTPException(404, "unknown room")
        return JSONResponse({"room": rid, "state": r.state,
                             "caller": bool(r.socks["caller"]),
                             "callee": bool(r.socks["callee"]), "model": r.model})

    @app.websocket("/ws/room/{rid}/{role}")
    async def ws_room(ws: WebSocket, rid: str, role: str):
        if key and not secrets.compare_digest(ws.cookies.get("safecall_key", ""), key):
            await ws.close(code=4401)
            return
        room = rooms.get(rid)
        if CODE_RE.match(rid) and role in ROLES and (room is None or (room.state == "ended" and not any(room.socks.values()))):
            prune()                         # a typed code: first person in makes the room (a finished call is replaced)
            room = rooms[rid] = Room(rid)
            m = ws.query_params.get("model", "")
            room.model = m if m in models.bundles else model_key
        if room is None or role not in ROLES:
            await ws.close(code=4404)
            return
        if role in TAG and room.socks[role]:
            await ws.accept()
            await send(ws, {"event": "error", "data": {"text": f"Someone is already the {'person called' if role == 'callee' else role} in call {rid}. Choose another role, or wait until they leave."}})
            await ws.close(code=4409)
            return
        if room.state == "ended" and role in TAG:
            await ws.accept()
            await send(ws, {"event": "error", "data": {"text": "This call has ended. Start a new room."}})
            await ws.close(code=4410)
            return
        await ws.accept()
        room.socks[role].add(ws)
        if role != "caller":                    # late watchers/callee catch up
            for m in room.events:
                if m["event"] in ("decision", "alert", "warning", "notice", "start"):
                    await send(ws, m)
        await status(room)
        if room.both() and room.task is None:
            room.task = asyncio.create_task(run_room(room))
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                b = msg.get("bytes")
                if b and role in TAG and room.state != "ended":
                    if room.state == "live":
                        room.tracks[role].add(mulaw_decode(b))
                    other = "callee" if role == "caller" else "caller"
                    for peer in list(room.socks[other]):
                        await send(peer, b)
                    tagged = bytes([TAG[role]]) + b
                    for w in list(room.socks["watch"]):
                        await send(w, tagged)
                elif msg.get("text"):
                    try:
                        j = json.loads(msg["text"])
                    except ValueError:
                        continue
                    if j.get("cmd") == "hangup" and role in TAG:
                        room.stop.set()
                        if room.task is None:
                            room.state = "ended"
                            await tell(room, ROLES, "ended", {"turns": 0})
        except WebSocketDisconnect:
            pass
        finally:
            room.socks[role].discard(ws)
            if role in TAG and room.state == "waiting":
                pass                            # the other person can still join/rejoin
            await status(room)
