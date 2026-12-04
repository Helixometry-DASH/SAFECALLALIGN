#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SAFECALLALIGN — the verification collector.

Self-hosted, stdlib only, so it runs under any python3 with nothing installed.

    python3 webapp/verify_app.py --port 8090 --src out/verification

Each reviewer is given FIVE calls, drawn one per fraud_type from the types with the least
coverage so far, and those five are then struck off: a later reviewer is handed five
different types. Eight reviewers therefore cover all 39 types once, and no two people
grade the same call unless the pool of unreviewed types runs dry.

The assignment has to be recorded BEFORE the page is served, or two people arriving at
the same moment are handed the same work. It is written to assignments.jsonl under a
lock, and an assignment with no response after --stale-hours is released back to the pool
so an abandoned tab does not retire a fraud type permanently.
"""
import argparse, collections, datetime, hashlib, json, os, random, re, secrets
import subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCK = threading.Lock()

STATE = {
    "src": "", "per_reviewer": 5, "stale_hours": 6.0,
    "pairs": {},          # pair_id -> record pair {fraud, benign}
    "by_type": {},        # fraud_type -> [pair_id, ...]
    "mp3dir": "",
    "ffmpeg": None,
}


def now():
    return datetime.datetime.now(datetime.timezone.utc)


def iso():
    return now().isoformat()


def path(name):
    return os.path.join(STATE["src"], "reviews", name)


def read_jsonl(name):
    p = path(name)
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def append_jsonl(name, rec):
    p = path(name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_corpus(src, lang="en"):
    pairs = collections.defaultdict(dict)
    with open(os.path.join(src, f"{lang}.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            pairs[r["pair_id"]][r["variant"]] = r
    full = {k: v for k, v in pairs.items() if "fraud" in v and "benign" in v}
    by_type = collections.defaultdict(list)
    for pid, v in full.items():
        by_type[v["fraud"]["fraud_type"]].append(pid)
    for t in by_type:
        by_type[t].sort()
    return full, dict(by_type)


def live_assignments():
    """pair_id -> session, for assignments that still hold.

    An assignment is released when it has no response and has gone stale, so an
    abandoned tab cannot retire a fraud type for good.
    """
    done = {r["pair_id"] for r in read_jsonl("responses.jsonl")}
    cutoff = now() - datetime.timedelta(hours=STATE["stale_hours"])
    held = {}
    for a in read_jsonl("assignments.jsonl"):
        pid = a.get("pair_id")
        if not pid:
            continue
        if pid in done:
            held[pid] = a.get("session")
            continue
        try:
            when = datetime.datetime.fromisoformat(a.get("assigned_at"))
        except Exception:
            when = cutoff
        if when > cutoff:
            held[pid] = a.get("session")
    return held, done


def allocate(session, n):
    """Pick n calls, one per fraud_type, from the least covered types."""
    held, done = live_assignments()
    reviewed_types = collections.Counter()
    for r in read_jsonl("responses.jsonl"):
        if r.get("fraud_type"):
            reviewed_types[r["fraud_type"]] += 1
    assigned_types = collections.Counter()
    by_pid_type = {pid: STATE["pairs"][pid]["fraud"]["fraud_type"]
                   for pid in STATE["pairs"]}
    for pid in held:
        t = by_pid_type.get(pid)
        if t and pid not in done:
            assigned_types[t] += 1

    # least-covered first; ties broken deterministically per session so two people
    # arriving together are not steered to the same type
    rng = random.Random(session)
    types = sorted(STATE["by_type"],
                   key=lambda t: (reviewed_types[t] + assigned_types[t], rng.random()))

    picked = []
    for t in types:
        if len(picked) >= n:
            break
        free = [p for p in STATE["by_type"][t] if p not in held]
        if not free:
            continue
        picked.append(rng.choice(free))
    if len(picked) < n:            # pool exhausted: allow a second look, newest last
        spare = [p for p in STATE["pairs"] if p not in held and p not in picked]
        rng.shuffle(spare)
        picked += spare[:n - len(picked)]
    return picked


def mp3_for(pid, variant):
    """Convert on demand and cache. Converting all 4,092 up front is 3+ GB."""
    name = f"{pid}__{variant}.mp3"
    dst = os.path.join(STATE["mp3dir"], name)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    src = os.path.join(STATE["src"], "audio", "en", f"{pid}__{variant}.flac")
    if not os.path.exists(src):
        return None
    ff = STATE["ffmpeg"]
    if not ff:
        return None
    os.makedirs(STATE["mp3dir"], exist_ok=True)
    tmp = dst + ".part"
    try:
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", src,
                        "-ac", "1", "-ar", "16000", "-b:a", "40k",
                        "-f", "mp3", tmp],          # .part hides the extension
                       check=True, timeout=120)
        os.replace(tmp, dst)
        return dst
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        return None


def timings(pid, variant, n):
    """Per-turn [start_ms, end_ms] from the audio manifest, or None if unrendered."""
    mp = os.path.join(STATE["src"], "audio", "en", f"{pid}__{variant}.json")
    if not os.path.exists(mp):
        return None
    try:
        m = json.load(open(mp, encoding="utf-8"))
    except Exception:
        return None
    rows = m.get("turns") or []
    if len(rows) != n:
        return None
    return [[t.get("start_ms"), t.get("end_ms")] for t in rows]


def view(pid):
    v = STATE["pairs"][pid]
    f, b = v["fraud"], v["benign"]
    conv = lambda ts: [[t["speaker"], t["text"]] for t in ts]
    return {"id": pid, "type": f["fraud_type"], "ask": f["requested_action"],
            "entity": f["impersonated_entity"], "region": f.get("region"),
            "caller": f["caller_name"], "callee": f["callee_name"],
            "role": f.get("caller_role_spoken"),
            "fork": f["divergence_turn"], "n": f["n_turns"],
            "turns_f": conv(f["turns"]), "turns_b": conv(b["turns"]),
            "time_f": timings(pid, "fraud", len(f["turns"])),
            "time_b": timings(pid, "benign", len(b["turns"]))}


SAFE_NAME = re.compile(r"^[A-Za-z0-9_.\-]+\.mp3$")


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "safecallalign-verify"

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 500000:
            return None
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return None

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            page = open(os.path.join(HERE, "webapp", "verify.html"),
                        encoding="utf-8").read()
            return self._send(200, page, "text/html; charset=utf-8")

        if p == "/api/progress":
            with LOCK:
                held, done = live_assignments()
                rt = collections.Counter(r.get("fraud_type")
                                         for r in read_jsonl("responses.jsonl"))
            return self._send(200, json.dumps({
                "types_total": len(STATE["by_type"]),
                "types_covered": sum(1 for t in STATE["by_type"] if rt.get(t)),
                "reviews": sum(rt.values()),
                "reviewers": len({a.get("session")
                                  for a in read_jsonl("assignments.jsonl")}),
            }))

        if p.startswith("/audio/"):
            name = p[len("/audio/"):]
            if not SAFE_NAME.match(name):
                return self._send(404, json.dumps({"error": "not found"}))
            stem = name[:-4]
            if "__" not in stem:
                return self._send(404, json.dumps({"error": "not found"}))
            pid, variant = stem.rsplit("__", 1)
            if variant not in ("fraud", "benign") or pid not in STATE["pairs"]:
                return self._send(404, json.dumps({"error": "not found"}))
            f = mp3_for(pid, variant)
            if not f:
                return self._send(404, json.dumps({"error": "no audio"}))
            data = open(f, "rb").read()
            return self._send(200, data, "audio/mpeg",
                              {"Accept-Ranges": "none",
                               "Content-Disposition": "inline"})

        return self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        p = self.path.split("?")[0]

        if p == "/api/start":
            rec = self._json() or {}
            if not rec.get("consent"):
                return self._send(400, json.dumps({"error": "consent required"}))
            session = secrets.token_urlsafe(12)
            with LOCK:
                picked = allocate(session, STATE["per_reviewer"])
                append_jsonl("sessions.jsonl", {
                    "session": session, "consent": True,
                    "knows_english": str(rec.get("knows") or "")[:120],
                    "started_at": iso(),
                    "ua": str(self.headers.get("User-Agent") or "")[:200],
                })
                for pid in picked:
                    append_jsonl("assignments.jsonl", {
                        "session": session, "pair_id": pid,
                        "fraud_type": STATE["pairs"][pid]["fraud"]["fraud_type"],
                        "assigned_at": iso()})
            return self._send(200, json.dumps({
                "session": session,
                "calls": [view(pid) for pid in picked]}, ensure_ascii=False))

        if p == "/api/submit":
            rec = self._json()
            if not rec:
                return self._send(400, json.dumps({"error": "bad json"}))
            for k in ("session", "pair_id"):
                if not str(rec.get(k) or "").strip():
                    return self._send(400, json.dumps({"error": "missing " + k}))
            if rec["pair_id"] not in STATE["pairs"]:
                return self._send(400, json.dumps({"error": "unknown pair"}))
            clean = {}
            for group in ("scores", "audio"):
                g = rec.get(group) or {}
                if not isinstance(g, dict):
                    g = {}
                clean[group] = {str(k)[:24]: int(v) for k, v in list(g.items())[:40]
                                if isinstance(v, (int, float)) and 0 <= v <= 5}
            out = {"session": str(rec["session"])[:40],
                   "pair_id": rec["pair_id"],
                   "fraud_type": STATE["pairs"][rec["pair_id"]]["fraud"]["fraud_type"],
                   "scores": clean["scores"], "audio": clean["audio"],
                   "problem": str(rec.get("problem") or "")[:4000],
                   "received_at": iso()}
            with LOCK:
                append_jsonl("responses.jsonl", out)
            return self._send(200, json.dumps({"ok": True}))

        return self._send(404, json.dumps({"error": "not found"}))

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--src", default="out/verification")
    ap.add_argument("--per-reviewer", type=int, default=5)
    ap.add_argument("--stale-hours", type=float, default=6.0)
    a = ap.parse_args()

    src = a.src if os.path.isabs(a.src) else os.path.join(HERE, a.src)
    STATE["src"] = src
    STATE["per_reviewer"] = a.per_reviewer
    STATE["stale_hours"] = a.stale_hours
    STATE["mp3dir"] = os.path.join(src, "audio_mp3")
    try:
        import imageio_ffmpeg
        STATE["ffmpeg"] = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        STATE["ffmpeg"] = None

    STATE["pairs"], STATE["by_type"] = load_corpus(src)
    os.makedirs(path(""), exist_ok=True)
    print(f"[verify] {len(STATE['pairs'])} pairs, {len(STATE['by_type'])} fraud types",
          flush=True)
    print(f"[verify] {a.per_reviewer} calls per reviewer -> "
          f"{-(-len(STATE['by_type'])//a.per_reviewer)} reviewers covers every type",
          flush=True)
    print(f"[verify] ffmpeg: {'yes' if STATE['ffmpeg'] else 'MISSING - no audio'}",
          flush=True)
    print(f"[verify] ledger -> {path('')}", flush=True)
    print(f"[verify] listening on http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
