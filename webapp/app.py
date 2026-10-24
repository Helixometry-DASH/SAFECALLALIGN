#!/usr/bin/env python
"""
SAFECALLALIGN — public feedback collector.

Serves the generated dialogue samples and records per-sample ratings. Stdlib only,
so it runs under any python3 without installing anything.

  python3 webapp/app.py --port 8080 --data out/dialogues_v11 --per-lang 10

Responses append to out/feedback/responses.jsonl, one JSON object per rated sample.
"""
import argparse, json, os, re, datetime, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANG_NAME = {
    "en": ("English", "English"), "hi": ("Hindi", "हिन्दी"), "zh": ("Chinese", "中文"),
    "ko": ("Korean", "한국어"), "hi-en": ("Hinglish", "Hinglish (हिंदी + English)"),
    "id": ("Indonesian", "Bahasa Indonesia"), "es": ("Spanish", "Español"),
    "vi": ("Vietnamese", "Tiếng Việt"), "pt": ("Portuguese (BR)", "Português (BR)"),
    "ko-en": ("Konglish", "Konglish (한국어 + English)"),
}
ORDER = ["en", "hi", "hi-en", "zh", "ko", "ko-en", "id", "es", "vi", "pt"]
CJK = {"zh", "ko", "ko-en"}
LOCK = threading.Lock()
DATA = {"languages": [], "samples": {}}
VERSION = ""   # which dialogue set is being served
OUT = os.path.join(HERE, "out", "feedback", "responses.jsonl")


def est_seconds(turns, lang):
    """Counted per script, not per language: a code-switched ko-en line is mostly Latin,
    and charging those characters the Hangul rate overstated one call by 66 seconds."""
    total = 0.0
    for t in turns:
        tx = t["text"]
        dense = len(re.findall(r"[\uac00-\ud7af\u4e00-\u9fff\u3040-\u30ff]", tx))
        words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ɏḀ-ỿ\u0900-\u097f]+", tx)   # incl. Vietnamese U+1E00-U+1EFF
        digits = len(re.findall(r"\d", tx))
        total += dense / 4.5 + len(words) / 2.5 + digits / 3.0
    return round(total)


def load(data_dir, per_lang):
    langs, samples = [], {}
    for code in ORDER:
        p = os.path.join(HERE, data_dir, code + ".jsonl")
        if not os.path.exists(p):
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        pairs = {}
        for r in rows:
            pairs.setdefault(r["pair_id"], {})[r["variant"]] = r
        out = []
        for pid, pr in list(pairs.items())[:per_lang]:
            f, b = pr.get("fraud"), pr.get("benign")
            if not (f and b):
                continue
            dv = f["divergence_turn"]
            conv = lambda ts: [{"s": t["speaker"], "t": t["text"], "e": t.get("emotion")} for t in ts]
            out.append({
                "pair_id": pid, "language": code,
                "fraud_type": f.get("fraud_type"), "entity": f.get("impersonated_entity"),
                "pace": f.get("pace"), "victim": f.get("resistance"),
                "ask": f.get("requested_action"), "outcome": f.get("compliance_level"),
                "divergence_turn": dv,
                "prefix": conv(f["turns"][:dv]),
                "fraud": conv(f["turns"][dv:]),
                "benign": conv(b["turns"][dv:]),
                "sec_fraud": est_seconds(f["turns"], code),
                "sec_benign": est_seconds(b["turns"], code),
            })
        if out:
            samples[code] = out
            langs.append({"code": code, "name": LANG_NAME[code][0],
                          "native": LANG_NAME[code][1], "n": len(out)})
    return {"languages": langs, "samples": samples}


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "safecallalign-feedback"

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = open(os.path.join(HERE, "webapp", "index.html"), encoding="utf-8").read()
            return self._send(200, page, "text/html; charset=utf-8")
        if self.path == "/api/data":
            return self._send(200, json.dumps(dict(DATA, version=VERSION), ensure_ascii=False))
        if self.path == "/api/stats":
            n = 0
            if os.path.exists(OUT):
                n = sum(1 for _ in open(OUT, encoding="utf-8"))
            return self._send(200, json.dumps({"responses": n}))
        return self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if self.path != "/api/feedback":
            return self._send(404, json.dumps({"error": "not found"}))
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 200000:
            return self._send(400, json.dumps({"error": "bad length"}))
        try:
            rec = json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return self._send(400, json.dumps({"error": "bad json"}))
        missing = [k for k in ("pair_id", "language", "rating", "problem", "good")
                   if not str(rec.get(k, "")).strip()]
        if missing:
            return self._send(400, json.dumps({"error": "missing: " + ",".join(missing)}))
        try:
            r = int(rec["rating"])
            assert 1 <= r <= 5
        except Exception:
            return self._send(400, json.dumps({"error": "rating must be 1-5"}))
        rec["rating"] = r
        for k in ("problem", "good", "other", "pair_id", "language", "session", "knows"):
            if isinstance(rec.get(k), str):
                rec[k] = rec[k][:4000]
        # tag every response with the dataset it rated, or feedback on different
        # generations becomes indistinguishable in the same file
        rec["data_version"] = VERSION
        rec["received_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with LOCK:
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return self._send(200, json.dumps({"ok": True}))

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--data", default="out/dialogues_v11")
    ap.add_argument("--per-lang", type=int, default=10)
    a = ap.parse_args()
    global DATA, VERSION
    DATA = load(a.data, a.per_lang)
    VERSION = os.path.basename(a.data.rstrip("/"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    total = sum(len(v) for v in DATA["samples"].values())
    print("[web] %d languages, %d samples from %s (version=%s)"
          % (len(DATA["languages"]), total, a.data, VERSION), flush=True)
    print("[web] responses -> %s" % OUT, flush=True)
    print("[web] listening on http://%s:%d" % (a.host, a.port), flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
