# -*- coding: utf-8 -*-
"""SafeCall review - server for the Hugging Face Space (Docker SDK).

Serves the review page and stores every answer in the PRIVATE dataset
ggirishg/safecall-review-data (folder review_v4/), so only the study owner can read results.
Same protocol the page already speaks (it used to talk to a Google Apps Script):
  GET  /api?action=assign&name=..&lang=..&per=100
       -> {items:[ids], answered:{id:{pick,unsure,note,details}}}   same name + language = same items
  POST /api   body: {reviewer, display_name, lang, item, pick, unsure, note, details} -> {ok:true}
Answers are appended to review_v4/answers.csv (one row per save; the latest row per
reviewer + item is the answer). A CommitScheduler pushes the folder to the dataset every
minute; on start the folder is restored from the dataset, so restarts lose nothing pushed.
The write token comes from the Space secret HF_TOKEN and is never sent to the browser.
"""
import csv, io, json, os, random, threading, time
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from huggingface_hub import CommitScheduler, hf_hub_download

REPO = os.environ.get("DATA_REPO", "ggirishg/safecall-review-data")
SUB = "review_v4"
HERE = Path(__file__).parent
STATIC = HERE / "static"
DATA = Path("/tmp/review_data"); (DATA / SUB).mkdir(parents=True, exist_ok=True)
ANS, ASG = DATA / SUB / "answers.csv", DATA / SUB / "assignments.json"
HEAD = ["time", "reviewer", "display_name", "lang", "item", "pick", "unsure", "note", "details"]
PICKS = {"correct", "strength", "wrong"}
ITEMS = {x["id"]: x for x in json.load(open(STATIC / "items.json", encoding="utf-8"))}
POOL = {}
for i, x in ITEMS.items():
    POOL.setdefault(x["lang"], []).append(i)
TOKEN = os.environ.get("HF_TOKEN")

LOCAL = os.environ.get("LOCAL_TEST") == "1"          # tests only: no hub access at all
if LOCAL:
    DATA = Path(os.environ.get("LOCAL_DIR", "/tmp/review_local")); (DATA / SUB).mkdir(parents=True, exist_ok=True)
    ANS, ASG = DATA / SUB / "answers.csv", DATA / SUB / "assignments.json"
# restore what is already in the dataset before anything is written
for name in (() if LOCAL else ("answers.csv", "assignments.json")):
    try:
        p = hf_hub_download(REPO, f"{SUB}/{name}", repo_type="dataset", token=TOKEN)
        (DATA / SUB / name).write_bytes(Path(p).read_bytes())
    except Exception:
        pass
if not ANS.exists():
    with open(ANS, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(HEAD)
if not ASG.exists():
    ASG.write_text("{}")
if LOCAL:
    lock = threading.Lock()
else:
    scheduler = CommitScheduler(repo_id=REPO, repo_type="dataset", folder_path=DATA, path_in_repo=".",
                                every=1, token=TOKEN, private=True, allow_patterns=[f"{SUB}/*"])
    lock = scheduler.lock
app = FastAPI()


def clean(s, n):
    return str(s if s is not None else "").replace("\r", " ").replace("\n", " ")[:n]


def answered_by(name, lang):
    out = {}
    with open(ANS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["reviewer"] == name and r["lang"] == lang:
                out[r["item"]] = {"pick": r["pick"], "unsure": r["unsure"] == "True", "note": r["note"], "details": r["details"]}
    return out


@app.get("/api")
def assign(action: str = "", name: str = "", lang: str = "", per: int = 100):
    if action != "assign":
        return {"ok": True}
    name = clean(name, 60).strip().lower()
    if not name or lang not in POOL:
        return {"error": "bad request"}
    per = max(1, min(int(per), 200))
    with lock:
        asg = json.loads(ASG.read_text())
        key = f"{name}|{lang}"
        if key not in asg:
            # least-handed-out items first (random among ties), so coverage stays even
            count = {}
            for k, ids in asg.items():
                if k.endswith("|" + lang):
                    for i in ids:
                        count[i] = count.get(i, 0) + 1
            pool = POOL[lang][:]
            random.Random(key).shuffle(pool)
            pool.sort(key=lambda i: count.get(i, 0))
            asg[key] = pool[:per]
            ASG.write_text(json.dumps(asg))
        items = asg[key]
        done = answered_by(name, lang)
    return {"items": items, "answered": done}


@app.post("/api")
async def save(req: Request):
    try:
        r = json.loads((await req.body()).decode("utf-8"))
    except Exception:
        return JSONResponse({"ok": False, "error": "bad json"})
    if r.get("pick") not in PICKS or r.get("item") not in ITEMS or r.get("lang") not in POOL:
        return {"ok": False, "error": "bad answer"}
    if ITEMS[r["item"]]["lang"] != r["lang"]:
        return {"ok": False, "error": "item / language mismatch"}
    row = [time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), clean(r.get("reviewer"), 60).strip().lower(),
           clean(r.get("display_name"), 60), r["lang"], r["item"], r["pick"], bool(r.get("unsure")),
           clean(r.get("note"), 1000), clean(r.get("details"), 3000)]
    if not row[1]:
        return {"ok": False, "error": "no reviewer"}
    with lock:
        with open(ANS, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/{name}")
def static_file(name: str):
    if name not in ("items.json", "config.js"):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(STATIC / name, headers={"Cache-Control": "no-cache"})
