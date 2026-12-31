# Run a STEP-IN script unchanged on the NEW (family-holdout) English split of the final release:
#   train = en/train, devsel = en/val minus the calibration calls, calib = the 100 en val benign
#   calls in meta/splits.json "calibration_benign", test = en/test (seen), test_unseen = en/test_unseen.
# SAFECALLALIGN_RELEASE overrides where the release is read from (default: the NAS copy).
# Optional env SHARD/NSHARD splits every split across GPUs (feature extraction).
#   python stepin_v3/splits_new_en.py <script.py> [args...]
import json, os, runpy, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "stepin")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import common
REL = os.path.join(os.environ.get("SAFECALLALIGN_RELEASE", "/media/mainNAS/DATASET/SAFECallAlign"), "en")
CAL = set(json.load(open(os.path.join(REL, "meta", "splits.json")))["calibration_benign"])
assert len(CAL) == 100

def _read(split):
    return [json.loads(l) for l in open(os.path.join(REL, split, "annotations", "calls.jsonl"), encoding="utf-8") if l.strip()]

def load_split(name):
    src = {"train": "train", "devsel": "val", "calib": "val", "test": "test", "test_unseen": "test_unseen"}[name]
    calls = _read(src)
    if name == "devsel":
        calls = [c for c in calls if c["id"] not in CAL]
    elif name == "calib":
        calls = [c for c in calls if c["id"] in CAL]
        assert len(calls) == 100 and all(c["variant"] == "benign" for c in calls)
    sh, ns = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARD", 1))
    calls = [c for k, c in enumerate(calls) if k % ns == sh]
    for c in calls:
        c["_root"] = os.path.join(REL, src); c["_win"] = common.windows(c)
    return calls

common.load_split = load_split
if __name__ == "__main__":
    script = sys.argv[1]; sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name="__main__")
