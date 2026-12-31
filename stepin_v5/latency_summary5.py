# Summarise a STEP-IN vs ETPA latency benchmark directory: same turns, same GPU, warm-up excluded.
#   python stepin_v5/latency_summary5.py [runs/stepin_v5_all5/latency_v2]   -> <dir>/summary.json, summary.md
# Reports p50 / p90 / p95 / mean and throughput (decisions or messages per second = 1 / mean), as SAFE-QAQ Table 5.
import json, os, statistics as st, sys
L = sys.argv[1] if len(sys.argv) > 1 else "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v5_all5/latency"
def load(f):
    p = os.path.join(L, f)
    return [r for r in json.load(open(p)) if not r["warm"]] if os.path.exists(p) else []
S, SS, E = load("stepin.json"), load("stepin_stream.json"), load("etpa.json")
keep = {(r["call_id"], r["turn"]) for r in (S or SS or E)}
G = [json.loads(l) for l in open(os.path.join(L, "gen_test.r0.jsonl"))] if os.path.exists(os.path.join(L, "gen_test.r0.jsonl")) else []
G = [g for g in G if (g["call_id"], g["turn"]) in keep]

def q(v):
    v = sorted(v); n = len(v)
    if not n: return {}
    pc = lambda p: round(v[min(n - 1, int(round(p * (n - 1))))], 3)
    return {"n": n, "p50": round(st.median(v), 3), "p90": pc(0.9), "p95": pc(0.95), "mean": round(st.mean(v), 3), "per_s": round(1 / st.mean(v), 2)}

rows = {"STEP-IN decision, streaming (perception + policy)": [r["decide_s"] for r in SS],
        "  streaming: perception (GPU)": [r["perception_s"] for r in SS],
        "  streaming: every turn of the calls (not only the measured turn)": [x for r in SS for x in r.get("all_turns_decide_s", [])],
        "STEP-IN decision, full re-encoding": [r["decide_s"] for r in S],
        "  policy (CPU)": [r["policy_s"] for r in (SS or S)],
        "ETPA decision": [r["decide_s"] for r in E],
        "STEP-IN message": [g["gen_latency_s"] for g in G],
        "ETPA message": [r["speak_s"] for r in E]}
res = {"dir": L, "overall": {k: q(v) for k, v in rows.items() if v}, "by_lang": {}}
gname = os.path.join(L, "gpu_name.txt")
res["gpu"] = open(gname).read().strip() if os.path.exists(gname) else "shared GPU (v1)"
for lang in sorted({r["lang"] for r in (S or SS or E)}):
    res["by_lang"][lang] = {k: q(v).get("p50") for k, v in (
        ("STEP-IN decision (stream)", [r["decide_s"] for r in SS if r["lang"] == lang]),
        ("STEP-IN decision (full)", [r["decide_s"] for r in S if r["lang"] == lang]),
        ("ETPA decision", [r["decide_s"] for r in E if r["lang"] == lang]),
        ("STEP-IN message", [g["gen_latency_s"] for g in G if g["lang"] == lang]),
        ("ETPA message", [r["speak_s"] for r in E if r["lang"] == lang]))}
json.dump(res, open(os.path.join(L, "summary.json"), "w"), indent=1)
md = [f"# Latency: STEP-IN vs ETPA (same test turns; GPU: {res['gpu']}; seconds; warm-up excluded)", "",
      "| Step | n | p50 | p90 | p95 | mean | per second |", "|---|---|---|---|---|---|---|"]
md += [f"| {k} | {v['n']} | {v['p50']} | {v['p90']} | {v['p95']} | {v['mean']} | {v['per_s']} |" for k, v in res["overall"].items()]
cols = list(next(iter(res["by_lang"].values())).keys()) if res["by_lang"] else []
md += ["", "p50 by language:", "", "| Lang | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
md += [f"| {l} | " + " | ".join(str(d[c]) if d[c] is not None else "-" for c in cols) + " |" for l, d in res["by_lang"].items()]
open(os.path.join(L, "summary.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
