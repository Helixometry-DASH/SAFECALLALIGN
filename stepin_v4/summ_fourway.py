# Summarise the four-way comparison (mean +- std over seeds).
import json, glob, os, numpy as np
import sys
D = sys.argv[1] if len(sys.argv) > 1 else "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v4_en/fourway"
M = [("GRPO (G=8)", "grpo"), ("Dr.GRPO (G=8)", "drgrpo"), ("C-GRPO (G=4)", "cgrpo_gr_G4"), ("C-GRPO (G=8)", "cgrpo_gr"), ("C-GRPO (G=16)", "cgrpo_gr_G16"), ("C-GRPO (G=32)", "cgrpo_gr_G32"), ("Sampled TIPO (G=8)", "stipo"), ("TIPO (exact)", "tipo")]
K = ["TI-F1", "TIP", "TIR", "NID", "BCFAR", "A-F1", "PHIR", "RR"]
f = lambda v: f"{np.mean(v):.2f} ± {np.std(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"
res = {}
for name, m in M:
    runs = sorted(glob.glob(f"{D}/{m}_s[0-9]"))
    E = [json.load(open(f"{r}/eval.json")) for r in runs if os.path.exists(f"{r}/eval.json")]
    L = [[json.loads(l) for l in open(f"{r}/log.jsonl")] for r in runs if os.path.exists(f"{r}/eval.json")]
    if not E: continue
    ep = [[x for x in l if "train_sec" in x] for l in L]
    res[name] = {"n_seeds": len(E), "best_epoch": [e["best_epoch"] for e in E],
                 "sec_per_epoch": [float(np.mean([x["train_sec"] for x in p])) for p in ep],
                 "zero_adv_benign": [float(np.mean([x.get("zero_adv_benign", np.nan) for x in p])) for p in ep],
                 "zero_adv_fraud": [float(np.mean([x.get("zero_adv_fraud", np.nan) for x in p])) for p in ep],
                 "exact_J": [e["test_exact"]["utility_J"] for e in E], "exact_alarm": [e["test_exact"]["alarm_prob_pct"] for e in E],
                 "seen": {k: [e["test_calibrated"][k] for e in E] for k in K},
                 "unseen": {k: [e["unseen_calibrated"][k] if "unseen_calibrated" in e else e["test_unseen_calibrated"][k] for e in E] for k in K}}
json.dump(res, open(f"{D}/summary.json", "w"), indent=1)
for split in ("seen", "unseen"):
    print(f"\n## {split}\n| Method | " + " | ".join(K) + " |\n|" + "---|" * (len(K) + 1))
    for n, r in res.items(): print(f"| {n} | " + " | ".join(f(r[split][k]) for k in K) + " |")
print("\n| Method | seeds | exact J (seen) | exact P(alarm) % | sec/epoch | zero-adv fraud | zero-adv benign | best epochs |\n|---|---|---|---|---|---|---|---|")
for n, r in res.items():
    print(f"| {n} | {r['n_seeds']} | {f(r['exact_J'])} | {f(r['exact_alarm'])} | {np.mean(r['sec_per_epoch']):.0f} | "
          f"{np.nanmean(r['zero_adv_fraud']):.2f} | {np.nanmean(r['zero_adv_benign']):.2f} | {r['best_epoch']} |")
