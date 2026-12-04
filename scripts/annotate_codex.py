"""Annotate with GPT via the Codex CLI instead of the local vLLM model.

Same SPEC, same EXAMPLE, same gates as annotate_agent.py - only the generator differs,
so the two backends are directly comparable. Codex runs one agent per call, so calls are
dispatched through a thread pool rather than batched the way vLLM batches them.
"""
import argparse, collections, json, os, re, subprocess, sys, tempfile, threading
import concurrent.futures as cf
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ag", os.path.join(HERE, "annotate_agent.py"))
ag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ag)

CODEX = os.environ.get("CODEX_BIN", os.path.expanduser("~/.local/bin/codex"))
_LOCK = threading.Lock()


def ask_codex(text, model, timeout):
    """One call to `codex exec`. Returns stdout, or '' on failure."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                     encoding="utf-8") as fh:
        fh.write(text)
        path = fh.name
    cmd = [CODEX, "exec", "--skip-git-repo-check", "-c", "sandbox_mode=read-only"]
    if model:
        cmd += ["-m", model]
    cmd += ["-"]
    try:
        with open(path, encoding="utf-8") as src:
            p = subprocess.run(cmd, stdin=src, capture_output=True, text=True,
                               timeout=timeout)
        return p.stdout or ""
    except subprocess.TimeoutExpired:
        return ""
    finally:
        os.unlink(path)


LINE = re.compile(r"^\s*(\d+)\s*\|\s*([A-Z]+)\s*\|\s*(.*)$")


def parse_codex(out, n):
    """Codex echoes the prompt and prints the answer twice; keep the LAST full block."""
    best = {}
    cur = {}
    for line in (out or "").splitlines():
        m = LINE.match(line.strip())
        if not m:
            continue
        i, tier, advice = int(m.group(1)), m.group(2).strip(), m.group(3).strip()
        if not (0 <= i < n and tier in ag.TIERS):
            continue
        if i == 0 and cur:
            if len(cur) >= len(best):
                best = cur
            cur = {}
        cur[i] = (tier, "" if advice in ("-", "") else advice)
    if len(cur) >= len(best):
        best = cur
    return [best.get(i) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", default="")
    ap.add_argument("--timeout", type=int, default=300)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.src, encoding="utf-8")]
    pairs = collections.defaultdict(dict)
    for r in rows:
        pairs[r["pair_id"]][r["variant"]] = r
    ids = sorted(pairs)[a.offset:]
    if a.limit:
        ids = ids[:a.limit]

    done, why = {}, collections.Counter()
    todo = [pid for pid in ids if "fraud" in pairs[pid]]

    def one(pid):
        rec = pairs[pid]["fraud"]
        text = ag.SPEC + "\n\n" + ag.prompt(rec)
        out = ask_codex(text, a.model, a.timeout)
        ann = parse_codex(out, len(rec["turns"]))
        return pid, ann, ag.check(rec, ann) if not any(x is None for x in ann) \
            else [f"missing_turns={sum(1 for x in ann if x is None)}"]

    for attempt in range(a.tries):
        if not todo:
            break
        nxt = []
        with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
            for pid, ann, bad in ex.map(one, todo):
                if bad:
                    for b in bad:
                        why[b.split("@")[0]] += 1
                    nxt.append(pid)
                else:
                    done[pid] = ann
        with _LOCK:
            print(f"[codex] attempt {attempt+1}: {len(done)}/{len(ids)} annotated, "
                  f"{len(nxt)} to retry", flush=True)
        todo = nxt

    print("[codex] rejections: " + ", ".join(f"{k}:{v}" for k, v in why.most_common(8)),
          flush=True)

    tiers = collections.Counter()
    with open(a.out, "w", encoding="utf-8") as fh:
        for pid in ids:
            for var in ("fraud", "benign"):
                rec = pairs[pid].get(var)
                if not rec:
                    continue
                if var == "benign":
                    ann = [("NONE", "")] * len(rec["turns"])
                elif pid in done:
                    ann = done[pid]
                else:
                    continue
                for t, _ in ann:
                    tiers[(var, t)] += 1
                fh.write(json.dumps({
                    "pair_id": pid, "variant": var,
                    "fraud_type": rec.get("fraud_type"),
                    "requested_action": rec.get("requested_action"),
                    "n_turns": len(rec["turns"]),
                    "agent": [{"index": i, "speaker": rec["turns"][i]["speaker"],
                               "label": ann[i][0], "advice": ann[i][1]}
                              for i in range(len(ann))],
                }, ensure_ascii=False) + "\n")

    print(f"[codex] {len(done)} fraud calls annotated of {len(ids)} "
          f"({100*len(done)/max(len(ids),1):.1f}%)")
    for var in ("fraud", "benign"):
        tot = sum(v for (v2, _), v in tiers.items() if v2 == var)
        if tot:
            print(f"    {var:7} " + "  ".join(
                f"{t} {tiers.get((var,t),0)} ({100*tiers.get((var,t),0)/tot:.0f}%)"
                for t in ag.TIERS))
    print(f"[codex] wrote {a.out}")


if __name__ == "__main__":
    main()
