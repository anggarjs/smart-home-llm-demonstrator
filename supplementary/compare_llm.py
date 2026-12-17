"""Bandingkan dua LLM (DeepSeek vs Claude): McNemar eksak per kondisi, berpasangan (pertanyaan, putaran)."""
import json, sys
import numpy as np
from scipy.stats import binomtest

def load(files):
    rows, off = [], 0
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        reps = sorted({r["rep"] for r in d["runs"]})
        for r in d["runs"]:
            rr = dict(r); rr["run"] = off + reps.index(r["rep"]); rows.append(rr)
        off += len(reps)
    return rows

def mcnemar(a, b):
    n10 = sum(1 for x, y in zip(a, b) if x and not y); n01 = sum(1 for x, y in zip(a, b) if y and not x)
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, p

S = sys.argv[1]
ds = load([f"{S}/eval_results.json", f"{S}/eval_results_rep3.json"])
cl = load([sys.argv[2]])
out = {}
key = lambda r: (r["id"], r["run"], r["mode"])
D = {key(r): r for r in ds}; C = {key(r): r for r in cl}
for mode in ["tools", "context", "no_data"]:
    ks = sorted(k for k in D if k[2] == mode and D[k]["kind"] == "factual")
    a = [bool(D[k]["facts_ok"]) for k in ks]; b = [bool(C[k]["facts_ok"]) for k in ks]
    n10, n01, p = mcnemar(a, b)
    out[f"between_{mode}"] = {"n": len(ks), "ds_only": n10, "claude_only": n01, "p": p, "ds_correct": sum(a), "cl_correct": sum(b)}
# within Claude, per run: tools vs context / no_data
for other in ["context", "no_data"]:
    res = []
    for run in range(4):
        ks = sorted(k for k in C if k[2] == "tools" and k[1] == run and C[k]["kind"] == "factual")
        a = [bool(C[k]["facts_ok"]) for k in ks]; b = [bool(C[(k[0], run, other)]["facts_ok"]) for k in ks]
        res.append(mcnemar(a, b))
    out[f"claude_tools_vs_{other}"] = res
# pooled all question-runs tools (incl. limitation/oos) between models
print(json.dumps(out, indent=1, default=float))
json.dump(out, open("llm_compare.json", "w"), indent=1, default=float)
