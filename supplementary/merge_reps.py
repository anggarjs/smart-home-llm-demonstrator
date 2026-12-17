"""Gabungkan eval_results.json (putaran 1) + eval_results_rep3.json (putaran 2-4); mean ± SD per kondisi."""
import json
import sys

import numpy as np
import pandas as pd

files = sys.argv[1:] or ["eval_results.json", "eval_results_rep3.json"]
rows, offset = [], 0
for f in files:
    d = json.load(open(f, encoding="utf-8"))
    reps = sorted({r["rep"] for r in d["runs"]})
    for r in d["runs"]:
        rr = dict(r)
        rr["run"] = offset + reps.index(r["rep"])
        rr["src"] = f
        rows.append(rr)
    offset += len(reps)
df = pd.DataFrame(rows)
print("putaran:", sorted(df.run.unique()), "baris:", len(df))


def per_run(g):
    fact = g[g.kind == "factual"]
    return pd.Series({
        "fact_pct": fact.facts_ok.mean() * 100,
        "lim_pct": g[g.kind == "limitation"].facts_ok.mean() * 100,
        "oos_pct": g[g.kind == "out_of_scope"].facts_ok.mean() * 100,
        "tool_pct": g.tool_ok.dropna().astype(bool).mean() * 100 if g.tool_ok.notna().any() else np.nan,
        "args_pct": g.args_ok.dropna().astype(bool).mean() * 100 if g.args_ok.notna().any() else np.nan,
        "numbers": g.n_numbers.sum(),
        "flagged_pct": g.n_unsupported.sum() / max(g.n_numbers.sum(), 1) * 100,
        "latency_med": g.latency_s.median(),
        "tokens_mean": g.tokens.mean(),
        "errors": g.error.notna().sum(),
    })


R = df.groupby(["mode", "run"]).apply(per_run, include_groups=False)
summ = R.groupby("mode").agg(["mean", "std", "min", "max"]).round(2)
pd.set_option("display.width", 200)
print(R.round(1))
print(summ.T)
# konsistensi per pertanyaan (mode tools): berapa putaran benar
cons = df[df["mode"] == "tools"].groupby("id").facts_ok.agg(["sum", "count"])
print("pertanyaan tools yang tidak selalu benar:\n", cons[cons["sum"] < cons["count"]])
out = {"n_runs": int(df.run.nunique()), "per_run": R.reset_index().to_dict(orient="records"),
       "summary": {m: {c: {"mean": float(summ.loc[m, (c, "mean")]), "std": float(summ.loc[m, (c, "std")]),
                           "min": float(summ.loc[m, (c, "min")]), "max": float(summ.loc[m, (c, "max")])}
                       for c in R.columns} for m in summ.index},
       "tools_inconsistent": cons[cons["sum"] < cons["count"]].to_dict(orient="index")}
json.dump(out, open("eval_reps_summary.json", "w"), indent=1, default=float)
df.to_json("eval_all_runs.json", orient="records", force_ascii=False, indent=1)
