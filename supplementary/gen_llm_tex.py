"""Buat llm_results.tex (makro angka + tabel) dari eval_results.json."""
import json
import sys

src = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/paper/eval_results.json"
d = json.load(open(src, encoding="utf-8"))
S, meta = d["summary"], d["meta"]
runs = d["runs"]


def pct(x):
    return "--" if x is None else f"{x:.1f}"


def kinds(mode, kind):
    g = [r for r in runs if r["mode"] == mode and r["kind"] == kind]
    return sum(bool(r["facts_ok"]) for r in g), len(g)


lines = [f"% dibuat otomatis dari {src.split('/')[-1]}"]
mac = {
    "LLMmodel": meta["model"].replace("_", r"\_"),
    "LLMnq": str(meta["n_questions"]),
    "LLMrepeats": str(meta["repeats"]),
}
for mode, tag in [("tools", "T"), ("context", "C"), ("no_data", "N")]:
    s = S.get(mode, {})
    mac[f"LLMfact{tag}"] = pct(s.get("fact_accuracy_factual_pct"))
    mac[f"LLMlim{tag}"] = pct(s.get("fact_accuracy_limitation_pct"))
    mac[f"LLMoos{tag}"] = pct(s.get("fact_accuracy_out_of_scope_pct"))
    mac[f"LLMunsup{tag}"] = pct(s.get("unsupported_rate_pct"))
    mac[f"LLMansunsup{tag}"] = pct(s.get("answers_with_unsupported_pct"))
    mac[f"LLMnum{tag}"] = str(s.get("numbers_total", "--"))
    mac[f"LLMlat{tag}"] = f"{s.get('median_latency_s', 0):.1f}"
    mac[f"LLMtok{tag}"] = f"{s.get('mean_tokens', 0):.0f}"
    mac[f"LLMerr{tag}"] = str(s.get("errors", 0))
    k_ok, k_n = kinds(mode, "factual")
    mac[f"LLMfactcount{tag}"] = f"{k_ok}/{k_n}"
mac["LLMtool"] = pct(S.get("tools", {}).get("tool_selection_pct"))
mac["LLMargs"] = pct(S.get("tools", {}).get("argument_accuracy_pct"))
for k, v in mac.items():
    lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
open("/home/claude/paper/llm_results.tex", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
