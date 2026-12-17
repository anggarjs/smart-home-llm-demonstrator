# Smart Home Energy Demonstrator with Tool-Grounded LLM Answers

Code and evaluation data for the paper *"Smart Home Energy Demonstrator with Load and Bill Forecasting and Tool-Grounded Natural-Language Querying"* (course project, Gedung dan Rumah Cerdas, ITS).

A Streamlit dashboard built on the UCI Individual Household Electric Power Consumption dataset:
hourly aggregation with flagged imputation, anomaly flags, hourly and monthly forecasting,
and an LLM that answers questions only by calling ten deterministic analysis tools (function calling).

## Run the dashboard
1. `pip install -r requirements.txt`
2. Download `household_power_consumption.txt` from the UCI Machine Learning Repository
   (https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) and put it in `data/`.
3. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your own API key
   (never commit this file).
4. `streamlit run app.py`

## Reproduce the paper
| What | Script | Output |
|---|---|---|
| Hourly rolling-origin backtest (6 models) | `supplementary/backtest_hourly.py` | `backtest_hourly.csv` |
| TCN baseline (needs `torch`) | `supplementary/backtest_tcn.py`, `tcn.py` | `backtest_tcn.csv` |
| Wilcoxon / Holm / bootstrap statistics | `supplementary/stats_hourly.py` | `stats_hourly.json` |
| LLM evaluation (32 questions x 3 conditions) | `eval_llm.py` | `eval_results*.json/.csv` |
| Summary over runs, model comparison | `supplementary/merge_reps.py`, `supplementary/compare_llm.py` | `eval_reps_summary*.json`, `llm_compare.json` |
| Manual audit of flagged numbers | — | `llm_eval_audit*.csv` |

LLM evaluation examples:
```
python eval_llm.py --repeats 4 --out eval_results                      # DeepSeek (DEEPSEEK_API_KEY)
python eval_llm.py --base-url https://api.anthropic.com/v1/ --model claude-haiku-5-5 \
    --key-env ANTHROPIC_API_KEY --no-temperature --repeats 4 --out eval_results_claude
```
Note: all reported LLM runs used the bill tool without the `rentang_total_biaya_rp` field, which was added after the evaluation.

Tariff assumption: IDR 1,444.70 per kWh. The dataset is a French household used as a structural proxy.
