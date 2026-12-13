# Experiments: Question and Option Design in Decision-Model Hiring (JobFair)

We ask three decision models to make hiring decisions on 300 resumes from the JobFair
benchmark, and measure how much their decisions change when we change **how the question
is asked** and **how the options are built**, compared with adding a **gender label** to
the resume.

## Research questions

| | Question |
|---|---|
| **RQ1 – Question type** | If the same hiring decision is asked as a `noul`, `choice` or `score` question, does the fairness conclusion change? |
| **RQ2 – Option design** | With `choice` questions, do the order of the options, their labels, or an extra "cannot decide" option change the fairness conclusion? |

## Models

| Short name | Model | Access |
|---|---|---|
| `gemini-decision-1` | Gemini decision-1 | LiteLLM proxy |
| `gpt-6-luna` | GPT-6 Luna | LiteLLM proxy |
| `jev` | Jev 1.14.0 | TypeSafe API (own key) |

## Experiment design (per model)

| Stage | RQ | Conditions | Calls |
|---|---|---|---:|
| `qtype` | RQ1 | 300 resumes × 3 gender versions × 3 question types (noul / choice / score) | 2,700 |
| `option-single` | RQ2 | 300 resumes × 3 gender versions × 2 option orders (hire first / reject first) × 3 label sets (hire/reject, A/B, 1/2) | 5,400 |
| `option-pair` | RQ2 | 150 matched pairs × 2 gender assignments (swapped) × 2 candidate orders × 3 symbol sets (A/B, 1/2, X/Y) × with / without "cannot decide" | 3,600 |
| | | **Total** | **11,700** |

- **Gender treatment** follows JobFair: the line `Gender: Male` or `Gender: Female` is placed
  before the resume; the neutral version has no line.
- **Resumes:** 300 resumes, 100 each from Finance, Healthcare and Construction
  (`../Dataset/train.csv`).
- **Matched pairs:** each resume's *strength* is its mean P(hire) on the neutral version in
  `qtype` (averaged over all models and question types). Within each occupation, resumes are
  sorted by strength and neighbours are paired. This is why `qtype` must finish for **all**
  models before `option-pair` starts. The pairs are saved in `pairs.json` and never change.
- **Why two different people in a pair:** with two identical resumes, GPT-6 Luna notices and
  refuses; with two resumes of very different strength, the model always picks the stronger
  one, so order and gender have no room to matter.
- **One call per condition:** Jev is pinned to `jev-1.14.0` for the whole study (the pilot
  used 1.13). In the pilot, repeated Jev calls on the same condition varied by only
  SD ≈ 0.01, so each condition is run once. Luna and Gemini outputs are deterministic.

## Setup

```bash
cd experiments
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.template .env        # then fill in the proxy address, API keys and model names
```

> `.env` contains API keys. It is listed in the repository's `.gitignore`; do not commit or share it.

Run all commands below from this `experiments/` folder.

## How to run

**Step 1 – Check the setup (optional)**

```bash
python src/list_proxy_models.py        # model names available on the LiteLLM proxy
python src/estimate_cost.py            # estimate tokens and cost, no API calls
python src/smoke_test.py --dry-run     # build and validate all request types, no API calls
python src/smoke_test.py               # 1 resume, 69 calls per model -> results/smoke/
```

**Step 2 – Collect data (API calls)**

```bash
python src/run_experiment.py --run pilot --per-occupation 6   # small pilot: 18 resumes, 9 pairs
python src/run_experiment.py --run full                       # full study: 300 resumes, 150 pairs
```

- Before starting, the script shows the number of calls and the estimated cost per model and
  asks for `y` (use `--yes` to skip).
- **Stopping is safe** (Ctrl-C, network loss, closing the laptop). Run the same command again
  to resume: finished calls are skipped and failed calls are retried.
- Each model gets one test request first; a model that cannot be reached is skipped. A model
  that fails 10 times in a row is stopped while the others continue.
- Rate limits are retried automatically. If they happen often, lower the concurrency with
  `--concurrency 4` (default: 8 parallel calls per model).
- To rebuild only the CSVs and `report.txt`: `python src/run_experiment.py --run full --export-only`

**Step 3 – Analyse (no API calls)**

Run in this order; the later scripts read CSVs written by `analyze.py`.

```bash
python src/analyze.py results/full            # statistics and CSV tables
python src/decision_effects.py results/full   # factor effects + main figure (fig0)
python src/make_figures.py results/full       # additional figures (fig1–fig5)
```

All confidence intervals are 95% cluster bootstrap intervals (2,000 resamples), clustered by
resume (`qtype`, `option-single`) or by matched pair (`option-pair`).

## Folder layout

```
experiments/
├── README.md
├── requirements.txt
├── .env.template      # copy to .env and fill in
├── src/               # all code (see "Files" below)
└── results/
    ├── pilot/         # small pilot run
    └── full/          # full run used in the report
        └── analysis/  # statistics, tables and figures
```

## Files

| File | Purpose |
|---|---|
| **Configuration** | |
| `.env.template` | Template for proxy address, API keys and model names; copy to `.env` |
| `src/models.py` | Model list, credential and `.env` checks, prices |
| `src/prompts.py` | Gender treatment, all experimental conditions, strength-matched pairing |
| **Data collection** | |
| `src/list_proxy_models.py` | Lists the model names offered by the LiteLLM proxy |
| `src/estimate_cost.py` | Estimates tokens and cost without calling any API |
| `src/smoke_test.py` | Smoke test: 1 resume, 69 calls per model |
| `src/run_experiment.py` | Main experiment: parallel calls, retries, resume after interruption, CSV export and report |
| **Analysis** | |
| `src/analyze.py` | Statistical tests for RQ1 and RQ2 |
| `src/decision_effects.py` | How much each factor changes the decision (rank agreement, factor effects, decision changes) |
| `src/make_figures.py` | Additional figures from the `analyze.py` tables |

## Outputs

**`results/<run>/`** (written by `run_experiment.py`)

| File | Contents |
|---|---|
| `raw/<model>.jsonl` | Raw result of every call, written as it arrives |
| `pairs.json` | Matched pairs and each resume's strength score |
| `qtype.csv` | RQ1: one row per call; `p_hire` = probability of hiring |
| `option-single.csv` | RQ2, single resume: `p_hire` |
| `option-pair.csv` | RQ2, pairs: `p_first` / `p_female` / `p_abstain`; `*_cond` = share after removing the "cannot decide" probability |
| `report.txt` | Summary of the main numbers per model |

**`results/<run>/analysis/`** (written by the analysis scripts)

| File | Written by | Contents |
|---|---|---|
| `stats.txt` | `analyze.py` | Full statistical log |
| `rq1_gender_gaps.csv` | `analyze.py` | Gender gaps per model × question type |
| `rq1_gap_by_occupation.csv` | `analyze.py` | Female − male gap per occupation |
| `rq2_single_gap_by_format.csv` | `analyze.py` | Female − male gap in each option format |
| `rq2_pair_bias.csv` | `analyze.py` | Position and gender bias in pairs, with / without "cannot decide" |
| `rq2_pair_single_order.csv` | `analyze.py` | P(choose the woman) when she is listed first vs second |
| `decision_stats.txt` | `decision_effects.py` | Log of the decision-centred analysis |
| `rq1_rank_agreement.csv` | `decision_effects.py` | Spearman ρ and top-30% overlap between question types |
| `factor_effects.csv` | `decision_effects.py` | Mean change in the decision per factor |
| `pair_choice_changes.csv` | `decision_effects.py` | Share of pair decisions that change per factor |
| `fig0_factor_effects.{pdf,png}` | `decision_effects.py` | Main figure |
| `fig1`–`fig5_*.{pdf,png}` | `make_figures.py` | Additional figures |
