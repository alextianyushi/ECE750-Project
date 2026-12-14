# Same Resume, Different Verdict

**How question and option design change the hiring decisions of decision models.**
ECE750T final research project, University of Waterloo, Fall 2026, by Tianyu Shi.

A hiring decision should depend on the applicant, not on how the question is asked. We test
three decision models (Gemini Decision 1, GPT-6 Luna and Jev) on 300 JobFair resumes
(35,100 API calls). We vary the question type and the answer options, and use a gender label
on the resume, the factor that fairness audits usually test, as a reference point.

## Main findings

- **Question type matters more than gender.** In every model, switching between a yes/no,
  choice and score question moved decisions more than the gender label did. It changed up to
  46% of the resumes a model would place in its top 30%.
- **Applicant order matters much more than gender.** When choosing between two equally
  qualified applicants, every model favoured the one listed first. Swapping the order changed
  the chosen applicant in 12–55% of cases, compared with 4–6% for swapping the gender labels.
- **One-order audits can reach opposite verdicts.** GPT-6 Luna picks the woman with
  probability 0.77 when she is listed first, but 0.27 when she is listed second.
- **The gender effect is small but consistent:** 0.4–2.2 percentage points, always in favour
  of the female-labelled resume.

## Repository structure

| Folder | Contents |
|---|---|
| [`Proposal/`](Proposal/) | Research proposal (LaTeX) |
| [`Dataset/`](Dataset/) | The 300 JobFair resumes (`train.csv`) and the JobFair paper |
| [`experiments/`](experiments/) | Experiment code, raw results, analysis tables and figures (see its [README](experiments/README.md)) |
| [`Report/`](Report/) | Final report ([`final-report.pdf`](Report/final-report.pdf)) and its LaTeX source |
| [`Slides/`](Slides/) | Presentation slides (PowerPoint and PDF) and the recorded presentation video |

## Reproducing the results

The analysis runs from the saved results, with no API calls:

```bash
cd experiments
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/analyze.py results/full
python src/decision_effects.py results/full
python src/make_figures.py results/full
```

To collect new data from the models, see [`experiments/README.md`](experiments/README.md).

## Data

Resumes and the gender treatment come from JobFair: Wang et al., *JobFair: A Framework for
Benchmarking Gender Hiring Bias in Large Language Models*, Findings of EMNLP 2024
(paper in [`Dataset/`](Dataset/)).
