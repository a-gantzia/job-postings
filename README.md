# TechSight

A Streamlit app that helps people looking for data and machine learning jobs in the US see what
the market pays, estimate a fair salary for their profile, and find postings that match their
skills.

Built as a team project by [@a-gantzia](https://github.com/a-gantzia),
[@mattea777](https://github.com/mattea777) and [@bjiro](https://github.com/bjiro).

## Data

767 job postings for data scientist, data analyst, data engineer and machine learning engineer
roles, scraped from Glassdoor in 2022 and 2023 (`data/clean_job_postings_w_salary.csv`), plus a
per-state cost-of-living table (`data/salary_cost_of_living.csv`). The raw scrapes are in
`data/*.csv`.

The target is Glassdoor's salary estimate for each posting, turned into dollars per year
(hourly × 2080, monthly × 12). Annual salaries run from $27,040 to $297,000.

## Salary model

`techsight/salary_model.py` predicts log annual salary from seniority, company size and revenue,
role, state, company type and sector, 15 programming languages and the 53 skills that appear in
at least 100 postings. Three models are compared with 5-fold cross-validation (shuffled, seed 42),
scored in dollars on out-of-fold predictions:

| Model | Mean abs. error | Median abs. error | R² | Within 20% |
| --- | ---: | ---: | ---: | ---: |
| Median salary (baseline) | $28,553 | $22,765 | -0.03 | 49.0% |
| Ridge regression | $22,281 | $16,674 | 0.33 | 60.4% |
| **Gradient boosting** | **$20,151** | **$14,339** | **0.38** | **63.8%** |

Gradient boosting is used in the app. Its 80% range comes from the 10th and 90th percentiles of
the out-of-fold ratio of actual to predicted salary (0.73× to 1.37× the estimate). These numbers
are written by `scripts/train_salary_model.py` to `reports/salary_model.json`.

**Limitations.** 767 postings is a small sample, and the model was picked on the same folds it
is scored on, so the scores are slightly optimistic. Glassdoor estimates are themselves modelled,
not offered salaries. The postings are a snapshot of 2022 and 2023.

This replaces an earlier classifier that sorted salaries into six equal-width bands; it reached
99.8% training accuracy but 59.9% test accuracy, a sign of heavy overfitting
(`notebooks/Model_v2.ipynb`).

## App

- **Job market:** salary by state and after living costs, salary by seniority, and the languages
  and words that postings mention most.
- **Salary estimator:** the model above, plus an optional estimate from a free-text job
  description using a text classifier fine-tuned by the team and hosted on Hugging Face
  (bring your own API token).
- **Job recommender:** TF-IDF over each posting's skills, languages and location, ranked by
  cosine similarity to what you enter.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/train_salary_model.py   # optional; the app trains the model if it is missing
streamlit run app.py
```

Checks, also run by GitHub Actions on every push and pull request:

```bash
ruff check . && ruff format --check .
pytest                                  # 22 tests, including every app page
pre-commit install                      # optional: run ruff before each commit
```

Dependabot keeps the Python packages and GitHub Actions up to date.

## Structure

```
app.py                       Streamlit app
techsight/data.py            loading, salary parsing, per-state summaries
techsight/salary_model.py    features, model comparison, saved model
techsight/recommender.py     job recommender
techsight/description_salary.py  Hugging Face description classifier client
techsight/plots.py           charts
scripts/train_salary_model.py
tests/
notebooks/                   the team's original exploration (see below)
```

The notebooks are kept as a record of the exploration. They read pickled files that the package
now replaces, so they don't run as they are.
