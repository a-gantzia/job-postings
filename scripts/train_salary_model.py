"""Train the salary model, compare it with baselines by 5-fold CV, save it and its report.

python scripts/train_salary_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from techsight.data import load_postings  # noqa: E402
from techsight.salary_model import MODEL_PATH, SalaryModel  # noqa: E402

REPORT_PATH = ROOT / "reports" / "salary_model.json"


def main() -> None:
    postings = load_postings()
    model = SalaryModel.train(postings)
    model.save(MODEL_PATH)
    report = {
        "rows": model.n_rows,
        "target": "annual salary in USD (Glassdoor estimate, hourly x 2080, monthly x 12)",
        "cv": "5-fold KFold, shuffle, seed 42; scores in dollars on out-of-fold predictions",
        "selected_model": model.name,
        "range_multipliers_p10_p90": [round(x, 3) for x in model.band],
        "n_skill_features": len(model.features.skills),
        "scores": {
            name: {k: round(v, 3) for k, v in s.items()} for name, s in model.cv_scores.items()
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
