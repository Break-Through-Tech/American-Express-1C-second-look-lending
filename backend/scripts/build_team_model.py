"""Export the team's final models' scores so the app can run them (no retraining, nothing to unpickle at runtime).

Run once with the team repo's environment (it needs lightgbm and the team repo's saved models):

    .venv/Scripts/python.exe backend/scripts/build_team_model.py      (from the repo root; --team-repo to point elsewhere)

Writes backend/artifacts/team_model/scores.parquet, one row per applicant for weeks 80-107:
    case_id, WEEK_NUM, thin_file, target (NaN for test weeks), pd_primary, p_base
- pd_primary: stage 1, the team's logistic regression (notebook 01)
- p_base:     stage 2 before calibration, the LightGBM base model (lightgbm_calibrated_base.txt)
The app calibrates p_base itself, refitting the calibration week by week (app/team_model.py).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--team-repo", default=str(Path(__file__).resolve().parents[2]),
                    help="repo with notebooks/model_building and data/processed (default: this repo)")
args = parser.parse_args()

team = Path(args.team_repo)
mb = team / "notebooks" / "model_building"
sys.path.insert(0, str(mb / "lightgbm"))
from recalibrate import base_scores  # noqa: E402  (team repo: notebooks/model_building/lightgbm/recalibrate.py)

valid = pd.read_parquet(team / "data" / "processed" / "features_train.parquet")
valid = valid[valid["WEEK_NUM"] >= 80]
test = pd.read_parquet(team / "data" / "processed" / "features_test.parquet")
primary = pd.concat([pd.read_parquet(mb / "artifacts" / f"primary_predictions_{s}.parquet")[["case_id", "pd_primary"]]
                     for s in ("valid", "test")])

rows = []
for df in (valid, test):
    rows.append(df[["case_id", "WEEK_NUM", "thin_file"]].assign(
        target=df["target"] if "target" in df else float("nan"), p_base=base_scores(df)))
out = pd.concat(rows).merge(primary, on="case_id", validate="one_to_one")

dest = Path(__file__).resolve().parent.parent / "artifacts" / "team_model"
dest.mkdir(parents=True, exist_ok=True)
out.to_parquet(dest / "scores.parquet", index=False)
print(f"saved {len(out):,} rows (weeks {out.WEEK_NUM.min()}-{out.WEEK_NUM.max()}) to {dest / 'scores.parquet'}")
