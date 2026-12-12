"""Exports the small data pack the Streamlit demo (streamlit_app/) runs on.

The Streamlit app cannot carry the 525 MB dataset, so it works from what the main app has already computed:
test-week predictions from the primary and Second Look models, the published policies, a few hundred sample
applicants with our team's 55 features, and our team's saved model files.

Run from backend/ after training and publishing in the main app:
    .venv/bin/python scripts/export_streamlit_data.py
"""
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import analysis, config, scoring, storage, team_model  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "streamlit_app" / "data"
SAMPLES_PER_STORY = 60
SEED = 7


def run_scores(run_id):
    """Raw PD and the run's own published-policy PD (its calibrator) for every test applicant."""
    df = storage.load_predictions(run_id, "test")
    calibrator = joblib.load(storage.run_folder(run_id) / "calibrator.joblib")
    df["pd_cal"] = calibrator.transform(df)
    return df.set_index("case_id")


def main():
    roles = storage.get_model_roles()
    primary_id, second_id = roles["primary"], roles["second_look"]
    settings = scoring.get_settings()
    OUT.mkdir(parents=True, exist_ok=True)

    primary, second = run_scores(primary_id), run_scores(second_id)
    preds = pd.DataFrame({
        "case_id": primary.index.astype("int64"),
        "week": primary["WEEK_NUM"].astype("int16").values,
        "thin_file": primary["thin_file"].astype("int8").values,
        "target": primary["target"].astype("int8").values,
        "primary_pd": primary["pd"].astype("float32").values,
        "primary_pd_cal": primary["pd_cal"].astype("float32").values,
        "second_pd": second.loc[primary.index, "pd"].astype("float32").values,
        "second_pd_cal": second.loc[primary.index, "pd_cal"].astype("float32").values,
    })
    preds.to_parquet(OUT / "predictions.parquet", index=False, compression="zstd")

    def run_meta(run_id):
        info = storage.get_run(run_id)
        published = analysis.get_policy_analysis(run_id)
        return {
            "run_id": run_id,
            "name": info["name"],
            "model_name": info.get("model_name"),
            "trees": info.get("best_iteration"),
            "n_features": info.get("n_features"),
            "thresholds": published["options"]["thresholds"],
            "calibration": published["options"]["calibration"],
        }

    meta = {
        "test_weeks": [int(preds["week"].min()), int(preds["week"].max())],
        "gain_repaid": config.GAIN_REPAID,
        "loss_default": config.LOSS_DEFAULT,
        "primary_cutoff": settings["primary_cutoff"],
        "review_band": settings["review_band"],
        "ceiling": analysis.get_policy_analysis(second_id)["options"]["ceiling"],
        "primary": run_meta(primary_id),
        "second_look": run_meta(second_id),
    }
    meta["second_look_calibrator"] = calibrator_numbers(second_id)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))

    # Sample applicants for the Applicant page, one group per kind of outcome
    p = preds.set_index("case_id")
    cutoff = np.where(p["thin_file"] == 1, meta["second_look"]["thresholds"]["thin_file"],
                      meta["second_look"]["thresholds"]["established"])
    primary_ok = p["primary_pd"] < meta["primary_cutoff"]
    second_ok = p["second_pd_cal"] < cutoff
    review = ~primary_ok & ~second_ok & (p["second_pd_cal"] - cutoff <= meta["review_band"])
    story = np.select(
        [primary_ok, second_ok, review],
        ["approved", "second_look", "in_review"],
        default="declined",
    )
    p = p.assign(story=story)
    rng = np.random.default_rng(SEED)
    picks = []
    for name in ["approved", "second_look", "in_review", "declined"]:
        ids = p.index[p["story"] == name].to_numpy()
        picks.extend(rng.choice(ids, size=min(SAMPLES_PER_STORY, len(ids)), replace=False))

    features = pd.read_parquet(storage_features_path("team_test_features.parquet"))
    inputs = team_model.read_json("model_inputs.json")
    keep = ["case_id", "thin_file"] + inputs["features"]
    samples = features.set_index("case_id").loc[picks].reset_index()[keep]
    samples = samples.merge(p[["story", "target"]].reset_index(), on="case_id")
    samples.to_parquet(OUT / "samples.parquet", index=False)

    model_dir = OUT / "team_model"
    model_dir.mkdir(exist_ok=True)
    for name in ["lightgbm_calibrated_base.txt", "calibration.json", "model_inputs.json"]:
        shutil.copy(team_model.TEAM_DIR / name, model_dir / name)

    print(f"Wrote {OUT}")
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(OUT)}  {f.stat().st_size / 1e6:.2f} MB")


def calibrator_numbers(run_id):
    """The published calibrator as plain numbers, so Streamlit can redo it without this app's code.
    Platt per segment: p = sigmoid(coef * logit(pd) + intercept); then drift: logit += slope * (week - mean_week)."""
    cal = joblib.load(storage.run_folder(run_id) / "calibrator.joblib")
    if cal.method != "platt" or not cal.per_segment:
        raise ValueError("The Streamlit app only reproduces per-segment Platt calibration.")
    segs = {}
    for key, name in [(0, "established"), (1, "thin_file")]:
        model = cal.models[key]
        segs[name] = {"coef": float(model.coef_[0][0]), "intercept": float(model.intercept_[0]),
                      "drift_per_week": float(cal.trend[key]) if cal.drift else 0.0}
    return {"segments": segs, "validation_mean_week": cal.val_mean_week}


def storage_features_path(name):
    return Path(__file__).resolve().parents[1] / "artifacts" / "features" / name


if __name__ == "__main__":
    main()
