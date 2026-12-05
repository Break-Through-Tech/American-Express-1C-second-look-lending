"""The team's final pipeline inside the app, with the calibration refitted as each new week of outcomes comes in.

Stage 1: the team's logistic regression (pd_primary).
Stage 2 (second look): the team's LightGBM base model (p_base), calibrated per segment with Platt scaling.

The LightGBM model never changes. Before a week is scored, the calibration (two numbers, a and b, per segment) is
refitted on the most recent WINDOW weeks whose outcomes are known: validation weeks 80-91 to start, then every test
week the pipeline has already processed. Thin-file default drifts down over time, so fitting once (weeks 68-79) slowly
becomes too pessimistic; refitting weekly keeps the second look honest (team repo, notebook 08 section 4).

Scores come from artifacts/team_model/scores.parquet, built by scripts/build_team_model.py.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from app import config, features, storage

TEAM_DIR = config.ARTIFACTS_DIR / "team_model"
SCORES_PATH = TEAM_DIR / "scores.parquet"
HISTORY_PATH = TEAM_DIR / "calibration_history.json"
WINDOW = 12                     # weeks of known outcomes each refit uses
CUTOFF = config.BREAKEVEN_PD    # second look approves below the 20% break-even for both segments
SEGMENTS = {"thin_file": 1, "established": 0}
EPS = 1e-6


def available():
    return SCORES_PATH.exists()


@lru_cache(maxsize=1)
def _scores():
    df = pd.read_parquet(SCORES_PATH)
    solution = features.load_solution()                      # test-week outcomes, known once a week is processed
    test = df["target"].isna()
    df.loc[test, "target"] = df.loc[test, "case_id"].map(solution)
    return df.set_index("case_id")


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_calibration(p_base, y, thin):
    x, y, thin = _logit(p_base), np.asarray(y), np.asarray(thin)
    out = {}
    for name, flag in SEGMENTS.items():
        mask = thin == flag
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(x[mask].reshape(-1, 1), y[mask])
        out[name] = {"a": float(lr.coef_[0][0]), "b": float(lr.intercept_[0])}
    return out


def apply_calibration(cal, p_base, thin):
    x, thin = _logit(p_base), np.asarray(thin)
    out = np.empty_like(x)
    for name, flag in SEGMENTS.items():
        mask = thin == flag
        out[mask] = 1 / (1 + np.exp(-(cal[name]["a"] * x[mask] + cal[name]["b"])))
    return out


# Calibration history: one fit per scored week, saved so the audit trail and the API can show it

def history():
    return storage.read_json(HISTORY_PATH) or {}


def reset():
    HISTORY_PATH.unlink(missing_ok=True)


def known_weeks(processed_weeks):
    """Weeks whose outcomes the bank knows: the validation weeks, plus test weeks already through the pipeline."""
    return sorted({w for w in range(80, 92)} | {int(w) for w in processed_weeks})


def recalibrate_for(week, processed_weeks):
    """Refit the calibration on the latest WINDOW known weeks before `week`, save it, and return it."""
    df = _scores()
    weeks = [w for w in known_weeks(processed_weeks) if w < week][-WINDOW:]
    train = df[df["WEEK_NUM"].isin(weeks)]
    cal = fit_calibration(train["p_base"], train["target"], train["thin_file"])
    th = train["thin_file"] == 1
    entry = {"week": int(week), "fit_weeks": [int(min(weeks)), int(max(weeks))], "n": int(len(train)), **cal,
             "thin_file_actual_default": float(train.loc[th, "target"].mean())}
    hist = history()
    hist[str(week)] = entry
    storage.save_json(HISTORY_PATH, hist)
    return entry


def calibration_for(week, processed_weeks):
    return history().get(str(week)) or recalibrate_for(week, processed_weeks)


# Scores in the shape the app's workflow expects

def primary_scores():
    df = _scores()
    return df.loc[df["WEEK_NUM"] >= 92, "pd_primary"]


def second_look_scores(case_ids, processed_weeks):
    """Calibrated risk and cut-off for these applicants, each with the calibration fitted for its own week."""
    df = _scores()
    rows = df.loc[df.index.intersection(list(case_ids))]
    out = []
    for week, part in rows.groupby("WEEK_NUM"):
        cal = calibration_for(int(week), processed_weeks)
        out.append(pd.DataFrame({"pd_calibrated": apply_calibration(cal, part["p_base"], part["thin_file"]),
                                 "cutoff": CUTOFF}, index=part.index))
    return pd.concat(out) if out else pd.DataFrame(columns=["pd_calibrated", "cutoff"])


def describe(entry):
    """One line for the audit trail."""
    t, e = entry["thin_file"], entry["established"]
    return (f"Second-look calibration refitted on weeks {entry['fit_weeks'][0]}-{entry['fit_weeks'][1]} "
            f"({entry['n']:,} known outcomes): thin-file a={t['a']:.3f}, b={t['b']:.3f}; "
            f"established a={e['a']:.3f}, b={e['b']:.3f}")
