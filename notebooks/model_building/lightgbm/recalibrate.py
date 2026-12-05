"""Keep the calibration current: refit it on the most recent weeks whose outcomes are known, then score the next week.

Thin-file default keeps drifting down over time, so a calibration fitted once (weeks 68-79) slowly becomes too
pessimistic. The fix is cheap: the LightGBM model stays the same, and only the two calibration numbers per segment
(a, b in calibration.json) are refitted as new outcomes arrive.

Usage (from notebooks/model_building/lightgbm/, or with that folder on sys.path):

    from recalibrate import base_scores, fit_calibration, apply_calibration, rolling_recalibration

    df["p_base"] = base_scores(df)                       # uncalibrated base-model PD (needs the model inputs)
    cal = fit_calibration(p_base, y, thin)               # {"thin_file": {"a", "b"}, "established": {"a", "b"}}
    pd_cal = apply_calibration(cal, p_base, thin)

    # Week-by-week loop: for each new week, refit on the last `window` labelled weeks, then score that week.
    scored, history = rolling_recalibration(history_df, new_df, window=12, lag=0)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from score import _load, prepare

SEGMENTS = {"thin_file": 1, "established": 0}
EPS = 1e-6


def base_scores(df):
    """Uncalibrated probability of default from the calibrated model's base (lightgbm_calibrated_base.txt)."""
    return np.clip(_load()["base"].predict(prepare(df)), EPS, 1 - EPS)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_calibration(p_base, y, thin):
    """Platt scaling on the base model's log-odds, fitted separately for thin-file and established applicants."""
    x, y, thin = _logit(p_base), np.asarray(y), np.asarray(thin)
    out = {}
    for name, flag in SEGMENTS.items():
        mask = thin == flag
        # Large C = (almost) no regularisation, matching the original calibration in notebook 02
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(x[mask].reshape(-1, 1), y[mask])
        out[name] = {"a": float(lr.coef_[0][0]), "b": float(lr.intercept_[0]), "n": int(mask.sum())}
    return out


def apply_calibration(cal, p_base, thin):
    """Calibrated probability of default: 1 / (1 + exp(-(a * logit(p) + b))), with a, b per segment."""
    x, thin = _logit(p_base), np.asarray(thin)
    out = np.empty_like(x)
    for name, flag in SEGMENTS.items():
        mask = thin == flag
        out[mask] = 1 / (1 + np.exp(-(cal[name]["a"] * x[mask] + cal[name]["b"])))
    return out


def rolling_recalibration(history, new, window=12, lag=0):
    """Score `new` one week at a time, refitting the calibration before each week.

    history: labelled rows from before `new` (columns WEEK_NUM, thin_file, target, p_base); the first fits use them.
    new:     the weeks to score, in order (same columns; their `target` becomes known as the loop moves on).
    window:  how many recent labelled weeks each fit uses.
    lag:     how many weeks it takes for outcomes to become known (0 = known by the next week).

    Returns (new with a `pd_recalibrated` column, one row per week with the a, b used).
    """
    known = pd.concat([history, new], ignore_index=True)
    scored, log = [], []
    for week in sorted(new["WEEK_NUM"].unique()):
        last_known = week - 1 - lag
        train = known[known["WEEK_NUM"].between(last_known - window + 1, last_known)]
        cal = fit_calibration(train["p_base"], train["target"], train["thin_file"])
        batch = new[new["WEEK_NUM"] == week].copy()
        batch["pd_recalibrated"] = apply_calibration(cal, batch["p_base"], batch["thin_file"])
        scored.append(batch)
        log.append({"week": int(week), "fit_weeks": f"{int(train['WEEK_NUM'].min())}-{int(train['WEEK_NUM'].max())}",
                    **{f"{seg}_{k}": cal[seg][k] for seg in SEGMENTS for k in ("a", "b")}})
    return pd.concat(scored), pd.DataFrame(log).set_index("week")
