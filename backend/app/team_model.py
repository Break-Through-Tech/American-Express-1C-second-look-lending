"""Our team's saved LightGBM (notebooks/model_building/02_lightgbm.ipynb), loaded as-is instead of retrained.

The model files in backend/team_model/ are copied unchanged from notebooks/model_building/lightgbm/:
  lightgbm_calibrated_base.txt + calibration.json  -> recommended model (weeks 0-67 + per-segment calibration)
  lightgbm_final.txt                                -> main LightGBM on weeks 0-79, no calibration
  model_inputs.json                                 -> the 55 inputs and the category lists

Scoring follows notebooks/model_building/lightgbm/score.py. The app hands the model rows in its own feature
format, so prepare() looks each applicant up in our team's feature table (team_features.py) by case_id and copies
over any field the app changed (what-if edits, online applications), then recomputes our derived ratios.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from app import config, features, team_features
from app.models import PDModel

TEAM_DIR = config.BACKEND_DIR / "team_model"

# App feature name -> our feature name, for fields the app can edit or fill from an online application form
APP_TO_TEAM = {
    "mainoccupationinc_384A": "mainoccupationinc_384A",
    "credamount_770A": "credamount_770A",
    "annuity_780A": "annuity_780A",
    "days_employed_700P": "days_employed_700P",
    "age_years": "age_years",
    "riskassesment_940T": "riskassesment_940T",
    "numberofqueries_146L": "numberofqueries_146L",
    "prev_app_count": "prev_app_count",
    "bureau_rowcount": "cb_contract_count",
    "bureau_pmts_dpdvalue_108P_max": "cb_dpd_max",
    "bureau_pmts_dpdvalue_108P_mean": "cb_dpd_mean",
    "tax_rowcount": "tax_record_count",
    "tax_amount_4527230A_mean": "tax_amount_mean",
    "tax_amount_4527230A_max": "tax_amount_max",
    "tax_amount_4527230A_sum": "tax_amount_sum",
    "person_count": "person_count",
    "person_mainoccupationinc_384A_sum": "person_income_sum",
}

_lookup = {}


def read_json(name):
    return json.loads((TEAM_DIR / name).read_text())


def team_table():
    """Our features for every train and test applicant, indexed by case_id."""
    if "team" not in _lookup:
        both = pd.concat([team_features.load_features("train"), team_features.load_features("test")], ignore_index=True)
        _lookup["team"] = both.set_index("case_id")
    return _lookup["team"]


def app_reference():
    """The app's own value of each mapped field per case_id, to spot what the app has changed."""
    if "app" not in _lookup:
        cols = ["case_id"] + list(APP_TO_TEAM)
        both = pd.concat([features.load_features(s).reindex(columns=cols) for s in ("train", "test")], ignore_index=True)
        _lookup["app"] = both.set_index("case_id").astype(float)
    return _lookup["app"]


def typical_rows():
    """A typical thin-file and established applicant in our format, for online applications we have no data on."""
    if "typical" not in _lookup:
        train = team_features.load_features("train")
        rows = {}
        for flag in (0, 1):
            seg = train[train["thin_file"] == flag]
            row = seg.median(numeric_only=True)
            for col in seg.columns.difference(row.index):
                mode = seg[col].mode()
                row[col] = mode.iloc[0] if len(mode) else np.nan
            rows[flag] = row
        _lookup["typical"] = rows
    return _lookup["typical"]


class BoosterAdapter:
    """Gives a saved lgb.Booster the LGBMClassifier methods the rest of the app calls."""

    def __init__(self, booster):
        self.booster_ = booster

    def predict_proba(self, X, num_iteration=None, pred_contrib=False):
        if pred_contrib:
            return self.booster_.predict(X, num_iteration=num_iteration, pred_contrib=True)
        p = self.booster_.predict(X, num_iteration=num_iteration)
        return np.column_stack([1 - p, p])

    def predict(self, X, raw_score=False, num_iteration=None):
        return self.booster_.predict(X, raw_score=raw_score, num_iteration=num_iteration)


class SavedTeamModel(PDModel):
    """Our saved model, scored exactly like score.py. use_calibration picks the recommended or the main model."""

    def __init__(self, params=None):
        params = {**DEFAULT_PARAMS, **(params or {})}
        inputs = read_json("model_inputs.json")
        best = read_json("best_params.json")
        self.categories = inputs["categorical_categories"]
        self.model_type = "team_saved"
        self.feature_cols = inputs["features"]
        self.cat_cols = list(self.categories)
        self.num_cols = [c for c in self.feature_cols if c not in self.cat_cols]
        self.use_calibration = bool(params["use_calibration"])
        self.learning_curve = []
        self.solver_iterations = None

        calibration = read_json("calibration.json")
        model_file = calibration["base_model"] if self.use_calibration else "lightgbm_final.txt"
        self.model = BoosterAdapter(lgb.Booster(model_file=str(TEAM_DIR / model_file)))
        self.best_iteration = self.model.booster_.current_iteration()
        self.segment_calibration = calibration["segments"] if self.use_calibration else None
        self.trained_on_weeks = "0-67" if self.use_calibration else "0-79"

        # Shown on the Insights pages: our tuned settings plus the switch
        lgb_params = best["lightgbm"]["params"]
        self.params = {
            "use_calibration": self.use_calibration,
            "model_file": model_file,
            "n_estimators": self.best_iteration,
            "learning_rate": lgb_params["learning_rate"],
            "num_leaves": lgb_params["num_leaves"],
            "min_child_samples": lgb_params["min_child_samples"],
            "colsample_bytree": lgb_params["feature_fraction"],
            "subsample": lgb_params["bagging_fraction"],
            "reg_lambda": lgb_params["lambda_l2"],
            "early_stopping_rounds": 0,
        }

    def team_rows(self, df):
        """Our feature rows for the applicants in df, with any field the app changed copied over."""
        ids = df["case_id"].astype("int64").to_numpy()
        table = team_table()
        known = np.isin(ids, table.index.to_numpy())
        rows = table.reindex(ids).reset_index()

        # Applicants we have no data on (online applications): start from a typical applicant of their segment
        if (~known).any():
            thin = df["thin_file"].fillna(0).astype(int).to_numpy()
            for i in np.flatnonzero(~known):
                for col, value in typical_rows()[thin[i]].items():
                    if col in rows.columns and col != "case_id":
                        rows.at[i, col] = value
                rows.at[i, "thin_file"] = thin[i]

        reference = app_reference().reindex(ids)
        changed_any = ~known
        for app_col, team_col in APP_TO_TEAM.items():
            if app_col not in df:
                continue
            new = pd.to_numeric(df[app_col], errors="coerce").to_numpy(dtype=float)
            old = reference[app_col].to_numpy(dtype=float)
            same = np.isclose(new, old, equal_nan=True)
            changed = ~known | ~same
            rows.loc[changed, team_col] = new[changed]
            changed_any = changed_any | changed

        if changed_any.any():
            self.fix_up(rows, changed_any)
        return rows

    @staticmethod
    def fix_up(rows, mask):
        """Re-apply our caps and recompute our derived features for rows the app changed (notebooks 03 + 04)."""
        caps = team_features.fit_caps_cached()
        for col, (low, high) in caps.iterrows():
            rows.loc[mask, col] = rows.loc[mask, col].clip(low, high)
        ratio = team_features.ratio
        r = rows.loc[mask]
        rows.loc[mask, "credit_to_income"] = ratio(r["credamount_770A"], r["mainoccupationinc_384A"])
        rows.loc[mask, "annuity_to_income"] = ratio(r["annuity_780A"], r["mainoccupationinc_384A"])
        rows.loc[mask, "annuity_to_credit"] = ratio(r["annuity_780A"], r["credamount_770A"])
        rows.loc[mask, "tax_to_declared_income"] = ratio(r["tax_amount_mean"], r["mainoccupationinc_384A"])
        rows.loc[mask, "has_coapplicant"] = (r["person_count"] > 1).astype(int)
        rows.loc[mask, "thin_file"] = (r["cb_contract_count"] == 0).astype(int)
        # No records means no values from that table
        for count_col, prefix in [("cb_contract_count", "cb_"), ("prev_app_count", "prev_"), ("tax_record_count", "tax_")]:
            empty = mask & (rows[count_col] == 0)
            if empty.any():
                for col in [c for c in rows.columns if c.startswith(prefix) and c != count_col]:
                    rows.loc[empty, col] = 0 if "_count" in col else np.nan

    def prepare(self, df, rows=None):
        """Select our 55 features and give text columns the exact category lists used in training (score.py)."""
        rows = self.team_rows(df) if rows is None else rows
        X = rows[self.feature_cols].copy()
        for col, cats in self.categories.items():
            X[col] = pd.Categorical(X[col].astype(object), categories=cats)
        for col in self.num_cols:
            X[col] = pd.to_numeric(X[col], errors="coerce")
        return X

    def raw_pd(self, df):
        return self.model.predict_proba(self.prepare(df))[:, 1]

    def predict_pd(self, df):
        rows = self.team_rows(df)
        p = self.model.predict_proba(self.prepare(df, rows))[:, 1]
        if not self.segment_calibration:
            return p
        # p_calibrated = 1 / (1 + exp(-(a * log(p / (1 - p)) + b))), a and b per segment (score.py)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        log_odds = np.log(p / (1 - p))
        thin = rows["thin_file"].fillna(0).astype(int).to_numpy() == 1
        out = np.empty_like(p)
        for name, mask in [("thin_file", thin), ("established", ~thin)]:
            a, b = self.segment_calibration[name]["a"], self.segment_calibration[name]["b"]
            out[mask] = 1 / (1 + np.exp(-(a * log_odds[mask] + b)))
        return out

    def compute_learning_curve(self, df, step=20):
        """Validation AUC as trees are added, for the Insights page (no training happens)."""
        from sklearn.metrics import roc_auc_score
        X, y = self.prepare(df), df["target"].astype(int)
        trees = list(range(step, self.best_iteration, step)) + [self.best_iteration]
        self.learning_curve = [{"trees": k, "auc": float(roc_auc_score(y, self.model.predict(X, num_iteration=k)))}
                               for k in trees]
        return self.learning_curve


DEFAULT_PARAMS = {"use_calibration": True}
