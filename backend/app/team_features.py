"""Our team's feature table, ported from our notebooks so our saved LightGBM gets exactly the inputs it was trained on.

  notebooks/03_clean_missing_outliers.ipynb -> load_applicant(), cap_outliers()
  notebooks/04_feature_engineering.ipynb    -> applicant_features() ... build_features()

The feature functions are copied unchanged from notebook 04. Only the file paths differ: the CSVs come from the
app's dataset folder (config.CSV_DIR) and the result is cached next to the app's own feature tables.
"""
import numpy as np
import pandas as pd

from app import config

# Weeks 80-91 were our out-of-time validation set, so caps are fitted on weeks < 80 only (notebook 03)
VALID_START_WEEK = 80
CAP_COLUMNS = ["mainoccupationinc_384A", "credamount_770A", "annuity_780A", "days_employed_700P"]

_cache = {}


# Notebook 03: applicant table (base + static_0) with outliers capped

def load_applicant(split):
    raw = config.CSV_DIR
    base = pd.read_csv(raw / split / f"{split}_base.csv")
    static = pd.concat(
        [pd.read_csv(raw / split / f"{split}_static_0_{i}.csv") for i in (0, 1)],
        ignore_index=True,
    )
    df = base.merge(static, on="case_id", how="left", validate="one_to_one")
    df["date_decision"] = pd.to_datetime(df["date_decision"])
    df["birth_259D"] = pd.to_datetime(df["birth_259D"])
    return df.drop(columns=["MONTH"])


def fit_caps(train):
    fit_rows = train["WEEK_NUM"] < VALID_START_WEEK
    caps = train.loc[fit_rows, CAP_COLUMNS].quantile([0.01, 0.99]).T
    caps.columns = ["low", "high"]
    return caps


def fit_caps_cached():
    """The same caps as build_all(), kept in memory for rescoring edited applicants."""
    if "caps" not in _cache:
        _cache["caps"] = fit_caps(pd.read_csv(config.CSV_DIR / "train" / "train_base.csv", usecols=["case_id", "WEEK_NUM"])
                                  .merge(pd.concat([pd.read_csv(config.CSV_DIR / "train" / f"train_static_0_{i}.csv",
                                                                usecols=["case_id"] + CAP_COLUMNS) for i in (0, 1)]),
                                         on="case_id", how="left"))
    return _cache["caps"]


def cap_outliers(df, caps):
    df = df.copy()
    for col, (low, high) in caps.iterrows():
        df[col] = df[col].clip(low, high)   # NaN stays NaN
    return df


# Notebook 04: feature engineering (unchanged)

def read_table(split, name):
    """Load a raw table, stacking fragments like train_credit_bureau_a_1_0/_1."""
    folder = config.CSV_DIR / split
    files = sorted(folder.glob(f"{split}_{name}.csv")) + sorted(folder.glob(f"{split}_{name}_[0-9].csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def ratio(a, b):
    return a / b.replace(0, np.nan)


def applicant_features(app):
    """Ratios on the application itself: affordability is more telling than raw amounts."""
    out = app[["case_id"]].copy()
    out["age_years"] = (app["date_decision"] - app["birth_259D"]).dt.days / 365.25
    out["credit_to_income"] = ratio(app["credamount_770A"], app["mainoccupationinc_384A"])
    out["annuity_to_income"] = ratio(app["annuity_780A"], app["mainoccupationinc_384A"])
    out["annuity_to_credit"] = ratio(app["annuity_780A"], app["credamount_770A"])  # ~ 1 / loan term
    return out


def person_features(person):
    """Household view: a co-applicant or second income lowers risk. Available for every applicant."""
    g = person.groupby("case_id")
    out = pd.DataFrame({
        "person_count": g.size(),
        "person_income_sum": g["mainoccupationinc_384A"].sum(min_count=1),
        "person_income_max": g["mainoccupationinc_384A"].max(),
        "person_employed_total_mean": g["empl_employedtotal_800L"].mean(),
    })
    applicant = person[person["personindex_1023L"] == 0].set_index("case_id")
    out["housingtype_772M"] = applicant["housingtype_772M"]
    out["has_coapplicant"] = (out["person_count"] > 1).astype(int)
    return out.reset_index()


def bureau_contract_features(cb1):
    """Past credit contracts: how much they borrowed and how late they paid. Empty for thin-file applicants."""
    cb1 = cb1.assign(overdue_missing=cb1["overdueamountmax_950A"].isna())
    g = cb1.groupby("case_id")
    out = pd.DataFrame({
        "cb_contract_count": g.size(),
        "cb_credamount_sum": g["credamount_770A"].sum(),
        "cb_credamount_mean": g["credamount_770A"].mean(),
        "cb_credamount_max": g["credamount_770A"].max(),
        "cb_overdue_max": g["overdueamountmax_950A"].max(),
        "cb_overdue_mean": g["overdueamountmax_950A"].mean(),
        "cb_overdue_missing_share": g["overdue_missing"].mean(),  # missingness as its own signal
        "cb_dpd_mean": g["pmts_dpdvalue_108P"].mean(),   # typical lateness
        "cb_dpd_max": g["pmts_dpdvalue_108P"].max(),     # worst lateness
    })
    # One count column per contract type (6 masked categories).
    classes = pd.crosstab(cb1["case_id"], cb1["classificationofcontr_13M"]).add_prefix("cb_class_count_")
    return out.join(classes).reset_index()


def bureau_payment_features(cb2):
    """Monthly payment records (depth 2), summarised straight to the applicant level."""
    overdue = cb2["pmts_overdue_1140A"]
    cb2 = cb2.assign(is_overdue=(overdue > 0).where(overdue.notna()))
    g = cb2.groupby("case_id")
    return pd.DataFrame({
        "pay_record_count": g.size(),
        "pay_overdue_sum": g["pmts_overdue_1140A"].sum(min_count=1),
        "pay_overdue_mean": g["pmts_overdue_1140A"].mean(),
        "pay_overdue_max": g["pmts_overdue_1140A"].max(),
        "pay_overdue_share": g["is_overdue"].mean(),  # share of known payments that were late
    }).reset_index()


def previous_application_features(prev, decision_dates):
    """Past applications: how often and how recently they applied, and how those went."""
    prev = prev.merge(decision_dates, on="case_id", how="left")
    prev["approvaldate_319D"] = pd.to_datetime(prev["approvaldate_319D"])
    # Leakage guard: only use history from BEFORE this application's decision.
    prev = prev[~(prev["approvaldate_319D"] >= prev["date_decision"])]
    prev = prev.assign(
        days_before_decision=(prev["date_decision"] - prev["approvaldate_319D"]).dt.days,
        no_approval_date=prev["approvaldate_319D"].isna(),
    )
    g = prev.groupby("case_id")
    out = pd.DataFrame({
        "prev_app_count": g.size(),
        "prev_credamount_mean": g["credamount_590A"].mean(),
        "prev_credamount_max": g["credamount_590A"].max(),
        "prev_credamount_sum": g["credamount_590A"].sum(),
        "prev_days_since_last_approval": g["days_before_decision"].min(),   # recency
        "prev_days_since_first_approval": g["days_before_decision"].max(),  # length of history
        "prev_no_approval_date_count": g["no_approval_date"].sum(),
    })
    status = pd.crosstab(prev["case_id"], prev["status_219L"]).add_prefix("prev_status_count_")
    return out.join(status).reset_index()


def tax_registry_features(tax):
    """Tax records back up declared income; no bureau history needed, so useful for thin-file applicants."""
    g = tax.groupby("case_id")
    return pd.DataFrame({
        "tax_record_count": g.size(),
        "tax_amount_sum": g["amount_4527230A"].sum(),
        "tax_amount_mean": g["amount_4527230A"].mean(),
        "tax_amount_max": g["amount_4527230A"].max(),
        "tax_employer_count": g["name_4527232M"].nunique(),  # job changes / multiple incomes
    }).reset_index()


def build_features(split, app, log=print):
    feats = app.merge(applicant_features(app), on="case_id", validate="one_to_one")
    parts = {
        "static_cb_0": read_table(split, "static_cb_0"),
        "person_1": person_features(read_table(split, "person_1")),
        "credit_bureau_a_1": bureau_contract_features(read_table(split, "credit_bureau_a_1")),
        "credit_bureau_a_2": bureau_payment_features(read_table(split, "credit_bureau_a_2")),
        "applprev_1": previous_application_features(read_table(split, "applprev_1"), app[["case_id", "date_decision"]]),
        "tax_registry_a_1": tax_registry_features(read_table(split, "tax_registry_a_1")),
    }
    for name, part in parts.items():
        feats = feats.merge(part, on="case_id", how="left", validate="one_to_one")
        log(f"  [team {split}] + {name:<18} {part.shape[1] - 1:>2} features, covers {len(part) / len(app):.0%} of applicants")

    count_cols = [c for c in feats.columns if "_count" in c]
    feats[count_cols] = feats[count_cols].fillna(0)
    feats["thin_file"] = (feats["cb_contract_count"] == 0).astype(int)
    feats["tax_to_declared_income"] = ratio(feats["tax_amount_mean"], feats["mainoccupationinc_384A"])

    assert len(feats) == len(app) and feats["case_id"].is_unique
    return feats


# Build once, then cache (memory, then parquet next to the app's feature tables)

def _path(split):
    return config.FEATURES_DIR / f"team_{split}_features.parquet"


def build_all(log=print):
    log("Building our team's feature table (notebooks 03 + 04)...")
    train_app, test_app = load_applicant("train"), load_applicant("test")
    caps = fit_caps(train_app)
    train = build_features("train", cap_outliers(train_app, caps), log)
    test = build_features("test", cap_outliers(test_app, caps), log)
    # Test must have exactly the same feature columns as train (notebook 04)
    test = test.reindex(columns=[c for c in train.columns if c != "target"])
    count_cols = [c for c in test.columns if "_count" in c]
    test[count_cols] = test[count_cols].fillna(0)
    for split, df in [("train", train), ("test", test)]:
        df.to_parquet(_path(split), index=False)
        _cache[split] = df
    log(f"Team features: train {train.shape}, test {test.shape}")


def load_features(split, log=print):
    if split not in _cache:
        if _path(split).exists():
            _cache[split] = pd.read_parquet(_path(split))
        else:
            build_all(log)
    return _cache[split]
