# Overview

This project tests whether a second-look policy can reconsider initially declined applicants, especially those with thin credit files, using synthetic data and a time-based validation set. We evaluated several promising models and second-look policies, then selected a stricter two-stage policy for its balance of simulated profit and inclusion. On validation weeks 80–91, it rescued 32,455 applicants, with $96.76M in simulated profit and a 14.05-percentage-point inclusion gap. These are retrospective results on synthetic data, not real lending outcomes. See Results for the separate $97.118M model result and further limitations.

# Data

The project uses a synthetic, relational Home-Credit-style dataset. According to [data/README.md](data/README.md), it has 1,000,000 training applicants from weeks 0–91 and 200,000 test applicants from weeks 92–107. Test labels are withheld, and the tables join on `case_id`. Thin-file applicants are identified by having no `credit_bureau_a` rows; the data documentation describes them as roughly 30% of applicants.

The documented training default rates are 19.2% overall, 16.4% for established applicants, and 25.6% for thin-file applicants ([data/README.md](data/README.md)). In the saved output of [notebooks/07_drift_and_baseline.ipynb](notebooks/07_drift_and_baseline.ipynb), the thin-file versus established default-rate gap narrows from 14.88 percentage points in weeks 0–22 to 4.10 percentage points in weeks 69–91. This is an exploratory training-data result, not a test-set result.

The preprocessing and modeling workflow is time-based:

1. The raw applicant tables are cleaned and joined; multi-row tables are aggregated by applicant.
2. Features are engineered, then missing values are handled and categorical/numeric features are encoded and scaled.
3. The modeling notebooks fit and evaluate a logistic-regression baseline and LightGBM models using validation weeks 80–91. The LightGBM work includes recency weighting and calibration.
4. The second-look notebook evaluates policies that reconsider some primary-model rejections, using predicted risk, thin-file status, and the project's profit/inclusion metrics.

The data documentation describes the training and test periods. The validation split and model workflow are implemented in the modeling notebooks, including [notebooks/model_building/02_lightgbm.ipynb](notebooks/model_building/02_lightgbm.ipynb) and [notebooks/model_building/03_second_look.ipynb](notebooks/model_building/03_second_look.ipynb).

# Setup

Python dependencies are listed in [requirements.txt](requirements.txt). The setup commands below were verified by creating a clean virtual environment and installing `requirements.txt` successfully. The raw data is not included in the repository; its acquisition instructions are TODO. The expected layout is documented in [data/README.md](data/README.md).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

# Usage

### 1. Prepare the data

Place the raw CSVs under `data/raw/csv_files/{train,test}/` (see `data/README.md` for the expected layout), then run:

```bash
python run_pipeline.py
```

This runs preprocessing notebooks 03 to 05 in order using Papermill:

1. `03_clean_missing_outliers.ipynb` writes `data/interim/applicant_{train,test}.parquet`
2. `04_feature_engineering.ipynb` writes `data/processed/features_{train,test}.parquet`
3. `05_encode_scale.ipynb` writes `data/processed/model_ready_{fit,valid,test}.parquet`

The executed notebook copies are written to a temporary folder and discarded. The outputs above are what the modeling notebooks read.

The split is by `WEEK_NUM`: fit on weeks 0 to 79, validate on weeks 80 to 91, test on weeks 92 to 107 (the test set has no labels). The encoder and scaler are fit on the fit split only.

Tested on a local machine, running notebooks 03 to 05 through `run_pipeline.py` completed without errors. It has not been tested from a fresh clone.

### 2. Train and evaluate models

Open the notebooks in `notebooks/model_building/` and run them after the data is prepared. They load the `model_ready_*` files from `data/processed/`.

### Outputs

- Validation results: `results_valid_weeks_80_91.csv`
- Second-look policy results: `second_look_results_valid.csv`
- Saved models: `notebooks/model_building/lightgbm/models/`

# Results

The following are validation results for weeks 80–91, not performance on the hidden-label test period. Dollar amounts are reported in millions as in the saved CSVs. “Gap” means the reported inclusion gap in percentage points.

| Result | Reported validation performance | Provenance |
|---|---|---|
| Logistic regression baseline | ROC-AUC 0.759692; profit $92.206M; gap 37.784 pp | Current-code output from an isolated rerun of [notebooks/model_building/02_lightgbm.ipynb](notebooks/model_building/02_lightgbm.ipynb); also present in [results_valid_weeks_80_91.csv](notebooks/model_building/lightgbm/results/results_valid_weeks_80_91.csv). |
| LightGBM + recency weighting + calibration| ROC-AUC 0.770477; profit $97.118M; gap 13.457 pp | Current-code output from the same isolated rerun; it matches [results_valid_weeks_80_91.csv](notebooks/model_building/lightgbm/results/results_valid_weeks_80_91.csv). |
| Two-stage LightGBM + calibration (Policy C) | Profit $95.948M; gap 16.665 pp; 11,220 rescued | Saved output in [second_look_results_valid.csv](notebooks/model_building/artifacts/second_look_results_valid.csv), independently reproduced from the saved validation predictions using [policy_metrics.py](notebooks/model_building/policy_metrics.py). |
| **Two-stage, stricter stage 1 (12% / 20%)** | **Profit $96.76M; gap 14.05 pp; 32,498 rescued** | The 0.12 row of the stage-1 cutoff sweep in section 7 of [03_second_look.ipynb](notebooks/model_building/03_second_look.ipynb). Counts are worked out below. |
| Policy E: LightGBM + calibration only | Profit $96.742M; gap 14.037 pp | Saved output in [second_look_results_valid.csv](notebooks/model_building/artifacts/second_look_results_valid.csv), independently reproduced from the saved validation predictions using [policy_metrics.py](notebooks/model_building/policy_metrics.py). |

**Rescue count:** Policy C, a calibrated two-stage LightGBM policy, rescued **11,220** applicants. The **$97.118M** result is a separate single-model evaluation.

**Where 32,498 comes from (12% / 20% design):** Policy C uses a 20% cutoff in both stages. Section 7 of [03_second_look.ipynb](notebooks/model_building/03_second_look.ipynb) sweeps the stage-1 cutoff and shows that 12% keeps profit and the gap at their best ($96.76M, 14.05 pp; the 68–79 tuning weeks agree). The sweep reports percentages only (stage 1 decides 42.21%), so the counts are computed from the saved validation predictions:

- Inputs: `pd_primary` from `notebooks/model_building/artifacts/primary_predictions_valid.parquet` and `pd_lightgbm_calibrated` from `notebooks/model_building/lightgbm/predictions/predictions_valid.parquet`, joined on `case_id`.
- Stage 1 approves when `pd_primary < 0.12`: **55,057** of 130,441 applicants. The other **75,384** go to stage 2.
- Stage 2 approves when `pd_lightgbm_calibrated < 0.20`: **32,498 rescued** (14.1% default rate, 53.3% thin-file). **42,886** are declined.

```python
s1 = val["pd_primary"] < 0.12
rescued = ~s1 & (val["pd_lightgbm_calibrated"] < 0.20)
print(s1.sum(), (~s1).sum(), rescued.sum())   # 55057 75384 32498
```
The code above counts applicants through a two-stage approval process.

s1 = val["pd_primary"] < 0.12

The primary model predicts each applicant’s default risk.
If the risk is below 12%, stage 1 approves them.
True means stage 1 approved; False means stage 1 declined.
~s1

The ~ reverses the stage-1 result.
It selects applicants declined by stage 1.
rescued = ~s1 & (val["pd_lightgbm_calibrated"] < 0.20)

Looks at applicants declined by stage 1.
If LightGBM says their calibrated risk is below 20%, it approves them on the second look.
These applicants are the “rescued” applicants.
print(s1.sum(), (~s1).sum(), rescued.sum())

Prints the number of stage-1 approvals.
Prints the number rejected and sent to stage 2.
Prints the number rescued by stage 2.
The earlier comment describes one version of the results:
55,057 stage-1 approvals
75,384 stage-1 rejections
32,498 applicants rescued


**Historical result conflict:** [docs/hypertuning_presentation_notes.md](docs/hypertuning_presentation_notes.md) and [docs/hypertuning_technical_reference.md](docs/hypertuning_technical_reference.md) quote a teammate's earlier run as $96.838M profit and a 13.60 pp gap. The current results CSV has a different row at $96.838M: “LightGBM + recency weighting,” with a 14.596 pp gap. The documentation identifies the earlier figures as a separate teammate run, but its original output is not available here to independently verify the 13.60 pp value. These figures should not be treated as the same run.

# Limitations

- The dataset is synthetic. Validation results describe this dataset and evaluation setup; real-world outcomes may differ.
- The repository does not contain `data/raw/solution.csv`. Test labels are withheld according to [data/README.md](data/README.md), so test-set performance cannot be verified from the available files.
- The reported profit and inclusion gaps are validation metrics, not realized financial results. The challenge brief describes a repayment value of +$2,000 and a default cost of −$8,000, but the default-rate ceiling and any penalty coefficient for the Inclusive Profit Score are TODO in [Challenge-Project-Overview.md](Challenge-Project-Overview.md).
- Dataset acquisition steps are TODO. A deployed application and license are also TODO; neither is documented as available in this repository.

# Team

| Name | GitHub handle | Contribution |
|---|---|---|
| Skylar Roberts | @skylar-ej-roberts | Base table EDA, missing values & outliers, hypertuning (#3) |
| Dhyani Soni | @dhy-ani | Feature engineering (#6), data pipeline integration |
| Sama Daham | @sama-daham | Categorical encoding & numeric scaling (#4), data processing for model building |
| Jaahnvi Toolsidas | @jtoolsidas | Business understanding (#2), technical report |
| Krish Almeida | @ka250-tech | EDA & predictive signals (#7), model selection and tuning |
| Aninda Saprotiv Roy | @AnindaSaprotivRoy | EDA & predictive signals (#7), model evaluation and fairness analysis |
| Edem Wordi |	@Edem-m | algorithms exploration (#11), thin-file second look (#13) |

**Challenge Advisor:** Thangavel Subramaniam · **AI Studio Coach:** Swagath Babu
