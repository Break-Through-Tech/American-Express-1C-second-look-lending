"""Second-Look Lending: a lightweight Streamlit version of the demo, for sharing online.

It runs on a small data pack exported from the full app (backend/scripts/export_streamlit_data.py):
test-week predictions from the primary and Second Look models, the published policies, sample applicants,
and our team's saved LightGBM model, which scores the sample applicants live on the Applicant page.
All profit and fairness numbers use the same formulas as the full app.
"""
import json
from pathlib import Path

import altair as alt
import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import log_loss, roc_auc_score

DATA = Path(__file__).parent / "data"
EST_COLOR, THIN_COLOR = "#2a78d6", "#eb6834"
SECOND_COLOR, BASE_COLOR = "#1baf7a", "#8a918e"
GOOD_COLOR, BAD_COLOR = "#067647", "#b42318"

st.set_page_config(page_title="Second-Look Lending", page_icon=":material/account_balance:", layout="wide")


# ---------------------------------------------------------------- data

@st.cache_data
def load_meta():
    return json.loads((DATA / "meta.json").read_text())


@st.cache_data
def load_predictions():
    return pd.read_parquet(DATA / "predictions.parquet")


@st.cache_data
def load_samples():
    samples = pd.read_parquet(DATA / "samples.parquet")
    weeks = load_predictions()[["case_id", "week", "primary_pd", "second_pd", "second_pd_cal"]]
    return samples.merge(weeks, on="case_id")


@st.cache_resource
def load_team_model():
    folder = DATA / "team_model"
    calibration = json.loads((folder / "calibration.json").read_text())
    inputs = json.loads((folder / "model_inputs.json").read_text())
    booster = lgb.Booster(model_file=str(folder / calibration["base_model"]))
    return booster, calibration, inputs


# ---------------------------------------------------------------- maths (same formulas as the full app)

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def outcome(df, approve):
    """Profit, approvals and the inclusion gap for a set of approve/deny decisions."""
    meta = load_meta()
    y = df["target"].to_numpy()
    thin = df["thin_file"].to_numpy() == 1
    good = y == 0
    profit = meta["gain_repaid"] * (approve & good).sum() - meta["loss_default"] * (approve & ~good).sum()
    good_rate = {name: approve[mask & good].mean() for name, mask in [("established", ~thin), ("thin_file", thin)]}
    approve_rate = {name: approve[mask].mean() for name, mask in [("established", ~thin), ("thin_file", thin)]}
    return {
        "approval_rate": float(approve.mean()),
        "default_rate_approved": float(y[approve].mean()) if approve.any() else 0.0,
        "profit": float(profit),
        "gap_pts": float(100 * (good_rate["established"] - good_rate["thin_file"])),
        "good_rate": good_rate,
        "approve_rate": approve_rate,
    }


def by_threshold(df, pd_col, t_est, t_thin):
    thin = df["thin_file"].to_numpy() == 1
    return np.where(thin, df[pd_col].to_numpy() < t_thin, df[pd_col].to_numpy() < t_est)


def second_look_cutoffs(df):
    t = load_meta()["second_look"]["thresholds"]
    return np.where(df["thin_file"].to_numpy() == 1, t["thin_file"], t["established"])


@st.cache_data
def pipeline_decisions():
    """Primary model alone vs primary then Second Look, exactly as the full app's Business dashboard."""
    df = load_predictions().copy()
    meta = load_meta()
    df["baseline"] = df["primary_pd"] < meta["primary_cutoff"]
    df["second_look"] = df["baseline"] | (df["second_pd_cal"] < second_look_cutoffs(df))
    return df


@st.cache_data
def model_quality(pd_col):
    df = load_predictions()
    rows = {}
    for name, part in [("All", df), ("Established", df[df.thin_file == 0]), ("Thin-file", df[df.thin_file == 1])]:
        rows[name] = {
            "auc": roc_auc_score(part["target"], part[pd_col]),
            "logloss": log_loss(part["target"], np.clip(part[pd_col], 1e-6, 1 - 1e-6)),
            "mean_pd": part[pd_col].mean(),
            "default_rate": part["target"].mean(),
        }
    return rows


@st.cache_data
def calibration_curve(pd_col, thin_flag):
    df = load_predictions()
    part = df[df.thin_file == thin_flag]
    decile = pd.qcut(part[pd_col], 10, labels=False, duplicates="drop")
    return part.groupby(decile).agg(predicted=(pd_col, "mean"), actual=("target", "mean")).reset_index(drop=True)


@st.cache_data
def flat_threshold_curve(pd_col):
    df = load_predictions()
    rows = []
    for t in np.round(np.arange(0.05, 0.505, 0.01), 2):
        r = outcome(df, by_threshold(df, pd_col, t, t))
        rows.append({"threshold": t, "profit": r["profit"], "gap_pts": r["gap_pts"]})
    return pd.DataFrame(rows)


def score_team_model(rows):
    """Our saved LightGBM, scored like the team's score.py: raw PD, then per-segment Platt calibration."""
    booster, calibration, inputs = load_team_model()
    X = rows[inputs["features"]].copy()
    for col, cats in inputs["categorical_categories"].items():
        X[col] = pd.Categorical(X[col].astype(object), categories=cats)
    raw = booster.predict(X)
    thin = rows["thin_file"].to_numpy() == 1
    seg = calibration["segments"]
    a = np.where(thin, seg["thin_file"]["a"], seg["established"]["a"])
    b = np.where(thin, seg["thin_file"]["b"], seg["established"]["b"])
    team_pd = sigmoid(a * logit(raw) + b)
    contrib = booster.predict(X, pred_contrib=True)[:, :-1]  # per-feature push on the log-odds, plus a bias column
    return raw, team_pd, pd.DataFrame(contrib, columns=inputs["features"], index=rows.index)


def second_look_policy_pd(team_pd, thin_file, week):
    """The published Second Look policy's own calibration (Platt per segment, then the drift over time)."""
    cal = load_meta()["second_look_calibrator"]
    seg = cal["segments"]["thin_file" if thin_file else "established"]
    z = seg["coef"] * logit(team_pd) + seg["intercept"]
    z = z + seg["drift_per_week"] * (week - cal["validation_mean_week"])
    return float(np.clip(sigmoid(z), 1e-6, 1 - 1e-6))


# ---------------------------------------------------------------- formatting

def money(x):
    return f"${x / 1e6:,.1f}M"


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}%"


FRIENDLY = {
    "mainoccupationinc_384A": "Income", "credamount_770A": "Loan amount", "annuity_780A": "Monthly payment",
    "days_employed_700P": "Time in current job", "education_927M": "Education", "maritalstatus_703M": "Marital status",
    "age_years": "Age", "credit_to_income": "Loan size vs income", "annuity_to_income": "Payment vs income",
    "annuity_to_credit": "Payment vs loan size", "riskassesment_940T": "External risk assessment",
    "numberofqueries_146L": "Recent credit enquiries", "description_5085714M": "Application channel",
    "person_count": "People on the application", "person_income_sum": "Household income",
    "person_income_max": "Highest household income", "person_employed_total_mean": "Household time employed",
    "housingtype_772M": "Housing type", "has_coapplicant": "Has a co-applicant",
    "cb_contract_count": "Credit bureau contracts", "cb_credamount_sum": "Bureau credit, total",
    "cb_credamount_mean": "Bureau credit, average", "cb_credamount_max": "Bureau credit, largest",
    "cb_overdue_max": "Bureau overdue amount, largest", "cb_overdue_mean": "Bureau overdue amount, average",
    "cb_dpd_mean": "Days past due, average", "cb_dpd_max": "Days past due, longest",
    "pay_record_count": "Payment records", "pay_overdue_sum": "Late payments, total",
    "pay_overdue_mean": "Late payments, average", "pay_overdue_max": "Late payments, largest",
    "pay_overdue_share": "Share of payments late", "prev_app_count": "Previous applications",
    "prev_days_since_last_approval": "Time since last approval", "tax_record_count": "Tax records",
    "tax_amount_mean": "Tax paid, average", "tax_employer_count": "Employers in tax registry",
    "tax_to_declared_income": "Tax-registry income vs declared income",
}


def friendly(col):
    if col in FRIENDLY:
        return FRIENDLY[col]
    for prefix, label in [("cb_", "Credit bureau"), ("prev_", "Previous applications"), ("pay_", "Payment history"),
                          ("tax_", "Tax registry"), ("person_", "Household")]:
        if col.startswith(prefix):
            return f"{label}: {col[len(prefix):].replace('_', ' ')}"
    return col.replace("_", " ")


STORIES = {
    "second_look": "Approved thanks to Second Look",
    "approved": "Approved by the primary model",
    "in_review": "Sent to our review team",
    "declined": "Not approved this time",
}


# ---------------------------------------------------------------- pages

def page_overview():
    meta = load_meta()
    df = pipeline_decisions()
    base, second = outcome(df, df["baseline"].to_numpy()), outcome(df, df["second_look"].to_numpy())
    w0, w1 = meta["test_weeks"]

    st.title("Lending decisions that make money and give newcomers a fair second look")
    st.markdown(
        f"About **{pct(df['thin_file'].mean(), 0)}** of applicants are **thin-file**: little or no credit history. "
        "Traditional models read “no history” as “high risk”, so many people who would repay are turned away. "
        "**Second Look** re-scores the applicants the primary model declines, with a model calibrated for each group."
    )

    c = st.columns(4)
    c[0].metric("Applications tested", f"{len(df):,}", help=f"Weeks {w0}–{w1}, never seen in training")
    c[1].metric("Profit with Second Look", money(second["profit"]), money(second["profit"] - base["profit"]))
    c[2].metric("Inclusion gap", f"{second['gap_pts']:.1f} pts", f"{second['gap_pts'] - base['gap_pts']:.1f} pts",
                delta_color="inverse")
    c[3].metric("Approval rate", pct(second["approval_rate"]), f"{100 * (second['approval_rate'] - base['approval_rate']):.1f} pts")

    st.subheader("How a decision is made")
    a, b, c3 = st.columns(3)
    with a, st.container(border=True):
        st.markdown(f"**1. Primary model**\n\n{meta['primary']['name']} scores every applicant. "
                    f"Risk under **{pct(meta['primary_cutoff'], 0)}** → approved.")
    with b, st.container(border=True):
        t = meta["second_look"]["thresholds"]
        st.markdown(f"**2. Second Look**\n\n{meta['second_look']['name']} re-scores the declines, calibrated per group. "
                    f"Approved under **{pct(t['established'])}** (established) or **{pct(t['thin_file'])}** (thin-file).")
    with c3, st.container(border=True):
        st.markdown(f"**3. Decision**\n\nApproved, or sent to a person if within **{pct(meta['review_band'], 0)}** "
                    "of the cut-off, or declined, always with reasons.")

    st.caption("This is a lightweight online version of the full Second-Look Lending app. It uses predictions the full app "
               "already made on synthetic data, and runs our team's saved model live on the Applicant page.")


def page_applicant():
    meta = load_meta()
    samples = load_samples()
    st.title("Applicant decision")
    st.caption("Pick a sample applicant from the test weeks. Our team's model scores them live, here in the page.")

    story = st.radio("Outcome", list(STORIES), format_func=STORIES.get, horizontal=True)
    group = samples[samples["story"] == story].reset_index(drop=True)
    labels = [f"Applicant {r.case_id} · {'thin-file (first-time)' if r.thin_file else 'established'}"
              for r in group.itertuples()]
    idx = st.selectbox("Applicant", range(len(group)), format_func=lambda i: labels[i])
    row = group.iloc[[idx]]
    r = row.iloc[0]

    _, team_pd, contrib = score_team_model(row)
    team_pd = float(team_pd[0])
    policy_pd = second_look_policy_pd(team_pd, bool(r.thin_file), int(r.week))
    cutoff = meta["second_look"]["thresholds"]["thin_file" if r.thin_file else "established"]
    primary_ok = r.primary_pd < meta["primary_cutoff"]

    left, right = st.columns([1, 1.3], gap="large")
    with left, st.container(border=True):
        st.subheader("Application")
        cb = int(r.cb_contract_count) if pd.notna(r.cb_contract_count) else 0
        details = {
            "Credit history": "None: first-time borrower" if r.thin_file else f"{cb} credit bureau contracts",
            "Income": f"{r.mainoccupationinc_384A:,.0f}" if pd.notna(r.mainoccupationinc_384A) else "Not given",
            "Loan amount": f"{r.credamount_770A:,.0f}" if pd.notna(r.credamount_770A) else "Not given",
            "Monthly payment": f"{r.annuity_780A:,.0f}" if pd.notna(r.annuity_780A) else "Not given",
            "Age": f"{r.age_years:.0f}" if pd.notna(r.age_years) else "Not given",
            "Time in current job": f"{r.days_employed_700P / 365:.1f} years" if pd.notna(r.days_employed_700P) else "Not given",
            "Previous applications": f"{int(r.prev_app_count)}" if pd.notna(r.prev_app_count) else "0",
        }
        for k, v in details.items():
            st.markdown(f"**{k}:** {v}")

    with right:
        if primary_ok:
            st.success("**Approved** by the primary model", icon=":material/check_circle:")
        elif policy_pd < cutoff:
            st.success("**Approved thanks to Second Look**", icon=":material/verified:")
        elif policy_pd - cutoff <= meta["review_band"]:
            st.warning("**Sent to our review team**: close to the cut-off, so a person decides", icon=":material/schedule:")
        else:
            st.error("**Not approved this time**", icon=":material/cancel:")

        with st.container(border=True):
            st.markdown("**How the decision was reached**")
            st.markdown(f"1. Primary model risk: **{pct(r.primary_pd)}**, cut-off {pct(meta['primary_cutoff'], 0)} "
                        f"→ {'approved' if primary_ok else 'declined, so Second Look reviews it'}")
            if not primary_ok:
                st.markdown(f"2. Our model's risk, scored live: **{pct(team_pd)}** "
                            f"(after our per-segment calibration)")
                st.markdown(f"3. Second Look policy risk: **{pct(policy_pd)}**, cut-off {pct(cutoff)} "
                            f"→ {'approved' if policy_pd < cutoff else 'not approved'}")
            else:
                st.markdown(f"Our model, scored live, agrees: **{pct(team_pd)}** risk.")

    st.subheader("What drove our model's score")
    c = contrib.iloc[0]
    top = c.reindex(c.abs().sort_values(ascending=False).index[:8])
    chart_df = pd.DataFrame({"factor": [friendly(f) for f in top.index], "effect": top.values})
    chart_df["direction"] = np.where(chart_df["effect"] > 0, "Raises risk", "Lowers risk")
    chart = alt.Chart(chart_df).mark_bar(cornerRadius=3).encode(
        x=alt.X("effect:Q", title="Effect on risk (log-odds)"),
        y=alt.Y("factor:N", sort=None, title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[BAD_COLOR, GOOD_COLOR]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["factor", alt.Tooltip("effect:Q", format="+.3f")],
    ).properties(height=300)
    st.altair_chart(chart, width="stretch")

    with st.expander("What actually happened with this loan?"):
        st.write("The applicant **repaid**." if r.target == 0 else "The applicant **defaulted**.")
    if abs(team_pd - r.second_pd) > 1e-4:
        st.caption(f"Note: the live score differs from the full app's stored score ({pct(r.second_pd, 2)}).")


def page_dashboard():
    meta = load_meta()
    df = pipeline_decisions()
    base, second = outcome(df, df["baseline"].to_numpy()), outcome(df, df["second_look"].to_numpy())
    w0, w1 = meta["test_weeks"]

    st.title("Business dashboard")
    st.caption(f"{len(df):,} applications from weeks {w0}–{w1}, which no model saw in training. "
               "Compares the primary model alone with the primary model plus Second Look.")

    c = st.columns(4)
    c[0].metric("Profit", money(second["profit"]), f"{money(second['profit'] - base['profit'])} vs primary only")
    c[1].metric("Approval rate", pct(second["approval_rate"]),
                f"{100 * (second['approval_rate'] - base['approval_rate']):+.1f} pts")
    c[2].metric("Inclusion gap", f"{second['gap_pts']:.1f} pts", f"{second['gap_pts'] - base['gap_pts']:+.1f} pts",
                delta_color="inverse", help="Of applicants who repaid: approval rate of established minus thin-file")
    c[3].metric("Default rate of approved loans", pct(second["default_rate_approved"]),
                f"{100 * (second['default_rate_approved'] - base['default_rate_approved']):+.1f} pts",
                delta_color="inverse", help=f"Ceiling: {pct(meta['ceiling'], 0)}")

    thin = df["thin_file"] == 1
    rescued = thin & df["second_look"] & ~df["baseline"]
    repaid = rescued & (df["target"] == 0)
    with st.container(border=True):
        st.markdown(f"### Second Look at work\n**{rescued.sum():,} first-time borrowers** were declined by the primary model "
                    f"and approved by Second Look. **{repaid.sum():,}** of them repaid "
                    f"({pct(repaid.sum() / max(rescued.sum(), 1), 0)}).")

    st.subheader("Primary model only vs with Second Look")
    table = pd.DataFrame({
        "Primary model only": [money(base["profit"]), pct(base["approval_rate"]), f"{base['gap_pts']:.1f} pts",
                               pct(base["default_rate_approved"]), pct(base["approve_rate"]["thin_file"])],
        "With Second Look": [money(second["profit"]), pct(second["approval_rate"]), f"{second['gap_pts']:.1f} pts",
                             pct(second["default_rate_approved"]), pct(second["approve_rate"]["thin_file"])],
    }, index=["Profit", "Approval rate", "Inclusion gap", "Default rate of approved", "Thin-file approval rate"])
    st.dataframe(table, width="stretch")

    left, right = st.columns(2)
    weekly = []
    for week, part in df.groupby("week"):
        o_b, o_s = outcome(part, part["baseline"].to_numpy()), outcome(part, part["second_look"].to_numpy())
        weekly += [{"week": week, "series": "Primary model only", "profit": o_b["profit"]},
                   {"week": week, "series": "With Second Look", "profit": o_s["profit"]}]
    with left:
        st.markdown("**Profit per week**")
        st.altair_chart(alt.Chart(pd.DataFrame(weekly)).mark_line(point=True).encode(
            x=alt.X("week:O", title="Week"), y=alt.Y("profit:Q", title="Profit", axis=alt.Axis(format="$,.2s")),
            color=alt.Color("series:N", scale=alt.Scale(range=[BASE_COLOR, SECOND_COLOR]), legend=alt.Legend(title=None, orient="top")),
            tooltip=["week", "series", alt.Tooltip("profit:Q", format="$,.0f")],
        ).properties(height=280), width="stretch")
    approval = (df.assign(segment=np.where(thin, "First-time (thin-file)", "Established"))
                .groupby(["week", "segment"])["second_look"].mean().reset_index())
    with right:
        st.markdown("**Approval rate per week, with Second Look**")
        st.altair_chart(alt.Chart(approval).mark_line(point=True).encode(
            x=alt.X("week:O", title="Week"), y=alt.Y("second_look:Q", title="Approval rate", axis=alt.Axis(format="%")),
            color=alt.Color("segment:N", scale=alt.Scale(domain=["Established", "First-time (thin-file)"], range=[EST_COLOR, THIN_COLOR]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["week", "segment", alt.Tooltip("second_look:Q", format=".1%")],
        ).properties(height=280), width="stretch")

    t = meta["second_look"]["thresholds"]
    st.caption(f"Published policy: primary model approves under {pct(meta['primary_cutoff'], 0)}; Second Look approves "
               f"established applicants under {pct(t['established'])} and thin-file applicants under {pct(t['thin_file'])}; "
               f"maximum default rate of approved loans {pct(meta['ceiling'], 0)}.")


def page_compare():
    meta = load_meta()
    st.title("Compare models")
    st.caption("Raw model scores on the test weeks, before any policy calibration.")
    models = {meta["primary"]["name"]: "primary_pd", meta["second_look"]["name"]: "second_pd"}

    rows = []
    for name, col in models.items():
        q = model_quality(col)
        rows.append({
            "Model": name,
            "AUC, all": q["All"]["auc"], "AUC, established": q["Established"]["auc"], "AUC, thin-file": q["Thin-file"]["auc"],
            "LogLoss, all": q["All"]["logloss"], "LogLoss, thin-file": q["Thin-file"]["logloss"],
            "Predicted default, thin-file": q["Thin-file"]["mean_pd"],
            "Actual default, thin-file": q["Thin-file"]["default_rate"],
        })
    table = pd.DataFrame(rows).set_index("Model")
    st.dataframe(table.style.format({c: "{:.3f}" for c in table.columns if "AUC" in c or "LogLoss" in c}
                                    | {c: "{:.1%}" for c in table.columns if "default" in c}), width="stretch")
    st.caption("AUC: how well a model ranks risky applicants above safe ones (higher is better). "
               "LogLoss: how accurate the predicted probabilities are (lower is better).")

    df = load_predictions()
    rule = []
    for name, col in models.items():
        o = outcome(df, df[col].to_numpy() < meta["primary_cutoff"])
        rule.append({"Model": name, "Approval rate": pct(o["approval_rate"]), "Default rate of approved": pct(o["default_rate_approved"]),
                     "Profit": money(o["profit"]), "Inclusion gap": f"{o['gap_pts']:.1f} pts"})
    st.subheader(f"Business result with one simple rule: approve under {pct(meta['primary_cutoff'], 0)} risk")
    st.dataframe(pd.DataFrame(rule).set_index("Model"), width="stretch")

    st.subheader("Is predicted risk honest? Predicted vs actual default, thin-file applicants")
    curves = pd.concat([calibration_curve(col, 1).assign(model=name) for name, col in models.items()])
    lim = float(max(curves["predicted"].max(), curves["actual"].max())) * 1.05
    diag = alt.Chart(pd.DataFrame({"x": [0, lim], "y": [0, lim]})).mark_line(strokeDash=[4, 4], color=BASE_COLOR).encode(x="x", y="y")
    points = alt.Chart(curves).mark_line(point=True).encode(
        x=alt.X("predicted:Q", title="Predicted default rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, lim])),
        y=alt.Y("actual:Q", title="Actual default rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, lim])),
        color=alt.Color("model:N", scale=alt.Scale(range=[BASE_COLOR, SECOND_COLOR]), legend=alt.Legend(title=None, orient="top")),
        tooltip=["model", alt.Tooltip("predicted:Q", format=".1%"), alt.Tooltip("actual:Q", format=".1%")],
    )
    st.altair_chart((diag + points).properties(height=360), width="stretch")
    st.caption("Each point is a tenth of thin-file applicants, grouped by predicted risk. On the dashed line, predictions match reality; "
               "points below it mean the model overestimates risk.")


def page_policy_lab():
    meta = load_meta()
    df = load_predictions()
    st.title("Policy lab")
    st.caption("Choose a model and cut-offs, and see the effect on profit, approvals and fairness straight away.")

    options = {meta["second_look"]["name"]: ("second", meta["second_look"]), meta["primary"]["name"]: ("primary", meta["primary"])}
    c = st.columns([2, 2])
    name = c[0].selectbox("Model", list(options))
    prefix, info = options[name]
    calibrated = c[1].toggle("Use the published calibration (per segment)", value=True,
                             help="Platt scaling fitted separately for thin-file and established applicants, plus a drift adjustment")
    pd_col = f"{prefix}_pd_cal" if calibrated else f"{prefix}_pd"
    default = info["thresholds"] if calibrated else {"established": 0.20, "thin_file": 0.20}

    s = st.columns(2)
    t_est = s[0].slider("Approve established applicants when risk is below", 0.05, 0.50, float(default["established"]), 0.005, format="%.3f")
    t_thin = s[1].slider("Approve thin-file applicants when risk is below", 0.05, 0.50, float(default["thin_file"]), 0.005, format="%.3f")

    old = outcome(df, df[f"{prefix}_pd"].to_numpy() < meta["primary_cutoff"])
    new = outcome(df, by_threshold(df, pd_col, t_est, t_thin))

    st.markdown(f"**Compared with the old rule:** {name}, raw scores, approve anyone under {pct(meta['primary_cutoff'], 0)}.")
    m = st.columns(4)
    m[0].metric("Profit", money(new["profit"]), money(new["profit"] - old["profit"]))
    m[1].metric("Approval rate", pct(new["approval_rate"]), f"{100 * (new['approval_rate'] - old['approval_rate']):+.1f} pts")
    m[2].metric("Inclusion gap", f"{new['gap_pts']:.1f} pts", f"{new['gap_pts'] - old['gap_pts']:+.1f} pts", delta_color="inverse")
    m[3].metric("Default rate of approved", pct(new["default_rate_approved"]),
                f"{100 * (new['default_rate_approved'] - old['default_rate_approved']):+.1f} pts", delta_color="inverse")
    if new["default_rate_approved"] > meta["ceiling"]:
        st.warning(f"The default rate of approved loans is above the {pct(meta['ceiling'], 0)} ceiling.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Of applicants who repaid, what share got approved?**")
        bars = pd.DataFrame([
            {"policy": "Old rule", "segment": "Established", "rate": old["good_rate"]["established"]},
            {"policy": "Old rule", "segment": "Thin-file", "rate": old["good_rate"]["thin_file"]},
            {"policy": "This policy", "segment": "Established", "rate": new["good_rate"]["established"]},
            {"policy": "This policy", "segment": "Thin-file", "rate": new["good_rate"]["thin_file"]},
        ])
        st.altair_chart(alt.Chart(bars).mark_bar(cornerRadius=3).encode(
            x=alt.X("segment:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="policy:N",
            y=alt.Y("rate:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("policy:N", scale=alt.Scale(range=[BASE_COLOR, SECOND_COLOR]), legend=alt.Legend(title=None, orient="top")),
            tooltip=["policy", "segment", alt.Tooltip("rate:Q", format=".1%")],
        ).properties(height=280), width="stretch")
    with right:
        st.markdown("**Profit with one flat cut-off for everyone**")
        curve = pd.concat([flat_threshold_curve(f"{prefix}_pd").assign(scores="Raw"),
                           flat_threshold_curve(f"{prefix}_pd_cal").assign(scores="Calibrated")])
        st.altair_chart(alt.Chart(curve).mark_line().encode(
            x=alt.X("threshold:Q", title="Cut-off", axis=alt.Axis(format="%")),
            y=alt.Y("profit:Q", title="Profit", axis=alt.Axis(format="$,.2s")),
            color=alt.Color("scores:N", scale=alt.Scale(domain=["Raw", "Calibrated"], range=[BASE_COLOR, SECOND_COLOR]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=[alt.Tooltip("threshold:Q", format=".0%"), "scores", alt.Tooltip("profit:Q", format="$,.0f"),
                     alt.Tooltip("gap_pts:Q", title="Inclusion gap (pts)", format=".1f")],
        ).properties(height=280), width="stretch")


def page_about():
    meta = load_meta()
    _, calibration, inputs = load_team_model()
    seg = calibration["segments"]
    st.title("About our model")
    st.markdown(f"""
**{meta['second_look']['name']}** is our team's recommended model: a **LightGBM** model plus **per-segment calibration**.

- **{meta['second_look']['trees']} small decision trees** (at most 15 leaves each, and at least 2,013 applicants per leaf, to avoid overfitting).
- **{len(inputs['features'])} features** from the application, credit bureau records, payment history, previous applications and the tax registry.
- **Calibration:** Platt scaling on the model's log-odds, fitted separately per group:
  thin-file a = {seg['thin_file']['a']:.2f}, b = {seg['thin_file']['b']:.2f};
  established a = {seg['established']['a']:.2f}, b = {seg['established']['b']:.2f}.
  This pulls thin-file risk down to match what actually happens.

| Weeks | Used for |
|---|---|
| 0–67 | Training the trees |
| 68–79 | Fitting the calibration |
| 80–91 | Validation |
| {meta['test_weeks'][0]}–{meta['test_weeks'][1]} | Final test, shown in this app |

**The data** is a synthetic dataset modelled on Home Credit data, so no real customers are involved.

**This app** is a lightweight Streamlit version of the full Second-Look Lending app (React + FastAPI), built for sharing online.
""")


if __name__ == "__main__":  # Streamlit runs this file as __main__; tests import the page functions instead
    st.navigation([
        st.Page(page_overview, title="Overview", icon=":material/home:", default=True),
        st.Page(page_applicant, title="Applicant", icon=":material/person:"),
        st.Page(page_dashboard, title="Business dashboard", icon=":material/dashboard:"),
        st.Page(page_compare, title="Compare models", icon=":material/compare_arrows:"),
        st.Page(page_policy_lab, title="Policy lab", icon=":material/tune:"),
        st.Page(page_about, title="About our model", icon=":material/info:"),
    ]).run()
