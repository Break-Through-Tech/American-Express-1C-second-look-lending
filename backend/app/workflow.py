"""The decision pipeline: primary model -> Second Look -> human review, with an audit trail."""
import json
import sqlite3
from datetime import datetime

import pandas as pd

from app import applicant, applications, config, features, storage, team_model
from app.scoring import get_settings, primary_scores, second_look_scores, second_look_status, using_team_model

DB_PATH = config.ARTIFACTS_DIR / "workflow.db"

# Every status a case can be in, with the words people see
STATUSES = {
    "approved_primary": "Approved by the primary model",
    "awaiting_second_look": "Waiting to be sent to Second Look",
    "approved_second_look": "Approved through Second Look",
    "in_review": "With a human reviewer",
    "declined_second_look": "Declined (clearly above the risk limit)",
    "approved_review": "Approved by a reviewer",
    "declined_review": "Declined by a reviewer",
}
FINAL = {"approved_primary", "approved_second_look", "declined_second_look", "approved_review", "declined_review"}


# Storage

def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS cases (
            case_id INTEGER PRIMARY KEY,
            week INTEGER,
            thin_file INTEGER,
            status TEXT,
            primary_pd REAL,
            second_look_pd REAL,
            second_look_cutoff REAL,
            approved_amount REAL,
            updated_at TEXT
        );
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id INTEGER,
            at TEXT,
            actor TEXT,
            action TEXT,
            detail TEXT
        );
        CREATE INDEX IF NOT EXISTS events_by_case ON events (case_id);
    """)
    return conn


def now():
    return datetime.now().isoformat(timespec="seconds")


def reset():
    """Start the pipeline over (clears all cases, the audit trail and the team model's calibration history)."""
    DB_PATH.unlink(missing_ok=True)
    team_model.reset()


def processed_weeks():
    """Batch weeks already through the pipeline: their outcomes count as known for recalibration."""
    with connect() as conn:
        return [r[0] for r in conn.execute("SELECT DISTINCT week FROM cases WHERE week BETWEEN 92 AND 107")]


def team_second_look_scores(case_ids):
    return team_model.second_look_scores(case_ids, processed_weeks())


# Moving cases through the pipeline

def process_week(week, actor="system"):
    """Score one week of new applications with the primary model; in auto mode, run Second Look right after."""
    settings = get_settings()
    calibration = None
    if using_team_model():
        # New week: refit the second-look calibration on the latest known outcomes before scoring it
        calibration = team_model.recalibrate_for(week, [w for w in processed_weeks() if w != week])
    test = features.load_features("test")
    batch = test.loc[test["WEEK_NUM"] == week, ["case_id", "WEEK_NUM", "thin_file"]]
    batch = batch.assign(primary_pd=batch["case_id"].map(primary_scores()))

    with connect() as conn:
        done = {row[0] for row in conn.execute("SELECT case_id FROM cases WHERE week = ?", (week,))}
        batch = batch[~batch["case_id"].isin(done)]
        stamp = now()
        rows, events = [], []
        for case in batch.itertuples():
            approved = case.primary_pd < settings["primary_cutoff"]
            status = "approved_primary" if approved else "awaiting_second_look"
            rows.append((int(case.case_id), int(case.WEEK_NUM), int(case.thin_file), status, float(case.primary_pd), stamp))
            verdict = "approved" if approved else "declined"
            events.append((int(case.case_id), stamp, actor, "primary decision",
                           f"Primary model risk {case.primary_pd:.1%} vs cut-off {settings['primary_cutoff']:.0%}: {verdict}"))
        conn.executemany("INSERT INTO cases (case_id, week, thin_file, status, primary_pd, updated_at) VALUES (?, ?, ?, ?, ?, ?)", rows)
        conn.executemany("INSERT INTO events (case_id, at, actor, action, detail) VALUES (?, ?, ?, ?, ?)", events)

    declined = [r[0] for r in rows if r[3] == "awaiting_second_look"]
    if settings["mode"] == "auto" and declined:
        send_to_second_look(declined, actor="system (automatic routing)")
    return {"week": week, "processed": len(rows), "declined_by_primary": len(declined), "mode": settings["mode"],
            "calibration": team_model.describe(calibration) if calibration else None,
            "calibration_weeks": calibration["fit_weeks"] if calibration else None}


def send_to_second_look(case_ids=None, actor="business user"):
    """Run Second Look on waiting cases (all of them if no ids are given)."""
    settings = get_settings()
    team = using_team_model()
    scores = None if team else second_look_scores()
    with connect() as conn:
        if case_ids:
            marks = ",".join("?" * len(case_ids))
            waiting = [r[0] for r in conn.execute(
                f"SELECT case_id FROM cases WHERE status = 'awaiting_second_look' AND case_id IN ({marks})", case_ids)]
        else:
            waiting = [r[0] for r in conn.execute("SELECT case_id FROM cases WHERE status = 'awaiting_second_look'")]
        if team:
            scores = team_second_look_scores(waiting)
        stamp = now()
        updates, events = [], []
        for case_id in waiting:
            if case_id in scores.index:
                pd_value, cutoff = float(scores.at[case_id, "pd_calibrated"]), float(scores.at[case_id, "cutoff"])
            else:
                # Online applications are not in the weekly batch, so score them one by one
                result = applicant.score(storage.get_model_roles()["second_look"], case_id)
                pd_value, cutoff = result["pd_calibrated"], result["second_look"]["threshold"]
            status = second_look_status(pd_value, cutoff, settings["review_band"])
            updates.append((status, pd_value, cutoff, stamp, case_id))
            events.append((case_id, stamp, actor, "second look",
                           f"Adjusted risk {pd_value:.1%} vs cut-off {cutoff:.1%}: {STATUSES[status].lower()}"))
        conn.executemany("UPDATE cases SET status = ?, second_look_pd = ?, second_look_cutoff = ?, updated_at = ? WHERE case_id = ?", updates)
        conn.executemany("INSERT INTO events (case_id, at, actor, action, detail) VALUES (?, ?, ?, ?, ?)", events)
    counts = pd.Series([u[0] for u in updates]).value_counts().to_dict() if updates else {}
    return {"sent": len(updates), "results": counts}


def submit_application(form):
    """A new online application: save it, let the primary model decide, then Second Look if needed."""
    settings = get_settings()
    case_id = applications.save(form)
    primary_pd = applicant.score(storage.get_model_roles()["primary"], case_id)["pd_raw"]
    approved = primary_pd < settings["primary_cutoff"]
    status = "approved_primary" if approved else "awaiting_second_look"
    stamp = now()
    with connect() as conn:
        conn.execute("INSERT INTO cases (case_id, week, thin_file, status, primary_pd, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                     (case_id, applications.online_week(), int(not form["has_credit_history"]), status, primary_pd, stamp))
        conn.execute("INSERT INTO events (case_id, at, actor, action, detail) VALUES (?, ?, ?, ?, ?)",
                     (case_id, stamp, "applicant", "application received", "Submitted online"))
        conn.execute("INSERT INTO events (case_id, at, actor, action, detail) VALUES (?, ?, ?, ?, ?)",
                     (case_id, stamp, "system", "primary decision",
                      f"Primary model risk {primary_pd:.1%} vs cut-off {settings['primary_cutoff']:.0%}: "
                      f"{'approved' if approved else 'declined'}"))
    if not approved and settings["mode"] == "auto":
        send_to_second_look([case_id], actor="system (automatic routing)")
    return get_case(case_id)


# Human review

def rescore(case_id, changes):
    """What the second-look model says with the reviewer's changes (nothing is saved)."""
    run_id = storage.get_model_roles()["second_look"]
    result = applicant.score(run_id, case_id, changes)
    return {
        "pd": result["pd_calibrated"],
        "cutoff": result["second_look"]["threshold"],
        "model_approves": result["second_look"]["approve"],
        "reasons": result["reasons"],
        "editable": result["editable"],
    }


def decide(case_id, decision, reason, changes, reviewer):
    """A reviewer's final decision. Approving against the model needs a written reason."""
    case = get_case(case_id)["case"]
    if case["status"] != "in_review":
        raise ValueError("Only cases waiting for human review can be decided here")
    check = rescore(case_id, changes)
    if decision == "approve":
        override = not check["model_approves"]
        if override and not (reason or "").strip():
            raise ValueError("Approving against the model needs a reason")
        status = "approved_review"
        action = "override approval" if override else ("approved with changes" if changes else "approved")
    else:
        status = "declined_review"
        action = "declined"
    detail = {
        "reason": reason,
        "changes": changes,
        "risk_after_changes": round(check["pd"], 4),
        "cutoff": check["cutoff"],
        "model_approves_after_changes": check["model_approves"],
    }
    amount = changes.get("credamount_770A") if status == "approved_review" else None
    with connect() as conn:
        conn.execute("UPDATE cases SET status = ?, approved_amount = ?, updated_at = ? WHERE case_id = ?",
                     (status, amount, now(), case_id))
        conn.execute("INSERT INTO events (case_id, at, actor, action, detail) VALUES (?, ?, ?, ?, ?)",
                     (case_id, now(), reviewer or "reviewer", action, json.dumps(detail)))
    return get_case(case_id)


# Reading the pipeline

def get_case(case_id):
    with connect() as conn:
        case = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if case is None:
            raise KeyError(f"Application {case_id} has not entered the pipeline yet")
        events = conn.execute("SELECT at, actor, action, detail FROM events WHERE case_id = ? ORDER BY id", (case_id,)).fetchall()
    details = applications.public_details(case_id) if applications.is_online(case_id) else None
    return {"case": {**dict(case), "status_label": STATUSES[case["status"]], "application": details},
            "events": [dict(e) for e in events]}


SORTS = {
    "closest": "(second_look_pd - second_look_cutoff) IS NULL, (second_look_pd - second_look_cutoff), case_id",
    "primary_low": "primary_pd, case_id",
    "primary_high": "primary_pd DESC, case_id",
    "second_look_low": "second_look_pd IS NULL, second_look_pd, case_id",
    "week_new": "week DESC, case_id",
    "week_old": "week, case_id",
}


def list_cases(status=None, week=None, thin_file=None, limit=50, offset=0, online=False, sort="closest"):
    where, args = [], []
    if online:
        where.append("case_id >= ?")
        args.append(applications.FIRST_ID)
    if status:
        where.append("status = ?")
        args.append(status)
    if week is not None:
        where.append("week = ?")
        args.append(week)
    if thin_file is not None:
        where.append("thin_file = ?")
        args.append(int(thin_file))
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    with connect() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM cases {clause}", args).fetchone()[0]
        # Online applications: newest first. Otherwise borderline cases first (smallest distance to the cut-off)
        order = "case_id DESC" if online else SORTS.get(sort, SORTS["closest"])
        rows = conn.execute(f"SELECT * FROM cases {clause} ORDER BY {order} LIMIT ? OFFSET ?", args + [limit, offset]).fetchall()
    cases = []
    for r in rows:
        is_online = applications.is_online(r["case_id"])
        cases.append({**dict(r), "status_label": STATUSES[r["status"]], "online": is_online,
                      "application": applications.public_details(r["case_id"]) if is_online else None})
    return {"total": total, "cases": cases}


def summary():
    """Counts per stage, which weeks are processed, and how each route's approvals actually turned out."""
    with connect() as conn:
        df = pd.read_sql_query("SELECT case_id, week, thin_file, status FROM cases", conn)
    weeks = sorted(int(w) for w in features.load_features("test")["WEEK_NUM"].unique())
    if df.empty:
        return {"total": 0, "counts": {}, "weeks": [{"week": w, "processed": 0} for w in weeks], "outcomes": [],
                "weekly": [], "thin_file_counts": {}, "overrides": 0,
                "settings": get_settings(), "statuses": STATUSES, "roles": storage.get_model_roles()}

    df["defaulted"] = df["case_id"].map(features.load_solution())
    processed = df.groupby("week").size()
    weekly = df.groupby(["week", "status"]).size().unstack(fill_value=0)
    with connect() as conn:
        overrides = conn.execute("SELECT COUNT(*) FROM events WHERE action = 'override approval'").fetchone()[0]
    outcomes = []
    for status in ["approved_primary", "approved_second_look", "approved_review"]:
        part = df[(df["status"] == status) & df["defaulted"].notna()]  # online applications have no answer yet
        if len(part):
            outcomes.append({"status": status, "label": STATUSES[status], "approved": len(part),
                             "repaid_share": float(1 - part["defaulted"].mean()),
                             "thin_file_share": float(part["thin_file"].mean())})
    return {
        "total": len(df),
        "counts": df["status"].value_counts().to_dict(),
        "weeks": [{"week": w, "processed": int(processed.get(w, 0))} for w in weeks],
        "weekly": [{"week": int(week), **{status: int(n) for status, n in row.items()}} for week, row in weekly.iterrows()],
        "thin_file_counts": df[df["thin_file"] == 1]["status"].value_counts().to_dict(),
        "overrides": int(overrides),
        "outcomes": outcomes,
        "settings": get_settings(),
        "statuses": STATUSES,
        "roles": storage.get_model_roles(),
        "online_week": applications.online_week(),
        "online_total": int((df["case_id"] >= applications.FIRST_ID).sum()),
    }


APPROVED = ["approved_primary", "approved_second_look", "approved_review"]


def _policy_metrics(approve, defaulted, thin):
    """Profit, approval and the inclusion gap for one set of decisions (same rules as the team's policy_metrics.py)."""
    repaid = defaulted == 0
    thin_rate = float(approve[repaid & thin].mean()) if (repaid & thin).any() else 0.0
    est_rate = float(approve[repaid & ~thin].mean()) if (repaid & ~thin).any() else 0.0
    return {
        "profit": float(config.GAIN_REPAID * (approve & repaid).sum() - config.LOSS_DEFAULT * (approve & ~repaid).sum()),
        "approval_rate": float(approve.mean()),
        "default_rate_approved": float(defaulted[approve].mean()) if approve.any() else 0.0,
        "repayers_approved_thin_file": thin_rate,
        "repayers_approved_established": est_rate,
        "inclusion_gap_pts": (est_rate - thin_rate) * 100,
    }


def team_results():
    """The team pipeline on the weeks processed so far, against the logistic regression alone at the break-even cut-off.

    Pipeline decisions are the cases' statuses (anything not approved, including cases waiting for a person, counts as
    declined). "Primary only" approves when the logistic regression's risk is below the break-even (20%), as in the
    team's results. Outcomes come from the answer key, so these are the realised profit and gap for those weeks.
    """
    if not using_team_model():
        return {"available": False}
    with connect() as conn:
        df = pd.read_sql_query("SELECT case_id, week, thin_file, status FROM cases", conn)
    df = df[df["case_id"] < applications.FIRST_ID]                          # batch weeks only, not online applications
    if df.empty:
        return {"available": True, "applications": 0}
    df["defaulted"] = df["case_id"].map(features.load_solution())
    df["pd_primary"] = df["case_id"].map(team_model.primary_scores())
    df = df.dropna(subset=["defaulted", "pd_primary"])

    thin = df["thin_file"].to_numpy() == 1
    defaulted = df["defaulted"].to_numpy()
    pipeline = df["status"].isin(APPROVED).to_numpy()
    primary_only = df["pd_primary"].to_numpy() < config.BREAKEVEN_PD

    weekly = []
    for week, idx in df.groupby("week").indices.items():
        weekly.append({"week": int(week),
                       "profit_pipeline": _policy_metrics(pipeline[idx], defaulted[idx], thin[idx])["profit"],
                       "profit_primary_only": _policy_metrics(primary_only[idx], defaulted[idx], thin[idx])["profit"]})
    rescued = pipeline & ~primary_only
    return {
        "available": True,
        "applications": int(len(df)),
        "weeks": [int(df["week"].min()), int(df["week"].max())],
        "weeks_processed": int(df["week"].nunique()),
        "primary_cutoff": get_settings()["primary_cutoff"],
        "breakeven": config.BREAKEVEN_PD,
        "pipeline": _policy_metrics(pipeline, defaulted, thin),
        "primary_only": _policy_metrics(primary_only, defaulted, thin),
        "rescued": {"count": int(rescued.sum()), "thin_file": int((rescued & thin).sum()),
                    "default_rate": float(defaulted[rescued].mean()) if rescued.any() else 0.0},
        "in_review": int((df["status"] == "in_review").sum()),
        "weekly": weekly,
    }


def applicant_status(case_id):
    """The stage an applicant sees: from the pipeline if the case is in it, otherwise worked out on the fly."""
    try:
        case = get_case(case_id)["case"]
        return {"status": case["status"], "label": STATUSES[case["status"]], "in_pipeline": True,
                "approved_amount": case["approved_amount"]}
    except KeyError:
        pass
    settings = get_settings()
    primary = primary_scores()
    if case_id not in primary.index:
        return {"status": None, "label": None, "in_pipeline": False, "approved_amount": None}
    if primary.at[case_id] < settings["primary_cutoff"]:
        status = "approved_primary"
    else:
        scores = team_second_look_scores([case_id]) if using_team_model() else second_look_scores()
        status = second_look_status(scores.at[case_id, "pd_calibrated"], scores.at[case_id, "cutoff"], settings["review_band"])
    return {"status": status, "label": STATUSES[status], "in_pipeline": False, "approved_amount": None}


def whatif(case_id, changes):
    """Where this application would land with these changes: primary, Second Look, review or declined."""
    roles = storage.get_model_roles()
    settings = get_settings()
    primary = applicant.score(roles["primary"], case_id, changes)
    if primary["pd_raw"] < settings["primary_cutoff"]:
        return {"status": "approved_primary", "label": STATUSES["approved_primary"], "approves": True}
    second = applicant.score(roles["second_look"], case_id, changes)
    status = second_look_status(second["pd_calibrated"], second["second_look"]["threshold"], settings["review_band"])
    return {"status": status, "label": STATUSES[status], "approves": status == "approved_second_look"}
