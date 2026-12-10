"""Streaming readers for the CERT Insider Threat Test Dataset (r6.2 layout).

Each reader yields per-chunk user-day aggregates so a 100 GB release can be
processed on an ordinary laptop. Header rows are detected; if absent, the r6.2
column layout is assumed.
"""
import csv
import glob
import os
import re

import numpy as np
import pandas as pd

from . import config as C

R62_COLUMNS = {
    "logon": ["id", "date", "user", "pc", "activity"],
    "device": ["id", "date", "user", "pc", "file_tree", "activity"],
    "file": ["id", "date", "user", "pc", "filename", "activity", "to_removable_media",
             "from_removable_media", "content"],
    "email": ["id", "date", "user", "pc", "to", "cc", "bcc", "from", "activity", "size",
              "attachments", "content"],
    "http": ["id", "date", "user", "pc", "url", "activity", "content"],
}
DATE_FMT = "%m/%d/%Y %H:%M:%S"
CHUNK = 1_000_000


def find(root, name):
    for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if os.path.basename(p).lower() == f"{name}.csv":
            return p
    raise FileNotFoundError(f"{name}.csv not found under {root}")


def _columns(path, kind):
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        first = next(csv.reader(f))
    if first and first[0].strip().lower() == "id":
        return [c.strip().lower() for c in first], 0
    return R62_COLUMNS[kind], None


def chunks(path, kind, usecols):
    names, header = _columns(path, kind)
    use = [c for c in usecols if c in names]
    for df in pd.read_csv(path, names=None if header == 0 else names, header=header,
                          usecols=use, chunksize=CHUNK, dtype=str, keep_default_na=False,
                          encoding="utf-8", encoding_errors="replace", on_bad_lines="skip"):
        df.columns = [c.lower() for c in df.columns]
        ts = pd.to_datetime(df["date"], format=DATE_FMT, errors="coerce")
        df = df.assign(ts=ts).dropna(subset=["ts"])
        df["day"] = df["ts"].dt.normalize()
        df["hour"] = df["ts"].dt.hour
        df["after_hours"] = ((df["hour"] < C.AFTER_HOURS[0]) | (df["hour"] >= C.AFTER_HOURS[1])).astype(np.int32)
        yield df


def _sum(parts, cols):
    if not parts:
        return pd.DataFrame(columns=["user", "day"] + cols)
    return pd.concat(parts).groupby(["user", "day"], as_index=False)[cols].sum()


def logon_features(path):
    parts, pcs = [], []
    for df in chunks(path, "logon", ["date", "user", "pc", "activity"]):
        act = df["activity"].str.lower()
        df["logon_n"] = (act == "logon").astype(np.int32)
        df["logoff_n"] = (act == "logoff").astype(np.int32)
        df["logon_after_hours"] = df["logon_n"] * df["after_hours"]
        df["logon_weekend"] = df["logon_n"] * (df["ts"].dt.dayofweek >= 5).astype(np.int32)
        parts.append(df.groupby(["user", "day"], as_index=False)[
            ["logon_n", "logoff_n", "logon_after_hours", "logon_weekend"]].sum())
        pcs.append(df[["user", "day", "pc"]].drop_duplicates())
    out = _sum(parts, ["logon_n", "logoff_n", "logon_after_hours", "logon_weekend"])
    d = pd.concat(pcs).drop_duplicates().groupby(["user", "day"]).size().rename("logon_distinct_pc").reset_index()
    return out.merge(d, on=["user", "day"], how="outer")


def device_features(path):
    parts, pcs = [], []
    for df in chunks(path, "device", ["date", "user", "pc", "activity"]):
        con = (df["activity"].str.lower() == "connect").astype(np.int32)
        df["device_connect"] = con
        df["device_after_hours"] = con * df["after_hours"]
        parts.append(df.groupby(["user", "day"], as_index=False)[["device_connect", "device_after_hours"]].sum())
        pcs.append(df.loc[con == 1, ["user", "day", "pc"]].drop_duplicates())
    out = _sum(parts, ["device_connect", "device_after_hours"])
    d = pd.concat(pcs).drop_duplicates().groupby(["user", "day"]).size().rename("device_distinct_pc").reset_index()
    return out.merge(d, on=["user", "day"], how="outer")


def _truthy(s):
    return s.str.strip().str.lower().isin(["true", "1", "yes"]).astype(np.int32)


def file_features(path):
    parts = []
    for df in chunks(path, "file", ["date", "user", "activity", "to_removable_media", "from_removable_media"]):
        df["file_n"] = 1
        df["file_to_removable"] = _truthy(df["to_removable_media"]) if "to_removable_media" in df else 0
        df["file_from_removable"] = _truthy(df["from_removable_media"]) if "from_removable_media" in df else 0
        df["file_after_hours"] = df["after_hours"]
        act = df["activity"].str.lower() if "activity" in df else pd.Series("", index=df.index)
        df["file_write_copy"] = act.str.contains("write|copy").astype(np.int32)
        cols = ["file_n", "file_to_removable", "file_from_removable", "file_after_hours", "file_write_copy"]
        parts.append(df.groupby(["user", "day"], as_index=False)[cols].sum())
    return _sum(parts, ["file_n", "file_to_removable", "file_from_removable", "file_after_hours", "file_write_copy"])


def _n_attach(s):
    num = pd.to_numeric(s, errors="coerce")
    cnt = s.str.split(";").apply(lambda xs: sum(1 for x in xs if x.strip()))
    return num.fillna(cnt).astype(np.int32)


def _external(row_rcpts, domain):
    return sum(1 for r in row_rcpts if r and not r.strip().lower().endswith("@" + domain))


def email_features(path, text_out_dir, sentiment, max_chars=1500):
    """Structured email features + per-user-day sent-email keyword text (written in parts)."""
    os.makedirs(text_out_dir, exist_ok=True)
    parts = []
    for k, df in enumerate(chunks(path, "email", ["date", "user", "to", "cc", "bcc", "activity", "size",
                                                 "attachments", "content"])):
        if "activity" in df:
            df = df[df["activity"].str.lower().isin(["send", ""])]
        rc = (df["to"] + ";" + df["cc"] + ";" + df["bcc"]).str.split(";")
        ext = rc.apply(lambda xs: _external(xs, C.ORG_EMAIL_DOMAIN)).astype(np.int32)
        df = df.assign(email_sent=1, email_external_rcpt=ext,
                       email_attach_external=_n_attach(df["attachments"]) * (ext > 0).astype(np.int32),
                       email_bcc=(df["bcc"].str.strip() != "").astype(np.int32),
                       size=pd.to_numeric(df["size"], errors="coerce").fillna(0))
        g = df.groupby(["user", "day"], as_index=False).agg(
            email_sent=("email_sent", "sum"), email_external_rcpt=("email_external_rcpt", "sum"),
            email_attach_external=("email_attach_external", "sum"), email_bcc=("email_bcc", "sum"),
            email_size_sum=("size", "sum"))
        parts.append(g)
        txt = df.groupby(["user", "day"])["content"].apply(lambda xs: " ".join(xs)[:max_chars]).reset_index()
        txt.rename(columns={"content": "text"}, inplace=True)
        txt["sentiment"] = [sentiment(t) for t in txt["text"]]
        txt.to_parquet(os.path.join(text_out_dir, f"part-{k:05d}.parquet"), index=False)
    out = _sum(parts, ["email_sent", "email_external_rcpt", "email_attach_external", "email_bcc", "email_size_sum"])
    out["email_size_mean"] = out["email_size_sum"] / out["email_sent"].clip(lower=1)
    return out.drop(columns=["email_size_sum"])


def _kw(s, words):
    return s.str.contains("|".join(re.escape(w) for w in words), case=False, regex=True).astype(np.int32)


def http_features(path):
    parts = []
    for df in chunks(path, "http", ["date", "user", "url", "activity"]):
        act = df["activity"].str.lower() if "activity" in df else pd.Series("", index=df.index)
        df["http_n"] = 1
        df["http_upload"] = act.str.contains("upload").astype(np.int32)
        df["http_download"] = act.str.contains("download").astype(np.int32)
        df["http_cloud_storage"] = _kw(df["url"], C.CLOUD_STORAGE_KEYWORDS)
        df["http_job_search"] = _kw(df["url"], C.JOB_SEARCH_KEYWORDS)
        cols = ["http_n", "http_upload", "http_download", "http_cloud_storage", "http_job_search"]
        parts.append(df.groupby(["user", "day"], as_index=False)[cols].sum())
    return _sum(parts, ["http_n", "http_upload", "http_download", "http_cloud_storage", "http_job_search"])


DATE_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{4} \d{2}:\d{2}:\d{2}$")

LABEL_RULE = (
    "A user-day is malicious if the answer key lists an action of the insider on it, labelled on "
    "the account where the action was logged. Actions are logon/logoff, removable-device, file and "
    "web events, and sent emails; viewing or receiving an email is never an action. An event under "
    "another account counts as the insider's action only if the insider had logged on to that same "
    "PC earlier on the same day (credential misuse); otherwise it is a victim's or bystander's "
    "event and is not labelled.")


def _answer_events(path):
    """Parse one answer-key detail file into (kind, ts, user, pc, activity) events."""
    out = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f):
            i = next((k for k, x in enumerate(row) if DATE_RE.match(x.strip())), None)
            if i is None or len(row) < i + 3:
                continue
            kind = row[0].strip().lower()
            ts = pd.to_datetime(row[i].strip(), format=DATE_FMT)
            user, pc = row[i + 1].strip(), row[i + 2].strip()
            if kind == "email":
                # r5+ layout: ..., to, cc, bcc, from, activity, ...; r4 has no activity (sends only)
                act = row[i + 7].strip() if len(row) > i + 7 and row[i + 7].strip() in ("Send", "View") else "Send"
            elif kind == "logon":
                act = row[i + 3].strip() if len(row) > i + 3 else ""
            else:
                act = ""
            out.append((kind, ts, user, pc, act))
    return out


def _is_action(kind, act):
    return kind in ("logon", "device", "file", "http") or (kind == "email" and act == "Send")


def labels(answers_root, release="6.2"):
    """Malicious user-days from the answer key (insiders.csv + per-insider event files).

    Returns (labels, insiders, audit). See LABEL_RULE for what is labelled.
    """
    ins_path = find(answers_root, "insiders")
    ins = pd.read_csv(ins_path, dtype=str)
    ins.columns = [c.strip().lower() for c in ins.columns]
    ins = ins[ins["dataset"].astype(str).str.strip().isin([release, release.rstrip("0")])]
    rows, missing = [], []
    audit = {"rule": LABEL_RULE, "events": 0, "insider_actions": 0, "credential_misuse_actions": 0,
             "ignored_views": 0, "ignored_other_account_events": 0, "credential_misuse_user_days": []}
    for _, r in ins.iterrows():
        cand = glob.glob(os.path.join(answers_root, "**", r["details"]), recursive=True)
        if not cand:
            missing.append(r["details"])
            continue
        insider, scen = r["user"].strip(), str(r["scenario"]).strip()
        ev = _answer_events(cand[0])
        # PCs the insider logged on to, and when first, per day (from the insider's own logon events)
        first_logon = {}
        for kind, ts, user, pc, act in ev:
            if kind == "logon" and user == insider and act.lower() == "logon":
                key = (pc, ts.normalize())
                first_logon[key] = min(first_logon.get(key, ts), ts)
        for kind, ts, user, pc, act in ev:
            audit["events"] += 1
            if not _is_action(kind, act):
                audit["ignored_views"] += 1
                continue
            day = ts.normalize()
            if user == insider:
                audit["insider_actions"] += 1
                rows.append((user, day, scen, insider, "insider_account"))
                continue
            t0 = first_logon.get((pc, day))
            if t0 is not None and ts > t0:
                audit["credential_misuse_actions"] += 1
                rows.append((user, day, scen, insider, "credential_misuse"))
                audit["credential_misuse_user_days"].append([user, str(day.date()), insider, pc])
            else:
                audit["ignored_other_account_events"] += 1
    if missing:
        raise FileNotFoundError(f"answer-key detail files missing: {missing[:5]} ...")
    lab = pd.DataFrame(rows, columns=["user", "day", "scenario", "insider", "basis"]).drop_duplicates(["user", "day"])
    lab["label"] = 1
    audit["credential_misuse_user_days"] = sorted(map(list, {tuple(x) for x in audit["credential_misuse_user_days"]}))
    return lab.reset_index(drop=True), ins, audit


def label_meta(lab, struct_keys):
    """Counts written to preprocess_meta.json (the manuscript's numbers come from these)."""
    m = lab[["user", "day"]].merge(struct_keys[["user", "day"]].drop_duplicates(), on=["user", "day"],
                                   how="left", indicator=True)
    return {"malicious_user_days": int(len(lab)),
            "malicious_user_days_without_activity": int((m["_merge"] == "left_only").sum()),
            "malicious_user_days_by_basis": {k: int(v) for k, v in lab["basis"].value_counts().items()}}
