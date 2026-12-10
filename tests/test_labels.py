"""Answer-key labelling rule: label the account where the insider's action happened; an
event under another account counts only after the insider logged on to that PC that day."""
import json
import os

import pandas as pd

from ethicguard import cert, preprocess, relabel, synth

INSIDER, BOSS, PEER = "INS0001", "BOS0002", "PEE0003"


def _email(i, ts, user, pc, frm, act):
    return ["email", f"{{E{i}}}", ts, user, pc, "x@dtaa.com", "", "", frm, act, "100", "", "kw"]


def _answers(tmp_path):
    rows = [
        _email(1, "08/12/2010 08:56:00", BOSS, "PC-B", "boss@dtaa.com", "Send"),   # real boss, before insider logon
        ["logon", "{L1}", "08/12/2010 20:17:00", INSIDER, "PC-B", "Logon"],          # insider on boss's PC
        ["file", "{F1}", "08/12/2010 20:20:00", INSIDER, "PC-B", "R:\\k.exe", "File Copy", "True", "False", "x"],
        _email(2, "08/12/2010 08:10:00", INSIDER, "PC-I", "ins@dtaa.com", "View"),   # insider view: not an action
        ["logon", "{L2}", "08/13/2010 19:02:00", INSIDER, "PC-B", "Logon"],
        ["logon", "{L3}", "08/13/2010 19:22:00", BOSS, "PC-B", "Logon"],             # credential misuse
        _email(3, "08/13/2010 19:27:00", BOSS, "PC-B", "boss@dtaa.com", "Send"),     # the mass email
        _email(4, "08/16/2010 09:00:00", PEER, "PC-P", "peer@dtaa.com", "Send"),     # victim forwarding
        _email(5, "08/17/2010 12:48:00", BOSS, "PC-B", "peer@dtaa.com", "View"),     # boss reading, later
        _email(6, "08/18/2010 10:00:00", INSIDER, "PC-I", "x@dtaa.com", "View"),     # insider view-only day
    ]
    d = tmp_path / "answers"
    d.mkdir()
    pd.DataFrame(rows).to_csv(d / "r6.2-3.csv", header=False, index=False)
    pd.DataFrame([{"dataset": "6.2", "scenario": "3", "details": "r6.2-3.csv", "user": INSIDER,
                   "start": "", "end": ""}]).to_csv(d / "insiders.csv", index=False)
    return d


def test_label_rule(tmp_path):
    lab, ins, audit = cert.labels(str(_answers(tmp_path)))
    got = {(u, str(d.date()), b) for u, d, b in zip(lab["user"], lab["day"], lab["basis"])}
    assert got == {(INSIDER, "2010-08-12", "insider_account"),
                   (INSIDER, "2010-08-13", "insider_account"),
                   (BOSS, "2010-08-13", "credential_misuse")}
    assert audit["credential_misuse_actions"] == 2      # boss logon + mass email, after insider logon
    assert audit["ignored_other_account_events"] == 2   # boss's own Aug 12 send, peer's forward
    assert audit["ignored_views"] == 3


def test_relabel_on_fixture_changes_nothing_and_refreshes_meta(tmp_path):
    synth.main(["--out", str(tmp_path / "fx"), "--users", "24", "--days", "80"])
    ans = str(tmp_path / "fx" / "answers")
    preprocess.main(["--cert", str(tmp_path / "fx" / "r6.2"), "--answers", ans, "--out", str(tmp_path / "w")])
    meta0 = json.load(open(tmp_path / "w" / "preprocess_meta.json"))
    relabel.main(["--answers", ans, "--work", str(tmp_path / "w")])
    meta = json.load(open(tmp_path / "w" / "preprocess_meta.json"))
    assert meta["relabel"]["changes"] == []
    assert meta["malicious_user_days"] == meta0["malicious_user_days"]
    assert meta["malicious_user_days_without_activity"] == meta0["malicious_user_days_without_activity"]
    assert os.path.exists(tmp_path / "w" / "labels_before_relabel.parquet")
