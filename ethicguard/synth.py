"""TEST FIXTURE ONLY: a tiny dataset in the CERT r6.2 file layout, used to check that the
code runs end to end. It is not CERT data and nothing computed from it is a result.

    python -m ethicguard.synth --out fixture
"""
import argparse
import csv
import json
import os
from datetime import datetime, timedelta

import numpy as np

WORDS = "meeting report budget project schedule review client update team quarter plan design".split()
ANGRY = "unfair resign angry quit leave complain frustrated ignored underpaid".split()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--users", type=int, default=30)
    ap.add_argument("--days", type=int, default=160)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    os.makedirs(os.path.join(a.out, "r6.2"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "answers", "r6.2-1"), exist_ok=True)
    users = [f"USR{1000 + i}" for i in range(a.users)]
    insiders = {users[3]: (0.50, 0.62), users[11]: (0.66, 0.78), users[20]: (0.84, 0.97)}
    start = datetime(2010, 1, 4)
    W = {k: csv.writer(open(os.path.join(a.out, "r6.2", f"{k}.csv"), "w", newline="")) for k in
         ["logon", "device", "file", "email", "http"]}
    W["logon"].writerow(["id", "date", "user", "pc", "activity"])
    W["device"].writerow(["id", "date", "user", "pc", "file_tree", "activity"])
    W["file"].writerow(["id", "date", "user", "pc", "filename", "activity", "to_removable_media",
                        "from_removable_media", "content"])
    W["email"].writerow(["id", "date", "user", "pc", "to", "cc", "bcc", "from", "activity", "size", "attachments", "content"])
    W["http"].writerow(["id", "date", "user", "pc", "url", "activity", "content"])
    det = {u: csv.writer(open(os.path.join(a.out, "answers", "r6.2-1", f"r6.2-1-{u}.csv"), "w", newline=""))
           for u in insiders}
    n = 0
    fmt = lambda t: t.strftime("%m/%d/%Y %H:%M:%S")
    for di in range(a.days):
        day = start + timedelta(days=di)
        if day.weekday() >= 5 and rng.random() < 0.9:
            continue
        for u in users:
            if rng.random() < 0.05:
                continue
            pc = f"PC-{users.index(u):04d}"
            bad = u in insiders and insiders[u][0] <= di / a.days <= insiders[u][1] and rng.random() < 0.6
            h = int(rng.integers(7, 10))
            ev = []
            ev.append(("logon", [fmt(day + timedelta(hours=h)), u, pc, "Logon"]))
            ev.append(("logon", [fmt(day + timedelta(hours=h + 8)), u, pc, "Logoff"]))
            for _ in range(rng.poisson(4)):
                to = f"{users[rng.integers(len(users))].lower()}@dtaa.com"
                ev.append(("email", [fmt(day + timedelta(hours=h + 1, minutes=int(rng.integers(400)))), u, pc, to, "", "",
                                     f"{u.lower()}@dtaa.com", "Send", str(int(rng.integers(5000, 40000))), "",
                                     " ".join(rng.choice(WORDS, 8))]))
            for _ in range(rng.poisson(10)):
                ev.append(("http", [fmt(day + timedelta(hours=h + 2, minutes=int(rng.integers(300)))), u, pc,
                                    f"http://site{rng.integers(200)}.com/page", "WWW Visit", "x"]))
            for _ in range(rng.poisson(3)):
                ev.append(("file", [fmt(day + timedelta(hours=h + 3)), u, pc, "C:\\docs\\a.doc", "File Open", "False", "False", "x"]))
            if bad:
                late = day + timedelta(hours=22, minutes=int(rng.integers(50)))
                ev.append(("logon", [fmt(late), u, pc, "Logon"]))
                ev.append(("device", [fmt(late + timedelta(minutes=2)), u, pc, "R:\\", "Connect"]))
                for _ in range(4):
                    ev.append(("file", [fmt(late + timedelta(minutes=5)), u, pc, "R:\\secret.doc", "File Copy", "True", "False", "x"]))
                ev.append(("http", [fmt(late + timedelta(minutes=8)), u, pc, "http://wikileaks.org/upload", "WWW Upload", "x"]))
                ev.append(("http", [fmt(late + timedelta(minutes=9)), u, pc, "http://www.dropbox.com/x", "WWW Upload", "x"]))
                ev.append(("email", [fmt(late + timedelta(minutes=10)), u, pc, "someone@gmail.com", "", "boss@gmail.com",
                                     f"{u.lower()}@dtaa.com", "Send", "90000", "C:\\secret.doc(81234)",
                                     " ".join(rng.choice(ANGRY, 8))]))
            for kind, row in ev:
                n += 1
                rid = f"{{ID-{n}}}"
                W[kind].writerow([rid] + row)
                if bad and kind in ("device", "http") or (bad and kind == "file" and "R:" in row[3]):
                    det[u].writerow([kind, rid] + row)
    with open(os.path.join(a.out, "answers", "insiders.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "scenario", "details", "user", "start", "end"])
        for k, u in enumerate(insiders):
            w.writerow(["6.2", k + 1, f"r6.2-1-{u}.csv", u, "", ""])
    json.dump({"synthetic": True, "note": "test fixture, not CERT data"},
              open(os.path.join(a.out, "FIXTURE.json"), "w"))


if __name__ == "__main__":
    main()
