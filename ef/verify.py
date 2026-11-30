"""Checks the frozen record before and after each run. Exits non-zero if any frozen forecast's SHA-256 no longer
matches forecasts/record.csv, if a frozen file is missing, or if record.csv or runs.csv changed other than by
appending lines since the last commit.

Usage: python -m ef.verify            check files against record.csv and both logs against HEAD
       python -m ef.verify missed D   append a "missed" row for issue date D to runs.csv"""
import os, sys, csv, glob, hashlib, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def fail(msg):
    print(f"::error::{msg}", flush=True); raise SystemExit(1)

def at_head(rel):
    r = subprocess.run(["git", "-C", ROOT, "show", f"HEAD:{rel}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""

def main():
    rows = list(csv.DictReader(open(f"{ROOT}/forecasts/record.csv")))
    for r in rows:
        p = f"{ROOT}/{r['file']}"
        if not os.path.exists(p): fail(f"{r['file']} is in record.csv but missing")
        b = open(p, "rb").read()
        if hashlib.sha256(b).hexdigest() != r["sha256"] or len(b) != int(r["bytes"]): fail(f"{r['file']} does not match its SHA-256 in record.csv")
    listed = {r["file"] for r in rows}
    for p in sorted(glob.glob(f"{ROOT}/forecasts/*/*.json")):
        if os.path.relpath(p, ROOT) not in listed: fail(f"{os.path.relpath(p, ROOT)} is not in record.csv")
    for rel in ("forecasts/record.csv", "forecasts/runs.csv"):
        old = at_head(rel)
        now = open(f"{ROOT}/{rel}").read() if os.path.exists(f"{ROOT}/{rel}") else ""
        if not now.startswith(old): fail(f"{rel} changed other than by appending lines")
    print(f"verified {len(rows)} frozen forecasts")

def missed(D):
    """Log D as missed, once. A later 'made' row for the same date supersedes a 'missed' row."""
    f = f"{ROOT}/forecasts/runs.csv"
    if os.path.exists(f) and any(r["origin"] == D for r in csv.DictReader(open(f))):
        print("already logged", D); return
    run = [os.environ.get(k, "") for k in ("GITHUB_EVENT_NAME", "GITHUB_RUN_ID", "GITHUB_SHA")]
    with open(f, "a") as fh: fh.write(",".join([D, "", "missed", "", "scheduled", *run, ""]) + "\n")
    print("recorded missed", D)

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "missed": missed(sys.argv[2])
    else: main()
