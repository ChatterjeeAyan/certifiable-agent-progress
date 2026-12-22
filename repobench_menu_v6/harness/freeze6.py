"""Freeze study R6: python harness/freeze6.py   (after the pilot, before any main-block call)
Refuses if the protocol still has placeholders, if prereg/p1.json is missing or if a main-block result exists."""
import datetime, glob, hashlib, json, os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(R)
pre = open("prereg/preregistration_r6.md").read(); bad = []
if "@@" in pre: bad.append("placeholders left in prereg/preregistration_r6.md")
if not os.path.exists("prereg/p1.json") or not isinstance(json.load(open("prereg/p1.json")).get("threshold"), int): bad.append("prereg/p1.json with an integer threshold is missing")
if glob.glob("results/*_b[0-2].jsonl") or os.path.exists("results/selections_r6.jsonl"): bad.append("main-block results exist already")
if os.path.exists("prereg/hashes_r6.txt"): bad.append("already frozen")
if bad: sys.exit("NOT FROZEN: " + "; ".join(bad))
F = sorted(glob.glob("harness/*.py")) + ["data/pool_r6.jsonl", "data/pool_r6_ids.csv", "prereg/preregistration_r6.md", "prereg/p1.json"] + sorted(glob.glob("results/pilot_*.jsonl"))
L = ["frozen_utc " + datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")] + [hashlib.sha256(open(f, "rb").read()).hexdigest() + "  " + f for f in F]
open("prereg/hashes_r6.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
