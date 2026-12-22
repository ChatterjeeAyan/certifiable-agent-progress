"""v4 task pool (outcome-blind): LiveCodeBench code_generation_lite problems added in releases v5 and v6
(files test5.jsonl and test6.jsonl), contest date >= 2024-10-01, i.e. after the Qwen2.5-Coder-Instruct release.
None of these problems was used in the v2 pilot or the v3 replication (those used HumanEval+/MBPP+).

    python harness/prep4.py LCB_DIR [--pilot]
LCB_DIR holds test5.jsonl and test6.jsonl (and test4.jsonl for --pilot) from
https://huggingface.co/datasets/livecodebench/code_generation_lite.

Writes
  data/tasks_v4.json           pool: id, platform, difficulty, contest, prompt fields, public tests, families, splits
  $CAP_TESTS/<sha>.json        hidden (private) tests per task, outside the repository (large; re-derivable from LCB)
  data/tasks_v4_manifest.json  sha256 of each task's public and private tests, and of the source files
With --pilot: 20 problems from test4.jsonl (contest dates Jun-Sep 2024, NOT in the pool) -> data/tasks_v4_pilot.json.

Families: family_topic = platform/difficulty (6); family_fine = contest id.
Splits (hash-based, within family_topic): sorted by sha256("v4fresh|"+id), positions i mod 10 in {0,3,6} are FRESH
(sealed); the rest is SEARCH. Holdout label inside SEARCH: sorted by sha256("v4ab|"+id), alternating A/B.
"""
import argparse, base64, hashlib, json, os, pickle, sys, zlib

DATE_MIN = "2024-10-01"


def _h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def private_tests(r):
    s = r["private_test_cases"]
    try:
        return json.loads(s)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(s.encode("utf-8")))))


def to_task(r):
    meta = json.loads(r["metadata"]) if r.get("metadata") else {}
    pub = json.loads(r["public_test_cases"])
    kind = "functional" if pub and pub[0]["testtype"] == "functional" else "stdin"
    tid = f"LCB/{r['platform']}/{r['question_id']}"
    return {"task_id": tid, "source": "livecodebench", "platform": r["platform"], "difficulty": r["difficulty"],
            "contest_id": r["contest_id"], "contest_date": r["contest_date"][:10], "title": r["question_title"],
            "question": r["question_content"], "starter_code": r["starter_code"] or "", "kind": kind,
            "func_name": meta.get("func_name"), "public_tests": [{"input": t["input"], "output": t["output"]} for t in pub],
            "family_topic": f"{r['platform']}/{r['difficulty']}", "family_fine": r["contest_id"]}


def assign_splits(tasks):
    fam = {}
    for t in tasks: fam.setdefault(t["family_topic"], []).append(t)
    for f, ts in fam.items():
        for i, t in enumerate(sorted(ts, key=lambda t: _h("v4fresh|" + t["task_id"]))):
            t["split3"] = "FRESH" if (i % 10) in (0, 3, 6) else "SEARCH"
        srch = sorted([t for t in ts if t["split3"] == "SEARCH"], key=lambda t: _h("v4ab|" + t["task_id"]))
        for i, t in enumerate(srch): t["split"] = "A" if i % 2 == 0 else "B"
        for t in ts:
            if t["split3"] == "FRESH": t["split"] = "F"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("lcb_dir"); ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    tests_dir = os.environ.get("CAP_TESTS", os.path.join("data", "lcb_tests"))
    os.makedirs(tests_dir, exist_ok=True); os.makedirs("data", exist_ok=True)
    files = ["test4.jsonl"] if a.pilot else ["test5.jsonl", "test6.jsonl"]
    tasks, manifest = [], {"source_files": {}, "date_min": DATE_MIN, "tasks": {}}
    for fn in files:
        p = os.path.join(a.lcb_dir, fn)
        manifest["source_files"][fn] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        for l in open(p):
            r = json.loads(l)
            if not a.pilot and r["contest_date"][:10] < DATE_MIN: continue
            t = to_task(r)
            priv = [{"input": x["input"], "output": x["output"]} for x in private_tests(r)]
            hid = json.dumps({"private": priv}, sort_keys=True)
            sha = _h(hid)
            open(os.path.join(tests_dir, sha + ".json"), "w").write(hid)
            t["hidden_sha"] = sha; t["n_private"] = len(priv)
            manifest["tasks"][t["task_id"]] = {"hidden_sha": sha, "public_sha": _h(json.dumps(t["public_tests"], sort_keys=True))}
            tasks.append(t)
    if a.pilot:
        # 20 pilot problems, outside the pool: deterministic choice by hash, balanced over platform
        tasks = sorted(tasks, key=lambda t: _h("v4pilot|" + t["task_id"]))
        pick = [t for t in tasks if t["platform"] == "atcoder"][:12] + [t for t in tasks if t["platform"] == "leetcode"][:8]
        for t in pick: t["split3"] = "PILOT"; t["split"] = "P"
        json.dump(pick, open("data/tasks_v4_pilot.json", "w"), indent=0)
        print("pilot tasks:", len(pick)); return
    assert len({t["task_id"] for t in tasks}) == len(tasks), "duplicate task ids"
    tasks.sort(key=lambda t: t["task_id"])
    assign_splits(tasks)
    json.dump(tasks, open("data/tasks_v4.json", "w"), indent=0)
    json.dump(manifest, open("data/tasks_v4_manifest.json", "w"), indent=1, sort_keys=True)
    from collections import Counter
    print("pool", len(tasks), Counter(t["split3"] for t in tasks), Counter(t["split"] for t in tasks))
    print(Counter((t["family_topic"], t["split3"]) for t in tasks))
    print("contests", len({t["family_fine"] for t in tasks}), "kinds", Counter(t["kind"] for t in tasks))


if __name__ == "__main__":
    main()
