"""Build tidy submission x instance tables from a sparse checkout of
github.com/SWE-bench/experiments (evaluation/{verified,lite,multilingual}).

Per-instance outcome sources (in priority order):
  1. per_instance_details.json : {instance_id: {resolved: bool, cost, api_calls}}
  2. results/results.json      : {"resolved": [ids], "generated": [...], ...}
Instances not listed as resolved count as failures (leaderboard convention: the
denominator is the full split, 500 / 300 / 300 tasks).
"""
import json, os, re, glob, sys
import yaml
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data/experiments"
SPLITS = {"verified": 500, "lite": 300, "multilingual": 300}


def load_meta(d):
    for fn in ("metadata.yaml", "metadata.yml"):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            try:
                return yaml.safe_load(open(p)) or {}, fn
            except Exception as e:  # malformed yaml
                return {"_yaml_error": str(e)}, fn
    return {}, None


def flat_meta(m):
    info = m.get("info", {}) or {}
    tags = m.get("tags", {}) or {}
    model = tags.get("model")
    if isinstance(model, list):
        model = ";".join(map(str, model))
    sysd = tags.get("system", {}) or {}
    return dict(
        name=info.get("name"), reported_resolved=info.get("resolved"),
        model_release_date=info.get("model_release_date"),
        model=model, org=tags.get("org"), agent=tags.get("agent"),
        agent_org=tags.get("agent_org"), model_display=tags.get("model_display"),
        model_org=tags.get("model_org"), os_model=tags.get("os_model"),
        os_system=tags.get("os_system"), checked=tags.get("checked"),
        attempts=sysd.get("attempts") if isinstance(sysd, dict) else None,
        mini_version=info.get("mini-swe-agent_version"),
        cost_total=info.get("cost"),
    )


def main():
    subs, outcomes = [], []
    for split in SPLITS:
        for d in sorted(glob.glob(os.path.join(ROOT, "evaluation", split, "*"))):
            if not os.path.isdir(d):
                continue
            sid = os.path.basename(d)
            m, mfn = load_meta(d)
            row = dict(split=split, submission=sid, date=pd.to_datetime(sid[:8], format="%Y%m%d", errors="coerce"),
                       meta_file=mfn, **flat_meta(m))
            pid = os.path.join(d, "per_instance_details.json")
            rj = os.path.join(d, "results", "results.json")
            src, res = None, None
            if os.path.exists(pid):
                dd = json.load(open(pid))
                res = {k: dict(resolved=bool(v.get("resolved")), cost=v.get("cost"), api_calls=v.get("api_calls"))
                       for k, v in dd.items()}
                src = "per_instance_details"
            elif os.path.exists(rj):
                dd = json.load(open(rj))
                resolved = dd.get("resolved", [])
                if isinstance(resolved, dict):
                    resolved = list(resolved)
                listed = set()
                for k, v in dd.items():
                    if isinstance(v, list):
                        listed |= set(v)
                res = {k: dict(resolved=(k in set(resolved)), cost=None, api_calls=None) for k in listed}
                for k in resolved:
                    res[k]["resolved"] = True
                src = "results_json"
            row["source"] = src
            row["n_listed"] = len(res) if res else 0
            subs.append(row)
            if res:
                for k, v in res.items():
                    outcomes.append(dict(split=split, submission=sid, instance_id=k, **v))
    S = pd.DataFrame(subs)
    O = pd.DataFrame(outcomes)
    return S, O


if __name__ == "__main__":
    S, O = main()
    S.to_csv("subs_raw.csv", index=False)
    O.to_parquet("outcomes_raw.parquet", index=False)
    print(S.groupby(["split", "source"], dropna=False).size())
