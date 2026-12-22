"""Study R6 pools (outcome-blind). Source: tianyang/repobench_python_v1.1 (RepoBench v1.1, Python), splits
cross_file_first and cross_file_random. Environment = GitHub repository.
Filters: target line non-empty and not a comment; duplicates within a repository removed; tasks whose context+target occur in
two repositories removed; one repository per owner (smallest hash).
Main: repositories with >= 4 remaining tasks, ordered by sha256("r6repo|name"); the first 930 form 3 disjoint blocks of 310
(240 SEARCH + 70 SEALED); 4 tasks each in sha256("r6task|id") order. Pilot: 60 repositories with 2-3 tasks (in no block).
Usage: python prep6.py PARQUET_DIR OUT_DIR
Writes pool_r6.jsonl (with code; not released) and pool_r6_ids.csv (ids only; released)."""
import glob, hashlib, json, os, sys
import pandas as pd
H = lambda s: hashlib.sha256(s.encode()).hexdigest()
src, out = sys.argv[1:3]; A = []
for c in ("cross_file_first", "cross_file_random"):
    for f in sorted(glob.glob(f"{src}/python_{c}_*.parquet")):
        d = pd.read_parquet(f); d["setting"] = c; A.append(d)
d = pd.concat(A, ignore_index=True); n0 = len(d)
t = d.next_line.str.strip(); d = d[(t.str.len() > 0) & ~t.str.startswith("#")]
d["key"] = [H(c[-500:] + "|" + n.strip()) for c, n in zip(d.cropped_code, d.next_line)]
d = d.drop_duplicates(["repo_name", "key"])
d = d[d.groupby("key").repo_name.transform("nunique") == 1]
d["task_id"] = ["r6_" + H("|".join([r, f, k]))[:14] for r, f, k in zip(d.repo_name, d.file_path, d.key)]
d["owner"] = d.repo_name.str.split("/").str[0].str.lower(); d["rh"] = [H("r6repo|" + r) for r in d.repo_name]
keep = d.sort_values("rh").drop_duplicates("owner").repo_name; d = d[d.repo_name.isin(set(keep))]
cnt = d.groupby("repo_name").size(); d["th"] = [H("r6task|" + x) for x in d.task_id]
main = d[d.repo_name.map(cnt) >= 4].drop_duplicates("repo_name").sort_values("rh").repo_name.tolist()
pil = d[d.repo_name.map(cnt).isin([2, 3])].drop_duplicates("repo_name").sort_values("rh").repo_name.tolist()[:60]
print("rows", n0, "after filters", len(d), "repos", len(cnt), "repos >=4 tasks", len(main))
role = {}
for i, r in enumerate(main[:930]): role[r] = (i // 310, "search" if i % 310 < 240 else "sealed")
for r in pil: role[r] = (-1, "pilot")
assert len(main) >= 930
d = d[d.repo_name.isin(role)].sort_values(["rh", "th"]).groupby("repo_name").head(4)
rows = []
for x in d.itertuples():
    b, s = role[x.repo_name]
    rows.append(dict(task_id=x.task_id, env=H("r6env|" + x.repo_name)[:12], repo=x.repo_name, block=b, split=s, setting=x.setting, file_path=x.file_path,
        created_at=str(x.created_at), next_line=x.next_line, imports=x.import_statement, code=x.cropped_code[-60000:],
        context=[dict(identifier=c["identifier"], path=c["path"], snippet=c["snippet"]) for c in x.context]))
with open(f"{out}/pool_r6.jsonl", "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)
I = pd.DataFrame(rows)[["task_id", "env", "repo", "file_path", "block", "split", "setting", "created_at"]]; I.to_csv(f"{out}/pool_r6_ids.csv", index=False)
print(I.groupby(["block", "split"]).agg(repos=("env", "nunique"), tasks=("task_id", "size")))
