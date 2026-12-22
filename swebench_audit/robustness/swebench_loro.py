"""Leave-one-repository-out (LORO) recomputation of the SWE-bench Verified record-jump audit and of the
greedy certified chain, plus per-jump cross-repository sign consistency.
Uses certbounds.py (the paper's certificate code) for the certificates. Inputs: swebench_tidy.parquet,
swebench_submissions.csv. Outputs: loro_summary.csv, loro_jump_detail.csv, jump_repo_signs.csv."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
import certbounds as cb
D = 0.05; BITS = (0, 8, 16)
T = pd.read_parquet("src/tidy.parquet"); T = T[T.split == "verified"].sort_values(["submission", "instance_id"])
S = pd.read_csv("src/subs.csv", parse_dates=["date"])
ok = S[(S.split == "verified") & (S.status == "ok")].sort_values(["date", "submission"]).reset_index(drop=True)
subs = ok.submission.tolist()
inst = np.sort(T.instance_id.unique()); repo = T.drop_duplicates("instance_id").set_index("instance_id").repo.reindex(inst).values
Y = np.stack([T[T.submission == s].resolved.values.astype(np.int32) for s in subs])      # (173, 500)
repos = sorted(set(repo))

def cp_mat(Ym, b):
    N = Ym.shape[1]; n10 = Ym @ (1 - Ym).T; n01 = n10.T; a = D * 2.0 ** -b
    return cb.cp_lower(n10, N, a / 2) - cb.cp_upper(n01, N, a / 2)

def env_lb(Ym, rep, i, j, b):
    rr = sorted(set(rep)); d = np.array([Ym[i, rep == r].mean() - Ym[j, rep == r].mean() for r in rr])
    z = (d + 1) / 2
    return max(2 * cb.kl_lower_bounded(z, D, b) - 1, 2 * cb.eb_lower(z, D, b) - 1,
               2 * cb.betting_lower(z, D, b, n_perm=200, grid=1001) - 1)

def audit(Ym, rep, label, env=True):
    k = Ym.sum(1); LB = {b: cp_mat(Ym, b) for b in BITS}
    best = 0; jumps = []
    for i in range(1, len(subs)):
        if k[i] > k[best]:
            if ok.date[i] >= pd.Timestamp("2024-01-01"):
                jumps.append((i, best))
            best = i
    row = dict(left_out=label, n_tasks=Ym.shape[1], n_repos=len(set(rep)), n_jumps=len(jumps),
               leader=subs[best], leader_rate=k[best] / Ym.shape[1])
    for b in BITS:
        row[f"cp_b{b}"] = int(sum(LB[b][i, j] > 0 for i, j in jumps))
    for b in BITS:   # greedy certified chain
        cur = 0; st = 0
        for i in range(1, len(subs)):
            if k[i] > k[cur] and LB[b][i, cur] > 0:
                st += 1; cur = i
        row[f"chain_b{b}"] = st
    if env:
        row["env_jumps_b0"] = int(sum(env_lb(Ym, rep, i, j, 0) > 0 for i, j in jumps))
        # repository-level chain (betting/kl/EB max) at b=0
        cur = 0; st = 0
        for i in range(1, len(subs)):
            if k[i] > k[cur] and env_lb(Ym, rep, i, cur, 0) > 0:
                st += 1; cur = i
        row["env_chain_b0"] = st
    det = [dict(left_out=label, new=subs[i], prev=subs[j], **{f"cp_b{b}": float(LB[b][i, j]) for b in BITS}) for i, j in jumps]
    return row, det

rows, dets = [], []
r, d = audit(Y, repo, "none"); rows.append(r); dets += d; print(r, flush=True)
for rp in repos:
    keep = repo != rp
    r, d = audit(Y[:, keep], repo[keep], rp); r["tasks_removed"] = int((~keep).sum()); rows.append(r); dets += d; print(r, flush=True)
pd.DataFrame(rows).to_csv("loro_summary.csv", index=False)
pd.DataFrame(dets).to_csv("loro_jump_detail.csv", index=False)

# per-jump repository sign consistency for the full-data record jumps
k = Y.sum(1); best = 0; out = []; LB0 = cp_mat(Y, 0)
for i in range(1, len(subs)):
    if k[i] > k[best]:
        d = np.array([Y[i, repo == r].mean() - Y[best, repo == r].mean() for r in repos])
        out.append(dict(new=subs[i], prev=subs[best], date=ok.date[i], gain_pp=100 * (k[i] - k[best]) / 500,
                        cp_b0=float(LB0[i, best]), n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()), n_zero=int((d == 0).sum()),
                        env_diff=float(d.mean()), django_share_of_net_gain=float(((Y[i] - Y[best])[repo == "django/django"]).sum() / max(k[i] - k[best], 1)),
                        **{f"d_{r.split('/')[1]}": float(x) for r, x in zip(repos, d)}))
        best = i
pd.DataFrame(out).to_csv("jump_repo_signs.csv", index=False)
print("done")
