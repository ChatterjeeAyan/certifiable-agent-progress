"""High-precision re-run (R=20000) of the Sim A1 cells that set the reported extremes:
naive coverage min (rho=0, n=12, m=4) and env_from_task min (rho=0.4, n=12, m=64). Writes mc_simA1_cells.csv."""
import sys, pandas as pd
src = open("mc_simA1.py").read().split("rows = []")[0]
sys.argv = ["x", "20000"]; exec(src)
out = []
for rho, n, m in [(0.0, 12, 4), (0.4, 12, 64)]:
    r = setting(rho, n, m); r.update(rho=rho, n=n, m=m, R=R); out.append(r); print(r, flush=True)
pd.DataFrame(out).to_csv("mc_simA1_cells.csv", index=False)
