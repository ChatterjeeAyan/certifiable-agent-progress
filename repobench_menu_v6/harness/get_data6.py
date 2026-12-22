"""Download the RepoBench v1.1 Python files that prep6.py reads, at the pinned revision. python get_data6.py OUT_DIR"""
import os, sys, urllib.request
REV = "8a7cf0c8942cc1aa066bf261839650ac55a2ff79"; U = f"https://huggingface.co/datasets/tianyang/repobench_python_v1.1/resolve/{REV}/data/"
F = {"python_cross_file_first_0.parquet": "cross_file_first-00000-of-00002-baebda7f3a6e980a.parquet", "python_cross_file_first_1.parquet": "cross_file_first-00001-of-00002-5780ed62c5162a3e.parquet", "python_cross_file_random_0.parquet": "cross_file_random-00000-of-00001-523c739d72005569.parquet"}
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for k, v in F.items():
    p = os.path.join(out, k)
    if not os.path.exists(p): urllib.request.urlretrieve(U + v, p + ".part"); os.replace(p + ".part", p)
    print(p, os.path.getsize(p))
