# Study R6: repository-level certificates on RepoBench

Pre-registered design with GitHub repositories as environments: `prereg/preregistration_r6.md`. Status: pilots run, protocol not frozen, no main run (the pilot menu showed too little effect); the pilot outputs are in `results/`.

| File | Purpose |
|---|---|
| `run_local.sh` | every step on a server without Slurm (`./run_local.sh` prints the list) |
| `slurm/r6.sbatch` | the same for Slurm (fill in the placeholders) |
| `harness/get_data6.py`, `prep6.py` | download RepoBench at a pinned revision, build the pool without looking at outcomes |
| `harness/menu6.py` | the 16 prompt scaffolds and the scoring rule |
| `harness/run6.py` | vLLM driver: search, logged selection, sealed |
| `harness/certs6.py`, `certbounds.py` | certificates and the selection rule |
| `harness/power6.py` | design calculation from the pilots |
| `harness/freeze6.py` | hashes and time stamp |
| `harness/analysis6.py` | all registered endpoints; written and tested on synthetic outcomes before the freeze |
| `data/pool_r6_ids.csv` | task and repository ids; the pool itself contains third-party code and is rebuilt by `./run_local.sh data` |
