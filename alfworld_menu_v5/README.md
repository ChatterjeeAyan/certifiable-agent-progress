# Study A5: pre-registered ALFWorld menu study (scenes as environments)

Protocol: `prereg/preregistration_a5.md`, frozen 2026-12-14T05:53:32Z with the hashes in `prereg/hashes_a5.txt`.
Operational deviations (two, neither changes an episode): `prereg/deviations_a5.md`.

Design: the 108 ALFWorld training scenes are the environments. Per seed, 72 search and 36 sealed scenes, 6 games per scene.
Agents: Qwen2.5-7B/14B/32B-Instruct, greedy decoding, 3 seeds each. The menu has 16 configurations from 4 binary knobs,
priced at 4 bits. Selection: the largest environment-level betting bound over the default at 4 bits on the search scenes.

Outcome (all numbers from `results/`):

| Endpoint | Result |
|---|---|
| P1: environment-level bound > 0 at 4 bits in at least 7 of 9 runs | **missed**: 6 of 9 (all 7B and 14B runs; no 32B run) |
| S1: task-level McNemar bound at 4 bits | 9 of 9 |
| S2: certificates at the LM text price (88.6 to 434.5 bits) | 0 of 9 at either level |
| S3: sealed scenes | gain at least the search-scene bound in 9 of 9; 0-bit bound > 0 in 7 of 9 |
| S6: selection re-applied on n random search scenes | certified fraction 0 at n = 12 for every agent; 7B 1.00 and 14B 0.97 at n = 48; 32B 0 at every n |
| S7: selected vs runner-up at 8 bits | 0 of 9 |
| S5 (exploratory; coded after the runs, see `prereg/deviations_a5.md`) | 36/36 holdout inside search certifies at 0 bits in the 6 7B/14B runs, no 32B run; empirical best = registered selection in 8 of 9 |

Exploratory (not pre-registered): with the number of tasks fixed at 72 (`harness/explore_fixedN5.py`), the task-level
certified fraction does not depend on how many scenes the tasks come from, while the environment-level fraction rises
from 0 (12 scenes) to 0.65 (7B) and 0.71 (14B) at 72 scenes. Resampling the 32B scenes to 144 scenes
(`harness/explore_scenes_needed5.py`) certifies in 97% of resamples, against 39% at 72.

Which test certifies (exploratory, after the data were known; `harness/price_of_validity.py`, `results/price_of_validity_*.csv`): on
the nine registered selections at 4 bits, the kl and empirical-Bernstein bounds certify 0, the registered betting bound 6, the
product bet 8 and the t-test 9. The registered result stays 6 of 9.

Reproduce from this folder (Python 3.10+, numpy, pandas, scipy, matplotlib):

    python harness/analysis5.py            # registered endpoints -> results/a5_*.csv, a5_endpoints.json, results_summary_a5.md
    python harness/s5_exploratory5.py      # registered exploratory S5
    python harness/explore_fixedN5.py      # exploratory, about 20 min
    python harness/explore_scenes_needed5.py
    python harness/price_of_validity.py    # exploratory, every environment-level test on the same selections
    python harness/tables5.py              # appendix tables
    python harness/make_figures5.py        # figures/fig_a5.pdf

Running the agents needs ALFWorld data (`ALFWORLD_DATA`), vLLM and a GPU: see `slurm/a5.sbatch` (fill in the
`#SBATCH` placeholders for your cluster).
