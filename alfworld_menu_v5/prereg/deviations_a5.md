# Deviations from the A5 pre-registration

(Release copy: Slurm job ids and node names removed for anonymity; otherwise identical to the log kept during the runs.)

* 2026-12-14 (operational, no effect on any decision). The first 32B job finished the seed-0 search and then
  failed at the selection step because the ALFWorld Python environment lacked scipy (imported by certbounds.py). scipy
  1.15.3 was installed; the selection for qwen32b seed 0 was then run on the login node with the frozen code
  (08:30:42 UTC, before any sealed task) and the job was resubmitted. No code or data file in hashes_a5.txt changed.
* 2026-12-15 (operational, no effect on any episode). The 7B and 14B jobs failed on one cluster node with
  "No space left on device" in /tmp: TextWorld PDDL loads a 44 MB copy of libdownward.so per environment from a
  temporary directory and never unloads it, so pool workers accumulate deleted copies. harness/run5.py now recycles each
  worker after 10 episodes (Pool maxtasksperchild; new sha256 af3f0d0beec7ab1be0b5cafa995a71c05b63f965e9be2bb7b13b997c90bdbc5f) and jobs set
  TMPDIR to a directory on scratch. Decoding is greedy with per-episode seeds, so no episode changes. Completed episodes
  were kept (an episode is written only when it finishes); the jobs resume from them.

## Added after the runs (2026-12-16)

* S5 (registered as exploratory: empirical-best selection, a 36/36 scene holdout inside SEARCH certified at 0 bits,
  per-knob main effects) was not coded in harness/analysis5.py at the freeze. It is implemented in
  harness/s5_exploratory5.py, which uses only search-scene episodes and the frozen certificate code; the holdout split
  orders scenes by sha256("a5s5|seed|scene"). Results: results/a5_s5.csv, results/a5_s5_knobs.csv.
