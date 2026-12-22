# certify: how many bits of evidence does a benchmark claim have?

A small command-line tool and library (numpy and scipy only) for the bookkeeping recommended in the paper.

Every paired comparison between two agents on the same tasks yields **evidence, measured in bits**. Choosing the system after looking at the results (tuning prompts, picking the best of K configurations,
running an automated scaffold search) **spends bits** from that amount. The cost is the description length *b* of
the chosen system under a prior written down before the evaluation, e.g. log2 K for a pre-listed grid of K
configurations. A claim is certified at level δ when evidence > *b* + log2(1/δ). Evidence as the log of an e-value
is standard (Shafer 2021, *Testing by betting*; Vovk and Wang 2021, *E-values*), and the bit charge is a
prior-weighted Bonferroni correction. The tool makes this bookkeeping routine.

| Claim | Evidence (bits) | Ceiling |
|---|---|---|
| A beats B on new tasks from the same repositories (task level, i.i.d. tasks) | e = −log2 p of the exact one-sided sign test on the discordant tasks | grows with the number of discordant tasks |
| A beats B on new repositories (repository level) | e = Σ_j log2(1 + D_j), D_j the per-repository difference | the number of repositories *n* |

A lower bound on the *size* of a task-level gain (the exact conditional McNemar bound used in the coding studies)
needs one more bit. The product bet earns at most one bit per repository, and no top-monotone certificate supports
a repository-level claim once *b* > *n* − log2(1/δ) (paper, Prop. 1). For SWE-bench Verified (12 repositories) the limit is
7.68 bits, whatever the data.

## Usage

```bash
# one paired comparison: a CSV with one row per task, 0/1 outcomes, optional repository column
python certify/certify.py compare certify/examples/swebench_verified_2024_record.csv --env repo --bits 8
```
```
tasks N = 500; system = 0.1580, baseline = 0.0700, gain = +0.0880
wins n10 = 58, losses n01 = 14
task-level evidence  e = -log2 p(sign test) = 23.53 bits
  spendable on selection: 19.21 bits (sign), 18.21 bits (with a size bound)
  at b = 8 bits: sign certified = True; McNemar lower bound on gain = +0.0168
repositories n = 12; equal-weight gain = +0.1592; worse on 0, better on 9
repository-level evidence  e = sum log2(1 + D_j) = 2.24 bits (ceiling n = 12; spendable -2.08 bits)
  at b = 8 bits: certified = False; product lower bound = -0.4414
  no repository-level claim can be certified above b = 7.68 bits by any top-monotone certificate
```
This is the strongest state-of-the-art jump in SWE-bench Verified's public record (SWE-agent + Claude 3 Opus over
RAG + Claude 3 Opus, April 2024). It has 23.5 bits of task-level evidence and 2.24 bits of repository-level evidence.
`examples/swebench_verified_last_record.csv` is the most recent record (December 2025): 1.15 and −0.77 bits.

```bash
# what did the search cost? (a grid of 16; or a 50/50 mixture of the grid and an LM prior over text changes)
python certify/certify.py price --grid 16
python certify/certify.py price --mixture 0.5 --grid 16 --lm-bits 339
# add --json to `compare` for machine-readable output
```

```bash
# planning: wins needed (task level) and smallest certifiable per-repository gain, per bit budget
python certify/certify.py plan
```
```
delta = 0.05. Task level: wins n10 needed (exact sign test; in brackets, with a size bound)
losses n01 | b=0 | b=4 | b=8 | b=16 | b=32
         0 | 5 (6) | 9 (10) | 13 (14) | 21 (22) | 37 (38)
         1 | 7 (8) | 12 (13) | 16 (17) | 25 (26) | 41 (42)
         2 | 9 (10) | 14 (15) | 19 (20) | 28 (29) | 45 (46)
         5 | 13 (15) | 20 (21) | 25 (26) | 35 (37) | 54 (55)
        10 | 20 (23) | 28 (30) | 34 (36) | 46 (47) | 67 (68)
        20 | 33 (36) | 43 (45) | 51 (53) | 65 (66) | 88 (90)

Repository level: smallest constant per-repository gain certifiable (product certificate; - = none)
repos n | b=0 | b=4 | b=8 | b=16 | b=32 | max bits
     12 | 0.284 | 0.617 | - | - | - | 7.68
     20 | 0.162 | 0.334 | 0.533 | - | - | 15.68
     50 | 0.062 | 0.122 | 0.186 | 0.325 | 0.655 | 45.68
    100 | 0.030 | 0.059 | 0.089 | 0.151 | 0.286 | 95.68
```
Rule of thumb: with no losses, every bit of selection costs one more clean win; each of the first few losses costs two to
four more.

## What the numbers assume
* **One designated run per task, fixed before selection** (paper, assumption A2). Reporting the best of several
  runs is itself a selection and must be charged in *b*.
* **The prior is fixed before the evaluation data are seen.** A grid of K configurations costs log2 K bits only if
  the grid was written down first. A prompt or scaffold described in free text costs its description length,
  hundreds of bits under a language-model prior in our studies.
* Task-level claims treat tasks as i.i.d. draws (Model T). Repository-level claims treat repositories as i.i.d.
  draws and weight each repository equally.

## Evidence for every public SWE-bench submission
`swebench_audit/results/robustness/evidence_bits_submissions.csv` lists, for each of the 268 parsed submissions, its
task- and repository-level evidence against the record holder at its date.

## Tests
`python certify/test_certify.py` checks the library against stored results: all 15 primary McNemar bounds of the
coding studies v3 and v4, the 7.68-bit and 0.284 limits at 12 repositories, the 62 repositories needed for a constant
5% gain, the 10 clean wins needed at 4 bits, and the sign-test counts of `swebench_audit/robustness/sign_test_counts.py`.
