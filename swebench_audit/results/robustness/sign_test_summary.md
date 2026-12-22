# Exact sign test (McNemar) versus the bounds used in the paper (exploratory)

Certified at budget b iff evidence bits -log2 p >= b + log2(1/delta); delta = 0.05. `cp_disc`: exact
discordant-pair bound as in the paper; `mcnemar_mag`: the magnitude bound of the coding studies.

| set | bits | n | sign | mcnemar_mag | cp_disc |
|---|---|---|---|---|---|
| sota_jumps:lite:all | 0 | 17 | 7 | 4 | 2 |
| sota_jumps:lite:all | 8 | 17 | 1 | 1 | 0 |
| sota_jumps:lite:all | 16 | 17 | 0 | 0 | 0 |
| sota_jumps:lite:all | 32 | 17 | 0 | 0 | 0 |
| sota_jumps:lite:all | 64 | 17 | 0 | 0 | 0 |
| sota_jumps:multilingual:all | 0 | 3 | 1 | 1 | 0 |
| sota_jumps:multilingual:all | 8 | 3 | 0 | 0 | 0 |
| sota_jumps:multilingual:all | 16 | 3 | 0 | 0 | 0 |
| sota_jumps:multilingual:all | 32 | 3 | 0 | 0 | 0 |
| sota_jumps:multilingual:all | 64 | 3 | 0 | 0 | 0 |
| sota_jumps:verified:all | 0 | 32 | 9 | 8 | 3 |
| sota_jumps:verified:all | 8 | 32 | 2 | 2 | 1 |
| sota_jumps:verified:all | 16 | 32 | 1 | 1 | 0 |
| sota_jumps:verified:all | 32 | 32 | 0 | 0 | 0 |
| sota_jumps:verified:all | 64 | 32 | 0 | 0 | 0 |
| sota_jumps:verified:mini-SWE-agent | 0 | 6 | 2 | 2 | 1 |
| sota_jumps:verified:mini-SWE-agent | 8 | 6 | 1 | 1 | 1 |
| sota_jumps:verified:mini-SWE-agent | 16 | 6 | 1 | 1 | 1 |
| sota_jumps:verified:mini-SWE-agent | 32 | 6 | 1 | 1 | 1 |
| sota_jumps:verified:mini-SWE-agent | 64 | 6 | 1 | 1 | 1 |
| same_model_pairs:lite | 0 | 192 | 121 | 111 | 89 |
| same_model_pairs:lite | 8 | 192 | 76 | 70 | 45 |
| same_model_pairs:lite | 16 | 192 | 46 | 45 | 14 |
| same_model_pairs:lite | 32 | 192 | 11 | 11 | 2 |
| same_model_pairs:lite | 64 | 192 | 1 | 0 | 0 |
| same_model_pairs:verified | 0 | 205 | 156 | 148 | 134 |
| same_model_pairs:verified | 8 | 205 | 112 | 103 | 77 |
| same_model_pairs:verified | 16 | 205 | 79 | 77 | 44 |
| same_model_pairs:verified | 32 | 205 | 42 | 40 | 18 |
| same_model_pairs:verified | 64 | 205 | 17 | 16 | 3 |
| mini_adjacent:verified | 0 | 38 | 5 | 5 | 4 |
| mini_adjacent:verified | 8 | 38 | 3 | 3 | 1 |
| mini_adjacent:verified | 16 | 38 | 1 | 1 | 1 |
| mini_adjacent:verified | 32 | 38 | 1 | 1 | 0 |
| mini_adjacent:verified | 64 | 38 | 0 | 0 | 0 |

## Greedy certified chain (sign test)

| split | board | bits | steps |
|---|---|---|---|
| lite | all | 0 | 9 |
| lite | all | 8 | 5 |
| lite | all | 16 | 4 |
| lite | all | 32 | 3 |
| lite | all | 64 | 2 |
| multilingual | all | 0 | 1 |
| verified | all | 0 | 14 |
| verified | all | 8 | 8 |
| verified | all | 16 | 7 |
| verified | all | 32 | 4 |
| verified | all | 64 | 3 |
| verified | mini-SWE-agent | 0 | 3 |
| verified | mini-SWE-agent | 8 | 2 |
| verified | mini-SWE-agent | 16 | 2 |
| verified | mini-SWE-agent | 32 | 2 |
| verified | mini-SWE-agent | 64 | 1 |

## Look-back (median records back until certifiable, sign test; jumps never certifiable excluded)

| split | board | bits | median | count |
|---|---|---|---|---|
| lite | all | 0 | 2.0 | 16 |
| lite | all | 8 | 3.0 | 16 |
| lite | all | 16 | 5.0 | 15 |
| multilingual | all | 0 | 2.0 | 3 |
| multilingual | all | 8 |  | 0 |
| multilingual | all | 16 |  | 0 |
| verified | all | 0 | 2.0 | 32 |
| verified | all | 8 | 4.0 | 31 |
| verified | all | 16 | 6.0 | 31 |
| verified | mini-SWE-agent | 0 | 2.0 | 6 |
| verified | mini-SWE-agent | 8 | 2.5 | 6 |
| verified | mini-SWE-agent | 16 | 3.0 | 6 |
