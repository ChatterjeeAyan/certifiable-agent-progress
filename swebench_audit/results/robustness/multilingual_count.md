# SWE-bench Multilingual: 41 or 42 repositories?

**Verdict: 41.** The released data contain 41 distinct repositories. The figure 42 comes from upstream prose, not from the data. The paper's n = 41 for Multilingual (and the derived limit n − log2(1/δ) = 36.68 bits at δ = 0.05) is correct. No number in the manuscript needs to change. A footnote is recommended (text below).

## Evidence (all recomputed 3 Dec 2026)

1. **Leaderboard per-instance files.** Source: `github.com/SWE-bench/experiments`, commit `40f164d5b8f1d249bf95a6df8b74b577fd8e519d` (the same commit as the paper's snapshot), all 14 Multilingual submissions under `evaluation/multilingual/*/per_instance_details.json`. Re-parsing with `build_swebench_data.py` reproduces `swebench_tidy.parquet` exactly (115,900 rows, every value identical).
   * Across all 14 files, the union of instance keys has 301 strings. 300 are well-formed (`org__repo-number`). One, `mrdoob__three`, is malformed and appears in a single file (`20260216_mini-v2.0.0a0_minimax-2-5`, marked unresolved).
     * That file lists 297 well-formed ids. It is missing `mrdoob__three.js-25687`, `mrdoob__three.js-26589`, `mrdoob__three.js-27395` and `tokio-rs__tokio-7139`.
     * The malformed key is most likely the three `three.js` ids collapsed by a key-parsing error (`.js-NNNNN` stripped).
     * The pipeline drops the malformed key and scores the missing ids as unresolved, which is the leaderboard convention (denominator 300).
     * `20260902_mini-v2.4.6_gemini-3-5-flash` lists 264 ids. The other 12 files list all 300.
   * Mapping each of the 300 well-formed ids to `org/repo` (strip the trailing `-number`) gives **41 distinct repositories**. Case-folding does not change the count.
2. **Official dataset.** Source: Hugging Face `SWE-bench/SWE-bench_Multilingual`, split `test`, fetched through the datasets-server rows API. It has 300 rows. The set of `instance_id` values equals the 300 well-formed leaderboard ids exactly. The dataset's own `repo` column has **41 distinct values**, and for every row it agrees with the repository parsed from the id. Saved as `hf_multilingual_instances.csv`.
3. **Where 42 comes from.** The SWE-bench Multilingual web page, the SWE-bench FAQ and the SWE-smith paper (arXiv:2504.21798, App.) all describe the benchmark as "300 tasks across 42 repositories". That description does not match the released instance list. Possible explanations are a repository that contributed no retained task after curation, or a counting error in the prose. The 42nd repository cannot be identified from the data.

## Repository sizes (tasks per repository, from the released ids)

17 preactjs/preact · 17 projectlombok/lombok · 16 rubocop/rubocop · 14 caddyserver/caddy · 13 laravel/framework · 12 fluent/fluentd · 12 redis/redis · 11 fmtlib/fmt · 10 php-cs-fixer/php-cs-fixer · 10 phpoffice/phpspreadsheet · 10 briannesbitt/carbon · 9 tokio-rs/tokio · 9 jqlang/jq · 9 apache/lucene · 9 google/gson · 8 prometheus/prometheus · 8 gin-gonic/gin · 8 sharkdp/bat · 7 gohugoio/hugo · 7 fastlane/fastlane · 7 tokio-rs/axum · 7 astral-sh/ruff · 6 axios/axios · 5 nushell/nushell · 5 uutils/coreutils · 5 apache/druid · 5 vuejs/core · 5 micropython/micropython · 5 jekyll/jekyll · 5 hashicorp/terraform · 5 facebook/docusaurus · 5 babel/babel · 4 valkey-io/valkey · 3 mrdoob/three.js · 2 javaparser/javaparser · 2 immutable-js/immutable-js · 2 faker-ruby/faker · 2 burntsushi/ripgrep · 2 jordansissel/fpm · 1 nlohmann/json · 1 reactivex/rxjava  (total 300)

## Suggested manuscript footnote

> SWE-bench Multilingual is described upstream as spanning 42 repositories. The released test split (300 instances, identical to the instance set in the leaderboard files) contains 41 distinct repositories, and we use $n=41$ throughout. One submission's per-instance file contains a malformed key, which we drop, and is missing four instances; following the leaderboard convention, missing instances count as unresolved.

Code: `multilingual_count.py` (in `robustness_code`); data: `hf_multilingual_instances.csv`.
