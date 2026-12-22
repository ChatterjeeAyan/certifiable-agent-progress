# Amendment 1 to the pre-registration (filed before any local-model agent call on a pool task)

2 Dec 2026, about 08:50 local time. Supersedes Sections 3 and 8 of `preregistration.md` (artifact version 1093cae8)
for the experiment reported first. Everything else is unchanged: pool, outcome, families, splits, knob space, default,
priors, certificates, arms and endpoint.

## Why
Hosted-model calls are capped at 2.0M tokens per kernel ([llm] kernel_sdk_token_ceiling). The host adds a ~3.5k-token
system floor to every call, so the cap is reached after ~500 calls. The pre-registered plan needs ~52k calls (~200M+ tokens).
The user agreed to raise the cap, but the running daemon still reports 2.0M, and no restart has happened. At the cap,
1,027 hosted calls were completed and cached: claude-haiku-4-5, seed 0, structured round 0, the first 1,027 of the
2,164 (task, base-trajectory) requests of that model-seed, in pool order. **No outcome of these calls was evaluated or
inspected.** They are kept in the cache. The hosted experiment can resume from the cache once the cap is lifted; it remains
pre-registered as in Sections 3 and 8 of the original file.

## Local experiment (runs now)
* **Agents:** open-weight Qwen2.5-Coder-Instruct models of three sizes, 0.5B, 1.5B and 3B. Official Qwen GGUF
  `q4_0` files from huggingface.co/Qwen/Qwen2.5-Coder-{0.5B,1.5B,3B}-Instruct-GGUF. They run with llama.cpp on CPU
  (`harness/local_engine.py`, continuous batching, 32 sequences, Qwen ChatML template with the default Qwen system prompt).
* **Sampling:** temperature 0.8 for agent calls and 1.0 for proposals, as pre-registered. Sampling goes through the llama.cpp
  sampler chain top-k 100 -> temperature -> categorical, seeded by sha256(request key). top-k 100 is an engineering
  truncation; at T = 0.8 the mass outside the top 100 tokens is negligible.
  max_tokens 1024 (pre-registered 3000 was for hosted models); context 4096 tokens per sequence.
* **Free-text search:** 2 rounds x **2** proposals = 4 free-text scaffolds per model-seed (pre-registered 2 x 3 = 6).
  The proposer is the same local model. The LM prior is unchanged (Qwen2.5-7B-Instruct Q4_0, fixed META_PROMPT context).
* **Seeds:** CPU throughput was measured on pilot pseudo-tasks only: about 885 tok/s for 0.5B and 350 tok/s for 1.5B
  (64-request benchmark), which is about 1 h (0.5B) and 2.3 h (1.5B) per model-seed. The run order is therefore
  0.5B seeds 0, 1, 2, then 1.5B seed 0, then 3B seed 0, then further 1.5B/3B seeds as time permits. The number of seeds
  completed per model will be reported. The primary endpoint is counted over the model-seed runs that were completed.
* **Success criterion:** arm 2 certifies a task-level gain L > 0 in a majority of completed model-seed runs, and in
  more runs than arm 5.
* **Infrastructure changes since the freeze:** the evaluator now runs under the conda `python` interpreter whatever
  driver kernel is used; the results tables are written as JSONL; a local backend was added to `runner.llm_batch`; and
  pipeline outputs carry a per-model filename suffix. None of these changes alters prompts, scoring or analysis.
33d52b5f3adfc79e33d7c9c28a1cd2beefd46878cc94ceeb50b994722c3f364e harness/agent.py
1e7dfe1e04fe42431ab0c9aa30b6f6a48bbc8c4d3ca37d67f71f815a43c88aca harness/analysis.py
71a37b80e2428a7f6a3a79971e1d18c029e526d8a74496556b62de7e894df2c2 harness/certs.py
fcea76cad3e12be293fe32d534581ceb310de548bdfbcaf96065048d29205a65 harness/evaluator.py
bc61af3afce4136a4840ec7f609a060476b9f35565961507ed108cdca01cbe96 harness/lm_prior.py
e6667a42e02b7a61c4b6cc6ff1d8c0c469d5c80b628a5479fc534c518c194d83 harness/local_engine.py
44cac966971caf26d01be62df7d17e3b4a55ba2ea593b4f8b6de78dcae2343e1 harness/pipeline.py
e566664c36c472d157d99f84a0bca049a854af0586b7a893ddcf6ce63e88abc4 harness/prep.py
e2ef414ce64a1659219c46bd1e2d6f89227f489da33d0cda0e272e903b425a5b harness/runner.py
9739055e046d62a937e5b7879012209ef40ebea8a1569a96028de491f3f091d5 gguf/qwen2.5-coder-0.5b-instruct-q4_0.gguf
aa8353e0d0fca3a0041828701e90db7635197400f040676d11d7798665fa316e gguf/qwen2.5-coder-1.5b-instruct-q4_0.gguf
282085f05511706c7b59b32ccabfc452f214771076298c29183e595c576417e0 gguf/qwen2.5-coder-3b-instruct-q4_0.gguf
