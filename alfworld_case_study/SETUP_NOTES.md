# Local agent-certification experiment: environment and setup notes

## What was planned vs. what ran
* **Planned:** MLX on the Apple M5 Max GPU (40-core, 128 GB unified memory).
* **What happened:** `mlx` 0.32.5 and `mlx-lm` 0.32.2 installed, and the 4-bit MLX weights downloaded (Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct, Qwen3-14B). But `import mlx.core` fails inside the agent sandbox with `[metal::load_device] No Metal device available`: the sandbox blocks Metal, so llama.cpp-Metal and torch-MPS fail the same way. Neither an SSH-to-localhost compute target nor a shared host folder became reachable from the session. We ran one pilot from Terminal.app, but its outputs were not visible inside the sandbox, so it is not used.
* **Ran instead (with the user's agreement): CPU-only llama.cpp on the 18 CPU cores** inside the sandbox. The sandbox also forbids binding sockets, so `llama-server` cannot run. Instead we wrote an in-process continuous-batching engine on the low-level llama.cpp C API (`harness/engine_batch.py`).

## Software
* Python 3.11.15 venv `venv_mlx/`, created from the platform's conda `python` base. `conda create` fails in this sandbox (getcwd not permitted).
* `textworld[pddl]==1.6.2rc5`: the cp311 macOS arm64 wheel. Newer textworld sdists try to download Inform7 from emshort.com and fail.
* `alfworld==0.4.2`, with `ALFWORLD_DATA=./alfworld_data` set via `alfworld-download`. Only the json_2.1.1 TextWorld-PDDL games are used.
* `llama-cpp-python==0.3.38`, built from the sdist. The `.gitmodules` file was stripped because the sandbox refuses to write it. Its CMakeLists line 129 was patched to Metal OFF. Build flags: `-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple -DGGML_CPU_KLEIDIAI=ON`, giving KleidiAI SME2 kernels.
* Model: `bartowski/Qwen2.5-7B-Instruct-GGUF`, `Qwen2.5-7B-Instruct-Q4_0.gguf` (4.44 GB). Greedy decoding for the agent. Temperature-1 ancestral sampling (no top-k/top-p) for proposals.
* Network domains used: huggingface.co, us.aws.cdn.hf.co and cas-bridge.xethub.hf.co (weights); github.com (ALFWorld data, llama.cpp release); pypi.

## Throughput (measured)
* `llama-bench` (prebuilt b12887, `-dev none`, 16 threads), Qwen2.5-7B Q4_0: prompt processing pp512 = 294 tok/s; single-stream generation tg64 = 55.8 tok/s. Qwen2.5-3B Q4_0: 614 and 98.1 tok/s.
* In-process batched decode (llama-cpp-python build, 16 threads), 7B: about 101–110 tok/s aggregate for batch 12–36. Decode is compute-bound on the CPU, so larger batches do not help.
* Agent episodes, 12 concurrent: about 23 s per episode in steady state (mean about 1.1k prompt and 0.7k generated tokens per episode).

## Harness
* Task pool: 108 ALFWorld train scenes (= clusters). The two-stage design draws 5 games per scene at random (539 tasks). Because of the compute budget, the main experiment uses the first 3 per scene: **324 tasks**.
* Splits (fixed before any outcome was seen): the scene split assigns 54 scenes to A and 54 to B. The task split assigns 1–2 of the 3 tasks in each scene to A (154 tasks in A, 170 in B). The round-2 proposal feedback uses only A_task ∩ A_scene (77 tasks), so both holdout analyses stay valid.
* Agent: ReAct-style (optional `Think:` line, then `Action:`), at most 40 commands. A fixed, scaffold-independent parser maps `put X in Y` to `move X to Y`. The KV cache is reused per episode.
* Demonstrations: 12 expert-planner trajectories, 2 per task type, drawn from valid_unseen scenes (disjoint from the pool).
