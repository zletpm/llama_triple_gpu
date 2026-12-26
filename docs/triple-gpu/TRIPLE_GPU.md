# Two or three graphics cards working at the same time (llama.cpp, CUDA, Windows)

Branch `triple-gpu`, on top of llama.cpp build b13517 (commit 075e6c75d). 中文版: [TRIPLE_GPU.zh.md](TRIPLE_GPU.zh.md)

## Do I have this problem?

llama.cpp can already spread one model over several cards (layer split). On the PC measured here the cards then mostly worked one after the other. Signs:

- While llama.cpp is reading a lot of prompt text, each card stays well below 100% busy.
- Adding a card makes it slower.

To watch the cards, run this while a job is going:

    nvidia-smi --query-gpu=index,utilization.gpu,power.draw --format=csv -l 1

Low utilisation can have other causes too, for example part of the model running on the CPU. We measured many requests at once; one single long prompt was not measured.

## What you get

| Setup | Passages per minute | New prompt tokens per second |
|---|---|---|
| Official b13517, 5070 Ti + 5080, pipeline parallelism off | 1,418 /min | 5,657 tok/s |
| Official b13517, 5070 Ti + 5080, pipeline parallelism on | 1,391 /min | 5,558 tok/s |
| Official b13517, three cards, pipeline on | 1,132 /min | 4,523 tok/s |
| Official b13517, three cards, pipeline off | 1,142 /min | 4,561 tok/s |
| This fork, two cards, engine change | 1,426–1,468 /min | not recorded here |
| This fork, two cards, engine + server change | 1,510 /min | 5,834 tok/s |
| This fork, three cards, engine change only | 1,901 /min | 7,593 tok/s |
| This fork, three cards, engine + server change (`LLAMA_SERVER_LANES=4`) | 2,297–2,307 /min | about 8,900 tok/s |

- With the official build, a third card made it slower.
- With all changes: 2.0 times the official build on the same three cards, and 1.6 times the best official setting (two cards).
- On two cards only, this fork is about as fast as the official build.
- `LLAMA_SERVER_LANES=8` gave the same speed as 4.

- 20,000 passages in a row on three cards with the server change (the same 1,000 passages 20 times, so 220 new tokens per passage): 489 s, no error, no answer missing; each of the 20 rounds agreed with the reference run in 962–977 of 1,000. Card temperatures stayed at 70 °C (external cards) and 87 °C (laptop 5090).

### Are the answers the same?

- 966–975 of 1,000 answers were equal to a reference run of the official build. Two runs of the official build agree in 968–970 of 1,000, so this is within rerun noise.
- With the server change: 969–970 of 1,000. The probabilities differ from the old path as much as two runs of the same engine differ (median difference 0.001).
- During a judging run with the server change, two normal chat requests were answered correctly. That run reached 2,056 /min.

### Long run

10,000 passages in a row (engine change, three cards): 248 s, no error. This run repeated the same 1,000 passages 10 times, so more of each prompt was already cached (177 new tokens per passage instead of 240). That is why its rate (2,424 /min) is higher. Do not compare it with the table.

## How it was measured

All on one PC, 2026-12-26, same task and same client.

- Laptop with an RTX 5090 Laptop GPU (24 GB, 175 W), plus an RTX 5070 Ti (16 GB) and an RTX 5080 (16 GB) as external cards on Thunderbolt 5 docks.
- Windows 11, CUDA 13.3.1.
- Model Muse Glimmer 1.5 30B (NVFP4 GGUF), KV q8_0, context 262,144 tokens shared (`--kv-unified`), 64 slots, `-ub 512 -b 16384`, `-ctxcp 0 --swa-full`, no drafter, no vision. Split `-ts 15,17,21` on three cards, `-ts 25,28` on two.
- Task: 1,000 judging prompts of about 500 tokens each. About 240 tokens per prompt are new, because prompts of one question share their start. One output token each, `n_probs` 20, temperature 0.
- Files used: for the engine-only rows, `ggml-base.dll` and `ggml-cuda.dll` built from the branch, the rest from the official b13517 build. For the server row, `llama-server.exe` and its libraries (`llama-server-impl.dll`, `llama.dll`, `llama-common.dll`, `mtmd.dll`, `ggml*.dll`) built from the branch, without web UI.

## How to try it

1. Get the branch: `git clone -b triple-gpu https://github.com/zletpm/llama_triple_gpu`.
2. Build it. The build we used is in `tools/build-server.cmd` (Windows, Ninja, Visual Studio, CUDA). It builds for RTX 50 cards only (`CMAKE_CUDA_ARCHITECTURES=120a-real`) and without web UI. Fill in the `<...>` placeholders, then run `build-server.cmd configure`. Other card generations and other ways of building were not tested.
3. Set the three variables (PowerShell):

       $env:GGML_CUDA_STAGED_COPY = '1'
       $env:GGML_CUDA_FEEDER = '1'
       $env:LLAMA_GRAPH_REUSE_DISABLE = '1'

4. Start `llama-server` with layer split, all layers on the GPUs, and no `-ot` rule:

       llama-server -m <MODEL.gguf> -ngl 99 -sm layer -ts <one number per card> -np 64 --kv-unified -c 262144 -ub 512 -b 16384

5. Check the log for `pipeline parallelism enabled`. Without this line the cards do not run as a pipeline.
6. Optional, only for batch jobs that need one token per request (judging, classification): `$env:LLAMA_SERVER_LANES = '4'` before starting the server.

`tools/run-example.ps1` does steps 3 and 4 with the measured settings.

## The switches

| Environment variable | What it does |
|---|---|
| `GGML_CUDA_STAGED_COPY=1` | Copies from card to card go through pinned host memory. |
| `GGML_CUDA_FEEDER=1` | One feeding thread for each card after the first. Graph inputs (up to 24 MB each) are written through a queue, on every CUDA card. CUDA graphs are not used on cards that have a feeding thread. The threads are only created when `GGML_CUDA_STAGED_COPY=1` is also set. |
| `LLAMA_GRAPH_REUSE_DISABLE=1` | A switch that llama.cpp already has. |
| `LLAMA_SERVER_LANES=<n>` | Server change, n = 2 to 8, off by default. See below. |
| `GGML_CUDA_TIMELINE=<file>` | Records when each card computes and when the host waits. |
| `GGML_CUDA_STAGED_TRACE=1` | Prints host times of the staged-copy steps every 32 copies (debugging). |
| `GGML_SCHED_INPUTS_FIRST=0` | Goes back to the old order of input copies. |

## The server change

Before: between two batches the cards stood idle and about 100–150 ms were lost.

With `LLAMA_SERVER_LANES`, up to n steps (of `-ub` tokens each) are in flight at once. Each step is answered as soon as it is done, and its slots take the next requests.

It is used only when **every** running request is a one-token request (`n_predict` 1) at temperature 0, with no streaming, no grammar, no penalties and no speculative decoding (logit bias, LoRA and embeddings also rule it out). Any other request switches back to the normal path.

In the source: `tools/server` and `src/llama-context`. It adds `llama_output_lane_begin`, `_end` and `_logits` to `llama.h` (a separate logits buffer per step).

## Why it was slow

Recorded with the timeline recorder.

- Official build, two cards: each card was computing about 64–68% of the time, both at once 48%, neither 16%.
- This fork, three cards, before the server change: the cards were computing 82%, 74% and 69% of the time.

What held the cards back:

1. One host thread feeds all cards. On Windows, anything queued for a card behind "wait for the previous card" (`cudaStreamWaitEvent` across devices) held that thread.
2. A synchronous write of a small graph input (2 KB) to a busy card waited until the running step had finished: about 63 ms of a 70 ms step.
3. With graph reuse on, the scheduler waited for the input-copy event of an earlier step (three cards: 1,565 → 1,782 /min with reuse off, measured before the split was balanced).

The engine change is in `ggml/src/ggml-cuda/ggml-cuda.cu` and `ggml/src/ggml-backend.cpp`.

## What changes even without the switches

This branch is not identical to b13517 when all switches are off:

- `GGML_SCHED_MAX_COPIES` is fixed at 8 (was 4). This is in the common scheduler, so it applies to all backends when pipeline parallelism is on, and a compile-time value you set is overridden. More copies need more memory; how much was not measured.
- Graph inputs set by the user are now copied before the other inputs of a split. This is on by default, for all backends. `GGML_SCHED_INPUTS_FIRST=0` turns it off.
- The CUDA backend does a little extra host work (timing calls and text formatting on tensor writes and event waits), even when no timeline is recorded. Its cost was not measured.
- The server change is off unless `LLAMA_SERVER_LANES` is set. The three new functions in `llama.h` exist either way.

The effect of each of these alone was not measured.

## Memory used by the switches

With `GGML_CUDA_FEEDER=1`: up to 256 MB of pinned host memory per card for graph inputs. With `GGML_CUDA_STAGED_COPY=1`: 16 pinned buffers per pair of cards that copy to each other. With `LLAMA_SERVER_LANES`: one output buffer per lane (size not measured).

## Tools

In `tools/`. Fill in the `<...>` placeholders first.

- `build-server.cmd`: builds `llama-server` on Windows. `build-cuda.cmd`: builds only the engine DLLs.
- `run-example.ps1`: starts and stops the server. It starts the official build with pipeline parallelism off (an `-ot` rule) unless `-Par` is given.
- `judge.py`: the client used for the judging task. It is written for the Muse chat template.
- `timeline.py`, `hosttrace.py`, `eventwait.py`: read the file written by `GGML_CUDA_TIMELINE`.
- `trace.sh`, `bench.sh`: run one test.

## Not tested

- Linux.
- AMD (HIP) and MUSA, including whether the changed file still builds there.
- More than 3 GPUs.
- Chat speed and long conversations.

## Reading and writing speed of single requests

Measured 2026-12-26 on the same PC and model, 64 slots, no draft model. "Read": one prompt of about 30,900 tokens alone. "Write": 300 tokens, one request alone, and 8 requests at once (total).

| Setup | Read | Write, one request | Write, 8 at once |
|---|---|---|---|
| Official b13517, 2 cards | 4,842 tok/s | 42 tok/s | 270 tok/s |
| Official b13517, 3 cards | 3,943 tok/s | 35 tok/s | 228 tok/s |
| This fork, 3 cards, all switches on | 6,658 tok/s | 24 tok/s | 155 tok/s |

Writing is about 30% slower than the official build on the same three cards. The likely causes, not measured one by one: `LLAMA_GRAPH_REUSE_DISABLE=1` builds the graph again for every token, and CUDA graphs are off on the cards with a feeding thread. Use the switches for work that reads much and writes little.
- One single long prompt.
- Other models, vision, speculative decoding.
- `test-backend-ops`, `llama-bench`, `llama-perplexity`.
- Other PCs: everything above was measured on one PC.

## Licence

MIT, the same as llama.cpp. The upstream copyright stays.

## Credits

Lei Zeng (GitHub zletpm) — project lead. He noticed that each card was busy only about 65% of the time, argued from the cards' compute (5080 + 5070 Ti is about a desktop 5090) that this was a software loss, decided to change the engine source, insisted on retrying three cards after the first three-card test was slower, pushed for the server change after it had been judged not worth it, set the acceptance tests, and built and runs the hardware.
雷的工作电脑维护CC — an AI assistant (Claude Code, Anthropic) working on Lei's PC: tracing, code and measurements, directed by Lei.
All code in this branch was written by AI under Lei's direction and has not been reviewed by the llama.cpp maintainers.
