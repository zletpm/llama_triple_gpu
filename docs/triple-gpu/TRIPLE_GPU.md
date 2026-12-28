# Two or three graphics cards working at the same time (llama.cpp, CUDA, Windows)

Branch `triple-gpu`, on top of llama.cpp build b13517 (commit 075e6c75d). 中文版: [TRIPLE_GPU.zh.md](TRIPLE_GPU.zh.md)

One `llama-server` that:

1. reads prompts with all cards at the same time,
2. writes text as fast as the official build on the same cards,
3. can keep a draft model for chat on a few slots while the other slots run one-token batch jobs on the pipeline, both at the same time.

## Do I have this problem?

llama.cpp can already spread one model over several cards (layer split). On the PC measured here the cards then mostly worked one after the other. Signs:

- While llama.cpp is reading a lot of prompt text, each card stays well below 100% busy.
- Adding a card makes it slower.

To watch the cards, run this while a job is going:

    nvidia-smi --query-gpu=index,utilization.gpu,power.draw --format=csv -l 1

Low utilisation can have other causes too, for example part of the model running on the CPU.

## The test PC

One PC, all numbers from 2026-12-26.

- Windows 11, CUDA 13.3, llama.cpp b13517.
- Laptop with an RTX 5090 Laptop GPU (24 GB, 175 W), plus an RTX 5070 Ti (16 GB) and an RTX 5080 (16 GB) as external cards on Thunderbolt 5 docks.
- Model Muse Glimmer 1.5 30B, NVFP4 GGUF, KV cache q8_0.

## Batch jobs

1,000 judging requests of about 500 tokens, one output token each, 64 slots, 262,144 tokens of context shared.

| Setup | Requests per minute | New prompt tokens per second |
|---|---|---|
| Official, 2 cards | 1,418 | 5,657 |
| Official, 3 cards | 1,132–1,142 | 4,523–4,561 |
| Fork, 3 cards, engine change only | 1,901 | 7,593 |
| Fork, 3 cards, engine + server change | 2,297–2,321 | about 8,900 |
| Fork, 2 cards, engine + server change | 1,510 | 5,834 |

- With the official build a third card makes it slower.
- The fork on three cards: about 2.0 times the official build on the same cards, about 1.6 times the best official setting (two cards).
- Two cards gain little (about 7%).
- 20,000 requests in a row: 489 s, no error.

## One long prompt

A single prompt of about 30,900 tokens.

| Setup | Tokens per second |
|---|---|
| Official, 2 cards | 4,842 |
| Official, 3 cards | 3,943 |
| Fork, 3 cards | 7,382 |

## Writing text, no draft model

| Setup | One request | 8 at once, total |
|---|---|---|
| Official, 2 cards | 42 tok/s | 270 tok/s |
| Official, 3 cards | 35 tok/s | 228 tok/s |
| Fork, 3 cards | 36 tok/s | 231 tok/s |

Fork, more writers (total, prompt reading included): 16 → 318 tok/s, 32 → 477 tok/s, 62 → 514 tok/s. With short prompts (about 60 tokens) and 300 written tokens each, 62 writers reach 592–610 tok/s in total, about 100 ms per step; the simplest sampling gives the same, so the cards limit it: a writing step has to pass through all three cards in turn.

Writing is equal to the official build on the same cards, not faster. Two cards write faster than three. An earlier version of this fork wrote slower (24 tok/s for one request); this was fixed by reusing the graph for small steps and sending small steps the usual way.

## With a draft model (DFlash)

The draft model of this model, on the 5090, 4 draft tokens. The official build with the draft model was not measured.

| Case | Speed |
|---|---|
| One writer | 85–103 tok/s (acceptance 57–81%) |
| 4 chat clients, 2 draft slots (two write at a time, the others wait) | 76 tok/s each |
| Reading a 30,900-token prompt | 5,100–5,900 tok/s |

Reading is slower than without the draft model, because the draft model has to read too.

With `LLAMA_DRAFT_SLOTS=<n>`, at most n writing requests run at the same time (2 in the table above); further ones wait.

### Long prompts: the draft model reads only the end

With `LLAMA_SERVER_DRAFT_TAIL=4096`, only the last 4,096 tokens of a long prompt are fed to the draft model. It has a 2,048-token sliding window anyway.

| Prompt, draft model loaded | Reading speed |
|---|---|
| about 31,000 tokens | about 6,300 tok/s (without the draft model: 7,400) |
| about 104,000 tokens | about 5,200 tok/s |
| about 186,000 tokens | about 4,200 tok/s |

### Several chats writing at once

With `LLAMA_DFLASH_MERGE_INJECT=1`, the draft model is fed for all writing chats in one decode, not one decode each. Total writing speed:

| Chats writing at once | Prose, before → after | Code, before → after |
|---|---|---|
| 1 | about 44 → 55 tok/s | about 50 → 72 tok/s |
| 2 | about 69 → 87 tok/s | about 133 → 156 tok/s |
| 3 | about 79 → 109 tok/s | about 154 → 187 tok/s |

The machine was also quieter during the "after" runs, so not all of the difference comes from this switch (one chat alone has nothing to merge).

### Draft tokens per step

We measured 2, 4, 6 and 8. 4 and 6 were best: 6 for code, about equal for prose. We run `--spec-draft-n-max 5`, in between; 5 itself has no clean measurement yet.

### One chat reads while another writes

A long prompt that is still far from its end is read in queued steps, so the writing chat is not blocked. This needs `LLAMA_SERVER_LANES` and `LLAMA_SERVER_LANES_MIXED=1`; on a draft slot it also needs `LLAMA_SERVER_DRAFT_TAIL`. `LLAMA_SERVER_READER_CHUNK` sets the size of a step (default: one `-ub`). Two chats at once, one reading and one writing:

| Step size | Reading | Writing |
|---|---|---|
| 512 tokens | about 2,800 tok/s | 8–15 tok/s |
| 256 tokens | about 2,500 tok/s | 5–16 tok/s |
| 128 tokens | 1,500–1,600 tok/s | 18–48 tok/s |

We run 128.

## Chat and batch job together

Measured with an earlier setup (before the switches `LLAMA_SERVER_DRAFT_TAIL`, `LLAMA_SERVER_READER_CHUNK` and `LLAMA_DFLASH_MERGE_INJECT`): 450,000 tokens of context shared, `-ts 16,19,18`, 2 draft slots + 62 batch slots, 4 input copies. Card memory used: 16.3 / 14.5 / 14.7 GB.

| Case | Chat | Batch requests per minute |
|---|---|---|
| Batch job alone | – | 2,100–2,180 |
| Chat alone | 75 tok/s | – |
| Both, default | 31–32 tok/s each (4 chat clients, two at a time) | about 1,000 |
| Both, `LLAMA_SERVER_LANES_PER_ROUND=2` | 20 tok/s | 1,306 |
| Both, `LLAMA_SERVER_LANES_PER_ROUND=3` | 17 tok/s | 1,586 |

Before this work, a chat next to a batch job got about 1 tok/s.

## What we run now

- Context: 490,000 tokens, shared by all slots.
- 64 slots: 3 chat slots with the draft model, 61 batch slots.
- Layer split `-ts 16,19,18` on RTX 5090 Laptop / RTX 5070 Ti / RTX 5080.
- KV cache q8_0. Image head loaded. 5 draft tokens per step.
- RAM prompt cache 40 GB, used by the chat slots only.
- Card memory used: about 20.6 / 15.4 / 15.6 GB.

| Case | Speed |
|---|---|
| Batch judging, full setup | about 2,100 passages per minute (about 8,100 tok/s read) |
| Batch judging, no draft model and no chat slots | about 2,300 passages per minute (about 8,900 tok/s read) |
| Claude Code as a real client, one at a time: reading 30,600 tokens | about 5,300 tok/s |
| Claude Code as a real client, one at a time: writing | about 95 tok/s |

## Fixed problems

- With a windowed draft memory (`LLAMA_DRAFT_SWA_FULL=0`), two busy draft slots that started with the same text crashed the server. Draft slots no longer share a prompt start.
- If the first request after a restart was a long prompt, draft acceptance stayed near 18%. The graph memory is now always reserved with the layer inputs for the draft model selected.
- Reading long prompts in queued steps could give HTTP 500 "inconsistent sequence positions" from the draft model. A gap in positions now restarts the draft memory.

## Are the answers the same?

In every setting, 962–977 of 1,000 batch answers were equal to a reference run. Reruns of the official build agree in 967–970 of 1,000. So the differences are within rerun noise.

## How to try it

1. Get the branch: `git clone -b triple-gpu https://github.com/zletpm/llama-muse`.
2. Build it: see [AI_SETUP.md](AI_SETUP.md), step 3 (the normal llama.cpp CUDA build).
3. Start the server with layer split, all layers on the cards, and no `-ot` rule, with one of the two sets below.
4. Check the log: it must say `pipeline parallelism enabled` and must **not** say `retrying without pipeline parallelism`.

### Set 1: batch jobs only

    $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
    $env:GGML_CUDA_STAGED_COPY = '1'
    $env:GGML_CUDA_FEEDER = '1'
    $env:GGML_SCHED_INPUTS_FIRST = '1'
    $env:LLAMA_GRAPH_REUSE_MAX_TOKENS = '64'
    $env:LLAMA_SERVER_LANES = '4'
    llama-server -m <MODEL.gguf> -ngl 99 -sm layer -ts <one number per card> -np 64 --kv-unified -c 262144 -ub 512 -b 16384

The batch numbers above were measured with `-ts 15,17,21` (three cards), `-ts 25,28` (two cards), `-ctk q8_0 -ctv q8_0 -ctxcp 0 --swa-full`.

### Set 2: chat with a draft model + batch jobs (what we run)

    # the batch set above, plus:
    $env:LLAMA_SERVER_LANES_MIXED = '1'
    $env:LLAMA_SERVER_MIX_BATCH = '1024'
    $env:LLAMA_DRAFT_SLOTS = '3'
    $env:LLAMA_DRAFT_SWA_FULL = '0'
    $env:LLAMA_DFLASH_SWA_BOUND = '1'
    $env:LLAMA_SERVER_DRAFT_TAIL = '4096'
    $env:LLAMA_SERVER_READER_CHUNK = '128'
    $env:LLAMA_DFLASH_MERGE_INJECT = '1'
    # optional, for clients such as Claude Code (see the switch table):
    $env:LLAMA_SERVER_MODEL_ALIASES = 'claude-opus-5-5,claude-sonnet-5-5,claude-haiku-5-5,claude-fable-5-2'
    llama-server -m <MODEL.gguf> -md <DRAFT.gguf> --spec-type draft-dflash2 -ngld 99 -devd CUDA0 --spec-draft-n-max 5 `
        -ngl 99 -sm layer -dev CUDA0,CUDA1,CUDA2 -ts 16,19,18 --fit off -fa on -ctk q8_0 -ctv q8_0 `
        -c 490000 -np 64 --kv-unified -ub 512 -b 16384 --cache-ram 40000 -ctxcp 0 --swa-full

For images, add `--mmproj <MMPROJ.gguf>`.

The numbers 64, 490000, 3 and `16,19,18` fit the authors' cards. They are not defaults; llama.cpp's own defaults apply to everything you do not set.

### What batch clients must send

One-token requests: `n_predict` 1, `temperature` 0, no streaming, no grammar, no penalties. With draft slots, name a slot outside them (`id_slot` 3 or higher here; `judge.py --first-slot 3`). Requests without `id_slot` are sorted by the server: one-token requests to the other slots, everything else to the draft slots. Requests on the other slots never use the RAM prompt cache.

## The switches

| Environment variable | What it does | If not set |
|---|---|---|
| `GGML_CUDA_STAGED_COPY=1` | Copies from card to card go through pinned host memory. | off |
| `GGML_CUDA_FEEDER=1` | A feeding thread for each card after the first; graph inputs are written through a queue. Threads are only created with `GGML_CUDA_STAGED_COPY=1`. | off |
| `GGML_CUDA_FEEDER_MIN_BYTES=<n>` | Steps whose input from the previous card is smaller than this take the usual path (this keeps writing fast). 0 = never. | 1 MiB |
| `LLAMA_GRAPH_REUSE_MAX_TOKENS=64` | Reuse the previous graph only for steps up to 64 tokens. Use this instead of `LLAMA_GRAPH_REUSE_DISABLE=1`. | always reuse |
| `LLAMA_SERVER_LANES=<n>` | 2 to 8: one-token requests run as a pipeline. | off |
| `LLAMA_SERVER_LANES_MIXED=1` | Batch requests stay on the pipeline while other requests run. Needs `LLAMA_SERVER_LANES`. | off |
| `LLAMA_SERVER_LANES_PER_ROUND=<n>` | Batch steps per round of the other requests (1–8). More = faster batch, slower chat. | 1 |
| `LLAMA_SERVER_MIX_BATCH=<n>` | While a request writes, read at most n prompt tokens of other requests per round. | off |
| `LLAMA_SERVER_LANES_PAUSE=<0,1,2>` | With a draft model: whether the data for it is left out of batch steps (testing). | 1 |
| `LLAMA_DRAFT_SLOTS=<n>` | Only the first n slots use the draft model (chat slots). Requests that name no slot are routed: one-token requests to the other slots, all others to these. Only these slots use the RAM prompt cache. | all slots |
| `LLAMA_DRAFT_SWA_FULL=0` | The draft model keeps only its attention window. | follows `--swa-full` |
| `LLAMA_DFLASH_SWA_BOUND=1` | Rows the draft model's window cannot reach are not fed to it. | off |
| `LLAMA_SERVER_DRAFT_TAIL=<n>` | For a long prompt, only the last n prompt tokens are fed to the draft model. | the whole prompt |
| `LLAMA_SERVER_READER_CHUNK=<n>` | Tokens of a long prompt per queued step while other requests write (16 up to `-ub`). Smaller = writers wait less, the prompt is read more slowly. | one `-ub` |
| `LLAMA_DFLASH_MERGE_INJECT=1` | Several chats writing at once: the draft model is fed for all of them in one decode. | one decode each |
| `LLAMA_SERVER_MODEL_ALIASES=name,name,...` | A request that asks for one of these model names gets that name back in the answer. A client such as Claude Code works out its context window from the name it asked for. | the loaded model's name |
| `GGML_SCHED_COPIES=<n>` | Input copies for pipeline parallelism (2–8). | 4, as b13517 |
| `GGML_SCHED_INPUTS_FIRST=1` | Graph inputs set by the user are copied before the other inputs of a step. Set it together with the two CUDA switches. | off |
| `GGML_CUDA_TIMELINE=<file>` | Records when each card computes and when the host waits. | off |
| `GGML_CUDA_STAGED_TRACE=1` | Prints host times of the copy steps (debugging). | off |

## Tuning: what we learned

- **Draft model memory** depended on the target model's `--swa-full`: 7.8 GB fell to 2.5 GB with `LLAMA_DRAFT_SWA_FULL=0` and `LLAMA_DRAFT_SLOTS=2`.
- **Input copies grow with context.** 8 copies (`GGML_SCHED_COPIES=8`) did not fit a 400,000-token context; the server then carries on without pipeline parallelism and only logs `retrying without pipeline parallelism`. 4 copies fit 450,000.
- **Draft tokens per step:** 4 and 6 were best (6 for code, about equal for prose); 5, which we run, has no clean measurement yet.
- **Leave some memory free on each card.** In one run with 0.6–1.3 GB free on the external cards, chat fell from 76 to 46 tok/s; the cause was not traced. In the current setup they have about 0.9 and 0.75 GB free and writing was not slower, measured with the context almost empty.
- **KV cache q4_0** gave no speed, saved about 1.6 GB per card, and answers looked slightly worse in one run (953 against 967 of 1,000).

## How it works, and why it was slow

Recorded with the timeline recorder.

- Official build, two cards: each card was computing about 64–68% of the time, both at once 48%, neither 16%.
- With the engine change, three cards: 82%, 74% and 69% (before the server change).

What held the cards back:

1. One host thread feeds all cards. On Windows, anything queued for a card behind "wait for the previous card" held that thread.
2. A synchronous write of a small graph input (2 KB) to a busy card waited until the running step had finished: about 63 ms of a 70 ms step.
3. A reused graph keeps its input copy, so the next large step waited for the previous one.
4. In the server, the cards stood idle between two batches (about 100–150 ms each time).

The fixes: copies between cards through host memory, one feeding thread per later card, graph reuse only for small steps, and a server that keeps several steps in flight and answers each as soon as it is done.

The code is in `ggml/`, `src/`, `common/speculative.cpp` and `tools/server/`.

## What changes even without the switches

This branch is not identical to b13517 when nothing is set:

- The CUDA backend does a little extra host work even when no timeline is recorded (cost not measured).
- `llama.h` has new functions. The server changes do nothing unless their variables are set.

The effect of each of these alone was not measured.

## Memory used by the switches

With `GGML_CUDA_FEEDER=1`: up to 256 MB of pinned host memory per card. With `GGML_CUDA_STAGED_COPY=1`: 16 pinned buffers per pair of cards that copy to each other. With `LLAMA_SERVER_LANES`: one output buffer per step in flight.

## Limits

- One PC, one model (Muse Glimmer 1.5 30B, NVFP4 GGUF, KV cache q8_0).
- Windows + CUDA only. Linux and AMD (HIP) were not tested, including whether they still build. More than 3 cards was not tested.
- Two cards gain little (about 7%).
- The gains are for reading prompts. Writing is equal, not faster.
- With one chat reading and one writing, reading drops to about 1,500–1,600 tok/s with 128-token steps, about a third of its speed alone or less. This is by design: the writing chat goes on.
- Speed with the context almost full and less than 1 GB free on the external cards was not measured.
- All numbers are from one machine and one model.
- 64 slots, 490,000 context and the 3 + 61 split are the authors' start script, not defaults. The example in AI_SETUP.md uses 16 slots and 32K.
- In mixed use, a batch step that finds no room in the KV cache **aborts all requests**. Not seen at 450,000; not fixed.
- Crashes were found and fixed on the day the code was built (one example: slots without the draft model writing text, with paused layer inputs and the draft model's device buffer; see also "Fixed problems"). A systematic test of all combinations of settings is still to do.
- `--swa-full` and `-ctxcp 0` are for batch jobs; chat use may want checkpoints.
- All code was written by AI and has not been reviewed by the llama.cpp maintainers.
- Also not tested: other models, vision (the image head is loaded in our setup, image requests were not measured), `test-backend-ops`, `llama-bench`, `llama-perplexity`, long chats.

## Tools

In `tools/`. Fill in the `<...>` placeholders first.

- `ab_test.py`: quick speed check with made-up requests.
- `genspeed.py`: reading and writing speed. `mixtest.py`: chat requests while a batch job runs.
- `longread.py`: reading speed of one long prompt on a chat slot. `rwtest.py`, `rw1.py`: one chat writes while another reads.
- `apitest.py`: checks of the Anthropic and OpenAI formats, tools, streaming and cancel. `cachetest.py`: how long a chat takes to come back.
- `judge.py`: the client used for the batch job (written for the Muse chat template).
- `run-example.ps1`: the authors' start script; `-Draft` adds the draft model.
- `bench.sh`, `trace.sh`: run one test. `timeline.py`, `hosttrace.py`, `eventwait.py`: read the file written by `GGML_CUDA_TIMELINE`.
- `build-server.cmd`, `build-cuda.cmd`, `nvml-shim.h`: the authors' own build for RTX 50 cards.

## Licence

MIT, the same as llama.cpp. The upstream copyright stays.

## Credits

zletpm. He noticed that each card was busy only about 65% of the time, argued from the cards' compute (5080 + 5070 Ti is about a desktop 5090) that this was a software loss, decided to change the engine source, insisted on retrying three cards after the first three-card test was slower, pushed for the server change after it had been judged not worth it, set the acceptance tests, and built and runs the hardware.
zletpm's Claude assistant — an AI assistant working on zletpm's PC: Claude Code (Anthropic), running the models Claude Opus 5.6 (the first part of the work) and Claude Fable 5.2 (the rest). Tracing, code and measurements, directed by zletpm. A second Claude Code agent on Claude Sonnet wrote the first drafts of these documents.
All code in this branch was written by AI under zletpm's direction and has not been reviewed by the llama.cpp maintainers.

## Switches added on 2026-12-28

All off by default.

| Switch | What it does |
|---|---|
| `LLAMA_MTMD_WINDOW_ATTN=1` | Muse image head: the window layers attend per window instead of full attention under a mask. About 2× faster per image, also on one card. |
| no `--swa-full`, with `LLAMA_SERVER_SHARE_SWA=1`, `LLAMA_KV_SWA_EXTRA=65536`, `LLAMA_SERVER_REUSE_WHOLE_SWA=1` | Sliding-window layers keep only the window. About 12 GB less VRAM at 1,000,000 tokens of context here. Rolling back far needs context checkpoints (`-ctxcp`). |
| `LLAMA_KV_ROWS_RESERVE=<rows>` | The reserved compute buffer counts at most this many rows per sequence (about 0.8 GB less per card here at 700000). |
| `LLAMA_SERVER_CKPT_SHORT_TAIL=64`, `LLAMA_SERVER_CKPT_SKIP_ONE_TOKEN=1` | Fewer checkpoints for short prompt tails and for one-token requests. |
| `LLAMA_SERVER_IMAGE_CACHE_MB`, `LLAMA_SERVER_IMAGE_ASYNC=1`, `LLAMA_SERVER_IMAGE_PART=<rows>` | Image head results cached in RAM, image head off the main thread, image rows in parts so that writing goes on. |
| `LLAMA_SERVER_LANES_PRIORITY=1`, `GGML_CUDA_KEEP_BUSY=<device>` | Writing steps go first beside other load; a tiny kernel keeps a laptop card from clocking down. |
| `GGML_CUDA_TIMELINE=<file>`, `GGML_CUDA_OP_PROFILE=1`, `LLAMA_SERVER_PHASE_TRACE=<file>` | Diagnostics: when each card computes. |
