# llama.cpp triple-GPU fork / 三显卡分支

**Three NVIDIA cards reading prompts at the same time: batch jobs run about 2× faster than with official llama.cpp on the same cards, and text is written as fast as before (Windows, CUDA).** Based on [llama.cpp](https://github.com/ggml-org/llama.cpp) b13517.
**三张 NVIDIA 显卡同时读提示：批量任务约为官方 llama.cpp 在同样显卡上的 2 倍速，写字速度和原来一样（Windows，CUDA）。** 基于 [llama.cpp](https://github.com/ggml-org/llama.cpp) b13517。

## One-click setup: copy this to your AI assistant / 一键部署：复制到你的 AI 助手

```text
Set up the triple-GPU llama.cpp fork on this PC. Read and follow, step by step:
https://github.com/zletpm/llama_triple_gpu/blob/triple-gpu/docs/triple-gpu/AI_SETUP.md
Ask me before installing or downloading anything. Measure the speed before and after, and tell me both numbers.
```

```text
请在这台电脑上部署三显卡版 llama.cpp。阅读并逐步执行这份说明（后半部分是中文）：
https://github.com/zletpm/llama_triple_gpu/blob/triple-gpu/docs/triple-gpu/AI_SETUP.md
安装或下载任何东西之前先问我。测出部署前后的速度，把两个数字都告诉我。
```

## English

**Do you have this problem?** You have 2 or 3 NVIDIA cards, but each card stays well below 100% busy while llama.cpp reads prompts, or adding a card makes it slower. On Windows the cards mostly take turns.

**What you get.** One `llama-server` that reads prompts with all cards at once, writes text as fast as the official build, and can chat with a draft model while a batch job runs next to it.

Measured on one Windows 11 PC (RTX 5090 Laptop + RTX 5070 Ti + RTX 5080) with the model Muse Glimmer 1.5 30B, NVFP4 GGUF, KV cache q8_0. Batch job with 64 short one-token requests at once:

| Setup | Requests per minute |
|---|---|
| Official llama.cpp, 2 cards (its best setting here) | about 1,400 |
| Official llama.cpp, 3 cards (the third card makes it slower) | about 1,100 |
| **This fork, 3 cards** | **about 2,300** |
| This fork, 2 cards (a small gain) | about 1,500 |

- **Reading in the batch job:** about 8,000–8,900 new prompt tokens per second in total (official: about 4,500 on three cards, 5,650 on two).
- **One long prompt:** about 7,400 tokens per second (official: about 3,900 on three cards, 4,800 on two).
- **Writing, one request:** about 36 tokens per second (official: 35 on three cards, 42 on two). Equal, not faster.
- **Writing, many requests at once:** about 600 tokens per second in total with 62 writers (8 writers: about 230, 16: about 320, 32: about 480).
- **Chat plus batch job:** chat alone about 75 tokens per second with the draft model; with a batch job running, about 30 per chat (two at a time) and about 1,000 batch requests per minute. Before this was built, such a chat got about 1 token per second.
- **Three chats writing at once:** about 110 tokens per second in total for prose, about 190 for code (draft model, no batch job).
- **Long prompt with the draft model loaded:** about 6,300 tokens per second at 31,000 tokens, about 4,200 at 186,000.
- Answers stayed within normal run-to-run noise. 20,000 requests in a row ran without an error.

**Try it** (build this branch first). For batch jobs, set these, then start `llama-server` with `-sm layer -ngl 99` and no `-ot` rule:

    GGML_CUDA_STAGED_COPY=1            # copy between cards through main memory
    GGML_CUDA_FEEDER=1                 # one helper thread for each card after the first
    GGML_SCHED_INPUTS_FIRST=1
    LLAMA_GRAPH_REUSE_MAX_TOKENS=64    # reuse graphs for writing only
    LLAMA_SERVER_LANES=4               # for requests that need one token each

The log must say `pipeline parallelism enabled`, and must **not** say `retrying without pipeline parallelism`. The settings for chat with a draft model are on the details page.

**Limits.**
- Tested on one PC and one model (Muse Glimmer 1.5 30B, NVFP4 GGUF, KV cache q8_0). Windows + CUDA only; Linux and AMD were not tested.
- The gain is in reading prompts. Writing is equal, not faster. Two cards gain little (about 7%).
- While one chat reads a long prompt and another writes, reading drops to about a third of its speed or less, so that writing can go on.
- 64 slots, 490,000 tokens of context and 3 chat + 61 batch slots are the authors' start script, not defaults.
- Chat and batch together: if a batch step finds no room in the context memory, **all requests are aborted**. Not seen at 450,000, not fixed.
- Crashes were found and fixed on the day it was built. A systematic test of all setting combinations is still to do.
- `--swa-full -ctxcp 0` suit batch jobs; for chat you may want checkpoints.
- All code was written by AI and has not been reviewed by the llama.cpp maintainers.

Exact numbers, how it works and tuning: [docs/triple-gpu/TRIPLE_GPU.md](docs/triple-gpu/TRIPLE_GPU.md).

**If it works for you:** please star the repository and open an issue with your card models and your before/after numbers. Results from other PCs are what this project needs most — so far it was measured on one.

## 中文

**你有没有这个问题？** 你有 2 到 3 张 NVIDIA 显卡，但 llama.cpp 读提示时每张卡的占用都远低于 100%，或者多加一张卡反而更慢。在 Windows 上，几张卡大部分时间是轮流干活。

**能得到什么。** 一个 `llama-server`：读提示时所有卡同时干活；写字和官方版一样快；还能在跑批量任务的同时，用草稿模型陪你聊天。

在一台 Windows 11 电脑上实测（RTX 5090 笔记本卡 + RTX 5070 Ti + RTX 5080），模型是 Muse Glimmer 1.5 30B, NVFP4 GGUF, KV cache q8_0。批量任务，同时 64 个只要 1 个 token 的短请求：

| 配置 | 每分钟请求数 |
|---|---|
| 官方 llama.cpp，2 张卡（官方版在这台电脑上的最好设置） | 约 1,400 |
| 官方 llama.cpp，3 张卡（加第三张卡反而更慢） | 约 1,100 |
| **本分支，3 张卡** | **约 2,300** |
| 本分支，2 张卡（提升很小） | 约 1,500 |

- **批量任务的读入：** 合计约 8,000–8,900 个新读入 token/秒（官方三卡约 4,500，两卡约 5,650）。
- **单条长提示：** 读入约 7,400 token/秒（官方三卡约 3,900，两卡约 4,800）。
- **写字，单个请求：** 约 36 token/秒（官方三卡 35，两卡 42）。持平，没有变快。
- **写字，多个请求同时：** 62 路合计约 600 token/秒（8 路约 230，16 路约 320，32 路约 480）。
- **聊天加批量任务：** 用草稿模型时单独聊天约 75 token/秒；批量任务同时在跑时，每个聊天约 30 token/秒（同时两个），批量约 1,000 个请求/分钟。做这个功能之前，这种情况下聊天只有约 1 token/秒。
- **三个聊天同时写：** 合计散文约 110 token/秒，代码约 190 token/秒（用草稿模型，不跑批量）。
- **带草稿模型读长提示：** 31,000 token 时约 6,300 token/秒，186,000 token 时约 4,200 token/秒。
- 答案在正常的重跑波动之内。连续 20,000 个请求没有报错。

**怎么用**（先编译本分支）。批量任务设下面的变量，再用 `-sm layer -ngl 99` 启动 `llama-server`，不要加 `-ot` 规则：

    GGML_CUDA_STAGED_COPY=1            # 卡间数据经主机内存中转
    GGML_CUDA_FEEDER=1                 # 第一张卡之后，每张卡一个辅助线程
    GGML_SCHED_INPUTS_FIRST=1
    LLAMA_GRAPH_REUSE_MAX_TOKENS=64    # 只在写字时复用计算图
    LLAMA_SERVER_LANES=4               # 用于每个只要 1 个 token 的请求

日志里要有 `pipeline parallelism enabled`，并且**不能**出现 `retrying without pipeline parallelism`。带草稿模型聊天的设置见详细页面。

**限制。**
- 只在一台电脑、一个模型（Muse Glimmer 1.5 30B, NVFP4 GGUF, KV cache q8_0）上测过。只测了 Windows + CUDA；Linux 和 AMD 没测。
- 提升在读提示上。写字是持平，不是更快。两张卡提升很小（约 7%）。
- 一个聊天在读长提示、另一个在写时，读的速度会降到约三分之一甚至更低，好让写字不停。
- 64 个通道、490,000 token 上下文、3 个聊天 + 61 个批量通道，是作者的启动脚本，不是默认值。
- 聊天和批量同时跑时：如果某一步批量在上下文缓存里找不到空位，**所有请求都会被中止**。450,000 下没遇到过，还没修。
- 做出来当天发现过几个崩溃，已修复。各种设置组合的系统测试还没做。
- `--swa-full -ctxcp 0` 适合批量任务；聊天可能需要检查点。
- 全部代码由 AI 编写，未经 llama.cpp 维护者审阅。

精确数字、原理和调优见 [docs/triple-gpu/TRIPLE_GPU.zh.md](docs/triple-gpu/TRIPLE_GPU.zh.md)。

**如果对你有用：** 请给仓库点个星，并开一个 issue 写上你的显卡型号和前后速度。别的电脑上的结果是这个项目最需要的——目前只在一台电脑上测过。

## Credits / 致谢
**zletpm.** He noticed that each card was busy only about 65% of the time, argued from the cards' compute (5080 + 5070 Ti is about a desktop 5090) that this was a software loss, decided to change the engine source, insisted on retrying three cards after the first three-card test was slower, pushed for the server change after it had been judged not worth it, set the acceptance tests, and built and runs the hardware.<br>
**zletpm's Claude assistant** — an AI assistant working on zletpm's PC: Claude Code (Anthropic), running the models Claude Opus 5.6 (the first part of the work) and Claude Fable 5.2 (the rest). Tracing, code and measurements, directed by zletpm. A second Claude Code agent on Claude Sonnet wrote the first drafts of these documents.<br>
All code in this branch was written by AI under zletpm's direction and has not been reviewed by the llama.cpp maintainers.<br>

**zletpm。** 他发现每张卡只有约 65% 的时间在忙；从算力推断（5080 + 5070 Ti 约等于一张桌面版 5090）这是软件上的损失；决定修改引擎源码；在第一次三卡测试更慢之后坚持重试三卡；在服务端改动被判断为"不值得做"之后坚持推进；制定验收测试；搭建并运行这套硬件。<br>
**zletpm's Claude assistant** — 在 zletpm 的电脑上工作的 AI 助手：Claude Code（Anthropic），使用的模型是 Claude Opus 5.6（前一部分工作）和 Claude Fable 5.2（其余部分）。在 zletpm 的指导下做追踪、写代码、做测量。这些文档的初稿由另一个使用 Claude Sonnet 的 Claude Code 助手撰写。<br>
本分支的全部代码由 AI 在 zletpm 的指导下编写，未经 llama.cpp 维护者审阅。<br>

*Below this line is the original llama.cpp README. / 以下是 llama.cpp 原版 README。*

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
