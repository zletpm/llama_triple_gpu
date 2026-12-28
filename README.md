# llama-muse

**Official llama.cpp, optimized for Muse on NVIDIA cards, above all with several cards: the same three cards run 2× as fast as the official build.** Based on [llama.cpp](https://github.com/ggml-org/llama.cpp) b13517.
**基于官方 llama.cpp，优化了 Muse 在英伟达显卡上的表现，特别是多卡速度：同样的三张卡，速度是官方原版的 2 倍。** 基于 [llama.cpp](https://github.com/ggml-org/llama.cpp) b13517。

## One-click setup: copy this to your AI assistant / 一键部署：复制到你的 AI 助手

```text
Set up the triple-GPU llama.cpp fork on this PC. Read and follow, step by step:
https://github.com/zletpm/llama-muse/blob/triple-gpu/docs/triple-gpu/AI_SETUP.md
Ask me before installing or downloading anything. Measure the speed before and after, and tell me both numbers.
```

```text
请在这台电脑上部署三显卡版 llama.cpp。阅读并逐步执行这份说明（后半部分是中文）：
https://github.com/zletpm/llama-muse/blob/triple-gpu/docs/triple-gpu/AI_SETUP.md
安装或下载任何东西之前先问我。测出部署前后的速度，把两个数字都告诉我。
```

## English

Measured on one Windows 11 PC (RTX 5090 Laptop + RTX 5070 Ti + RTX 5080) with Muse Glimmer 1.5 30B, 64 short requests at once:

| Setup | Requests per minute |
|---|---|
| Official llama.cpp, 3 cards | about 1,100 |
| Official llama.cpp, 2 cards | about 1,400 |
| **This fork, 3 cards** | **about 2,300** |

One long prompt is read at about 7,400 tokens per second (official: about 3,900). Writing a single answer is as fast as official, not faster.

**Try it** (build this branch first). Set these, then start `llama-server` with `-sm layer -ngl 99` and no `-ot` rule:

    GGML_CUDA_STAGED_COPY=1
    GGML_CUDA_FEEDER=1
    GGML_SCHED_INPUTS_FIRST=1
    LLAMA_GRAPH_REUSE_MAX_TOKENS=64
    LLAMA_SERVER_LANES=4

The log must say `pipeline parallelism enabled`.

**Limits.** Tested on one PC and one model, Windows + CUDA only. All code was written by AI and has not been reviewed by the llama.cpp maintainers.

Numbers, settings and how it works: [docs/triple-gpu/TRIPLE_GPU.md](docs/triple-gpu/TRIPLE_GPU.md). If it works for you, please open an issue with your cards and your before/after numbers.

## 中文

在一台 Windows 11 电脑上测得（RTX 5090 Laptop + RTX 5070 Ti + RTX 5080），模型 Muse Glimmer 1.5 30B，64 个短请求同时跑：

| 配置 | 每分钟请求数 |
|---|---|
| 官方 llama.cpp，3 张卡 | 约 1,100 |
| 官方 llama.cpp，2 张卡 | 约 1,400 |
| **本分支，3 张卡** | **约 2,300** |

读一个长提示约 7,400 token/秒（官方约 3,900）。单个回答的写字速度和官方持平，不是更快。

**怎么用**（先编译本分支）。设下面的变量，再用 `-sm layer -ngl 99` 启动 `llama-server`，不要加 `-ot` 规则：

    GGML_CUDA_STAGED_COPY=1
    GGML_CUDA_FEEDER=1
    GGML_SCHED_INPUTS_FIRST=1
    LLAMA_GRAPH_REUSE_MAX_TOKENS=64
    LLAMA_SERVER_LANES=4

日志里要有 `pipeline parallelism enabled`。

**限制。** 只在一台电脑、一个模型上测过，只支持 Windows + CUDA。全部代码由 AI 编写，未经 llama.cpp 维护者审阅。

数字、设置和原理见 [docs/triple-gpu/TRIPLE_GPU.zh.md](docs/triple-gpu/TRIPLE_GPU.zh.md)。如果对你有用，请开一个 issue 写上你的显卡和前后速度。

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
