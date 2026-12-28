# 两三张显卡同时干活（llama.cpp，CUDA，Windows）

分支 `triple-gpu`，基于 llama.cpp b13517（提交 075e6c75d）。English: [TRIPLE_GPU.md](TRIPLE_GPU.md)

一个 `llama-server`：

1. 读提示时所有显卡同时干活；
2. 写字和官方版在同样显卡上一样快；
3. 可以在少数几个通道上挂草稿模型用来聊天，同时其余通道在流水线上跑"只要 1 个 token"的批量任务。

## 我有没有这个问题？

llama.cpp 本来就能把一个模型分到多张卡上（按层切分）。但在这里测的这台电脑上，几张卡大部分时间是轮流干活的。表现是：

- llama.cpp 读大量提示文字时，每张卡的占用都远低于 100%。
- 多加一张卡反而变慢。

任务运行时用这条命令看各张卡：

    nvidia-smi --query-gpu=index,utilization.gpu,power.draw --format=csv -l 1

占用低也可能是别的原因，例如模型有一部分在 CPU 上跑。

## 测试电脑

只有一台电脑，所有数字都是 2026-12-26 测的。

- Windows 11，CUDA 13.3，llama.cpp b13517。
- 笔记本：RTX 5090 Laptop GPU（24 GB，175 W），外接 RTX 5070 Ti（16 GB）和 RTX 5080（16 GB），用 Thunderbolt 5 扩展坞。
- 模型 Muse Glimmer 1.5 30B, NVFP4 GGUF, KV cache q8_0。

## 批量任务

1,000 个判断请求，每个约 500 token，各输出 1 个 token，64 个通道，上下文 262,144 token 共享。

| 配置 | 每分钟请求数 | 每秒新读入 token |
|---|---|---|
| 官方版，2 张卡 | 1,418 | 5,657 |
| 官方版，3 张卡 | 1,132–1,142 | 4,523–4,561 |
| 本分支，3 张卡，只改引擎 | 1,901 | 7,593 |
| 本分支，3 张卡，引擎 + 服务端改动 | 2,297–2,321 | 约 8,900 |
| 本分支，2 张卡，引擎 + 服务端改动 | 1,510 | 5,834 |

- 用官方版，加第三张卡反而变慢。
- 本分支三张卡：约为官方版同样显卡的 2.0 倍，约为官方版最好设置（两张卡）的 1.6 倍。
- 两张卡提升很小（约 7%）。
- 连续 20,000 个请求：489 秒，没有报错。

## 单条长提示

一条约 30,900 token 的提示。

| 配置 | 每秒读入 token |
|---|---|
| 官方版，2 张卡 | 4,842 |
| 官方版，3 张卡 | 3,943 |
| 本分支，3 张卡 | 7,382 |

## 写字，不用草稿模型

| 配置 | 单个请求 | 8 个同时（合计） |
|---|---|---|
| 官方版，2 张卡 | 42 tok/s | 270 tok/s |
| 官方版，3 张卡 | 35 tok/s | 228 tok/s |
| 本分支，3 张卡 | 36 tok/s | 231 tok/s |

本分支，更多请求同时写（合计，含读提示时间）：16 个 → 318 tok/s，32 个 → 477 tok/s，62 个 → 514 tok/s。提示很短（约 60 token）、每个写 300 token 时，62 个请求合计 592–610 tok/s，每一步约 100 毫秒；换成最简单的出字方式结果一样，所以瓶颈在显卡：写字的每一步都要依次过完三张卡。

写字和官方版在同样显卡上持平，没有更快。两张卡写字比三张卡快。本分支早先的版本写字更慢（单个请求 24 tok/s）；后来小步复用计算图、小步走原来的路径，已经修好。

## 带草稿模型（DFlash）

用这个模型配套的草稿模型，放在 5090 上，每次猜 4 个 token。官方版带草稿模型没有测。

| 情况 | 速度 |
|---|---|
| 一个请求在写 | 85–103 tok/s（接受率 57–81%） |
| 4 个聊天客户端，2 个草稿通道（同时两个在写，其余排队） | 每个 76 tok/s |
| 读一条 30,900 token 的提示 | 5,100–5,900 tok/s |

读比不带草稿模型时慢，因为草稿模型也要读一遍。

设了 `LLAMA_DRAFT_SLOTS=<n>` 后，写字的请求最多同时跑 n 个（上表是 2 个），再多的排队。

### 长提示：草稿模型只读结尾

设 `LLAMA_SERVER_DRAFT_TAIL=4096` 后，长提示只把最后 4,096 个 token 喂给草稿模型。它本来就只有 2,048 token 的滑动窗口。

| 提示长度（带草稿模型） | 读入速度 |
|---|---|
| 约 31,000 token | 约 6,300 tok/s（不带草稿模型是 7,400） |
| 约 104,000 token | 约 5,200 tok/s |
| 约 186,000 token | 约 4,200 tok/s |

### 几个聊天同时写

设 `LLAMA_DFLASH_MERGE_INJECT=1` 后，所有在写的聊天合在一次解码里喂给草稿模型，不再每个聊天单独解码一次。写字速度合计：

| 同时在写的聊天 | 散文，改前 → 改后 | 代码，改前 → 改后 |
|---|---|---|
| 1 个 | 约 44 → 55 tok/s | 约 50 → 72 tok/s |
| 2 个 | 约 69 → 87 tok/s | 约 133 → 156 tok/s |
| 3 个 | 约 79 → 109 tok/s | 约 154 → 187 tok/s |

测"改后"时电脑也更空闲，所以差距不全是这个开关带来的（只有一个聊天时没有东西可合并）。

### 每步猜几个 token

测过 2、4、6、8。4 和 6 最好：代码用 6 最好，散文两者差不多。我们用 `--spec-draft-n-max 5`，取中间；5 本身还没有干净的测量。

### 一个聊天在读，另一个在写

离结尾还远的长提示，会分成小步排队读，这样正在写的聊天不会被卡住。需要设 `LLAMA_SERVER_LANES` 和 `LLAMA_SERVER_LANES_MIXED=1`；在草稿通道上还要设 `LLAMA_SERVER_DRAFT_TAIL`。每步多大由 `LLAMA_SERVER_READER_CHUNK` 决定（默认一个 `-ub`）。两个聊天同时跑，一个读、一个写：

| 每步大小 | 读 | 写 |
|---|---|---|
| 512 token | 约 2,800 tok/s | 8–15 tok/s |
| 256 token | 约 2,500 tok/s | 5–16 tok/s |
| 128 token | 1,500–1,600 tok/s | 18–48 tok/s |

我们用 128。

## 聊天和批量任务同时跑

下表是用早先的配置测的（还没有 `LLAMA_SERVER_DRAFT_TAIL`、`LLAMA_SERVER_READER_CHUNK`、`LLAMA_DFLASH_MERGE_INJECT` 这三个开关）：上下文 450,000 token 共享，`-ts 16,19,18`，2 个草稿通道 + 62 个批量通道，4 份输入副本。显存占用：16.3 / 14.5 / 14.7 GB。

| 情况 | 聊天 | 批量请求/分钟 |
|---|---|---|
| 只跑批量 | – | 2,100–2,180 |
| 只聊天 | 75 tok/s | – |
| 同时，默认 | 每个 31–32 tok/s（4 个聊天客户端，同时两个） | 约 1,000 |
| 同时，`LLAMA_SERVER_LANES_PER_ROUND=2` | 20 tok/s | 1,306 |
| 同时，`LLAMA_SERVER_LANES_PER_ROUND=3` | 17 tok/s | 1,586 |

做这项工作之前，批量任务旁边的聊天只有约 1 tok/s。

## 现在实际在用的配置

- 上下文 490,000 token，所有通道共用。
- 64 个通道：3 个带草稿模型的聊天通道，61 个批量通道。
- 层切分 `-ts 16,19,18`，依次是 RTX 5090 Laptop / RTX 5070 Ti / RTX 5080。
- KV 缓存 q8_0。加载了图像头。每步猜 5 个 token。
- 内存里的提示缓存 40 GB，只给聊天通道用。
- 显存占用约 20.6 / 15.4 / 15.6 GB。

| 情况 | 速度 |
|---|---|
| 批量判断，完整配置 | 约 2,100 段/分钟（读入约 8,100 tok/s） |
| 批量判断，不带草稿模型和聊天通道 | 约 2,300 段/分钟（读入约 8,900 tok/s） |
| 用 Claude Code 当真实客户端（单独跑）：读 30,600 token | 约 5,300 tok/s |
| 用 Claude Code 当真实客户端（单独跑）：写字 | 约 95 tok/s |

## 已修复的问题

- 草稿模型只保留窗口时（`LLAMA_DRAFT_SWA_FULL=0`），两个正忙的草稿通道如果开头文字相同，服务会崩溃。现在草稿通道之间不再共享提示开头。
- 重启后第一个请求如果是长提示，草稿接受率会一直停在 18% 左右。现在预留计算图内存时，总是把给草稿模型的层输入算进去。
- 长提示分步排队读时，草稿模型可能报 HTTP 500 "inconsistent sequence positions"。现在位置一旦断开，草稿模型的记忆就重新开始。

## 答案一样吗？

每种设置下，1,000 条批量答案里有 962–977 条和参考结果相同。官方版自己重跑，相同的是 967–970 条。所以差别在重跑波动范围内。

## 怎么试用

1. 取分支：`git clone -b triple-gpu https://github.com/zletpm/llama-muse`。
2. 编译：见 [AI_SETUP.md](AI_SETUP.md) 第 3 步（就是 llama.cpp 普通的 CUDA 编译）。
3. 启动服务：按层切分，所有层放到显卡上，不要加 `-ot` 规则，用下面两套设置之一。
4. 看日志：必须有 `pipeline parallelism enabled`，并且**不能**出现 `retrying without pipeline parallelism`。

### 第一套：只跑批量任务

    $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
    $env:GGML_CUDA_STAGED_COPY = '1'
    $env:GGML_CUDA_FEEDER = '1'
    $env:GGML_SCHED_INPUTS_FIRST = '1'
    $env:LLAMA_GRAPH_REUSE_MAX_TOKENS = '64'
    $env:LLAMA_SERVER_LANES = '4'
    llama-server -m <MODEL.gguf> -ngl 99 -sm layer -ts <每张卡一个数> -np 64 --kv-unified -c 262144 -ub 512 -b 16384

上面的批量数字是用 `-ts 15,17,21`（三卡）、`-ts 25,28`（双卡）、`-ctk q8_0 -ctv q8_0 -ctxcp 0 --swa-full` 测的。

### 第二套：带草稿模型聊天 + 批量任务（我们实际在用的）

    # 先设上面批量那一套，再加：
    $env:LLAMA_SERVER_LANES_MIXED = '1'
    $env:LLAMA_SERVER_MIX_BATCH = '1024'
    $env:LLAMA_DRAFT_SLOTS = '3'
    $env:LLAMA_DRAFT_SWA_FULL = '0'
    $env:LLAMA_DFLASH_SWA_BOUND = '1'
    $env:LLAMA_SERVER_DRAFT_TAIL = '4096'
    $env:LLAMA_SERVER_READER_CHUNK = '128'
    $env:LLAMA_DFLASH_MERGE_INJECT = '1'
    # 可选，给 Claude Code 这类客户端用（见开关表）：
    $env:LLAMA_SERVER_MODEL_ALIASES = 'claude-opus-5-5,claude-sonnet-5-5,claude-haiku-5-5,claude-fable-5-2'
    llama-server -m <MODEL.gguf> -md <DRAFT.gguf> --spec-type draft-dflash2 -ngld 99 -devd CUDA0 --spec-draft-n-max 5 `
        -ngl 99 -sm layer -dev CUDA0,CUDA1,CUDA2 -ts 16,19,18 --fit off -fa on -ctk q8_0 -ctv q8_0 `
        -c 490000 -np 64 --kv-unified -ub 512 -b 16384 --cache-ram 40000 -ctxcp 0 --swa-full

要处理图片，再加 `--mmproj <MMPROJ.gguf>`。

64、490000、3 和 `16,19,18` 是按作者的显卡定的，不是默认值；没设的参数用 llama.cpp 自己的默认值。

### 批量客户端要怎么发请求

只要 1 个 token 的请求：`n_predict` 1、`temperature` 0、不流式、无语法约束、无惩罚项。有草稿通道时，指定草稿通道以外的通道（这里是 `id_slot` 3 及以上；`judge.py --first-slot 3`）。没指定 `id_slot` 的请求由服务端分流：只要 1 个 token 的去其余通道，其他的去草稿通道。其余通道上的请求从不使用内存里的提示缓存。

## 开关一览

| 环境变量 | 作用 | 不设时 |
|---|---|---|
| `GGML_CUDA_STAGED_COPY=1` | 显卡之间的拷贝经过锁页主机内存中转。 | 关 |
| `GGML_CUDA_FEEDER=1` | 第一张卡之后每张卡一个派活线程；图输入改为排队写入。只有同时设 `GGML_CUDA_STAGED_COPY=1` 才会建线程。 | 关 |
| `GGML_CUDA_FEEDER_MIN_BYTES=<n>` | 从上一张卡来的输入小于这个值的步骤走原来的路径（这样写字不变慢）。0 = 从不。 | 1 MiB |
| `LLAMA_GRAPH_REUSE_MAX_TOKENS=64` | 只有不超过 64 个 token 的步骤才复用上一步的计算图。用它代替 `LLAMA_GRAPH_REUSE_DISABLE=1`。 | 总是复用 |
| `LLAMA_SERVER_LANES=<n>` | 2 到 8：只要 1 个 token 的请求按流水线跑。 | 关 |
| `LLAMA_SERVER_LANES_MIXED=1` | 有其他请求时，批量请求仍走流水线。需要同时设 `LLAMA_SERVER_LANES`。 | 关 |
| `LLAMA_SERVER_LANES_PER_ROUND=<n>` | 其他请求每走一轮，排几步批量（1–8）。越大批量越快、聊天越慢。 | 1 |
| `LLAMA_SERVER_MIX_BATCH=<n>` | 有请求在写字时，每轮最多读别的请求 n 个提示 token。 | 关 |
| `LLAMA_SERVER_LANES_PAUSE=<0,1,2>` | 带草稿模型时：批量步骤里是否省掉给草稿模型的数据（测试用）。 | 1 |
| `LLAMA_DRAFT_SLOTS=<n>` | 只有前 n 个通道用草稿模型（聊天通道）。没指定通道的请求自动分流：只要 1 个 token 的去其余通道，其他的来这几个通道。只有这几个通道用内存里的提示缓存。 | 所有通道 |
| `LLAMA_DRAFT_SWA_FULL=0` | 草稿模型只保留它的注意力窗口。 | 跟随 `--swa-full` |
| `LLAMA_DFLASH_SWA_BOUND=1` | 超出草稿模型窗口的行不再喂给它。 | 关 |
| `LLAMA_SERVER_DRAFT_TAIL=<n>` | 长提示只把最后 n 个 token 喂给草稿模型。 | 整条提示 |
| `LLAMA_SERVER_READER_CHUNK=<n>` | 有别的请求在写字时，长提示每个排队步骤读多少 token（16 到 `-ub`）。越小，写字的等得越少，读得越慢。 | 一个 `-ub` |
| `LLAMA_DFLASH_MERGE_INJECT=1` | 几个聊天同时写时，合在一次解码里喂给草稿模型。 | 每个单独解码 |
| `LLAMA_SERVER_MODEL_ALIASES=名字,名字,...` | 请求里用了这些模型名之一，回答里就原样返回这个名字。Claude Code 这类客户端按它请求的模型名来算上下文窗口。 | 返回实际加载的模型名 |
| `GGML_SCHED_COPIES=<n>` | 流水线并行的输入副本数（2–8）。 | 4，和 b13517 相同 |
| `GGML_SCHED_INPUTS_FIRST=1` | 用户设置的图输入排在该步其他输入之前拷贝。和两个 CUDA 开关一起设。 | 关 |
| `GGML_CUDA_TIMELINE=<文件>` | 记录每张卡什么时候在算、主机什么时候在等。 | 关 |
| `GGML_CUDA_STAGED_TRACE=1` | 打印拷贝各步的主机耗时（调试用）。 | 关 |

## 调优：我们学到的

- **草稿模型占的显存**取决于主模型的 `--swa-full`：设 `LLAMA_DRAFT_SWA_FULL=0` 和 `LLAMA_DRAFT_SLOTS=2` 后，从 7.8 GB 降到 2.5 GB。
- **输入副本随上下文变大。** 400,000 token 上下文装不下 8 份（`GGML_SCHED_COPIES=8`）；这时服务会不带流水线并行继续启动，只在日志里写 `retrying without pipeline parallelism`。4 份可以装下 450,000。
- **每步猜几个 token：** 4 和 6 最好（代码 6，散文两者差不多）；我们用的 5 还没有干净的测量。
- **每张卡留一些空闲显存。** 有一次外接卡只剩 0.6–1.3 GB，聊天从 76 掉到 46 tok/s，原因没有查清。现在的设置下外接卡剩约 0.9 和 0.75 GB，写入没有变慢（上下文几乎空时测的）。
- **KV 缓存用 q4_0** 没有提速，每张卡省约 1.6 GB，有一次测试里答案看起来略差（1,000 条里 953 对 967）。

## 原理：原来为什么慢

用时间线记录器测的。

- 官方版双卡：每张卡在计算的时间约 64–68%，两张同时算 48%，两张都没算 16%。
- 改了引擎之后三卡：82%、74%、69%（还没改服务端时）。

拖住显卡的原因：

1. 所有显卡由同一个主机线程派活。在 Windows 上，只要给某张卡排的任务前面有"等上一张卡"，这个线程就被卡住。
2. 往一张正在忙的卡同步写一个很小的图输入（2 KB），要等当前这一步算完：70 ms 的一步里等了约 63 ms。
3. 复用的计算图沿用同一份输入副本，所以下一个大步要等上一步。
4. 服务端在两批请求之间让显卡空着（每次约 100–150 ms）。

改法：卡间拷贝走主机内存；后面每张卡一个派活线程；只有小步复用计算图；服务端让几步同时在途，算完哪步就回复哪步。

代码在 `ggml/`、`src/`、`common/speculative.cpp` 和 `tools/server/`。

## 不开开关也会变的地方

什么都不设时，本分支和 b13517 并不完全一样：

- CUDA 后端即使没记录时间线，主机上也多做一点事（开销没有测）。
- `llama.h` 里多了新函数。服务端的改动在不设对应变量时不起作用。

以上每一项单独的影响都没有测过。

## 开关占用的内存

`GGML_CUDA_FEEDER=1`：每张卡最多 256 MB 锁页主机内存。`GGML_CUDA_STAGED_COPY=1`：每一对互相拷贝的卡有 16 个锁页缓冲区。`LLAMA_SERVER_LANES`：每个在途步骤一个输出缓冲区。

## 限制

- 只有一台电脑、一个模型（Muse Glimmer 1.5 30B, NVFP4 GGUF, KV cache q8_0）。
- 只测了 Windows + CUDA。Linux 和 AMD（HIP）没测，包括能否编译。3 张以上显卡没测。
- 两张卡提升很小（约 7%）。
- 提升在读提示上。写字是持平，不是更快。
- 一个聊天在读、另一个在写时，按每步 128 token，读会降到约 1,500–1,600 tok/s，大约是单独读时的三分之一甚至更低。这是故意的：写字的聊天不用停。
- 上下文快装满、外接卡空闲显存不到 1 GB 时的速度没有测过。
- 所有数字都来自一台电脑、一个模型。
- 64 个通道、490,000 上下文、3 + 61 的分法是作者的启动脚本，不是默认值。AI_SETUP.md 的例子用 16 个通道、32K。
- 混合使用时，如果某一步批量在 KV 缓存里找不到空位，**所有请求都会被中止**。450,000 下没遇到过；还没修。
- 代码写出来当天发现过几个崩溃，已修复（例如：不带草稿模型的通道写字时，草稿模型在显卡上的缓冲区与暂停的层输入冲突；另见"已修复的问题"）。各种设置组合的系统测试还没做。
- `--swa-full` 和 `-ctxcp 0` 是给批量任务用的；聊天可能需要检查点。
- 全部代码由 AI 编写，未经 llama.cpp 维护者审阅。
- 另外没测：其他模型、视觉（我们的配置加载了图像头，但图片请求没测过）、`test-backend-ops`、`llama-bench`、`llama-perplexity`、长对话。

## 工具

在 `tools/` 里。先把 `<...>` 占位符填好。

- `ab_test.py`：用编造的请求快速测速。
- `genspeed.py`：测读和写的速度。`mixtest.py`：批量任务运行时发聊天请求。
- `longread.py`：测聊天通道读一条长提示的速度。`rwtest.py`、`rw1.py`：一个聊天写、另一个读。
- `apitest.py`：检查 Anthropic 和 OpenAI 两种格式、工具调用、流式和取消。`cachetest.py`：测聊天隔一会儿回来要多久。
- `judge.py`：批量任务用的客户端（按 Muse 的对话模板写的）。
- `run-example.ps1`：作者的启动脚本；`-Draft` 加载草稿模型。
- `bench.sh`、`trace.sh`：跑一次测试。`timeline.py`、`hosttrace.py`、`eventwait.py`：分析 `GGML_CUDA_TIMELINE` 写出的文件。
- `build-server.cmd`、`build-cuda.cmd`、`nvml-shim.h`：作者自己给 RTX 50 系显卡用的编译方法。

## 许可

MIT，和 llama.cpp 相同。上游版权保留。

## 致谢 / Credits

zletpm. He noticed that each card was busy only about 65% of the time, argued from the cards' compute (5080 + 5070 Ti is about a desktop 5090) that this was a software loss, decided to change the engine source, insisted on retrying three cards after the first three-card test was slower, pushed for the server change after it had been judged not worth it, set the acceptance tests, and built and runs the hardware.
zletpm's Claude assistant — an AI assistant working on zletpm's PC: Claude Code (Anthropic), running the models Claude Opus 5.6 (the first part of the work) and Claude Fable 5.2 (the rest). Tracing, code and measurements, directed by zletpm. A second Claude Code agent on Claude Sonnet wrote the first drafts of these documents.
All code in this branch was written by AI under zletpm's direction and has not been reviewed by the llama.cpp maintainers.

中文译文：

zletpm。他发现每张卡只有约 65% 的时间在忙；从算力推断（5080 + 5070 Ti 约等于一张台式机 5090）这是软件造成的损失；决定修改引擎源码；在第一次三卡测试反而变慢之后坚持再试三卡；在服务端改动被判断为不值得做之后仍推动去做；定下验收测试；硬件由他搭建和运行。
zletpm's Claude assistant — 在 zletpm 的电脑上工作的 AI 助手：Claude Code（Anthropic），使用的模型是 Claude Opus 5.6（前一部分工作）和 Claude Fable 5.2（其余部分）。在 zletpm 的指导下做追踪、写代码、做测量。这些文档的初稿由另一个使用 Claude Sonnet 的 Claude Code 助手撰写。
本分支的全部代码由 AI 在 zletpm 的指导下编写，未经 llama.cpp 维护者审查。

## 2026-12-28 新加的开关

默认都是关的。

| 开关 | 作用 |
|---|---|
| `LLAMA_MTMD_WINDOW_ATTN=1` | Muse 图头：窗口层按窗口算注意力，不再在掩码下算全量。每张图快约一倍，单卡也一样。 |
| 不加 `--swa-full`，并设 `LLAMA_SERVER_SHARE_SWA=1`、`LLAMA_KV_SWA_EXTRA=65536`、`LLAMA_SERVER_REUSE_WHOLE_SWA=1` | 滑动窗口层只存窗口。这里 100 万 token 上下文少用约 12 GB 显存。往前回退得远要靠检查点（`-ctxcp`）。 |
| `LLAMA_KV_ROWS_RESERVE=<行数>` | 预留的计算缓冲每条序列最多按这么多行算（这里设 700000，每卡少约 0.8 GB）。 |
| `LLAMA_SERVER_CKPT_SHORT_TAIL=64`、`LLAMA_SERVER_CKPT_SKIP_ONE_TOKEN=1` | 短的提示结尾和只要 1 个 token 的请求少做检查点。 |
| `LLAMA_SERVER_IMAGE_CACHE_MB`、`LLAMA_SERVER_IMAGE_ASYNC=1`、`LLAMA_SERVER_IMAGE_PART=<行数>` | 图头结果缓存在内存里；图头不占主线程；图片分段送进模型，写字不停。 |
| `LLAMA_SERVER_LANES_PRIORITY=1`、`GGML_CUDA_KEEP_BUSY=<设备号>` | 有别的负载时写字的步优先；一个极小的内核防止笔记本显卡降频。 |
| `GGML_CUDA_TIMELINE=<文件>`、`GGML_CUDA_OP_PROFILE=1`、`LLAMA_SERVER_PHASE_TRACE=<文件>` | 诊断用：看每张卡什么时候在算。 |
