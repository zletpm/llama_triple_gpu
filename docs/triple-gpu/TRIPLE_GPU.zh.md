# 两三张显卡同时干活（llama.cpp，CUDA，Windows）

分支 `triple-gpu`，基于 llama.cpp b13517（提交 075e6c75d）。English: [TRIPLE_GPU.md](TRIPLE_GPU.md)

## 我有没有这个问题？

llama.cpp 本来就能把一个模型分到多张卡上（按层切分）。但在这里测的这台电脑上，几张卡大部分时间是轮流干活的。表现是：

- llama.cpp 读大量提示文字时，每张卡的占用都远低于 100%。
- 多加一张卡反而变慢。

任务运行时用这条命令看各张卡：

    nvidia-smi --query-gpu=index,utilization.gpu,power.draw --format=csv -l 1

占用低也可能是别的原因，例如模型有一部分在 CPU 上跑。我们测的是很多请求同时进行的情况；单条很长的提示没有测。

## 能得到什么

| 配置 | 每分钟段落数 | 每秒新读入 token |
|---|---|---|
| 官方 b13517，5070 Ti + 5080，流水线并行关 | 1,418 段/分钟 | 5,657 tok/s |
| 官方 b13517，5070 Ti + 5080，流水线并行开 | 1,391 段/分钟 | 5,558 tok/s |
| 官方 b13517，三张卡，流水线开 | 1,132 段/分钟 | 4,523 tok/s |
| 官方 b13517，三张卡，流水线关 | 1,142 段/分钟 | 4,561 tok/s |
| 本分支，两张卡，只改引擎 | 1,426–1,468 段/分钟 | 此处未记录 |
| 本分支，两张卡，引擎 + 服务端改动 | 1,510 段/分钟 | 5,834 tok/s |
| 本分支，三张卡，只改引擎 | 1,901 段/分钟 | 7,593 tok/s |
| 本分支，三张卡，引擎 + 服务端改动（`LLAMA_SERVER_LANES=4`） | 2,297–2,307 段/分钟 | 约 8,900 tok/s |

- 用官方版，加第三张卡反而变慢。
- 全部改动打开后：是官方版同样三张卡的 2.0 倍，是官方版最好设置（两张卡）的 1.6 倍。
- 只用两张卡时，本分支和官方版差不多快。
- `LLAMA_SERVER_LANES=8` 和 4 的速度一样。

- 三张卡加服务端改动连续跑 20,000 段（同样的 1,000 段重复 20 遍，所以每段只新读约 220 token）：489 秒，没有报错，没有漏答；20 遍里每一遍和参照结果相同的有 962–977/1,000。温度：外接卡 70 °C，笔记本 5090 87 °C。

### 答案一样吗？

- 和官方版的一次参考结果相比，1,000 条里有 966–975 条相同。官方版自己跑两次，相同的是 968–970 条，所以差别在重跑波动范围内。
- 打开服务端改动：1,000 条里 969–970 条相同。概率和原路径的差别，跟同一引擎跑两次的差别一样大（差值中位数 0.001）。
- 在打开服务端改动的一次判断任务中途，两个普通聊天请求得到了正确回答。那次的速度是 2,056 段/分钟。

### 长时间运行

连续 10,000 段（只改引擎，三张卡）：248 秒，没有错误。这次是把同样的 1,000 段重复了 10 遍，所以每条提示里已缓存的部分更多（每段新 token 是 177 个，而不是 240 个）。因此它的速度（2,424 段/分钟）更高。不要拿它和上表比较。

## 怎么测的

全部在同一台电脑上，2026-12-26，同一任务、同一客户端。

- 笔记本：RTX 5090 Laptop GPU（24 GB，175 W），外接 RTX 5070 Ti（16 GB）和 RTX 5080（16 GB），用 Thunderbolt 5 扩展坞。
- Windows 11，CUDA 13.3.1。
- 模型 Muse Glimmer 1.5 30B（NVFP4 GGUF），KV q8_0，上下文 262,144 token 共享（`--kv-unified`），64 个槽位，`-ub 512 -b 16384`，`-ctxcp 0 --swa-full`，不用草稿模型，不用视觉。三卡切分 `-ts 15,17,21`，双卡 `-ts 25,28`。
- 任务：1,000 条判断题提示，每条约 500 token。同一个问题的提示开头相同，所以每条只有约 240 个新 token。每条输出 1 个 token，`n_probs` 20，温度 0。
- 使用的文件：只改引擎的几行，`ggml-base.dll` 和 `ggml-cuda.dll` 由本分支编译，其余来自官方 b13517。服务端改动那一行，`llama-server.exe` 及其库（`llama-server-impl.dll`、`llama.dll`、`llama-common.dll`、`mtmd.dll`、`ggml*.dll`）由本分支编译，不带网页界面。

## 怎么试用

1. 取分支：`git clone -b triple-gpu https://github.com/zletpm/llama_triple_gpu`。
2. 编译。我们用的编译脚本是 `tools/build-server.cmd`（Windows、Ninja、Visual Studio、CUDA）。它只为 RTX 50 系显卡编译（`CMAKE_CUDA_ARCHITECTURES=120a-real`），不带网页界面。填好 `<...>` 占位符后运行 `build-server.cmd configure`。其他代显卡和其他编译方法没有测过。
3. 设三个环境变量（PowerShell）：

       $env:GGML_CUDA_STAGED_COPY = '1'
       $env:GGML_CUDA_FEEDER = '1'
       $env:LLAMA_GRAPH_REUSE_DISABLE = '1'

4. 启动 `llama-server`：按层切分，所有层放到 GPU 上，不要加 `-ot` 规则：

       llama-server -m <MODEL.gguf> -ngl 99 -sm layer -ts <每张卡一个数> -np 64 --kv-unified -c 262144 -ub 512 -b 16384

5. 在日志里确认有 `pipeline parallelism enabled`。没有这一行，几张卡就没有按流水线运行。
6. 可选，只适合每个请求只要 1 个 token 的批量任务（判断、分类）：启动服务前设 `$env:LLAMA_SERVER_LANES = '4'`。

`tools/run-example.ps1` 用实测时的设置完成第 3、4 步。

## 开关一览

| 环境变量 | 作用 |
|---|---|
| `GGML_CUDA_STAGED_COPY=1` | 显卡之间的拷贝经过锁页主机内存中转。 |
| `GGML_CUDA_FEEDER=1` | 第一张卡之后的每张卡各有一个派活线程。图输入（每个不超过 24 MB）在所有 CUDA 卡上都改为排队写入。有派活线程的卡不使用 CUDA graph。只有同时设了 `GGML_CUDA_STAGED_COPY=1`，线程才会建立。 |
| `LLAMA_GRAPH_REUSE_DISABLE=1` | llama.cpp 原有的开关。 |
| `LLAMA_SERVER_LANES=<n>` | 服务端改动，n 为 2 到 8，默认关闭。见下文。 |
| `GGML_CUDA_TIMELINE=<文件>` | 记录每张卡什么时候在算、主机什么时候在等。 |
| `GGML_CUDA_STAGED_TRACE=1` | 每 32 次拷贝打印一次中转各步的主机耗时（调试用）。 |
| `GGML_SCHED_INPUTS_FIRST=0` | 恢复原来的输入拷贝顺序。 |

## 服务端改动

原来：两批请求之间显卡是空着的，每次约损失 100–150 ms。

设了 `LLAMA_SERVER_LANES` 之后，最多 n 步（每步 `-ub` 个 token）同时在途。哪一步算完就先回复哪一步，它占的槽位马上接下一批请求。

只有当**所有**正在运行的请求都是"只要 1 个 token"（`n_predict` 1）、温度 0、不流式、无语法约束、无惩罚项、不用推测解码时才启用（logit bias、LoRA、embeddings 也不行）。一旦有别的请求，就切回原来的路径。

源码位置：`tools/server` 和 `src/llama-context`。`llama.h` 里新增了 `llama_output_lane_begin`、`_end`、`_logits`（每一步有自己的 logits 缓冲区）。

## 原来为什么慢

用时间线记录器测的。

- 官方版双卡：每张卡在计算的时间约 64–68%，两张同时算 48%，两张都没算 16%。
- 本分支三卡、加服务端改动之前：各卡在计算的时间为 82%、74%、69%。

拖住显卡的原因：

1. 所有显卡由同一个主机线程派活。在 Windows 上，只要给某张卡排的任务前面有"等上一张卡"（跨卡的 `cudaStreamWaitEvent`），这个线程就被卡住。
2. 往一张正在忙的卡同步写一个很小的图输入（2 KB），要等当前这一步算完：70 ms 的一步里等了约 63 ms。
3. 打开图复用时，调度器会等更早一步的输入拷贝事件（关掉复用后三卡 1,565 → 1,782 段/分钟，当时切分比例还没调匀）。

引擎改动在 `ggml/src/ggml-cuda/ggml-cuda.cu` 和 `ggml/src/ggml-backend.cpp`。

## 不开开关也会变的地方

开关全关时，本分支和 b13517 并不完全一样：

- `GGML_SCHED_MAX_COPIES` 固定为 8（原来是 4）。它在通用调度器里，所以只要流水线并行开着，对所有后端都生效；编译时自己设的值也会被覆盖。副本多了会多占内存，多占多少没有测。
- 用户设置的图输入现在排在该分段的其他输入之前拷贝。默认开启，对所有后端生效。`GGML_SCHED_INPUTS_FIRST=0` 可关掉。
- CUDA 后端在主机上多做一点事（写张量和等事件时取时间、拼文字），即使没有记录时间线也会做。开销没有测。
- 服务端改动在没设 `LLAMA_SERVER_LANES` 时是关闭的。`llama.h` 里的三个新函数无论如何都在。

以上每一项单独的影响都没有测过。

## 开关占用的内存

`GGML_CUDA_FEEDER=1`：每张卡最多 256 MB 锁页主机内存用于图输入。`GGML_CUDA_STAGED_COPY=1`：每一对互相拷贝的卡有 16 个锁页缓冲区。`LLAMA_SERVER_LANES`：每条通道一个输出缓冲区（大小没有测）。

## 工具

在 `tools/` 里。先把 `<...>` 占位符填好。

- `build-server.cmd`：在 Windows 上编译 `llama-server`。`build-cuda.cmd`：只编译引擎的 DLL。
- `run-example.ps1`：启动和停止服务。启动官方版时，除非加 `-Par`，否则流水线并行是关的（用了一条 `-ot` 规则）。
- `judge.py`：做判断任务用的客户端，按 Muse 的对话模板写的。
- `timeline.py`、`hosttrace.py`、`eventwait.py`：分析 `GGML_CUDA_TIMELINE` 写出的文件。
- `trace.sh`、`bench.sh`：跑一次测试。

## 没有测过

- Linux。
- AMD（HIP）和 MUSA，包括改过的文件在那里能否编译。
- 3 张以上显卡。
- 聊天速度、长对话。

## 单个请求的读、写速度

2026-12-26 在同一台电脑、同一个模型上测，64 个通道，没有草稿模型。"读"：单独一条约 30,900 token 的提示。"写"：300 个 token，单独一个请求，以及 8 个请求同时写（合计）。

| 配置 | 读 | 写，单个请求 | 写，8 个同时 |
|---|---|---|---|
| 官方 b13517，2 张卡 | 4,842 tok/s | 42 tok/s | 270 tok/s |
| 官方 b13517，3 张卡 | 3,943 tok/s | 35 tok/s | 228 tok/s |
| 本分支，3 张卡，开关全开 | 6,658 tok/s | 24 tok/s | 155 tok/s |

同样三张卡上，写字比官方版慢约 30%。可能的原因（没有逐项测）：`LLAMA_GRAPH_REUSE_DISABLE=1` 让每个 token 都重建一次计算图；有喂活线程的卡不用 CUDA graphs。开关适合读得多、写得少的活。
- 单条很长的提示。
- 其他模型、视觉、推测解码。
- `test-backend-ops`、`llama-bench`、`llama-perplexity`。
- 其他电脑：以上全部只在一台电脑上测过。

## 许可

MIT，和 llama.cpp 相同。上游版权保留。

## 致谢 / Credits

Lei Zeng (GitHub zletpm) — project lead. He noticed that each card was busy only about 65% of the time, argued from the cards' compute (5080 + 5070 Ti is about a desktop 5090) that this was a software loss, decided to change the engine source, insisted on retrying three cards after the first three-card test was slower, pushed for the server change after it had been judged not worth it, set the acceptance tests, and built and runs the hardware.
雷的工作电脑维护CC — an AI assistant (Claude Code, Anthropic) working on Lei's PC: tracing, code and measurements, directed by Lei.
All code in this branch was written by AI under Lei's direction and has not been reviewed by the llama.cpp maintainers.

中文译文：

Lei Zeng（GitHub zletpm）——项目负责人。他发现每张卡只有约 65% 的时间在忙；从算力推断（5080 + 5070 Ti 约等于一张台式机 5090）这是软件造成的损失；决定修改引擎源码；在第一次三卡测试反而变慢之后坚持再试三卡；在服务端改动被判断为不值得做之后仍推动去做；定下验收测试；硬件由他搭建和运行。
雷的工作电脑维护CC——在 Lei 电脑上工作的 AI 助手（Claude Code，Anthropic）：在 Lei 指导下做跟踪分析、写代码、做测量。
本分支的全部代码由 AI 在 Lei 指导下编写，未经 llama.cpp 维护者审查。
