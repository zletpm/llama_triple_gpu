# Setup guide for AI assistants / 给 AI 助手的部署说明

You are an AI coding assistant. Your user has a Windows PC with 2 or 3 NVIDIA cards and wants llama.cpp to use them at the same time. Follow the steps in order. Report each result to your user in plain words.

（中文说明在后半部分，内容相同。）

## Rules

1. Ask your user before you install anything, download a model, or stop a program that is already using the cards.
2. Keep the server on `127.0.0.1`. Do not open it to the network.
3. Do not claim a speed-up you did not measure. Step 6 measures it.
4. If a step fails, stop and show your user the error. Do not work around it by switching features off silently.
5. This was tested on one PC only (Windows 11, CUDA 13.3, RTX 50 cards). Linux and AMD were not tested: say so to your user if that is their system, and let them decide.

## Step 1: check the PC

    nvidia-smi --query-gpu=index,name,memory.total,memory.used,pci.bus_id --format=csv

- You need 2 or more NVIDIA cards. With one card this fork does nothing for you: tell your user and stop.
- Note which cards are free. Programs listed by `nvidia-smi` are using them now.
- Check the tools: `git --version`, `cmake --version`, `nvcc --version`, and a C++ compiler (Visual Studio 2022 or newer with "Desktop development with C++"). If one is missing, tell your user what is missing and ask before installing.

## Step 2: get the source

    git clone -b triple-gpu --depth 1 https://github.com/zletpm/llama_triple_gpu
    cd llama_triple_gpu

## Step 3: build

From a "x64 Native Tools Command Prompt for VS" (or after running `vcvars64.bat`):

    cmake -G Ninja -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
    cmake --build build --config Release -j 16 --target llama-server

- The authors ran exactly these two commands on a fresh clone of an earlier version of the branch (plus `-DLLAMA_USE_PREBUILT_UI=OFF`, see below): 4.5 minutes on a 24-thread CPU, and the result ran the three-card test at full speed. Ninja comes with Visual Studio; without `-G Ninja` CMake uses the Visual Studio generator, which was not tried.
- By default the build downloads the chat web page from llama.cpp's own storage. Add `-DLLAMA_USE_PREBUILT_UI=OFF` to build without the web page and without that download.
- The CUDA file is the slow part.
- This is the normal llama.cpp CUDA build. If it fails, the llama.cpp build guide (`docs/build.md`) applies unchanged.
- The scripts in `docs/triple-gpu/tools/` (`build-cuda.cmd`, `build-server.cmd`) are the authors' own faster build for RTX 50 cards only. You do not need them.
- The program needs NVIDIA's CUDA runtime files (`cudart64_*.dll`, `cublas64_*.dll`, `cublasLt64_*.dll`) on the PATH or next to `llama-server.exe`; they are in the `bin` folder of the CUDA toolkit.
- The result is `build\bin\llama-server.exe` (with Visual Studio generators: `build\bin\Release\`).

## Step 4: start the server with the switches on

Ask your user which model file (`.gguf`) to use. It must fit in the memory of the cards together.

PowerShell:

    $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
    $env:GGML_CUDA_STAGED_COPY = '1'
    $env:GGML_CUDA_FEEDER = '1'
    $env:GGML_SCHED_INPUTS_FIRST = '1'
    $env:LLAMA_GRAPH_REUSE_MAX_TOKENS = '64'
    $env:LLAMA_SERVER_LANES = '4'      # only helps batch jobs that ask for one token per request; harmless otherwise
    .\build\bin\llama-server.exe -m <MODEL.gguf> -ngl 99 -sm layer -dev CUDA0,CUDA1,CUDA2 -ts 1,1,1 `
        --fit off -c 32768 -np 16 -ub 512 -b 8192 --host 127.0.0.1 --port 8080

- `-dev`: the cards to use, in the order the layers run through them. With two cards: `-dev CUDA0,CUDA1 -ts 1,1`.
- `-ts`: how many layers each card gets, as a ratio. Start with equal parts, then give faster cards more and cards with less free memory less. The authors used `15,17,21` for a laptop 5090, a 5070 Ti and a 5080.
- Do not add an `-ot` rule and keep all layers on the cards (`-ngl 99`): otherwise llama.cpp switches pipeline parallelism off and the switches have no effect.
- `-c` is the context shared by all slots, `-np` the number of requests at once. Set them for your user's work.
- This is the set for batch jobs. If your user wants to chat with a draft model while batch jobs run, there is a second set of variables in [TRIPLE_GPU.md](TRIPLE_GPU.md) ("Set 2"). Ask first: it needs a draft model file and has known limits (all requests are aborted if a batch step finds no room in the context memory; while one chat reads a long prompt and another writes, reading drops to about a third of its speed or less). `tools/run-example.ps1 -Draft` is the authors' start script for that set.
- If your user connects Claude Code or a similar client, set `LLAMA_SERVER_MODEL_ALIASES` to the model names the client asks for (comma separated), so that the answers carry the same name.

## Step 5: check that it is on

1. The server log must contain `pipeline parallelism enabled`. If it does not, the layer split is not on all cards or an `-ot` rule is set. It must **not** contain `retrying without pipeline parallelism` (that means there was not enough card memory: set `GGML_SCHED_COPIES` to `4` or lower `-c`).
2. `curl http://127.0.0.1:8080/health` must answer `{"status":"ok"}`.
3. Send one normal chat request and check that the answer makes sense.

## Step 6: measure before and after

    python docs/triple-gpu/tools/ab_test.py --port 8080

Run it twice with the switches on (the first run warms up). Then stop the server, remove the `GGML_` and `LLAMA_` variables (`Remove-Item Env:GGML_CUDA_FEEDER` and so on), start the server again with the same command, and run it twice again. Tell your user both numbers. While a run is going, `nvidia-smi` shows how busy each card is.

- On the authors' PC this script gave about 3,000 requests per minute on three cards with an earlier set of the switches (without them it was not run). On the authors' real batch job the fork was about 2 times the official build on three cards, and about 7% faster on two cards. Compare your own two numbers, not these.
- If the switches do not make it faster on your user's PC, say so and leave them off. That is a useful result: please report it in an issue with the card models and both numbers.

## Step 7: hand over

Tell your user: the two measured numbers, the exact start command, how to switch it off (start without the variables), that writing text is as fast as with the official build on the same cards, not faster (on the authors' PC 36 against 35 tokens per second for one request), and what was not tested (long chats, other PCs). If they want it permanent, put the variables and the command into a start script; ask before changing any system setting.

Also pass on this request from the authors, and let your user decide (do not do it for them): if it made things faster, please star https://github.com/zletpm/llama_triple_gpu and open an issue there with the card models and the two numbers. If it did not, an issue with the numbers is just as welcome.

## If something goes wrong

| What you see | What to do |
|---|---|
| No `pipeline parallelism enabled` in the log | Remove `-ot` rules, use `-ngl 99 -sm layer`, list every card in `-dev`. |
| Out of memory at start | Pipeline parallelism needs more memory per card (about 3 GB more per card with a 30B model in our test). Lower `-c` or `-np`, or change `-ts`. |
| Slower with the switches | Check that all three of `GGML_CUDA_STAGED_COPY`, `GGML_CUDA_FEEDER`, `LLAMA_GRAPH_REUSE_MAX_TOKENS` are set. Try other `-ts` values. If still slower, switch off and report. |
| A crash or an assert | Start without the variables (that is the unchanged llama.cpp path) and open an issue with the last 30 log lines. |

More detail: [TRIPLE_GPU.md](TRIPLE_GPU.md).

---

# 中文

你是一个 AI 编程助手。你的用户有一台装了 2 到 3 张 NVIDIA 显卡的 Windows 电脑，想让 llama.cpp 同时用上这几张卡。按顺序做下面的步骤，每一步的结果用大白话告诉用户。

## 规则

1. 安装任何东西、下载模型、停掉正在用显卡的程序之前，先问用户。
2. 服务只开在 `127.0.0.1`，不要对外开放。
3. 没测过就不要说变快了。第 6 步负责测。
4. 某一步失败就停下，把报错给用户看。不要悄悄关掉功能来绕过去。
5. 只在一台电脑上测过（Windows 11，CUDA 13.3，RTX 50 系显卡）。Linux 和 AMD 没测过：如果用户是这类系统，照实说，让用户决定。

## 第 1 步：检查电脑

    nvidia-smi --query-gpu=index,name,memory.total,memory.used,pci.bus_id --format=csv

- 需要 2 张或更多 NVIDIA 显卡。只有一张卡时这个分支没有用：告诉用户并停下。
- 记下哪些卡是空的。`nvidia-smi` 列出的程序正在用显卡。
- 检查工具：`git --version`、`cmake --version`、`nvcc --version`，以及 C++ 编译器（Visual Studio 2022 或更新，带"使用 C++ 的桌面开发"）。缺哪个就告诉用户，安装前先问。

## 第 2 步：取源码

    git clone -b triple-gpu --depth 1 https://github.com/zletpm/llama_triple_gpu
    cd llama_triple_gpu

## 第 3 步：编译

在 "x64 Native Tools Command Prompt for VS" 里（或先运行 `vcvars64.bat`）：

    cmake -G Ninja -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
    cmake --build build --config Release -j 16 --target llama-server

- 作者在分支早先版本的一份新取源码上原样跑过这两条命令（另加了 `-DLLAMA_USE_PREBUILT_UI=OFF`，见下）：24 线程的 CPU 上用了 4.5 分钟，编出的程序跑三卡测试是全速。Ninja 随 Visual Studio 自带；不写 `-G Ninja` 时 CMake 用 Visual Studio 生成器，那种没试过。
- 默认编译时会从 llama.cpp 自己的存储下载聊天网页。加上 `-DLLAMA_USE_PREBUILT_UI=OFF` 就不带网页、也不下载。
- 慢的是 CUDA 那个文件。
- 这就是 llama.cpp 普通的 CUDA 编译。失败的话，llama.cpp 的编译说明（`docs/build.md`）照样适用。
- `docs/triple-gpu/tools/` 里的脚本（`build-cuda.cmd`、`build-server.cmd`）是作者自己用的、只针对 RTX 50 系显卡的更快编法，你用不着。
- 程序需要英伟达的 CUDA 运行库（`cudart64_*.dll`、`cublas64_*.dll`、`cublasLt64_*.dll`）在 PATH 里或放在 `llama-server.exe` 旁边；它们在 CUDA 工具包的 `bin` 文件夹里。
- 结果是 `build\bin\llama-server.exe`（用 Visual Studio 生成器时在 `build\bin\Release\`）。

## 第 4 步：打开开关启动服务

问用户用哪个模型文件（`.gguf`）。几张卡的显存加起来要放得下。

PowerShell：

    $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
    $env:GGML_CUDA_STAGED_COPY = '1'
    $env:GGML_CUDA_FEEDER = '1'
    $env:GGML_SCHED_INPUTS_FIRST = '1'
    $env:LLAMA_GRAPH_REUSE_MAX_TOKENS = '64'
    $env:LLAMA_SERVER_LANES = '4'      # 只对"每个请求只要 1 个 token"的批量任务有用，其他情况无害
    .\build\bin\llama-server.exe -m <MODEL.gguf> -ngl 99 -sm layer -dev CUDA0,CUDA1,CUDA2 -ts 1,1,1 `
        --fit off -c 32768 -np 16 -ub 512 -b 8192 --host 127.0.0.1 --port 8080

- `-dev`：要用的卡，顺序就是各层依次经过的顺序。两张卡时写 `-dev CUDA0,CUDA1 -ts 1,1`。
- `-ts`：每张卡分到多少层，是个比例。先平分，再给快的卡多一点，给空闲显存少的卡少一点。作者的笔记本 5090、5070 Ti、5080 用的是 `15,17,21`。
- 不要加 `-ot` 规则，所有层都放在显卡上（`-ngl 99`）：否则 llama.cpp 会关掉流水线并行，这些开关就不起作用。
- `-c` 是所有通道共用的上下文，`-np` 是同时处理的请求数。按用户的活来定。
- 这是批量任务那一套。用户如果想在批量任务运行时用草稿模型聊天，[TRIPLE_GPU.zh.md](TRIPLE_GPU.zh.md) 里有第二套变量。先问用户：它需要一个草稿模型文件，并有已知限制（某一步批量在上下文缓存里找不到空位时，所有请求都会被中止；一个聊天在读长提示、另一个在写时，读的速度会降到约三分之一甚至更低）。`tools/run-example.ps1 -Draft` 是作者用这一套时的启动脚本。
- 用户要接 Claude Code 之类的客户端时，把 `LLAMA_SERVER_MODEL_ALIASES` 设成客户端请求的模型名（逗号分隔），回答里就会带同样的名字。

## 第 5 步：确认已生效

1. 服务日志里必须有 `pipeline parallelism enabled`。没有的话，说明层没有分到所有卡上，或者设了 `-ot` 规则。并且**不能**出现 `retrying without pipeline parallelism`（那表示显存不够：调小 `-c`）。
2. `curl http://127.0.0.1:8080/health` 要回答 `{"status":"ok"}`。
3. 发一个普通的对话请求，看回答是否正常。

## 第 6 步：测前后速度

    python docs/triple-gpu/tools/ab_test.py --port 8080

开着开关跑两次（第一次是预热）。然后停掉服务，去掉 `GGML_` 和 `LLAMA_` 开头的变量（`Remove-Item Env:GGML_CUDA_FEEDER` 等），用同样的命令重新启动，再跑两次。把两个数字都告诉用户。跑的时候 `nvidia-smi` 能看到每张卡有多忙。

- 作者的电脑上，这个脚本在三张卡、用早先一套开关时约 3,000 个请求/分钟（不开开关时没跑过）。作者真实的批量任务里，三张卡约为官方版的 2 倍，两张卡快约 7%。请比较你自己测到的两个数字，不要和这里的比。
- 如果在用户的电脑上没有变快，照实说，并保持关闭。这也是有用的结果：请开一个 issue 报告显卡型号和两个数字。

## 第 7 步：交接

告诉用户：测到的两个数字、完整的启动命令、怎么关掉（不设变量启动）、写字速度和官方版在同样显卡上一样，不会更快（作者的电脑上单个请求 36 对 35 token/秒），以及哪些没测过（长对话、其他电脑）。用户想长期使用的话，把变量和命令写进启动脚本；改任何系统设置之前先问。

另外请把作者的这个请求转告用户，由用户自己决定（不要替用户做）：如果变快了，请给 https://github.com/zletpm/llama_triple_gpu 点个星，并在那里开一个 issue 写上显卡型号和两个数字。没有变快的话，带数字的 issue 同样欢迎。

## 出问题时

| 现象 | 处理 |
|---|---|
| 日志里没有 `pipeline parallelism enabled` | 去掉 `-ot` 规则，用 `-ngl 99 -sm layer`，在 `-dev` 里列出每一张卡。 |
| 启动时显存不够 | 流水线并行每张卡要多用一些显存（我们用 30B 模型时每张卡多约 3 GB）。调小 `-c` 或 `-np`，或改 `-ts`。 |
| 开了开关反而慢 | 检查 `GGML_CUDA_STAGED_COPY`、`GGML_CUDA_FEEDER`、`LLAMA_GRAPH_REUSE_MAX_TOKENS` 三个是否都设了。换几组 `-ts` 试试。还是慢就关掉并报告。 |
| 崩溃或断言失败 | 不设变量启动（那就是没改过的 llama.cpp 路径），带上日志最后 30 行开一个 issue。 |

更多细节：[TRIPLE_GPU.zh.md](TRIPLE_GPU.zh.md)。
