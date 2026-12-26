# Example: the authors' start script. Muse Glimmer 1.5 30B (NVFP4) on llama-server, 3 GPUs, local only (127.0.0.1).
# powershell -NoProfile -File run-example.ps1          batch jobs only; starts in the background and waits until it answers
# powershell -NoProfile -File run-example.ps1 -Draft   also loads the DFlash draft model for chat on the first 3 slots
# powershell -NoProfile -File run-example.ps1 -Stop    stops it (only the server this script started)
# -Draft also sets: a 40 GB RAM prompt cache for the chat slots, 5 draft tokens per step, the draft model reads only the last
# 4,096 tokens of a long prompt, one draft decode for all writing chats; -Mmproj <file> loads the image head.
# -Aliases: model names that are sent back as asked (for clients such as Claude Code). '' = off.
# These settings (64 slots, 490,000 context, -ts 16,19,18, 3 draft slots) fit the authors' cards. They are not defaults.
# Fill in the <...> placeholders first. -Dev / -Ts depend on your cards; check the order with nvidia-smi.
# -Bin is the folder under <LLAMA_DIR>\bin: 'ours-lanes' = this branch (the full set of switches is set only for this name),
# 'official-b13517' = the official build.
# <CHAT_TEMPLATE.jinja> = a copy of the model's template with: effort default low, "max" accepted as xhigh, no current date
# (a date change breaks the prompt cache). It is not part of this folder.
# -ot no_such_tensor_name=CUDA1 matches nothing; any -ot rule turns llama.cpp's pipeline parallelism off.
param([int]$Port = 8090, [int]$Np = 64, [int]$Ctx = 490000, [int]$Batch = 16384, [int]$Lv = 3, [int]$Ub = 512, [string]$Dev = 'CUDA0,CUDA1,CUDA2', [string]$Ts = '16,19,18', [switch]$Par, [switch]$TwoCards, [switch]$Draft, [int]$DraftSlots = 3, [int]$DraftMax = 5, [int]$DraftTail = 4096, [int]$ReaderChunk = 128, [int]$MergeInject = 1, [int]$CacheRam = 40000, [string]$Mmproj = '', [string]$Aliases = 'claude-opus-5-5,claude-sonnet-5-5,claude-haiku-5-5,claude-fable-5-2', [int]$Copies = 4, [string]$Kv = 'q8_0', [string]$DraftDev = 'CUDA0', [int]$Mix = 1024, [string]$Unset = '', [string]$More = '-ctxcp 0 --swa-full', [string]$Bin = 'ours-lanes', [int]$Lanes = 4, [switch]$Stop, [switch]$KeepPage)
$M = '<TEMPLATE_DIR>'; $logs = '<LOG_DIR>'; $pidFile = "$logs\muse-server.pid"; $log = "$logs\muse-server.log"
if ($Stop) {
  $id = [int](Get-Content $pidFile); $p = Get-Process -Id $id -ErrorAction SilentlyContinue
  if (-not $KeepPage) { Get-CimInstance Win32_Process -Filter "Name='pythonw.exe'" | Where-Object { $_.CommandLine -like '*\<WEB_PAGE_SCRIPT.py>*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Confirm:$false } }
  if ($p -and $p.ProcessName -eq 'llama-server') { Stop-Process -Id $id -Confirm:$false; "stopped $id" } else { "not running" }
  exit 0
}
if (Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue) { "port $Port is in use - nothing started"; exit 1 }
New-Item -ItemType Directory -Force $logs | Out-Null
if (Test-Path $log) { Move-Item $log ("$logs\muse-server-{0:yyyyMMdd-HHmmss}.log" -f (Get-Item $log).LastWriteTime) }
# ours-lanes: the graph is reused for steps up to 64 tokens (writing), not for large steps (reading)
# default: this branch, 3 GPUs. -TwoCards: official build on CUDA1 + CUDA2
if ($TwoCards) { $Bin = 'official-b13517'; $Dev = 'CUDA1,CUDA2'; $Ts = '25,28'; $Par = $false }
elseif ($Bin -like 'ours*') { $Par = $true; $env:GGML_CUDA_FEEDER = '1'; $env:GGML_CUDA_STAGED_COPY = '1'; $env:LLAMA_GRAPH_REUSE_DISABLE = '1'; if ($Bin -eq 'ours-lanes') { Remove-Item Env:LLAMA_GRAPH_REUSE_DISABLE; $env:LLAMA_GRAPH_REUSE_MAX_TOKENS = '64'; $env:LLAMA_DRAFT_SWA_FULL = '0'; $env:LLAMA_DFLASH_SWA_BOUND = '1'; $env:LLAMA_SERVER_LANES_MIXED = '1'; $env:GGML_SCHED_COPIES = "$Copies"; if ($Draft -and $DraftSlots -gt 0) { $env:LLAMA_DRAFT_SLOTS = "$DraftSlots" }; if ($Mix -gt 0) { $env:LLAMA_SERVER_MIX_BATCH = "$Mix" }; if ($Lanes -gt 1) { $env:LLAMA_SERVER_LANES = "$Lanes" }; $env:GGML_SCHED_INPUTS_FIRST = '1'; if ($ReaderChunk -gt 0) { $env:LLAMA_SERVER_READER_CHUNK = "$ReaderChunk" }; if ($Draft -and $DraftTail -gt 0) { $env:LLAMA_SERVER_DRAFT_TAIL = "$DraftTail" }; if ($Draft -and $MergeInject -gt 0) { $env:LLAMA_DFLASH_MERGE_INJECT = "$MergeInject" }; if ($Aliases) { $env:LLAMA_SERVER_MODEL_ALIASES = $Aliases } } }
foreach ($n in ($Unset -split ',' | Where-Object { $_ })) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }   # -Unset NAME,NAME: tests without one of the switches
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$a = "-m <MODEL.gguf> --alias muse-glimmer-1.5-30b --load-mode dio -ngl 99 -sm layer -dev $Dev -ts $Ts $(if (-not $Par) {'-ot no_such_tensor_name=CUDA1'}) --fit off -fa on " +
  "-ctk $Kv -ctv $Kv -c $Ctx -np $Np --kv-unified -ub $Ub -b $Batch -t 8 --host 127.0.0.1 --port $Port --cache-ram $(if ($Draft) {$CacheRam} else {0}) $(if ($Mmproj) {"--mmproj $Mmproj"}) $More $(if ($Draft) {"--spec-type draft-dflash2 -md <DRAFT.gguf> -ngld 99 -devd $DraftDev --spec-draft-n-max $DraftMax"}) " +
  "--jinja --chat-template-file $M\<CHAT_TEMPLATE.jinja> -lv $Lv --log-file $log"
$p = Start-Process "<LLAMA_DIR>\bin\$Bin\llama-server.exe" -ArgumentList $a -WindowStyle Hidden -PassThru
Set-Content $pidFile $p.Id
for ($i = 0; $i -lt 240; $i++) {
  if ($p.HasExited) { "exited with code $($p.ExitCode), see $log"; exit 1 }
  try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2).status -eq 'ok') {
    "ready: PID $($p.Id), http://127.0.0.1:$Port"; exit 0 } } catch {}
  Start-Sleep -Milliseconds 500
}
"not ready after 2 minutes, see $log"; exit 1
