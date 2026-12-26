# Example: Muse Glimmer 1.5 30B (NVFP4) on llama-server for one-letter judging, 3 GPUs, local only (127.0.0.1).
# powershell -NoProfile -File run-example.ps1          starts it in the background and waits until it answers
# powershell -NoProfile -File run-example.ps1 -Stop    stops it (only the server this script started)
# Fill in the <...> placeholders first. -Dev / -Ts depend on your cards; check the order with nvidia-smi.
# <CHAT_TEMPLATE.jinja> = a copy of the model's template with: effort default low, "max" accepted as xhigh, no current date
# (a date change breaks the prompt cache). It is not part of this folder.
# -ot no_such_tensor_name=CUDA1 matches nothing; any -ot rule turns llama.cpp's pipeline parallelism off.
param([int]$Port = 8090, [int]$Np = 64, [int]$Ctx = 262144, [int]$Batch = 16384, [int]$Lv = 3, [int]$Ub = 512, [string]$Dev = 'CUDA0,CUDA1,CUDA2', [string]$Ts = '15,17,21', [switch]$Par, [switch]$TwoCards, [string]$More = '-ctxcp 0 --swa-full', [string]$Bin = 'ours-staged', [switch]$Stop, [switch]$KeepPage)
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
# default: this branch, 3 GPUs, one feeding thread per device after the first. -TwoCards: official build on CUDA1 + CUDA2
if ($TwoCards) { $Bin = 'official-b13517'; $Dev = 'CUDA1,CUDA2'; $Ts = '25,28'; $Par = $false }
elseif ($Bin -like 'ours*') { $Par = $true; $env:GGML_CUDA_FEEDER = '1'; $env:GGML_CUDA_STAGED_COPY = '1'; $env:LLAMA_GRAPH_REUSE_DISABLE = '1' }
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$a = "-m <MODEL.gguf> --alias muse-glimmer-1.5-30b --load-mode dio -ngl 99 -sm layer -dev $Dev -ts $Ts $(if (-not $Par) {'-ot no_such_tensor_name=CUDA1'}) --fit off -fa on " +
  "-ctk q8_0 -ctv q8_0 -c $Ctx -np $Np --kv-unified -ub $Ub -b $Batch -t 8 --host 127.0.0.1 --port $Port --cache-ram 0 $More " +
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
