# bench.sh <name> <unused> <count> [judge options] -- <options of run-example.ps1>   (BIN=official-b13517, ours-staged or ours-lanes; not set = the default of run-example.ps1; KEEP=1: server stays as it is)
n=$1; c=$2; k=$3; shift 3; J=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do J+=("$1"); shift; done; shift
if [ -z "$KEEP" ]; then powershell -NoProfile -File '<TOOLS_DIR>/run-example.ps1' -Stop >/dev/null; sleep 1; powershell -NoProfile -File '<TOOLS_DIR>/run-example.ps1' ${BIN:+-Bin $BIN} "$@" | tail -1; fi
O='<LOG_DIR>'/np/$n.jsonl; rm -f $O; (sleep 12; nvidia-smi --query-gpu=index,memory.used,power.draw,utilization.gpu --format=csv,noheader | tail -3 | tr '\n' '|'; echo) & python -X utf8 '<TOOLS_DIR>/judge.py' '<items.jsonl>' $O --limit $k "${J[@]}"; wait
