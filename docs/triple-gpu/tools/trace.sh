# trace.sh <name> <count> -- <options of run-example.ps1>
n=$1; c=$2; shift 3; powershell -NoProfile -File '<TOOLS_DIR>/run-example.ps1' -Stop >/dev/null; sleep 1; cd '<LOG_DIR>'; export GGML_CUDA_TIMELINE="<LOG_DIR>\\trace\\$n.csv"
powershell -NoProfile -File '<TOOLS_DIR>/run-example.ps1' -Bin ${BIN:-ours-staged} "$@" | tail -1; rm -f trace/$n.jsonl; python -X utf8 '<TOOLS_DIR>/judge.py' '<items.jsonl>' trace/$n.jsonl --limit $c; python '<TOOLS_DIR>/timeline.py' trace/$n.csv
