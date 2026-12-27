#!/usr/bin/env bash
# Usage: azlog.sh <tag> az <args...>   — runs the az command, logs command + stdout/stderr to runs/azure/log/<n>_<tag>.log
set -o pipefail
tag="$1"; shift
dir="$(cd "$(dirname "$0")/../.." && pwd)/runs/azure/log"; mkdir -p "$dir"
n=$(printf "%04d" $(( $(ls "$dir" | wc -l) + 1 )))
f="$dir/${n}_${tag}.log"
{ echo "# $(date -u +%FT%TZ)"; printf '$'; printf ' %q' "$@"; echo; } > "$f"
"$@" > "$f.out" 2> "$f.err"; rc=$?
cat "$f.out" >> "$f"; echo "# stderr:" >> "$f"; cat "$f.err" >> "$f"; echo "# rc=$rc" >> "$f"
cat "$f.out"; cat "$f.err" >&2; rm -f "$f.out" "$f.err"; exit $rc
