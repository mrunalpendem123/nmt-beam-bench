#!/usr/bin/env bash
# Current tetherto/qvac main (src/main) against the PR (src/final): quality on all sentences, then interleaved timing.
# usage: versus.sh GGML_DIR MODEL OUT_DIR [N_TIME=200] [ROUNDS=3] [N_QUALITY=1012]
set -euo pipefail
GGML_DIR=$1; MODEL=$2; OUT=$3; N=${4:-200}; ROUNDS=${5:-3}; QN=${6:-1012}
ROOT=$(cd "$(dirname "$0")" && pwd)
IN=$ROOT/data/eng_Latn.devtest; REF=$ROOT/data/hin_Deva.devtest
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
JOBS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
for v in main final; do
  cmake -S "$ROOT" -B "$ROOT/build-$v" -DGGML_DIR="$GGML_DIR" -DNMT_SRC="$ROOT/src/$v" >/dev/null
  cmake --build "$ROOT/build-$v" --target nmtbench2 -j "$JOBS" > "$ROOT/build-$v.log" 2>&1 || { grep -iE "error" "$ROOT/build-$v.log" | head -40; exit 1; }
  if [ -f "$ROOT/build-$v/nmtbench2.exe" ]; then cp "$ROOT/build-$v/nmtbench2.exe" "$ROOT/bin-$v.exe"; else cp "$ROOT/build-$v/nmtbench2" "$ROOT/bin-$v"; fi
done
S=$OUT/summary.md
{ echo "# Machine"; uname -a; (lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)") || sysctl -n machdep.cpu.brand_string hw.ncpu 2>/dev/null || true; echo; } > "$S"
for B in 4 1; do
  echo "## Quality, beam $B, $QN sentences" >> "$S"
  for v in main final; do "$ROOT/bin-$v" "$MODEL" "$IN" "$OUT/q$B-$v.txt" 0 $B $QN 2>&1 | grep RESULT | sed "s/^/$v: /" >> "$S"; done
  "${PYTHON:-python3}" "$ROOT/score.py" "$REF" "$OUT/q$B-main.txt" "$OUT/q$B-final.txt" | grep -v "first diff\|A:\|B:" >> "$S"
  echo >> "$S"
done
echo "## Time ($N sentences per run, $ROUNDS interleaved rounds)" >> "$S"
for r in $(seq 1 "$ROUNDS"); do for B in 4 1; do for v in main final; do
  echo "r$r beam=$B $v: $("$ROOT/bin-$v" "$MODEL" "$IN" "$OUT/t.txt" 0 $B $N 2>&1 | grep RESULT)" >> "$S"
done; done; done
cat "$S"
