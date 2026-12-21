#!/usr/bin/env bash
# Runs every unit notebook top to bottom, offline (no network, no API key). PASS/FAIL per unit.
# Usage: ./check_all.sh [unit_prefix]   e.g. ./check_all.sh 02
cd "$(dirname "$0")" || exit 1
unset GENAI_LIVE
fail=0
for nb in ${1:-}*/[0-9][0-9]_*.ipynb; do
  [ -e "$nb" ] || continue
  dir=$(dirname "$nb"); name=$(basename "$nb")
  if (cd "$dir" && jupyter nbconvert --to notebook --execute --stdout --ExecutePreprocessor.timeout=300 "$name" >/dev/null 2>/tmp/genai_check.err); then
    echo "PASS  $dir"
  else
    echo "FAIL  $dir"; sed 's/^/      /' /tmp/genai_check.err | tail -5; fail=1
  fi
done
exit $fail
