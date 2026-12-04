#!/bin/zsh
# Record the routing traces fit_guess.py fits and scores the fitted
# next-layer guess on. See README.md in this directory.
#
# Usage: Scripts/next-layer-guess/collect_traces.sh <model.gturbo> <out-dir>
#
# Training: the seven built-in app prompts (app-prompts.json), 400 new tokens
# each. Held-out test: the three real-generation-v1 benchmark prompts with
# their benchmark seeds, 1024 new tokens each. One CLI process at a time.
# A finished trace directory gets a `done` file and is skipped on a rerun.
# Traced timings are not benchmark figures: the trace waits for every layer.
set -eu
model=${1:?usage: collect_traces.sh <model.gturbo> <out-dir>}
out=${2:?usage: collect_traces.sh <model.gturbo> <out-dir>}
repo=${0:A:h:h:h}
cli=$repo/.build/release/TurboFieldfareCLI
min_free_gib=3
[[ -x $cli ]] || { print -u2 "build first: swift build -c release"; exit 1; }
mkdir -p $out/messages

# One messages file per app prompt.
python3 - $repo/Sources/TurboFieldfareApp/Core/Resources/app-prompts.json $out/messages <<'PY'
import json, os, sys
for item in json.load(open(sys.argv[1])):
    path = os.path.join(sys.argv[2], item["id"] + ".json")
    json.dump([{"role": "user", "content": item["prompt"]}], open(path, "w"))
PY

run() {  # name messages-file seed max-new
  local name=$1 messages=$2 seed=$3 max_new=$4
  [[ -f $out/$name/done ]] && return 0
  local free_gib=$(( $(df -k $out | awk 'NR==2 {print $4}') / 1024 / 1024 ))
  if (( free_gib < min_free_gib )); then
    print -u2 "stopping: ${free_gib} GiB free, under ${min_free_gib} GiB"; exit 1
  fi
  rm -rf $out/$name
  TURBO_FIELDFARE_ROUTING_TRACE=$out/$name $cli --model $model \
    --messages-file $messages --max-new $max_new --max-context 4096 \
    --temperature 0.2 --top-k 64 --top-p 0.95 --seed $seed \
    > $out/$name.stdout 2> $out/$name.stderr
  touch $out/$name/done
  print "$name done $(date +%H:%M:%S)"
}

seed=20261001
for p in paris fibonacci fieldfare cosine-similarity recommendation-systems \
         matrix-multiplication metal-matmul; do
  seed=$((seed + 1))
  run train-$p $out/messages/$p.json $seed 400
done
for case_seed in short-explanation:20260721 medium-review:20260722 long-synthesis:20260723; do
  case_id=${case_seed%%:*}
  run test-$case_id $repo/docs/benchmark-prompts/real-generation-v1/$case_id.json \
    ${case_seed##*:} 1024
done
