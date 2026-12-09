#!/usr/bin/env bash
# Score a model on Where2Place in the Halo image, with no rollout server: `transformers serve` answers the 100 questions
# greedily (thinking off) and generate_image_groups.py prices each answer with the pointing term. The score it logs is
# the share of answer points inside the free-space mask, averaged over the questions.
#
# usage: bash scripts/inference/generation/eval_where2place.sh <model id or checkpoint dir> <output dir> [port]
set -euo pipefail
if [ $# -lt 2 ]; then
  echo "usage: bash $0 <model id or checkpoint dir> <output dir> [port]"
  exit 2
fi
model="$1"
if [ -d "$model" ]; then model="$(cd "$model" && pwd)"; fi
mkdir -p "$2"
out="$(cd "$2" && pwd)"
port="${3:-8011}"
cd "$(dirname "$0")/../../.."
run="$(date +%Y%m%d-%H%M%S)"
rows="$out/where2place.parquet"
if [ ! -f "$rows" ]; then
  python scripts/before_training/prepare_where2place.py --output_path "$rows.partial.parquet"
  mv "$rows.partial.parquet" "$rows"
fi
# A server already on the port would answer for another model.
if curl -s --max-time 5 "localhost:$port/health" > /dev/null; then
  echo "port $port is taken; pass a free port as the third argument"
  exit 1
fi

transformers serve "$model" --port "$port" --continuous-batching > "$out/serve-$run.log" 2>&1 &
server=$!
trap 'kill "$server" 2> /dev/null || true' EXIT
# A first run downloads the model before the server answers.
deadline=$((SECONDS + 1200))
until curl -sf --max-time 5 "localhost:$port/health" > /dev/null; do
  kill -0 "$server" 2> /dev/null || { tail -20 "$out/serve-$run.log"; exit 1; }
  [ "$SECONDS" -lt "$deadline" ] || { echo "server is not up after 20 minutes; see $out/serve-$run.log"; exit 1; }
  sleep 2
done
kill -0 "$server" 2> /dev/null || { echo "another process answers on port $port"; exit 1; }

python scripts/inference/generation/generate_image_groups.py \
  --base_url "http://localhost:$port/v1" --model "$model" \
  --dataset "$rows" --output_path "$out/where2place-scored-$run.parquet" \
  --rewards_config scripts/inference/generation/configs/pointing-where2place-rewards.yaml \
  --num_generations 1 --temperature 0 --max_tokens 2048 --max_workers 32 \
  --chat_template_kwargs '{"enable_thinking": false}' 2>&1 | tee "$out/generate-$run.log"
# A failed request or an unscored answer counts as 0 in the score, so such a run is no measurement.
grep -q " 0 failed row(s), 0 unscored completion(s)" "$out/generate-$run.log" ||
  { echo "some rows failed or went unscored; see $out/generate-$run.log"; exit 1; }
