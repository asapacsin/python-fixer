#!/usr/bin/env bash
# Download the exact Qwen3-0.6B base snapshot to persistent storage.
set -euo pipefail

REVISION="c1899de289a04d12100db370d81485cdf75e47ca"
DESTINATION="${1:-/.platform/state/models/qwen3-0.6b-c1899de}"
BASE_URL="https://hf-mirror.com/Qwen/Qwen3-0.6B/resolve/${REVISION}"
mkdir -p "${DESTINATION}"

files=(
  config.json
  generation_config.json
  merges.txt
  model.safetensors
  tokenizer.json
  tokenizer_config.json
  vocab.json
)

for name in "${files[@]}"; do
  output="${DESTINATION}/${name}"
  if [[ -f "${output}" ]]; then
    continue
  fi
  curl --fail --location --retry 3 --retry-all-errors --connect-timeout 10 \
    --max-time 3600 --continue-at - "${BASE_URL}/${name}" \
    --output "${output}.partial"
  test -s "${output}.partial"
  mv "${output}.partial" "${output}"
done

echo "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b  ${DESTINATION}/model.safetensors" | sha256sum --check
echo "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4  ${DESTINATION}/tokenizer.json" | sha256sum --check
printf '%s\n' "${REVISION}" > "${DESTINATION}/PINNED_REVISION"
printf '%s\n' "revision=${REVISION}" "source=hf-mirror.com" > "${DESTINATION}/SOURCE.txt"
echo "Pinned snapshot verified at ${DESTINATION}"
