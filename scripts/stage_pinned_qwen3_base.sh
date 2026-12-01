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

declare -A expected_sha256=(
  [config.json]=660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd
  [generation_config.json]=2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2
  [merges.txt]=8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5
  [model.safetensors]=f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b
  [tokenizer.json]=aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
  [tokenizer_config.json]=d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101
  [vocab.json]=ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910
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

for name in "${files[@]}"; do
  echo "${expected_sha256[${name}]}  ${DESTINATION}/${name}"
done | sha256sum --check
printf '%s\n' "${REVISION}" > "${DESTINATION}/PINNED_REVISION.tmp"
mv "${DESTINATION}/PINNED_REVISION.tmp" "${DESTINATION}/PINNED_REVISION"
printf '%s\n' \
  "revision=${REVISION}" \
  "source=hf-mirror.com/Qwen/Qwen3-0.6B" \
  "resolved_snapshot=https://hf-mirror.com/Qwen/Qwen3-0.6B/resolve/${REVISION}" \
  > "${DESTINATION}/SOURCE.txt"
(
  cd "${DESTINATION}"
  sha256sum "${files[@]}" > SHA256SUMS.tmp
  mv SHA256SUMS.tmp SHA256SUMS
)
echo "Pinned snapshot verified at ${DESTINATION}"
