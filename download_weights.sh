#!/usr/bin/env bash
# Download externally supplied model files only when explicitly invoked.
set -euo pipefail
dest=${1:?Usage: bash download_weights.sh /path/to/weights}
list=$(realpath "$(dirname "$0")/weights.sha256")
mkdir -p "$dest/segformer" "$dest/checkpoints"
cd "$dest"
seg=https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/resolve/489d5cd81a0b59fab9b7ea758d3548ebe99677da
while read -r hash path; do
  case "$path" in
    segformer/*) url="$seg/${path##*/}" ;;
    checkpoints/loftr_outdoor.ckpt) url=https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt ;;
    checkpoints/roma_outdoor.pth) url=https://github.com/Parskatt/storage/releases/download/roma/roma_outdoor.pth ;;
    checkpoints/dinov2_vitl14_pretrain.pth) url=https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth ;;
    depth_anything_v2_vitl.pth) url=https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth ;;
    *) exit 2 ;;
  esac
  if [[ ! -e "$path" ]]; then
    tmp=$(mktemp "$path.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    curl --fail --location --retry 3 --output "$tmp" "$url"
    printf '%s  %s\n' "$hash" "$tmp" | sha256sum -c -
    mv -n "$tmp" "$path"
    trap - EXIT
  fi
  printf '%s  %s\n' "$hash" "$path" | sha256sum -c -
done < "$list"
