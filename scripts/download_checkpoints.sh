#!/usr/bin/env bash
# Download the checkpoints JOPP-3D uses into ./checkpoints (or the directory given as $1).
#   sam_vit_h_4b8939.pth             Segment Anything ViT-H (semantic alignment, JOPP-3D(f) proposals)
#   area5_scannet_pretrained.ckpt    Mask3D for S3DIS Area 5, pre-trained on ScanNet (only for running Mask3D locally)
# CLIP ViT-L/14@336px is downloaded automatically on first use.
set -euo pipefail
DIR="${1:-checkpoints}"
mkdir -p "${DIR}"

fetch() {
    if [ -f "${DIR}/$2" ]; then
        echo "${DIR}/$2 exists, skipped"
    else
        curl -L --fail -o "${DIR}/$2.part" "$1" && mv "${DIR}/$2.part" "${DIR}/$2"
    fi
}

fetch https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth sam_vit_h_4b8939.pth
fetch https://omnomnom.vision.rwth-aachen.de/data/mask3d/checkpoints/s3dis/scannet_pretrained/area5_scannet_pretrained.ckpt \
      area5_scannet_pretrained.ckpt
