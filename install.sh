#!/usr/bin/env bash
# Install JOPP-3D's Python dependencies into the active conda environment
# (created from environment.yml): PyTorch 1.12.1 with CUDA 11.3 wheels, the
# Mask3D stack used by OpenMask3D (MinkowskiEngine, detectron2, ...), CLIP, SAM
# and the jopp3d package itself.
#
# Set TORCH_CUDA_ARCH_LIST (e.g. "8.6") to compile the CUDA extensions only for
# your GPU; this makes the build much faster.
set -euo pipefail

if [ -z "${CONDA_PREFIX:-}" ]; then
    echo "activate the conda environment first (conda activate jopp3d)" >&2
    exit 1
fi
# Refuse to install into another environment than the active one
PYTHON_BIN="$(command -v python || true)"
if [ "${PYTHON_BIN}" != "${CONDA_PREFIX}/bin/python" ]; then
    echo "python resolves to '${PYTHON_BIN}', not to the active environment (${CONDA_PREFIX}/bin/python)." >&2
    echo "Check your PATH, e.g. run 'conda activate jopp3d' in a fresh shell." >&2
    exit 1
fi
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_HOME="${CONDA_PREFIX}"
PIP=(python -m pip install)

"${PIP[@]}" torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
"${PIP[@]}" ninja==1.10.2.3

# Mask3D (third_party/mask3d) and its dependencies, as installed by OpenMask3D
"${PIP[@]}" pytorch-lightning==1.7.2 fire==0.5.0 imageio==2.35.1 tqdm==4.64.1 wandb==0.13.2 \
    sentry-sdk==2.18.0 python-dotenv==0.21.0 pyviz3d==0.2.32 scipy==1.9.3 plyfile==0.7.4 \
    scikit-learn==1.2.0 scikit-image==0.21.0 trimesh==3.17.1 loguru==0.6.0 albumentations==1.3.0 \
    volumentations==0.1.8   # wandb 0.13.2 needs sentry-sdk < 3
"${PIP[@]}" antlr4-python3-runtime==4.8 black==21.4b2 omegaconf==2.0.6 hydra-core==1.0.5 --no-deps
"${PIP[@]}" "git+https://github.com/facebookresearch/detectron2.git@710e7795d0eeadf9def0e7ef957eea13532e34cf" --no-deps
"${PIP[@]}" pynvml==11.4.1 gpustat==1.0.0 tabulate==0.9.0 pytest==7.2.0 tensorboardx==2.5.1 yapf==0.32.0 \
    termcolor==2.1.1 addict==2.4.0 blessed==1.19.1 gorilla-core==0.2.7.8 matplotlib==3.7.2 \
    h5py==3.7.0 transforms3d==0.4.1 open3d==0.16.0 torchmetrics==0.11.0 \
    setuptools==68.0.0 fvcore==0.1.5.post20221221 cloudpickle==2.1.0 Pillow==9.3.0
# pycocotools 2.0.6 has no wheel for Python 3.8 and does not compile with Cython >= 3.1
"${PIP[@]}" numpy==1.24.4 cython==3.0.11
"${PIP[@]}" --no-build-isolation pycocotools==2.0.6
"${PIP[@]}" torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-1.12.1+cu113.html

# MinkowskiEngine, built against the conda OpenBLAS
ME_SRC="$(mktemp -d)"
git clone --depth 1 https://github.com/NVIDIA/MinkowskiEngine.git "${ME_SRC}"
(cd "${ME_SRC}" && python setup.py install --blas_include_dirs="${CONDA_PREFIX}/include" --blas=openblas)
rm -rf -- "${ME_SRC:?}"

# pointnet2 ops used by Mask3D
"${PIP[@]}" --no-build-isolation "${REPO}/third_party/mask3d/third_party/pointnet2"

# CLIP and Segment Anything
"${PIP[@]}" "git+https://github.com/openai/CLIP.git@a9b1bf5920416aaeaec965c25dd9e8f98c864f16" --no-deps
"${PIP[@]}" "git+https://github.com/facebookresearch/segment-anything.git@6fdee8f2727f4506cfbbe553e23b895e27956588" --no-deps
"${PIP[@]}" ftfy==6.1.1 regex==2023.10.3

# JOPP-3D
"${PIP[@]}" pandas==2.0.3 opencv-python-headless==4.10.0.84 natsort==8.4.0
"${PIP[@]}" -e "${REPO}" --no-deps

python -c "import torch, MinkowskiEngine, open3d.ml.torch, clip, segment_anything, pointnet2, jopp3d; \
print('JOPP-3D environment ready: torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
