#!/usr/bin/env bash
# V4 Golden AMI Provisioner for Ephemeral AWS EC2 GPU Workers (`ap-northeast-2` Seoul).
#
# Supported Base AMIs (resolved dynamically via AWS SSM Parameter Store — NO deprecated Single CUDA AMI):
#   --os al2023   (Default) Deep Learning Base OSS Nvidia Driver GPU AMI (Amazon Linux 2023)
#   --os ubuntu22 (Fallback) Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)
#
# Pre-bakes (~45s boot-to-GPU on subsequent Spot launches):
#   1. NVENC-enabled `ffmpeg` (verified against `h264_nvenc`)
#   2. Tailscale WireGuard client (ephemeral node mode)
#   3. `/usr/local/bin/mount-nvme-scratch.sh` (auto-mounts 225-450 GB ephemeral NVMe at `/mnt/nvme_scratch`)
#   4. Lean `face_pipeline[colab]` + `boto3` + `onnxruntime-gpu` in `/opt/face-pipeline-venv`
#   5. Isolated Micromamba `dfl` env (`python=3.10`, `tensorflow[and-cuda]==2.15.1`, `numpy<2.0`, `onnx==1.16.2`) + `iperov/DeepFaceLab`
#   6. Isolated Micromamba `voice` env (`python=3.10`, `torch==2.3.1+cu121`, `audio-separator[gpu]`, `speechbrain`, `Applio` RVC v2, `seed-vc`)

set -euo pipefail

OS_TARGET="al2023"
REPO_GIT_URL="${REPO_GIT_URL:-https://github.com/WanDayMore/face-detection.git}"
DFL_GIT_URL="https://github.com/iperov/DeepFaceLab.git"
APPLIO_GIT_URL="https://github.com/IAHispano/Applio.git"
SEED_VC_GIT_URL="https://github.com/Plachtaa/seed-vc.git"
OPT_DIR="/opt/face-pipeline"
REPO_DIR="${OPT_DIR}/face-detection"
DFL_REPO_DIR="${OPT_DIR}/DeepFaceLab"
APPLIO_REPO_DIR="${OPT_DIR}/Applio"
SEED_VC_REPO_DIR="${OPT_DIR}/seed-vc"
MAIN_VENV="${OPT_DIR}/venv"
MAMBA_ROOT="${OPT_DIR}/micromamba"
DFL_PYTHON="${MAMBA_ROOT}/envs/dfl/bin/python"
VOICE_PYTHON="${MAMBA_ROOT}/envs/voice/bin/python"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --os) OS_TARGET="$2"; shift 2 ;;
    --repo) REPO_GIT_URL="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

echo "=== [1/7] Installing OS prerequisites & Tailscale (${OS_TARGET}) ==="
if [[ "${OS_TARGET}" == "ubuntu22" ]]; then
  sudo apt-get update -y
  sudo apt-get install -y --no-install-recommends \
    git curl wget tar bzip2 xz-utils ca-certificates nvme-cli xfsprogs \
    python3 python3-venv python3-pip ffmpeg
  curl -fsSL https://tailscale.com/install.sh | sudo sh
else
  sudo dnf install -y --allowerasing \
    git tar bzip2 xz nvme-cli xfsprogs gcc gcc-c++ \
    python3.11 python3.11-pip python3.11-devel mesa-libGL
  # Amazon Linux 2023 dnf does not bundle NVENC ffmpeg; install BtbN GPL/NVENC static build linked to DLAMI libnvidia-encode
  FFMPEG_URL="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz"
  curl -fsSL "${FFMPEG_URL}" -o /tmp/ffmpeg-btbn.tar.xz
  mkdir -p /tmp/ffmpeg-btbn
  tar -xJf /tmp/ffmpeg-btbn.tar.xz -C /tmp/ffmpeg-btbn --strip-components=1
  sudo install -m 0755 /tmp/ffmpeg-btbn/bin/ffmpeg /usr/local/bin/ffmpeg
  sudo install -m 0755 /tmp/ffmpeg-btbn/bin/ffprobe /usr/local/bin/ffprobe
  rm -rf /tmp/ffmpeg-btbn /tmp/ffmpeg-btbn.tar.xz
  curl -fsSL https://tailscale.com/install.sh | sudo sh
fi

sudo systemctl enable tailscaled || true

echo "=== [2/7] Verifying FFmpeg NVENC support ==="
ffmpeg -hide_banner -encoders | grep -q "h264_nvenc" && echo "FFmpeg h264_nvenc: OK"

echo "=== [3/7] Installing local NVMe ephemeral instance-store mount helper ==="
sudo tee /usr/local/bin/mount-nvme-scratch.sh >/dev/null <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
MOUNT_POINT="/mnt/nvme_scratch"
mkdir -p "${MOUNT_POINT}"
if mountpoint -q "${MOUNT_POINT}"; then
  exit 0
fi
# Find unmounted Amazon EC2 NVMe Instance Storage device (225-450 GB on g6/g5/g4dn)
DEV=""
for candidate in /dev/nvme1n1 /dev/nvme2n1; do
  if [[ -b "${candidate}" ]] && ! lsblk -no MOUNTPOINT "${candidate}" | grep -q "/"; then
    DEV="${candidate}"
    break
  fi
done
if [[ -n "${DEV}" ]]; then
  if ! blkid "${DEV}" >/dev/null 2>&1; then
    mkfs.xfs -f "${DEV}"
  fi
  mount -o noatime,discard "${DEV}" "${MOUNT_POINT}"
  chmod 0777 "${MOUNT_POINT}"
  echo "Mounted local NVMe ${DEV} -> ${MOUNT_POINT}"
else
  chmod 0777 "${MOUNT_POINT}"
  echo "No extra NVMe instance store found; using root volume at ${MOUNT_POINT}"
fi
EOF
sudo chmod 0755 /usr/local/bin/mount-nvme-scratch.sh

echo "=== [4/7] Cloning face-detection & installing lean main venv (ONNX-GPU + MediaPipe + boto3) ==="
sudo mkdir -p "${OPT_DIR}"
sudo chown -R "$(id -u):$(id -g)" "${OPT_DIR}"
if [[ -d "${REPO_DIR}/.git" ]]; then
  git -C "${REPO_DIR}" fetch origin && git -C "${REPO_DIR}" reset --hard origin/main
else
  git clone --depth 1 "${REPO_GIT_URL}" "${REPO_DIR}"
fi

PY_BIN="$(command -v python3.11 || command -v python3)"
"${PY_BIN}" -m venv "${MAIN_VENV}"
"${MAIN_VENV}/bin/pip" install --upgrade pip wheel cython
"${MAIN_VENV}/bin/pip" install --prefer-binary -e "${REPO_DIR}[colab]"
# Prevent CPU onnxruntime pulled by insightface from shadowing onnxruntime-gpu, and bundle CUDA 12 / cuDNN 9 runtime wheels
"${MAIN_VENV}/bin/pip" uninstall -y onnxruntime || true
"${MAIN_VENV}/bin/pip" install --prefer-binary --force-reinstall --no-deps onnxruntime-gpu
"${MAIN_VENV}/bin/pip" install --prefer-binary \
  nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12 \
  nvidia-curand-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12
for libdir in "${MAIN_VENV}"/lib*/python*/site-packages/nvidia/*/lib; do
  if [[ -d "${libdir}" ]]; then
    for f in "${libdir}"/lib*.so.[0-9]*; do
      [[ -e "${f}" ]] || continue
      base="${f%%.so.*}.so"
      [[ -e "${base}" ]] || ln -sf "$(basename "${f}")" "${base}"
    done
  fi
done

echo "=== [5/7] Provisioning isolated Micromamba 'dfl' env (Python 3.10 + TF 2.15.1 CUDA + onnx==1.16.2) ==="
mkdir -p "${MAMBA_ROOT}"
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "${MAMBA_ROOT}" bin/micromamba
"${MAMBA_ROOT}/bin/micromamba" create -y -r "${MAMBA_ROOT}" -n dfl python=3.10 pip -c conda-forge
"${DFL_PYTHON}" -m pip install --prefer-binary \
  "tensorflow[and-cuda]==2.15.1" \
  "numpy>=1.24,<2.0" \
  "numexpr>=2.8" \
  "opencv-python-headless>=4.8,<4.12" \
  "scipy>=1.11,<1.14" \
  "h5py>=3.10" \
  "scikit-image>=0.22" \
  "ffmpeg-python" \
  "colorama" \
  "tqdm" \
  "onnx==1.16.2" \
  "tf2onnx>=1.16"

if [[ ! -d "${DFL_REPO_DIR}/.git" ]]; then
  git clone --depth 1 "${DFL_GIT_URL}" "${DFL_REPO_DIR}"
fi

echo "=== [5b/7] Provisioning isolated Micromamba 'voice' env (V5 PyTorch CUDA + BS-RoFormer + Applio RVC v2 + Seed-VC) ==="
"${MAMBA_ROOT}/bin/micromamba" create -y -r "${MAMBA_ROOT}" -n voice python=3.10 pip -c conda-forge
"${VOICE_PYTHON}" -m pip install --prefer-binary --index-url https://download.pytorch.org/whl/cu121 \
  "torch==2.3.1" "torchaudio==2.3.1"
"${VOICE_PYTHON}" -m pip install --prefer-binary \
  "numpy>=1.24,<2.0" "scipy>=1.11,<1.14" soundfile librosa faiss-cpu \
  "audio-separator[gpu]" "speechbrain>=1.0" scikit-learn huggingface_hub einops pyyaml tqdm
if [[ ! -d "${APPLIO_REPO_DIR}/.git" ]]; then
  git clone --depth 1 "${APPLIO_GIT_URL}" "${APPLIO_REPO_DIR}"
  [[ -f "${APPLIO_REPO_DIR}/requirements.txt" ]] && "${VOICE_PYTHON}" -m pip install --prefer-binary -r "${APPLIO_REPO_DIR}/requirements.txt" || true
fi
if [[ ! -d "${SEED_VC_REPO_DIR}/.git" ]]; then
  git clone --depth 1 "${SEED_VC_GIT_URL}" "${SEED_VC_REPO_DIR}"
  [[ -f "${SEED_VC_REPO_DIR}/requirements.txt" ]] && "${VOICE_PYTHON}" -m pip install --prefer-binary -r "${SEED_VC_REPO_DIR}/requirements.txt" || true
fi

echo "=== [6/7] Running smoke import checks for all isolated environments ==="
"${MAIN_VENV}/bin/python" -c "import boto3, mediapipe, ml_dtypes, onnxruntime as ort, face_pipeline; assert hasattr(ml_dtypes, 'float4_e2m1fn'); print('Main venv OK | ORT:', ort.get_available_providers())"
"${DFL_PYTHON}" -c "import numpy, numexpr, onnx, tf2onnx, tensorflow as tf; print('DFL env OK | TF:', tf.__version__, '| GPUs:', tf.config.list_physical_devices('GPU'), '| onnx:', onnx.__version__, '| numpy:', numpy.__version__)"
"${VOICE_PYTHON}" -c "import torch, torchaudio, faiss, speechbrain; print('Voice env OK | Torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"

echo "=== [7/7] Cleaning caches before AMI snapshot ==="
"${MAIN_VENV}/bin/pip" cache purge || true
"${DFL_PYTHON}" -m pip cache purge || true
"${VOICE_PYTHON}" -m pip cache purge || true
rm -rf /tmp/* ~/.cache/pip

echo "Golden AMI provisioning complete. Ready for ec2:CreateImage!"
