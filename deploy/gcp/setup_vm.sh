#!/usr/bin/env bash
# One-time setup for a GCP GPU VM (tested target: g2-standard-* with an
# NVIDIA L4, Ubuntu 22.04/24.04 or Debian 12). Safe to re-run.
#
#   bash deploy/gcp/setup_vm.sh
#
# Installs: NVIDIA driver (if missing), Docker Engine + compose plugin,
# NVIDIA Container Toolkit, git-lfs. If the driver had to be installed the
# script asks you to reboot and run it again.

set -euo pipefail

log() { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }

# ---------------------------------------------------------------------------
# 1. NVIDIA driver
# ---------------------------------------------------------------------------
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    log "NVIDIA driver present"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
else
    if [ -x /opt/deeplearning/install-driver.sh ]; then
        # Google Deep Learning VM images ship their own installer.
        log "Installing NVIDIA driver (Deep Learning VM installer)"
        sudo /opt/deeplearning/install-driver.sh
    else
        # Google's documented installer for Compute Engine GPU VMs.
        log "Installing NVIDIA driver (Google cuda_installer)"
        curl -fsSL -o /tmp/cuda_installer.pyz \
            https://storage.googleapis.com/compute-gpu-installation-us/installer/latest/cuda_installer.pyz
        sudo python3 /tmp/cuda_installer.pyz install_driver
    fi

    if ! nvidia-smi >/dev/null 2>&1; then
        log "Driver installed. Reboot (sudo reboot), then run this script again."
        exit 0
    fi
fi

# ---------------------------------------------------------------------------
# 2. Docker Engine + compose plugin
# ---------------------------------------------------------------------------
if ! command -v docker >/dev/null 2>&1; then
    log "Installing Docker"
    curl -fsSL https://get.docker.com | sudo sh
fi
sudo usermod -aG docker "$USER" || true

# ---------------------------------------------------------------------------
# 3. NVIDIA Container Toolkit (lets containers see the GPU)
# ---------------------------------------------------------------------------
if ! command -v nvidia-ctk >/dev/null 2>&1; then
    log "Installing NVIDIA Container Toolkit"
    # Minimal cloud images (e.g. Debian 13) ship without gpg.
    command -v gpg >/dev/null 2>&1 || sudo apt-get install -y gnupg
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    sudo apt-get update
    sudo apt-get install -y nvidia-container-toolkit
fi
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# ---------------------------------------------------------------------------
# 4. git-lfs (the chunked corpora are stored with Git LFS)
# ---------------------------------------------------------------------------
if ! command -v git-lfs >/dev/null 2>&1; then
    log "Installing git-lfs"
    sudo apt-get install -y git-lfs
fi
git lfs install

# ---------------------------------------------------------------------------
# 5. Smoke test: GPU visible inside a container
# ---------------------------------------------------------------------------
log "Checking GPU access from Docker"
sudo docker run --rm --gpus all ubuntu nvidia-smi -L

log "Done. Log out and back in (for the docker group), then follow
     'Deploying on GCP' in README.md."
