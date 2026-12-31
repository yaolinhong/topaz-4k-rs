#!/usr/bin/env bash
set -euo pipefail

# One-click installer for Google Colab (T4 / L4 / A100 GPU) and Ubuntu 22.04/24.04 Linux hosts.
# Installs:
#   1. Minimal native libraries required by Topaz Video AI Linux kernel (zero Python deps)
#   2. Official Topaz Video AI Linux .deb (cached in Google Drive if mounted)
#   3. Single-binary Rust `topaz-4k` (prefers GitHub Release binary, falls back to cargo build)
#   4. `cloudflared` for instant zero-signup HTTPS tunnel to the 4K web workbench

REPO_SLUG="${TOPAZ_4K_REPO:-yaolinhong/topaz-4k-rs}"
TOPAZ_DEB_URL="${TOPAZ_DEB_URL:-https://downloads.topazlabs.com/deploy/TopazVideoAIBeta/5.0.3.0.b/TopazVideoAIBeta_5.0.3.0.b_amd64.deb}"
TOPAZ_DEB_NAME="${TOPAZ_DEB_NAME:-$(basename "$TOPAZ_DEB_URL")}"
BUILD_FROM_SOURCE="${BUILD_FROM_SOURCE:-0}"
INSTALL_CLOUDFLARED="${INSTALL_CLOUDFLARED:-1}"

WORK_ROOT="${TOPAZ_WORK_ROOT:-/content/topaz-4k-work}"
DRIVE_ROOT="/content/drive/MyDrive/topaz-4k"

echo "=== [1/5] Preparing workspace & persistent cache ==="
mkdir -p "$WORK_ROOT" /models /auth

if [ -d "/content/drive/MyDrive" ]; then
  echo "Detected Google Drive mount -> enabling persistent cache at $DRIVE_ROOT"
  mkdir -p "$DRIVE_ROOT/cache" "$DRIVE_ROOT/models" "$DRIVE_ROOT/auth" "$DRIVE_ROOT/outputs"
  CACHE_DIR="$DRIVE_ROOT/cache"
  export TVAI_MODEL_DATA_DIR="$DRIVE_ROOT/models"
  ln -sfn "$DRIVE_ROOT/models" /models_drive
  ln -sfn "$DRIVE_ROOT/outputs" "$WORK_ROOT/.web_outputs"
  if [ -s "$DRIVE_ROOT/auth/auth.tpz" ]; then
    ln -sf "$DRIVE_ROOT/auth/auth.tpz" /auth/auth.tpz
  fi
else
  CACHE_DIR="$WORK_ROOT/cache"
  mkdir -p "$CACHE_DIR" "$WORK_ROOT/.web_outputs"
  export TVAI_MODEL_DATA_DIR="/models"
fi

echo "=== [2/5] Installing minimal Linux runtime libraries ==="
export DEBIAN_FRONTEND=noninteractive
apt-get -qq update
apt-get -qq install -y --no-install-recommends \
  aria2 ca-certificates curl \
  libgomp1 libglib2.0-0 libgl1 libegl1 libx11-6 libxcb1 libxext6 libsm6 \
  libvulkan1 libdrm2 libva2 libva-drm2 libxkbcommon0 libdbus-1-3 \
  libfontconfig1 libfreetype6 libgssapi-krb5-2 libnuma1 libopengl0 \
  libxrender1 libxrandr2 libxi6 libxfixes3 libxkbcommon-x11-0 \
  libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
  libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 \
  libxcb-xkb1 ocl-icd-libopencl1 >/dev/null

echo "=== [3/5] Installing Topaz Video AI Linux kernel ==="
if [ ! -x /opt/TopazVideoAIBETA/bin/ffmpeg ] && [ ! -x /opt/TopazVideoAI/bin/ffmpeg ] && [ ! -x /opt/TopazVideo/bin/ffmpeg ]; then
  DEB_PATH="$CACHE_DIR/$TOPAZ_DEB_NAME"
  if [ ! -s "$DEB_PATH" ]; then
    echo "Downloading $TOPAZ_DEB_URL -> $DEB_PATH (16-way parallel)..."
    aria2c -x 16 -s 16 -k 4M --file-allocation=none --console-log-level=warn \
      -d "$CACHE_DIR" -o "$TOPAZ_DEB_NAME" "$TOPAZ_DEB_URL"
  else
    echo "Using cached Topaz installer: $DEB_PATH"
  fi
  apt-get -qq install -y --no-install-recommends "$DEB_PATH" \
    || (dpkg --force-depends -i "$DEB_PATH" && apt-get -qq -f install -y --no-install-recommends || true)
else
  echo "Topaz Video AI Linux kernel already installed."
fi

# Link auth.tpz into model directories if present
for d in /opt/TopazVideoAIBETA/models /opt/TopazVideoAI/models /opt/TopazVideo/models "$TVAI_MODEL_DATA_DIR"; do
  if [ -d "$d" ] && [ -s /auth/auth.tpz ]; then
    ln -sf /auth/auth.tpz "$d/auth.tpz" || true
  fi
done

echo "=== [4/5] Installing Rust single binary: topaz-4k ==="
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
INSTALLED_BIN=0

if [ "$BUILD_FROM_SOURCE" != "1" ]; then
  RELEASE_URL="https://github.com/${REPO_SLUG}/releases/latest/download/topaz-4k-linux-x86_64"
  echo "Checking prebuilt release binary: $RELEASE_URL"
  TMP_BIN="/tmp/topaz-4k.$$.tmp"
  if curl -fsSL --max-time 30 -o "$TMP_BIN" "$RELEASE_URL" 2>/dev/null; then
    chmod +x "$TMP_BIN"
    if "$TMP_BIN" --version >/dev/null 2>&1; then
      mv -f "$TMP_BIN" /usr/local/bin/topaz-4k
      INSTALLED_BIN=1
      echo "Installed prebuilt /usr/local/bin/topaz-4k ($(/usr/local/bin/topaz-4k --version))"
    else
      rm -f "$TMP_BIN"
    fi
  else
    rm -f "$TMP_BIN"
  fi
fi

if [ "$INSTALLED_BIN" != "1" ]; then
  echo "Building topaz-4k from source in $REPO_DIR..."
  if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  fi
  export PATH="$HOME/.cargo/bin:$PATH"
  (cd "$REPO_DIR" && cargo build --release --locked 2>/dev/null || cargo build --release)
  cp -f "$REPO_DIR/target/release/topaz-4k" /tmp/topaz-4k.built
  chmod +x /tmp/topaz-4k.built
  mv -f /tmp/topaz-4k.built /usr/local/bin/topaz-4k
  echo "Built and installed /usr/local/bin/topaz-4k ($(/usr/local/bin/topaz-4k --version))"
fi

if [ "$INSTALL_CLOUDFLARED" = "1" ] && ! command -v cloudflared >/dev/null 2>&1; then
  echo "Installing cloudflared for public HTTPS tunnel..."
  curl -fsSL -o /usr/local/bin/cloudflared \
    https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
  chmod +x /usr/local/bin/cloudflared
fi

echo "=== [5/5] Environment check (topaz-4k doctor) ==="
export TVAI_MODEL_DATA_DIR
/usr/local/bin/topaz-4k doctor --root "$WORK_ROOT" || true
echo ""
echo "Setup complete. Start server with:"
echo "  TVAI_MODEL_DATA_DIR=\"$TVAI_MODEL_DATA_DIR\" topaz-4k serve --host 0.0.0.0 --port 9878 --root \"$WORK_ROOT\""
