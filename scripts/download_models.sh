#!/usr/bin/env bash
# Download ASR models (too large to commit to repo).
# Run from the repo root: bash scripts/download_models.sh
set -euo pipefail

MODELS_DIR="$(dirname "$0")/../models"
mkdir -p "$MODELS_DIR"
cd "$MODELS_DIR"

# ---------------------------------------------------------------------------
# Whisper (ggml weights via whisper.cpp releases)
# ---------------------------------------------------------------------------
download_whisper() {
    local name="$1" url="$2"
    if [ -f "$name" ]; then
        echo "  $name already present, skipping"
    else
        echo "  Downloading $name ..."
        curl -L -o "$name" "$url"
        echo "  Done."
    fi
}

echo "=== Whisper models ==="
download_whisper ggml-tiny.en.bin \
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin"
download_whisper ggml-base.en.bin \
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin"

# ---------------------------------------------------------------------------
# Vosk
# ---------------------------------------------------------------------------
download_vosk() {
    local dir="$1" url="$2" zip="$3"
    if [ -d "$dir" ]; then
        echo "  $dir already present, skipping"
    else
        echo "  Downloading $dir ..."
        curl -L -o "/tmp/$zip" "$url"
        unzip -q "/tmp/$zip"
        # Rename unpacked directory to canonical name
        local unpacked
        unpacked=$(unzip -Z1 "/tmp/$zip" | head -1 | cut -d/ -f1)
        if [ "$unpacked" != "$dir" ]; then
            mv "$unpacked" "$dir"
        fi
        rm -f "/tmp/$zip"
        echo "  Done."
    fi
}

echo "=== Vosk models ==="
download_vosk vosk-small-en \
    "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip" \
    "vosk-small-en.zip"
download_vosk vosk-en \
    "https://alphacephei.com/vosk/models/vosk-model-en-us-0.22-lgraph.zip" \
    "vosk-en.zip"
download_vosk vosk-large-en \
    "https://alphacephei.com/vosk/models/vosk-model-en-us-0.22.zip" \
    "vosk-large-en.zip"

# ---------------------------------------------------------------------------
# Julius ENVR-v5.4 GMM acoustic model
# ---------------------------------------------------------------------------
echo "=== Julius ENVR acoustic model ==="
if [ -d "ENVR-v5.4.Gmm.Bin" ]; then
    echo "  ENVR-v5.4.Gmm.Bin already present, skipping"
else
    echo "  Downloading Julius ENVR-v5.4 GMM model ..."
    curl -L -o /tmp/julius-envr-gmm.zip \
        "https://github.com/soshimozi/ENVR/releases/download/5.4/ENVR-v5.4.Gmm.Bin.zip"
    unzip -q /tmp/julius-envr-gmm.zip
    rm -f /tmp/julius-envr-gmm.zip
    echo "  Done."
fi

echo ""
echo "All models ready in $MODELS_DIR"
