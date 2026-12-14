#!/data/data/com.termux/files/usr/bin/bash
set -eu

echo "=== agogoTTS Termux Installer ==="

# Confirm this is Termux
if [ -z "\${PREFIX:-}" ] || [ ! -d "$PREFIX" ]; then
    echo "ERROR: Open this command in Termux."
    exit 1
fi

# Check supported architecture
ARCH="$(dpkg --print-architecture)"
case "$ARCH" in
    arm|aarch64) echo "Supported architecture: $ARCH" ;;
    *) echo "ERROR: Unsupported architecture: $ARCH"; exit 1 ;;
esac

# Update package sources; use official Termux mirror if current mirror fails
if ! pkg update -y; then
    echo "Switching main repository to the official Termux mirror..."
    mkdir -p "$PREFIX/etc/apt"
    cp "$PREFIX/etc/apt/sources.list" \
       "$PREFIX/etc/apt/sources.list.agogotts-backup" 2>/dev/null || true
    printf '%s\n' \
      'deb https://packages.termux.dev/apt/termux-main stable main' \
      > "$PREFIX/etc/apt/sources.list"
    pkg update -y
fi

# Install TTS runtime and SoX playback
pkg install -y curl ca-certificates coreutils python python-numpy python-onnxruntime sox

# Create installation directories
MODEL_DIR="$PREFIX/share/agogotts/models"
APP_DIR="$PREFIX/lib/agogotts"
mkdir -p "$MODEL_DIR" "$APP_DIR" "$PREFIX/bin"

BASE="https://github.com/ugartworkscomp-svg/agogo-tts/releases/download/v1.0"
RAW="https://raw.githubusercontent.com/ugartworkscomp-svg/agogo-tts/main/termux"

echo "Downloading Chichewa voice model..."
curl -fL --retry 4 --retry-delay 2 \
  "$BASE/vits_chichewa_int8.onnx" \
  -o "$MODEL_DIR/vits_chichewa_int8.onnx"

echo "Downloading voice configuration..."
curl -fL --retry 4 --retry-delay 2 \
  "$BASE/vits_chichewa_int8.onnx.json" \
  -o "$MODEL_DIR/vits_chichewa_int8.onnx.json"

echo "Downloading pronunciation model..."
curl -fL --retry 4 --retry-delay 2 \
  "$BASE/acoustic_g2p.onnx" \
  -o "$MODEL_DIR/acoustic_g2p.onnx"

echo "Verifying model integrity..."
cd "$MODEL_DIR"

echo "0115fd70497f2b876b450869ab53cb0430692f890df1c0d55e007e89bbb7e258  vits_chichewa_int8.onnx" | sha256sum -c -
echo "fd894142cf5500075569ea2bc8aa552e93c63b410a2f6f514e1478cad60b3a24  vits_chichewa_int8.onnx.json" | sha256sum -c -
echo "97a9ea6703ead93245c39d2e6d6b4c863b20a61b480e6ef4c10f3824d97f50fe  acoustic_g2p.onnx" | sha256sum -c -

echo "Downloading agogoTTS engine..."
curl -fL --retry 4 \
  "$RAW/agogotts.py" \
  -o "$APP_DIR/agogotts.py"

echo "Installing Agogo command..."
cat > "$PREFIX/bin/Agogo" <<'LAUNCHER'
#!/data/data/com.termux/files/usr/bin/sh
set -eu
export AGOGOTTS_MODEL_DIR="\${PREFIX}/share/agogotts/models"
exec python "\${PREFIX}/lib/agogotts/agogotts.py" "$@"
LAUNCHER

chmod 755 "$PREFIX/bin/Agogo"

echo "Checking Python and SoX dependencies..."
python -c "import numpy, onnxruntime; print('NumPy:', numpy.__version__); print('ONNX Runtime:', onnxruntime.__version__)"
command -v play >/dev/null 2>&1 || {
    echo "ERROR: SoX 'play' command was not found after installation."
    exit 1
}
play --version

echo ""
echo "=================================="
echo " agogoTTS installation completed!"
echo "=================================="
echo 'Try: Agogo "Moni, muli bwanji?"'
echo "Speech will play directly through the device audio output."
echo 'To also save a WAV: Agogo -o greeting.wav "Moni, muli bwanji?"'
