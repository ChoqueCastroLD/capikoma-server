#!/usr/bin/env bash
# Capikoma on a person's PC: what runs beside the app (capikoma.exe starts it, native/app/src/localserver.rs), built on
# Linux for Windows into one zip:
#   capikoma-server.exe   this repo's server (cargo xwin), CAPIKOMA_LOCAL=1: no accounts, no Bun
#   python/               Python 3.12's embeddable build with the pipeline's packages (Windows wheels)
#   pipeline/             pipeline/ as it is
#   fuentes/              the font library (FONTS_DIR, default the server's library's fuentes/)
#   runtime.json          what it is: its id (the hash of all of it), the versions
# The app downloads it once (and again when the id changes) from R2: capikoma/native/runtime/<id>.zip.
#   scripts/local-runtime.sh [--upload]
set -euo pipefail
cd "$(dirname "$0")/.."
UPLOAD=0
[[ "${1:-}" == --upload ]] && UPLOAD=1
PY=3.12.8
OUT=${OUT:-/ruta/local}
FONTS_DIR=${FONTS_DIR:-/var/lib/docker/volumes/app-visoria-data/_data/fuentes}
export PATH=$HOME/.cargo/bin:$PATH
rm -rf "$OUT/rt" && mkdir -p "$OUT/rt" "$OUT/cache"
echo "== server"
CARGO_TARGET_DIR=${SERVER_TARGET:-/ruta/local} cargo xwin build --release --locked --target x86_64-pc-windows-msvc --bin capikoma >/dev/null
cp "${SERVER_TARGET:-/ruta/local}/x86_64-pc-windows-msvc/release/capikoma.exe" "$OUT/rt/capikoma-server.exe"
echo "== python $PY"
EMB="$OUT/cache/python-$PY-embed-amd64.zip"
[[ -s $EMB ]] || curl -sSfL -o "$EMB" "https://www.python.org/ftp/python/$PY/python-$PY-embed-amd64.zip"
mkdir -p "$OUT/rt/python" && (cd "$OUT/rt/python" && unzip -q "$EMB")
# (site-packages on the path, and `import site`: the embeddable build reads only its ._pth)
PTH=$(ls "$OUT/rt/python"/python3*._pth)
printf 'python312.zip\n.\nLib\\site-packages\n..\\pipeline\\psd\nimport site\n' >"$PTH"
mkdir -p "$OUT/rt/python/Lib/site-packages"
WHEELS="$OUT/cache/wheels"
rm -rf "$WHEELS" && mkdir -p "$WHEELS"  # (fresh: no older wheel unpacked beside the pinned one)
PKGS=('numpy<2' opencv-python-headless pillow pyyaml fonttools anthropic 'brotli>=1.2' onnxruntime pyclipper shapely six tqdm)
pip3 download -q --dest "$WHEELS" --platform win_amd64 --python-version 312 --implementation cp --only-binary=:all: "${PKGS[@]}"
pip3 download -q --dest "$WHEELS" --platform win_amd64 --python-version 312 --only-binary=:all: --no-deps --ignore-requires-python rapidocr-onnxruntime==1.4.4
find "$WHEELS" -maxdepth 1 ! -name "*.whl" -type f -delete
for w in "$WHEELS"/*.whl; do (cd "$OUT/rt/python/Lib/site-packages" && unzip -q -o "$w"); done
# (what Linux has and Windows lacks: flock for the pipeline's locks)
cp scripts/local-runtime/fcntl.py "$OUT/rt/python/Lib/site-packages/"
echo "== pipeline, fonts"
rsync -a --exclude '__pycache__' --exclude 'test_*.py' pipeline/ "$OUT/rt/pipeline/"
[[ -d $FONTS_DIR ]] && rsync -a "$FONTS_DIR/" "$OUT/rt/fuentes/"
ID=$( (cd "$OUT/rt" && find . -type f -print0 | sort -z | xargs -0 sha256sum) | sha256sum | cut -c1-16)
printf '{"id": "%s", "python": "%s", "commit": "%s"}\n' "$ID" "$PY" "$(git rev-parse --short HEAD)" >"$OUT/rt/runtime.json"
ZIP="$OUT/capikoma-runtime-$ID.zip"
rm -f "$ZIP" && (cd "$OUT/rt" && zip -q -r -9 "$ZIP" .)
echo "runtime $ID: $(du -h "$ZIP" | cut -f1)"
if [[ $UPLOAD == 1 ]]; then
  . scripts/native-r2.sh
  r2_load
  put "$ZIP" "capikoma/native/runtime/$ID.zip" application/zip "public, max-age=31536000, immutable"
  printf '{"id": "%s", "url": "https://r2.capichan.com/capikoma/native/runtime/%s.zip", "size": %s}\n' "$ID" "$ID" "$(stat -c %s "$ZIP")" >"$OUT/runtime-latest.json"
  put "$OUT/runtime-latest.json" "capikoma/native/runtime/latest.json" application/json "no-cache"
  echo "uploaded"
fi
