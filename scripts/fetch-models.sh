#!/usr/bin/env bash
# Makes sure models/ holds the RetinaFace verifier: too large for git (109 MB), it is downloaded once
# from the repository's models-v1 release and checked against its sha256. The YuNet models are in git.
#
# Usage: scripts/fetch-models.sh
set -euo pipefail

cd "$(dirname "$0")/.."

die() { echo "fetch-models.sh: $*" >&2; exit 1; }

url="https://github.com/qwerity/anonymizer/releases/download/models-v1/retinaface_r50.onnx"
sha256="d3b4aa33263d82bb369e28e4330df07554dceb0be5614d025ce7b3d7dbad00e1"
target=models/retinaface_r50.onnx

if [[ -f "$target" ]]; then
    echo "==> $target present, not downloading"
    exit 0
fi
command -v curl >/dev/null || die "missing tool: curl (to download $target)"
# Git Bash on Windows has only GNU sha256sum; recent macOS also has a BSD sha256sum, without
# --status, so shasum comes first.
if command -v shasum >/dev/null; then sha=(shasum -a 256); else sha=(sha256sum); fi
command -v "${sha[0]}" >/dev/null || die "missing tool: sha256sum or shasum (to verify $target)"
echo "==> downloading $target (about 109 MB)"
echo "    from $url"
# A progress bar on a terminal; in CI logs only errors, since the bar redraws on one line.
if [[ -t 2 ]]; then progress=(--progress-bar); else progress=(--silent --show-error); fi
started=$SECONDS
curl -fL --proto '=https' --retry 3 "${progress[@]}" -o "$target.partial" "$url" || die "cannot download $url"
echo "    downloaded $(($(wc -c <"$target.partial") / 1000000)) MB in $((SECONDS - started)) s"
echo "$sha256  $target.partial" | "${sha[@]}" -c --status \
    || die "$target.partial does not match sha256 $sha256; not using it"
echo "    sha256 verified ($sha256)"
mv "$target.partial" "$target"
