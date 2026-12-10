#!/usr/bin/env bash
# Packages a release build for Linux or Windows x86_64 as a portable folder and archive in dist/:
#
#   dist/anonymizer-<version>-<os>-x86_64/
#     bin/        anonymizer (.exe), with ONNX Runtime and, on Windows, the FFmpeg DLLs beside it
#     lib/        the FFmpeg shared libraries (Linux; the binary finds them through its RUNPATH)
#     models/     the two detector models
#     LICENSES/   the licenses of FFmpeg, ONNX Runtime and, on Windows, DirectML
#     README.txt
#   dist/anonymizer-<version>-<os>-x86_64.tar.gz (Linux) or .zip (Windows), plus a .sha256
#
# Run after `cargo build --release --locked -p anon-cli` against the FFmpeg in FFMPEG_DIR
# (scripts/fetch-ffmpeg.sh) and scripts/fetch-models.sh.
#
# Usage: scripts/package-portable.sh linux|windows FFMPEG_DIR
set -euo pipefail

cd "$(dirname "$0")/.."

die() { echo "package-portable.sh: $*" >&2; exit 1; }

[[ $# -eq 2 ]] || die "usage: package-portable.sh linux|windows FFMPEG_DIR"
os=$1
ffmpeg=$2
case "$os" in
    linux) exe=anonymizer ;;
    windows) exe=anonymizer.exe ;;
    *) die "unknown os: $os (linux or windows)" ;;
esac
[[ -f "target/release/$exe" ]] || die "missing target/release/$exe (cargo build --release --locked -p anon-cli)"
[[ -d "$ffmpeg" ]] || die "missing FFmpeg folder $ffmpeg"
for model in yunet_2023mar_dynamic.onnx retinaface_r50.onnx; do
    [[ -f "models/$model" ]] || die "missing models/$model (scripts/fetch-models.sh)"
done

version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)"
[[ -n "$version" ]] || die "cannot read the workspace version from Cargo.toml"
name="anonymizer-$version-$os-x86_64"
stage="dist/$name"
echo "==> staging $stage"
rm -rf "$stage"
mkdir -p "$stage/bin" "$stage/models" "$stage/LICENSES"
cp "target/release/$exe" "$stage/bin/"
cp models/yunet_2023mar_dynamic.onnx models/retinaface_r50.onnx "$stage/models/"
cp "$ffmpeg/LICENSE.txt" "$stage/LICENSES/FFmpeg.txt"
cp -R assets/licenses/onnxruntime "$stage/LICENSES/"
[[ "$os" == linux ]] || cp -R assets/licenses/directml "$stage/LICENSES/"

shopt -s nullglob
if [[ "$os" == linux ]]; then
    command -v patchelf >/dev/null || die "missing tool: patchelf"
    mkdir -p "$stage/lib"
    ffmpeg_libs=("$ffmpeg"/lib/lib*.so*)
    ((${#ffmpeg_libs[@]})) || die "no shared libraries in $ffmpeg/lib"
    cp -P "${ffmpeg_libs[@]}" "$stage/lib/"
    # The binary's RUNPATH does not reach its libraries' own dependencies (libavcodec needs
    # libswresample), so each library looks beside itself.
    for lib in "$stage"/lib/*.so*; do
        [[ -L "$lib" ]] || patchelf --set-rpath '$ORIGIN' "$lib"
    done
    # ort's copies in target/release are absolute links into its download cache.
    runtime=(target/release/libonnxruntime*.so*)
    ((${#runtime[@]} == 0)) || cp -L "${runtime[@]}" "$stage/bin/"
    strip "$stage/bin/$exe"
    patchelf --set-rpath '$ORIGIN:$ORIGIN/../lib' "$stage/bin/$exe"
    missing="$(LD_LIBRARY_PATH='' ldd "$stage/bin/$exe" | grep 'not found' || true)"
    [[ -z "$missing" ]] || die "the packaged binary does not find: $missing"
else
    dlls=("$ffmpeg"/bin/*.dll)
    ((${#dlls[@]})) || die "no DLLs in $ffmpeg/bin"
    cp "${dlls[@]}" "$stage/bin/"
    runtime=(target/release/*.dll)
    ((${#runtime[@]} == 0)) || cp -L "${runtime[@]}" "$stage/bin/"
fi
shopt -u nullglob
while IFS= read -r link; do
    [[ "$(readlink "$link")" != */* ]] || die "$link links outside its folder: $(readlink "$link")"
done < <(find "$stage" -type l)

# Starting the packaged binary loads every library it links, so a missing one fails here and not on
# a user's machine. The build's FFmpeg must not be on the search path for this.
echo "==> smoke test: bin/$exe --help"
if [[ "$os" == linux ]]; then
    env -u LD_LIBRARY_PATH "$stage/bin/$exe" --help >/dev/null || die "the packaged binary does not start"
else
    PATH="$stage/bin:/usr/bin:/bin" "$stage/bin/$exe" --help >/dev/null || die "the packaged binary does not start"
fi

case "$os" in
    linux) needs="Linux x86_64 with glibc 2.39 or newer (Ubuntu 24.04, Debian 13, Fedora 40 or later), \
a Wayland or X11 desktop and the usual desktop libraries (libxkbcommon, fontconfig, freetype, a Vulkan driver)" ;;
    windows) needs="Windows 10 or 11 x86_64 with the Microsoft Visual C++ 2015-2022 runtime \
(present on most machines; otherwise install vc_redist.x64.exe from Microsoft)" ;;
esac
cat >"$stage/README.txt" <<TXT
Anonymizer $version for $os x86_64

Face anonymization for egocentric workplace video. Needs $needs. FFmpeg and ONNX Runtime are included.

Start bin/$exe with no arguments for the app window: open a video, anonymize it with a progress bar
and review the result; results go to a new <name>-anonymized folder beside the video.

On the command line:

    bin/$exe anonymize input.webm --out runs/clip     # QC, anonymize, verify, review queue
    bin/$exe render input.webm runs/clip/masks.json out.mp4
    bin/$exe verify input.webm runs/clip/anonymized.mp4 runs/clip/masks.json
    bin/$exe review runs/clip                         # the app window, on this run's review

Exit codes of anonymize: 0 delivered, 2 rejected at QC, 3 delivered but needs review. Keep bin/,
models/ (and lib/) together. Run any command with --help for its options. Detection runs on the GPU
when this build's GPU backend starts (CUDA, or DirectML on Windows), else on the CPU.

Licensing: the bundled FFmpeg is BtbN's GPL build (x264, x265), so this package as a whole is
distributed under the GPL. The licenses of FFmpeg, ONNX Runtime (MIT) and, on Windows, DirectML
are in LICENSES/.
TXT

echo "==> archiving"
rm -f "dist/$name.tar.gz" "dist/$name.zip" "dist/$name".*.sha256
if [[ "$os" == linux ]]; then
    archive="$name.tar.gz"
    tar -czf "dist/$archive" -C dist "$name"
else
    archive="$name.zip"
    (cd dist && 7z a -tzip -bso0 -bsp0 "$archive" "$name")
fi
(cd dist && sha256sum "$archive" >"$archive.sha256")
echo "done: dist/$archive ($(($(wc -c <"dist/$archive") / 1000000)) MB)"
