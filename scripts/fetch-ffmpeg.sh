#!/usr/bin/env bash
# Downloads BtbN's shared GPL build of FFmpeg 9.1 (headers, import libraries and shared libraries;
# https://github.com/BtbN/FFmpeg-Builds) for Linux or Windows x86_64 into DEST, after checking it
# against the checksums published with it. Point FFMPEG_DIR at DEST to build against it.
#
# Usage: scripts/fetch-ffmpeg.sh linux64|win64 DEST
set -euo pipefail

die() { echo "fetch-ffmpeg.sh: $*" >&2; exit 1; }

[[ $# -eq 2 ]] || die "usage: fetch-ffmpeg.sh linux64|win64 DEST"
platform=$1
dest=$2
case "$platform" in
    linux64) ext=tar.xz ;;
    win64) ext=zip ;;
    *) die "unknown platform: $platform (linux64 or win64)" ;;
esac
[[ ! -e "$dest" ]] || die "$dest already exists"

release="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest"
name="ffmpeg-n9.1-latest-$platform-gpl-shared-9.1"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

echo "==> downloading $name.$ext"
curl -fL --proto '=https' --retry 3 --silent --show-error -o "$work/$name.$ext" "$release/$name.$ext" \
    || die "cannot download $release/$name.$ext"
curl -fL --proto '=https' --retry 3 --silent --show-error -o "$work/checksums.sha256" "$release/checksums.sha256" \
    || die "cannot download $release/checksums.sha256"
expected="$(awk -v f="$name.$ext" '$2 == f || $2 == "*" f { print $1 }' "$work/checksums.sha256")"
[[ -n "$expected" ]] || die "checksums.sha256 does not list $name.$ext"
actual="$(sha256sum "$work/$name.$ext" | cut -d' ' -f1)"
[[ "$actual" == "$expected" ]] || die "$name.$ext has sha256 $actual, expected $expected"
echo "    sha256 verified ($expected)"

case "$ext" in
    tar.xz) tar -xJf "$work/$name.$ext" -C "$work" ;;
    # Git Bash on the Windows runners has 7-Zip but no unzip.
    zip) if command -v unzip >/dev/null; then unzip -q "$work/$name.$ext" -d "$work"
         else 7z x -bso0 -bsp0 "-o$work" "$work/$name.$ext"; fi ;;
esac
[[ -d "$work/$name/include/libavcodec" ]] || die "the archive has no $name/include/libavcodec"
mkdir -p "$(dirname "$dest")"
mv "$work/$name" "$dest"
echo "    FFmpeg in $dest"
