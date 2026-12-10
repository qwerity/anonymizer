#!/usr/bin/env bash
# Builds a self-contained deployable package of the anonymizer in ./dist:
#
#   dist/anonymizer-<version>-macos-<arch>/
#     Anonymizer.app/       the application (double-click: open, anonymize and review videos)
#       Contents/MacOS/anonymizer   release binary (ONNX Runtime and the native window linked in)
#       Contents/Frameworks/        the FFmpeg libraries and their codec dependencies, relinked
#       Contents/Resources/         the app icon and the two detector models
#     bin/anonymizer        symlink to the binary inside the app, for the command line
#     LICENSES/             license files of every bundled library
#     README.md
#   dist/anonymizer-<version>-macos-<arch>.tar.gz (+ .sha256)
#
# Usage: ./build.sh [--skip-tests]
set -euo pipefail

cd "$(dirname "$0")"

skip_tests=false
for arg in "$@"; do
    case "$arg" in
        --skip-tests) skip_tests=true ;;
        -h | --help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $arg (see --help)" >&2; exit 64 ;;
    esac
done

die() { echo "build.sh: $*" >&2; exit 1; }

[[ "$(uname -s)" == Darwin ]] || die "packaging is implemented for macOS only (it bundles Homebrew's FFmpeg dylibs)"
for tool in cargo otool install_name_tool codesign strip tar shasum plutil; do
    command -v "$tool" >/dev/null || die "missing tool: $tool"
done
bash scripts/fetch-models.sh
for model in yunet_2023mar_dynamic.onnx retinaface_r50.onnx; do
    [[ -f "models/$model" ]] || die "missing models/$model (see crates/README.md, Setup)"
done
[[ -f assets/AppIcon.icns ]] || die "missing assets/AppIcon.icns"

version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)"
[[ -n "$version" ]] || die "cannot read the workspace version from Cargo.toml"
name="anonymizer-${version}-macos-$(uname -m)"
stage="dist/$name"
app="$stage/Anonymizer.app"
contents="$app/Contents"
exe="$contents/MacOS/anonymizer"
libdir="$contents/Frameworks"

if ! $skip_tests; then
    echo "==> tests"
    cargo test --workspace --locked --quiet
fi
echo "==> release build"
cargo build --release --locked -p anon-cli

echo "==> staging $stage"
rm -rf "$stage" "dist/$name.tar.gz" "dist/$name.tar.gz.sha256"
mkdir -p "$contents/MacOS" "$libdir" "$contents/Resources/models" "$stage/bin" "$stage/LICENSES"
install -m 0755 target/release/anonymizer "$exe"
strip -S -x "$exe"
install -m 0644 models/yunet_2023mar_dynamic.onnx models/retinaface_r50.onnx "$contents/Resources/models/"
install -m 0644 assets/AppIcon.icns "$contents/Resources/"
# ONNX Runtime is linked into the binary statically.
cp -R assets/licenses/onnxruntime "$stage/LICENSES/"
ln -s ../Anonymizer.app/Contents/MacOS/anonymizer "$stage/bin/anonymizer"

# Libraries outside the OS (Homebrew or /usr/local) that `file` links to, one path per line.
foreign_deps() {
    otool -L "$1" | tail -n +2 | awk '{print $1}' | grep -E '^(/opt/homebrew|/usr/local|@rpath|@loader_path)' || true
}

# Copies every foreign library reachable from the binary into Frameworks/ and records its license files.
# An index rather than shifting the array: macOS ships bash 3.2, where an empty array trips `set -u`.
queue=("$exe")
next=0
while ((next < ${#queue[@]})); do
    file="${queue[next]}"
    next=$((next + 1))
    for dep in $(foreign_deps "$file"); do
        [[ "$dep" == /* ]] || die "$file links $dep; only absolute library paths can be bundled"
        base="$(basename "$dep")"
        if [[ ! -f "$libdir/$base" ]]; then
            real="$(realpath "$dep")"
            install -m 0644 "$real" "$libdir/$base"
            queue+=("$libdir/$base")
            # Homebrew layout: <prefix>/lib/<lib>; the formula's license files sit in <prefix>.
            prefix="$(dirname "$(dirname "$real")")"
            formula="$(basename "$(dirname "$prefix")")"
            mkdir -p "$stage/LICENSES/$formula"
            find "$prefix" -maxdepth 1 -type f \( -iname 'COPYING*' -o -iname 'LICENSE*' -o -iname 'NOTICE*' \) \
                -exec install -m 0644 {} "$stage/LICENSES/$formula/" \;
        fi
        install_name_tool -change "$dep" "@rpath/$base" "$file" 2>/dev/null
    done
done

echo "==> relinking $(find "$libdir" -name '*.dylib' | wc -l | tr -d ' ') bundled libraries"
install_name_tool -add_rpath "@executable_path/../Frameworks" "$exe"
for lib in "$libdir"/*.dylib; do
    install_name_tool -id "@rpath/$(basename "$lib")" "$lib" 2>/dev/null
    install_name_tool -add_rpath "@loader_path" "$lib" 2>/dev/null || true
done
# The oldest macOS every bundled file supports, for the app's Info.plist.
minos="$(for file in "$exe" "$libdir"/*.dylib; do otool -l "$file" | awk '/minos/ {print $2}'; done |
    sort -t. -k1,1n -k2,2n | tail -n 1)"
cat >"$contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Anonymizer</string>
    <key>CFBundleDisplayName</key><string>Anonymizer</string>
    <key>CFBundleIdentifier</key><string>local.anonymizer.app</string>
    <key>CFBundleExecutable</key><string>anonymizer</string>
    <key>CFBundleIconFile</key><string>AppIcon</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$version</string>
    <key>CFBundleVersion</key><string>$version</string>
    <key>LSMinimumSystemVersion</key><string>${minos:-11.0}</string>
    <key>LSApplicationCategoryType</key><string>public.app-category.video</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
plutil -lint "$contents/Info.plist" >/dev/null || die "Info.plist is invalid"

# Relinking invalidates signatures, and arm64 macOS refuses to load unsigned code: sign ad hoc,
# the libraries and the binary first, then the bundle that seals them.
for file in "$libdir"/*.dylib "$exe"; do
    codesign --force --sign - "$file" 2>/dev/null
done
codesign --force --sign - "$app" 2>/dev/null
codesign --verify --strict "$app" || die "the app bundle signature does not verify"

echo "==> verifying"
for file in "$libdir"/*.dylib "$exe"; do
    leftover="$(otool -L "$file" | tail -n +2 | awk '{print $1}' | grep -E '^(/opt/homebrew|/usr/local)' || true)"
    [[ -z "$leftover" ]] || die "$file still links outside the package: $leftover"
done
loaded="$(DYLD_PRINT_LIBRARIES=1 "$stage/bin/anonymizer" --version 2>&1 >/dev/null)"
if grep -qE '/opt/homebrew|/usr/local' <<<"$loaded"; then
    die "the packaged binary still loads libraries from outside the package"
fi
"$stage/bin/anonymizer" --version

cat >"$stage/README.md" <<EOF
# anonymizer $version (macOS $(uname -m))

Face anonymization for egocentric workplace video. Self-contained: needs macOS on $(uname -m) and
nothing else installed.

Double-click Anonymizer.app (or drag it to Applications) to open a video, anonymize it with a
progress bar and review the result; results go to a new <name>-anonymized folder beside the video.
The app is signed ad hoc, not notarized: if macOS blocks it the first time, open System Settings ›
Privacy & Security and choose Open Anyway.

For the command line, bin/anonymizer points into the app (keep the two together, or symlink the
binary inside the app onto PATH):

    bin/anonymizer anonymize input.webm --out runs/clip     # QC, anonymize, verify, review queue
    bin/anonymizer render input.webm runs/clip/masks.json out.mp4
    bin/anonymizer verify input.webm runs/clip/anonymized.mp4 runs/clip/masks.json
    bin/anonymizer review runs/clip                         # the app window, on this run's review
    bin/anonymizer                                          # the app window, on its start screen

Exit codes of anonymize: 0 delivered, 2 rejected at QC, 3 delivered but needs review.
Add --encoder h264_videotoolbox to encode on the Apple media engine. Run any command with --help
for its options.

Licensing: Anonymizer.app/Contents/Frameworks holds FFmpeg built with GPL components (x264, x265), so this package as a whole is
distributed under the GPL; the license of every bundled library is in LICENSES/.
EOF

echo "==> archiving"
tar -czf "dist/$name.tar.gz" -C dist "$name"
(cd dist && shasum -a 256 "$name.tar.gz" >"$name.tar.gz.sha256")
echo "done: dist/$name.tar.gz ($(du -h "dist/$name.tar.gz" | cut -f1))"
