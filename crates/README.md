# anonymizer (Rust)

Anonymizes egocentric work video: removes faces, keeps hands, tools and timing intact, and flags
uncertain frames for review. It started as a port of a Python prototype (since removed) and was
checked against it frame by frame.

| crate | role |
|---|---|
| `core` | geometry, parameters, mask-log types |
| `imgproc` | the image operations the pipeline needs, matching OpenCV's definitions |
| `video` | decode / encode / probe / timing / GOP-selective copy through the FFmpeg libraries |
| `detect` | YuNet and RetinaFace face detectors on ONNX Runtime (CPU, CoreML, CUDA, DirectML) |
| `track` | KLT box propagation between keyframes |
| `pipeline` | gate, fusion, windowed anonymizer, obscure, verify, review queue, job |
| `cli` | the `anonymizer` binary |
| `review` | native app window: open, anonymize and review videos (`anonymizer`, GPUI Kit) |

## Setup

Needs Rust 1.100 (pinned in `rust-toolchain.toml`) and the FFmpeg libraries (built and tested against FFmpeg 9.1) with `libvpx` and an H.264
encoder (`brew install ffmpeg` on macOS). On Linux and Windows x86_64, `bash scripts/fetch-ffmpeg.sh
linux64|win64 DIR` downloads BtbN's shared FFmpeg 9.1 build into `DIR` and checks it against the
checksums published with it; build with `FFMPEG_DIR=DIR` (on Linux also
`PKG_CONFIG_PATH=DIR/lib/pkgconfig`, and `LD_LIBRARY_PATH=DIR/lib` to run the tests; on Windows put
`DIR\bin` on `PATH`). Linux also needs clang and the desktop development libraries the window
toolkit links (xkbcommon, Wayland, X11/xcb, fontconfig, freetype, Vulkan; the list CI installs is in
`.github/actions/setup-build/action.yml`). The Windows build needs LLVM for bindgen.

Models go in `models/` (`--models` to change):

* `retinaface_r50.onnx`: RetinaFace ResNet50, the verifier, exported once from the author's
  weights ([biubug6/Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface), MIT;
  `Resnet50_Final.pth`, sha256 `6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d`
  is what the repository README links). The export loads the weights with
  `torch.load(weights_only=True)` into the repository's `RetinaFace` model (cfg_re50, no backbone
  download) and runs `torch.onnx.export` at opset 17 with input `input` (dynamic `b`, `h`, `w`) and
  outputs `loc`, `conf`, `landms`; the result we use has sha256
  `d3b4aa33263d82bb369e28e4330df07554dceb0be5614d025ce7b3d7dbad00e1`. At 109 MB it is too large
  for git: `bash scripts/fetch-models.sh` (which `./build.sh` and CI run) downloads it from the
  [models-v1 release](https://github.com/qwerity/anonymizer/releases/tag/models-v1) and checks
  that sha256 when `models/` lacks it.
* `yunet_2023mar_dynamic.onnx`: OpenCV Zoo's `yunet_2023mar.onnx` with a symbolic input size. The
  published file fixes 640x640; ONNX Runtime needs the dimensions free to run at the analysis size
  (the script also drops the stale 640x640 shape annotations, which break CoreML):

  ```sh
  uvx --with onnx python scripts/yunet_dynamic.py models/yunet_2023mar.onnx models/yunet_2023mar_dynamic.onnx
  ```

## Usage

```sh
cargo build --release
B=target/release/anonymizer

# QC, anonymize, verify, review queue -> runs/x/{anonymized.mp4, masks.json, review_queue.json, metadata.json, report.json}
$B anonymize data/raw/clip.webm --out runs/x --encoder h264_videotoolbox   # exit 0 ok, 2 rejected at QC, 3 needs review

# Re-render from (edited) masks without detection; --copy-unmasked stream-copies GOPs without masks (VP9 sources)
$B render data/raw/clip.webm runs/x/masks.json runs/x/out.webm --copy-unmasked

# Leak scan + SSIM of any output
$B verify data/raw/clip.webm runs/x/anonymized.mp4 runs/x/masks.json

# App window: open a video, anonymize it with progress, review it (or drop a video on it, or pick a recent one)
$B
# The app window, straight on a run's review (--source if the video has moved since anonymize)
$B review runs/x
```

`--dense` detects on every frame (the baseline for comparisons).

`--backend` picks where the detectors run; the default, `auto`, needs no setup. Each build carries
the GPU providers of its platform's prebuilt ONNX Runtime (chosen in `crates/detect/Cargo.toml` by
target): CoreML on macOS, CUDA on Linux (x86_64, aarch64), CUDA then DirectML on Windows x86_64,
DirectML on Windows arm64. At start-up `auto` opens the models on the first of these that works on
the machine (CUDA needs an NVIDIA GPU with the CUDA 13 and cuDNN runtimes) and otherwise uses the
CPU; `report.json` records the choice under `anonymize.backend`. Naming a backend (`cpu`,
`coreml`, `cuda`, `directml`) never falls back silently: if it cannot start, the run fails. On
CoreML, YuNet and RetinaFace get one session per input size, since CoreML needs fixed shapes. MLX
is not an ONNX Runtime provider, so it is not among them. On an Apple Silicon Mac, CoreML gives the
same masked frames as the CPU (3084/3084 on `auto_mechanic`) in half the time: 53.9 s for the whole
run against 107 s, as the ResNet50 verifier is where the time goes on the CPU (anonymize 35.4 s vs
65.0 s, verify 18.3 s vs 41.6 s). `--backend cpu` is the one with identical output run to run. The Linux and Windows builds are tested in CI on runners without a GPU, so there they are tested
on the CPU only; the CUDA and DirectML paths are compiled per target but have not been run.

### App window

A native desktop window built with [GPUI Kit](https://github.com/longbridge/gpui-kit) (no browser,
no local server). Its start screen opens a video (*Open video…*, `⌘O` or `Ctrl+O`, or drop it on the window)
or one reviewed before from the *Recent* list (the last 8 reviews, kept in
`~/Library/Application Support/Anonymizer/recent.json`; an entry whose results were deleted
anonymizes its video again). A run folder from the command line opens with `review RUN_DIR`. *Run on* chooses
the GPU or the CPU for the detectors; at start-up the window tries the GPU backend of this build
on a blank frame and names what it found (for example *CoreML found on Apple M4 Pro*), and the GPU
choice is greyed out when none starts. A video is processed with the default parameters on a worker
thread, with a progress bar over the anonymize and verify stages and a *Cancel* button (which
removes the incomplete folder), into a new
`<name>-anonymized` folder beside it (`-2`, `-3`, … if taken, so earlier runs and their edits are
never written over). A clip rejected at QC comes back to the start screen with the reasons; a
delivered one opens in the review. If a run's source video has moved, the window asks for it.

The review lists the review queue and the leak candidates, shows any frame with its masks
(detector boxes, reviewer boxes, weak detections and leak candidates), and a timeline of masked /
flagged / leak frames. A reviewer sets a frame range (`[` and `]`, or the From / To fields), draws a
box over it (`D`) or selects one (click, or `S` for the next box) and removes its track (`Delete`),
checks the result with *Preview masks* (`P`), then *Render & verify*, whose progress (rendering,
then the leak scan, frame by frame) shows in the status line. Edits are saved after every
change to `masks.edited.json`, never over `masks.json`; the new video goes to
`anonymized.edited.mp4` and its leak scan replaces the leak list.

*Play* (`Space`) plays from the current frame at the video's own speed, skipping frames that decode
too late so the picture keeps to the clock. *Source* / *Output* (`O`) switches the stage between the
recording with its boxes and the rendered video: after *Render & verify* the window switches to
`anonymized.edited.mp4` by itself; before any render it shows the render an earlier session left
(when there are saved edits) or else the delivered `anonymized.mp4`. The
output is read frame by frame in the same order verify pairs them (its time base differs from the
source's), takes no edits, and is marked *older than edits* when the masks changed after it was made (for an earlier session's
render: `masks.edited.json` is newer than the video).

Frames decode on a thread of their own and only the newest request is decoded, so holding an arrow
key stays responsive; rendering runs in the background. Only `review` starts the GUI: `anonymize`,
`render` and `verify` stay plain command-line tools. The review logic (`Session`, frame mapping,
timeline) and the job runner (`Processing`, output folders, progress) have no GPUI dependency and
are unit tested; the window itself is tested through GPUI Kit's headless harness (keys on launch,
keys off while typing in a field, drawing, selecting, seeking, playback, the output view, a rejected
clip, opening and closing a run). To look at the real thing without a display permission, render it off-screen with Metal:

```sh
cargo run --release -p anon-review --features shot --example shot -- /tmp/shots [video | run dir]
```

which saves `home.png` and, given a video or run, `processing.png`, `review.png`,
`review-preview.png` and `review-output.png`, and times playback of the preview, the source and the
output on the way (about 30 fps each on the 1080p mechanic clip, M-series CPU). The logo is `assets/logo.svg`; `assets/AppIcon.icns` and the PNGs are
rendered from it (ImageMagick, `sips`, `iconutil`).

## Packaging

`./build.sh` runs the tests, builds the release binary and writes a self-contained macOS package to
`dist/anonymizer-<version>-macos-<arch>/` plus a `.tar.gz` and its SHA-256. The package is
`Anonymizer.app` (with the logo as its icon; launched from Finder it opens the start screen) holding
the binary, the FFmpeg libraries (relinked to load from `Contents/Frameworks`) and the two models,
plus `bin/anonymizer`, a symlink into the app for the command line, and every bundled library's
license, so the target Mac needs nothing installed. The app is signed ad hoc, not notarized, and
needs at least the macOS that the bundled Homebrew libraries were built for (written into its
`Info.plist`). `--skip-tests` skips the test run. Because Homebrew's
FFmpeg includes GPL encoders (x264, x265), the package as a whole falls under the GPL.

Without `--models`, the binary uses `./models` if it exists, else the models inside the package or
app it was started from (symlinks are followed).

On Linux and Windows x86_64, after `cargo build --release --locked -p anon-cli` against the FFmpeg
in `FFMPEG_DIR`, `bash scripts/package-portable.sh linux|windows "$FFMPEG_DIR"` writes a portable folder,
`dist/anonymizer-<version>-<os>-x86_64/`, plus a `.tar.gz` (Linux) or `.zip` (Windows) and its
SHA-256. It holds `bin/anonymizer` with ONNX Runtime beside it, the FFmpeg libraries (in `lib/`,
found through the binary's RUNPATH, on Linux; beside the `.exe` on Windows), the two models,
the licenses of FFmpeg, ONNX Runtime and (on Windows) DirectML, and a `README.txt`. The Linux package needs glibc 2.39 or newer (the Ubuntu 24.04
it is built on) and a desktop's usual libraries; the Windows one needs the Visual C++ runtime. These
packages, too, fall under the GPL through BtbN's FFmpeg build. BtbN publishes FFmpeg 9.1 as a
rolling `latest` build, so two releases may bundle different 9.1 builds, and
`scripts/fetch-ffmpeg.sh` stops working once 9.1 leaves that release (its checksum check still
holds).

CI (`.github/workflows/ci.yml`) runs clippy and the tests on Linux and Windows for every push and
pull request. Releases are made by `.github/workflows/release.yml`: pushing a tag
`v<workspace version>` (for example `git tag v0.1.0 && git push origin v0.1.0`) builds, tests and
packages on macOS arm64 (`./build.sh`), Linux x86_64 and Windows x86_64, then attaches the three
archives and their SHA-256 files to that tag's release. A tag that does not match the `Cargo.toml`
version fails before building. Started by hand (Actions → Release → Run workflow) it is a dry run
that keeps the archives as workflow artifacts and publishes nothing.

## Design notes

* **FFmpeg through bindings, not the command line.** Unlike `ai-vi-tracker`, which pipes raw video
  through an `ffmpeg` subprocess, this uses `ffmpeg-next`: every output frame must be written at
  its exact source timestamp (variable frame rate by design, not yet tested), and unmasked GOPs are copied packet
  for packet. Neither is reliable through a raw-video pipe.
* **Colour.** Decoding tells swscale the source matrix (BT.709 for HD) instead of
  FFmpeg's BT.601 default, so colours are right and detections stable; encoding converts back with the same matrix and tags
  the output stream with the source's colour tags. This is the one `unsafe` call in the workspace
  (`sws_setColorspaceDetails` has no safe wrapper); `unsafe_code` is `deny`, allowed only there.
* **Parity with the Python prototype** (measured before it was removed). Dense mode matched
  it on both test clips (0 mask-count and 0 tier differences; mean IoU 0.9989 on
  mechanic, 0.9997 on dumplings). Gated mode also had 0 mask-count and 0 tier differences, but
  boxes shifted by a few pixels on many frames (mean IoU 0.990 / 0.998) and 3 frames per clip differed
  in flags, probably because the KLT tracker (Kanade-Lucas-Tomasi optical flow) comes from
  `optical-flow-lk` rather than OpenCV.
