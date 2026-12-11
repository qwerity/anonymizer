# Anonymizer

Removes faces from egocentric workplace video (head and wrist cameras) while keeping hands, tools
and timing intact, so the footage can be used to train robots. Frames the detectors are unsure
about are flagged for a person to review.

It is deterministic first: two face detectors (YuNet and a RetinaFace verifier) run on keyframes,
boxes are tracked in between, and every output is scanned again for leaks before it is delivered.
Detection runs on the GPU where one is available (CoreML, CUDA, DirectML) and on the CPU
otherwise.

## Download

Ready-to-run packages for macOS (Apple Silicon), Linux x86_64 and Windows x86_64 are on the
[releases page](https://github.com/qwerity/anonymizer/releases). Each bundles FFmpeg, ONNX Runtime
and the models; unpack it and start `bin/anonymizer` (on macOS, `Anonymizer.app`).

## Use

Started without arguments, `anonymizer` opens the app window: open or drop a video, watch it being
anonymized, then review the flagged frames, adjust masks and render the final video.

On the command line:

```sh
anonymizer anonymize input.webm --out runs/clip   # QC, anonymize, verify, review queue
anonymizer review runs/clip                       # review a finished run in the app window
anonymizer --help                                 # every command and option
```

`anonymize` exits with 0 when the video is delivered, 2 when it is rejected at quality check and
3 when it is delivered but needs review. Results go to the output folder: `anonymized.mp4`,
`masks.json`, `review_queue.json`, `metadata.json` and `report.json`.

## Build from source

Needs Rust (the version is pinned in `rust-toolchain.toml`) and FFmpeg 9.1.

```sh
bash scripts/fetch-models.sh     # downloads the RetinaFace model (109 MB), checked by sha256
cargo build --release
cargo test --workspace
./build.sh                       # macOS: the packaged app in dist/
```

Setup for Linux and Windows, the crate layout, detector backends, packaging and design notes are in
[crates/README.md](crates/README.md).

## License

The code is MIT-licensed. The packaged builds bundle FFmpeg with GPL components (x264, x265), so a
package as a whole is distributed under the GPL; the licences of every bundled library are in its
`LICENSES/` folder.
