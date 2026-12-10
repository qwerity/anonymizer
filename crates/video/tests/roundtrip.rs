//! End-to-end checks through FFmpeg: timestamps survive decode, encode and selective copy.

use std::path::{Path, PathBuf};

use anon_imgproc::Bgr;
use anon_video::{
    Colour, Decoder, Encoder, EncoderSettings, Ratio, frame_timestamps, render_selective, timing_check,
};

fn synthetic(i: u8) -> Bgr {
    let data =
        (0..64 * 48).flat_map(|p: u32| [i.wrapping_mul(7), (p % 64) as u8 * 4, (p / 64) as u8 * 5]).collect();
    Bgr::from_vec(64, 48, data).expect("64x48 BGR buffer")
}

#[test]
fn variable_frame_rate_timestamps_survive_encode_and_decode() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("vfr.mp4");
    let tb = Ratio { num: 1, den: 1000 };
    let pts: Vec<i64> = vec![0, 33, 67, 100, 180, 213, 247, 280, 400, 433];
    let settings =
        EncoderSettings { codec: "libx264".to_owned(), crf: 18, metadata: vec![], colour: Colour::default() };
    let mut enc =
        Encoder::create(&path, (64, 48), tb, Ratio { num: 30, den: 1 }, &settings).expect("encoder opens");
    for (i, &p) in pts.iter().enumerate() {
        enc.write(p, &synthetic(u8::try_from(i).expect("few frames"))).expect("frame encodes");
    }
    enc.finish().expect("file finalises");

    let (found, found_tb) = frame_timestamps(&path).expect("timestamps readable");
    let seconds = |v: &[i64], r: Ratio| {
        v.iter().map(|&p| (p as f64 * r.as_f64() * 1e6).round() as i64).collect::<Vec<_>>()
    };
    assert_eq!(seconds(&found, found_tb), seconds(&pts, tb));

    let decoder = Decoder::open(&path).expect("decoder opens");
    assert_eq!(decoder.size(), (64, 48));
    let dec_tb = decoder.time_base();
    let decoded: Vec<i64> = decoder.map(|f| f.expect("frame decodes").pts).collect();
    assert_eq!(seconds(&decoded, dec_tb), seconds(&pts, tb));
}

#[test]
fn wrong_frame_size_is_rejected() {
    let dir = tempfile::tempdir().expect("temp dir");
    let settings =
        EncoderSettings { codec: "libx264".to_owned(), crf: 18, metadata: vec![], colour: Colour::default() };
    let tb = Ratio { num: 1, den: 1000 };
    let mut enc =
        Encoder::create(&dir.path().join("x.mp4"), (32, 32), tb, Ratio { num: 30, den: 1 }, &settings)
            .expect("opens");
    assert!(enc.write(0, &synthetic(0)).is_err());
}

fn clip(name: &str) -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/raw").join(name);
    path.exists().then_some(path)
}

#[test]
fn selective_copy_of_an_unmasked_clip_keeps_every_timestamp() {
    let Some(src) = clip("dumplings_90s.webm") else {
        eprintln!("skipped: data/raw/dumplings_90s.webm not present");
        return;
    };
    let dir = tempfile::tempdir().expect("temp dir");
    let out = dir.path().join("copy.webm");
    let stats = render_selective(&src, &out, true, &[], |_| Ok(false), |_, _| Ok(())).expect("copy succeeds");
    assert_eq!(stats.copied_gops, stats.gops);
    assert_eq!(stats.encoded_frames, 0);
    let check = timing_check(&src, &out).expect("both files readable");
    assert!(check.pts_exact_match, "{check:?}");
}

#[test]
fn frame_at_finds_frames_in_any_order() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("seek.mp4");
    let tb = Ratio { num: 1, den: 1000 };
    let settings =
        EncoderSettings { codec: "libx264".to_owned(), crf: 18, metadata: vec![], colour: Colour::default() };
    let mut enc =
        Encoder::create(&path, (64, 48), tb, Ratio { num: 30, den: 1 }, &settings).expect("encoder opens");
    let pts: Vec<i64> = (0..90).map(|i| i * 33).collect();
    for (i, &p) in pts.iter().enumerate() {
        let shade = u8::try_from(i * 2).expect("below 256");
        enc.write(p, &Bgr::from_vec(64, 48, vec![shade; 64 * 48 * 3]).expect("valid size"))
            .expect("frame written");
    }
    enc.finish().expect("file finished");
    let pts: Vec<i64> =
        Decoder::open(&path).expect("decoder opens").map(|f| f.expect("frame decodes").pts).collect();
    assert_eq!(pts.len(), 90);
    let mut dec = Decoder::open(&path).expect("decoder opens");
    for &i in &[60_usize, 61, 62, 10, 89, 0, 45] {
        let frame = dec.frame_at(pts[i]).expect("decodes").expect("frame exists");
        assert_eq!(frame.pts, pts[i], "frame {i}");
    }
    assert!(dec.frame_at(pts[89] + 1).expect("decodes").is_none());
}
