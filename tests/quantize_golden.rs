//! Byte-for-byte comparison with real ggml (K-quants) and gguf-py (the rest).

use quant_convert_gui::gguf::quantize::{dequantize, quantize};
use quant_convert_gui::gguf::GgmlType;
use std::path::PathBuf;

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

const TYPES: &[GgmlType] = &[
    GgmlType::Q2_K,
    GgmlType::Q3_K,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q8_0,
    GgmlType::BF16,
    GgmlType::F16,
];

#[test]
fn encoders_match_the_references() {
    let x = floats(&fixture("blocks.f32"));
    let mut failures = Vec::new();
    for &t in TYPES {
        let got = quantize(&x, 256, t).unwrap();
        let want = fixture(&format!("{}.bin", t.name()));
        assert_eq!(got.len(), want.len(), "{}", t.name());
        let size = t.row_bytes(256).unwrap();
        let bad: Vec<usize> =
            (0..got.len() / size).filter(|i| got[i * size..(i + 1) * size] != want[i * size..(i + 1) * size]).collect();
        if !bad.is_empty() {
            failures.push(format!("{}: blocks {bad:?}", t.name()));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn decoders_match_gguf_py() {
    for &t in TYPES {
        let got = dequantize(&fixture(&format!("{}.bin", t.name())), t).unwrap();
        let want = floats(&fixture(&format!("{}.dec", t.name())));
        assert_eq!(got.len(), want.len(), "{}", t.name());
        let bad = got.iter().zip(&want).position(|(a, b)| a != b && !(a.is_nan() && b.is_nan()));
        assert_eq!(bad, None, "{} first differs at {:?}", t.name(), bad.map(|i| (got[i], want[i])));
    }
}
