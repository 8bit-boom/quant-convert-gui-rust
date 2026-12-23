//! IQ decoders against gguf-py (fixtures/make_iq_fixtures.py).

use quant_convert_gui::gguf::{quantize::dequantize, GgmlType};

#[test]
fn iq_decoders_match_gguf_py() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for name in ["IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS"] {
        let blocks = std::fs::read(dir.join(format!("{name}.iq"))).unwrap();
        let expected = std::fs::read(dir.join(format!("{name}.iqdec"))).unwrap();
        let got = dequantize(&blocks, GgmlType::from_name(name).unwrap()).unwrap();
        assert_eq!(got.len() * 4, expected.len(), "{name}");
        for (i, (g, e)) in got.iter().zip(expected.chunks_exact(4)).enumerate() {
            let e = f32::from_le_bytes(e.try_into().unwrap());
            assert!(*g == e, "{name} element {i}: {g} != {e}");
        }
    }
}
