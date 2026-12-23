//! Quality hints for the output formats. The error figures are WEIGHT error
//! only, measured on a synthetic layer (see the original project's notes).

pub struct Quality {
    pub name: &'static str,
    pub stars: usize,
    /// % output error, normal weights
    pub typical: f64,
    /// % output error, weights with outliers
    pub outliers: f64,
    /// % of a BF16 file, for the layers it quantizes
    pub size: u32,
}

const fn q(name: &'static str, stars: usize, typical: f64, outliers: f64, size: u32) -> Quality {
    Quality { name, stars, typical, outliers, size }
}

pub const FORMATS: &[(&str, Quality)] = &[
    ("int8_convrot", q("INT8 ConvRot", 5, 1.1, 1.1, 50)),
    ("int8_plain", q("INT8 mixed precision (row scaling)", 4, 1.1, 4.0, 50)),
    ("w6a8", q("W6A8", 5, 2.2, 2.0, 41)),
    ("mxfp8", q("MXFP8", 4, 2.7, 2.6, 52)),
    ("fp8", q("FP8", 4, 3.7, 3.7, 50)),
    ("w5a8", q("W5A8", 4, 4.1, 3.6, 35)),
    ("w4a8", q("W4A8", 3, 7.3, 6.8, 28)),
    ("nvfp4", q("NVFP4", 3, 9.5, 9.0, 28)),
    ("int4_convrot", q("INT4 ConvRot (pick layers), the INT4 layers", 2, 14.2, 12.2, 28)),
    ("w3a8", q("W3A8", 2, 14.9, 13.6, 22)),
    ("int4_ctq", q("INT4 ConvRot (ctq)", 1, 20.3, 19.0, 25)),
];

pub const GGUF_TYPES: &[Quality] = &[
    q("Q8_0", 5, 0.5, 1.2, 53),
    q("Q6_K", 4, 1.8, 3.3, 41),
    q("Q5_K", 4, 3.6, 5.0, 34),
    q("Q5_1", 4, 3.8, 5.2, 38),
    q("Q4_K", 3, 7.1, 10.0, 28),
    q("Q4_0", 2, 8.6, 15.3, 28),
    q("Q3_K", 2, 15.0, 15.5, 21),
    q("Q2_K", 1, 29.7, 24.8, 16),
];

pub fn stars(n: usize) -> String {
    "★".repeat(n) + &"☆".repeat(5 - n)
}

/// Short suffix for a format's radio button.
pub fn label_hint(key: &str) -> String {
    if key == "gguf" {
        return "★ to ★★★★★ by type".into();
    }
    FORMATS
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, q)| format!("{} · {}% size", stars(q.stars), q.size))
        .unwrap_or_default()
}

pub fn comparison_markdown() -> String {
    let rows = |items: Vec<&Quality>| {
        items
            .iter()
            .map(|q| {
                format!(
                    "| {} | {} | {:.1}% | {:.1}% | {}% |",
                    q.name,
                    stars(q.stars),
                    q.typical,
                    q.outliers,
                    q.size
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let head = "| Format | Quality | Error, typical | Error, with outliers | Size vs BF16 |\n|---|---|---|---|---|\n";
    let mut best: Vec<&Quality> = FORMATS.iter().map(|(_, q)| q).collect();
    best.sort_by(|a, b| a.typical.total_cmp(&b.typical).then(a.outliers.total_cmp(&b.outliers)));
    format!(
        "**Lower error is better.** Measured on one synthetic layer: how far the layer's output moves \
         after quantizing its weights.\n\n{head}{}\n\n**GGUF, by type**\n\n{head}{}\n\n**Read with care:** \
         this counts weight rounding only. At run time the formats that also quantize activations lose a \
         bit more, INT4 ConvRot (4-bit activations) most of all. Real models differ, and no image quality \
         comparison has been made - check a render before you rely on a small format. Keeping sensitive \
         layers at full precision (model presets) helps every format.",
        rows(best),
        rows(GGUF_TYPES.iter().collect())
    )
}
