//! ggml tensor types, their block sizes, and llama.cpp's file types.

macro_rules! ggml_types {
    ($($name:ident = $id:expr, $block:expr, $bytes:expr;)+) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum GgmlType { $($name),+ }

        impl GgmlType {
            pub const ALL: &'static [GgmlType] = &[$(GgmlType::$name),+];
            pub fn id(self) -> u32 { match self { $(Self::$name => $id),+ } }
            pub fn name(self) -> &'static str { match self { $(Self::$name => stringify!($name)),+ } }
            /// (elements per block, bytes per block)
            pub fn block(self) -> (usize, usize) { match self { $(Self::$name => ($block, $bytes)),+ } }
        }
    };
}

ggml_types! {
    F32 = 0, 1, 4;
    F16 = 1, 1, 2;
    Q4_0 = 2, 32, 18;
    Q4_1 = 3, 32, 20;
    Q5_0 = 6, 32, 22;
    Q5_1 = 7, 32, 24;
    Q8_0 = 8, 32, 34;
    Q8_1 = 9, 32, 40;
    Q2_K = 10, 256, 84;
    Q3_K = 11, 256, 110;
    Q4_K = 12, 256, 144;
    Q5_K = 13, 256, 176;
    Q6_K = 14, 256, 210;
    Q8_K = 15, 256, 292;
    IQ2_XXS = 16, 256, 66;
    IQ2_XS = 17, 256, 74;
    IQ3_XXS = 18, 256, 98;
    IQ1_S = 19, 256, 50;
    IQ4_NL = 20, 32, 18;
    IQ3_S = 21, 256, 110;
    IQ2_S = 22, 256, 82;
    IQ4_XS = 23, 256, 136;
    I8 = 24, 1, 1;
    I16 = 25, 1, 2;
    I32 = 26, 1, 4;
    I64 = 27, 1, 8;
    F64 = 28, 1, 8;
    IQ1_M = 29, 256, 56;
    BF16 = 30, 1, 2;
    TQ1_0 = 34, 256, 54;
    TQ2_0 = 35, 256, 66;
    MXFP4 = 39, 32, 17;
    NVFP4 = 40, 64, 36;
    Q1_0 = 41, 128, 18;
}

impl GgmlType {
    pub fn from_id(id: u32) -> Option<Self> {
        Self::ALL.iter().copied().find(|t| t.id() == id)
    }
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|t| t.name() == name)
    }
    /// Bytes for a row of `width` elements, if it is a whole number of blocks.
    pub fn row_bytes(self, width: usize) -> Option<usize> {
        let (b, s) = self.block();
        width.is_multiple_of(b).then(|| width / b * s)
    }
    pub fn bytes_per_element(self) -> f64 {
        let (b, s) = self.block();
        s as f64 / b as f64
    }
}

/// llama.cpp's `llama_ftype` values, by the name after `MOSTLY_`.
const FILE_TYPES: &[(&str, u32)] = &[
    ("F16", 1),
    ("Q4_0", 2),
    ("Q4_1", 3),
    ("Q8_0", 7),
    ("Q5_0", 8),
    ("Q5_1", 9),
    ("Q2_K", 10),
    ("Q3_K_S", 11),
    ("Q3_K_M", 12),
    ("Q3_K_L", 13),
    ("Q4_K_S", 14),
    ("Q4_K_M", 15),
    ("Q5_K_S", 16),
    ("Q5_K_M", 17),
    ("Q6_K", 18),
    ("IQ2_XXS", 19),
    ("IQ2_XS", 20),
    ("Q2_K_S", 21),
    ("IQ3_XS", 22),
    ("IQ3_XXS", 23),
    ("IQ1_S", 24),
    ("IQ4_NL", 25),
    ("IQ3_S", 26),
    ("IQ3_M", 27),
    ("IQ2_S", 28),
    ("IQ2_M", 29),
    ("IQ4_XS", 30),
    ("IQ1_M", 31),
    ("BF16", 32),
];

pub fn file_type_id(name: &str) -> Option<u32> {
    FILE_TYPES.iter().find(|(n, _)| *n == name).map(|(_, id)| *id)
}

pub fn file_type_name(id: u32) -> Option<String> {
    if id == 0 {
        return Some("ALL_F32".into());
    }
    FILE_TYPES.iter().find(|(_, i)| *i == id).map(|(n, _)| format!("MOSTLY_{n}"))
}
