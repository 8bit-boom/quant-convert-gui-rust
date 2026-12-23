//! IQ-quant decoders (needed to measure what llama-quantize produced). The
//! codebooks come from gguf-py / ggml (MIT, (c) Georgi Gerganov).

use super::quantize::read_f16;
use super::GgmlType;

const GRID_IQ2_XXS: &[u8] = include_bytes!("../../assets/iq/iq2_xxs.bin");
const GRID_IQ2_XS: &[u8] = include_bytes!("../../assets/iq/iq2_xs.bin");
const GRID_IQ2_S: &[u8] = include_bytes!("../../assets/iq/iq2_s.bin");
const GRID_IQ3_XXS: &[u8] = include_bytes!("../../assets/iq/iq3_xxs.bin");
const GRID_IQ3_S: &[u8] = include_bytes!("../../assets/iq/iq3_s.bin");
const GRID_IQ1_S: &[u8] = include_bytes!("../../assets/iq/iq1_s.bin");
const KSIGNS: &[u8] = include_bytes!("../../assets/iq/ksigns.bin");
const IQ4: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

pub fn is_iq(t: GgmlType) -> bool {
    use GgmlType::*;
    matches!(t, IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S | IQ1_S | IQ1_M | IQ4_NL | IQ4_XS)
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

fn nibble(b: &[u8], i: usize) -> u8 {
    (b[i / 2] >> (4 * (i % 2))) & 0x0F
}

/// +1 when bit `i` of `bits` is clear, else -1.
fn sign(bits: u8, i: usize) -> f32 {
    if (bits >> i) & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Codebook entry `index` of a table of `N`-long vectors.
fn entry<const N: usize>(table: &[u8], index: usize) -> [f32; N] {
    std::array::from_fn(|j| table[index * N + j] as i8 as f32)
}

/// Decode one block of an IQ type.
pub(super) fn dequantize_block(t: GgmlType, b: &[u8], out: &mut [f32]) {
    use GgmlType::*;
    match t {
        IQ2_XXS => {
            let d = read_f16(b);
            for g in 0..8 {
                let at = 2 + g * 8;
                let w = u32_at(b, at + 4);
                let db = d * (0.5 + (w >> 28) as f32) * 0.25;
                for k in 0..4 {
                    let grid: [f32; 8] = entry(GRID_IQ2_XXS, b[at + k] as usize);
                    let signs = KSIGNS[((w >> (7 * k)) & 127) as usize];
                    for j in 0..8 {
                        out[g * 32 + k * 8 + j] = db * grid[j] * sign(signs, j);
                    }
                }
            }
        }
        IQ2_XS => {
            let d = read_f16(b);
            for i in 0..32 {
                let q = u16_at(b, 2 + 2 * i);
                let db = d * (0.5 + nibble(&b[66..], i / 2) as f32) * 0.25;
                let grid: [f32; 8] = entry(GRID_IQ2_XS, (q & 511) as usize);
                let signs = KSIGNS[(q >> 9) as usize];
                for j in 0..8 {
                    out[i * 8 + j] = db * grid[j] * sign(signs, j);
                }
            }
        }
        IQ2_S => {
            let d = read_f16(b);
            let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
            for i in 0..32 {
                let high = ((qh[i / 4] >> (2 * (i % 4))) & 3) as usize;
                let db = d * (0.5 + nibble(scales, i / 2) as f32) * 0.25;
                let grid: [f32; 8] = entry(GRID_IQ2_S, qs[i] as usize | (high << 8));
                for j in 0..8 {
                    out[i * 8 + j] = db * grid[j] * sign(signs[i], j);
                }
            }
        }
        IQ3_XXS => {
            let d = read_f16(b);
            for g in 0..8 {
                let s = u32_at(b, 66 + 4 * g);
                let db = d * (0.5 + (s >> 28) as f32) * 0.5;
                for i in 0..8 {
                    let grid: [f32; 4] = entry(GRID_IQ3_XXS, b[2 + g * 8 + i] as usize);
                    let signs = KSIGNS[((s >> (7 * (i / 2))) & 127) as usize];
                    for j in 0..4 {
                        out[g * 32 + i * 4 + j] = db * grid[j] * sign(signs, (i % 2) * 4 + j);
                    }
                }
            }
        }
        IQ3_S => {
            let d = read_f16(b);
            let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
            for i in 0..64 {
                let high = ((qh[i / 8] >> (i % 8)) & 1) as usize;
                let db = d * (1 + 2 * nibble(scales, i / 8) as u32) as f32;
                let grid: [f32; 4] = entry(GRID_IQ3_S, qs[i] as usize | (high << 8));
                for j in 0..4 {
                    out[i * 4 + j] = db * grid[j] * sign(signs[i / 2], (i % 2) * 4 + j);
                }
            }
        }
        IQ1_S => {
            let d = read_f16(b);
            for g in 0..8 {
                let h = u16_at(b, 34 + 2 * g);
                let dl = d * (2 * ((h >> 12) & 7) + 1) as f32;
                let delta = if h & 0x8000 == 0 { 0.125 } else { -0.125 };
                for i in 0..4 {
                    let index = b[2 + g * 4 + i] as usize | ((((h >> (3 * i)) & 7) as usize) << 8);
                    let grid: [f32; 8] = entry(GRID_IQ1_S, index);
                    for j in 0..8 {
                        out[g * 32 + i * 8 + j] = dl * (grid[j] + delta);
                    }
                }
            }
        }
        IQ1_M => {
            let (qs, qh, scales) = (&b[..32], &b[32..48], &b[48..56]);
            let words: [u16; 4] = std::array::from_fn(|i| u16_at(scales, 2 * i));
            let half = (words[0] >> 12) | ((words[1] & 0xF000) >> 8) | ((words[2] & 0xF000) >> 4) | (words[3] & 0xF000);
            let d = read_f16(&half.to_le_bytes());
            for i in 0..32 {
                let h = nibble(qh, i);
                let which = (i / 4) * 2 + (i % 4) / 2;
                let scale = (words[which / 4] >> (3 * (which % 4))) & 7;
                let dl = d * (2 * scale + 1) as f32;
                let delta = if h & 8 == 0 { 0.125 } else { -0.125 };
                let grid: [f32; 8] = entry(GRID_IQ1_S, qs[i] as usize | (((h & 7) as usize) << 8));
                for j in 0..8 {
                    out[i * 8 + j] = dl * (grid[j] + delta);
                }
            }
        }
        IQ4_NL => {
            let d = read_f16(b);
            for i in 0..32 {
                let byte = b[2 + i % 16];
                let q = if i < 16 { byte & 0x0F } else { byte >> 4 };
                out[i] = d * IQ4[q as usize] as f32;
            }
        }
        IQ4_XS => {
            let d = read_f16(b);
            let high = u16_at(b, 2);
            for g in 0..8 {
                let scale = (nibble(&b[4..8], g) | ((((high >> (2 * g)) & 3) as u8) << 4)) as i32 - 32;
                let dl = d * scale as f32;
                for i in 0..32 {
                    let byte = b[8 + g * 16 + i % 16];
                    let q = if i < 16 { byte & 0x0F } else { byte >> 4 };
                    out[g * 32 + i] = dl * IQ4[q as usize] as f32;
                }
            }
        }
        _ => unreachable!("not an IQ type"),
    }
}
