//! ConvRot weight quantization: the CPU kernels of `comfy_kitchen` (Apache-2.0),
//! ported so INT4, W3A8/W4A8/W5A8 and INT8 rowwise layers need no PyTorch.
//! Every function works on one row, so callers parallelize over rows.

use rayon::prelude::*;

pub const CONVROT_GROUPSIZE: usize = 256;
pub const INT4_QUANT_GROUPSIZE: usize = 64;
pub const GROUP_SIZE: usize = 16;

/// W_rot = W @ H, H the normalized regular Hadamard matrix (4x4 kron powers),
/// applied to each 256-wide group as radix-4 butterflies.
pub fn rotate_row(row: &mut [f32]) {
    debug_assert!(row.len().is_multiple_of(CONVROT_GROUPSIZE));
    for group in row.chunks_exact_mut(CONVROT_GROUPSIZE) {
        let mut stride = 1;
        while stride < CONVROT_GROUPSIZE {
            for base in (0..CONVROT_GROUPSIZE).step_by(stride * 4) {
                for o in base..base + stride {
                    let (a, b, c, d) = (group[o], group[o + stride], group[o + 2 * stride], group[o + 3 * stride]);
                    group[o] = a + b + c - d;
                    group[o + stride] = a + b - c + d;
                    group[o + 2 * stride] = a - b + c + d;
                    group[o + 3 * stride] = -a + b + c + d;
                }
            }
            stride *= 4;
        }
        for v in group.iter_mut() {
            *v *= 1.0 / 16.0; // 1 / sqrt(256)
        }
    }
}

/// The same rotation over 64-wide groups, for ctq's INT8 fallback in W6A8 files.
pub fn rotate_row_64(row: &mut [f32]) {
    debug_assert!(row.len().is_multiple_of(64));
    for group in row.chunks_exact_mut(64) {
        for stride in [1, 4, 16] {
            for base in (0..64).step_by(stride * 4) {
                for o in base..base + stride {
                    let (a, b, c, d) = (group[o], group[o + stride], group[o + 2 * stride], group[o + 3 * stride]);
                    group[o] = a + b + c - d;
                    group[o + stride] = a + b - c + d;
                    group[o + 2 * stride] = a - b + c + d;
                    group[o + 3 * stride] = -a + b + c + d;
                }
            }
        }
        for v in group.iter_mut() {
            *v *= 1.0 / 8.0; // 1 / sqrt(64)
        }
    }
}

fn absmax(row: &[f32]) -> f32 {
    row.iter().fold(0.0f32, |a, &v| a.max(v.abs()))
}

/// The stored row scales, from a row's largest magnitude.
pub(crate) fn int8_scale(largest: f32) -> f32 {
    (largest / 127.0).max(1e-30)
}
pub(crate) fn int4_scale(largest: f32) -> f32 {
    largest.max(1e-10) / 7.0
}
pub(crate) fn channel_scale(largest: f32) -> f32 {
    (largest / 127.0).max(1e-8)
}

/// Per-row INT8 ("int8_tensorwise" per channel): codes and scale.
pub fn int8_row(row: &[f32], codes: &mut [u8]) -> f32 {
    let scale = int8_scale(absmax(row));
    let math = if scale == 0.0 { f32::MIN_POSITIVE } else { scale };
    for (c, &v) in codes.iter_mut().zip(row) {
        *c = (v / math).round_ties_even().clamp(-128.0, 127.0) as i8 as u8;
    }
    scale
}

/// ConvRot W4A4: rotate, then signed INT4 in [-7, 7] packed low nibble first.
pub fn int4_row(row: &mut [f32], packed: &mut [u8]) -> f32 {
    rotate_row(row);
    let scale = int4_scale(absmax(row));
    for (p, pair) in packed.iter_mut().zip(row.chunks_exact(2)) {
        let q = |v: f32| (v / scale).round_ties_even().clamp(-7.0, 7.0) as i8 as u8 & 0x0F;
        *p = q(pair[0]) | (q(pair[1]) << 4);
    }
    scale
}

// ------------------------------------------------------- grouped W3A8/W4A8/W5A8

const LUT16: [f32; 16] = [
    -0.980602, -0.794529, -0.638165, -0.500986, -0.377321, -0.263187, -0.155210, -0.050720, 0.052541, 0.156985,
    0.265284, 0.379533, 0.502636, 0.638953, 0.794876, 0.980671,
];
const LUT8: [f32; 8] = [-0.923975, -0.594572, -0.336347, -0.109145, 0.109145, 0.336347, 0.594572, 0.923975];
const KURTOSIS_GATE: f64 = -0.1;
const KURTOSIS_SAMPLE: usize = 1 << 19;
const CODEBOOK_SAMPLE_ELEMS: usize = 1 << 22;
const FIT_SAMPLE: usize = 300_000;

/// MT19937 as torch's CPU generator uses it for `randint`.
struct Mt19937 {
    state: [u32; 624],
    next: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            state[i] = 1812433253u32.wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Self { state, next: 624 }
    }
    fn next_u32(&mut self) -> u32 {
        if self.next >= 624 {
            for i in 0..624 {
                let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
                let mut v = self.state[(i + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.state[i] = v;
            }
            self.next = 0;
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }
}

fn random_sample(x: &[f32], n: usize) -> Vec<f32> {
    let mut rng = Mt19937::new(0);
    (0..n).map(|_| x[(rng.next_u32() as u64 % x.len() as u64) as usize]).collect()
}

#[cfg(test)]
fn nearest(codebook: &[f32], v: f32) -> usize {
    let pos = codebook.partition_point(|&c| c < v);
    let last = codebook.len() - 1;
    let (lo, hi) = (pos.saturating_sub(1).min(last), pos.min(last));
    if (v - codebook[hi]).abs() < (v - codebook[lo]).abs() {
        hi
    } else {
        lo
    }
}

/// Lloyd-Max fit, for heavy-tailed layers only.
fn fit_codebook(normalized: &[f32], levels: usize) -> Vec<f32> {
    let samples =
        if normalized.len() > FIT_SAMPLE { random_sample(normalized, FIT_SAMPLE) } else { normalized.to_vec() };
    let mut sorted = samples.clone();
    sorted.sort_by(f32::total_cmp);
    let mut codebook: Vec<f32> = (0..levels)
        .map(|i| {
            let pos = i as f64 / (levels - 1) as f64 * (sorted.len() - 1) as f64;
            let (lo, frac) = (pos.floor() as usize, (pos - pos.floor()) as f32);
            let hi = (lo + 1).min(sorted.len() - 1);
            sorted[lo] + (sorted[hi] - sorted[lo]) * frac
        })
        .collect();
    for _ in 0..25 {
        let mut sum = vec![0f64; levels];
        let mut count = vec![0usize; levels];
        for &s in &samples {
            let mut best = 0;
            for i in 1..levels {
                if (s - codebook[i]).abs() < (s - codebook[best]).abs() {
                    best = i;
                }
            }
            sum[best] += s as f64;
            count[best] += 1;
        }
        for i in 0..levels {
            if count[i] > 0 {
                codebook[i] = (sum[i] / count[i] as f64) as f32;
            }
        }
    }
    codebook
}

/// One codebook for the whole tensor, from evenly strided rows.
pub fn decide_codebook(weight: &[f32], k: usize, bits: u32) -> Vec<f32> {
    let n = weight.len() / k;
    let max_rows = (CODEBOOK_SAMPLE_ELEMS / k).max(1);
    let rows: Vec<usize> = if n > max_rows {
        if max_rows == 1 {
            vec![0]
        } else {
            (0..max_rows).map(|i| (i as f64 * (n - 1) as f64 / (max_rows - 1) as f64) as usize).collect()
        }
    } else {
        (0..n).collect()
    };
    let mut normalized = vec![0f32; rows.len() * k];
    normalized.par_chunks_mut(k).zip(rows.par_iter()).for_each(|(out, &r)| {
        out.copy_from_slice(&weight[r * k..(r + 1) * k]);
        rotate_row(out);
        for g in out.chunks_exact_mut(GROUP_SIZE) {
            let m = absmax(g).max(1e-8);
            g.iter_mut().for_each(|v| *v /= m);
        }
    });
    let sample = if normalized.len() > KURTOSIS_SAMPLE {
        random_sample(&normalized, KURTOSIS_SAMPLE)
    } else {
        normalized.clone()
    };
    let len = sample.len() as f64;
    let mean = sample.iter().map(|&v| v as f64).sum::<f64>() / len;
    let var = sample.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / (len - 1.0).max(1.0);
    let std = var.sqrt() + 1e-9;
    let kurtosis = sample.iter().map(|&v| ((v as f64 - mean) / std).powi(4)).sum::<f64>() / len - 3.0;
    let levels = 1usize << bits;
    if kurtosis <= KURTOSIS_GATE {
        if levels == 16 {
            LUT16.to_vec()
        } else {
            LUT8.to_vec()
        }
    } else {
        fit_codebook(&normalized, levels)
    }
}

/// f32 -> float8_e4m3fn, round half to even.
pub fn f32_to_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    let a = x.abs();
    if !a.is_finite() || a >= 464.0 {
        return sign | 0x7F;
    }
    if a < 2f32.powi(-6) {
        // subnormal: steps of 2^-9; 8 steps rolls over into the first normal
        return sign | (a / 2f32.powi(-9)).round_ties_even() as u8;
    }
    let mut exp = ((a.to_bits() >> 23) as i32) - 127;
    let mut mant = ((a / 2f32.powi(exp) - 1.0) * 8.0).round_ties_even() as i32;
    if mant == 8 {
        mant = 0;
        exp += 1;
    }
    let code = (((exp + 7) << 3) | mant) as u8;
    sign | code.min(0x7E)
}

pub struct Grouped<'a> {
    pub bits: u32,
    /// None for the uniform 5-bit layout
    pub codebook: Option<&'a [f32]>,
}

impl Grouped<'_> {
    pub fn packed_row_bytes(&self, k: usize) -> usize {
        k * self.bits as usize / 8
    }

    /// Largest uniform level: 6 bits stores -31..=31, 5 bits -15..=15.
    pub fn uniform_max(&self) -> i32 {
        if self.bits == 6 {
            31
        } else {
            15
        }
    }

    /// The stored levels, ascending.
    pub fn levels(&self) -> Vec<f32> {
        match self.codebook {
            Some(c) => c.to_vec(),
            None => (-self.uniform_max()..=self.uniform_max()).map(|v| v as f32).collect(),
        }
    }

    /// Encode one unrotated row: returns s_channel, fills `packed` and `s_rel` (e4m3).
    pub fn encode_row(&self, row: &mut [f32], packed: &mut [u8], s_rel: &mut [u8]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2.
            return unsafe { encode_avx2(self, row, packed, s_rel) };
        }
        encode(self, row, packed, s_rel)
    }
}

// ------------------------------------------------------------ grouped encoder
// Written over arrays of 16 lanes so the compiler can vectorize it. No fused
// multiply-add and the same summation order as comfy_kitchen: the bytes match.

type Lanes = [f32; GROUP_SIZE];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn encode_avx2(enc: &Grouped, row: &mut [f32], packed: &mut [u8], s_rel: &mut [u8]) -> f32 {
    encode(enc, row, packed, s_rel)
}

#[inline(always)]
fn transpose16(m: &mut [f32; CONVROT_GROUPSIZE]) {
    for i in 0..16 {
        for j in i + 1..16 {
            m.swap(i * 16 + j, j * 16 + i);
        }
    }
}

/// The strides 1 and 4 steps of the 16-point transform, on 16 columns at once.
#[inline(always)]
fn columns(m: &mut [f32; CONVROT_GROUPSIZE]) {
    for stride in [1usize, 4] {
        for base in (0..16).step_by(stride * 4) {
            for r in base..base + stride {
                let at = [r, r + stride, r + 2 * stride, r + 3 * stride].map(|v| v * 16);
                let lane = |i: usize| -> Lanes { m[i..i + 16].try_into().expect("16 values") };
                let [a, b, c, d] = at.map(lane);
                let mut out = [[0f32; 16]; 4];
                for i in 0..16 {
                    out[0][i] = a[i] + b[i] + c[i] - d[i];
                    out[1][i] = a[i] + b[i] - c[i] + d[i];
                    out[2][i] = a[i] - b[i] + c[i] + d[i];
                    out[3][i] = -a[i] + b[i] + c[i] + d[i];
                }
                for (i, values) in at.into_iter().zip(out) {
                    m[i..i + 16].copy_from_slice(&values);
                }
            }
        }
    }
}

/// `rotate_row`, arranged so that 16 columns go through each step together.
#[inline(always)]
fn rotate_wide(row: &mut [f32]) {
    for group in row.chunks_exact_mut(CONVROT_GROUPSIZE) {
        let group: &mut [f32; CONVROT_GROUPSIZE] = group.try_into().expect("a whole group");
        transpose16(group);
        columns(group); // strides 1, 4
        transpose16(group);
        columns(group); // strides 16, 64
        for v in group.iter_mut() {
            *v *= 1.0 / 16.0;
        }
    }
}

/// The nearest of the ascending `levels` for each lane, the lower one on a tie:
/// (index, level).
#[inline(always)]
fn nearest_lanes(levels: &[f32], v: &Lanes) -> ([i32; 16], Lanes) {
    let last = levels.len() - 1;
    let (mut below, mut lo, mut hi) = ([0i32; 16], [levels[0]; 16], [levels[last]; 16]);
    for &l in levels {
        for i in 0..16 {
            let under = l < v[i];
            below[i] += under as i32;
            lo[i] = if under { l } else { lo[i] };
        }
    }
    for &l in levels.iter().rev() {
        for i in 0..16 {
            hi[i] = if l < v[i] { hi[i] } else { l };
        }
    }
    let (mut index, mut value) = ([0i32; 16], [0f32; 16]);
    for i in 0..16 {
        let up = (v[i] - hi[i]).abs() < (v[i] - lo[i]).abs();
        index[i] = if up { below[i].min(last as i32) } else { (below[i] - 1).max(0) };
        value[i] = if up { hi[i] } else { lo[i] };
    }
    (index, value)
}

/// The level assigned to each of `group / scale`.
#[inline(always)]
fn assign(codebook: Option<&[f32]>, max: f32, group: &Lanes, scale: f32) -> Lanes {
    let mut v = [0f32; 16];
    for i in 0..16 {
        v[i] = group[i] / scale;
    }
    match codebook {
        Some(c) => nearest_lanes(c, &v).1,
        None => {
            for x in v.iter_mut() {
                *x = x.round_ties_even().clamp(-max, max);
            }
            v
        }
    }
}

/// Sixteen codes into the bit planes of group `gi` of a row of `k`.
#[inline(always)]
fn pack_group(q: &[u8; 16], bits: u32, gi: usize, k: usize, packed: &mut [u8]) {
    let two_bits = |c: &[u8], shift: u32| (0..4).fold(0, |b, i| b | ((c[i] >> shift) & 3) << (2 * i));
    let one_bit = |c: &[u8], shift: u32| (0..8).fold(0, |b, i| b | ((c[i] >> shift) & 1) << i);
    if bits == 3 {
        for j in 0..4 {
            packed[gi * 4 + j] = two_bits(&q[4 * j..], 0);
        }
        for j in 0..2 {
            packed[k / 4 + gi * 2 + j] = one_bit(&q[8 * j..], 2);
        }
        return;
    }
    for j in 0..8 {
        packed[gi * 8 + j] = (q[2 * j] & 15) | (q[2 * j + 1] << 4);
    }
    if bits == 5 {
        for j in 0..2 {
            packed[k / 2 + gi * 2 + j] = one_bit(&q[8 * j..], 4);
        }
    }
    if bits == 6 {
        for j in 0..4 {
            packed[k / 2 + gi * 4 + j] = two_bits(&q[4 * j..], 4);
        }
    }
}

#[inline(always)]
fn encode(enc: &Grouped, row: &mut [f32], packed: &mut [u8], s_rel: &mut [u8]) -> f32 {
    let k = row.len();
    rotate_wide(row);
    let uniform = enc.codebook.is_none();
    let max = enc.uniform_max() as f32;
    let mut table = [0f32; 63];
    let count = match enc.codebook {
        Some(c) => {
            table[..c.len()].copy_from_slice(c);
            c.len()
        }
        None => {
            let count = 2 * enc.uniform_max() as usize + 1;
            for (i, v) in table[..count].iter_mut().enumerate() {
                *v = i as f32 - max;
            }
            count
        }
    };
    let table = &table[..count];
    let mut scales = vec![0f32; k / GROUP_SIZE];
    let mut shifted_max = 0f32;
    for (group, out) in row.chunks_exact(GROUP_SIZE).zip(&mut scales) {
        let group: &Lanes = group.try_into().expect("16 values");
        let amax = group.iter().fold(0f32, |a, v| a.max(v.abs()));
        let mut scale = if uniform { (amax / max).max(1e-8) } else { amax.max(1e-8) };
        let mut q = assign(enc.codebook, max, group, scale);
        for _ in 0..2 {
            let (mut num, mut den) = (0f32, 0f32);
            for i in 0..16 {
                num += group[i] * q[i];
                den += q[i] * q[i];
            }
            scale = (num / den.max(1e-8)).max(1e-8);
            q = assign(enc.codebook, max, group, scale);
        }
        *out = scale;
        for v in q {
            shifted_max = shifted_max.max((v * scale).abs());
        }
    }
    let s_channel = channel_scale(shifted_max);
    let mut levels = [0f32; 63];
    let levels = &mut levels[..count];
    for (gi, group) in row.chunks_exact(GROUP_SIZE).enumerate() {
        let base = f32_to_e4m3(scales[gi] / s_channel);
        let mut wanted = [0f32; 16];
        for i in 0..16 {
            wanted[i] = group[i] / s_channel;
        }
        // uniform levels also try neighbouring e4m3 scales
        let candidates = scale_candidates(base);
        let (mut best, mut best_index) = (0f32, [0i32; 16]);
        for (ci, &candidate) in candidates[..candidate_count(enc.bits, uniform)].iter().enumerate() {
            let s = crate::checkpoint_file::fp8_e4m3fn(candidate);
            for (l, &t) in levels.iter_mut().zip(table) {
                *l = (t * s).round_ties_even().clamp(-127.0, 127.0);
            }
            let (index, value) = nearest_lanes(levels, &wanted);
            let mut error = 0f32;
            for i in 0..16 {
                let d = value[i] - wanted[i];
                error += d * d;
            }
            if ci == 0 || error < best {
                best = error;
                s_rel[gi] = candidate;
                best_index = index;
            }
        }
        let mut q = [0u8; 16];
        for i in 0..16 {
            q[i] = best_index[i] as u8 + u8::from(uniform); // level index -> stored code
        }
        pack_group(&q, enc.bits, gi, k, packed);
    }
    s_channel
}

/// e4m3 codes around `base`, nearest first, so that ties keep the closer scale.
fn scale_candidates(base: u8) -> [u8; 9] {
    std::array::from_fn(|i| {
        let step = i.div_ceil(2) as u8;
        if i % 2 == 1 {
            base.saturating_sub(step).max(1)
        } else {
            base.saturating_add(step).min(0x7E)
        }
    })
}

/// How many of them to try: W6A8 searches four codes each way, W5A8 one (as
/// comfy-kitchen does), and the codebook formats only the fitted scale.
fn candidate_count(bits: u32, uniform: bool) -> usize {
    match (uniform, bits) {
        (false, _) => 1,
        (true, 6) => 9,
        (true, _) => 3,
    }
}

/// Bit planes: 4 = nibbles; 5 and 6 = nibbles + 1- or 2-bit plane;
/// 3 = 2-bit + 1-bit planes.
pub(crate) fn pack_codes<T: Copy + Into<usize>>(codes: &[T], bits: u32, out: &mut [u8]) {
    out.fill(0);
    let k = codes.len();
    for (c, &v) in codes.iter().enumerate() {
        let v = v.into() as u8;
        match bits {
            3 => {
                out[c / 4] |= (v & 3) << (2 * (c % 4));
                out[k / 4 + c / 8] |= ((v >> 2) & 1) << (c % 8);
            }
            4 => out[c / 2] |= (v & 15) << (4 * (c % 2)),
            5 => {
                out[c / 2] |= (v & 15) << (4 * (c % 2));
                out[k / 2 + c / 8] |= ((v >> 4) & 1) << (c % 8);
            }
            6 => {
                out[c / 2] |= (v & 15) << (4 * (c % 2));
                out[k / 2 + c / 4] |= ((v >> 4) & 3) << (2 * (c % 4));
            }
            _ => unreachable!("only 3 to 6 bits are produced"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_is_orthogonal_and_self_inverse() {
        let row: Vec<f32> = (0..512).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let mut r = row.clone();
        rotate_row(&mut r);
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>();
        assert!((norm(&r) - norm(&row)).abs() < 1e-2);
        rotate_row(&mut r);
        assert!(r.iter().zip(&row).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn e4m3_round_trips_every_finite_code() {
        for code in 0u8..=0x7E {
            assert_eq!(f32_to_e4m3(crate::checkpoint_file::fp8_e4m3fn(code)), code);
        }
        assert_eq!(f32_to_e4m3(1.0625), f32_to_e4m3(1.0)); // half way rounds to even
    }

    /// The plain version of the encoder, to hold the fast one to.
    fn reference(enc: &Grouped, row: &mut [f32], packed: &mut [u8], s_rel: &mut [u8]) -> f32 {
        #[allow(non_snake_case)]
        let LMAX = enc.uniform_max();
        let k = row.len();
        rotate_row(row);
        let uniform = enc.codebook.is_none();
        let uniform_table: Vec<f32>;
        let table: &[f32] = match enc.codebook {
            Some(c) => c,
            None => {
                uniform_table = (-LMAX..=LMAX).map(|v| v as f32).collect();
                &uniform_table
            }
        };
        let assign = |v: f32| -> usize {
            if uniform {
                (v.round_ties_even().clamp(-LMAX as f32, LMAX as f32) as i32 + LMAX) as usize
            } else {
                nearest(table, v)
            }
        };
        let groups = k / GROUP_SIZE;
        let mut scales = vec![0f32; groups];
        let mut q = vec![0usize; k];
        let mut shifted_max = 0.0f32;
        for (gi, g) in row.chunks_exact(GROUP_SIZE).enumerate() {
            let q = &mut q[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE];
            let amax = absmax(g);
            let mut scale = if uniform { (amax / LMAX as f32).max(1e-8) } else { amax.max(1e-8) };
            for (c, &v) in q.iter_mut().zip(g) {
                *c = assign(v / scale);
            }
            for _ in 0..2 {
                let (mut num, mut den) = (0.0f32, 0.0f32);
                for (&c, &v) in q.iter().zip(g) {
                    num += v * table[c];
                    den += table[c] * table[c];
                }
                scale = (num / den.max(1e-8)).max(1e-8);
                for (c, &v) in q.iter_mut().zip(g) {
                    *c = assign(v / scale);
                }
            }
            scales[gi] = scale;
            for &c in q.iter() {
                shifted_max = shifted_max.max((table[c] * scale).abs());
            }
        }
        let s_channel = channel_scale(shifted_max);
        let mut levels = vec![0f32; table.len()];
        let mut target = [0f32; GROUP_SIZE];
        let mut idx = [0usize; GROUP_SIZE];
        for (gi, g) in row.chunks_exact(GROUP_SIZE).enumerate() {
            let base = f32_to_e4m3(scales[gi] / s_channel);
            for (t, &v) in target.iter_mut().zip(g) {
                *t = v / s_channel;
            }
            // uniform levels also try neighbouring e4m3 scales
            let candidates = scale_candidates(base);
            let n_candidates = candidate_count(enc.bits, uniform);
            let mut best_err = f32::INFINITY;
            for (ci, &cand) in candidates[..n_candidates].iter().enumerate() {
                let s = crate::checkpoint_file::fp8_e4m3fn(cand);
                for (l, &t) in levels.iter_mut().zip(table) {
                    *l = (t * s).round_ties_even().clamp(-127.0, 127.0);
                }
                let mut err = 0.0f32;
                for (i, &t) in idx.iter_mut().zip(&target) {
                    *i = nearest(&levels, t);
                    let d = levels[*i] - t;
                    err += d * d;
                }
                if ci == 0 || err < best_err {
                    best_err = err;
                    s_rel[gi] = cand;
                    q[gi * GROUP_SIZE..(gi + 1) * GROUP_SIZE].copy_from_slice(&idx);
                }
            }
        }
        if uniform {
            q.iter_mut().for_each(|c| *c += 1); // level index -> stored code q+L+1
        }
        pack_codes(&q, enc.bits, packed);
        s_channel
    }

    #[test]
    fn fast_encoder_matches_the_plain_one() {
        let k = 768;
        let mut state = 1u32;
        let mut random = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for row_index in 0..40 {
            let scale = [1.0, 1e-3, 1e3, 0.0][row_index % 4];
            let row: Vec<f32> = (0..k).map(|i| random().powi(1 + 2 * (i % 3) as i32) * scale).collect();
            for bits in 3..=6 {
                let book = (bits < 5).then(|| if bits == 3 { LUT8.to_vec() } else { LUT16.to_vec() });
                let enc = Grouped { bits, codebook: book.as_deref() };
                let run = |f: &dyn Fn(&mut [f32], &mut [u8], &mut [u8]) -> f32| {
                    let (mut p, mut s) = (vec![0u8; enc.packed_row_bytes(k)], vec![0u8; k / 16]);
                    let channel = f(&mut row.clone(), &mut p, &mut s);
                    (channel.to_bits(), p, s)
                };
                let plain = run(&|r, p, s| reference(&enc, r, p, s));
                assert_eq!(run(&|r, p, s| enc.encode_row(r, p, s)), plain, "{bits} bits, row {row_index}");
                assert_eq!(run(&|r, p, s| encode(&enc, r, p, s)), plain, "{bits} bits without AVX2");
            }
        }
    }
}
