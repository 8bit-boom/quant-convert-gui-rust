//! Block quantizers and dequantizers.
//!
//! The legacy types (Q4_0..Q8_0, BF16) follow `gguf-py`'s `quants.py`; the
//! K-quant encoders follow llama.cpp's reference quantizers in
//! `ggml-quants.c` (no importance matrix). All arithmetic is f32 and sums run
//! in element order so the bytes match those implementations.

use super::types::GgmlType;
use half::f16;
use rayon::prelude::*;

const EPS: f32 = 1e-15;
const QK_K: usize = 256;

fn f16_bytes(v: f32) -> [u8; 2] {
    f16::from_f32(v).to_le_bytes()
}
/// Round to fp16 and back (what d/dmin hold in the block).
fn via_f16(v: f32) -> f32 {
    f16::from_f32(v).to_f32()
}
pub(super) fn read_f16(b: &[u8]) -> f32 {
    f16::from_le_bytes([b[0], b[1]]).to_f32()
}
/// Nearest integer, half to even, clamped.
fn rint_clip(v: f32, lo: i32, hi: i32) -> i32 {
    v.round_ties_even().clamp(lo as f32, hi as f32) as i32
}
fn seq_sum(it: impl Iterator<Item = f32>) -> f32 {
    it.fold(0.0f32, |a, b| a + b)
}
/// First element with the largest magnitude (strict `>` like the C code).
fn first_absmax(x: &[f32]) -> (f32, f32) {
    let mut best = x[0];
    for &v in &x[1..] {
        if v.abs() > best.abs() {
            best = v;
        }
    }
    (best.abs(), best)
}
/// Max floored at +0.
fn pos_max(x: &[f32]) -> f32 {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if m > 0.0 {
        m
    } else {
        0.0
    }
}

// ---------------------------------------------------------------- legacy types

fn bf16_from_f32(v: f32) -> u16 {
    let mut n = v.to_bits();
    if n & 0x7fff_ffff > 0x7f80_0000 {
        n = (n & 0xffff_0000) | (64 << 16);
    }
    ((n as u64 + (0x7fff + ((n >> 16) & 1)) as u64) >> 16) as u16
}

fn q4_0(x: &[f32], out: &mut [u8]) {
    let (_, max) = first_absmax(x);
    let d = max / -8.0;
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    let q = |v: f32| ((v * id) + 8.5).trunc().clamp(0.0, 15.0) as u8;
    out[..2].copy_from_slice(&f16_bytes(d));
    for i in 0..16 {
        out[2 + i] = q(x[i]) | (q(x[16 + i]) << 4);
    }
}

fn min_max(x: &[f32]) -> (f32, f32) {
    x.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)))
}

fn q4_1(x: &[f32], out: &mut [u8]) {
    let (min, max) = min_max(x);
    let d = (max - min) / 15.0;
    let d = if d == 0.0 { 0.0 } else { d }; // never -0
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    let q = |v: f32| ((v - min) * id + 0.5).trunc().clamp(0.0, 15.0) as u8;
    out[..2].copy_from_slice(&f16_bytes(d));
    // which zero is the minimum of +0 and -0 is unspecified: store +0
    out[2..4].copy_from_slice(&f16_bytes(if min == 0.0 { 0.0 } else { min }));
    for i in 0..16 {
        out[4 + i] = q(x[i]) | (q(x[16 + i]) << 4);
    }
}

/// Pack 32 five-bit values: 4 bytes of high bits, then 16 bytes of low nibbles.
fn pack_q5(q: &[u8; 32], qh: &mut [u8], qs: &mut [u8]) {
    qh.fill(0);
    for i in 0..32 {
        qh[i / 8] |= (q[i] >> 4) << (i % 8);
    }
    for i in 0..16 {
        qs[i] = (q[i] & 0x0F) | (q[16 + i] << 4);
    }
}

fn q5_0(x: &[f32], out: &mut [u8]) {
    let (_, max) = first_absmax(x);
    let d = max / -16.0;
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    let mut q = [0u8; 32];
    for i in 0..32 {
        q[i] = ((x[i] * id) + 16.5).trunc().clamp(0.0, 31.0) as u8;
    }
    out[..2].copy_from_slice(&f16_bytes(d));
    let (qh, qs) = out[2..].split_at_mut(4);
    pack_q5(&q, qh, qs);
}

fn q5_1(x: &[f32], out: &mut [u8]) {
    let (min, max) = min_max(x);
    let d = (max - min) / 31.0;
    let d = if d == 0.0 { 0.0 } else { d }; // never -0
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    let mut q = [0u8; 32];
    for i in 0..32 {
        q[i] = ((x[i] - min) * id + 0.5).trunc().clamp(0.0, 31.0) as u8;
    }
    out[..2].copy_from_slice(&f16_bytes(d));
    // which zero is the minimum of +0 and -0 is unspecified: store +0
    out[2..4].copy_from_slice(&f16_bytes(if min == 0.0 { 0.0 } else { min }));
    let (qh, qs) = out[4..].split_at_mut(4);
    pack_q5(&q, qh, qs);
}

fn q8_0(x: &[f32], out: &mut [u8]) {
    let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let d = amax / 127.0;
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    out[..2].copy_from_slice(&f16_bytes(d));
    for i in 0..32 {
        out[2 + i] = (x[i] * id).round() as i32 as i8 as u8; // round half away from zero
    }
}

// ---------------------------------------------------------------- K-quants

/// llama.cpp's make_qkx2_quants: returns (scale, -min), filling `l`.
fn qkx2(
    x: &[f32],
    w: &[f32],
    nmax: i32,
    rmin: f32,
    rdelta: f32,
    nstep: i32,
    use_mad: bool,
    l: &mut [u8],
) -> (f32, f32) {
    let n = x.len();
    let (mut mn, mx) = min_max(x);
    let sum_w = seq_sum(w.iter().copied());
    let sum_x = seq_sum((0..n).map(|i| w[i] * x[i]));
    mn = mn.min(0.0);
    let flat = mx == mn;
    let rng = if flat { 1.0 } else { mx - mn };
    let iscale = nmax as f32 / rng;
    let mut scale = 1.0 / iscale;
    let err_of = |d: f32| if use_mad { d.abs() } else { d * d };
    for i in 0..n {
        l[i] = rint_clip(iscale * (x[i] - mn), 0, nmax) as u8;
    }
    let mut best = seq_sum((0..n).map(|i| w[i] * err_of(scale * l[i] as f32 + mn - x[i])));
    let mut min_cur = mn;
    let mut la = [0f32; 32];
    for s in 0..=nstep {
        // the C code divides by (max - min) with the CURRENT min
        let isc = (rmin + rdelta * s as f32 + nmax as f32) / if flat { 1.0 } else { mx - min_cur };
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..n {
            la[i] = rint_clip(isc * (x[i] - min_cur), 0, nmax) as f32;
            let wl = w[i] * la[i];
            sum_l += wl;
            sum_l2 += wl * la[i];
            sum_xl += wl * x[i];
        }
        let d = sum_w * sum_l2 - sum_l * sum_l;
        if !(d > 0.0) {
            continue;
        }
        let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
        let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
        if this_min > 0.0 {
            this_min = 0.0;
            this_scale = sum_xl / if sum_l2 == 0.0 { 1.0 } else { sum_l2 };
        }
        let err = seq_sum((0..n).map(|i| w[i] * err_of(this_scale * la[i] + this_min - x[i])));
        if err < best {
            for i in 0..n {
                l[i] = la[i] as u8;
            }
            best = err;
            scale = this_scale;
            min_cur = this_min;
        }
    }
    if flat {
        scale = 0.0;
        l[..n].fill(0);
    }
    (scale, -min_cur)
}

/// make_qx_quants(n=16, nmax=32, rmse_type=1) for Q6_K.
fn qx(x: &[f32], nmax: i32, l: &mut [i32]) -> f32 {
    let n = x.len();
    let (amax, mx) = first_absmax(x);
    if amax < EPS {
        l[..n].fill(0);
        return 0.0;
    }
    let iscale = -(nmax as f32) / mx;
    let evaluate = |isc: f32, out: &mut [i32; 16]| {
        let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
        for i in 0..n {
            out[i] = rint_clip(isc * x[i], -nmax, nmax - 1);
            let w = x[i] * x[i];
            let v = out[i] as f32;
            sumlx += w * x[i] * v;
            suml2 += w * v * v;
        }
        (sumlx, suml2)
    };
    let mut cur = [0i32; 16];
    let (sumlx, suml2) = evaluate(iscale, &mut cur);
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;
    let mut trial = [0i32; 16];
    for k in -9i32..10 {
        if k == 0 {
            continue;
        }
        let isc = -(nmax as f32 + 0.1 * k as f32) / mx;
        let (slx, sl2) = evaluate(isc, &mut trial);
        if sl2 > 0.0 && slx * slx > best * sl2 {
            cur = trial;
            scale = slx / sl2;
            best = scale * slx;
        }
    }
    for i in 0..n {
        l[i] = cur[i] + nmax;
    }
    scale
}

/// make_q3_quants(n=16, nmax=4, do_rmse=true): L in [0,7].
fn q3(x: &[f32], l: &mut [i32]) -> f32 {
    const NMAX: i32 = 4;
    let n = x.len();
    let (amax, mx) = first_absmax(x);
    if amax < EPS {
        l[..n].fill(0);
        return 0.0;
    }
    let iscale = -(NMAX as f32) / mx;
    let mut lf = [0f32; 16];
    let mut w = [0f32; 16];
    let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
    for i in 0..n {
        lf[i] = rint_clip(iscale * x[i], -NMAX, NMAX - 1) as f32;
        w[i] = x[i] * x[i];
        sumlx += w[i] * x[i] * lf[i];
        suml2 += w[i] * lf[i] * lf[i];
    }
    for _ in 0..5 {
        for i in 0..n {
            let (xi, wi, li) = (x[i], w[i], lf[i]);
            let slx = sumlx - wi * xi * li;
            if !(slx > 0.0) {
                continue;
            }
            let sl2 = suml2 - wi * li * li;
            let new_l = rint_clip(xi * sl2 / slx, -NMAX, NMAX - 1) as f32;
            if new_l == li {
                continue;
            }
            let slx2 = slx + wi * xi * new_l;
            let sl2b = sl2 + wi * new_l * new_l;
            if sl2b > 0.0 && slx2 * slx2 * suml2 > sumlx * sumlx * sl2b {
                lf[i] = new_l;
                sumlx = slx2;
                suml2 = sl2b;
            }
        }
    }
    let scale = if suml2 > 0.0 { sumlx / suml2 } else { 0.0 };
    for i in 0..n {
        l[i] = lf[i] as i32 + NMAX;
    }
    scale
}

/// qs[l] = L[l] | L[l+32]<<2 | L[l+64]<<4 | L[l+96]<<6, per 128-group.
fn pack_2bit(l: &[i32], qs: &mut [u8]) {
    for h in 0..2 {
        for i in 0..32 {
            let b = h * 128 + i;
            qs[h * 32 + i] = (l[b] | (l[b + 32] << 2) | (l[b + 64] << 4) | (l[b + 96] << 6)) as u8;
        }
    }
}

fn q2_k(x: &[f32], out: &mut [u8]) {
    let mut scales = [0f32; 16];
    let mut mins = [0f32; 16];
    let mut l = [0i32; QK_K];
    for j in 0..16 {
        let xs = &x[j * 16..(j + 1) * 16];
        let mut w = [0f32; 16];
        for i in 0..16 {
            w[i] = xs[i].abs();
        }
        let mut lb = [0u8; 16];
        (scales[j], mins[j]) = qkx2(xs, &w, 3, -0.5, 0.1, 15, true, &mut lb);
        for i in 0..16 {
            l[j * 16 + i] = lb[i] as i32;
        }
    }
    let max_scale = pos_max(&scales);
    let max_min = pos_max(&mins);
    let q4 = 15.0f32;
    let mut sc = [0u8; 16];
    let mut d = 0.0;
    if max_scale > 0.0 {
        let isc = q4 / max_scale;
        for j in 0..16 {
            sc[j] = (isc * scales[j]).round_ties_even() as i32 as u8;
        }
        d = max_scale / q4;
    }
    let mut dmin = 0.0;
    if max_min > 0.0 {
        let imn = q4 / max_min;
        for j in 0..16 {
            sc[j] |= ((imn * mins[j]).round_ties_even() as i32 as u8) << 4;
        }
        dmin = max_min / q4;
    }
    let (d16, dm16) = (via_f16(d), via_f16(dmin));
    for j in 0..16 {
        let dl = d16 * (sc[j] & 0xF) as f32;
        let ml = dm16 * (sc[j] >> 4) as f32;
        if dl != 0.0 {
            for i in 0..16 {
                l[j * 16 + i] = rint_clip((x[j * 16 + i] + ml) / dl, 0, 3);
            }
        }
    }
    out[..16].copy_from_slice(&sc);
    pack_2bit(&l, &mut out[16..80]);
    out[80..82].copy_from_slice(&f16_bytes(d));
    out[82..84].copy_from_slice(&f16_bytes(dmin));
}

fn q3_k(x: &[f32], out: &mut [u8]) {
    let mut scales = [0f32; 16];
    let mut l = [0i32; QK_K];
    for j in 0..16 {
        scales[j] = q3(&x[j * 16..(j + 1) * 16], &mut l[j * 16..(j + 1) * 16]);
    }
    let (_, max_scale) = first_absmax(&scales);
    let ok = max_scale != 0.0;
    let iscale = if ok { -32.0 / max_scale } else { 0.0 };
    let mut sc = [0u8; 12];
    let mut signed = [0i32; 16];
    for j in 0..16 {
        let lj = if ok { rint_clip(iscale * scales[j], -32, 31) + 32 } else { 0 };
        if j < 8 {
            sc[j] |= (lj & 0xF) as u8;
        } else {
            sc[j - 8] |= ((lj & 0xF) << 4) as u8;
        }
        sc[j % 4 + 8] |= ((lj >> 4) << (2 * (j / 4))) as u8;
        signed[j] = lj - 32;
    }
    let d = if ok { 1.0 / iscale } else { 0.0 };
    let d16 = via_f16(d);
    for j in 0..16 {
        let dl = d16 * signed[j] as f32;
        if dl != 0.0 {
            for i in 0..16 {
                l[j * 16 + i] = rint_clip(x[j * 16 + i] / dl, -4, 3) + 4;
            }
        }
    }
    let mut hmask = [0u8; 32];
    for (j, v) in l.iter_mut().enumerate() {
        if *v > 3 {
            hmask[j % 32] |= 1 << (j / 32);
            *v -= 4;
        }
    }
    out[..32].copy_from_slice(&hmask);
    pack_2bit(&l, &mut out[32..96]);
    out[96..108].copy_from_slice(&sc);
    out[108..110].copy_from_slice(&f16_bytes(d));
}

/// Pack 8 six-bit scales and mins into the 12-byte K4 layout.
fn pack_k4_scales(ls: &[i32; 8], lm: &[i32; 8], out: &mut [u8]) {
    out[..12].fill(0);
    for j in 0..8 {
        let (s, m) = (ls[j], lm[j]);
        if j < 4 {
            out[j] = s as u8;
            out[j + 4] = m as u8;
        } else {
            out[j + 4] = ((s & 0xF) | ((m & 0xF) << 4)) as u8;
            out[j - 4] |= ((s >> 4) << 6) as u8;
            out[j] |= ((m >> 4) << 6) as u8;
        }
    }
}

fn unpack_k4_scales(sc: &[u8]) -> ([i32; 8], [i32; 8]) {
    let q: Vec<i32> = sc[..12].iter().map(|&b| b as i32).collect();
    let mut s = [0i32; 8];
    let mut m = [0i32; 8];
    for j in 0..8 {
        if j < 4 {
            s[j] = q[j] & 63;
            m[j] = q[j + 4] & 63;
        } else {
            s[j] = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            m[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    }
    (s, m)
}

fn q45_k(x: &[f32], out: &mut [u8], five: bool) {
    let mut scales = [0f32; 8];
    let mut mins = [0f32; 8];
    let mut l = [0u8; QK_K];
    let nmax = if five { 31 } else { 15 };
    for j in 0..8 {
        let xs = &x[j * 32..(j + 1) * 32];
        let av = (seq_sum(xs.iter().map(|v| v * v)) / 32.0).sqrt();
        let mut w = [0f32; 32];
        for i in 0..32 {
            w[i] = av + xs[i].abs();
        }
        let (rmin, nstep) = if five { (-0.5, 15) } else { (-1.0, 20) };
        (scales[j], mins[j]) = qkx2(xs, &w, nmax, rmin, 0.1, nstep, false, &mut l[j * 32..(j + 1) * 32]);
    }
    let max_scale = pos_max(&scales);
    let max_min = pos_max(&mins);
    let inv_s = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
    let inv_m = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
    let six = |v: f32| v.round_ties_even().min(63.0) as i32;
    let mut ls = [0i32; 8];
    let mut lm = [0i32; 8];
    for j in 0..8 {
        ls[j] = six(inv_s * scales[j]);
        lm[j] = six(inv_m * mins[j]);
    }
    pack_k4_scales(&ls, &lm, &mut out[4..16]);
    let d = max_scale / 63.0;
    let dmin = max_min / 63.0;
    out[..2].copy_from_slice(&f16_bytes(d));
    out[2..4].copy_from_slice(&f16_bytes(dmin));
    let (s_dec, m_dec) = unpack_k4_scales(&out[4..16]);
    for j in 0..8 {
        let dl = via_f16(d) * s_dec[j] as f32;
        let ml = via_f16(dmin) * m_dec[j] as f32;
        if dl != 0.0 {
            for i in j * 32..(j + 1) * 32 {
                l[i] = rint_clip((x[i] + ml) / dl, 0, nmax) as u8;
            }
        }
    }
    // 64-groups: low nibble = first 32 elements, high nibble = next 32
    let body = if five { 48 } else { 16 };
    if five {
        out[16..48].fill(0);
    }
    for n in 0..4 {
        for i in 0..32 {
            let (mut a, mut b) = (l[n * 64 + i], l[n * 64 + 32 + i]);
            if five {
                if a > 15 {
                    a -= 16;
                    out[16 + i] |= 1 << (2 * n);
                }
                if b > 15 {
                    b -= 16;
                    out[16 + i] |= 1 << (2 * n + 1);
                }
            }
            out[body + n * 32 + i] = a | (b << 4);
        }
    }
}

fn q6_k(x: &[f32], out: &mut [u8]) {
    let mut scales = [0f32; 16];
    let mut l = [0i32; QK_K];
    for j in 0..16 {
        scales[j] = qx(&x[j * 16..(j + 1) * 16], 32, &mut l[j * 16..(j + 1) * 16]);
    }
    let (amax, max_scale) = first_absmax(&scales);
    let zero = amax < EPS;
    let iscale = if zero { 0.0 } else { -128.0 / max_scale };
    let d = if zero { 0.0 } else { 1.0 / iscale };
    let mut sc = [0i32; 16];
    if !zero {
        for j in 0..16 {
            sc[j] = (iscale * scales[j]).round_ties_even().min(127.0) as i32;
        }
    }
    for j in 0..16 {
        let dl = via_f16(d) * sc[j] as f32;
        if dl != 0.0 {
            for i in j * 16..(j + 1) * 16 {
                l[i] = rint_clip(x[i] / dl, -32, 31) + 32;
            }
        }
    }
    if zero {
        l.fill(0);
    }
    for h in 0..2 {
        for i in 0..32 {
            let b = h * 128 + i;
            let (a, c, e, g) = (l[b], l[b + 32], l[b + 64], l[b + 96]);
            out[h * 64 + i] = ((a & 0xF) | ((e & 0xF) << 4)) as u8;
            out[h * 64 + 32 + i] = ((c & 0xF) | ((g & 0xF) << 4)) as u8;
            out[128 + h * 32 + i] = ((a >> 4) | ((c >> 4) << 2) | ((e >> 4) << 4) | ((g >> 4) << 6)) as u8;
        }
    }
    for j in 0..16 {
        out[192 + j] = sc[j] as i8 as u8;
    }
    out[208..210].copy_from_slice(&f16_bytes(d));
}

// ---------------------------------------------------------------- entry points

type Encoder = fn(&[f32], &mut [u8]);

fn encoder(t: GgmlType) -> Option<Encoder> {
    use GgmlType::*;
    Some(match t {
        Q4_0 => q4_0,
        Q4_1 => q4_1,
        Q5_0 => q5_0,
        Q5_1 => q5_1,
        Q8_0 => q8_0,
        Q2_K => q2_k,
        Q3_K => q3_k,
        Q4_K => |x, o| q45_k(x, o, false),
        Q5_K => |x, o| q45_k(x, o, true),
        Q6_K => q6_k,
        _ => return None,
    })
}

/// The compute shader of src/gpu/gguf.wgsl that does the same as `encoder`.
fn shader(t: GgmlType) -> Option<&'static str> {
    use GgmlType::*;
    Some(match t {
        Q4_0 => "e_q4_0",
        Q4_1 => "e_q4_1",
        Q5_0 => "e_q5_0",
        Q5_1 => "e_q5_1",
        Q8_0 => "e_q8_0",
        Q2_K => "e_q2_k",
        Q3_K => "e_q3_k",
        Q4_K => "e_q4_k",
        Q5_K => "e_q5_k",
        Q6_K => "e_q6_k",
        _ => return None,
    })
}

/// `quantize` without the GPU, for comparing the two.
pub(crate) fn quantize_on_cpu(data: &[f32], t: GgmlType) -> Option<Vec<u8>> {
    Some(on_cpu(encoder(t)?, data, t))
}

/// The GPU encoder alone: `None` if it did not run.
pub(crate) fn shader_check(data: &[f32], t: GgmlType) -> Option<Vec<u8>> {
    let (block, bytes) = t.block();
    crate::gpu::encode_blocks(shader(t)?, data, block, bytes)
}

pub fn is_k_quant(t: GgmlType) -> bool {
    use GgmlType::*;
    matches!(t, Q2_K | Q3_K | Q4_K | Q5_K | Q6_K)
}

/// Quantize rows of `width` elements. `None` when the type has no encoder
/// here or the row is not a whole number of blocks.
pub fn quantize(data: &[f32], width: usize, t: GgmlType) -> Option<Vec<u8>> {
    use GgmlType::*;
    match t {
        F32 => return Some(data.iter().flat_map(|v| v.to_le_bytes()).collect()),
        F16 => return Some(data.iter().flat_map(|&v| f16_bytes(v)).collect()),
        BF16 => return Some(data.iter().flat_map(|&v| bf16_from_f32(v).to_le_bytes()).collect()),
        _ => {}
    }
    let enc = encoder(t)?;
    let (block, bytes) = t.block();
    if width == 0 || !width.is_multiple_of(block) || !data.len().is_multiple_of(width) {
        return None;
    }
    if let Some(out) = shader(t).and_then(|entry| crate::gpu::encode_blocks(entry, data, block, bytes)) {
        return Some(out);
    }
    Some(on_cpu(enc, data, t))
}

fn on_cpu(enc: Encoder, data: &[f32], t: GgmlType) -> Vec<u8> {
    let (block, bytes) = t.block();
    let mut out = vec![0u8; data.len() / block * bytes];
    // grain keeps rayon's overhead small for the cheap legacy types
    let grain = if is_k_quant(t) { 4 } else { 64 };
    out.par_chunks_mut(bytes * grain).zip(data.par_chunks(block * grain)).for_each(|(o, x)| {
        for (ob, xb) in o.chunks_mut(bytes).zip(x.chunks(block)) {
            enc(xb, ob);
        }
    });
    out
}

fn dequantize_block(t: GgmlType, b: &[u8], out: &mut [f32]) {
    use GgmlType::*;
    let nib = |byte: u8, hi: bool| if hi { byte >> 4 } else { byte & 0x0F };
    match t {
        Q8_0 => {
            let d = read_f16(b);
            for i in 0..32 {
                out[i] = b[2 + i] as i8 as f32 * d;
            }
        }
        Q4_0 => {
            let d = read_f16(b);
            for i in 0..32 {
                out[i] = d * (nib(b[2 + i % 16], i >= 16) as i32 - 8) as f32;
            }
        }
        Q4_1 => {
            let (d, m) = (read_f16(b), read_f16(&b[2..]));
            for i in 0..32 {
                out[i] = d * nib(b[4 + i % 16], i >= 16) as f32 + m;
            }
        }
        Q5_0 | Q5_1 => {
            let d = read_f16(b);
            let (m, off) = if t == Q5_1 { (read_f16(&b[2..]), 4) } else { (0.0, 2) };
            let qh = u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]);
            for i in 0..32 {
                let q = nib(b[off + 4 + i % 16], i >= 16) | (((qh >> i) & 1) as u8) << 4;
                out[i] = if t == Q5_1 { d * q as f32 + m } else { d * (q as i32 - 16) as f32 };
            }
        }
        Q2_K => {
            let (d, dmin) = (read_f16(&b[80..]), read_f16(&b[82..]));
            for i in 0..QK_K {
                let sc = b[i / 16];
                let q = (b[16 + (i / 128) * 32 + i % 32] >> (2 * ((i % 128) / 32))) & 3;
                out[i] = d * (sc & 0xF) as f32 * q as f32 - dmin * (sc >> 4) as f32;
            }
        }
        Q3_K => {
            let (hmask, qs, sc, d) = (&b[..32], &b[32..96], &b[96..108], read_f16(&b[108..]));
            for i in 0..QK_K {
                let j = i / 16;
                let low = if j < 8 { sc[j] & 0xF } else { sc[j - 8] >> 4 };
                let high = (sc[8 + j % 4] >> (2 * (j / 4))) & 3;
                let scale = (low | (high << 4)) as i32 - 32;
                let q = (qs[(i / 128) * 32 + i % 32] >> (2 * ((i % 128) / 32))) & 3;
                let bit = (hmask[i % 32] >> (i / 32)) & 1;
                out[i] = d * scale as f32 * (q as i32 - (((bit ^ 1) as i32) << 2)) as f32;
            }
        }
        Q4_K | Q5_K => {
            let five = t == Q5_K;
            let (d, dmin) = (read_f16(b), read_f16(&b[2..]));
            let (sc, m) = unpack_k4_scales(&b[4..16]);
            let body = if five { 48 } else { 16 };
            for i in 0..QK_K {
                let (n, hi, l) = (i / 64, (i / 32) % 2, i % 32);
                let mut q = nib(b[body + n * 32 + l], hi == 1);
                if five {
                    q |= ((b[16 + l] >> (2 * n + hi)) & 1) << 4;
                }
                out[i] = d * sc[i / 32] as f32 * q as f32 - dmin * m[i / 32] as f32;
            }
        }
        Q6_K => {
            let d = read_f16(&b[208..]);
            for i in 0..QK_K {
                // inverse of the q6_k packing
                let (h, quarter, l) = (i / 128, (i % 128) / 32, i % 32);
                let ql_at = h * 64 + if quarter % 2 == 1 { 32 } else { 0 } + l;
                let low = nib(b[ql_at], quarter >= 2);
                let high = (b[128 + h * 32 + l] >> (2 * quarter)) & 3;
                let q = (low | (high << 4)) as i32 - 32;
                out[i] = d * (b[192 + i / 16] as i8) as f32 * q as f32;
            }
        }
        _ => unreachable!("handled by dequantize"),
    }
}

/// Decode tensor bytes to f32. Errors for types without a decoder here.
pub fn dequantize(data: &[u8], t: GgmlType) -> anyhow::Result<Vec<f32>> {
    use GgmlType::*;
    let (block, bytes) = t.block();
    anyhow::ensure!(data.len().is_multiple_of(bytes), "{} data is not a whole number of blocks", t.name());
    Ok(match t {
        F32 => data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        F64 => data.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        F16 => data.chunks_exact(2).map(read_f16).collect(),
        BF16 => data.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q2_K | Q3_K | Q4_K | Q5_K | Q6_K => {
            let mut out = vec![0f32; data.len() / bytes * block];
            out.par_chunks_mut(block * 16).zip(data.par_chunks(bytes * 16)).for_each(|(o, x)| {
                for (ob, xb) in o.chunks_mut(block).zip(x.chunks(bytes)) {
                    dequantize_block(t, xb, ob);
                }
            });
            out
        }
        t if super::iq::is_iq(t) => {
            let mut out = vec![0f32; data.len() / bytes * block];
            out.par_chunks_mut(block)
                .zip(data.par_chunks(bytes))
                .for_each(|(o, x)| super::iq::dequantize_block(t, x, o));
            out
        }
        _ => anyhow::bail!("dequantizing {} is not supported", t.name()),
    })
}
