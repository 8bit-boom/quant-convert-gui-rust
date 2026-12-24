// The block encoders of src/gguf/quantize.rs, one invocation per block.
// Each function mirrors its Rust namesake; keep the two in step.

struct Params { blocks: u32, block: u32, words: u32, pad: u32 }

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

var<private> x: array<f32, 256>;
var<private> L: array<i32, 256>;
var<private> ob: array<u32, 53>;   // the block's bytes, padded to whole words
var<private> wt: array<f32, 32>;

fn load(id: u32) {
    for (var i = 0u; i < params.block; i++) { x[i] = src[id * params.block + i]; }
}
fn store(id: u32) {
    for (var i = 0u; i < params.words; i++) { dst[id * params.words + i] = ob[i]; }
}
fn put(at: u32, v: u32) { ob[at / 4u] |= (v & 0xffu) << (8u * (at % 4u)); }

fn f16_bits(v: f32) -> u32 {
    let b = bitcast<u32>(v);
    let sign = (b >> 16u) & 0x8000u;
    let exp = b & 0x7f800000u;
    var man = b & 0x007fffffu;
    if (exp == 0x7f800000u) {
        return sign | 0x7c00u | select(0x200u, 0u, man == 0u) | (man >> 13u);
    }
    let half_exp = i32(exp >> 23u) - 112;
    if (half_exp >= 31) { return sign | 0x7c00u; }
    if (half_exp <= 0) {
        if (14 - half_exp > 24) { return sign; }
        man |= 0x00800000u;
        var hm = man >> u32(14 - half_exp);
        let rb = 1u << u32(13 - half_exp);
        if ((man & rb) != 0u && (man & (3u * rb - 1u)) != 0u) { hm += 1u; }
        return sign | hm;
    }
    var out = sign | (u32(half_exp) << 10u) | (man >> 13u);
    if ((man & 0x1000u) != 0u && (man & 0x2fffu) != 0u) { out += 1u; }
    return out;
}
fn via_f16(v: f32) -> f32 { return unpack2x16float(f16_bits(v)).x; }
fn put_f16(at: u32, v: f32) {
    let b = f16_bits(v);
    put(at, b);
    put(at + 1u, b >> 8u);
}
// a / n for a stored scale (a >= 0, 1 < n <= 127), rounded to nearest even in
// integer arithmetic: a shader's own division need not be exact
fn divide(a: f32, n: u32) -> f32 {
    let b = bitcast<u32>(a);
    let exp = (b >> 23u) & 0xffu;
    if ((b & 0x7fffffffu) == 0u) { return 0.0; }
    if (exp == 0u) { return a / f32(n); }
    let m = ((b & 0x007fffffu) | 0x00800000u) << 8u;
    let q = m / n;   // at least 2^24
    let k = 8u - countLeadingZeros(q);
    var mant = q >> k;
    let rem = q & ((1u << k) - 1u);
    let half_ = 1u << (k - 1u);
    if (rem > half_ || (rem == half_ && (m % n != 0u || (mant & 1u) == 1u))) { mant += 1u; }
    var e = i32(exp + k) - 8;
    if (mant == 0x01000000u) {
        mant >>= 1u;
        e += 1;
    }
    if (e <= 0) { return a / f32(n); }
    return bitcast<f32>((u32(e) << 23u) | (mant & 0x007fffffu));
}
// a block's minimum: -0.0 is stored as +0.0, tested on the bits
fn put_min(v: f32) {
    if (bitcast<u32>(v) != 0x80000000u) { put_f16(2u, v); }
}
fn rint_clip(v: f32, lo: i32, hi: i32) -> i32 { return i32(clamp(round(v), f32(lo), f32(hi))); }
fn inverse(d: f32) -> f32 {
    if (d == 0.0) { return 0.0; }
    return 1.0 / d;
}

// (largest magnitude, the first element that has it)
fn first_absmax(at: u32, n: u32) -> vec2<f32> {
    var best = x[at];
    for (var i = 1u; i < n; i++) {
        if (abs(x[at + i]) > abs(best)) { best = x[at + i]; }
    }
    return vec2<f32>(abs(best), best);
}
fn min_max(at: u32, n: u32) -> vec2<f32> {
    var lo = x[at];
    var hi = x[at];
    for (var i = 1u; i < n; i++) {
        lo = min(lo, x[at + i]);
        hi = max(hi, x[at + i]);
    }
    return vec2<f32>(lo, hi);
}

// ---------------------------------------------------------------- legacy types

fn q4_0() {
    let d = first_absmax(0u, 32u).y / -8.0;
    let inv = inverse(d);
    put_f16(0u, d);
    for (var i = 0u; i < 16u; i++) {
        let a = u32(clamp(trunc(x[i] * inv + 8.5), 0.0, 15.0));
        let b = u32(clamp(trunc(x[16u + i] * inv + 8.5), 0.0, 15.0));
        put(2u + i, a | (b << 4u));
    }
}

fn q4_1() {
    let mm = min_max(0u, 32u);
    let d = divide(mm.y - mm.x, 15u);
    let inv = inverse(d);
    put_f16(0u, d);
    put_min(mm.x);
    for (var i = 0u; i < 16u; i++) {
        let a = u32(clamp(trunc((x[i] - mm.x) * inv + 0.5), 0.0, 15.0));
        let b = u32(clamp(trunc((x[16u + i] - mm.x) * inv + 0.5), 0.0, 15.0));
        put(4u + i, a | (b << 4u));
    }
}

// 4 bytes of high bits, then 16 bytes of low nibbles; reads L[0..32]
fn pack_q5(at: u32) {
    for (var i = 0u; i < 32u; i++) { put(at + i / 8u, (u32(L[i]) >> 4u) << (i % 8u)); }
    for (var i = 0u; i < 16u; i++) { put(at + 4u + i, (u32(L[i]) & 0x0fu) | (u32(L[16u + i]) << 4u)); }
}

fn q5_0() {
    let d = first_absmax(0u, 32u).y / -16.0;
    let inv = inverse(d);
    for (var i = 0u; i < 32u; i++) { L[i] = i32(clamp(trunc(x[i] * inv + 16.5), 0.0, 31.0)); }
    put_f16(0u, d);
    pack_q5(2u);
}

fn q5_1() {
    let mm = min_max(0u, 32u);
    let d = divide(mm.y - mm.x, 31u);
    let inv = inverse(d);
    for (var i = 0u; i < 32u; i++) { L[i] = i32(clamp(trunc((x[i] - mm.x) * inv + 0.5), 0.0, 31.0)); }
    put_f16(0u, d);
    put_min(mm.x);
    pack_q5(4u);
}

fn q8_0() {
    var amax = 0.0;
    for (var i = 0u; i < 32u; i++) { amax = max(amax, abs(x[i])); }
    let d = divide(amax, 127u);
    let inv = inverse(d);
    put_f16(0u, d);
    for (var i = 0u; i < 32u; i++) {
        let v = x[i] * inv;
        var t = trunc(v);
        if (abs(v - t) >= 0.5) { t += sign(v); }   // half away from zero
        put(2u + i, u32(i32(t)));
    }
}

// ---------------------------------------------------------------- K-quants

fn err_of(d: f32, mad: bool) -> f32 {
    if (mad) { return abs(d); }
    return d * d;
}

// llama.cpp's make_qkx2_quants on x[at..at+n] with weights wt: (scale, -min), fills L
fn qkx2(at: u32, n: u32, nmax: i32, rmin: f32, rdelta: f32, nstep: i32, mad: bool) -> vec2<f32> {
    let mm = min_max(at, n);
    var mn = mm.x;
    let mx = mm.y;
    var sum_w = 0.0;
    var sum_x = 0.0;
    for (var i = 0u; i < n; i++) { sum_w += wt[i]; }
    for (var i = 0u; i < n; i++) { sum_x += wt[i] * x[at + i]; }
    mn = min(mn, 0.0);
    let flat = mx == mn;
    var rng = mx - mn;
    if (flat) { rng = 1.0; }
    let iscale = f32(nmax) / rng;
    var scale = 1.0 / iscale;
    for (var i = 0u; i < n; i++) { L[at + i] = rint_clip(iscale * (x[at + i] - mn), 0, nmax); }
    var best = 0.0;
    for (var i = 0u; i < n; i++) { best += wt[i] * err_of(scale * f32(L[at + i]) + mn - x[at + i], mad); }
    var min_cur = mn;
    var la: array<f32, 32>;
    for (var s = 0; s <= nstep; s++) {
        var span = mx - min_cur;
        if (flat) { span = 1.0; }
        let isc = (rmin + rdelta * f32(s) + f32(nmax)) / span;
        var sum_l = 0.0;
        var sum_l2 = 0.0;
        var sum_xl = 0.0;
        for (var i = 0u; i < n; i++) {
            la[i] = f32(rint_clip(isc * (x[at + i] - min_cur), 0, nmax));
            let wl = wt[i] * la[i];
            sum_l += wl;
            sum_l2 += wl * la[i];
            sum_xl += wl * x[at + i];
        }
        let d = sum_w * sum_l2 - sum_l * sum_l;
        if (d > 0.0) {
            var this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
            var this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
            if (this_min > 0.0) {
                this_min = 0.0;
                var den = sum_l2;
                if (den == 0.0) { den = 1.0; }
                this_scale = sum_xl / den;
            }
            var err = 0.0;
            for (var i = 0u; i < n; i++) { err += wt[i] * err_of(this_scale * la[i] + this_min - x[at + i], mad); }
            if (err < best) {
                for (var i = 0u; i < n; i++) { L[at + i] = i32(la[i]); }
                best = err;
                scale = this_scale;
                min_cur = this_min;
            }
        }
    }
    if (flat) {
        scale = 0.0;
        for (var i = 0u; i < n; i++) { L[at + i] = 0; }
    }
    return vec2<f32>(scale, -min_cur);
}

// make_qx_quants(16, 32, rmse_type=1) for Q6_K
fn qx(at: u32) -> f32 {
    let am = first_absmax(at, 16u);
    if (am.x < 1e-15) {
        for (var i = 0u; i < 16u; i++) { L[at + i] = 0; }
        return 0.0;
    }
    let mx = am.y;
    let iscale = -32.0 / mx;
    var cur: array<i32, 16>;
    var trial: array<i32, 16>;
    var sumlx = 0.0;
    var suml2 = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let xi = x[at + i];
        cur[i] = rint_clip(iscale * xi, -32, 31);
        let w = xi * xi;
        let v = f32(cur[i]);
        sumlx += w * xi * v;
        suml2 += w * v * v;
    }
    var scale = 0.0;
    if (suml2 != 0.0) { scale = sumlx / suml2; }
    var best = scale * sumlx;
    for (var k = -9; k < 10; k++) {
        if (k == 0) { continue; }
        let isc = -(32.0 + 0.1 * f32(k)) / mx;
        var slx = 0.0;
        var sl2 = 0.0;
        for (var i = 0u; i < 16u; i++) {
            let xi = x[at + i];
            trial[i] = rint_clip(isc * xi, -32, 31);
            let w = xi * xi;
            let v = f32(trial[i]);
            slx += w * xi * v;
            sl2 += w * v * v;
        }
        if (sl2 > 0.0 && slx * slx > best * sl2) {
            cur = trial;
            scale = slx / sl2;
            best = scale * slx;
        }
    }
    for (var i = 0u; i < 16u; i++) { L[at + i] = cur[i] + 32; }
    return scale;
}

// make_q3_quants(16, 4, do_rmse): L in [0, 7]
fn q3(at: u32) -> f32 {
    let am = first_absmax(at, 16u);
    if (am.x < 1e-15) {
        for (var i = 0u; i < 16u; i++) { L[at + i] = 0; }
        return 0.0;
    }
    let iscale = -4.0 / am.y;
    var lf: array<f32, 16>;
    var w: array<f32, 16>;
    var sumlx = 0.0;
    var suml2 = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let xi = x[at + i];
        lf[i] = f32(rint_clip(iscale * xi, -4, 3));
        w[i] = xi * xi;
        sumlx += w[i] * xi * lf[i];
        suml2 += w[i] * lf[i] * lf[i];
    }
    for (var pass_ = 0; pass_ < 5; pass_++) {
        for (var i = 0u; i < 16u; i++) {
            let xi = x[at + i];
            let wi = w[i];
            let li = lf[i];
            let slx = sumlx - wi * xi * li;
            if (!(slx > 0.0)) { continue; }
            let sl2 = suml2 - wi * li * li;
            let new_l = f32(rint_clip(xi * sl2 / slx, -4, 3));
            if (new_l == li) { continue; }
            let slx2 = slx + wi * xi * new_l;
            let sl2b = sl2 + wi * new_l * new_l;
            if (sl2b > 0.0 && slx2 * slx2 * suml2 > sumlx * sumlx * sl2b) {
                lf[i] = new_l;
                sumlx = slx2;
                suml2 = sl2b;
            }
        }
    }
    var scale = 0.0;
    if (suml2 > 0.0) { scale = sumlx / suml2; }
    for (var i = 0u; i < 16u; i++) { L[at + i] = i32(lf[i]) + 4; }
    return scale;
}

// L[l] | L[l+32]<<2 | L[l+64]<<4 | L[l+96]<<6, per 128-group
fn pack_2bit(at: u32) {
    for (var h = 0u; h < 2u; h++) {
        for (var i = 0u; i < 32u; i++) {
            let b = h * 128u + i;
            put(at + h * 32u + i, u32(L[b] | (L[b + 32u] << 2u) | (L[b + 64u] << 4u) | (L[b + 96u] << 6u)));
        }
    }
}

fn q2_k() {
    var scales: array<f32, 16>;
    var mins: array<f32, 16>;
    var max_scale = 0.0;
    var max_min = 0.0;
    for (var j = 0u; j < 16u; j++) {
        for (var i = 0u; i < 16u; i++) { wt[i] = abs(x[j * 16u + i]); }
        let r = qkx2(j * 16u, 16u, 3, -0.5, 0.1, 15, true);
        scales[j] = r.x;
        mins[j] = r.y;
        // not max(): that may return -0.0, and the sign reaches the file
        if (r.x > max_scale) { max_scale = r.x; }
        if (r.y > max_min) { max_min = r.y; }
    }
    var sc: array<u32, 16>;
    var d = 0.0;
    if (max_scale > 0.0) {
        let isc = 15.0 / max_scale;
        for (var j = 0u; j < 16u; j++) { sc[j] = u32(i32(round(isc * scales[j]))) & 0xffu; }
        d = divide(max_scale, 15u);
    }
    var dmin = 0.0;
    if (max_min > 0.0) {
        let imn = 15.0 / max_min;
        for (var j = 0u; j < 16u; j++) { sc[j] |= (u32(i32(round(imn * mins[j]))) << 4u) & 0xffu; }
        dmin = divide(max_min, 15u);
    }
    let d16 = via_f16(d);
    let dm16 = via_f16(dmin);
    for (var j = 0u; j < 16u; j++) {
        let dl = d16 * f32(sc[j] & 0xfu);
        let ml = dm16 * f32(sc[j] >> 4u);
        if (dl != 0.0) {
            for (var i = j * 16u; i < j * 16u + 16u; i++) { L[i] = rint_clip((x[i] + ml) / dl, 0, 3); }
        }
    }
    for (var j = 0u; j < 16u; j++) { put(j, sc[j]); }
    pack_2bit(16u);
    put_f16(80u, d);
    put_f16(82u, dmin);
}

fn q3_k() {
    var scales: array<f32, 16>;
    for (var j = 0u; j < 16u; j++) { scales[j] = q3(j * 16u); }
    var max_scale = scales[0];
    for (var j = 1u; j < 16u; j++) {
        if (abs(scales[j]) > abs(max_scale)) { max_scale = scales[j]; }
    }
    let ok = max_scale != 0.0;
    var iscale = 0.0;
    if (ok) { iscale = -32.0 / max_scale; }
    var sc: array<u32, 12>;
    var signed: array<i32, 16>;
    for (var j = 0u; j < 16u; j++) {
        var lj = 0;
        if (ok) { lj = rint_clip(iscale * scales[j], -32, 31) + 32; }
        if (j < 8u) {
            sc[j] |= u32(lj) & 0xfu;
        } else {
            sc[j - 8u] |= (u32(lj) & 0xfu) << 4u;
        }
        sc[j % 4u + 8u] |= (u32(lj >> 4u) << (2u * (j / 4u))) & 0xffu;
        signed[j] = lj - 32;
    }
    var d = 0.0;
    if (ok) { d = 1.0 / iscale; }
    let d16 = via_f16(d);
    for (var j = 0u; j < 16u; j++) {
        let dl = d16 * f32(signed[j]);
        if (dl != 0.0) {
            for (var i = j * 16u; i < j * 16u + 16u; i++) { L[i] = rint_clip(x[i] / dl, -4, 3) + 4; }
        }
    }
    for (var j = 0u; j < 256u; j++) {
        if (L[j] > 3) {
            put(j % 32u, 1u << (j / 32u));
            L[j] -= 4;
        }
    }
    pack_2bit(32u);
    for (var j = 0u; j < 12u; j++) { put(96u + j, sc[j]); }
    put_f16(108u, d);
}

fn q45_k(five: bool) {
    var scales: array<f32, 8>;
    var mins: array<f32, 8>;
    var max_scale = 0.0;
    var max_min = 0.0;
    var nmax = 15;
    var rmin = -1.0;
    var nstep = 20;
    if (five) {
        nmax = 31;
        rmin = -0.5;
        nstep = 15;
    }
    for (var j = 0u; j < 8u; j++) {
        var sq = 0.0;
        for (var i = 0u; i < 32u; i++) { sq += x[j * 32u + i] * x[j * 32u + i]; }
        let av = sqrt(sq / 32.0);
        for (var i = 0u; i < 32u; i++) { wt[i] = av + abs(x[j * 32u + i]); }
        let r = qkx2(j * 32u, 32u, nmax, rmin, 0.1, nstep, false);
        scales[j] = r.x;
        mins[j] = r.y;
        // not max(): that may return -0.0, and the sign reaches the file
        if (r.x > max_scale) { max_scale = r.x; }
        if (r.y > max_min) { max_min = r.y; }
    }
    var inv_s = 0.0;
    var inv_m = 0.0;
    if (max_scale > 0.0) { inv_s = 63.0 / max_scale; }
    if (max_min > 0.0) { inv_m = 63.0 / max_min; }
    var k4: array<u32, 12>;
    for (var j = 0u; j < 8u; j++) {
        let s = i32(min(round(inv_s * scales[j]), 63.0));
        let m = i32(min(round(inv_m * mins[j]), 63.0));
        if (j < 4u) {
            k4[j] = u32(s) & 0xffu;
            k4[j + 4u] = u32(m) & 0xffu;
        } else {
            k4[j + 4u] = u32((s & 0xf) | ((m & 0xf) << 4u)) & 0xffu;
            k4[j - 4u] |= u32((s >> 4u) << 6u) & 0xffu;
            k4[j] |= u32((m >> 4u) << 6u) & 0xffu;
        }
    }
    let d = divide(max_scale, 63u);
    let dmin = divide(max_min, 63u);
    put_f16(0u, d);
    put_f16(2u, dmin);
    for (var j = 0u; j < 12u; j++) { put(4u + j, k4[j]); }
    let d16 = via_f16(d);
    let dm16 = via_f16(dmin);
    for (var j = 0u; j < 8u; j++) {
        var s: u32;
        var m: u32;
        if (j < 4u) {
            s = k4[j] & 63u;
            m = k4[j + 4u] & 63u;
        } else {
            s = (k4[j + 4u] & 0xfu) | ((k4[j - 4u] >> 6u) << 4u);
            m = (k4[j + 4u] >> 4u) | ((k4[j] >> 6u) << 4u);
        }
        let dl = d16 * f32(s);
        let ml = dm16 * f32(m);
        if (dl != 0.0) {
            for (var i = j * 32u; i < j * 32u + 32u; i++) { L[i] = rint_clip((x[i] + ml) / dl, 0, nmax); }
        }
    }
    var body = 16u;
    if (five) { body = 48u; }
    for (var n = 0u; n < 4u; n++) {
        for (var i = 0u; i < 32u; i++) {
            var a = L[n * 64u + i];
            var b = L[n * 64u + 32u + i];
            if (five) {
                if (a > 15) {
                    a -= 16;
                    put(16u + i, 1u << (2u * n));
                }
                if (b > 15) {
                    b -= 16;
                    put(16u + i, 1u << (2u * n + 1u));
                }
            }
            put(body + n * 32u + i, u32(a | (b << 4u)));
        }
    }
}

fn q6_k() {
    var scales: array<f32, 16>;
    for (var j = 0u; j < 16u; j++) { scales[j] = qx(j * 16u); }
    var max_scale = scales[0];
    for (var j = 1u; j < 16u; j++) {
        if (abs(scales[j]) > abs(max_scale)) { max_scale = scales[j]; }
    }
    let zero = abs(max_scale) < 1e-15;
    var iscale = 0.0;
    var d = 0.0;
    var sc: array<i32, 16>;
    if (!zero) {
        iscale = -128.0 / max_scale;
        d = 1.0 / iscale;
        for (var j = 0u; j < 16u; j++) { sc[j] = i32(min(round(iscale * scales[j]), 127.0)); }
    }
    let d16 = via_f16(d);
    for (var j = 0u; j < 16u; j++) {
        let dl = d16 * f32(sc[j]);
        if (dl != 0.0) {
            for (var i = j * 16u; i < j * 16u + 16u; i++) { L[i] = rint_clip(x[i] / dl, -32, 31) + 32; }
        }
    }
    if (zero) {
        for (var i = 0u; i < 256u; i++) { L[i] = 0; }
    }
    for (var h = 0u; h < 2u; h++) {
        for (var i = 0u; i < 32u; i++) {
            let b = h * 128u + i;
            let a = L[b];
            let c = L[b + 32u];
            let e = L[b + 64u];
            let g = L[b + 96u];
            put(h * 64u + i, u32((a & 0xf) | ((e & 0xf) << 4u)));
            put(h * 64u + 32u + i, u32((c & 0xf) | ((g & 0xf) << 4u)));
            put(128u + h * 32u + i, u32((a >> 4u) | ((c >> 4u) << 2u) | ((e >> 4u) << 4u) | ((g >> 4u) << 6u)));
        }
    }
    for (var j = 0u; j < 16u; j++) { put(192u + j, u32(sc[j])); }
    put_f16(208u, d);
}

// ---------------------------------------------------------------- entry points

@compute @workgroup_size(64) fn e_q4_0(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < params.blocks) { load(g.x); q4_0(); store(g.x); } }
@compute @workgroup_size(64) fn e_q4_1(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < params.blocks) { load(g.x); q4_1(); store(g.x); } }
@compute @workgroup_size(64) fn e_q5_0(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < params.blocks) { load(g.x); q5_0(); store(g.x); } }
@compute @workgroup_size(64) fn e_q5_1(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < params.blocks) { load(g.x); q5_1(); store(g.x); } }
@compute @workgroup_size(64) fn e_q8_0(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < params.blocks) { load(g.x); q8_0(); store(g.x); } }
@compute @workgroup_size(64) fn e_q2_k(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < params.blocks) { load(g.x); q2_k(); store(g.x); } }
@compute @workgroup_size(64) fn e_q3_k(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < params.blocks) { load(g.x); q3_k(); store(g.x); } }
@compute @workgroup_size(64) fn e_q4_k(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < params.blocks) { load(g.x); q45_k(false); store(g.x); } }
@compute @workgroup_size(64) fn e_q5_k(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < params.blocks) { load(g.x); q45_k(true); store(g.x); } }
@compute @workgroup_size(64) fn e_q6_k(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < params.blocks) { load(g.x); q6_k(); store(g.x); } }
