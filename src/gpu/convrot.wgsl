// The row kernels of src/convrot.rs. Keep the two in step.

struct Params { count: u32, k: u32, uniform_levels: u32, levels: u32 }

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> fdst: array<f32>;
@group(0) @binding(4) var<storage, read> row_scale: array<f32>;
@group(0) @binding(5) var<storage, read> table: array<f32>;

var<private> g: array<f32, 256>;

// rotate one 256-wide group: src -> fdst
@compute @workgroup_size(64) fn rotate(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.count) { return; }
    let base = id.x * 256u;
    for (var i = 0u; i < 256u; i++) { g[i] = src[base + i]; }
    for (var stride = 1u; stride < 256u; stride *= 4u) {
        for (var at = 0u; at < 256u; at += stride * 4u) {
            for (var o = at; o < at + stride; o++) {
                let a = g[o];
                let b = g[o + stride];
                let c = g[o + 2u * stride];
                let d = g[o + 3u * stride];
                g[o] = a + b + c - d;
                g[o + stride] = a + b - c + d;
                g[o + 2u * stride] = a - b + c + d;
                g[o + 3u * stride] = -a + b + c + d;
            }
        }
    }
    for (var i = 0u; i < 256u; i++) { fdst[base + i] = g[i] * (1.0 / 16.0); }
}

fn row_absmax(row: u32) -> f32 {
    var m = 0.0;
    for (var i = row * params.k; i < (row + 1u) * params.k; i++) { m = max(m, abs(src[i])); }
    return m;
}

// Stored scales are divided on the CPU: a shader's division need not be exact.
@compute @workgroup_size(64) fn row_max(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < params.count) { fdst[id.x] = row_absmax(id.x); }
}

// count words of four INT8 codes
@compute @workgroup_size(64) fn int8_codes(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.count) { return; }
    var word = 0u;
    for (var j = 0u; j < 4u; j++) {
        let e = id.x * 4u + j;
        if (e >= arrayLength(&src)) { break; }
        let c = i32(clamp(round(src[e] / row_scale[e / params.k]), -128.0, 127.0));
        word |= (u32(c) & 0xffu) << (8u * j);
    }
    dst[id.x] = word;
}

// count words of eight INT4 codes (the row width is a multiple of 8)
@compute @workgroup_size(64) fn int4_codes(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.count) { return; }
    var word = 0u;
    for (var j = 0u; j < 8u; j++) {
        let e = id.x * 8u + j;
        let c = i32(clamp(round(src[e] / row_scale[e / params.k]), -7.0, 7.0));
        word |= (u32(c) & 0x0fu) << (4u * j);
    }
    dst[id.x] = word;
}

// ------------------------------------------------------- grouped W3A8/W4A8/W5A8
// src holds the rotated rows; a group is 16 values.

var<private> levels: array<f32, 63>;

// index of the nearest entry of the ascending `levels`, the lower one on a tie
fn nearest(v: f32) -> u32 {
    var pos = 0u;
    while (pos < params.levels && levels[pos] < v) { pos++; }
    let last = params.levels - 1u;
    let lo = min(max(pos, 1u) - 1u, last);
    let hi = min(pos, last);
    if (abs(v - levels[hi]) < abs(v - levels[lo])) { return hi; }
    return lo;
}

fn assign(v: f32) -> u32 {
    if (params.uniform_levels == 1u) {
        let top = i32((params.levels - 1u) / 2u);
        return u32(i32(clamp(round(v), -f32(top), f32(top))) + top);
    }
    return nearest(v);
}

// fdst[group] = scale, fdst[count + group] = largest |dequantized value|
@compute @workgroup_size(64) fn fit(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.count) { return; }
    let base = id.x * 16u;
    for (var i = 0u; i < params.levels; i++) { levels[i] = table[i]; }
    var amax = 0.0;
    for (var i = 0u; i < 16u; i++) { amax = max(amax, abs(src[base + i])); }
    var scale = max(amax, 1e-8);
    if (params.uniform_levels == 1u) { scale = max(amax / f32((params.levels - 1u) / 2u), 1e-8); }
    var q: array<u32, 16>;
    for (var i = 0u; i < 16u; i++) { q[i] = assign(src[base + i] / scale); }
    for (var it = 0; it < 2; it++) {
        var num = 0.0;
        var den = 0.0;
        for (var i = 0u; i < 16u; i++) {
            let t = levels[q[i]];
            num += src[base + i] * t;
            den += t * t;
        }
        scale = max(num / max(den, 1e-8), 1e-8);
        for (var i = 0u; i < 16u; i++) { q[i] = assign(src[base + i] / scale); }
    }
    var shifted = 0.0;
    for (var i = 0u; i < 16u; i++) { shifted = max(shifted, abs(levels[q[i]] * scale)); }
    fdst[id.x] = scale;
    fdst[params.count + id.x] = shifted;
}

// largest magnitude per row (s_channel before its division); src = the second half of fit's output, k = groups per row
@compute @workgroup_size(64) fn channel(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.count) { return; }
    var m = 0.0;
    for (var i = 0u; i < params.k; i++) { m = max(m, src[params.count * params.k + id.x * params.k + i]); }
    fdst[id.x] = m;
}

fn e4m3(v: f32) -> u32 {
    let a = abs(v);
    if (!(a < 464.0)) { return 0x7fu; }
    if (a < 0.015625) { return u32(round(a * 512.0)); }
    var exp = i32(bitcast<u32>(a) >> 23u) - 127;
    var mant = i32(round((a / ldexp(1.0, exp) - 1.0) * 8.0));
    if (mant == 8) {
        mant = 0;
        exp += 1;
    }
    return min(u32(((exp + 7) << 3u) | mant), 0x7eu);
}
fn e4m3_value(c: u32) -> f32 {
    let exp = i32((c >> 3u) & 15u);
    let mant = f32(c & 7u);
    if (exp == 0) { return mant * 0.001953125; }
    return (1.0 + mant * 0.125) * ldexp(1.0, exp - 7);
}

// per group, five words: 16 level indices as bytes, then the e4m3 scale.
// k = groups per row; fdst is unused; row_scale holds s_channel, `fit`'s scales follow it.
@compute @workgroup_size(64) fn codes(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.count) { return; }
    let base = id.x * 16u;
    let rows = params.count / params.k;
    let s_channel = row_scale[id.x / params.k];
    let base_code = e4m3(row_scale[rows + id.x] / s_channel);
    // as scale_candidates and candidate_count in convrot.rs (63 levels = W6A8)
    var cand: array<u32, 9>;
    cand[0] = base_code;
    for (var step = 1u; step <= 4u; step++) {
        cand[2u * step - 1u] = u32(max(i32(base_code) - i32(step), 1));
        cand[2u * step] = min(base_code + step, 0x7eu);
    }
    var n = 1u;
    if (params.uniform_levels == 1u) {
        n = 3u;
        if (params.levels == 63u) { n = 9u; }
    }
    var target_: array<f32, 16>;
    for (var i = 0u; i < 16u; i++) { target_[i] = src[base + i] / s_channel; }
    var best = 0.0;
    var best_code = cand[0];
    var best_q: array<u32, 16>;
    var idx: array<u32, 16>;
    for (var ci = 0u; ci < n; ci++) {
        let s = e4m3_value(cand[ci]);
        for (var i = 0u; i < params.levels; i++) { levels[i] = clamp(round(table[i] * s), -127.0, 127.0); }
        var err = 0.0;
        for (var i = 0u; i < 16u; i++) {
            idx[i] = nearest(target_[i]);
            let d = levels[idx[i]] - target_[i];
            err += d * d;
        }
        if (ci == 0u || err < best) {
            best = err;
            best_code = cand[ci];
            best_q = idx;
        }
    }
    var shift = 0u;
    if (params.uniform_levels == 1u) { shift = 1u; }   // level index -> stored code
    for (var w = 0u; w < 4u; w++) {
        var word = 0u;
        for (var j = 0u; j < 4u; j++) { word |= (best_q[w * 4u + j] + shift) << (8u * j); }
        dst[id.x * 5u + w] = word;
    }
    dst[id.x * 5u + 4u] = best_code;
}
