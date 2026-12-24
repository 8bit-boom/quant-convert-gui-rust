//! Run every GPU kernel on test data and compare it with the CPU code.

use super::{GroupedCodes, FORCED};
use crate::convrot::{self, Grouped};
use crate::gguf::quantize::{dequantize, quantize_on_cpu, shader_check};
use crate::gguf::types::GgmlType;
use rayon::prelude::*;
use std::time::Instant;

/// Deterministic, roughly normal weights with a few outliers.
fn weights(n: usize) -> Vec<f32> {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut data: Vec<f32> = (0..n)
        .map(|i| {
            let v = (unit() + unit() + unit() + unit() - 2.0) * 0.1;
            if i % 997 == 0 {
                v * 20.0
            } else {
                v
            }
        })
        .collect();
    // blocks that take the special paths: zeros, one value, all one sign, very small and very large
    for (i, block) in data.chunks_mut(256).enumerate() {
        match i % 41 {
            3 => block.fill(0.0),
            5 => block.fill(0.25),
            7 => block.iter_mut().for_each(|v| *v = v.abs()),
            11 => block.iter_mut().for_each(|v| *v = -v.abs()),
            13 => block.iter_mut().for_each(|v| *v *= 1e-7),
            17 => block.iter_mut().for_each(|v| *v *= 1e3),
            19 => block[1..].fill(0.0),
            23 => block.iter_mut().enumerate().for_each(|(j, v)| *v = if j % 2 == 0 { -0.0 } else { 0.0 }),
            29 => block.iter_mut().enumerate().for_each(|(j, v)| *v = if j % 3 == 0 { -0.0 } else { v.abs() }),
            31 => block.iter_mut().enumerate().for_each(|(j, v)| *v = if j % 3 == 0 { 0.0 } else { -v.abs() }),
            _ => {}
        }
    }
    data
}

/// Mean relative error per block or row: how far the decoded values are from
/// the weights. All-zero blocks are skipped.
fn error(weights: &[f32], decoded: &[f32], size: usize) -> f64 {
    let (mut sum, mut count) = (0.0f64, 0usize);
    for (w, d) in weights.chunks(size).zip(decoded.chunks(size)) {
        let norm: f64 = w.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        if norm > 0.0 {
            let off: f64 = w.iter().zip(d).map(|(&a, &b)| f64::from(a - b).powi(2)).sum();
            sum += (off / norm).sqrt();
            count += 1;
        }
    }
    sum / count.max(1) as f64
}

/// The ConvRot rotation of every row, which INT4 and W*A8 quantize.
fn rotated(data: &[f32], k: usize) -> Vec<f32> {
    let mut out = data.to_vec();
    out.par_chunks_mut(k).for_each(convrot::rotate_row);
    out
}

fn int8_values(codes: &[u8], scales: &[f32], k: usize) -> Vec<f32> {
    codes.iter().enumerate().map(|(i, &c)| f32::from(c as i8) * scales[i / k]).collect()
}

fn int4_values(packed: &[u8], scales: &[f32], k: usize) -> Vec<f32> {
    let nibbles = packed.iter().flat_map(|&b| [b & 15, b >> 4]);
    // sign-extend the low four bits
    nibbles.enumerate().map(|(i, c)| f32::from(((c << 4) as i8) >> 4) * scales[i / k]).collect()
}

/// What a loader rebuilds from packed W*A8 rows.
fn grouped_values(enc: &Grouped, packed: &[u8], s_rel: &[u8], s_channel: &[f32], k: usize) -> Vec<f32> {
    let uniform = enc.codebook.is_none();
    let width = enc.packed_row_bytes(k);
    let mut out = Vec::with_capacity(s_channel.len() * k);
    for (row, p) in packed.chunks(width).enumerate() {
        for c in 0..k {
            let code = match enc.bits {
                3 => ((p[c / 4] >> (2 * (c % 4))) & 3) | (((p[k / 4 + c / 8] >> (c % 8)) & 1) << 2),
                4 => (p[c / 2] >> (4 * (c % 2))) & 15,
                6 => ((p[c / 2] >> (4 * (c % 2))) & 15) | (((p[k / 2 + c / 4] >> (2 * (c % 4))) & 3) << 4),
                _ => ((p[c / 2] >> (4 * (c % 2))) & 15) | (((p[k / 2 + c / 8] >> (c % 8)) & 1) << 4),
            };
            let level = match enc.codebook {
                Some(table) => table[usize::from(code)],
                None => f32::from(code) - (enc.uniform_max() + 1) as f32, // stored from 1
            };
            debug_assert!(!uniform || (1..=2 * enc.uniform_max() as u8 + 1).contains(&code));
            let scale = crate::checkpoint_file::fp8_e4m3fn(s_rel[row * k / 16 + c / 16]);
            out.push((level * scale).round_ties_even().clamp(-127.0, 127.0) * s_channel[row]);
        }
    }
    out
}

/// Values per test tensor for the app and command line; tests use fewer.
pub const VALUES: usize = 1 << 21;
/// A GPU whose error is this much above the CPU's is reported as broken.
const TOLERANCE: f64 = 0.01;

/// Run `work` twice and time the second run: the first compiles the shader
/// and warms the caches.
fn timed<T>(mut work: impl FnMut() -> T) -> (T, f64) {
    work();
    let start = Instant::now();
    let out = work();
    (out, start.elapsed().as_secs_f64())
}

/// Log one line per kernel: both speeds, and whether the GPU's output is the
/// CPU's. Where it is not, compare what matters, the error of each against the
/// weights. Returns how much worse the GPU is, as a fraction (0 if nowhere).
/// `Err` without an adapter or when a kernel fails to run.
pub fn check(values: usize, log: &mut dyn FnMut(&str)) -> Result<f64, String> {
    if let Err(e) = super::adapter() {
        return Err(format!("no usable GPU: {e}"));
    }
    FORCED.set(true);
    let result = run(values, log);
    FORCED.set(false);
    result
}

struct Report<'a> {
    log: &'a mut dyn FnMut(&str),
    identical: bool,
    worse: f64,
    cpu: f64,
    gpu: f64,
}

struct Outcome {
    /// any byte of the output differs
    differs: bool,
    cpu_error: f64,
    gpu_error: f64,
    cpu_time: f64,
    gpu_time: f64,
}

impl Report<'_> {
    fn kernel(&mut self, name: &str, o: Outcome) {
        let verdict = if o.differs || !o.gpu_error.is_finite() {
            self.identical = false;
            format!("differs: error {:.4}% (CPU {:.4}%)", o.gpu_error * 100.0, o.cpu_error * 100.0)
        } else {
            "identical".to_string()
        };
        if o.differs && o.gpu_error > o.cpu_error {
            self.worse = self.worse.max(o.gpu_error / o.cpu_error.max(1e-9) - 1.0);
        }
        self.cpu += o.cpu_time;
        self.gpu += o.gpu_time;
        (self.log)(&format!(
            "  {name:<6} CPU {:>8.1} ms   GPU {:>8.1} ms   {:>6.2}x   {verdict}\n",
            o.cpu_time * 1e3,
            o.gpu_time * 1e3,
            o.cpu_time / o.gpu_time.max(1e-9),
        ));
    }
}

fn run(values: usize, log: &mut dyn FnMut(&str)) -> Result<f64, String> {
    log(&format!("{}\n", super::describe()));
    log(&format!("Testing on {values} values per kernel; CPU uses {} threads.\n\n", rayon::current_num_threads()));
    let mut report = Report { log, identical: true, worse: 0.0, cpu: 0.0, gpu: 0.0 };
    let data = weights(values);
    let failed = |name: &str| format!("{name} failed on the GPU (see the terminal)");

    use GgmlType::*;
    for t in [Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K] {
        let (gpu, gpu_time) = timed(|| shader_check(&data, t));
        let gpu = gpu.ok_or_else(|| failed(t.name()))?;
        let (cpu, cpu_time) = timed(|| quantize_on_cpu(&data, t).expect("has an encoder"));
        let decoded = |bytes: &[u8]| dequantize(bytes, t).expect("a block type");
        let block = t.block().0;
        report.kernel(
            t.name(),
            Outcome {
                differs: gpu != cpu,
                cpu_error: error(&data, &decoded(&cpu), block),
                gpu_error: error(&data, &decoded(&gpu), block),
                cpu_time,
                gpu_time,
            },
        );
    }

    const K: usize = 1024;
    let rows = data.len() / K;

    let (gpu, gpu_time) = timed(|| super::int8_rows(&data, K));
    let (codes, scales) = gpu.ok_or_else(|| failed("INT8"))?;
    let ((cpu, cpu_scales), cpu_time) = timed(|| {
        let mut cpu = vec![0u8; data.len()];
        let s: Vec<f32> = data.par_chunks(K).zip(cpu.par_chunks_mut(K)).map(|(r, c)| convrot::int8_row(r, c)).collect();
        (cpu, s)
    });
    report.kernel(
        "INT8",
        Outcome {
            differs: codes != cpu || scales != cpu_scales,
            cpu_error: error(&data, &int8_values(&cpu, &cpu_scales, K), K),
            gpu_error: error(&data, &int8_values(&codes, &scales, K), K),
            cpu_time,
            gpu_time,
        },
    );

    let turned = rotated(&data, K);
    let (gpu, gpu_time) = timed(|| super::int4_rows(&data, K));
    let (packed, scales) = gpu.ok_or_else(|| failed("INT4"))?;
    let ((cpu, cpu_scales), cpu_time) = timed(|| {
        let mut cpu = vec![0u8; data.len() / 2];
        let s: Vec<f32> = data
            .par_chunks(K)
            .zip(cpu.par_chunks_mut(K / 2))
            .map(|(r, p)| convrot::int4_row(&mut r.to_vec(), p))
            .collect();
        (cpu, s)
    });
    report.kernel(
        "INT4",
        Outcome {
            differs: packed != cpu || scales != cpu_scales,
            cpu_error: error(&turned, &int4_values(&cpu, &cpu_scales, K), K),
            gpu_error: error(&turned, &int4_values(&packed, &scales, K), K),
            cpu_time,
            gpu_time,
        },
    );

    for (name, bits) in [("W3A8", 3), ("W4A8", 4), ("W5A8", 5), ("W6A8", 6)] {
        // the codebook is fitted on the CPU either way, so it is not timed
        let codebook = (bits < 5).then(|| convrot::decide_codebook(&data, K, bits));
        let enc = Grouped { bits, codebook: codebook.as_deref() };
        let width = enc.packed_row_bytes(K);
        let (gpu, gpu_time) = timed(|| {
            let found = super::grouped_rows(&data, K, &enc)?;
            let mut packed = vec![0u8; rows * width];
            found
                .codes
                .par_chunks(K)
                .zip(packed.par_chunks_mut(width))
                .for_each(|(c, p)| convrot::pack_codes(c, bits, p));
            Some((packed, found))
        });
        let (gpu_packed, GroupedCodes { s_rel, s_channel, .. }) = gpu.ok_or_else(|| failed(name))?;
        let ((cpu_packed, cpu_rel, cpu_channel), cpu_time) = timed(|| {
            let (mut packed, mut rel) = (vec![0u8; rows * width], vec![0u8; rows * K / 16]);
            let channel: Vec<f32> = data
                .par_chunks(K)
                .zip(packed.par_chunks_mut(width))
                .zip(rel.par_chunks_mut(K / 16))
                .map(|((r, p), s)| enc.encode_row(&mut r.to_vec(), p, s))
                .collect();
            (packed, rel, channel)
        });
        let decoded = |p: &[u8], rel: &[u8], ch: &[f32]| grouped_values(&enc, p, rel, ch, K);
        report.kernel(
            name,
            Outcome {
                differs: gpu_packed != cpu_packed || s_rel != cpu_rel || s_channel != cpu_channel,
                cpu_error: error(&turned, &decoded(&cpu_packed, &cpu_rel, &cpu_channel), K),
                gpu_error: error(&turned, &decoded(&gpu_packed, &s_rel, &s_channel), K),
                cpu_time,
                gpu_time,
            },
        );
    }

    let Report { log, identical, worse, cpu, gpu } = report;
    log(&format!(
        "\nAll kernels: CPU {cpu:.2} s, GPU {gpu:.2} s - the GPU is {:.2}x the CPU's speed.\n",
        cpu / gpu.max(1e-9)
    ));
    if identical {
        log("The GPU output is identical to the CPU's.\n");
    } else if worse <= TOLERANCE {
        log(&format!(
            "The GPU rounds differently, so some bytes differ, but its output is as accurate as the CPU's \
             (error at most {:.3}% higher).\n",
            worse * 100.0
        ));
    } else {
        log(&format!(
            "WARNING: the GPU's output is less accurate than the CPU's (error {:.1}% higher in the worst kernel). \
             Turn the GPU off and please report this.\n",
            worse * 100.0
        ));
    }
    if super::adapter().as_ref().is_ok_and(|g| g.software) {
        log("This is a software renderer, not a GPU: conversions use the CPU unless you pass --device gpu.\n");
    }
    Ok(worse)
}

#[cfg(test)]
mod tests {
    #[test]
    fn kernels_agree_with_the_cpu() {
        if let Err(e) = super::super::adapter() {
            eprintln!("skipped: {e}");
            return;
        }
        let mut report = String::new();
        let worse = super::check(1 << 19, &mut |line| report += line).unwrap();
        println!("{report}");
        // drivers may round or fuse differently; a real bug loses accuracy
        assert!(worse <= super::TOLERANCE, "{report}");
    }
}
