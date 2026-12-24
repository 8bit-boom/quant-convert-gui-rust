//! Run every GPU kernel on test data and compare it with the CPU code.

use super::{GroupedCodes, FORCED};
use crate::convrot::{self, Grouped};
use crate::gguf::quantize::{quantize_on_cpu, shader_check};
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
            17 => block.iter_mut().for_each(|v| *v *= 3e4),
            19 => block[1..].fill(0.0),
            23 => block.iter_mut().enumerate().for_each(|(j, v)| *v = if j % 2 == 0 { -0.0 } else { 0.0 }),
            29 => block.iter_mut().enumerate().for_each(|(j, v)| *v = if j % 3 == 0 { -0.0 } else { v.abs() }),
            31 => block.iter_mut().enumerate().for_each(|(j, v)| *v = if j % 3 == 0 { 0.0 } else { -v.abs() }),
            _ => {}
        }
    }
    data
}

/// (items that differ, items compared)
fn differing<T: PartialEq>(a: &[T], b: &[T], size: usize) -> (usize, usize) {
    if a.len() != b.len() {
        return (a.len().max(1), a.len().max(1));
    }
    let n = a.chunks(size).zip(b.chunks(size)).filter(|(x, y)| x != y).count();
    (n, a.len().div_ceil(size))
}

/// Values per test tensor for the app and command line; tests use fewer.
pub const VALUES: usize = 1 << 21;

/// Run `work` twice and time the second run: the first compiles the shader
/// and warms the caches.
fn timed<T>(mut work: impl FnMut() -> T) -> (T, f64) {
    work();
    let start = Instant::now();
    let out = work();
    (out, start.elapsed().as_secs_f64())
}

/// Log one line per kernel (differences from the CPU, and both speeds) and
/// return the largest differing fraction. `Err` without an adapter or when a
/// kernel fails to run.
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
    worst: f64,
    cpu: f64,
    gpu: f64,
}

impl Report<'_> {
    /// `differs` holds (name of the output, (differing, total)).
    fn kernel(&mut self, name: &str, differs: &[(&str, (usize, usize))], cpu: f64, gpu: f64) {
        let text: Vec<String> = differs
            .iter()
            .filter(|(_, (n, _))| *n > 0)
            .map(|(what, (n, total))| format!("{n} of {total} {what} differ"))
            .collect();
        let verdict = if text.is_empty() { "identical".to_string() } else { text.join(", ") };
        for (_, (n, total)) in differs {
            self.worst = self.worst.max(*n as f64 / *total as f64);
        }
        self.cpu += cpu;
        self.gpu += gpu;
        (self.log)(&format!(
            "  {name:<6} CPU {:>8.1} ms   GPU {:>8.1} ms   {:>6.2}x   {verdict}\n",
            cpu * 1e3,
            gpu * 1e3,
            cpu / gpu.max(1e-9),
        ));
    }
}

fn run(values: usize, log: &mut dyn FnMut(&str)) -> Result<f64, String> {
    log(&format!("{}\n", super::describe()));
    log(&format!("Testing on {values} values per kernel; CPU uses {} threads.\n\n", rayon::current_num_threads()));
    let mut report = Report { log, worst: 0.0, cpu: 0.0, gpu: 0.0 };
    let data = weights(values);
    let failed = |name: &str| format!("{name} failed on the GPU (see the terminal)");

    use GgmlType::*;
    for t in [Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K] {
        let (gpu, gpu_time) = timed(|| shader_check(&data, t));
        let gpu = gpu.ok_or_else(|| failed(t.name()))?;
        let (cpu, cpu_time) = timed(|| quantize_on_cpu(&data, t).expect("has an encoder"));
        report.kernel(t.name(), &[("blocks", differing(&gpu, &cpu, t.block().1))], cpu_time, gpu_time);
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
    let differs = [("codes", differing(&codes, &cpu, 1)), ("scales", differing(&scales, &cpu_scales, 1))];
    report.kernel("INT8", &differs, cpu_time, gpu_time);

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
    let differs = [("bytes", differing(&packed, &cpu, 1)), ("scales", differing(&scales, &cpu_scales, 1))];
    report.kernel("INT4", &differs, cpu_time, gpu_time);

    for (name, bits) in [("W3A8", 3), ("W4A8", 4), ("W5A8", 5)] {
        // the codebook is fitted on the CPU either way, so it is not timed
        let codebook = (bits != 5).then(|| convrot::decide_codebook(&data, K, bits));
        let enc = Grouped { bits, codebook: codebook.as_deref() };
        let width = enc.packed_row_bytes(K);
        let (gpu, gpu_time) = timed(|| {
            let found = super::grouped_rows(&data, K, codebook.as_deref())?;
            let mut packed = vec![0u8; rows * width];
            for (c, p) in found.codes.chunks(K).zip(packed.chunks_mut(width)) {
                convrot::pack_codes(c, bits, p);
            }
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
        let differs = [
            ("bytes", differing(&gpu_packed, &cpu_packed, 1)),
            ("group scales", differing(&s_rel, &cpu_rel, 1)),
            ("row scales", differing(&s_channel, &cpu_channel, 1)),
        ];
        report.kernel(name, &differs, cpu_time, gpu_time);
    }

    let Report { log, worst, cpu, gpu } = report;
    log(&format!(
        "\nAll kernels: CPU {cpu:.2} s, GPU {gpu:.2} s - the GPU is {:.2}x the CPU's speed.\n",
        cpu / gpu.max(1e-9)
    ));
    if worst == 0.0 {
        log("The GPU output is identical to the CPU's.\n");
    } else {
        log(&format!(
            "The GPU output differs where listed above (at most {:.3}% of a kernel's output). Small differences \
             come from the driver's rounding; large ones mean this GPU should not be used (turn it off above).\n",
            worst * 100.0
        ));
    }
    if super::adapter().as_ref().is_ok_and(|g| g.software) {
        log("This is a software renderer, not a GPU: conversions use the CPU unless you pass --device gpu.\n");
    }
    Ok(worst)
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
        let worst = super::check(1 << 19, &mut |line| report += line).unwrap();
        println!("{report}");
        // drivers may round or fuse differently; a real bug differs far more
        assert!(worst < 0.02, "{report}");
    }
}
