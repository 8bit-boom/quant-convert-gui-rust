//! "Compare Simple vs Learned": converts a few layers of the chosen model both
//! ways, exactly as Convert would, and reports each one's error and time.

use super::convert::{build_options, check_input, guard_w6a8_fast_math, input_of, native_w6a8, stream_ctq};
use super::{App, Form, Job};
use crate::backends::int4;
use crate::checkpoint_file::{fp8_e4m3fn, Checkpoint};
use crate::convrot::{rotate_row, rotate_row_64};
use crate::options::build_args;
use crate::runner::{self, Exit};
use safetensors::tensor::TensorView;
use safetensors::Dtype;
use std::path::Path;
use std::time::Instant;

const FORMATS: [&str; 3] = ["w6a8", "int8_convrot", "int8_plain"];

/// A layer picked for the comparison.
struct Sample {
    key: String,
    rows: usize,
    cols: usize,
}

/// Up to `count` of the model's bigger 2-D weights, spread through it. Also the
/// number of weights in all the layers it could have picked.
fn pick(model: &Checkpoint, count: usize) -> anyhow::Result<(Vec<Sample>, usize)> {
    let mut all = Vec::new();
    for key in model.keys() {
        let t = model.tensor(key)?;
        let special = ["norm", "embed"].iter().any(|s| key.to_lowercase().contains(s));
        if let [rows, cols] = *t.shape {
            if key.ends_with(".weight") && t.is_float() && !special && rows >= 16 && cols % 256 == 0 {
                all.push(Sample { key: key.clone(), rows, cols });
            }
        }
    }
    let total = all.iter().map(|s| s.rows * s.cols).sum();
    let mut sizes: Vec<usize> = all.iter().map(|s| s.rows * s.cols).collect();
    sizes.sort_unstable();
    let median = sizes.get(sizes.len() / 2).copied().unwrap_or(0);
    all.retain(|s| s.rows * s.cols >= median);
    let count = count.clamp(1, all.len().max(1));
    let step = all.len() as f64 / count as f64;
    let chosen: Vec<usize> = (0..count).map(|i| ((i as f64 + 0.5) * step) as usize).collect();
    let mut index = 0;
    all.retain(|_| {
        index += 1;
        chosen.contains(&(index - 1))
    });
    Ok((all, total))
}

fn write_sample(model: &Checkpoint, samples: &[Sample], path: &Path) -> anyhow::Result<()> {
    let mut views = Vec::new();
    for s in samples {
        let t = model.tensor(&s.key)?;
        views.push((s.key.clone(), TensorView::new(t.dtype, t.shape.to_vec(), t.data)?));
    }
    safetensors::serialize_to_file(views, None, path)?;
    Ok(())
}

/// The quantized layer as floats, in the basis it was quantized in: rotated for
/// ConvRot formats. `None` if the output left the layer unquantized.
fn decode(out: &Checkpoint, key: &str, cols: usize) -> anyhow::Result<Option<Vec<f32>>> {
    let base = key.trim_end_matches(".weight");
    let weight = out.tensor(key)?;
    let find = |name: &str| out.tensor(&format!("{base}.{name}")).ok();
    if let (Some(s_rel), Some(s_channel)) = (find("weight_s_rel"), find("weight_s_channel")) {
        anyhow::ensure!(weight.dtype == Dtype::I8, "unexpected W6A8 weight type");
        let (s_rel, s_channel) = (
            match s_rel.dtype {
                Dtype::F8_E4M3 => s_rel.data.iter().map(|b| fp8_e4m3fn(*b)).collect(),
                _ => s_rel.to_f32()?,
            },
            s_channel.to_f32()?,
        );
        let groups = s_rel.len() / s_channel.len();
        let mut values = Vec::with_capacity(s_channel.len() * cols);
        for (row, p) in weight.data.chunks(cols * 3 / 4).enumerate() {
            for c in 0..cols {
                let code = ((p[c / 2] >> (4 * (c % 2))) & 15) | (((p[cols / 2 + c / 4] >> (2 * (c % 4))) & 3) << 4);
                let scale = s_rel[row * groups + c / (cols / groups)];
                let level = ((f32::from(code) - 32.0) * scale).round_ties_even().clamp(-127.0, 127.0);
                values.push(level * s_channel[row]);
            }
        }
        return Ok(Some(values));
    }
    if weight.dtype != Dtype::I8 {
        return Ok(None);
    }
    let Some(scale) = find("weight_scale").or_else(|| find("scale_weight")) else {
        anyhow::bail!("{base}: no scale tensor in the output");
    };
    let scale = scale.to_f32()?;
    let rows = weight.elements() / cols;
    anyhow::ensure!(scale.len() == 1 || scale.len() == rows, "{base}: block-wise scales aren't supported here");
    let values = weight.to_f32()?;
    Ok(Some(values.iter().enumerate().map(|(i, v)| v * scale[if scale.len() == 1 { 0 } else { i / cols }]).collect()))
}

/// `‖original − quantized‖ / ‖original‖`. ConvRot is orthogonal, so rotating
/// the original gives the same number as un-rotating the quantized weights.
fn relative_error(mut original: Vec<f32>, quantized: &[f32], cols: usize, group: Option<i64>) -> f64 {
    match group {
        Some(256) => original.chunks_mut(cols).for_each(rotate_row),
        Some(64) => original.chunks_mut(cols).for_each(rotate_row_64),
        _ => {}
    }
    let (mut error, mut size) = (0.0f64, 0.0f64);
    for (w, q) in original.iter().zip(quantized) {
        error += f64::from(w - q).powi(2);
        size += f64::from(*w).powi(2);
    }
    (error / size.max(f64::MIN_POSITIVE)).sqrt()
}

/// Convert the sample one way. `None` if the user stopped it.
fn convert(app: &App, job: &Job, form: &Form, input: &str, output: &str) -> Result<Option<f64>, String> {
    let start = Instant::now();
    if native_w6a8(form) {
        let request = int4::Request {
            input_path: input,
            output_path: output,
            int4_regex: None,
            preset: "none",
            exclude_regex: None,
            fallback_int8: false,
            target: "w6a8",
            w6a8: int4::W6a8::default(),
        };
        int4::convert(&request, Some(&job.control), None, &mut |_, _, _| {}).map_err(|e| format!("{e:#}"))?;
    } else {
        let mut options = build_options(app, form, input);
        options.output_path = Some(output.to_string());
        let python = form.s("python_exe");
        let python = Some(python.as_str()).filter(|p| !p.is_empty());
        if !runner::ctq_supports_format(&options.quant_format, python) {
            return Err("ctq is missing or too old - click 'Install everything missing' on the Environment tab.".into());
        }
        guard_w6a8_fast_math(&mut options, python);
        let args = build_args(&options).map_err(|e| format!("Can't build a valid command: {e}"))?;
        match stream_ctq(job, &args, python, None).0 {
            Exit::Ok => {}
            Exit::Cancelled | Exit::Stopped => return Ok(None),
            Exit::Failed(code) => return Err(format!("ctq exited with code {code}.")),
        }
    }
    Ok(Some(start.elapsed().as_secs_f64()))
}

pub fn run(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let input = input_of(form);
    check_input(&input)?;
    let format = form.or("fmt", "int8_convrot");
    if !FORMATS.contains(&format.as_str()) {
        return Err("This comparison works with W6A8, INT8 ConvRot and plain INT8. Pick one of those formats.".into());
    }
    let group = match format.as_str() {
        "w6a8" => Some(256),
        "int8_convrot" => Some(form.i("convrot_group_size", 256)),
        _ => None,
    };
    if group.is_some_and(|g| g != 256 && g != 64) {
        return Err("This comparison handles ConvRot group sizes 64 and 256 only.".into());
    }

    let error = |e: anyhow::Error| format!("{e:#}");
    let model = Checkpoint::open(&input).map_err(error)?;
    let (samples, total) = pick(&model, form.i("compare_layers", 3).max(1) as usize).map_err(error)?;
    if samples.is_empty() {
        return Err("No 2-D weight with a width divisible by 256 in this model.".into());
    }
    let dir = app.dirs.merged.join(format!("compare-{}-{}", std::process::id(), job.id));
    std::fs::create_dir_all(&dir).map_err(|e| format!("Can't create {}: {e}", dir.display()))?;
    let sample = dir.join("sample.safetensors");
    let outputs = [dir.join("simple.safetensors"), dir.join("learned.safetensors")];
    let result = (|| {
        write_sample(&model, &samples, &sample).map_err(error)?;
        job.line(format!("Comparing Simple and Learned on {} layer(s):", samples.len()));
        for s in &samples {
            job.line(format!("  {} ({}×{})", s.key, s.rows, s.cols));
        }
        let mut seconds = [0.0; 2];
        for (i, mode) in ["simple", "learned"].into_iter().enumerate() {
            job.line(format!("\n--- {mode} ---"));
            let mut form = Form(form.0.clone());
            form.set("quality_mode", mode);
            form.set("preset", "none");
            for key in ["exclude_layers", "custom_layers", "custom_type", "fallback"] {
                form.set(key, "");
            }
            let paths = (sample.to_string_lossy(), outputs[i].to_string_lossy());
            match convert(app, job, &form, &paths.0, &paths.1)? {
                Some(t) => seconds[i] = t,
                None => return Ok(job.line("\n⏹ Stopped.")),
            }
        }

        let [simple, learned] = [&outputs[0], &outputs[1]].map(Checkpoint::open);
        let (simple, learned) = (simple.map_err(error)?, learned.map_err(error)?);
        let mut table = String::from("\nError against the original weights (lower is better)\n");
        let (mut sums, mut counted) = ([0.0f64; 2], 0);
        for s in &samples {
            let original = model.tensor(&s.key).and_then(|t| t.to_f32()).map_err(error)?;
            let mut row = [0.0; 2];
            for (i, out) in [&simple, &learned].into_iter().enumerate() {
                let values = decode(out, &s.key, s.cols).map_err(error)?;
                let values = values.ok_or_else(|| format!("{} was not quantized.", s.key))?;
                row[i] = relative_error(original.clone(), &values, s.cols, group);
                sums[i] += row[i];
            }
            counted += 1;
            table += &format!("  {}\n      Simple {:.3}%   Learned {:.3}%\n", s.key, row[0] * 100.0, row[1] * 100.0);
        }
        let [a, b] = sums.map(|s| s / f64::from(counted));
        let change = (1.0 - b / a.max(f64::MIN_POSITIVE)) * 100.0;
        job.line(table);
        job.line(format!(
            "Average: Simple {:.3}%, Learned {:.3}% - Learned's error is {:.1}% {} than Simple's.",
            a * 100.0,
            b * 100.0,
            change.abs(),
            if change >= 0.0 { "lower" } else { "higher" }
        ));
        let sampled: usize = samples.iter().map(|s| s.rows * s.cols).sum();
        let scale = total as f64 / sampled as f64;
        job.line(format!(
            "Time for these layers: Simple {:.1} s, Learned {:.1} s. Very roughly, for every such layer in the \
             model: Simple {:.1} min, Learned {:.1} min.",
            seconds[0],
            seconds[1],
            seconds[0] * scale / 60.0,
            seconds[1] * scale / 60.0
        ));
        job.line("This measures weight error only. Compare images with the same prompt and seed to judge quality.");
        Ok(())
    })();
    for path in outputs.iter().chain([&sample]) {
        let _ = std::fs::remove_file(path);
    }
    let _ = std::fs::remove_dir(&dir);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_are_picked_and_native_w6a8_decodes_to_its_step_size() {
        let dir = std::env::temp_dir().join(format!("qcg-rounding-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (input, output) = (dir.join("in.safetensors"), dir.join("out.safetensors"));
        let data: Vec<u8> = (0..32 * 256).flat_map(|i| ((i as f32 * 0.7).sin() * 0.05).to_le_bytes()).collect();
        let views = (0..4)
            .map(|i| (format!("blocks.{i}.w.weight"), TensorView::new(Dtype::F32, vec![32, 256], &data).unwrap()));
        safetensors::serialize_to_file(views, None, &input).unwrap();

        let model = Checkpoint::open(&input).unwrap();
        let (samples, total) = pick(&model, 2).unwrap();
        let keys: Vec<&str> = samples.iter().map(|s| s.key.as_str()).collect();
        assert_eq!((keys, total), (vec!["blocks.1.w.weight", "blocks.3.w.weight"], 4 * 32 * 256));

        let request = int4::Request {
            input_path: input.to_str().unwrap(),
            output_path: output.to_str().unwrap(),
            int4_regex: None,
            preset: "none",
            exclude_regex: None,
            fallback_int8: false,
            target: "w6a8",
            w6a8: int4::W6a8::default(),
        };
        int4::convert(&request, None, None, &mut |_, _, _| {}).unwrap();
        let out = Checkpoint::open(&output).unwrap();
        let original = model.tensor(&samples[0].key).unwrap().to_f32().unwrap();
        let values = decode(&out, &samples[0].key, 256).unwrap().unwrap();
        let error = relative_error(original, &values, 256, Some(256));
        // 6 bits: a step of about 1/31 of each group's peak
        assert!((0.002..0.04).contains(&error), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
