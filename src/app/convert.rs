//! The Convert tab: ctq runs as a subprocess; INT4/W3A8-W5A8 and GGUF are
//! converted natively. Batch queue, resume, estimate and command preview.

use super::{App, Form, Job};
use crate::backends::{gguf_convert, int4};
use crate::checkpoints::{self as ckpt, Checkpoint};
use crate::loop_timing::LoopPhaseTimer;
use crate::model_card::CardInfo;
use crate::options::{build_args, format_command, ConvertOptions};
use crate::run_control::RunCancelled;
use crate::runner::{self, Exit, StreamOptions};
use crate::util::{compile_regex, file_name, now_stamp};
use crate::{env_check, presets, sharded, size_estimate};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn is_grouped(format: &str) -> bool {
    format != "w6a8" && int4::grouped_format(format).is_some()
}

/// Plain W6A8 with simple rounding is converted by this app, which can stop and
/// resume it. Learned rounding and mixed-precision layers still need ctq.
pub(super) fn native_w6a8(form: &Form) -> bool {
    form.or("fmt", "int8_convrot") == "w6a8"
        && form.or("quality_mode", "simple") == "simple"
        && ["custom_layers", "custom_type", "fallback"].iter().all(|k| form.opt(k).is_none())
}

/// Formats converted by this app itself rather than by ctq.
fn is_native(format: &str) -> bool {
    format == "int4_convrot" || format == "gguf" || is_grouped(format)
}

pub(super) fn input_of(form: &Form) -> String {
    let key = if form.s("source") == "local" { "input_local" } else { "input_hf_local" };
    form.path(key)
}

pub fn build_options(app: &App, form: &Form, input: &str) -> ConvertOptions {
    let format = form.or("fmt", "int8_convrot");
    let mut scaling = form.or("scaling_mode", "row");
    let mut simple = form.or("quality_mode", "simple") == "simple";
    let (quant_format, convrot) = match format.as_str() {
        "int8_convrot" => {
            scaling = "row".into();
            ("int8".to_string(), true)
        }
        "int8_plain" => ("int8".to_string(), false),
        // ctq's learned INT4 produced byte-identical output to simple rounding
        "int4_ctq" => {
            simple = true;
            ("int4".to_string(), false)
        }
        other => (other.to_string(), false),
    };
    let name = form.s("output_name");
    let output_path = (!form.b("auto_output", true) && !name.is_empty()).then(|| app.output_path(&name, ""));
    let mut options = ConvertOptions {
        input_path: input.to_string(),
        output_path,
        quant_format,
        scaling_mode: scaling,
        block_size: form.f("block_size").map(|v| v as i64).filter(|v| *v > 0),
        convrot,
        convrot_group_size: form.i("convrot_group_size", 256),
        dynamic_convrot: form.b("dynamic_convrot", false),
        simple,
        comfy_quant: form.b("comfy_quant", true),
        save_quant_metadata: form.b("save_metadata", true),
        low_memory: form.b("low_memory", true),
        preset: form.or("preset", "none"),
        exclude_layers: form.opt("exclude_layers"),
        custom_layers: form.opt("custom_layers"),
        custom_type: form.opt("custom_type"),
        custom_scaling_mode: form.opt("custom_scaling_mode"),
        custom_convrot: form.b("custom_convrot", false),
        custom_convrot_group_size: form.i("custom_convrot_group_size", 256),
        custom_simple: form.b("custom_simple", true),
        fallback: form.opt("fallback"),
        fallback_simple: form.b("fallback_simple", false),
        device: form.opt("device"),
        output_dtype: form.or("output_dtype", "bfloat16"),
        verbose: form.or("verbose", "NORMAL"),
        calib_samples: form.i("calib_samples", 3072),
        optimizer: form.or("optimizer", "prodigy"),
        num_iter: form.i("num_iter", 4000),
        manual_seed: form.i("manual_seed", -1),
        fast_math: form.b("fast_math", false),
        loss_sync_batch: form.i("loss_sync_batch", 1),
        snapshot_interval: form.i("snapshot_interval", 1),
        compile_loop: form.b("compile_loop", false),
        ..ConvertOptions::default()
    };
    options.make_w6a8_resumable();
    // ctq would give every mix the same "mixed" name, overwriting the others
    let mix = form.s("mix");
    let is_mix = presets::MIXES.iter().any(|m| !m.id.is_empty() && m.id == mix);
    if is_mix && !input.is_empty() && options.output_path.is_none() {
        let name = format!("{}_{}_{mix}.safetensors", sharded::logical_stem(input), options.quant_format);
        options.output_path = Some(app.dirs.converted.join(name).to_string_lossy().into_owned());
    }
    options
}

/// Drops `--fast_math` from a W6A8 run when the installed ctq would crash on it.
/// Returns whether it did.
pub(super) fn guard_w6a8_fast_math(options: &mut ConvertOptions, python: Option<&str>) -> bool {
    let drop = options.quant_format == "w6a8" && options.fast_math && !runner::ctq_supports_w6a8_fast_math(python);
    options.fast_math &= !drop;
    drop
}

/// The text of the "Command ctq will run" box.
pub fn preview(app: &App, form: &Form) -> String {
    match form.or("fmt", "int8_convrot").as_str() {
        "gguf" => "(GGUF doesn't run through ctq - it is converted by this app.)".into(),
        "w6a8" if native_w6a8(form) => "(W6A8 doesn't run through ctq - it is converted by this app.)".into(),
        "int4_convrot" => "(INT4 ConvRot (pick layers) doesn't run through ctq - it is converted by this app.)".into(),
        f if is_grouped(f) => "(This format doesn't run through ctq - it is converted by this app.)".into(),
        _ => {
            let input =
                Some(input_of(form)).filter(|p| !p.is_empty()).unwrap_or_else(|| "placeholder.safetensors".into());
            format_command(&build_options(app, form, &input)).unwrap_or_else(|e| format!("(invalid options: {e})"))
        }
    }
}

pub fn estimate(app: &App, form: &Form) -> String {
    let input = input_of(form);
    if input.is_empty() || !sharded::input_exists(&input) {
        return "Pick an input file (local path, or download a Hugging Face file) first.".into();
    }
    let vram = env_check::check_environment().gpu_vram_gb;
    let format = form.or("fmt", "int8_convrot");
    let preset = form.or("preset", "none");
    let exclude = form.opt("exclude_layers");
    let exclude = exclude.as_deref();
    let int4_regex = form.opt("int4_layers_regex");
    match format.as_str() {
        "int4_convrot" => size_estimate::estimate_int4_mixed_from_file(
            &input,
            int4_regex.as_deref(),
            &preset,
            exclude,
            form.b("int4_fallback_int8", true),
            vram,
            "int4",
        ),
        f if is_grouped(f) => {
            size_estimate::estimate_int4_mixed_from_file(&input, None, &preset, exclude, true, vram, f)
        }
        "gguf" => {
            size_estimate::estimate_gguf_from_file(&input, &form.or("gguf_quant_type", "Q8_0"), &preset, exclude, vram)
        }
        _ => size_estimate::estimate_from_file(&input, &build_options(app, form, &input), vram),
    }
}

fn cancelled(e: &anyhow::Error) -> bool {
    e.downcast_ref::<RunCancelled>().is_some()
}

pub(super) fn check_input(input: &str) -> Result<(), String> {
    if input.is_empty() {
        return Err("Pick an input file (local path or downloaded Hugging Face file) first.".into());
    }
    if !sharded::input_exists(input) {
        return Err(format!("Input file not found on disk: {input}"));
    }
    Ok(())
}

/// The form as saved in a checkpoint: access tokens never go to disk.
fn without_secrets(form: &Form) -> Map<String, Value> {
    let mut params = form.0.clone();
    params.retain(|name, _| !name.contains("token"));
    params
}

/// The checkpoint parameters are the form itself, so a resume sees exactly
/// what the run was started with.
fn native_checkpoint(app: &App, form: &Form, backend: &str, output: &str) -> Result<Option<Checkpoint>, String> {
    if !form.b("save_progress", true) {
        return Ok(None);
    }
    let mut params = without_secrets(form);
    params.insert("output_path".into(), output.into());
    ckpt::create_checkpoint(&app.dirs.checkpoints, backend, params, output, 0)
        .map(Some)
        .map_err(|e| format!("Couldn't create a checkpoint: {e}"))
}

fn resume_note(job: &Job, cp: Option<&Checkpoint>) {
    match cp {
        Some(cp) if cp.completed_count() > 0 => job.line(format!(
            "⏯ Resuming: {}/{} tensors already done - reusing them from the checkpoint.\n",
            cp.completed_count(),
            cp.total
        )),
        Some(_) => job.line("💾 Resumable progress is being saved - you can Stop & resume this run at any point.\n"),
        None => {}
    }
}

/// Shared end of a native run: stop, failure or cleanup of the checkpoint.
fn native_outcome<T>(
    app: &App,
    job: &Job,
    cp: Option<Checkpoint>,
    result: anyhow::Result<T>,
) -> Result<Option<T>, String> {
    match result {
        Ok(stats) => {
            if let Some(cp) = cp {
                // the output exists, so the per-tensor files are dead weight
                let _ = ckpt::delete_checkpoint(&app.dirs.checkpoints, &cp.id());
            }
            Ok(Some(stats))
        }
        Err(e) if cancelled(&e) => {
            match cp {
                Some(cp) => job.line(format!(
                    "\n⏹ Stopped - progress saved ({}/{} tensors).\nResume it any time from the 'Resume a saved run' \
                     list (even after closing the app).",
                    cp.completed_count(),
                    cp.total
                )),
                None => job.line("\n⏹ Stopped. Progress saving was off, so there is nothing to resume."),
            }
            Ok(None)
        }
        Err(e) => {
            if let Some(cp) = cp.filter(|c| c.completed_count() > 0) {
                job.line(format!(
                    "💡 {}/{} finished tensors are in the checkpoint - you can resume instead of starting over.",
                    cp.completed_count(),
                    cp.total
                ));
            }
            Err(format!("Conversion failed: {e:#}"))
        }
    }
}

fn run_int4(app: &App, job: &Job, form: &Form, mut cp: Option<Checkpoint>) -> Result<Option<PathBuf>, String> {
    let input = input_of(form);
    check_input(&input)?;
    let format = form.or("fmt", "int4_convrot");
    let grouped = is_grouped(&format);
    let w6a8 = format == "w6a8";
    let target = if grouped || w6a8 { format.as_str() } else { "int4" };
    let label = if grouped || w6a8 { target.to_uppercase() } else { "INT4 ConvRot".into() };
    // grouped formats have no layer picking: every eligible layer
    let regex = if grouped || w6a8 { None } else { form.opt("int4_layers_regex") };
    let fallback = grouped || form.b("int4_fallback_int8", true);
    let preset = form.or("preset", "none");
    let exclude = form.opt("exclude_layers");

    let output = match &cp {
        Some(cp) => cp.output_path.clone(),
        None => {
            let suffix = if grouped || w6a8 { target.to_string() } else { "int4-mixed".into() };
            let default = format!("{}-{suffix}.safetensors", sharded::logical_stem(&input));
            let name = if form.b("auto_output", true) { String::new() } else { form.s("output_name") };
            app.output_path(&name, &default)
        }
    };
    if cp.is_none() {
        cp = native_checkpoint(app, form, "int4", &output)?;
    }
    job.line(format!("Converting to {label} (native)\n  input:  {input}\n  output: {output}"));
    if !grouped && !w6a8 {
        job.line(format!("  INT4 layers regex: {}", regex.as_deref().unwrap_or("(none — no layers go INT4)")));
    }
    job.line(format!("  preset: {preset}\n"));
    resume_note(job, cp.as_ref());
    if let Some(parent) = Path::new(&output).parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Can't create {}: {e}", parent.display()))?;
    }

    let request = int4::Request {
        input_path: &input,
        output_path: &output,
        int4_regex: regex.as_deref(),
        preset: &preset,
        exclude_regex: exclude.as_deref(),
        fallback_int8: fallback,
        target,
        w6a8: int4::W6a8 {
            comfy_quant: form.b("comfy_quant", true),
            save_metadata: form.b("save_metadata", true),
            full_precision_matrix_mult: form.b("full_precision_matrix_mult", false),
            float16: form.or("output_dtype", "bfloat16") == "float16",
        },
    };
    job.line(format!("Encoders: {}", crate::gpu::describe()));
    let result = int4::convert(&request, Some(&job.control), cp.as_mut(), &mut |i, n, key| {
        job.progress(i as u64, n as u64, format!("{i}/{n}: {key}"));
        job.line(format!("({i}/{n}) {key}"));
    });
    let Some(stats) = native_outcome(app, job, cp, result)? else { return Ok(None) };

    if stats.gpu_count > 0 {
        job.line(format!("\n{} layer(s) were encoded on the GPU.", stats.gpu_count));
    } else if grouped || w6a8 {
        job.line("\nEncoded on the CPU (automatic mode uses whichever is faster).");
    }
    job.line(format!(
        "\n✅ Conversion finished.\n  {} layer(s) → {label}\n  {} layer(s) → INT8 tensorwise (fallback)\n  \
         {} layer(s) kept at original/BF16 precision",
        stats.int4_count, stats.int8_count, stats.kept_count
    ));
    if stats.skipped_shape_count > 0 && !w6a8 {
        job.line(format!(
            "  ⚠️ {} layer(s) were meant for {label} but their width isn't divisible by 256, so they went INT8 instead.",
            stats.skipped_shape_count
        ));
    }
    let path = PathBuf::from(&output);
    job.line(format!("Output: {output}"));
    app.write_model_card(
        form,
        job,
        CardInfo {
            kind: if grouped || w6a8 { "grouped_int8" } else { "int4" }.into(),
            output_path: output.clone(),
            source: input,
            quant_label: format!("{label} ({} format)", if w6a8 { "ComfyUI" } else { "comfy-kitchen" }),
            settings: vec![
                ("Preset".into(), preset),
                ("INT4 layer regex".into(), regex.unwrap_or_default()),
                ("INT8 fallback for other layers".into(), if fallback { "yes" } else { "no" }.into()),
                ("Kept at full precision (regex)".into(), exclude.unwrap_or_default()),
            ],
            summary: vec![
                format!("{} layer(s) {label}", stats.int4_count),
                format!("{} layer(s) INT8 tensorwise (fallback)", stats.int8_count),
                format!("{} layer(s) kept at original precision", stats.kept_count),
            ],
            ..CardInfo::default()
        },
    );
    app.result(job, &path);
    Ok(Some(path))
}

fn run_gguf(app: &App, job: &Job, form: &Form, mut cp: Option<Checkpoint>) -> Result<Option<PathBuf>, String> {
    let input = input_of(form);
    check_input(&input)?;
    let quant = form.or("gguf_quant_type", "Q8_0");
    let preset = form.or("preset", "none");
    let exclude = form.opt("exclude_layers");
    let output = match &cp {
        Some(cp) => cp.output_path.clone(),
        None => {
            let default = format!("{}-{quant}.gguf", sharded::logical_stem(&input));
            let name = if form.b("auto_output", true) { String::new() } else { form.s("output_name") };
            app.output_path(&name, &default)
        }
    };
    if cp.is_none() {
        cp = native_checkpoint(app, form, "gguf", &output)?;
    }
    job.line(format!(
        "Converting to GGUF ({quant}, native encoder)\n  input:  {input}\n  output: {output}\n  preset: {preset}\n"
    ));
    resume_note(job, cp.as_ref());

    let request = gguf_convert::Request {
        input_path: &input,
        output_path: &output,
        quant_type: &quant,
        preset: &preset,
        exclude_regex: exclude.as_deref(),
    };
    job.line(format!("Encoders: {}", crate::gpu::describe()));
    let result = gguf_convert::convert(&request, Some(&job.control), cp.as_mut(), &mut |i, n, key| {
        job.progress(i as u64, n as u64, format!("{i}/{n}: {key}"));
        job.line(format!("({i}/{n}) {key}"));
    });
    let Some(stats) = native_outcome(app, job, cp, result)? else { return Ok(None) };

    job.line(format!(
        "\n✅ Conversion finished. Detected architecture: {}\n  {} layer(s) → {quant}\n  \
         {} layer(s) kept F32 (1D / tiny / precision-sensitive)",
        stats.arch, stats.quantized_count, stats.f32_kept_count
    ));
    let mut summary = vec![
        format!("{} layer(s) quantized to {quant}", stats.quantized_count),
        format!("{} layer(s) kept F32 (1D / tiny / precision-sensitive)", stats.f32_kept_count),
        format!("{} layer(s) fell back to F16 (shape not divisible by 32)", stats.fallback_f16_count),
    ];
    if stats.fallback_f16_count > 0 {
        job.line(format!(
            "  ⚠️ {} layer(s) had a shape not divisible by 32 and fell back to F16 instead of {quant}.",
            stats.fallback_f16_count
        ));
    }
    if stats.fallback_legacy_count > 0 {
        job.line(format!(
            "  ℹ️ {} layer(s) have a row length that isn't a multiple of 256 (required by {quant}), so they use the \
             legacy type llama.cpp falls back to (Q2_K/Q3_K→Q4_0, Q4_K→Q5_0, Q5_K→Q5_1, Q6_K→Q8_0).",
            stats.fallback_legacy_count
        ));
        summary.push(format!(
            "{} layer(s) used a legacy type (row length not a multiple of 256)",
            stats.fallback_legacy_count
        ));
    }
    if stats.high_dim_f32_count > 0 {
        job.line(format!(
            "  ℹ️ {} tensor(s) with more than 4 dimensions (e.g. a video model's Conv3d patch embedding) were stored \
             as unquantized F32 - ComfyUI-GGUF's loader expects them this way.",
            stats.high_dim_f32_count
        ));
        summary.push(format!("{} tensor(s) with >4 dimensions stored as F32", stats.high_dim_f32_count));
    }
    job.line(format!("Output: {output}"));
    app.write_model_card(
        form,
        job,
        CardInfo {
            kind: "gguf_image".into(),
            output_path: output.clone(),
            source: input,
            quant_label: quant,
            settings: vec![
                ("Architecture".into(), stats.arch.clone()),
                ("Preset".into(), preset),
                ("Kept at full precision (regex)".into(), exclude.unwrap_or_default()),
            ],
            summary,
            ..CardInfo::default()
        },
    );
    let path = PathBuf::from(&output);
    app.result(job, &path);
    Ok(Some(path))
}

/// Progress lines of ctq: "(12/264) Processing (INT8): blocks.0.mlp.up.weight".
fn ctq_progress(line: &str) -> Option<(u64, u64, String)> {
    let re = compile_regex(r"\((\d+)/(\d+)\)\s*(Processing|Skipping)").ok()?;
    let m = re.captures(line).ok().flatten()?;
    let (current, total): (u64, u64) = (m[1].parse().ok()?, m[2].parse().ok()?);
    let layer = line.split_once(':').map_or("", |(_, t)| t.split(" (").next().unwrap_or("").trim());
    let text = format!("{} {current}/{total}: {layer}", &m[3]);
    Some((current, total, text.trim_end_matches([':', ' ']).to_string()))
}

/// Run ctq, feeding the log, the progress bar and the loop timer.
pub(super) fn stream_ctq(
    job: &Job,
    args: &[String],
    python: Option<&str>,
    stop_file: Option<&Path>,
) -> (Exit, LoopPhaseTimer) {
    let argv = runner::resolve_command(args, python);
    let mut timer = LoopPhaseTimer::default();
    let options = StreamOptions { cwd: None, control: Some(&job.control), stop_file };
    let exit = runner::stream(&argv, &options, &mut |line| {
        job.log(line);
        for part in line.lines() {
            if let Some(note) = timer.feed(part) {
                job.line(note);
            }
        }
        if let Some((current, total, text)) = ctq_progress(line) {
            if total > 0 {
                job.progress(current, total, text);
            }
        }
    });
    if exit == Exit::Cancelled {
        if let Some(backup) = runner::preserve_partial_output(args) {
            job.line(format!("(partial output preserved: {backup} - resume restarts ctq from the beginning)"));
        }
    }
    (exit, timer)
}

/// ctq prints where it saved when no -o was given.
fn saved_to(log: &str) -> Option<String> {
    let re = compile_regex(r"(?i)Saved to[:\s]+(\S+\.safetensors)").ok()?;
    let found = re.captures(log).ok().flatten()?;
    Some(found[1].to_string())
}

/// The session snapshot a stopped ctq run is resumed from.
fn snapshot_ctq(
    app: &App,
    job: &Job,
    input: &str,
    args: &[String],
    command: &str,
    python: &str,
    native: Option<&Path>,
    output: &str,
) {
    let mut params = Map::new();
    params.insert("input_path".into(), input.into());
    params.insert("args".into(), json!(args));
    params.insert("command".into(), command.into());
    params.insert("python_exe".into(), python.into());
    if let Some(dir) = native {
        params.insert("checkpoint_dir".into(), dir.to_string_lossy().into_owned().into());
    }
    if let Err(e) = ckpt::create_checkpoint(&app.dirs.checkpoints, "ctq", params, output, 0) {
        job.line(format!("(couldn't save the session snapshot: {e})"));
    }
}

fn run_ctq(app: &App, job: &Job, form: &Form, format: &str) -> Result<Option<PathBuf>, String> {
    let mut input = input_of(form);
    check_input(&input)?;
    let python = form.s("python_exe");
    let python_opt = Some(python.as_str()).filter(|p| !p.is_empty());

    // ctq reads a single file, so shards are merged first (a raw byte copy)
    let mut merged_from = None;
    if let Some(set) = sharded::find_shards(&input).map_err(|e| e.to_string())? {
        let merged = sharded::merged_path_for(&set, &app.dirs.merged).map_err(|e| e.to_string())?;
        job.line(format!(
            "Sharded checkpoint ({}). convert_to_quant reads a single file, so the shards are merged first - a raw \
             byte copy, nothing is re-encoded:\n  {}",
            sharded::describe(&input).map_err(|e| e.to_string())?,
            merged.display()
        ));
        sharded::merge(&set, &merged, &mut |done, total, name| job.progress(done, total, format!("Merging {name}")))
            .map_err(|e| format!("Merge failed: {e}"))?;
        job.line("Merged.\n");
        merged_from = Some(set.entry_path().to_path_buf());
        input = merged.to_string_lossy().into_owned();
    }

    let mut options = build_options(app, form, &input);
    if let (Some(entry), None) = (&merged_from, &options.output_path) {
        // ctq's auto-name would land inside the merge cache
        let name = format!("{}-{format}.safetensors", sharded::logical_stem(entry));
        options.output_path = Some(app.dirs.converted.join(name).to_string_lossy().into_owned());
    }
    if options.rerouted_for_resume() {
        if options.output_path.is_none() {
            // ctq would call it "mixed"
            let name = format!("{}_learned_w6a8_int8.safetensors", sharded::logical_stem(&input));
            options.output_path = Some(app.dirs.converted.join(name).to_string_lossy().into_owned());
        }
        job.line(
            "Learned W6A8 runs through ctq's mixed-precision path (with a pattern matching no layer), so that Stop \
             saves progress after each finished layer.\n",
        );
    }
    if guard_w6a8_fast_math(&mut options, python_opt) {
        job.line("Fast math is off for this run: the installed ctq can't use it with W6A8. Update ctq to use it.\n");
    }
    let mut args = build_args(&options).map_err(|e| format!("Can't build a valid command: {e}"))?;
    let command = format_command(&options).map_err(|e| format!("Can't build a valid command: {e}"))?;

    const UPGRADE: &str = "click 'Install everything missing' on the Environment tab";
    if !runner::ctq_supports_format(&options.quant_format, python_opt) {
        return Err(format!("The installed ctq has no {} support — {UPGRADE}.", options.quant_format.to_uppercase()));
    }
    if options.uses_perf_flags() && !runner::ctq_supports_perf_flags(python_opt) {
        return Err(format!(
            "The installed ctq doesn't support the GPU speed flags — {UPGRADE}, or uncheck the GPU \
             speed options and try again."
        ));
    }
    let parent = options.output_path.as_deref().and_then(|p| Path::new(p).parent());
    let parent = parent.unwrap_or(&app.dirs.converted);
    std::fs::create_dir_all(parent).map_err(|e| format!("Can't create {}: {e}", parent.display()))?;
    if format == "int4_ctq" && form.or("quality_mode", "simple") != "simple" {
        job.line("INT4 (ctq) always uses simple rounding: its learned mode did not change the output.\n");
    }

    // a checkpoint-aware ctq resumes mid-run; older builds restart
    let save = form.b("save_progress", true);
    let native =
        (save && options.supports_native_resume() && runner::ctq_supports_checkpoints(python_opt)).then(|| {
            app.dirs.checkpoints.join(format!("ctq-native-{}-{}", now_stamp("%Y%m%d-%H%M%S"), std::process::id()))
        });
    let stop_file = native.as_ref().map(|d| d.join("stop.request"));
    if let (Some(dir), Some(stop)) = (&native, &stop_file) {
        std::fs::create_dir_all(dir).map_err(|e| format!("Can't create {}: {e}", dir.display()))?;
        args.extend(["--checkpoint-dir".into(), dir.to_string_lossy().into_owned()]);
        args.extend(["--stop-file".into(), stop.to_string_lossy().into_owned()]);
    }

    job.progress(0, 1, "Starting ctq...");
    let started = Instant::now();
    let mark = job.log_len();
    let (exit, mut timer) = stream_ctq(job, &args, python_opt, stop_file.as_deref());
    let output = options.output_path.clone().unwrap_or_default();
    match exit {
        Exit::Ok => {
            let found = options.output_path.clone().or_else(|| saved_to(&job.log_since(mark)));
            let result = found.as_deref().filter(|p| Path::new(p).is_file()).map(PathBuf::from);
            if let Some(dir) = &native {
                let _ = std::fs::remove_dir_all(dir);
            }
            job.line(format!("\n{}", timer.finish()));
            let shown = result.as_ref().map_or_else(|| output.clone(), |p| p.to_string_lossy().into_owned());
            app.record_history(job, &input, &shown, &command, timer.stats(), false, started.elapsed().as_secs_f64());
            job.line("\n✅ Conversion finished.");
            let Some(path) = result else {
                if let Some(f) = found {
                    job.line(format!("Output (reported, not found on disk yet): {f}"));
                }
                return Ok(None);
            };
            job.line(format!("Output: {}", path.display()));
            // the rerouting pattern is not a setting of the model
            let mixed = |v: &Option<String>| v.clone().filter(|_| !options.rerouted_for_resume()).unwrap_or_default();
            let kind = options.quant_format.to_uppercase();
            let quant_label = match options.quant_format.as_str() {
                "w6a8" | "int4" => format!("{kind} ConvRot"),
                _ => format!(
                    "{kind}{} ({}-wise scaling)",
                    if options.convrot { " ConvRot" } else { "" },
                    options.scaling_mode
                ),
            };
            app.write_model_card(
                form,
                job,
                CardInfo {
                    kind: "ctq".into(),
                    output_path: path.to_string_lossy().into_owned(),
                    source: input,
                    command,
                    quant_label,
                    settings: vec![
                        ("Preset".into(), options.preset.clone()),
                        (
                            "ConvRot group size".into(),
                            if options.convrot { options.convrot_group_size.to_string() } else { String::new() },
                        ),
                        ("Mode".into(), if options.simple { "simple" } else { "learned rounding" }.into()),
                        ("Kept at full precision (regex)".into(), options.exclude_layers.clone().unwrap_or_default()),
                        ("Mixed-precision layers (regex)".into(), mixed(&options.custom_layers)),
                        ("Mixed-precision type".into(), mixed(&options.custom_type)),
                        ("Output dtype".into(), options.output_dtype.clone()),
                        ("comfy_quant metadata".into(), if options.comfy_quant { "yes" } else { "no" }.into()),
                    ],
                    ..CardInfo::default()
                },
            );
            app.result(job, &path);
            Ok(Some(path))
        }
        Exit::Cancelled => {
            if save {
                snapshot_ctq(app, job, &input, &args, &command, &python, None, &output);
                job.line(
                    "\n⏹ Stopped. A session snapshot was saved - 'Resume from checkpoint' relaunches this exact \
                     conversion with one click.\n(ctq itself keeps no partial state, so resuming it restarts from the beginning.)",
                );
            } else {
                job.line(
                    "\n⏹ Stopped by user. ctq keeps no partial state, so nothing is resumable - re-run when ready.",
                );
            }
            Ok(None)
        }
        Exit::Stopped => {
            if save {
                snapshot_ctq(app, job, &input, &args, &command, &python, native.as_deref(), &output);
                let manifest: Option<Value> = native
                    .as_ref()
                    .and_then(|d| std::fs::read(d.join("manifest.json")).ok())
                    .and_then(|b| serde_json::from_slice(&b).ok());
                let done = manifest.as_ref().and_then(|m| m["entries"].as_array()).map_or(0, Vec::len);
                let total = manifest.as_ref().and_then(|m| m["total"].as_u64()).unwrap_or(0);
                let at = if total > 0 { format!("tensor {done}/{total}") } else { format!("{done} tensors in") };
                job.line(format!(
                    "\n⏹ Stopped. Per-tensor progress saved ({at}) - 'Resume from checkpoint' continues from the last finished tensor."
                ));
            } else {
                job.line("\n⏹ Stopped by user.");
            }
            Ok(None)
        }
        Exit::Failed(code) => Err(format!("ctq exited with code {code}.")),
    }
}

/// Strip --checkpoint-dir/--stop-file pairs (re-added fresh on resume).
fn without_checkpoint_flags(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut skip = false;
    for a in args {
        if std::mem::take(&mut skip) {
            continue;
        }
        if a == "--checkpoint-dir" || a == "--stop-file" {
            skip = true;
        } else if !a.starts_with("--checkpoint-dir=") && !a.starts_with("--stop-file=") {
            out.push(a.clone());
        }
    }
    out
}

fn resume_ctq(app: &App, job: &Job, form: &Form, cp: &Checkpoint) -> Result<(), String> {
    let text = |k: &str| cp.params.get(k).and_then(Value::as_str).unwrap_or("").trim().to_string();
    let args: Vec<String> = cp
        .params
        .get("args")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    let mut args = without_checkpoint_flags(&args);
    if args.is_empty() {
        return Err("That ctq snapshot has no stored command - can't resume.".into());
    }
    let python = text("python_exe");
    let python = Some(python.as_str()).filter(|p| !p.is_empty());
    let dir = text("checkpoint_dir");
    let native = !dir.is_empty() && runner::ctq_supports_checkpoints(python);
    let stop_file = native.then(|| Path::new(&dir).join("stop.request"));
    if let Some(stop) = &stop_file {
        let _ = std::fs::remove_file(stop); // a stale stop file would end the resume at once
        args.extend([
            "--checkpoint-dir".into(),
            dir.clone(),
            "--stop-file".into(),
            stop.to_string_lossy().into_owned(),
        ]);
    }
    let command = Some(text("command")).filter(|c| !c.is_empty()).unwrap_or_else(|| args.join(" "));
    let how = if native {
        "ctq resumes from its saved per-tensor checkpoint."
    } else {
        "ctq can't continue mid-conversion - this restarts the run with the exact saved settings."
    };
    job.line(format!("Resuming ctq run from a session snapshot.\n  command: {command}\n  ({how})\n"));

    let started = Instant::now();
    let mark = job.log_len();
    let (exit, mut timer) = stream_ctq(job, &args, python, stop_file.as_deref());
    match exit {
        Exit::Ok => {
            let found =
                Some(cp.output_path.clone()).filter(|p| !p.is_empty()).or_else(|| saved_to(&job.log_since(mark)));
            let result = found.filter(|p| Path::new(p).is_file());
            job.line(format!("\n{}", timer.finish()));
            let input = text("input_path");
            let output = result.clone().unwrap_or_else(|| cp.output_path.clone());
            app.record_history(job, &input, &output, &command, timer.stats(), true, started.elapsed().as_secs_f64());
            job.line("\n✅ Conversion finished.");
            if let Some(path) = result {
                job.line(format!("Output: {path}"));
                app.write_model_card(
                    form,
                    job,
                    CardInfo {
                        kind: "ctq".into(),
                        output_path: path.clone(),
                        source: input,
                        command,
                        quant_label: "convert_to_quant".into(),
                        ..CardInfo::default()
                    },
                );
                app.result(job, Path::new(&path));
            }
            let _ = ckpt::delete_checkpoint(&app.dirs.checkpoints, &cp.id());
            if !dir.is_empty() {
                let _ = std::fs::remove_dir_all(&dir);
            }
            Ok(())
        }
        Exit::Stopped | Exit::Cancelled => {
            job.line("\n⏹ Stopped again - the saved progress is kept; resume it whenever.");
            Ok(())
        }
        Exit::Failed(code) => Err(format!("ctq exited with code {code}.")),
    }
}

/// Convert the one model the form describes.
fn convert_one(app: &App, job: &Job, form: &Form) -> Result<Option<PathBuf>, String> {
    let format = form.or("fmt", "int8_convrot");
    match format.as_str() {
        "gguf" => run_gguf(app, job, form, None),
        f if is_native(f) || native_w6a8(form) => run_int4(app, job, form, None),
        f => run_ctq(app, job, form, f),
    }
}

pub fn run(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    convert_one(app, job, form).map(drop)
}

/// Every path in the batch box (plus the primary local input), one after
/// another with the same settings. Stop ends the whole queue.
pub fn batch(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let mut paths = form.lines("batch_paths");
    let primary = form.path("input_local");
    if form.s("source") == "local" && !primary.is_empty() && !paths.contains(&primary) {
        paths.insert(0, primary);
    }
    if paths.is_empty() {
        return Err("Add at least one path to the batch box (or pick a primary local file) first.".into());
    }
    job.line(format!("# Batch queue: {} model(s)\nAuto output naming is forced in batch mode.\n", paths.len()));
    let (mut done, mut failed) = (0, 0);
    for (i, path) in paths.iter().enumerate() {
        if job.stopped() {
            job.line("\n**Batch stopped by user.**");
            return Ok(());
        }
        job.line(format!("\n## [{}/{}] {path}\n", i + 1, paths.len()));
        let mut one = form.clone();
        one.set("source", "local");
        one.set("input_local", path.as_str());
        one.set("auto_output", true);
        match convert_one(app, job, &one) {
            Ok(Some(_)) => done += 1,
            Ok(None) => failed += 1,
            Err(e) => {
                job.line(format!("❌ {e}"));
                failed += 1;
            }
        }
    }
    job.line(format!("\n---\n**Batch finished: {done} ok, {failed} failed, {} total.**", paths.len()));
    Ok(())
}

pub fn resume(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let id = form.s("checkpoint_id");
    if id.is_empty() {
        return Err("Pick a saved checkpoint from the list first.".into());
    }
    let cp =
        ckpt::load_checkpoint(&app.dirs.checkpoints, &id).map_err(|e| format!("Couldn't read that checkpoint: {e}"))?;
    if cp.finished {
        return Err("That checkpoint is already finished - its output file was written. Nothing to resume.".into());
    }
    // native checkpoints hold the form they were started with
    let saved = Form(cp.params.clone());
    match cp.backend.as_str() {
        "int4" => run_int4(app, job, &saved, Some(cp)).map(drop),
        "gguf" => run_gguf(app, job, &saved, Some(cp)).map(drop),
        "ctq" => resume_ctq(app, job, form, &cp),
        other => Err(format!("Unknown checkpoint type {other:?} - can't resume.")),
    }
}

/// (id, one-line summary) of every saved run.
pub fn checkpoint_choices(app: &App) -> Vec<(String, String)> {
    ckpt::list_checkpoints(&app.dirs.checkpoints).iter().map(|c| (c.id(), ckpt::summary(c))).collect()
}

/// (label, path) for every model under downloads/, newest first; a sharded
/// checkpoint is one entry.
pub fn downloaded_models(app: &App) -> Vec<(String, String)> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>, depth: u32) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().filter_map(Result::ok) {
            let path = entry.path();
            if path.is_dir() && depth < 6 {
                walk(&path, out, depth + 1);
            } else if file_name(&path).ends_with(".safetensors") {
                out.push(path);
            }
        }
    }
    let mut files = Vec::new();
    walk(&app.dirs.downloads, &mut files, 0);
    let mut entries = sharded::collapse_listing(&files);
    entries.sort_by_key(|e| std::cmp::Reverse(std::fs::metadata(&e.0).and_then(|m| m.modified()).ok()));
    entries
        .into_iter()
        .map(|(path, bytes, shards, complete)| {
            let shown = path.strip_prefix(&app.dirs.downloads).unwrap_or(&path).display().to_string();
            let extra = match shards {
                0 | 1 => String::new(),
                n if complete => format!(", {n} shards"),
                _ => ", INCOMPLETE - shards missing".into(),
            };
            let size = if bytes >= 1 << 29 {
                format!("{:.2} GB", bytes as f64 / f64::from(1 << 30))
            } else {
                format!("{:.0} MB", bytes as f64 / f64::from(1 << 20))
            };
            (format!("{shown} ({size}{extra})"), path.to_string_lossy().into_owned())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoints_leave_out_tokens() {
        let mut form = Form::default();
        form.set("hf_token", "secret");
        form.set("llm_hf_token", "secret");
        form.set("fmt", "gguf");
        assert_eq!(without_secrets(&form).keys().collect::<Vec<_>>(), ["fmt"]);
    }
}
