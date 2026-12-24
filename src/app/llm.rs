//! The "LLM → GGUF" tab: llama.cpp setup, conversion, importance matrices,
//! quantization (plain, mixed, target size, per-tensor tuned), the quant sweep
//! and perplexity validation.

use super::{newest_file, App, Form, Job, Sweep};
use crate::gguf::{GgmlType, GgufFile};
use crate::llamacpp::{self as lcpp, BuildPreference, Ctx, StepResult, Target};
use crate::model_card::CardInfo;
use crate::util::{file_name, file_stem};
use crate::{gguf_bench, hf, mixed_quant as mq, smart_quant as sq};
use std::path::{Path, PathBuf};

pub const MATRIX_TYPE_NOTE: &str = "Mixed-precision recipe is the author's own, not an Unsloth Dynamic (UD) quant.";

/// Run one llama.cpp step, streaming into the job log.
fn step(job: &Job, what: &str, f: impl FnOnce(&mut Ctx) -> StepResult) -> Result<(), String> {
    let mut log = |line: &str| job.log(line);
    let mut ctx = Ctx { log: &mut log, control: Some(&job.control) };
    f(&mut ctx).map_err(|code| {
        if job.stopped() {
            "Stopped by user.".to_string()
        } else {
            format!("{what} failed (exit code {code}, see log above).")
        }
    })
}

pub fn status_markdown(app: &App) -> String {
    let dir = &app.dirs.llamacpp;
    let ok = |flag| if flag { "✅" } else { "❌" };
    let venv = lcpp::is_venv_ready(dir);
    let version = venv.then(|| lcpp::venv_transformers_version(dir)).flatten();
    let mut deps =
        format!("**Python deps installed** (transformers/sentencepiece/gguf, in their own venv) — {}", ok(venv));
    if let Some(v) = &version {
        deps += &format!(" `transformers {v}`");
    }
    if venv && lcpp::transformers_too_old(version.as_deref()) {
        deps += &format!(
            "\n\n⚠️ transformers {} is too old for Gemma 3/4 tokenizers - re-run **Install Python deps** to upgrade to {}.",
            version.as_deref().unwrap_or("unknown"),
            lcpp::TRANSFORMERS_MIN_SPEC
        );
    }
    let (quantize, imatrix) = app.llamacpp_ready();
    let built = quantize && imatrix;
    format!(
        "**llama.cpp cloned** — {} `{}`\n\n{deps}\n\n**llama-quantize + llama-imatrix ready** (built from source, or \
         official prebuilt binaries) — {}{}",
        ok(lcpp::is_cloned(dir)),
        dir.display(),
        ok(built),
        if built { "" } else { " _optional - skip this if F16/BF16/Q8_0 is enough for you_" }
    )
}

pub fn setup(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let dir = &app.dirs.llamacpp;
    match form.s("step").as_str() {
        "clone" => step(job, "Clone/update", |ctx| lcpp::clone_or_update(dir, ctx))?,
        "venv" => step(job, "Python setup", |ctx| lcpp::setup_venv(dir, ctx))?,
        _ => step(job, "Build", |ctx| lcpp::build_tools(dir, BuildPreference::Auto, ctx))?,
    }
    job.line("\n✅ Done.");
    Ok(())
}

/// Model folders (with a config.json) downloaded here or in the Hugging Face cache.
pub fn downloaded_models(app: &App) -> Vec<String> {
    let dirs = |p: &Path| -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(p)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect();
        v.sort();
        v
    };
    let mut out = dirs(&app.dirs.llm_models);
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        for repo in dirs(&PathBuf::from(home).join(".cache/huggingface/hub")) {
            if file_name(&repo).starts_with("models--") {
                out.extend(dirs(&repo.join("snapshots")));
            }
        }
    }
    out.retain(|d| d.join("config.json").is_file());
    out.dedup();
    out.into_iter().map(|p| p.to_string_lossy().into_owned()).collect()
}

/// Report download progress in the progress bar.
pub fn download_progress(job: &Job) -> impl FnMut(&str, u64, u64) + '_ {
    move |name: &str, read: u64, total: u64| {
        job.progress(read, total, format!("{name}: {:.0} / {:.0} MB", read as f64 / 1e6, total as f64 / 1e6));
    }
}

pub fn download(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    if form.s("llm_source") == "local" {
        let dir = form.path("llm_local_dir");
        if !Path::new(&dir).is_dir() {
            return Err(format!("That doesn't look like a directory: {dir}"));
        }
        job.line(format!("Using local directory: {dir}"));
        job.fill("llm_model_dir", dir);
        return Ok(());
    }
    let repo = form.s("llm_repo_id");
    if repo.is_empty() {
        return Err("Paste a Hugging Face repo ID first (e.g. google/gemma-3-4b-it).".into());
    }
    job.line(format!("Downloading {repo} from Hugging Face (this can take a while for multi-GB models)..."));
    let token = Some(form.s("llm_hf_token")).filter(|t| !t.is_empty());
    let dest = app.dirs.llm_models.join(repo.replace('/', "__"));
    let path =
        hf::download_repo(&repo, &dest, token.as_deref(), "main", &mut download_progress(job), &|| job.stopped())
            .map_err(|e| format!("Download failed: {e:#}"))?;
    job.line(format!("\n✅ Downloaded to {}", path.display()));
    job.fill("llm_model_dir", path.to_string_lossy().into_owned());
    Ok(())
}

pub fn convert(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let model_dir = form.path("llm_model_dir");
    if model_dir.is_empty() || !Path::new(&model_dir).is_dir() {
        return Err(
            "Pick a model directory first (download one above, or point at an existing local HF model folder).".into(),
        );
    }
    let dir = &app.dirs.llamacpp;
    if !lcpp::is_venv_ready(dir) {
        return Err("llama.cpp's Python environment isn't set up yet - see the Setup section above.".into());
    }
    let version = lcpp::venv_transformers_version(dir);
    if lcpp::transformers_too_old(version.as_deref()) {
        job.line(format!(
            "⚠️ transformers {} is installed; Gemma 3/4 models crash on the tokenizer step with this version. Re-run \
             Setup step 2 (Python deps) to upgrade to {}.\n",
            version.as_deref().unwrap_or("unknown"),
            lcpp::TRANSFORMERS_MIN_SPEC
        ));
    }
    let outtype = form.or("llm_outtype", "auto");
    let output =
        app.output_path(&form.s("llm_convert_output_name"), &format!("{}-{outtype}.gguf", file_name(&model_dir)));
    job.line(format!("Converting {model_dir} to GGUF (outtype={outtype})\n  output: {output}\n"));
    step(job, "Conversion", |ctx| lcpp::convert_to_gguf(dir, &model_dir, &output, &outtype, ctx))?;
    job.line(format!("\n✅ Conversion finished.\nOutput: {output}"));
    app.result(job, Path::new(&output));
    job.fill("llm_imatrix_model", output.as_str());
    job.fill("llm_quantize_input", output);
    Ok(())
}

/// Newest model .gguf in converted/ (importance matrices excluded by name).
fn newest_model(app: &App) -> Option<String> {
    newest_file(&app.dirs.converted, |n| n.ends_with(".gguf") && !n.contains("imatrix"))
        .map(|p| p.to_string_lossy().into_owned())
}

fn newest_imatrix(app: &App) -> Option<String> {
    newest_file(&app.dirs.converted, |n| n.contains(".imatrix")).map(|p| p.to_string_lossy().into_owned())
}

/// The typed model path, else the newest model GGUF in the output folder.
fn model_or_newest(app: &App, job: &Job, typed: &str) -> Result<String, String> {
    let path = if typed.is_empty() {
        let found = newest_model(app);
        if let Some(p) = &found {
            job.line(format!("(auto-detected newest model GGUF: {p})"));
        }
        found.unwrap_or_default()
    } else {
        typed.to_string()
    };
    if path.is_empty() || !Path::new(&path).is_file() {
        return Err("No model GGUF given and none auto-detected in the output folder - convert in step 3 first, or paste any .gguf path.".into());
    }
    Ok(path)
}

/// The typed matrix, else the newest one; empty when there is none.
fn imatrix_or_newest(app: &App, job: &Job, typed: &str) -> String {
    if !typed.is_empty() {
        return typed.to_string();
    }
    let found = newest_imatrix(app).unwrap_or_default();
    if !found.is_empty() {
        job.line(format!("(auto-detected imatrix: {found})"));
    }
    found
}

fn need_quantize(app: &App) -> Result<(), String> {
    if app.llamacpp_ready().0 {
        Ok(())
    } else {
        Err("llama-quantize isn't built yet - see the Setup section above.".into())
    }
}

fn need_imatrix(app: &App) -> Result<(), String> {
    if app.llamacpp_ready().1 {
        Ok(())
    } else {
        Err("llama-imatrix isn't built yet - see the Setup section above.".into())
    }
}

pub fn imatrix(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let model = model_or_newest(app, job, &form.path("llm_imatrix_model"))?;
    need_imatrix(app)?;
    let output = app.output_path(&form.s("llm_imatrix_output_name"), &format!("{}.imatrix.gguf", file_stem(&model)));
    let calibration = if form.s("llm_calib_mode") == "custom" {
        let file = form.path("llm_imatrix_calibration");
        if file.is_empty() {
            return Err("Pick a calibration file, or switch Calibration back to Auto (bundled default).".into());
        }
        file
    } else {
        String::new()
    };
    let shown = if calibration.is_empty() { "bundled default" } else { &calibration };
    job.line(format!("Generating importance matrix for {model}\n  calibration: {shown}\n  output: {output}\n"));
    let probe = form.b("llm_imatrix_probe", false);
    step(job, "Generation", |ctx| {
        lcpp::generate_imatrix(&app.dirs.llamacpp, &model, &output, &calibration, None, probe, ctx)
    })?;
    job.line(format!("\n✅ Importance matrix generated.\nOutput: {output}"));
    app.result(job, Path::new(&output));
    job.fill("llm_quantize_imatrix", output);
    Ok(())
}

fn llm_card(app: &App, job: &Job, form: &Form, output: &str, info: CardInfo) {
    app.write_model_card(
        form,
        job,
        CardInfo {
            kind: "gguf_llm".into(),
            output_path: output.into(),
            pipeline_tag: "text-generation".into(),
            ..info
        },
    );
}

fn name_or_none(path: &str) -> String {
    if path.is_empty() {
        "none".into()
    } else {
        file_name(path)
    }
}

pub fn quantize(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let input = model_or_newest(app, job, &form.path("llm_quantize_input"))?;
    need_quantize(app)?;
    let quant = form.or("llm_quant_type", "Q4_K_M");
    let imatrix = imatrix_or_newest(app, job, &form.path("llm_quantize_imatrix"));
    let types = form.path("llm_quantize_tensor_types");
    let output = app.output_path(&form.s("llm_quantize_output_name"), &format!("{}-{quant}.gguf", file_stem(&input)));
    job.line(format!("Quantizing {input} -> {quant}\n  output: {output}"));
    if !imatrix.is_empty() {
        job.line(format!("  imatrix: {imatrix}"));
    }
    if !types.is_empty() {
        job.line(format!("  tensor-type overrides: {types}"));
    }
    step(job, "Quantization", |ctx| {
        lcpp::quantize(&app.dirs.llamacpp, &input, &output, &quant, &imatrix, &types, &[], ctx)
    })?;
    job.line(format!("\n✅ Quantization finished.\nOutput: {output}"));
    llm_card(
        app,
        job,
        form,
        &output,
        CardInfo {
            source: input,
            quant_label: quant,
            settings: vec![
                ("Importance matrix".into(), name_or_none(&imatrix)),
                ("Per-tensor overrides file".into(), name_or_none(&types)),
            ],
            ..CardInfo::default()
        },
    );
    app.result(job, Path::new(&output));
    Ok(())
}

/// True when the file is F32/F16/BF16, false when quantized, None when unknown.
fn is_full_precision(file: &GgufFile) -> Option<bool> {
    if let Some(ft) = file.get("general.file_type").and_then(|v| v.as_i64()) {
        return Some([0, 1, 32].contains(&ft));
    }
    let big: Vec<_> = file.tensors.iter().filter(|t| t.shape.len() >= 2).collect();
    (!big.is_empty()).then(|| big.iter().all(|t| matches!(t.ttype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)))
}

fn need_full_precision(path: &str) -> Result<(), String> {
    let file = GgufFile::open(path).map_err(|e| format!("Could not read {path} as a GGUF file: {e}"))?;
    if is_full_precision(&file) == Some(false) {
        return Err("The input is already quantized. Use the F16/BF16 (or F32) GGUF from step 3 - re-quantizing a quantized file stacks the errors.".into());
    }
    Ok(())
}

fn file_bytes(path: &str) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len())
}

pub fn target(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let input = model_or_newest(app, job, &form.path("llm_quantize_input"))?;
    let number = form.f("llm_target_value").unwrap_or(0.0);
    if number <= 0.0 {
        return Err("Enter a target above 0.".into());
    }
    let by_size = form.s("llm_target_unit") != "bpw";
    need_quantize(app)?;
    need_full_precision(&input)?;
    let imatrix = imatrix_or_newest(app, job, &form.path("llm_quantize_imatrix"));
    let tag = format!("{number}{}", if by_size { "GiB" } else { "bpw" });
    let output =
        app.output_path(&form.s("llm_quantize_output_name"), &format!("{}-target-{tag}.gguf", file_stem(&input)));
    job.line(format!(
        "Quantizing {input} to a target of {tag} (llama.cpp picks each tensor's type)\n  output: {output}\n"
    ));
    let target = if by_size { Target::SizeGib(number) } else { Target::Bpw(number) };
    let types = form.path("llm_quantize_tensor_types");
    let mark = job.log_len();
    step(job, "Quantization", |ctx| {
        lcpp::quantize_to_target(&app.dirs.llamacpp, &input, &output, &imatrix, target, &types, ctx)
    })?;
    let size = file_bytes(&output);
    job.line(format!("\n✅ Done. Output: {output} ({:.2} GiB)", size as f64 / f64::from(1 << 30)));
    if job.log_since(mark).contains("clamping to minimum") {
        job.line("⚠️ The target was below the smallest possible file, so llama.cpp made the smallest one instead.");
    }
    if size > 0 && size as f64 >= file_bytes(&input) as f64 * 0.98 {
        job.line("⚠️ The target is as large as the input, so nothing was quantized.");
    }
    llm_card(
        app,
        job,
        form,
        &output,
        CardInfo {
            source: input,
            quant_label: format!("llama.cpp target {tag}"),
            settings: vec![("Target".into(), tag), ("Importance matrix".into(), name_or_none(&imatrix))],
            ..CardInfo::default()
        },
    );
    app.result(job, Path::new(&output));
    Ok(())
}

/// Sizes of every mixed recipe for this model, read from the GGUF header only.
pub fn mixed_preview(app: &App, form: &Form) -> String {
    let typed = form.path("llm_quantize_input");
    let path = if typed.is_empty() { newest_model(app).unwrap_or_default() } else { typed };
    if path.is_empty() || !Path::new(&path).is_file() {
        return "Give an Input GGUF first (any size of the model: only its tensor names and shapes are read).".into();
    }
    preview_recipes(Path::new(&path), form.f("llm_mixed_target").unwrap_or(0.0), &form.path("llm_quantize_imatrix"))
        .unwrap_or_else(|e| format!("Could not read {path} as a GGUF file: {e:#}"))
}

fn preview_recipes(path: &Path, target_gb: f64, imatrix: &str) -> anyhow::Result<String> {
    let model = mq::Model::open(path)?;
    let plans = mq::PRESETS.iter().map(|p| model.preset_plan(p)).collect::<anyhow::Result<Vec<_>>>()?;
    let params = plans.first().map_or(0, |p| p.estimate.params);
    let layers = model.n_layer.map_or_else(|| "?".into(), |n| n.to_string());
    let mut out = format!(
        "**{}** - architecture `{}`, {layers} layers, {:.2} B parameters\n\n| Recipe | Estimated size | Bits/weight |\n|---|---|---|\n",
        file_name(path),
        model.arch,
        params as f64 / 1e9
    );
    let bpw = |v: Option<f64>| v.map_or_else(|| "?".into(), |v| v.to_string());
    for p in &plans {
        out += &format!("| {} | {:.2} GB | {} |\n", p.label, p.estimate.gb, bpw(p.estimate.bpw));
    }
    for p in &plans {
        for note in &p.notes {
            out += &format!("- {}: {note}\n", p.label);
        }
    }
    if target_gb > 0.0 {
        let fitted = if imatrix.is_empty() {
            Err(anyhow::anyhow!("Give an importance matrix (GGUF format) - the fit needs its per-tensor statistics."))
        } else {
            mq::read_importance(Path::new(imatrix)).and_then(|i| mq::fit(&model, (target_gb * 1e9) as u64, &i))
        };
        match fitted {
            Ok(f) => {
                out += &format!(
                    "\n**Fit to {target_gb:.2} GB (experimental):** {:.2} GB, {} bits/weight, {} rules{}\n",
                    f.gb,
                    bpw(f.estimate.bpw),
                    f.rules.len(),
                    if f.fits { "" } else { " - NOT reachable: even the lowest types are bigger" }
                );
                for note in &f.notes {
                    out += &format!("- {note}\n");
                }
            }
            Err(e) => out += &format!("\n**Fit to a size:** {e}\n"),
        }
    }
    out += "\n_These are our own recipes, not Unsloth's UD quants (their per-layer recipe is unpublished). Estimates are \
            from the tensor shapes; tensors no rule names follow the base type's own mixture, so those are approximate. \
            Whether a recipe beats a plain size is measured with the validate/perplexity step, not assumed._";
    Ok(out)
}

pub fn mixed(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let input = model_or_newest(app, job, &form.path("llm_quantize_input"))?;
    need_quantize(app)?;
    need_full_precision(&input)?;
    let recipe = form.or("llm_mixed_recipe", mq::PRESETS[0].id);
    let imatrix = imatrix_or_newest(app, job, &form.path("llm_quantize_imatrix"));
    let matrix = Some(Path::new(&imatrix)).filter(|_| !imatrix.is_empty());
    let plan = mq::for_export(&recipe, Path::new(&input), form.f("llm_mixed_target"), matrix)
        .map_err(|e| format!("Could not plan the recipe: {e:#}"))?;
    let output =
        app.output_path(&form.s("llm_quantize_output_name"), &format!("{}-{}.gguf", file_stem(&input), plan.id));
    job.line(format!(
        "Quantizing {input} -> {} ({})\n  output: {output}\n  base type: {}, {} --tensor-type rules\n  estimated size: {:.2} GB",
        plan.label,
        mq::LABEL,
        plan.base,
        plan.rules.len(),
        plan.estimate.gb
    ));
    for note in &plan.notes {
        job.line(format!("  note: {note}"));
    }
    step(job, "Quantization (if llama-quantize rejected --tensor-type, update llama.cpp)", |ctx| {
        lcpp::quantize(&app.dirs.llamacpp, &input, &output, plan.base, &imatrix, "", &plan.flags, ctx)
    })?;
    job.line(format!(
        "\n✅ Done. Output: {output} ({:.2} GB, estimate was {:.2} GB)",
        file_bytes(&output) as f64 / 1e9,
        plan.estimate.gb
    ));
    llm_card(
        app,
        job,
        form,
        &output,
        CardInfo {
            source: input,
            quant_label: format!("{} ({})", plan.label, mq::LABEL),
            command: format!("llama-quantize {} <in> <out> {}", plan.flags.join(" "), plan.base),
            settings: vec![
                ("Base type".into(), plan.base.into()),
                ("Importance matrix".into(), name_or_none(&imatrix)),
                ("--tensor-type rules".into(), plan.rules.len().to_string()),
            ],
            notes: vec![MATRIX_TYPE_NOTE.into()],
            ..CardInfo::default()
        },
    );
    app.result(job, Path::new(&output));
    Ok(())
}

pub fn published_lookup(app: &App, form: &Form) -> String {
    let base = form.s("llm_merge_base");
    if base.is_empty() {
        return "Enter the base model's Hugging Face id (e.g. google/gemma-3-4b-it).".into();
    }
    match hf::lookup_matrix(&base, &app.dirs.imatrix_downloads) {
        Err(e) => format!("❌ {e}"),
        Ok(m) => {
            let size = m.size.map_or_else(|| "size unknown".into(), |s| format!("{:.0} MB", s as f64 / 1e6));
            let cached = if m.cached {
                " - already downloaded."
            } else {
                ". It is downloaded once into the app's imatrix_downloads folder."
            };
            format!(
                "Found `{}` in [{}](https://huggingface.co/{}) ({size}){cached}\n\nIt describes the **unmodified base model**: \
                 good for the base or a light fine-tune, less so for a heavily changed model.",
                m.file, m.repo, m.repo
            )
        }
    }
}

pub fn merge(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let mut files: Vec<String> = form
        .s("llm_merge_paths")
        .split(['\n', ','])
        .map(|l| l.trim().trim_matches('"').to_string())
        .filter(|l| !l.is_empty())
        .collect();
    if form.b("llm_merge_published", false) {
        let base = form.s("llm_merge_base");
        job.line(format!(
            "Looking up Unsloth's published matrix for {} ...",
            if base.is_empty() { "(no model given)" } else { &base }
        ));
        let matrix = hf::lookup_matrix(&base, &app.dirs.imatrix_downloads).map_err(|e| e.to_string())?;
        if !matrix.cached {
            job.line(format!("Downloading {}/{} ...", matrix.repo, matrix.file));
        }
        let path =
            hf::download_matrix(&matrix, &mut download_progress(job), &|| job.stopped()).map_err(|e| e.to_string())?;
        job.line(format!("Published matrix: {}", path.display()));
        files.push(path.to_string_lossy().into_owned());
    }
    if files.len() < 2 {
        return Err("Give at least two matrices (one per line), or one plus the published matrix.".into());
    }
    need_imatrix(app)?;
    let output = app.output_path(&form.s("llm_merge_name"), "imatrix-merged.gguf");
    job.line(format!(
        "Merging {} matrices -> {output}\n  llama.cpp ADDS the statistics: a matrix measured on more text outweighs a \
         smaller one, so a large published matrix can drown a small one of your own.\n",
        files.len()
    ));
    step(job, "Merge", |ctx| lcpp::merge_imatrix(&app.dirs.llamacpp, &files, &output, ctx))?;
    job.line(format!("\n✅ Merged matrix: {output}"));
    app.result(job, Path::new(&output));
    job.fill("llm_quantize_imatrix", output);
    Ok(())
}

/// Sweep a target-size family and remember the winner.
fn sweep(app: &App, job: &Job, input: &str, imatrix: &str, target: &str) -> Result<Sweep, String> {
    need_quantize(app)?;
    let quants = gguf_bench::family_candidates(target);
    job.line(format!(
        "Finding the best {target} quant setting for {input}\n  candidates: {}\n  measuring size, bits-per-weight, time, \
         and reconstruction error vs this file\n",
        quants.join(", ")
    ));
    let dir = &app.dirs.llamacpp;
    let mut imatrix = imatrix.to_string();
    if imatrix.is_empty() && app.llamacpp_ready().1 {
        let candidate = app.output_path("", &format!("{}.bench.imatrix", file_stem(input)));
        if Path::new(&candidate).is_file() {
            job.line(format!("Reusing previously generated imatrix: {candidate}"));
        } else {
            job.line("No imatrix given - generating one first with llama-imatrix (bundled default calibration)...");
            let made = step(job, "imatrix generation", |ctx| {
                lcpp::generate_imatrix(dir, input, &candidate, "", Some(16), false, ctx)
            });
            if let Err(e) = made {
                job.line(format!("{e} Sweeping without imatrix."));
            }
        }
        if Path::new(&candidate).is_file() {
            imatrix = candidate;
        }
    }
    if imatrix.is_empty() {
        job.line("⚠️ No imatrix available - sweeping without it. IQ-quant results will be degraded or fail.");
    }
    if job.stopped() {
        return Err("Stopped by user.".into());
    }
    let quantize_bin = lcpp::quantize_binary(dir).ok_or("llama-quantize isn't built yet.")?;
    let out_dir = std::env::temp_dir().join(format!("quant-sweep-{}-{}", std::process::id(), job.id));
    let request = gguf_bench::Sweep {
        reference: Path::new(input),
        imatrix: Some(Path::new(&imatrix)).filter(|_| !imatrix.is_empty()),
        out_dir: out_dir.clone(),
        quantize_bin: &quantize_bin,
        quants,
        keep_outputs: false,
        error_budget: 500_000_000,
    };
    let result = gguf_bench::run_sweep(&request, &|| job.stopped(), &mut |line| job.line(line));
    let _ = std::fs::remove_dir_all(&out_dir);
    let result = result.map_err(|e| format!("Sweep failed: {e:#}"))?;
    job.line(format!("\n{}", gguf_bench::format_report(&result)));
    let picks = gguf_bench::best_settings(&result.rows).ok_or("No usable results: every candidate failed.")?;
    let by = |name: &str| picks.iter().find(|(n, _)| *n == name).map_or(picks[0].1, |(_, r)| *r);
    let winner = by("best_value");
    job.line(format!(
        "\n🏆 Winner: {} — pre-selected in the Quant type dropdown.\n   (best quality: {}, smallest: {})",
        winner.label(),
        by("best_quality").label(),
        by("smallest").label()
    ));
    let found = Sweep {
        model: input.to_string(),
        imatrix,
        winner: winner.quant.clone(),
        family: gguf_bench::family_for_bpw(winner.bpw),
    };
    job.fill("llm_quant_type", found.winner.as_str());
    if !found.imatrix.is_empty() {
        job.fill("llm_quantize_imatrix", found.imatrix.as_str());
    }
    *app.last_sweep.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(found.clone());
    Ok(found)
}

pub fn find_best(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let input = model_or_newest(app, job, &form.path("llm_quantize_input"))?;
    sweep(app, job, &input, &form.path("llm_quantize_imatrix"), &form.or("llm_target_bpw", "~3 bpw"))?;
    job.line("   Or hit 'Tune winner' in step 6 to per-tensor-tune at this size.");
    Ok(())
}

struct Tune {
    model: String,
    imatrix: String,
    k_ladder: bool,
    /// a FAMILY_FILE_BPW key, or "Custom"
    size: String,
    budget_gb: String,
    output_name: String,
}

/// Score sensitivity, assign types under the budget, quantize with the file.
fn tune(app: &App, job: &Job, form: &Form, t: Tune) -> Result<String, String> {
    let model = model_or_newest(app, job, &t.model)?;
    let imatrix = imatrix_or_newest(app, job, &t.imatrix);
    if imatrix.is_empty() || !Path::new(&imatrix).is_file() {
        return Err(
            "No imatrix given and none auto-detected - generate one in step 4 first (Auto calibration is fine).".into(),
        );
    }
    need_quantize(app)?;
    let mut budget = t.budget_gb.parse::<f64>().unwrap_or(0.0) * 1e9;
    let mut family_note = String::new();
    if !t.size.eq_ignore_ascii_case("custom") {
        match sq::count_params(Path::new(&model)) {
            Ok(params) => {
                budget = sq::family_budget_bytes(&t.size, params) as f64;
                let bpw = sq::FAMILY_FILE_BPW.iter().find(|(n, _)| *n == t.size).map_or(0.0, |(_, v)| *v);
                family_note =
                    format!("  target: {} ({bpw:.2} file bpw x {:.1}B params)\n", t.size, params as f64 / 1e9);
            }
            Err(e) => family_note = format!("  (could not size {:?} from the model: {e}; using the GB box)\n", t.size),
        }
    }
    if budget <= 0.0 {
        return Err(format!("Size budget must be a positive number of GB, got {:?}.", t.budget_gb));
    }
    let mode = if t.k_ladder { "K-ladder" } else { "legacy" };
    job.line(format!("Encoders: {}", crate::gpu::describe()));
    job.log(format!(
        "Smart per-tensor tuning: {model}\n  imatrix: {imatrix}\n{family_note}  mode: {mode}   budget: {:.2} GB\n\n\
         Stage 1 - imatrix-weighted sensitivity ranking...\n",
        budget / 1e9
    ));
    let scores = sq::score_model(Path::new(&model), Path::new(&imatrix), &mut |m| job.line(m))
        .map_err(|e| format!("Scoring failed: {e:#}"))?;
    let scored: Vec<_> = scores.iter().filter(|s| s.skipped.is_empty() && !s.err.is_empty()).collect();
    let moe = scored.iter().filter(|s| s.is_moe()).count();
    job.line(format!(
        "\nscored {} tensors ({moe} MoE expert stacks).\nStage 2 - assignment under budget...",
        scored.len()
    ));
    if job.stopped() {
        return Err("Stopped by user.".into());
    }
    let (assignment, report) = if t.k_ladder {
        sq::assign_k_ladder(&scores, budget as u64)
    } else {
        sq::assign_legacy(&scores, budget as u64)
    }
    .map_err(|e| format!("Assignment failed: {e:#}"))?;
    let base = if t.k_ladder { "Q4_K_M" } else { "Q4_0" };
    for line in &report {
        job.line(format!("  {line}"));
    }

    std::fs::create_dir_all(&app.dirs.converted).map_err(|e| e.to_string())?;
    let stem = file_stem(&model);
    let types = app.output_path("", &format!("{stem}.tensor-types.txt"));
    std::fs::write(&types, sq::emit_tensor_type_file(&assignment)).map_err(|e| e.to_string())?;
    let report_path = app.output_path("", &format!("{stem}.smart-report.md"));
    std::fs::write(&report_path, sq::report_markdown(&scores, &assignment, &report)).map_err(|e| e.to_string())?;
    job.line(format!(
        "\nStage 3 - tensor-type file: {types}\n  tuning report: {report_path}\nquantizing with llama-quantize (base {base})..."
    ));
    let suffix = if t.k_ladder { "smart" } else { "smart-legacy" };
    let output = app.output_path(&t.output_name, &format!("{stem}-{suffix}.gguf"));
    step(job, "Quantization", |ctx| {
        lcpp::quantize(&app.dirs.llamacpp, &model, &output, base, &imatrix, &types, &[], ctx)
    })?;
    job.line(format!("\n✅ Done. Output: {output} ({:.2} GB)", file_bytes(&output) as f64 / 1e9));
    llm_card(app, job, form, &output, CardInfo {
        source: model,
        quant_label: format!("Per-tensor tuned (base {base})"),
        settings: vec![
            ("Mode".into(), mode.into()),
            ("Importance matrix".into(), name_or_none(&imatrix)),
            ("Per-tensor types file".into(), file_name(&types)),
        ],
        notes: vec![
            "Per-tensor types were chosen by this app's own imatrix-weighted sensitivity heuristic, not Unsloth's recipe.".into(),
        ],
        ..CardInfo::default()
    });
    app.result(job, Path::new(&output));
    Ok(output)
}

pub fn smart_tune(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let t = Tune {
        model: form.path("llm_smart_model"),
        imatrix: form.path("llm_smart_imatrix"),
        k_ladder: form.s("llm_smart_mode") != "legacy",
        size: form.or("llm_smart_target", "~4 bpw"),
        budget_gb: form.or("llm_smart_budget", "13.5"),
        output_name: form.s("llm_smart_output"),
    };
    tune(app, job, form, t).map(drop)
}

fn tune_from(app: &App, job: &Job, form: &Form, found: Sweep) -> Result<String, String> {
    let name = Some(form.s("llm_smart_output"))
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| format!("{}-dynamic3-{}.gguf", file_stem(&found.model), found.winner.to_lowercase()));
    let t = Tune {
        model: found.model,
        imatrix: found.imatrix,
        k_ladder: true,
        size: found.family.to_string(),
        budget_gb: String::new(),
        output_name: name,
    };
    tune(app, job, form, t)
}

pub fn tune_winner(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let found = app.last_sweep.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    let found = found.ok_or("Run 'Find best quant (sweep)' first - there is no winner to tune yet.")?;
    tune_from(app, job, form, found).map(drop)
}

/// Perplexity of the tuned file against a plain baseline quant of `reference`.
fn compare_perplexity(
    app: &App,
    job: &Job,
    tuned: &str,
    reference: &str,
    baseline: &str,
    text: &str,
    ngl: u32,
) -> Result<(), String> {
    let dir = &app.dirs.llamacpp;
    let imatrix = newest_imatrix(app).unwrap_or_default();
    let baseline_path = app.output_path("", &format!("{}-{baseline}.gguf", file_stem(reference)));
    job.line(format!(
        "Validation: {tuned}\n  vs baseline {baseline} of {reference}\n  text: {text}   gpu layers: {ngl}\n"
    ));
    if Path::new(&baseline_path).is_file() {
        job.line(format!("Using existing baseline: {baseline_path}"));
    } else {
        let with = if imatrix.is_empty() { "(no imatrix found)".into() } else { format!("(with imatrix: {imatrix})") };
        job.line(format!("Baseline not built yet - quantizing {baseline} {with}"));
        step(job, "Baseline quantization", |ctx| {
            lcpp::quantize(dir, reference, &baseline_path, baseline, &imatrix, "", &[], ctx)
        })?;
    }
    let mut results = Vec::new();
    for (label, path) in [("baseline", baseline_path.as_str()), ("tuned", tuned)] {
        job.line(format!("\nMeasuring perplexity: {label} ({})...", file_name(path)));
        let mark = job.log_len();
        step(job, "Perplexity run", |ctx| lcpp::perplexity(dir, path, text, Some(ngl), ctx))?;
        let value = lcpp::parse_final_ppl(&job.log_since(mark));
        results.push(value.ok_or_else(|| format!("Couldn't parse a final PPL for {label}."))?);
    }
    let (base, mine) = (results[0], results[1]);
    let verdict = if mine < base {
        "better"
    } else if mine > base {
        "worse"
    } else {
        "identical"
    };
    let rule = "=".repeat(56);
    job.line(format!(
        "\n{rule}\nbaseline ({baseline}): PPL {base:.4}\ntuned:                      PPL {mine:.4}\ndelta: {:+.2}% \
         ({verdict} - lower is better)\n{rule}",
        (mine - base) / base * 100.0
    ));
    Ok(())
}

fn validate_inputs(app: &App, form: &Form) -> Result<(String, String, u32), String> {
    let baseline = form.or("llm_val_baseline", "Q4_K_M");
    if !lcpp::QUANT_TYPE_CHOICES.contains(&baseline.as_str()) {
        return Err(format!("Unknown baseline quant type: {baseline:?}."));
    }
    let text = form.path("llm_val_text");
    if text.is_empty() || !Path::new(&text).is_file() {
        return Err(format!(
            "Held-out validation text not found: {text:?} - point at a .txt the calibration didn't use."
        ));
    }
    if lcpp::perplexity_binary(&app.dirs.llamacpp).is_none() {
        return Err("llama-perplexity isn't available - re-download the prebuilt binaries (Setup step 3), the release zip ships it.".into());
    }
    let ngl = form.f("llm_val_ngl").map_or(99, |v| v.max(0.0) as u32);
    Ok((baseline, text, ngl))
}

pub fn validate(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let mut tuned = form.path("llm_val_tuned");
    if tuned.is_empty() {
        tuned = newest_file(&app.dirs.converted, |n| n.ends_with(".gguf") && n.contains("smart"))
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
    }
    if tuned.is_empty() || !Path::new(&tuned).is_file() {
        return Err(
            "No tuned GGUF given and none auto-detected - run step 6 (Tune + quantize) first, or paste a .gguf path."
                .into(),
        );
    }
    let (baseline, text, ngl) = validate_inputs(app, form)?;
    let mut reference = form.path("llm_val_ref");
    if reference.is_empty() {
        reference = newest_model(app).filter(|p| p != &tuned).unwrap_or_default();
    }
    if reference.is_empty() || !Path::new(&reference).is_file() {
        return Err(
            "Reference GGUF not found - needed to build the baseline. Paste the F16/BF16 file step 6 converted from."
                .into(),
        );
    }
    need_quantize(app)?;
    compare_perplexity(app, job, &tuned, &reference, &baseline, &text, ngl)?;
    app.result(job, Path::new(&tuned));
    Ok(())
}

/// Sweep, tune the winner, validate. Stops at the first stage that fails.
pub fn auto(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    job.line("# Auto pipeline\n\nStages: 1. sweep the target-size family → 2. per-tensor-tune the winner → 3. validate vs a plain baseline quant.\n");
    let input = model_or_newest(app, job, &form.path("llm_quantize_input"))?;
    // fail before hours of work when stage 3 can't run
    let (baseline, text, ngl) = validate_inputs(app, form)?;
    job.line("\n## Stage 1/3: find-best sweep\n");
    let found = sweep(app, job, &input, "", &form.or("llm_target_bpw", "~3 bpw"))?;
    job.line("\n## Stage 2/3: per-tensor tuning\n");
    let tuned = tune_from(app, job, form, found)?;
    job.line("\n## Stage 3/3: perplexity validation\n");
    compare_perplexity(app, job, &tuned, &input, &baseline, &text, ngl).map_err(|e| {
        format!("{e}\nPipeline finished with a validation failure - the tuned file from stage 2 is still on disk.")
    })?;
    job.line("\n✅ Auto pipeline complete.");
    Ok(())
}
