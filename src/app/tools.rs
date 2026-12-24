//! Image → GGUF, Inspector, Editor, Tools and History.

use super::llm::download_progress;
use super::{App, Form, Job};
use crate::gguf::edit::{self, Edits};
use crate::gguf::inspect::inspect_markdown;
use crate::{compare_gguf, hf, krea2, ollama, run_history};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const KREA_BASE: &str = "https://huggingface.co/Comfy-Org/Krea-2/resolve/main";
const KREA_FILES: &[(&str, &str)] = &[
    ("turbo", "diffusion_models/krea2_turbo_bf16.safetensors"),
    ("raw", "diffusion_models/krea2_raw_bf16.safetensors"),
    ("text_encoder", "text_encoders/qwen3vl_4b_fp8_scaled.safetensors"),
    ("vae", "vae/qwen_image_vae.safetensors"),
];

pub fn image_download(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let which = form.s("which");
    let (_, file) = KREA_FILES.iter().find(|(k, _)| *k == which).ok_or("Unknown file")?;
    job.line(format!("Downloading {file}...\n(this can take a while for multi-GB files)"));
    let url = format!("{KREA_BASE}/{file}");
    let path = hf::download(&url, &app.dirs.image_models, None, &mut download_progress(job), &|| job.stopped())
        .map_err(|e| format!("Download failed: {e:#}"))?;
    job.line(format!("Done.\n{}", path.display()));
    Ok(())
}

fn image_source(form: &Form) -> Result<PathBuf, String> {
    let src = form.path("img_src_path");
    if src.is_empty() {
        return Err("Give the source safetensors' local path (or download one below).".into());
    }
    if !Path::new(&src).is_file() {
        return Err(format!("File not found: {src}"));
    }
    Ok(PathBuf::from(src))
}

pub fn image_convert(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let src = image_source(form)?;
    let plan_path = form.path("img_plan_path");
    let plan = if plan_path.is_empty() {
        None
    } else {
        Some(crate::kquant_plan::load_plan(Path::new(&plan_path)).map_err(|e| format!("Plan file: {e:#}"))?)
    };
    let quant = form.or("img_quant", "q8_0");
    let dst = PathBuf::from(app.output_path(&form.s("img_dst_name"), "krea2_q8_0.gguf"));
    let request = krea2::Convert { src: &src, dst: &dst, quant: &quant, arch: "krea2", plan: plan.as_ref() };
    job.line(format!("Encoders: {}", crate::gpu::describe()));
    krea2::convert(&request, &|| job.stopped(), &mut |l| job.log(l)).map_err(|e| format!("{e:#}"))?;
    app.result(job, &dst);
    Ok(())
}

pub fn image_analyze(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let src = image_source(form)?;
    let out = PathBuf::from(app.output_path("", &format!("{}.kplan.json", crate::util::file_stem(&src))));
    let like = form.or("img_plan_like", "q4_k_m");
    let request = krea2::Analyze {
        src: &src,
        out: &out,
        budget_gb: form.f("img_plan_gb"),
        budget_like: &like,
        floor: "q2_k",
        ceiling: "q8_0",
        sample_rows: form.i("img_plan_rows", 128).max(8) as usize,
    };
    job.line(format!("Encoders: {}", crate::gpu::describe()));
    krea2::analyze(&request, &|| job.stopped(), &mut |l| job.log(l)).map_err(|e| format!("{e:#}"))?;
    job.fill("img_plan_path", out.to_string_lossy().into_owned());
    app.result(job, &out);
    Ok(())
}

pub fn compare(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let reference = PathBuf::from(form.path("cmp_ref"));
    let candidates: Vec<PathBuf> = form.lines("cmp_cands").into_iter().map(PathBuf::from).collect();
    if reference.as_os_str().is_empty() || candidates.is_empty() {
        return Err("Give a reference GGUF and at least one candidate.".into());
    }
    let imatrix = Some(form.path("cmp_imatrix")).filter(|p| !p.is_empty()).map(PathBuf::from);
    let options = compare_gguf::Options {
        reference: &reference,
        candidates: &candidates,
        imatrix: imatrix.as_deref(),
        sample_rows: form.i("cmp_rows", 48).max(0) as usize,
        top: 8,
        json: None,
    };
    let _ = app;
    job.line(format!("Encoders: {}", crate::gpu::describe()));
    compare_gguf::run(&options, &mut |l| job.log(l)).map_err(|e| format!("{e:#}"))
}

pub fn modelfile(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let gguf = form.path("oll_gguf");
    if gguf.is_empty() {
        return Err("Give a GGUF first.".into());
    }
    let num_ctx = form.i("oll_ctx", 32768).max(1) as u64;
    let out =
        ollama::write_modelfile(Path::new(&gguf), None, &form.s("oll_name"), num_ctx).map_err(|e| format!("{e:#}"))?;
    job.line(format!("wrote {}\n", out.display()));
    job.log(std::fs::read_to_string(&out).unwrap_or_default());
    app.result(job, &out);
    Ok(())
}

pub fn inspect(form: &Form) -> String {
    let path = form.path("inspect_path");
    if path.is_empty() {
        return "Enter a local GGUF file path first.".into();
    }
    inspect_markdown(Path::new(&path)).unwrap_or_else(|e| format!("**Inspection failed:** `{e:#}`"))
}

pub fn editor_load(form: &Form) -> Result<Value, String> {
    let path = form.path("edit_path");
    if path.is_empty() {
        return Err("Enter a local GGUF file path first.".into());
    }
    let loaded = edit::load_for_edit(Path::new(&path)).map_err(|e| format!("Load failed: {e:#}"))?;
    let rows: Vec<Value> = loaded
        .rows
        .iter()
        .map(|r| json!({"key": r.key, "type": r.vtype, "value": r.value, "editable": r.editable}))
        .collect();
    Ok(json!({
        "path": path,
        "summary": format!(
            "**{}** — arch `{}`, {} metadata keys, {} tensors ({:.1} GB of tensor data will be copied verbatim).",
            crate::util::file_name(&path), loaded.architecture, rows.len(), loaded.tensors.len(),
            loaded.total_bytes as f64 / 1e9
        ),
        "rows": rows,
    }))
}

/// `edits` is [{key, value}] for changed rows, `delete` a list of keys.
pub fn editor_save(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let source = form.path("path");
    let loaded = edit::load_for_edit(Path::new(&source)).map_err(|e| format!("Load a GGUF first: {e:#}"))?;
    let delete: HashSet<String> = form
        .0
        .get("delete")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .unwrap_or_default();

    let mut set = Vec::new();
    let mut errors = Vec::new();
    let mut names = Vec::new();
    for change in form.0.get("edits").and_then(Value::as_array).into_iter().flatten() {
        let (Some(key), Some(value)) = (change["key"].as_str(), change["value"].as_str()) else { continue };
        let Some(row) = loaded.rows.iter().find(|r| r.key == key) else {
            job.line(format!("note: ignored unknown row {key:?}"));
            continue;
        };
        if value == row.value || delete.contains(key) {
            continue;
        }
        if !row.editable {
            job.line(format!("note: {key}: read-only (over {} items), edit ignored", edit::ARRAY_EDIT_LIMIT));
            continue;
        }
        match edit::parse_value(&row.vtype, value) {
            Ok(v) => {
                names.push(key.to_string());
                set.push((key.to_string(), v));
            }
            Err(e) => errors.push(format!("{key}: {e}")),
        }
    }
    let new_key = form.s("edit_new_key");
    if !new_key.is_empty() {
        if loaded.rows.iter().any(|r| r.key == new_key) {
            errors.push(format!("{new_key}: key already exists - edit its row instead"));
        } else {
            let raw = form.0.get("edit_new_val").and_then(Value::as_str).unwrap_or("");
            match edit::parse_value(&form.or("edit_new_type", "STRING"), raw) {
                Ok(v) => {
                    names.push(new_key.clone());
                    set.push((new_key, v));
                }
                Err(e) => errors.push(format!("{new_key}: {e}")),
            }
        }
    }
    if !errors.is_empty() {
        return Err(format!("Fix these before saving:\n  - {}", errors.join("\n  - ")));
    }

    let default = format!("{}-edited.gguf", crate::util::file_stem(&source));
    let output = app.output_path(&form.s("edit_out_name"), &default);
    job.line(format!("Saving edited GGUF:\n  source: {source}\n  output: {output}"));
    if !names.is_empty() {
        job.line(format!("  set/added: {}", names.join(", ")));
    }
    if !delete.is_empty() {
        let mut keys: Vec<&str> = delete.iter().map(String::as_str).collect();
        keys.sort_unstable();
        job.line(format!("  deleted:   {}", keys.join(", ")));
    }
    job.line(format!(
        "  copying {} tensors ({:.1} GB) byte-for-byte...",
        loaded.tensors.len(),
        loaded.total_bytes as f64 / 1e9
    ));
    let edits = Edits { set, delete, ..Edits::default() };
    edit::save_edited(Path::new(&source), Path::new(&output), &edits).map_err(|e| format!("Save failed: {e:#}"))?;
    job.line(format!("\n✅ Saved. {output}"));
    app.result(job, Path::new(&output));
    Ok(())
}

pub fn history(app: &App) -> Value {
    json!({
        "headers": run_history::HEADERS,
        "rows": run_history::rows(&run_history::load(&app.dirs.history)),
    })
}
