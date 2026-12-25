//! HTTP routes. The page is embedded in the binary; long work runs as jobs
//! that the page polls.
//!
//! The server reads and writes files and starts processes on request, so it
//! rejects requests whose Host is not local (when bound to loopback) and
//! cross-origin requests.

use super::{convert, llm, rounding, tools, App, Form, Job};
use crate::backends::gguf_convert;
use crate::util::file_name;
use crate::{env_check, format_quality, gguf, gguf_bench, hf, llamacpp, mixed_quant, presets, sharded, ui_settings};
use axum::extract::{Path as UrlPath, Query, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Map, Value};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

const INDEX: &str = include_str!("../../assets/web/index.html");
const SCRIPT: &str = include_str!("../../assets/web/app.js");
const STYLE: &str = include_str!("../../assets/web/style.css");

const DEFAULT_URL: &str = "https://huggingface.co/silveroxides/Kroma-Quant/blob/main/kroma-v0.3-txtfusion-edition-turbo-int8-convrot-simple.safetensors";

/// (id, label, help) of every output format.
const FORMATS: &[(&str, &str, &str)] = &[
    ("int8_convrot", "INT8 — ConvRot (recommended, matches Kroma-Quant *-int8-convrot* files)",
     "INT8 weights plus a group-wise Hadamard rotation that spreads out outlier values before quantizing, which is what gives ConvRot files their quality edge over plain INT8. Runs on any GPU (or CPU, slowly)."),
    ("int8_plain", "INT8 — mixed precision (row/block/tensor scaling, no rotation)",
     "Straight INT8 quantization with row/block/tensor scaling, no rotation step — any GPU. Pair it with a model preset to keep sensitive layers (norms, embeddings, modulation) in BF16 while the rest goes to INT8: the 'mixed precision INT8' style used by repos like PotatoForge/Kroma-INT8-Quants."),
    ("w6a8", "W6A8 ConvRot — 6-bit weights, INT8 math (needs a recent ComfyUI)",
     "6-bit weights with ConvRot, run through INT8 math: between INT8 and INT4 in size (about 80% of an INT8 file for the layers it covers). Only layers whose width is a multiple of 256 get W6A8; a multiple of 64 falls back to INT8 ConvRot-64 and anything else is left as it was. With Simple rounding this app converts it itself, so it can stop and resume; Learned rounding runs through ctq and saves progress after each finished layer."),
    ("w5a8", "W5A8 — 5-bit weights, INT8 math (ComfyUI 0.47+)",
     "5-bit ConvRot weights with one scale per 16 values, run through INT8 math; converted by this app (not ctq). On random weights the weight error was about 4% (INT8 about 0.7%, INT4 ConvRot 14%). Every eligible layer with a width divisible by 256 gets it; other layers go INT8. Image quality has not been compared."),
    ("w4a8", "W4A8 — 4-bit weights, INT8 math (needs a recent ComfyUI)",
     "4-bit ConvRot weights with one scale per 16 values, run through INT8 math; converted by this app (not ctq). On random weights the weight error was about 7% (INT8 about 0.7%, INT4 ConvRot 14%). Every eligible layer with a width divisible by 256 gets it; other layers go INT8. Image quality has not been compared."),
    ("w3a8", "W3A8 — 3-bit weights, INT8 math (ComfyUI 0.47+)",
     "3-bit ConvRot weights with one scale per 16 values, run through INT8 math; converted by this app (not ctq). On random weights the weight error was about 15% (INT8 about 0.7%, INT4 ConvRot 14%). Every eligible layer with a width divisible by 256 gets it; other layers go INT8. Image quality has not been compared."),
    ("fp8", "FP8 (E4M3) — Ada / Hopper+ GPUs only",
     "8-bit float. Needs an Ada/Hopper/Blackwell NVIDIA GPU (compute capability >= 8.9) — Ampere cards (RTX 30-series) have no FP8 hardware path at all. Use INT8 on those instead."),
    ("nvfp4", "NVFP4 — 4-bit (Blackwell GPUs only)",
     "NVIDIA's 4-bit float block format. Requires a Blackwell GPU and the comfy-kitchen package."),
    ("mxfp8", "MXFP8 — Blackwell GPUs only", "Microscaling FP8. Requires a Blackwell GPU."),
    ("int4_ctq", "INT4 ConvRot (ctq) — every eligible layer, presets apply",
     "4-bit ConvRot written by ctq: every eligible layer goes INT4 (much smaller than INT8 and much less accurate - on random weights about 14% weight error against 0.7% for INT8). Keep sensitive layers out with a model preset, or give some layers INT8 under Advanced → custom layers. Always uses simple rounding. Plain INT4 cannot pause and resume. To choose INT4 layers by regex instead, use the other INT4 entry."),
    ("int4_convrot", "INT4 ConvRot (pick layers) — experimental",
     "Packed-signed-INT4 ConvRot, converted by this app (not ctq). Pick which layers go INT4 with the regex below; the rest fall back to INT8 tensorwise. Your model preset and exclude-layers rules still apply. This is this app's own recipe, not a reproduction of anyone's undisclosed layer list."),
    ("gguf", "GGUF — for ComfyUI-GGUF's loader (Q2_K..Q8_0, not ctq)",
     "A different container format, for ComfyUI's GGUF loader, converted by this app with its own encoders (byte-identical to llama.cpp's on the blocks tested). The architecture is auto-detected from your model's tensor names - unsupported ones are refused. K-quants need rows of 256 values; layers that don't fit use llama.cpp's legacy fallback. For image models the _S/_M/_L suffixes are the same file."),
];

fn init(app: &App) -> Value {
    let formats: Vec<Value> = FORMATS
        .iter()
        .map(|(id, label, help)| json!({"id": id, "label": format!("{label}  [{}]", format_quality::label_hint(id)), "help": help}))
        .collect();
    let presets: Vec<Value> =
        presets::preset_choices().iter().map(|n| json!({"id": n, "label": presets::preset_label(n)})).collect();
    let families: Vec<Value> = presets::FAMILIES
        .iter()
        .map(|f| {
            let preset = f.ctq_preset.filter(|p| presets::preset_choices().iter().any(|c| c == p));
            json!({
                "id": f.key,
                "label": format!("{} ({})", f.label, f.kind),
                "preset": preset.unwrap_or("none"),
                "note": presets::family_note_markdown(f, preset.is_some()),
            })
        })
        .collect();
    let gpus: Vec<Value> = presets::GPU_PROFILES
        .iter()
        .map(|g| json!({"id": g.key, "label": g.label, "note": g.note, "format": g.recommended_format}))
        .collect();
    let recipes: Vec<Value> = mixed_quant::PRESETS
        .iter()
        .map(|p| json!({"id": p.id, "label": format!("{}  -  {}", p.label, p.summary)}))
        .chain([json!({"id": mixed_quant::FIT_ID, "label": format!("{}  -  needs a GGUF-format importance matrix and a target size", mixed_quant::FIT_LABEL)})])
        .collect();
    let families_bpw: Vec<&str> = gguf_bench::FAMILY_CANDIDATES.iter().map(|(n, _)| *n).collect();
    let value_types: Vec<&str> = {
        use gguf::ValueType::*;
        [String, U8, I8, U16, I16, U32, I32, U64, I64, F32, F64, Bool].iter().map(|t| t.name()).collect()
    };
    json!({
        "formats": formats,
        "comparison": format_quality::comparison_markdown(),
        "presets": presets,
        "mixes": presets::MIXES.iter()
            .map(|m| json!({"id": m.id, "label": m.label, "format": m.format, "exclude": m.exclude, "int8": m.int8}))
            .collect::<Vec<_>>(),
        "families": families,
        "gpus": gpus,
        "gguf_types": gguf_convert::QUANT_TYPE_CHOICES,
        "gguf_arches": gguf_convert::supported_arch_names(),
        "outtypes": llamacpp::DIRECT_OUTTYPE_CHOICES,
        "quant_types": llamacpp::QUANT_TYPE_CHOICES,
        "recipes": recipes,
        "bpw_families": families_bpw,
        "value_types": value_types,
        "image_quants": crate::krea2::QUANT_CHOICES,
        "generic_dit_regex": presets::GENERIC_DIT_SENSITIVE_REGEX,
        "krea2_compact_regex": presets::preset_highprec_regex("krea2").unwrap_or_default(),
        "card_enabled": app.card_enabled(),
        "gpu_enabled": crate::gpu::device() != crate::gpu::Device::Cpu,
        "default_url": DEFAULT_URL,
    })
}

/// Detect the model family and preset from a path or URL.
fn resolve(form: &Form) -> Value {
    let local = form.path("path");
    let hint = if local.is_empty() { form.s("url") } else { local.clone() };
    if hint.is_empty() {
        return json!({"markdown": "", "preset": null});
    }
    let name = if local.is_empty() { hint.clone() } else { file_name(&hint) };
    let preset = presets::suggest_preset(&hint);
    let has_pick = form.opt("preset").is_some();
    let choices = presets::preset_choices();
    let (markdown, pick) = if preset.as_deref() == Some("krea2") {
        if has_pick {
            (format!("Detected `{name}` — this model usually does best with the **krea2** preset, but you've already picked a different one."), None)
        } else {
            (format!("Detected `{name}` — auto-selected the **krea2** preset below (its layer list includes `txtfusion`; this is what gives txtfusion-edition models better quality than plain ConvRot). Change it if you don't want that."), preset.clone())
        }
    } else if let Some(family) = presets::detect_family(&hint) {
        let available = family.ctq_preset.is_some_and(|p| choices.iter().any(|c| c == p));
        let mut text = format!("Detected `{name}` — looks like **{}** ({} model).", family.label, family.kind);
        let pick = match &preset {
            Some(p) if !has_pick => {
                text += &format!(" Auto-selected the **{p}** preset.");
                Some(p.clone())
            }
            Some(p) => {
                text += &format!(" Its usual preset is **{p}**, but you've already picked a different one.");
                None
            }
            None => None,
        };
        text += "\n\n";
        text += &presets::family_note_markdown(family, available);
        (text, pick)
    } else {
        (String::new(), None)
    };
    json!({"markdown": markdown, "preset": pick})
}

fn hf_download(app: &App, job: &Job, form: &Form) -> Result<(), String> {
    let url = form.s("input_hf_url");
    if url.is_empty() {
        return Err("Paste a Hugging Face file URL first.".into());
    }
    hf::parse_url(&url).map_err(|e| e.to_string())?;
    let token = Some(form.s("hf_token")).filter(|t| !t.is_empty());
    let path =
        hf::download(&url, &app.dirs.downloads, token.as_deref(), &mut llm::download_progress(job), &|| job.stopped())
            .map_err(|e| format!("Download failed: {e:#}"))?;
    let shown = path.to_string_lossy().into_owned();
    job.fill("input_hf_local", shown.as_str());
    match sharded::describe(&path) {
        Ok(d) if d.is_empty() => job.line(format!("Downloaded to {shown}")),
        Ok(d) => job.line(format!("Downloaded to {shown} ({d})")),
        Err(e) => job.line(format!("Downloaded to {shown} - but {e}")),
    }
    Ok(())
}

fn gpu_test(_: &App, job: &Job, _: &Form) -> Result<(), String> {
    crate::gpu::check(crate::gpu::VALUES, &mut |line| job.log(line)).map(drop)
}

fn install_missing(_: &App, job: &Job, _: &Form) -> Result<(), String> {
    crate::setup::setup(&mut |text| job.log(text), Some(&job.control)).map_err(|e| format!("{e:#}"))
}

fn install_compiler(_: &App, job: &Job, _: &Form) -> Result<(), String> {
    crate::msvc::install(&mut |text| job.log(text), Some(&job.control))
}

type Work = fn(&App, &Job, &Form) -> Result<(), String>;

/// action -> (lane, handler)
fn action(name: &str) -> Option<(&'static str, Work)> {
    Some(match name {
        "convert" => ("convert", convert::run),
        "batch" => ("convert", convert::batch),
        "resume" => ("convert", convert::resume),
        "hf-download" => ("download", hf_download),
        "llm-setup" => ("setup", llm::setup),
        "llm-download" => ("llm", llm::download),
        "llm-convert" => ("llm", llm::convert),
        "imatrix" => ("llm", llm::imatrix),
        "quantize" => ("llm", llm::quantize),
        "target" => ("llm", llm::target),
        "mixed" => ("llm", llm::mixed),
        "merge" => ("llm", llm::merge),
        "find-best" => ("llm", llm::find_best),
        "smart-tune" => ("llm", llm::smart_tune),
        "tune-winner" => ("llm", llm::tune_winner),
        "auto" => ("llm", llm::auto),
        "validate" => ("llm", llm::validate),
        "image-download" => ("imgdl", tools::image_download),
        "image-convert" => ("image", tools::image_convert),
        "image-analyze" => ("image", tools::image_analyze),
        "compare" => ("compare", tools::compare),
        "modelfile" => ("modelfile", tools::modelfile),
        "editor-save" => ("editor", tools::editor_save),
        "compare-rounding" => ("rounding", rounding::run),
        "gpu-test" => ("gpu", gpu_test),
        "install-missing" => ("install", install_missing),
        "install-compiler" => ("install", install_compiler),
        _ => return None,
    })
}

/// Quick requests answered directly.
fn call(app: &App, name: &str, form: &Form) -> Result<Value, String> {
    Ok(match name {
        "init" => init(app),
        "env" => {
            let env = env_check::check_environment();
            let ours =
                format!("\n\nThis app's own converters (INT4, W3A8-W5A8, GGUF) run on: **{}**", crate::gpu::describe());
            json!({"markdown": env_check::report_markdown(&env) + &ours, "gpu": env.gpu_family()})
        }
        "lists" => json!({
            "local_models": convert::downloaded_models(app),
            "checkpoints": convert::checkpoint_choices(app),
            "llm_models": llm::downloaded_models(app),
        }),
        "preview" => json!({"command": convert::preview(app, form)}),
        "estimate" => json!({"markdown": convert::estimate(app, form)}),
        "resolve" => resolve(form),
        "perf-flags" => {
            let python = form.opt("python_exe");
            json!({"supported": crate::runner::ctq_supports_perf_flags(python.as_deref())})
        }
        "delete-checkpoint" => {
            let id = form.s("checkpoint_id");
            if !id.is_empty() {
                crate::checkpoints::delete_checkpoint(&app.dirs.checkpoints, &id).map_err(|e| e.to_string())?;
            }
            json!({})
        }
        "card-enabled" => {
            ui_settings::set_setting(&app.dirs.app, "write_model_card", form.b("card_enable", true).into())
                .map_err(|e| e.to_string())?;
            json!({})
        }
        "gpu-enabled" => {
            let on = form.b("gpu_enable", true);
            ui_settings::set_setting(&app.dirs.app, "use_gpu", on.into()).map_err(|e| e.to_string())?;
            crate::gpu::set_device(if on { crate::gpu::Device::Auto } else { crate::gpu::Device::Cpu });
            json!({})
        }
        "llm-status" => json!({"markdown": llm::status_markdown(app)}),
        "mixed-preview" => json!({"markdown": llm::mixed_preview(app, form)}),
        "published-lookup" => json!({"markdown": llm::published_lookup(app, form)}),
        "inspect" => json!({"markdown": tools::inspect(form)}),
        "editor-load" => tools::editor_load(form)?,
        "history" => tools::history(app),
        "running" => json!(app.running()),
        _ => return Err(format!("unknown request {name:?}")),
    })
}

fn failure(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(json!({"error": message.into()}))).into_response()
}

async fn run_action(
    State(app): State<Arc<App>>,
    UrlPath(name): UrlPath<String>,
    Json(body): Json<Map<String, Value>>,
) -> Response {
    let Some((lane, work)) = action(&name) else {
        return failure(StatusCode::NOT_FOUND, "unknown action");
    };
    let form = Form(body);
    match app.spawn(lane, move |app, job| work(app, job, &form)) {
        Ok(id) => Json(json!({"id": id})).into_response(),
        Err(e) => failure(StatusCode::CONFLICT, e),
    }
}

async fn run_call(
    State(app): State<Arc<App>>,
    UrlPath(name): UrlPath<String>,
    Json(body): Json<Map<String, Value>>,
) -> Response {
    let result = tokio::task::spawn_blocking(move || call(&app, &name, &Form(body))).await;
    match result {
        Ok(Ok(value)) => Json(value).into_response(),
        Ok(Err(e)) => failure(StatusCode::BAD_REQUEST, e),
        Err(_) => failure(StatusCode::INTERNAL_SERVER_ERROR, "internal error (see the terminal)"),
    }
}

#[derive(serde::Deserialize)]
struct From {
    #[serde(default)]
    from: usize,
}

async fn job_status(State(app): State<Arc<App>>, UrlPath(id): UrlPath<u64>, Query(q): Query<From>) -> Response {
    match app.job(id) {
        Some(job) => Json(job.snapshot(q.from)).into_response(),
        None => failure(StatusCode::NOT_FOUND, "no such job"),
    }
}

async fn job_control(
    State(app): State<Arc<App>>,
    UrlPath((id, what)): UrlPath<(u64, String)>,
    Json(_): Json<Value>,
) -> Response {
    let Some(job) = app.job(id).filter(|j| !j.is_done()) else {
        return Json(json!({"message": "Nothing is running."})).into_response();
    };
    let message = match what.as_str() {
        "pause" => {
            if job.control.toggle_pause() {
                "⏸ Paused (the current tensor finishes first). Click Pause / Resume to continue."
            } else {
                "▶ Running."
            }
        }
        "stop" => {
            job.control.cancel();
            "⏹ Stopping after the current tensor - progress is being saved..."
        }
        _ => return failure(StatusCode::NOT_FOUND, "unknown control"),
    };
    Json(json!({"message": message})).into_response()
}

#[derive(serde::Deserialize)]
struct FileQuery {
    path: PathBuf,
}

/// Download a file that a job produced.
async fn download_file(State(app): State<Arc<App>>, Query(q): Query<FileQuery>) -> Response {
    if !app.may_download(&q.path) {
        return failure(StatusCode::FORBIDDEN, "not a result of this session");
    }
    let Ok(file) = tokio::fs::File::open(&q.path).await else {
        return failure(StatusCode::NOT_FOUND, "file is gone");
    };
    let length = file.metadata().await.map(|m| m.len()).ok();
    let name: String =
        file_name(&q.path).chars().map(|c| if c.is_ascii_graphic() && !"\"\\".contains(c) { c } else { '_' }).collect();
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, header::HeaderValue::from_static("application/octet-stream"));
    if let Ok(v) = format!("attachment; filename=\"{name}\"").parse() {
        headers.insert(header::CONTENT_DISPOSITION, v);
    }
    if let Some(n) = length {
        headers.insert(header::CONTENT_LENGTH, n.into());
    }
    // stream in chunks: results can be tens of GB
    let (tx, rx) = tokio::sync::mpsc::channel::<std::io::Result<Vec<u8>>>(4);
    tokio::task::spawn_blocking(move || {
        use std::io::Read;
        let mut file = file.try_into_std().expect("no pending operations");
        loop {
            let mut chunk = vec![0; 1 << 20];
            let item = file.read(&mut chunk).map(|n| {
                chunk.truncate(n);
                chunk
            });
            let last = item.as_ref().map_or(true, Vec::is_empty);
            if (item.as_ref().map_or(true, |c| !c.is_empty()) && tx.blocking_send(item).is_err()) || last {
                break;
            }
        }
    });
    let body = axum::body::Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));
    (headers, body).into_response()
}

fn host_name(host: &str) -> &str {
    match host.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(""),
        None => host.rsplit_once(':').map_or(host, |(h, _)| h),
    }
}

/// Reject DNS-rebinding and cross-origin requests.
fn allowed(headers: &HeaderMap, loopback_only: bool) -> bool {
    let text = |name| headers.get(name).and_then(|v: &header::HeaderValue| v.to_str().ok());
    let Some(host) = text(header::HOST) else { return false };
    if loopback_only && !["127.0.0.1", "localhost", "::1"].contains(&host_name(host)) {
        return false;
    }
    match text(header::ORIGIN) {
        Some(origin) => origin.split_once("://").is_some_and(|(_, o)| o == host),
        None => true,
    }
}

async fn guard(State(loopback_only): State<bool>, request: Request, next: Next) -> Response {
    if !allowed(request.headers(), loopback_only) {
        return failure(StatusCode::FORBIDDEN, "request refused: unexpected Host or Origin");
    }
    next.run(request).await
}

fn asset(mime: &'static str, body: &'static str) -> Response {
    ([(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "no-cache")], body).into_response()
}

pub fn router(app: Arc<App>, loopback_only: bool) -> Router {
    Router::new()
        .route("/", get(|| async { Html(INDEX) }))
        .route("/app.js", get(|| async { asset("text/javascript; charset=utf-8", SCRIPT) }))
        .route("/style.css", get(|| async { asset("text/css; charset=utf-8", STYLE) }))
        .route("/api/run/{action}", post(run_action))
        .route("/api/call/{name}", post(run_call))
        .route("/api/job/{id}", get(job_status))
        .route("/api/job/{id}/{what}", post(job_control))
        .route("/api/file", get(download_file))
        .with_state(app)
        .layer(axum::middleware::from_fn_with_state(loopback_only, guard))
}

/// Show `url` in the default browser. Failing is fine: the address is printed.
fn open_browser(url: &str) {
    let program = if cfg!(windows) {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    let child = std::process::Command::new(program)
        .arg(url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
    if let Ok(mut child) = child {
        std::thread::spawn(move || child.wait());
    }
}

pub fn serve(app: Arc<App>, address: SocketAddr, open_page: bool) -> anyhow::Result<()> {
    for dir in [&app.dirs.downloads, &app.dirs.converted, &app.dirs.checkpoints] {
        std::fs::create_dir_all(dir)?;
    }
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind(address)
            .await
            .map_err(|e| anyhow::anyhow!("can't listen on {address}: {e}"))?;
        println!("Quant Convert GUI: http://{}", listener.local_addr()?);
        println!("Files are kept in {}. Press Ctrl+C to stop.", app.dirs.app.display());
        let loopback = address.ip().is_loopback();
        if !loopback {
            println!(
                "Warning: listening on a non-local address. Anyone who can reach it can read and write files here."
            );
        }
        // the listener is already bound, so the page's request waits for us
        if open_page && (loopback || address.ip().is_unspecified()) {
            let mut local = listener.local_addr()?;
            if local.ip().is_unspecified() {
                local.set_ip(if local.is_ipv4() {
                    std::net::Ipv4Addr::LOCALHOST.into()
                } else {
                    std::net::Ipv6Addr::LOCALHOST.into()
                });
            }
            open_browser(&format!("http://{local}"));
        }
        axum::serve(listener, router(app, loopback)).await?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(host: &str, origin: Option<&str>) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(header::HOST, host.parse().unwrap());
        if let Some(o) = origin {
            h.insert(header::ORIGIN, o.parse().unwrap());
        }
        h
    }

    #[test]
    fn only_local_same_origin_requests() {
        assert!(allowed(&headers("127.0.0.1:7860", None), true));
        assert!(allowed(&headers("[::1]:7860", Some("http://[::1]:7860")), true));
        assert!(allowed(&headers("localhost:7860", Some("http://localhost:7860")), true));
        assert!(!allowed(&headers("evil.example:7860", None), true));
        assert!(!allowed(&headers("127.0.0.1:7860", Some("http://evil.example")), true));
        assert!(!allowed(&headers("127.0.0.1:7860", Some("null")), true));
        assert!(allowed(&headers("box.lan:7860", None), false));
    }

    #[test]
    fn resolves_presets_from_names() {
        let form = |path: &str| {
            let mut f = Form::default();
            f.set("path", path);
            f
        };
        assert_eq!(resolve(&form("/m/kroma-turbo.safetensors"))["preset"], "krea2");
        assert_eq!(resolve(&form("/m/unknown.safetensors"))["preset"], Value::Null);
    }
}
