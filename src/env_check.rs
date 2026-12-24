//! Can this machine run conversions? The GGUF and INT4 exporters are native;
//! only ctq and llama.cpp's converter need Python.

use crate::util::{capture, default_python, which};
use serde_json::Value;
use std::process::Command;
use std::time::Duration;

#[derive(Debug, Clone, Default)]
pub struct EnvReport {
    pub python: String,
    pub python_version: Option<String>,
    pub ctq_executable: Option<String>,
    pub ctq_importable: bool,
    pub ctq_version: Option<String>,
    pub torch_version: Option<String>,
    pub cuda_available: bool,
    pub gpu_name: Option<String>,
    pub gpu_vram_gb: Option<f64>,
    pub cuda_capability: Option<(u32, u32)>,
    pub triton_installed: bool,
    pub comfy_kitchen_installed: bool,
}

const PROBE: &str = r#"
import json, platform, importlib.util as u
has = lambda m: u.find_spec(m) is not None
r = {"python_version": platform.python_version(), "ctq": has("convert_to_quant"), "triton": has("triton"), "kitchen": has("comfy_kitchen")}
try:
    from importlib import metadata
    r["ctq_version"] = metadata.version("convert-to-quant")
except Exception:
    pass
if has("torch"):
    try:
        import torch
        r["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            r.update(cuda=True, gpu=torch.cuda.get_device_name(0), vram=round(p.total_memory / 1024**3, 1), sm=[p.major, p.minor])
    except Exception:
        pass
print(json.dumps(r))
"#;

pub fn check_environment() -> EnvReport {
    let python = default_python();
    let mut report = EnvReport {
        python: python.clone(),
        ctq_executable: which("ctq").map(|p| p.to_string_lossy().into_owned()),
        ..Default::default()
    };
    let data: Value = capture(Command::new(&python).args(["-c", PROBE]), Duration::from_secs(120))
        .ok()
        .filter(|o| o.success)
        .and_then(|o| serde_json::from_str(o.stdout.lines().last()?).ok())
        .unwrap_or(Value::Null);
    let text = |k: &str| data.get(k).and_then(Value::as_str).map(str::to_string);
    let flag = |k: &str| data.get(k).and_then(Value::as_bool).unwrap_or(false);
    report.python_version = text("python_version");
    report.ctq_importable = flag("ctq");
    report.ctq_version = text("ctq_version");
    report.torch_version = text("torch_version");
    report.cuda_available = flag("cuda");
    report.gpu_name = text("gpu");
    report.gpu_vram_gb = data.get("vram").and_then(Value::as_f64);
    report.cuda_capability = data
        .get("sm")
        .and_then(Value::as_array)
        .and_then(|a| Some((a.first()?.as_u64()? as u32, a.get(1)?.as_u64()? as u32)));
    report.triton_installed = flag("triton");
    report.comfy_kitchen_installed = flag("kitchen");
    report
}

impl EnvReport {
    pub fn is_blackwell(&self) -> bool {
        self.cuda_capability.is_some_and(|c| c.0 >= 10)
    }

    pub fn is_ada_or_newer(&self) -> bool {
        self.cuda_capability.is_some_and(|c| c >= (8, 9))
    }

    pub fn gpu_family(&self) -> &'static str {
        match self.cuda_capability {
            None => "unknown",
            Some((major, _)) if major >= 10 => "blackwell",
            Some((9, 0)) => "hopper",
            Some(c) if c >= (8, 9) => "ada",
            Some((8, _)) => "ampere",
            Some(_) => "pre-ampere",
        }
    }

    pub fn ready_for(&self, format: &str) -> (bool, String) {
        let no = |m: String| (false, m);
        if matches!(format, "gguf" | "int4_convrot" | "w3a8" | "w4a8" | "w5a8") {
            return (true, "Ready.".into()); // built in
        }
        if self.ctq_executable.is_none() && !self.ctq_importable {
            return no(
                "convert_to_quant (ctq) isn't installed. Click Install everything missing on the Environment tab."
                    .into(),
            );
        }
        if self.torch_version.is_none() {
            return no("PyTorch isn't installed. ctq needs it even for CPU-only conversions.".into());
        }
        if matches!(format, "nvfp4" | "mxfp8") && !self.is_blackwell() {
            return no(format!("{} needs an NVIDIA Blackwell GPU (compute capability >= 10.0). Conversion will likely fail or produce a file your hardware can't run.", format.to_uppercase()));
        }
        if format == "fp8" && self.cuda_available && !self.is_ada_or_newer() {
            let (a, b) = self.cuda_capability.unwrap_or_default();
            return no(format!("FP8 tensor cores need an Ada/Hopper/Blackwell GPU (compute capability >= 8.9). Your GPU reports SM {a}.{b} (Ampere or older) — it has no FP8 hardware path. Use INT8 instead (Ampere has full native INT8 tensor-core support)."));
        }
        (true, "Ready.".into())
    }
}

pub fn report_markdown(r: &EnvReport) -> String {
    let ok = |f: bool| if f { "✅" } else { "❌" };
    // the app prefers a ctq its Python can import over one on PATH
    let ctq = match (&r.ctq_executable, r.ctq_importable) {
        (_, true) => "installed for the Python above".into(),
        (Some(p), false) => format!("`{p}` (from PATH, not from the Python above)"),
        (None, false) => "not found".into(),
    };
    let version = r.ctq_version.as_ref().map(|v| format!(" (v{v})")).unwrap_or_default();
    let gpu = match (&r.gpu_name, r.cuda_capability) {
        (Some(n), Some((a, b))) if r.cuda_available => {
            format!("{n} · {} GB · SM {a}.{b}", r.gpu_vram_gb.unwrap_or(0.0))
        }
        _ => "none detected (CPU-only conversion will be very slow, or use --device cpu)".into(),
    };
    let family = r.gpu_family();
    let python = match &r.python_version {
        Some(v) => format!("{v} `{}`", r.python),
        None => format!("`{}` did not run", r.python),
    };
    [
        format!("**Python** (for ctq and llama.cpp's converter) — {} {python}", ok(r.python_version.is_some())),
        format!("**ctq (convert_to_quant)** — {} {ctq}{version}", ok(r.ctq_executable.is_some() || r.ctq_importable)),
        format!(
            "**PyTorch** — {} {}",
            ok(r.torch_version.is_some()),
            r.torch_version.as_deref().unwrap_or("not installed")
        ),
        format!("**CUDA GPU** — {} {gpu}", ok(r.cuda_available)),
        format!(
            "**GPU family** — {family}{}",
            if family == "ampere" { " (no FP8/NVFP4/MXFP8 hardware — use INT8)" } else { "" }
        ),
        format!("**Ada/Hopper/Blackwell (for FP8)** — {}", ok(r.is_ada_or_newer())),
        format!("**Blackwell (for NVFP4/MXFP8)** — {}", ok(r.is_blackwell())),
        format!("**Triton** (for ctq's INT8 kernels) — {}", ok(r.triton_installed)),
        format!("**comfy-kitchen** (for ctq's NVFP4/MXFP8) — {}", ok(r.comfy_kitchen_installed)),
        "**GGUF export, INT4 ConvRot (pick layers), W3A8/W4A8/W5A8** — ✅ built in".to_string(),
    ]
    .join("\n\n")
}
