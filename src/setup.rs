//! `setup` and `update`: the Python side that `ctq` needs, in `.venv`.
//!
//! PyTorch is picked to match the NVIDIA driver, so nobody has to choose a
//! CUDA wheel by hand. Safe to re-run: what is already installed is skipped.

use crate::env_check::{check_environment, report_markdown};
use crate::llamacpp;
use crate::run_control::RunControl;
use crate::runner::{self, Exit, StreamOptions};
use crate::util::{app_dir, which};
use anyhow::{bail, ensure, Context, Result};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const CTQ: &str = "convert-to-quant @ git+https://github.com/8bit-boom/convert_to_quant@main";

/// (CUDA version the driver must support, wheel tag), newest first.
const CUDA_WHEEL_TAGS: &[((u32, u32), &str)] = &[
    ((13, 0), "cu130"),
    ((12, 8), "cu128"),
    ((12, 6), "cu126"),
    ((12, 4), "cu124"),
    ((12, 1), "cu121"),
    ((11, 8), "cu118"),
];

fn venv_python(dir: &Path) -> PathBuf {
    dir.join(".venv").join(if cfg!(windows) { "Scripts/python.exe" } else { "bin/python" })
}

/// Where the output goes, and what stops the run.
struct Out<'a> {
    log: &'a mut dyn FnMut(&str),
    control: Option<&'a RunControl>,
}

impl Out<'_> {
    fn say(&mut self, text: impl AsRef<str>) {
        (self.log)(&format!("{}\n", text.as_ref()));
    }
    fn stopped(&self) -> bool {
        self.control.is_some_and(RunControl::is_cancelled)
    }
    /// Run a program, streaming its output. False if it failed or was stopped.
    fn run(&mut self, program: &Path, args: &[&str]) -> bool {
        if self.stopped() {
            return false;
        }
        let argv: Vec<String> =
            std::iter::once(program.to_string_lossy().into_owned()).chain(args.iter().map(|a| a.to_string())).collect();
        let options = StreamOptions { control: self.control, ..Default::default() };
        runner::stream(&argv, &options, self.log) == Exit::Ok
    }
    fn pip(&mut self, python: &Path, args: &[&str]) -> bool {
        self.run(python, &[&["-m", "pip", "install"], args].concat())
    }
}

fn output(program: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).stderr(Stdio::null()).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

fn has_module(python: &Path, module: &str) -> bool {
    let code = format!("import importlib.util, sys; sys.exit(importlib.util.find_spec('{module}') is None)");
    output(python, &["-c", &code]).is_some()
}

/// The highest CUDA version the driver supports, from `nvidia-smi`'s header
/// ("CUDA Version:", or "CUDA UMD Version:" on some drivers).
fn parse_cuda_version(text: &str) -> Option<(u32, u32)> {
    let rest = text.split_once("CUDA")?.1.split_once("Version:")?.1.trim_start();
    let version = rest.split(|c: char| !c.is_ascii_digit() && c != '.').next()?;
    let (major, minor) = version.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

fn wheel_tag(driver: (u32, u32)) -> &'static str {
    CUDA_WHEEL_TAGS.iter().find(|(min, _)| driver >= *min).map_or("cu118", |(_, tag)| tag)
}

/// The PyTorch wheel set for this machine: a CUDA tag, or "cpu".
fn torch_build(out: &mut Out) -> &'static str {
    let Some(smi) = which("nvidia-smi") else {
        out.say("No NVIDIA GPU/driver found: using CPU-only PyTorch, which makes ctq slow.");
        return "cpu";
    };
    match output(&smi, &[]).and_then(|t| parse_cuda_version(&t)) {
        Some(v) => {
            let tag = wheel_tag(v);
            out.say(format!("NVIDIA driver supports up to CUDA {}.{} -> PyTorch build '{tag}'.", v.0, v.1));
            tag
        }
        None => {
            out.say("Couldn't read the CUDA version from nvidia-smi: using PyTorch build 'cu128'.");
            "cu128"
        }
    }
}

fn install_torch(out: &mut Out, python: &Path) -> bool {
    let present = has_module(python, "torch");
    let has_cuda =
        present && output(python, &["-c", "import torch, sys; sys.exit(not torch.cuda.is_available())"]).is_some();
    if has_cuda {
        out.say("PyTorch with CUDA is already installed.");
        return true;
    }
    // macOS wheels come from PyPI, not from a CUDA index
    if cfg!(target_os = "macos") {
        return present || out.pip(python, &["torch"]);
    }
    let tag = torch_build(out);
    if present && tag == "cpu" {
        out.say("PyTorch is already installed.");
        return true;
    }
    let index = format!("https://download.pytorch.org/whl/{tag}");
    let mut args = vec!["torch", "--index-url", &index];
    if present {
        out.say("The installed PyTorch can't use your GPU - replacing it.");
        args.push("--force-reinstall");
    }
    out.say("Downloading PyTorch. The CUDA build is several GB, so this takes a while.");
    out.pip(python, &args)
}

fn install_triton(out: &mut Out, python: &Path) -> bool {
    if has_module(python, "triton") || cfg!(target_os = "macos") {
        return true;
    }
    let package = if cfg!(windows) {
        // triton-windows' supported ceiling tracks the installed torch version
        let version = output(python, &["-c", "import torch; print(torch.__version__)"]).unwrap_or_default();
        let mut parts = version.split('.').map(|p| p.trim().parse::<u32>().unwrap_or(0));
        match (parts.next().unwrap_or(0), parts.next().unwrap_or(0)) {
            v if v >= (2, 12) => "triton-windows<3.8",
            v if v >= (2, 10) => "triton-windows<3.7",
            _ => "triton-windows",
        }
    } else {
        "triton"
    };
    out.pip(python, &["-U", package])
}

fn install_ctq(out: &mut Out, python: &Path) -> bool {
    if !out.pip(python, &["safetensors>=0.4.2", "scipy"]) {
        return false;
    }
    // the 8bit-boom build has checkpoints (for resume) and the GPU speed flags;
    // an older build of it has only the first
    if has_module(python, "convert_to_quant.checkpoint") && has_module(python, "convert_to_quant.utils.debounced_gc") {
        out.say("ctq is already installed.");
        return true;
    }
    if which("git").is_some() {
        let present = has_module(python, "convert_to_quant");
        let args: &[&str] = if present { &["--force-reinstall", "--no-deps", CTQ] } else { &[CTQ] };
        if out.pip(python, args) {
            return true;
        }
    } else {
        out.say("Git was not found, so the build with stop/resume support can't be fetched.");
    }
    out.say("Installing convert-to-quant from PyPI instead (a stopped run restarts from scratch).");
    !out.stopped() && out.pip(python, &["convert-to-quant"])
}

/// A Python 3.10+ to build `.venv` from.
fn system_python() -> Option<PathBuf> {
    let check = "import sys; sys.exit(sys.version_info < (3, 10))";
    ["python3", "python"].iter().filter_map(|n| which(n)).find(|p| output(p, &["-c", check]).is_some())
}

/// Create `.venv` if needed and install whatever it is missing for `ctq`:
/// PyTorch, ctq, Triton and comfy-kitchen.
pub fn setup(log: &mut dyn FnMut(&str), control: Option<&RunControl>) -> Result<()> {
    let mut out = Out { log, control };
    let dir = std::path::absolute(app_dir())?;
    let python = venv_python(&dir);
    if !python.is_file() {
        let system = system_python().context(
            "Python 3.10+ was not found on PATH. Install it from https://www.python.org/downloads/ and try again. \
             GGUF and INT4 work without it.",
        )?;
        out.say(format!("Creating a virtual environment in {} ...", dir.join(".venv").display()));
        ensure!(out.run(&system, &["-m", "venv", &dir.join(".venv").to_string_lossy()]), "couldn't create .venv");
    }
    out.pip(&python, &["--upgrade", "pip"]);

    let mut failed = Vec::new();
    ensure!(install_torch(&mut out, &python), "installing PyTorch failed or was stopped - see the log above");
    if !install_ctq(&mut out, &python) {
        failed.push("ctq");
    }
    if !install_triton(&mut out, &python) {
        failed.push("Triton (optional: speeds up INT8)");
    }
    if !has_module(&python, "comfy_kitchen") && !out.pip(&python, &["comfy-kitchen>=0.2.42"]) {
        failed.push("comfy-kitchen (needed only for NVFP4/MXFP8)");
    }
    runner::forget_ctq_features();
    ensure!(!out.stopped(), "stopped - run it again to finish");
    out.say(format!("\n{}", report_markdown(&check_environment()).replace("**", "").replace('`', "")));
    ensure!(failed.is_empty(), "not installed: {}", failed.join(", "));
    out.say("\nSetup complete.");
    Ok(())
}

/// Upgrade only what is already set up: ctq and llama.cpp.
pub fn update() -> Result<()> {
    let dir = std::path::absolute(app_dir())?;
    let python = venv_python(&dir);
    let mut log = |line: &str| print!("{line}");
    let ctq_ok = !python.is_file()
        || !has_module(&python, "convert_to_quant")
        || Out { log: &mut log, control: None }.pip(&python, &["--upgrade", CTQ]);
    let mut ctx = llamacpp::Ctx { log: &mut log, control: None };
    let llama_ok = llamacpp::update(&dir.join("llama.cpp"), &mut ctx).is_ok();
    if !ctq_ok || !llama_ok {
        bail!("some updates failed - see the messages above");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_a_wheel_from_the_driver() {
        let header = "| NVIDIA-SMI 570.1   Driver Version: 570.1   CUDA Version: 12.9  |";
        assert_eq!(parse_cuda_version(header), Some((12, 9)));
        assert_eq!(wheel_tag((12, 9)), "cu128");
        assert_eq!(wheel_tag((11, 0)), "cu118");
        assert_eq!(parse_cuda_version("Driver Version: 596.2   CUDA UMD Version: 13.2 |"), Some((13, 2)));
        assert_eq!(parse_cuda_version("no gpu"), None);
    }
}
