//! `setup` and `update`: the Python side that `ctq` needs, in `.venv`.
//!
//! PyTorch is picked to match the NVIDIA driver, so nobody has to choose a
//! CUDA wheel by hand. Safe to re-run: what is already installed is skipped.

use crate::env_check::{check_environment, report_markdown};
use crate::llamacpp;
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

fn run(program: &Path, args: &[&str]) -> bool {
    println!("$ {} {}", program.display(), args.join(" "));
    Command::new(program).args(args).status().is_ok_and(|s| s.success())
}

fn pip(python: &Path, args: &[&str]) -> bool {
    run(python, &[&["-m", "pip", "install"], args].concat())
}

fn output(program: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).stderr(Stdio::null()).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

fn has_module(python: &Path, module: &str) -> bool {
    let code = format!("import importlib.util, sys; sys.exit(importlib.util.find_spec('{module}') is None)");
    output(python, &["-c", &code]).is_some()
}

/// The highest CUDA version the driver supports, from `nvidia-smi`'s header.
fn parse_cuda_version(text: &str) -> Option<(u32, u32)> {
    let rest = text.split_once("CUDA Version:")?.1.trim_start();
    let version = rest.split(|c: char| !c.is_ascii_digit() && c != '.').next()?;
    let (major, minor) = version.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

fn wheel_tag(driver: (u32, u32)) -> &'static str {
    CUDA_WHEEL_TAGS.iter().find(|(min, _)| driver >= *min).map_or("cu118", |(_, tag)| tag)
}

fn install_torch(python: &Path) {
    if has_module(python, "torch") {
        println!("PyTorch already installed - skipping (delete .venv to force a reinstall).");
        return;
    }
    let driver = which("nvidia-smi").and_then(|p| output(&p, &[])).and_then(|t| parse_cuda_version(&t));
    let tag = match driver {
        Some(v) => {
            let tag = wheel_tag(v);
            println!("NVIDIA driver supports up to CUDA {}.{} -> PyTorch build '{tag}'.", v.0, v.1);
            tag
        }
        None => {
            println!("No NVIDIA GPU/driver detected - installing CPU-only PyTorch.");
            println!("ctq conversion will work but be slow. Install NVIDIA drivers and re-run for GPU support.");
            "cpu"
        }
    };
    // macOS wheels come from PyPI, not from a CUDA index
    let index = format!("https://download.pytorch.org/whl/{tag}");
    let args: &[&str] = if cfg!(target_os = "macos") { &["torch"] } else { &["torch", "--index-url", &index] };
    if !pip(python, args) {
        println!("!! PyTorch install failed - see https://pytorch.org/get-started/locally/");
    }
}

fn install_triton(python: &Path) {
    if has_module(python, "triton") || cfg!(target_os = "macos") {
        return;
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
    println!("Installing Triton (optional, speeds up INT8 kernels): {package}");
    if !pip(python, &["-U", package]) {
        println!("!! Triton install failed - it is optional, continuing without it.");
    }
}

/// Create `.venv` with PyTorch and ctq.
pub fn setup() -> Result<()> {
    let dir = std::path::absolute(app_dir())?;
    let python = venv_python(&dir);
    if !python.is_file() {
        let system = which("python3").or_else(|| which("python")).context(
            "Python 3.10+ was not found on PATH. It is only needed for the FP8/INT8/NVFP4 formats (ctq); \
             GGUF and INT4 work without it.",
        )?;
        println!("Creating a virtual environment in .venv ...");
        ensure!(run(&system, &["-m", "venv", &dir.join(".venv").to_string_lossy()]), "couldn't create .venv");
    }
    pip(&python, &["--upgrade", "pip"]);
    install_torch(&python);
    install_triton(&python);
    ensure!(pip(&python, &[CTQ, "safetensors>=0.4.2", "scipy"]), "installing ctq failed - see the error above");
    // a ctq from PyPI has no checkpoints, so resume would restart from scratch
    if !has_module(&python, "convert_to_quant.checkpoint") {
        println!("The installed ctq has no checkpoint support - installing the 8bit-boom build...");
        pip(&python, &["--force-reinstall", "--no-deps", CTQ]);
    }
    println!("\n{}", report_markdown(&check_environment()).replace("**", "").replace('`', ""));
    println!("Setup complete.");
    Ok(())
}

/// Upgrade only what is already set up: ctq and llama.cpp.
pub fn update() -> Result<()> {
    let dir = std::path::absolute(app_dir())?;
    let python = venv_python(&dir);
    let ctq_ok = !python.is_file() || !has_module(&python, "convert_to_quant") || pip(&python, &["--upgrade", CTQ]);
    let mut log = |line: &str| print!("{line}");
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
        assert_eq!(parse_cuda_version("no gpu"), None);
    }
}
