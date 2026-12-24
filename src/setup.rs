//! `setup` and `update`: the Python side that `ctq` needs, managed by pixi.
//!
//! pixi brings its own Python and keeps the environment in `.pixi` next to the
//! app, so nothing installed on the machine can get mixed in. PyTorch is picked
//! to match the NVIDIA driver. Safe to re-run.

use crate::env_check::{check_environment, report_markdown};
use crate::llamacpp;
use crate::run_control::RunControl;
use crate::runner::{self, Exit, StreamOptions};
use crate::util::{app_dir, pixi_python, which};
use anyhow::{bail, ensure, Context, Result};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const CTQ_GIT: &str = r#"{ git = "https://github.com/8bit-boom/convert_to_quant", branch = "main" }"#;
/// For machines without Git.
const CTQ_ARCHIVE: &str = r#"{ url = "https://github.com/8bit-boom/convert_to_quant/archive/refs/heads/main.tar.gz" }"#;
/// First line of the manifest this file writes; one without it is left alone.
const GENERATED: &str = "# Written by Quant Convert GUI's setup; changes here are overwritten.";

/// (CUDA version the driver must support, wheel tag), newest first.
const CUDA_WHEEL_TAGS: &[((u32, u32), &str)] = &[
    ((13, 0), "cu130"),
    ((12, 8), "cu128"),
    ((12, 6), "cu126"),
    ((12, 4), "cu124"),
    ((12, 1), "cu121"),
    ((11, 8), "cu118"),
];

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

/// Where PyTorch comes from: a CUDA tag, "cpu", or "pypi" (macOS).
/// `QUANT_GUI_TORCH` overrides the choice.
fn torch_build(out: &mut Out) -> String {
    if let Some(chosen) = std::env::var("QUANT_GUI_TORCH").ok().filter(|v| !v.is_empty()) {
        return chosen;
    }
    if cfg!(target_os = "macos") {
        return "pypi".into();
    }
    let Some(smi) = which("nvidia-smi") else {
        out.say("No NVIDIA GPU/driver found: using CPU-only PyTorch, which makes ctq slow.");
        return "cpu".into();
    };
    match output(&smi, &[]).and_then(|t| parse_cuda_version(&t)) {
        Some(v) => {
            let tag = wheel_tag(v);
            out.say(format!("NVIDIA driver supports up to CUDA {}.{} -> PyTorch build '{tag}'.", v.0, v.1));
            tag.into()
        }
        None => {
            out.say("Couldn't read the CUDA version from nvidia-smi: using PyTorch build 'cu128'.");
            "cu128".into()
        }
    }
}

/// The pixi.toml for one platform and PyTorch build.
fn manifest(platform: &str, torch: &str, git: bool) -> String {
    let index = match torch {
        "pypi" => String::new(),
        tag => format!(r#", index = "https://download.pytorch.org/whl/{tag}""#),
    };
    // Linux's CUDA torch brings triton itself; the range follows current torch
    let triton = if platform == "win-64" && torch.starts_with("cu") { "triton-windows = \"<3.8\"\n" } else { "" };
    let ctq = if git { CTQ_GIT } else { CTQ_ARCHIVE };
    // ctq doesn't declare numpy, tqdm, safetensors or scipy, so they are listed
    format!(
        r#"{GENERATED}
[workspace]
name = "quant-convert-gui"
channels = ["conda-forge"]
platforms = ["{platform}"]
conda-pypi-map = false

[dependencies]
python = "3.12.*"

[pypi-dependencies]
torch = {{ version = "*"{index} }}
convert-to-quant = {ctq}
numpy = "*"
tqdm = "*"
safetensors = ">=0.4.2"
scipy = "*"
comfy-kitchen = ">=0.2.42"
{triton}"#
    )
}

fn platform() -> Result<&'static str> {
    Ok(match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => "win-64",
        ("linux", "x86_64") => "linux-64",
        ("linux", "aarch64") => "linux-aarch64",
        ("macos", "aarch64") => "osx-arm64",
        ("macos", "x86_64") => "osx-64",
        (os, arch) => bail!("pixi setup isn't supported on {os} {arch}"),
    })
}

/// pixi from PATH or its usual place, else a private copy next to the app,
/// downloaded from pixi's GitHub releases.
fn find_pixi(out: &mut Out, dir: &Path) -> Result<PathBuf> {
    let name = if cfg!(windows) { "pixi.exe" } else { "pixi" };
    let own = dir.join(".pixi-bin");
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" });
    let installed = home.map(|h| PathBuf::from(h).join(".pixi").join("bin").join(name));
    if let Some(found) =
        which("pixi").or_else(|| [Some(own.join(name)), installed].into_iter().flatten().find(|p| p.is_file()))
    {
        return Ok(found);
    }
    let arch = std::env::consts::ARCH;
    let asset = match std::env::consts::OS {
        "windows" => format!("pixi-{arch}-pc-windows-msvc.zip"),
        "macos" => format!("pixi-{arch}-apple-darwin.tar.gz"),
        _ => format!("pixi-{arch}-unknown-linux-musl.tar.gz"),
    };
    out.say("Downloading pixi ...");
    std::fs::create_dir_all(&own)?;
    let archive = own.join(&asset).to_string_lossy().into_owned();
    let url = format!("https://github.com/prefix-dev/pixi/releases/latest/download/{asset}");
    let curl = which("curl").context("curl was not found. Install pixi from https://pixi.sh and try again.")?;
    ensure!(out.run(&curl, &["-fL", "--no-progress-meter", "-o", &archive, &url]), "downloading pixi failed");
    // Windows' own tar reads zip files; another tar on PATH may not
    let tar = match std::env::var_os("SystemRoot") {
        Some(root) if cfg!(windows) => PathBuf::from(root).join("System32").join("tar.exe"),
        _ => which("tar").context("tar was not found")?,
    };
    let unpacked = out.run(&tar, &["-xf", &archive, "-C", &own.to_string_lossy()]);
    let _ = std::fs::remove_file(&archive);
    ensure!(unpacked && own.join(name).is_file(), "unpacking pixi failed");
    Ok(own.join(name))
}

/// Install everything `ctq` needs into the app's pixi environment.
pub fn setup(log: &mut dyn FnMut(&str), control: Option<&RunControl>) -> Result<()> {
    let mut out = Out { log, control };
    let dir = std::path::absolute(app_dir())?;
    let toml = dir.join("pixi.toml");
    if toml.is_file() {
        ensure!(
            std::fs::read_to_string(&toml)?.starts_with(GENERATED),
            "{} exists and was not written by this app - move it away first",
            toml.display()
        );
    }
    let pixi = find_pixi(&mut out, &dir)?;
    let torch = torch_build(&mut out);
    std::fs::write(&toml, manifest(platform()?, &torch, which("git").is_some()))?;
    let manifest_path = toml.to_string_lossy().into_owned();
    out.say("Installing Python, PyTorch and ctq. The CUDA build is several GB, so this takes a while.");
    let installed = out.run(&pixi, &["install", "--manifest-path", &manifest_path]);
    ensure!(!out.stopped(), "stopped - run it again to finish");
    ensure!(installed, "pixi install failed - see the log above");

    // a lock file from an earlier run can hold an old ctq
    let python = pixi_python(&dir);
    if !has_module(&python, "convert_to_quant.utils.debounced_gc") {
        out.say("The installed ctq is out of date - updating it.");
        out.run(&pixi, &["update", "--manifest-path", &manifest_path, "convert-to-quant"]);
    }
    runner::forget_ctq_features();
    ensure!(!out.stopped(), "stopped - run it again to finish");
    out.say(format!("\n{}", report_markdown(&check_environment()).replace("**", "").replace('`', "")));
    out.say("\nSetup complete.");
    Ok(())
}

/// Upgrade only what is already set up: ctq and llama.cpp.
pub fn update() -> Result<()> {
    let dir = std::path::absolute(app_dir())?;
    let mut log = |line: &str| print!("{line}");
    let toml = dir.join("pixi.toml");
    let ctq_ok = !toml.is_file() || {
        let mut out = Out { log: &mut log, control: None };
        let manifest_path = toml.to_string_lossy().into_owned();
        find_pixi(&mut out, &dir)
            .is_ok_and(|pixi| out.run(&pixi, &["update", "--manifest-path", &manifest_path, "convert-to-quant"]))
    };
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

    #[test]
    fn manifest_follows_platform_and_driver() {
        let windows = manifest("win-64", "cu130", true);
        assert!(windows.contains("whl/cu130") && windows.contains("triton-windows") && windows.contains("git ="));
        let mac = manifest("osx-arm64", "pypi", false);
        assert!(!mac.contains("index =") && !mac.contains("triton") && mac.contains("main.tar.gz"));
    }
}
