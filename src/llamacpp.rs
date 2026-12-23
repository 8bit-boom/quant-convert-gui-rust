//! LLM → GGUF, orchestrated around a real llama.cpp checkout: its own
//! `convert_hf_to_gguf.py` (in a dedicated venv) and compiled tools.

use crate::run_control::RunControl;
use crate::runner::{stream, Exit, StreamOptions};
use crate::util::{capture, default_python, which};
use serde_json::Value;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

pub const REPO_URL: &str = "https://github.com/ggerganov/llama.cpp.git";
const RELEASES_API: &str = "https://api.github.com/repos/ggml-org/llama.cpp/releases";

/// What convert_hf_to_gguf.py can write directly.
pub const DIRECT_OUTTYPE_CHOICES: &[&str] = &["auto", "f16", "bf16", "q8_0", "f32"];

/// What `llama-quantize --help` reports (aliases omitted).
pub const QUANT_TYPE_CHOICES: &[&str] = &[
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "Q5_K_S",
    "Q5_1",
    "Q5_0",
    "Q4_K_M",
    "Q4_K_S",
    "Q4_1",
    "Q4_0",
    "Q3_K_L",
    "Q3_K_M",
    "Q3_K_S",
    "Q2_K",
    "Q2_K_S",
    "IQ4_XS",
    "IQ4_NL",
    "IQ3_M",
    "IQ3_S",
    "IQ3_XS",
    "IQ3_XXS",
    "IQ2_M",
    "IQ2_S",
    "IQ2_XS",
    "IQ2_XXS",
    "IQ1_M",
    "IQ1_S",
    "TQ2_0",
    "TQ1_0",
    "Q1_0",
    "Q2_0",
    "MXFP4_MOE",
    "BF16",
    "F16",
    "F32",
    "COPY",
];

const REQUIRED_MODULES: &str = "import gguf, transformers, sentencepiece";

/// llama.cpp pins transformers 4.x, which crashes on Gemma 3/4 tokenizers.
pub const TRANSFORMERS_MIN_SPEC: &str = "transformers>=5.0.0";

pub const DEFAULT_CALIBRATION: &str = include_str!("../assets/default_calibration.txt");

/// Written after a successful build/download: the source commit of the binaries.
const BUILT_MARKER: &str = ".built-commit";
/// Second marker line: a CUDA build failed, don't keep retrying it.
const CUDA_FAILED: &str = "cuda-build-failed";

pub type StepResult = Result<(), i32>;

/// Where a long step reports to, and how it is paused or stopped.
pub struct Ctx<'a> {
    pub log: &'a mut dyn FnMut(&str),
    pub control: Option<&'a RunControl>,
}

impl Ctx<'_> {
    fn say(&mut self, text: impl AsRef<str>) {
        (self.log)(text.as_ref());
    }

    fn fail(&mut self, text: impl AsRef<str>) -> StepResult {
        self.say(format!("{}\n", text.as_ref()));
        Err(1)
    }

    fn run(&mut self, argv: Vec<String>, cwd: Option<&Path>) -> StepResult {
        let opts = StreamOptions { cwd, control: self.control, stop_file: None };
        match stream(&argv, &opts, self.log) {
            Exit::Ok => Ok(()),
            Exit::Failed(code) => Err(code),
            Exit::Cancelled | Exit::Stopped => Err(130),
        }
    }

    fn cancelled(&self) -> bool {
        self.control.is_some_and(|c| c.is_cancelled())
    }
}

fn path_str(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

fn venv_python(dir: &Path) -> PathBuf {
    dir.join(".venv").join(if cfg!(windows) { "Scripts/python.exe" } else { "bin/python" })
}

fn find_binary(dir: &Path, name: &str) -> Option<PathBuf> {
    let exe = format!("{name}.exe");
    [dir.join("build/bin").join(name), dir.join("build/bin").join(&exe), dir.join("build/bin/Release").join(&exe)]
        .into_iter()
        .find(|p| p.is_file())
}

pub fn quantize_binary(dir: &Path) -> Option<PathBuf> {
    find_binary(dir, "llama-quantize")
}

pub fn imatrix_binary(dir: &Path) -> Option<PathBuf> {
    find_binary(dir, "llama-imatrix")
}

pub fn perplexity_binary(dir: &Path) -> Option<PathBuf> {
    find_binary(dir, "llama-perplexity")
}

fn run_quiet(cmd: &mut Command, secs: u64) -> Option<String> {
    capture(cmd, Duration::from_secs(secs)).ok().filter(|o| o.success).map(|o| o.stdout.trim().to_string())
}

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    run_quiet(Command::new("git").arg("-C").arg(dir).args(args), 30).filter(|s| !s.is_empty())
}

/// HEAD of the checkout, or None when it isn't its own git checkout.
pub fn source_commit(dir: &Path) -> Option<String> {
    dir.join(".git").exists().then(|| git(dir, &["rev-parse", "HEAD"]))?
}

fn read_marker(dir: &Path) -> Vec<String> {
    std::fs::read_to_string(dir.join("build").join(BUILT_MARKER))
        .map(|s| s.split_whitespace().map(String::from).collect())
        .unwrap_or_default()
}

fn nvidia_gpu_present() -> bool {
    which("nvidia-smi").is_some()
}

fn cuda_toolkit() -> bool {
    which("nvcc").is_some()
        || std::env::var_os("CUDA_PATH")
            .is_some_and(|root| ["nvcc", "nvcc.exe"].iter().any(|n| Path::new(&root).join("bin").join(n).is_file()))
}

/// Binaries compiled here without CUDA on a machine that could have a CUDA build.
pub fn gpu_build_missing(dir: &Path) -> bool {
    let Ok(cache) = std::fs::read(dir.join("build/CMakeCache.txt")) else {
        return false;
    };
    if String::from_utf8_lossy(&cache).contains("GGML_CUDA:BOOL=ON")
        || read_marker(dir).iter().any(|m| m == CUDA_FAILED)
    {
        return false;
    }
    nvidia_gpu_present() && (cuda_toolkit() || cfg!(windows))
}

/// llama-quantize and llama-imatrix exist and match the checked-out source.
pub fn binaries_current(dir: &Path) -> bool {
    if quantize_binary(dir).is_none() || imatrix_binary(dir).is_none() {
        return false;
    }
    let Some(head) = source_commit(dir) else {
        return true; // nothing to compare against
    };
    read_marker(dir).first() == Some(&head) && !gpu_build_missing(dir)
}

pub fn is_cloned(dir: &Path) -> bool {
    dir.join("convert_hf_to_gguf.py").is_file()
}

pub fn is_venv_ready(dir: &Path) -> bool {
    let py = venv_python(dir);
    py.is_file() && run_quiet(Command::new(py).args(["-c", REQUIRED_MODULES]), 60).is_some()
}

pub fn venv_transformers_version(dir: &Path) -> Option<String> {
    let py = venv_python(dir);
    if !py.is_file() {
        return None;
    }
    run_quiet(Command::new(py).args(["-c", "import transformers; print(transformers.__version__)"]), 60)
        .filter(|s| !s.is_empty())
}

/// True when `version` is below 5.0.0 or unreadable.
pub fn transformers_too_old(version: Option<&str>) -> bool {
    version.and_then(|v| v.trim().split('.').next()?.parse::<u32>().ok()).is_none_or(|major| major < 5)
}

/// The last "Final estimate: PPL = X" of llama-perplexity's output.
pub fn parse_final_ppl(output: &str) -> Option<f64> {
    let re = crate::util::compile_regex(r"(?i)Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)").ok()?;
    re.captures_iter(output).filter_map(|c| c.ok()?.get(1)?.as_str().parse().ok()).last()
}

pub fn clone_or_update(dir: &Path, ctx: &mut Ctx) -> StepResult {
    let argv: Vec<String> = if is_cloned(dir) {
        vec!["git".into(), "-C".into(), path_str(dir), "pull".into(), "--ff-only".into()]
    } else {
        if let Some(parent) = dir.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        vec!["git".into(), "clone".into(), "--depth".into(), "1".into(), REPO_URL.into(), path_str(dir)]
    };
    ctx.run(argv, None)
}

/// Update an existing checkout and whatever was already set up from it.
pub fn update(dir: &Path, ctx: &mut Ctx) -> StepResult {
    if !is_cloned(dir) {
        ctx.say("llama.cpp isn't set up - skipping.\n");
        return Ok(());
    }
    let before = source_commit(dir);
    let mut failed = false;
    if clone_or_update(dir, ctx).is_err() {
        ctx.say("Couldn't update the llama.cpp source; keeping what's there.\n");
        failed = true;
    }
    if venv_python(dir).is_file() && source_commit(dir) != before {
        failed |= setup_venv(dir, ctx).is_err();
    }
    if quantize_binary(dir).is_some() || imatrix_binary(dir).is_some() {
        failed |= build_tools(dir, BuildPreference::Auto, ctx).is_err();
    }
    if failed {
        Err(1)
    } else {
        Ok(())
    }
}

pub fn setup_venv(dir: &Path, ctx: &mut Ctx) -> StepResult {
    if !is_cloned(dir) {
        return ctx.fail("llama.cpp isn't cloned yet - clone it first.");
    }
    let venv = dir.join(".venv");
    if !venv.join(if cfg!(windows) { "Scripts" } else { "bin" }).is_dir() {
        ctx.run(vec![default_python(), "-m".into(), "venv".into(), path_str(&venv)], None)
            .inspect_err(|c| ctx.say(format!("\n❌ Creating the venv failed (exit {c}).\n")))?;
    }
    let py = path_str(&venv_python(dir));
    let pip = |extra: &[String]| [&[py.clone(), "-m".into(), "pip".into(), "install".into()][..], extra].concat();
    let requirements = dir.join("requirements/requirements-convert_hf_to_gguf.txt");
    ctx.run(pip(&["-r".into(), path_str(&requirements)]), None)
        .inspect_err(|c| ctx.say(format!("\n❌ Installing dependencies failed (exit {c}).\n")))?;
    ctx.say(format!("\nllama.cpp pins transformers 4.x, which crashes on Gemma 3/4 tokenizers - upgrading to {TRANSFORMERS_MIN_SPEC}.\n"));
    if let Err(c) = ctx.run(pip(&["--upgrade".into(), TRANSFORMERS_MIN_SPEC.into()]), None) {
        ctx.say(format!("\n⚠️ Couldn't upgrade transformers to {TRANSFORMERS_MIN_SPEC} (exit {c}) - Gemma 3/4 conversions may fail on the tokenizer step.\n"));
    }
    let version = venv_transformers_version(dir).unwrap_or_else(|| "unknown".into());
    ctx.say(format!("\n✅ llama.cpp's Python environment is ready (transformers {version}).\n"));
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildPreference {
    Auto,
    Source,
    Download,
}

/// Make llama-quantize + llama-imatrix available: already current, compiled
/// from source, or (Windows) downloaded. Old binaries are put back on failure.
pub fn build_tools(dir: &Path, prefer: BuildPreference, ctx: &mut Ctx) -> StepResult {
    if !is_cloned(dir) {
        return ctx.fail("llama.cpp isn't cloned yet - clone it first.");
    }
    if binaries_current(dir) {
        ctx.say("llama-quantize and llama-imatrix are already present - nothing to do.\n");
        return Ok(());
    }
    let (build, old) = (dir.join("build"), dir.join("build.old"));
    let had_binaries = quantize_binary(dir).is_some();
    // downloaded binaries (no CMake cache) are replaced by a download again
    let was_prebuilt = had_binaries && !build.join("CMakeCache.txt").exists();
    if had_binaries {
        let same_source = read_marker(dir).first() == source_commit(dir).as_ref();
        ctx.say(if gpu_build_missing(dir) && same_source {
            "The existing llama.cpp tools were built without GPU support - replacing them.\n"
        } else {
            "The existing binaries are older than the llama.cpp source - replacing them.\n"
        });
        let _ = std::fs::remove_dir_all(&old);
        if let Err(e) = std::fs::rename(&build, &old) {
            return ctx.fail(format!("Couldn't move the old build aside ({e}). Close the app and try again."));
        }
    }

    let mut cuda_failed = false;
    let result = obtain_binaries(dir, prefer, was_prebuilt, &mut cuda_failed, ctx);
    if result.is_ok() {
        if let Some(head) = source_commit(dir) {
            let marker = if cuda_failed { format!("{head}\n{CUDA_FAILED}") } else { head };
            let _ = crate::util::atomic_write(&build.join(BUILT_MARKER), marker.as_bytes());
        }
    }
    if had_binaries {
        if result.is_ok() {
            let _ = std::fs::remove_dir_all(&old);
        } else if old.is_dir() {
            let _ = std::fs::remove_dir_all(&build);
            let _ = std::fs::rename(&old, &build);
            ctx.say("Kept the previous binaries.\n");
        }
    }
    result
}

fn obtain_binaries(
    dir: &Path,
    prefer: BuildPreference,
    was_prebuilt: bool,
    cuda_failed: &mut bool,
    ctx: &mut Ctx,
) -> StepResult {
    let windows = cfg!(windows);
    let gpu = nvidia_gpu_present();
    let cuda = gpu && cuda_toolkit();
    // on Windows the official download includes CUDA; compiling without the toolkit would not
    let download_instead = windows && (was_prebuilt || (gpu && !cuda));
    let compile = match prefer {
        BuildPreference::Source => true,
        BuildPreference::Download => false,
        BuildPreference::Auto => which("cmake").is_some() && !download_instead,
    };
    if compile {
        if !cuda {
            if gpu {
                ctx.say("No CUDA toolkit (nvcc) found - building without GPU support, so imatrix generation runs on the CPU. Install the CUDA toolkit and run this again to change that.\n");
            }
            return build_from_source(dir, false, ctx);
        }
        ctx.say("NVIDIA GPU and CUDA toolkit found - building with CUDA (this takes a while).\n");
        let first = build_from_source(dir, true, ctx);
        if first.is_ok() || ctx.cancelled() {
            return first;
        }
        *cuda_failed = true;
        let _ = std::fs::remove_dir_all(dir.join("build")); // a half-configured CUDA build
        if windows && prefer == BuildPreference::Auto {
            ctx.say("\nThe CUDA build failed - downloading the official CUDA binaries instead.\n");
            return download_prebuilt(dir, ctx);
        }
        ctx.say("\nThe CUDA build failed - building without GPU support instead.\n");
        return build_from_source(dir, false, ctx);
    }
    if windows {
        ctx.say(if gpu {
            "Downloading the official prebuilt binaries (CUDA build for the NVIDIA GPU).\n"
        } else {
            "No cmake/C++ toolchain found - downloading official prebuilt binaries instead.\n"
        });
        return download_prebuilt(dir, ctx);
    }
    ctx.fail("No cmake/C++ toolchain found, and prebuilt downloads are only wired up for Windows. Install cmake + a C/C++ compiler (build-essential / Xcode CLT / VS Build Tools) and retry.")
}

fn build_from_source(dir: &Path, cuda: bool, ctx: &mut Ctx) -> StepResult {
    let build = path_str(&dir.join("build"));
    let jobs = std::thread::available_parallelism().map_or(4, |n| n.get()).to_string();
    let configure = ["cmake", "-B", &build, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF"];
    let mut argv: Vec<String> = configure.map(String::from).to_vec();
    argv.push(format!("-DGGML_CUDA={}", if cuda { "ON" } else { "OFF" }));
    ctx.run(argv, Some(dir)).inspect_err(|c| {
        ctx.say(format!("\n❌ cmake configure failed (exit {c}). Needs cmake and a C/C++ compiler installed (Visual Studio Build Tools on Windows, build-essential on Linux, Xcode command line tools on Mac).\n"))
    })?;
    let argv = [
        "cmake",
        "--build",
        &build,
        "--config",
        "Release",
        "-j",
        &jobs,
        "--target",
        "llama-quantize",
        "--target",
        "llama-imatrix",
    ];
    ctx.run(argv.map(String::from).to_vec(), Some(dir))
        .inspect_err(|c| ctx.say(format!("\n❌ Build failed (exit {c}).\n")))?;
    ctx.say("\n✅ llama-quantize and llama-imatrix built.\n");
    Ok(())
}

/// The release assets to download from a release's asset names.
pub fn choose_prebuilt_assets<'a>(assets: &[&'a str], use_cuda: bool) -> Option<(&'a str, Option<&'a str>)> {
    let win: Vec<&str> = assets
        .iter()
        .copied()
        .filter(|a| a.ends_with(".zip") && a.contains("-bin-win-") && !a.contains("arm64"))
        .collect();
    if use_cuda {
        let mut versions: Vec<(Vec<u32>, &str)> = win
            .iter()
            .filter_map(|a| a.split("-cuda-").nth(1)?.split('-').next())
            .map(|v| (v.split('.').filter_map(|x| x.parse().ok()).collect(), v))
            .collect();
        versions.sort();
        for (_, v) in versions.into_iter().rev() {
            let main = win.iter().find(|a| a.contains(&format!("-bin-win-cuda-{v}-x64")) && !a.starts_with("cudart-"));
            let cudart = win.iter().find(|a| a.starts_with("cudart-") && a.contains(&format!("-cuda-{v}-x64")));
            if let (Some(m), Some(c)) = (main, cudart) {
                return Some((m, Some(c)));
            }
        }
    }
    win.iter().find(|a| a.contains("-bin-win-cpu-x64")).map(|m| (*m, None))
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(60))
        .try_proxy_from_env(true)
        .user_agent("quant-convert-gui")
        .build()
}

fn get_json(url: &str) -> anyhow::Result<Value> {
    Ok(serde_json::from_reader(agent().get(url).call()?.into_reader().take(1 << 26))?)
}

fn asset_names(release: &Value) -> Vec<&str> {
    release["assets"].as_array().map(|a| a.iter().filter_map(|x| x["name"].as_str()).collect()).unwrap_or_default()
}

fn download_file(url: &str, target: &Path, ctx: &mut Ctx) -> anyhow::Result<()> {
    let response = agent().get(url).call()?;
    let total: u64 = response.header("Content-Length").and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut reader = response.into_reader();
    let mut out = std::fs::File::create(target)?;
    let mut buf = vec![0u8; 1 << 20];
    let (mut got, mut since) = (0u64, 0u64);
    loop {
        anyhow::ensure!(!ctx.cancelled(), "stopped");
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        got += n as u64;
        since += n as u64;
        if since >= 25 << 20 {
            since = 0;
            let of_total = if total > 0 { format!("/{:.0}", total as f64 / 1e6) } else { String::new() };
            ctx.say(format!("    ...{:.0}{of_total} MB\n", got as f64 / 1e6));
        }
    }
    anyhow::ensure!(total == 0 || got == total, "the download was cut off");
    Ok(())
}

fn download_prebuilt(dir: &Path, ctx: &mut Ctx) -> StepResult {
    let use_cuda = nvidia_gpu_present();
    let tag = git(dir, &["describe", "--tags", "--always"]);
    let has_assets = |r: &Value| choose_prebuilt_assets(&asset_names(r), use_cuda).is_some();
    let mut release = tag.as_ref().and_then(|t| get_json(&format!("{RELEASES_API}/tags/{t}")).ok()).filter(has_assets);
    if release.is_some() {
        ctx.say(format!("Found GitHub release {} matching this clone.\n", tag.as_deref().unwrap_or("?")));
    } else {
        ctx.say(format!("No usable GitHub release for tag {} - using the newest release with Windows builds; binaries may be a bit newer than the cloned scripts.\n", tag.as_deref().unwrap_or("?")));
        // not /releases/latest: that can be a release without any binaries
        let recent = match get_json(&format!("{RELEASES_API}?per_page=30")) {
            Ok(v) => v,
            Err(e) => return ctx.fail(format!("Couldn't reach GitHub releases: {e}")),
        };
        release = recent.as_array().and_then(|a| a.iter().find(|r| has_assets(r)).cloned());
    }
    let Some(release) = release else {
        return ctx.fail("No recent llama.cpp release has Windows x64 binaries to download.");
    };
    let names = asset_names(&release);
    let Some((main, cudart)) = choose_prebuilt_assets(&names, use_cuda) else {
        return ctx.fail("That release has no Windows x64 binaries to download.");
    };
    ctx.say(format!(
        "Release {}: downloading {main}{}\n",
        release["tag_name"].as_str().unwrap_or("?"),
        if cudart.is_some() { " (GPU detected: CUDA build + cudart package)" } else { " (CPU build)" }
    ));
    let dest = dir.join("build/bin/Release");
    let tmp = dir.join("build/.prebuilt-download");
    if let Err(e) = std::fs::create_dir_all(&dest).and_then(|()| std::fs::create_dir_all(&tmp)) {
        return ctx.fail(format!("Couldn't create the build folder: {e}"));
    }
    for name in [Some(main), cudart].into_iter().flatten() {
        let url = release["assets"]
            .as_array()
            .and_then(|a| a.iter().find(|x| x["name"] == name))
            .and_then(|x| x["browser_download_url"].as_str());
        let Some(url) = url else {
            return ctx.fail(format!("  {name}: the release gives no download address"));
        };
        let target = tmp.join(name);
        ctx.say(format!("  {name} ...\n"));
        if let Err(e) = download_file(url, &target, ctx) {
            let _ = std::fs::remove_file(&target);
            return ctx.fail(format!("  download failed: {e}"));
        }
        ctx.say("    unpacking...\n");
        let unpacked = std::fs::File::open(&target)
            .map_err(anyhow::Error::from)
            .and_then(|f| Ok(zip::ZipArchive::new(f)?.extract(&dest)?));
        if let Err(e) = unpacked {
            return ctx.fail(format!("  corrupt download: {e}"));
        }
        let _ = std::fs::remove_file(&target);
    }
    let _ = std::fs::remove_dir(&tmp);

    let (Some(quantize), Some(_)) = (quantize_binary(dir), imatrix_binary(dir)) else {
        return ctx.fail("Unpack finished but llama-quantize/llama-imatrix still not found.");
    };
    // --version isn't a real flag: exit 0/1 still proves the binary and its DLLs load
    let launched = capture(Command::new(quantize).arg("--version"), Duration::from_secs(60))
        .is_ok_and(|o| o.success || !o.stdout.is_empty() || !o.stderr.is_empty());
    if !launched {
        return ctx.fail("llama-quantize is present but failed to launch - a runtime DLL is probably missing.");
    }
    ctx.say("✅ Prebuilt binaries installed and verified runnable (llama-quantize + llama-imatrix).\n");
    Ok(())
}

fn prepare_output(path: &str) {
    if let Some(parent) = Path::new(path).parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(parent);
    }
}

pub fn convert_to_gguf(dir: &Path, model_dir: &str, output: &str, outtype: &str, ctx: &mut Ctx) -> StepResult {
    if !is_venv_ready(dir) {
        return ctx.fail("llama.cpp's Python environment isn't set up yet.");
    }
    prepare_output(output);
    let argv = vec![
        path_str(&venv_python(dir)),
        path_str(&dir.join("convert_hf_to_gguf.py")),
        "--outfile".into(),
        output.into(),
        "--outtype".into(),
        outtype.into(),
        model_dir.into(),
    ];
    ctx.run(argv, None)
}

fn help_mentions(binary: &Path, flag: &str) -> bool {
    capture(Command::new(binary).arg("--help"), Duration::from_secs(60))
        .is_ok_and(|o| o.stdout.contains(flag) || o.stderr.contains(flag))
}

pub fn supports_target_size(dir: &Path) -> bool {
    quantize_binary(dir).is_some_and(|b| help_mentions(&b, "--target-bpw"))
}

/// Run calibration text through the full-precision model to get an importance matrix.
pub fn generate_imatrix(
    dir: &Path,
    model_gguf: &str,
    output: &str,
    calibration: &str,
    chunks: Option<u32>,
    dkl_probe: bool,
    ctx: &mut Ctx,
) -> StepResult {
    let Some(binary) = imatrix_binary(dir) else {
        return ctx.fail("llama-imatrix isn't built yet.");
    };
    if !Path::new(model_gguf).is_file() {
        return ctx.fail(format!("Model GGUF not found: {model_gguf}"));
    }
    let calibration = match calibration.trim() {
        "" => {
            // the built-in calibration text, written where llama-imatrix can read it
            let path = dir.join("default_calibration.txt");
            if let Err(e) = crate::util::atomic_write(&path, DEFAULT_CALIBRATION.as_bytes()) {
                return ctx.fail(format!("Couldn't write the built-in calibration text: {e}"));
            }
            path_str(&path)
        }
        c => c.to_string(),
    };
    if !Path::new(&calibration).is_file() {
        return ctx.fail(format!("Calibration file not found: {calibration}"));
    }
    prepare_output(output);
    let mut argv =
        vec![path_str(&binary), "-m".into(), model_gguf.into(), "-f".into(), calibration, "-o".into(), output.into()];
    if let Some(n) = chunks.filter(|n| *n > 0) {
        argv.extend(["--chunks".into(), n.to_string()]);
    }
    if dkl_probe {
        if !help_mentions(&binary, "--dkl-probe") {
            return ctx.fail("This llama-imatrix has no --dkl-probe (added December 2026). Update llama.cpp in the Setup section, or untick the probe.");
        }
        argv.push("--dkl-probe".into());
    }
    ctx.run(argv, None)
}

#[derive(Debug, Clone, Copy)]
pub enum Target {
    SizeGib(f64),
    Bpw(f64),
}

/// llama-quantize's own type allocation towards a size. Needs an imatrix.
pub fn quantize_to_target(
    dir: &Path,
    input: &str,
    output: &str,
    imatrix: &str,
    target: Target,
    tensor_type_file: &str,
    ctx: &mut Ctx,
) -> StepResult {
    let Some(binary) = quantize_binary(dir) else {
        return ctx.fail("llama-quantize isn't built yet.");
    };
    let imatrix = imatrix.trim();
    if imatrix.is_empty() || !Path::new(imatrix).is_file() {
        return ctx
            .fail("Target size needs an importance matrix (step 4) - llama-quantize refuses to run without one.");
    }
    if !help_mentions(&binary, "--target-bpw") {
        return ctx.fail("This llama-quantize has no --target-size/--target-bpw (added November 2026). Update llama.cpp in the Setup section.");
    }
    prepare_output(output);
    let mut argv = vec![path_str(&binary), "--imatrix".into(), imatrix.into()];
    if !tensor_type_file.trim().is_empty() {
        argv.extend(["--tensor-type-file".into(), tensor_type_file.trim().into()]);
    }
    argv.extend(match target {
        Target::SizeGib(g) => ["--target-size".to_string(), format!("{g}g")],
        Target::Bpw(b) => ["--target-bpw".to_string(), format!("{b}")],
    });
    argv.extend([input.into(), output.into()]);
    ctx.run(argv, None)
}

/// `extra` are raw llama-quantize options placed before the file names.
#[allow(clippy::too_many_arguments)]
pub fn quantize(
    dir: &Path,
    input: &str,
    output: &str,
    quant_type: &str,
    imatrix: &str,
    tensor_type_file: &str,
    extra: &[String],
    ctx: &mut Ctx,
) -> StepResult {
    let Some(binary) = quantize_binary(dir) else {
        return ctx.fail("llama-quantize isn't built yet.");
    };
    if !QUANT_TYPE_CHOICES.contains(&quant_type) {
        return ctx.fail(format!("Unknown quant type '{quant_type}'."));
    }
    prepare_output(output);
    let mut argv = vec![path_str(&binary)];
    if !imatrix.trim().is_empty() {
        argv.extend(["--imatrix".into(), imatrix.trim().into()]);
    }
    if !tensor_type_file.trim().is_empty() {
        argv.extend(["--tensor-type-file".into(), tensor_type_file.trim().into()]);
    }
    argv.extend_from_slice(extra);
    argv.extend([input.into(), output.into(), quant_type.into()]);
    ctx.run(argv, None)
}

/// `llama-imatrix --in-file a --in-file b -o out`.
pub fn merge_imatrix(dir: &Path, inputs: &[String], output: &str, ctx: &mut Ctx) -> StepResult {
    let Some(binary) = imatrix_binary(dir) else {
        return ctx.fail("llama-imatrix isn't built yet.");
    };
    let files: Vec<&str> = inputs.iter().map(|f| f.trim()).filter(|f| !f.is_empty()).collect();
    if files.len() < 2 {
        return ctx.fail("Choose at least two importance matrices to merge.");
    }
    if let Some(missing) = files.iter().find(|f| !Path::new(f).is_file()) {
        return ctx.fail(format!("Matrix not found: {missing}"));
    }
    prepare_output(output);
    let mut argv = vec![path_str(&binary)];
    for f in files {
        argv.extend(["--in-file".into(), f.into()]);
    }
    argv.extend(["-o".into(), output.into()]);
    ctx.run(argv, None)
}

pub fn perplexity(dir: &Path, model_gguf: &str, text_file: &str, ngl: Option<u32>, ctx: &mut Ctx) -> StepResult {
    let Some(binary) = perplexity_binary(dir) else {
        return ctx.fail("llama-perplexity isn't available - re-download the prebuilt binaries (Setup step 3), the release zip ships it.");
    };
    if !Path::new(model_gguf).is_file() {
        return ctx.fail(format!("Model GGUF not found: {model_gguf}"));
    }
    if !Path::new(text_file).is_file() {
        return ctx.fail(format!("Validation text not found: {text_file}"));
    }
    let mut argv = vec![path_str(&binary), "-m".into(), model_gguf.into(), "-f".into(), text_file.into()];
    if let Some(n) = ngl {
        argv.extend(["-ngl".into(), n.to_string()]);
    }
    ctx.run(argv, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_the_newest_cuda_assets_with_a_runtime_package() {
        let assets = [
            "llama-b1-bin-win-cpu-x64.zip",
            "llama-b1-bin-win-cuda-9.1-x64.zip",
            "llama-b1-bin-win-cuda-12.4-x64.zip",
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
            "llama-b1-bin-win-cuda-13.0-x64.zip",
            "llama-b1-bin-win-cpu-arm64.zip",
        ];
        assert_eq!(choose_prebuilt_assets(&assets, true), Some((assets[2], Some(assets[3]))));
        assert_eq!(choose_prebuilt_assets(&assets, false), Some((assets[0], None)));
        assert_eq!(choose_prebuilt_assets(&["x.tar.gz"], true), None);
    }

    #[test]
    fn parses_perplexity_and_versions() {
        assert_eq!(parse_final_ppl("x\nFinal estimate: PPL = 3.5\nfinal estimate: ppl = 4.25 ok"), Some(4.25));
        assert!(transformers_too_old(Some("4.57.6")) && transformers_too_old(None));
        assert!(!transformers_too_old(Some("5.17.0")));
    }
}
