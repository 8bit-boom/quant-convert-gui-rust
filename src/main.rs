//! `quant-convert-gui` serves the web UI; subcommands run the command-line tools.

use quant_convert_gui::app::{server, App};
use quant_convert_gui::{compare_gguf, gpu, kquant_plan, krea2, ollama, setup, ui_settings, util};
use std::collections::HashMap;
use std::net::{SocketAddr, ToSocketAddrs};
use std::path::{Path, PathBuf};

const HELP: &str = "\
Quant Convert GUI

USAGE:
  quant-convert-gui [--host H] [--port P]     start the web UI and open it (default 127.0.0.1:7860,
                                              or QUANT_GUI_HOST / QUANT_GUI_PORT; --no-browser to not open it)
  quant-convert-gui krea2 --src S.safetensors --dst D.gguf [--quant q8_0] [--plan P.json] [--arch krea2]
  quant-convert-gui krea2 --src S.safetensors --analyze P.json [--budget-gb N] [--budget-like q4_k_m]
                          [--floor q2_k] [--ceiling q8_0] [--sample-rows 128]
  quant-convert-gui krea2-plan MODEL.gguf [--target-bpw 4.0] [-o TYPES.txt]
  quant-convert-gui compare REF.gguf CAND.gguf... [--imatrix F] [--sample-rows 48] [--top 8] [--json OUT]
  quant-convert-gui gpu-check                  test this machine's GPU: same output as the CPU, and how fast
  quant-convert-gui modelfile MODEL.gguf [-o Modelfile] [--name N] [--num-ctx 32768]
  quant-convert-gui setup                      create .venv with PyTorch and ctq (for FP8/INT8/NVFP4)
  quant-convert-gui update                     upgrade ctq and llama.cpp, if they are set up

--device auto|gpu|cpu (or QUANT_GUI_DEVICE) picks where this app's own encoders run.
Files are kept in the current directory, or in QUANT_GUI_HOME.
";

/// Positional arguments and `--flag value` pairs.
struct Args {
    positional: Vec<String>,
    flags: HashMap<String, String>,
}

impl Args {
    fn parse(args: &[String], allowed: &[&str]) -> anyhow::Result<Self> {
        let mut out = Args { positional: Vec::new(), flags: HashMap::new() };
        let mut it = args.iter();
        while let Some(a) = it.next() {
            if !a.starts_with('-') {
                out.positional.push(a.clone());
                continue;
            }
            let (name, inline) = match a.split_once('=') {
                Some((n, v)) => (n, Some(v.to_string())),
                None => (a.as_str(), None),
            };
            let name = if name == "-o" { "--output" } else { name };
            anyhow::ensure!(allowed.contains(&name), "unknown option {name}\n\n{HELP}");
            let value = match inline {
                Some(v) => v,
                None => it.next().cloned().ok_or_else(|| anyhow::anyhow!("{name} needs a value"))?,
            };
            out.flags.insert(name.to_string(), value);
        }
        Ok(out)
    }
    fn get(&self, name: &str) -> Option<&str> {
        self.flags.get(name).map(String::as_str)
    }
    fn path(&self, name: &str) -> Option<PathBuf> {
        self.get(name).map(PathBuf::from)
    }
    fn number<T: std::str::FromStr>(&self, name: &str, default: T) -> anyhow::Result<T> {
        self.get(name).map_or(Ok(default), |v| v.parse().map_err(|_| anyhow::anyhow!("{name}: not a number: {v}")))
    }
}

fn print(line: &str) {
    print!("{line}");
    let _ = std::io::Write::flush(&mut std::io::stdout());
}

fn serve(args: &[String]) -> anyhow::Result<()> {
    let open_page = !args.iter().any(|a| a == "--no-browser");
    let args: Vec<String> = args.iter().filter(|a| *a != "--no-browser").cloned().collect();
    let args = Args::parse(&args, &["--host", "--port"])?;
    anyhow::ensure!(args.positional.is_empty(), "unknown command {:?}\n\n{HELP}", args.positional[0]);
    let env = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    let host =
        args.get("--host").map(str::to_string).or_else(|| env("QUANT_GUI_HOST")).unwrap_or_else(|| "127.0.0.1".into());
    let port =
        args.get("--port").map(str::to_string).or_else(|| env("QUANT_GUI_PORT")).unwrap_or_else(|| "7860".into());
    let port: u16 = port.parse().map_err(|_| anyhow::anyhow!("not a port number: {port}"))?;
    let address: SocketAddr = (host.as_str(), port)
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| anyhow::anyhow!("can't resolve host {host:?}"))?;
    server::serve(App::new(std::path::absolute(util::app_dir())?), address, open_page)
}

fn krea2_command(args: &[String]) -> anyhow::Result<()> {
    let a = Args::parse(
        args,
        &[
            "--src",
            "--dst",
            "--quant",
            "--arch",
            "--plan",
            "--analyze",
            "--budget-gb",
            "--budget-like",
            "--floor",
            "--ceiling",
            "--sample-rows",
        ],
    )?;
    let src = a.path("--src").ok_or_else(|| anyhow::anyhow!("--src is required"))?;
    anyhow::ensure!(src.is_file(), "not found: {}", src.display());
    if let Some(out) = a.path("--analyze") {
        if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let budget = a.number("--budget-gb", 0.0)?;
        let request = krea2::Analyze {
            src: &src,
            out: &out,
            budget_gb: Some(budget),
            budget_like: a.get("--budget-like").unwrap_or("q4_k_m"),
            floor: a.get("--floor").unwrap_or("q2_k"),
            ceiling: a.get("--ceiling").unwrap_or("q8_0"),
            sample_rows: a.number("--sample-rows", 128)?,
        };
        return krea2::analyze(&request, &|| false, &mut print);
    }
    let dst = a.path("--dst").ok_or_else(|| anyhow::anyhow!("--dst is required unless --analyze is given"))?;
    let plan = a.path("--plan").map(|p| kquant_plan::load_plan(&p)).transpose()?;
    let request = krea2::Convert {
        src: &src,
        dst: &dst,
        quant: a.get("--quant").unwrap_or("q8_0"),
        arch: a.get("--arch").unwrap_or("krea2"),
        plan: plan.as_ref(),
    };
    krea2::convert(&request, &|| false, &mut print).map(drop)
}

fn krea2_plan_command(args: &[String]) -> anyhow::Result<()> {
    let a = Args::parse(args, &["--target-bpw", "--output"])?;
    let [gguf] = a.positional.as_slice() else { anyhow::bail!("give one GGUF file\n\n{HELP}") };
    let gguf = Path::new(gguf);
    let scored = krea2::score_tensors(gguf)?;
    anyhow::ensure!(!scored.is_empty(), "no plannable 2-D tensors found - is this a Krea-2 GGUF?");
    let assignment = krea2::plan_assignment(&scored, a.number("--target-bpw", 4.0)?);
    let out = a.path("--output").unwrap_or_else(|| gguf.with_extension("tensor-types.txt"));
    std::fs::write(&out, krea2::render_tensor_types(&assignment))?;
    let mut counts: std::collections::BTreeMap<&str, usize> = Default::default();
    for t in assignment.values() {
        *counts.entry(t).or_default() += 1;
    }
    println!("scored {} tensors; plan: {counts:?}", scored.len());
    println!("wrote {}", out.display());
    println!("next: run a krea2-patched llama-quantize with --tensor-type-file on this plan:");
    println!("  llama-quantize --tensor-type-file {} {} out-Q4_K.gguf Q4_K_KREA2", out.display(), gguf.display());
    Ok(())
}

fn compare_command(args: &[String]) -> anyhow::Result<()> {
    let a = Args::parse(args, &["--imatrix", "--sample-rows", "--top", "--json"])?;
    let [reference, candidates @ ..] = a.positional.as_slice() else {
        anyhow::bail!("give a reference GGUF\n\n{HELP}")
    };
    anyhow::ensure!(!candidates.is_empty(), "give at least one candidate GGUF");
    let candidates: Vec<PathBuf> = candidates.iter().map(PathBuf::from).collect();
    let (imatrix, json) = (a.path("--imatrix"), a.path("--json"));
    let options = compare_gguf::Options {
        reference: Path::new(reference),
        candidates: &candidates,
        imatrix: imatrix.as_deref(),
        sample_rows: a.number("--sample-rows", 48)?,
        top: a.number("--top", 8)?,
        json: json.as_deref(),
    };
    compare_gguf::run(&options, &mut print)
}

fn modelfile_command(args: &[String]) -> anyhow::Result<()> {
    let a = Args::parse(args, &["--output", "--name", "--num-ctx"])?;
    let [gguf] = a.positional.as_slice() else { anyhow::bail!("give one GGUF file\n\n{HELP}") };
    let out = a.path("--output");
    let written = ollama::write_modelfile(
        Path::new(gguf),
        out.as_deref(),
        a.get("--name").unwrap_or(""),
        a.number("--num-ctx", 32768)?,
    )?;
    println!("wrote {}", written.display());
    Ok(())
}

/// Take `--device X` out of the arguments; else `QUANT_GUI_DEVICE`.
fn device_option(args: &mut Vec<String>) -> anyhow::Result<Option<gpu::Device>> {
    let value = match args.iter().position(|a| a == "--device") {
        Some(i) => {
            anyhow::ensure!(i + 1 < args.len(), "--device needs a value");
            Some(args.drain(i..i + 2).nth(1).expect("two elements"))
        }
        None => std::env::var("QUANT_GUI_DEVICE").ok().filter(|v| !v.is_empty()),
    };
    value
        .map(|v| gpu::Device::parse(&v).ok_or_else(|| anyhow::anyhow!("device must be auto, gpu or cpu, not {v:?}")))
        .transpose()
}

fn gpu_check() -> anyhow::Result<()> {
    gpu::check(gpu::VALUES, &mut print).map(drop).map_err(anyhow::Error::msg)
}

fn main() -> anyhow::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let device = device_option(&mut args)?;
    let saved_off =
        || ui_settings::load_settings(&util::app_dir()).get("use_gpu").and_then(|v| v.as_bool()) == Some(false);
    if let Some(device) = device.or_else(|| saved_off().then_some(gpu::Device::Cpu)) {
        gpu::set_device(device);
    }
    let rest = args.get(1..).unwrap_or_default();
    match args.first().map(String::as_str) {
        Some("-h" | "--help" | "help") => {
            print!("{HELP}");
            Ok(())
        }
        Some("-V" | "--version") => {
            println!("quant-convert-gui {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some("krea2") => krea2_command(rest),
        Some("krea2-plan") => krea2_plan_command(rest),
        Some("compare") => compare_command(rest),
        Some("modelfile") => modelfile_command(rest),
        Some("setup") => setup::setup(&mut print, None),
        Some("gpu-check") => gpu_check(),
        Some("update") => setup::update(),
        _ => serve(&args),
    }
}
