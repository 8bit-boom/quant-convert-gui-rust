//! Run external tools (ctq, git, cmake, llama.cpp) and stream their output.

use crate::run_control::RunControl;
use crate::util::{capture, default_python, which};
use std::collections::HashMap;
use std::io::{BufReader, Read};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const INLINE_ENTRYPOINT: &str = "from convert_to_quant.cli import main; main()";

/// How often a redrawing progress bar adds a line to the log.
const BAR_INTERVAL: Duration = Duration::from_secs(2);

/// Drops most redraws of a tqdm bar: a log can't redraw a line in place.
#[derive(Default)]
struct BarFilter(Option<Instant>);

impl BarFilter {
    fn keep(&mut self, line: &str, now: Instant) -> bool {
        // tqdm blanks its line before closing a bar
        if line.trim().is_empty() {
            return !line.starts_with(' ');
        }
        if !line.contains("%|") || line.contains("100%|") {
            return true;
        }
        if self.0.is_some_and(|last| now.duration_since(last) < BAR_INTERVAL) {
            return false;
        }
        self.0 = Some(now);
        true
    }
}

/// Spawn a thread that forwards a pipe line by line. `\r` counts as a line end
/// so tqdm progress bars stream instead of arriving at exit.
fn forward(pipe: impl Read + Send + 'static, tx: mpsc::Sender<String>) {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(pipe);
        let mut line = Vec::new();
        let mut byte = [0u8; 1];
        let mut bars = BarFilter::default();
        loop {
            match reader.read(&mut byte) {
                Ok(1) => {
                    line.push(byte[0]);
                    if byte[0] != b'\n' && byte[0] != b'\r' {
                        continue;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                _ => break,
            }
            let mut text = String::from_utf8_lossy(&line).into_owned();
            line.clear();
            if text.ends_with('\r') {
                text.pop();
                text.push('\n');
            }
            if bars.keep(&text, Instant::now()) && tx.send(text).is_err() {
                return;
            }
        }
        if !line.is_empty() {
            let mut text = String::from_utf8_lossy(&line).into_owned();
            text.push('\n');
            let _ = tx.send(text);
        }
    });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    Ok,
    Failed(i32),
    /// stopped by terminating the process
    Cancelled,
    /// the tool saw the stop file and saved a checkpoint
    Stopped,
}

#[cfg(unix)]
fn suspend(pid: u32, on: bool) -> std::io::Result<()> {
    let signal = if on { libc::SIGSTOP } else { libc::SIGCONT };
    // SAFETY: signalling our own child process.
    if unsafe { libc::kill(pid as libc::pid_t, signal) } == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(windows)]
fn suspend(pid: u32, on: bool) -> std::io::Result<()> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::*;
    use windows_sys::Win32::System::Threading::{OpenThread, ResumeThread, SuspendThread, THREAD_SUSPEND_RESUME};
    // SAFETY: standard ToolHelp thread walk; every handle is closed.
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE {
            return Err(std::io::Error::last_os_error());
        }
        let mut entry: THREADENTRY32 = std::mem::zeroed();
        entry.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut failures = 0;
        let mut more = Thread32First(snap, &mut entry);
        while more != 0 {
            if entry.th32OwnerProcessID == pid {
                let thread = OpenThread(THREAD_SUSPEND_RESUME, 0, entry.th32ThreadID);
                if thread.is_null() {
                    failures += 1;
                } else {
                    let r = if on { SuspendThread(thread) } else { ResumeThread(thread) };
                    failures += (r == u32::MAX) as u32;
                    CloseHandle(thread);
                }
            }
            more = Thread32Next(snap, &mut entry);
        }
        CloseHandle(snap);
        if failures > 0 {
            return Err(std::io::Error::other(format!("failed on {failures} thread(s) of pid {pid}")));
        }
    }
    Ok(())
}

#[derive(Default)]
pub struct StreamOptions<'a> {
    pub cwd: Option<&'a Path>,
    pub control: Option<&'a RunControl>,
    /// a checkpoint-aware tool stops cleanly when this file appears
    pub stop_file: Option<&'a Path>,
}

/// Run `argv`, calling `line` for each output line. Pause suspends the process;
/// stop writes the stop file (the tool then exits 3) or terminates it.
pub fn stream(argv: &[String], opts: &StreamOptions, line: &mut dyn FnMut(&str)) -> Exit {
    line(&format!("$ {}\n", argv.join(" ")));
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8");
    if let Some(dir) = opts.cwd {
        cmd.current_dir(dir);
    }
    // torch.compile builds with MSVC, which isn't on PATH by itself
    if cfg!(windows) && argv.iter().any(|a| a == "--compile_loop") {
        match crate::msvc::environment() {
            Some(env) => {
                cmd.envs(env);
            }
            None => line(
                "No C++ compiler found, so the loop may run without compiling. The Environment tab can install one.\n",
            ),
        }
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            line(&format!("Could not launch {}: {e}\n", argv[0]));
            return Exit::Failed(127);
        }
    };
    let (tx, rx) = mpsc::channel();
    forward(child.stdout.take().expect("piped"), tx.clone());
    forward(child.stderr.take().expect("piped"), tx);

    let (mut suspended, mut cancelled) = (false, false);
    let mut status = None;
    loop {
        if let Some(c) = opts.control {
            if c.is_cancelled() && !cancelled {
                cancelled = true;
                if suspended {
                    let _ = suspend(child.id(), false);
                    suspended = false;
                }
                match opts.stop_file.map(|p| std::fs::File::create(p).map(|_| ())) {
                    Some(Ok(())) => {
                        line("(stop requested - ctq finishes the current tensor, saves progress, then exits)\n")
                    }
                    Some(Err(e)) => {
                        line(&format!("(couldn't write the stop file: {e} - falling back to terminating)\n"));
                        let _ = child.kill();
                    }
                    None => {
                        let _ = child.kill();
                    }
                }
            } else if c.is_paused() && !suspended && !cancelled {
                match suspend(child.id(), true) {
                    Ok(()) => {
                        suspended = true;
                        line("(process suspended - click Resume to continue)\n");
                    }
                    Err(e) => line(&format!("(couldn't suspend the process: {e} - it keeps running)\n")),
                }
            } else if !c.is_paused() && suspended {
                if let Err(e) = suspend(child.id(), false) {
                    line(&format!("(couldn't resume the process: {e})\n"));
                }
                suspended = false;
            }
        }
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(text) => line(&text),
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => {
                // a grandchild can hold the pipes open after the tool itself exits
                if status.is_some() {
                    break;
                }
                status = child.try_wait().ok().flatten();
            }
        }
    }
    let status = status.or_else(|| child.wait().ok());
    if let Some(p) = opts.stop_file {
        let _ = std::fs::remove_file(p); // so a resume doesn't stop on a stale file
    }
    let code = status.and_then(|s| s.code()).unwrap_or(-1);
    if opts.stop_file.is_some() && (code == 3 || cancelled) {
        Exit::Stopped
    } else if cancelled {
        Exit::Cancelled
    } else if code == 0 {
        Exit::Ok
    } else {
        Exit::Failed(code)
    }
}

fn python_can_import(python: &str, module: &str) -> bool {
    let mut cmd = Command::new(python);
    cmd.args(["-c", &format!("import {module}")]);
    capture(&mut cmd, Duration::from_secs(180)).is_ok_and(|c| c.success)
}

fn python_or_default(python: Option<&str>) -> String {
    python.map(str::trim).filter(|p| !p.is_empty()).map_or_else(default_python, str::to_string)
}

/// Prefer `python -c ...` with an interpreter that has ctq (the project's own
/// venv) over a possibly stray `ctq` on PATH.
pub fn resolve_command(args: &[String], python: Option<&str>) -> Vec<String> {
    let py = python_or_default(python);
    let inline = |py: String| [vec![py, "-c".into(), INLINE_ENTRYPOINT.into()], args.to_vec()].concat();
    if python_can_import(&py, "convert_to_quant") {
        return inline(py);
    }
    match which("ctq") {
        Some(ctq) => [vec![ctq.to_string_lossy().into_owned()], args.to_vec()].concat(),
        None => inline(py),
    }
}

/// Does the ctq we would launch have `module` (or, on PATH only, `flag` in --help)?
fn ctq_has(python: Option<&str>, module: &str, flag: &str) -> bool {
    let py = python_or_default(python);
    if python_can_import(&py, "convert_to_quant") {
        return python_can_import(&py, module);
    }
    which("ctq").is_some_and(|ctq| {
        capture(Command::new(ctq).arg("--help"), Duration::from_secs(180)).is_ok_and(|c| c.stdout.contains(flag))
    })
}

/// What `cached` has learned about the installed ctq.
static FEATURES: Mutex<Option<HashMap<(String, &'static str), bool>>> = Mutex::new(None);

/// Ask again after ctq was installed or changed.
pub fn forget_ctq_features() {
    *FEATURES.lock().unwrap() = None;
}

fn cached(python: Option<&str>, module: &'static str, flag: &str) -> bool {
    let key = (python_or_default(python), module);
    if let Some(v) = FEATURES.lock().unwrap().get_or_insert_with(HashMap::new).get(&key) {
        return *v;
    }
    let ok = ctq_has(python, module, flag);
    // only remember "yes": a check can also fail because the machine was busy
    if ok {
        FEATURES.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, ok);
    }
    ok
}

pub fn ctq_supports_checkpoints(python: Option<&str>) -> bool {
    cached(python, "convert_to_quant.checkpoint", "--checkpoint-dir")
}

pub fn ctq_supports_perf_flags(python: Option<&str>) -> bool {
    cached(python, "convert_to_quant.utils.debounced_gc", "--fast_math")
}

/// Whether ctq's W6A8 loop works with `--fast_math`; older builds crash on it.
pub fn ctq_supports_w6a8_fast_math(python: Option<&str>) -> bool {
    cached(python, "convert_to_quant.utils.w6a8_speed", "w6a8-speed")
}

/// Older formats are always there; w6a8 and int4 arrived in ctq 1.4.x. Not
/// cached: the user may update ctq while the app is open.
pub fn ctq_supports_format(format: &str, python: Option<&str>) -> bool {
    match format {
        "w6a8" => ctq_has(python, "convert_to_quant.formats.w6a8_conversion", "--w6a8"),
        "int4" => ctq_has(python, "convert_to_quant.formats.int4_conversion", "--int4"),
        _ => true,
    }
}

/// ctq's output file (-o/--output) in the argument list.
pub fn extract_output_path(args: &[String]) -> Option<&str> {
    args.iter().enumerate().find_map(|(i, a)| {
        if a == "-o" || a == "--output" {
            args.get(i + 1).map(String::as_str)
        } else {
            a.strip_prefix("-o=").or_else(|| a.strip_prefix("--output="))
        }
    })
}

/// Keep a stopped run's partial output under a timestamped name.
pub fn preserve_partial_output(args: &[String]) -> Option<String> {
    let out = extract_output_path(args)?;
    std::fs::metadata(out).ok().filter(|m| m.is_file() && m.len() > 0)?;
    let backup = format!("{out}.partial-{}", crate::util::now_stamp("%Y%m%d-%H%M%S"));
    std::fs::rename(out, &backup).ok()?;
    Some(backup)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sh(script: &str) -> Vec<String> {
        vec!["sh".into(), "-c".into(), script.into()]
    }

    #[cfg(unix)]
    #[test]
    fn streams_lines_and_reports_exit_codes() {
        let mut lines = Vec::new();
        let exit = stream(&sh("printf 'a\\rb\\n'; echo err >&2; exit 2"), &StreamOptions::default(), &mut |l| {
            lines.push(l.to_string())
        });
        assert_eq!(exit, Exit::Failed(2));
        assert!(lines.contains(&"a\n".to_string()) && lines.contains(&"err\n".to_string()));
    }

    #[cfg(unix)]
    #[test]
    fn cancel_terminates_or_writes_the_stop_file() {
        let control = RunControl::new();
        control.cancel();
        let opts = StreamOptions { control: Some(&control), ..Default::default() };
        assert_eq!(stream(&sh("exec sleep 30"), &opts, &mut |_| {}), Exit::Cancelled);

        let dir = tempfile::tempdir().unwrap();
        let stop = dir.path().join("stop");
        let script = format!("while [ ! -e {} ]; do sleep 0.1; done; exit 3", stop.display());
        let opts = StreamOptions { control: Some(&control), stop_file: Some(&stop), ..Default::default() };
        assert_eq!(stream(&sh(&script), &opts, &mut |_| {}), Exit::Stopped);
        assert!(!stop.exists());
    }

    #[test]
    fn finds_the_output_argument() {
        let args: Vec<String> = ["-i", "a", "--output=b"].iter().map(|s| s.to_string()).collect();
        assert_eq!(extract_output_path(&args), Some("b"));
    }

    #[test]
    fn progress_bar_redraws_are_thinned() {
        let (mut bars, start) = (BarFilter::default(), Instant::now());
        let bar = " Optimizing:  63%|###   | 2505/4000\n";
        assert!(bars.keep(bar, start));
        assert!(!bars.keep(bar, start + Duration::from_millis(500)));
        assert!(bars.keep(bar, start + BAR_INTERVAL));
        assert!(!bars.keep("                    \n", start));
        assert!(bars.keep("\n", start) && bars.keep("(1/5) Processing\n", start));
        assert!(bars.keep("100%|######| 4000/4000\n", start + BAR_INTERVAL));
    }
}
