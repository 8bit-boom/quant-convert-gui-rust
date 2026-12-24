//! Small helpers shared by every module.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// The directory holding models/, checkpoints/, llama.cpp/ and the settings files.
/// `QUANT_GUI_HOME` wins, otherwise the current working directory.
pub fn app_dir() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        std::env::var_os("QUANT_GUI_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
    })
    .clone()
}

pub fn now_stamp(fmt: &str) -> String {
    chrono::Local::now().format(fmt).to_string()
}

pub fn file_name(path: impl AsRef<Path>) -> String {
    path.as_ref().file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

pub fn file_stem(path: impl AsRef<Path>) -> String {
    path.as_ref().file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Like `shutil.which`.
pub fn which(name: &str) -> Option<PathBuf> {
    let p = Path::new(name);
    if p.components().count() > 1 {
        return p.is_file().then(|| p.to_path_buf());
    }
    let exts: &[&str] = if cfg!(windows) { &[".exe", ".bat", ".cmd", ""] } else { &[""] };
    for dir in std::env::split_paths(&std::env::var_os("PATH")?) {
        for ext in exts {
            let candidate = dir.join(format!("{name}{ext}"));
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// The Python interpreter that runs ctq and llama.cpp's scripts:
/// The Python of the pixi environment in `dir`.
pub fn pixi_python(dir: &Path) -> PathBuf {
    let env = dir.join(".pixi").join("envs").join("default");
    env.join(if cfg!(windows) { "python.exe" } else { "bin/python" })
}

/// `QUANT_GUI_PYTHON`, else the app's pixi environment, else a `.venv` next to
/// the app (made by earlier versions), else PATH.
pub fn default_python() -> String {
    if let Ok(p) = std::env::var("QUANT_GUI_PYTHON") {
        if !p.trim().is_empty() {
            return p;
        }
    }
    let pixi = pixi_python(&app_dir());
    if pixi.is_file() {
        return pixi.to_string_lossy().into_owned();
    }
    let venv = app_dir().join(".venv").join(if cfg!(windows) { "Scripts/python.exe" } else { "bin/python" });
    if venv.is_file() {
        return venv.to_string_lossy().into_owned();
    }
    for name in if cfg!(windows) { ["python", "python3"] } else { ["python3", "python"] } {
        if let Some(p) = which(name) {
            return p.to_string_lossy().into_owned();
        }
    }
    "python".to_string()
}

pub struct Captured {
    pub success: bool,
    pub stdout: String,
    pub stderr: String,
}

/// Run a command to completion, killing it after `timeout`.
pub fn capture(cmd: &mut Command, timeout: Duration) -> std::io::Result<Captured> {
    use std::io::Read;
    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    let drain = |r: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut r) = r {
                let _ = r.read_to_end(&mut buf);
            }
            String::from_utf8_lossy(&buf).into_owned()
        })
    };
    let out = drain(child.stdout.take().map(|s| Box::new(s) as Box<dyn Read + Send>));
    let err = drain(child.stderr.take().map(|s| Box::new(s) as Box<dyn Read + Send>));
    let start = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break s;
        }
        if start.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "command timed out"));
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    Ok(Captured {
        success: status.success(),
        stdout: out.join().unwrap_or_default(),
        stderr: err.join().unwrap_or_default(),
    })
}

/// POSIX shell quoting, matching Python's `shlex.quote`.
pub fn shell_quote(s: &str) -> String {
    if s.is_empty() {
        return "''".into();
    }
    let safe = s.chars().all(|c| c.is_ascii_alphanumeric() || "@%+=:,./-_".contains(c));
    if safe {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\"'\"'"))
    }
}

/// "1.23 GB" / "456 MB" (binary units).
pub fn human_size(nbytes: u64) -> String {
    let gb = nbytes as f64 / (1u64 << 30) as f64;
    if gb >= 0.5 {
        format!("{gb:.2} GB")
    } else {
        format!("{:.0} MB", nbytes as f64 / (1u64 << 20) as f64)
    }
}

/// Write via a temp file + rename so a torn write never leaves a half file.
pub fn atomic_write(path: &Path, data: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!(".{}.{}.tmp", file_name(path), std::process::id()));
    std::fs::write(&tmp, data)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// Free bytes on the filesystem holding `path`.
pub fn free_space(path: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c.as_ptr(), &mut st) } != 0 {
            return None;
        }
        #[allow(clippy::unnecessary_cast)]
        Some(st.f_bavail as u64 * st.f_frsize as u64)
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let mut free = 0u64;
        let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) };
        (ok != 0).then_some(free)
    }
}

/// Compile a user/preset regex (Python-flavoured: lookaround allowed).
pub fn compile_regex(pattern: &str) -> anyhow::Result<fancy_regex::Regex> {
    fancy_regex::Regex::new(pattern).map_err(|e| anyhow::anyhow!("invalid regular expression {pattern:?}: {e}"))
}

pub fn re_search(re: &fancy_regex::Regex, text: &str) -> bool {
    re.is_match(text).unwrap_or(false)
}
