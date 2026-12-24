//! The web application: shared state, background jobs and form values. The
//! handlers in the submodules run on their own threads and report through a
//! [`Job`] that the browser polls.

pub mod convert;
pub mod llm;
mod rounding;
pub mod server;
pub mod tools;

use crate::model_card::{write_card, CardInfo};
use crate::run_control::RunControl;
use crate::util::{file_name, now_stamp};
use crate::{checkpoints, llamacpp, run_history, ui_settings};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Log text kept per job; older output is dropped from the front.
const LOG_LIMIT: usize = 2 << 20;

pub struct Dirs {
    pub app: PathBuf,
    pub downloads: PathBuf,
    pub converted: PathBuf,
    pub checkpoints: PathBuf,
    pub history: PathBuf,
    pub llamacpp: PathBuf,
    pub llm_models: PathBuf,
    pub merged: PathBuf,
    pub image_models: PathBuf,
    pub imatrix_downloads: PathBuf,
}

impl Dirs {
    pub fn new(app: PathBuf) -> Self {
        Self {
            downloads: app.join("downloads"),
            converted: app.join("converted"),
            checkpoints: checkpoints::checkpoint_root(&app),
            history: app.join("run_history.json"),
            llamacpp: app.join("llama.cpp"),
            llm_models: app.join("llm_models"),
            merged: app.join("merged"),
            image_models: app.join("image_models"),
            imatrix_downloads: app.join("imatrix_downloads"),
            app,
        }
    }
}

/// The result of the last quant sweep, for "tune the winner".
#[derive(Clone)]
pub struct Sweep {
    pub model: String,
    pub imatrix: String,
    pub winner: String,
    pub family: &'static str,
}

pub struct App {
    pub dirs: Dirs,
    jobs: Mutex<HashMap<u64, Arc<Job>>>,
    next_id: AtomicU64,
    /// files a job produced; only these can be downloaded through the browser
    downloadable: Mutex<HashSet<PathBuf>>,
    pub last_sweep: Mutex<Option<Sweep>>,
}

#[derive(Default)]
struct JobState {
    log: String,
    /// bytes already dropped from the front of `log`
    dropped: usize,
    progress: Option<(f64, String)>,
    result: Option<PathBuf>,
    /// form fields the browser should fill in
    fill: Map<String, Value>,
    done: bool,
}

pub struct Job {
    pub id: u64,
    /// one job runs per lane ("convert", "llm", ...)
    pub lane: &'static str,
    pub control: Arc<RunControl>,
    state: Mutex<JobState>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // a panic in one job must not take the server down with it
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Job {
    pub fn log(&self, text: impl AsRef<str>) {
        let mut s = lock(&self.state);
        s.log.push_str(text.as_ref());
        if s.log.len() > LOG_LIMIT {
            let mut cut = s.log.len() - LOG_LIMIT / 2;
            while !s.log.is_char_boundary(cut) {
                cut += 1;
            }
            s.log.drain(..cut);
            s.dropped += cut;
        }
    }
    pub fn line(&self, text: impl AsRef<str>) {
        self.log(format!("{}\n", text.as_ref()));
    }
    pub fn log_len(&self) -> usize {
        let s = lock(&self.state);
        s.dropped + s.log.len()
    }
    /// The log written since `mark` (a value from [`Job::log_len`]).
    pub fn log_since(&self, mark: usize) -> String {
        let s = lock(&self.state);
        let mut at = mark.saturating_sub(s.dropped).min(s.log.len());
        while !s.log.is_char_boundary(at) {
            at += 1;
        }
        s.log[at..].to_string()
    }
    pub fn progress(&self, done: u64, total: u64, what: impl Into<String>) {
        let fraction = if total == 0 { 0.0 } else { (done as f64 / total as f64).clamp(0.0, 1.0) };
        lock(&self.state).progress = Some((fraction, what.into()));
    }
    pub fn fill(&self, field: &str, value: impl Into<Value>) {
        lock(&self.state).fill.insert(field.into(), value.into());
    }
    pub fn stopped(&self) -> bool {
        self.control.is_cancelled()
    }
    pub fn is_done(&self) -> bool {
        lock(&self.state).done
    }

    /// Everything the browser needs; `from` is the log position it already has.
    pub fn snapshot(&self, from: usize) -> Value {
        let log = self.log_since(from);
        let s = lock(&self.state);
        json!({
            "id": self.id,
            "lane": self.lane,
            "log": log,
            "next": s.dropped + s.log.len(),
            "progress": s.progress.as_ref().map(|(f, d)| json!({"fraction": f, "text": d})),
            "result": s.result,
            "fill": s.fill,
            "paused": self.control.is_paused(),
            "done": s.done,
        })
    }
}

impl App {
    pub fn new(app_dir: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            dirs: Dirs::new(app_dir),
            jobs: Mutex::default(),
            next_id: AtomicU64::new(1),
            downloadable: Mutex::default(),
            last_sweep: Mutex::default(),
        })
    }

    /// Start `work` on its own thread. Only one job per lane runs at a time.
    pub fn spawn(
        self: &Arc<Self>,
        lane: &'static str,
        work: impl FnOnce(&App, &Job) -> Result<(), String> + Send + 'static,
    ) -> Result<u64, String> {
        let job = {
            let mut jobs = lock(&self.jobs);
            if jobs.values().any(|j| j.lane == lane && !j.is_done()) {
                return Err("Another task of this kind is still running - stop it or wait for it to finish.".into());
            }
            // keep finished jobs of other lanes, drop this lane's old one
            jobs.retain(|_, j| j.lane != lane);
            let job = Arc::new(Job {
                id: self.next_id.fetch_add(1, Ordering::SeqCst),
                lane,
                control: RunControl::new(),
                state: Mutex::default(),
            });
            jobs.insert(job.id, job.clone());
            job
        };
        let id = job.id;
        let app = self.clone();
        std::thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&app, &job)));
            match outcome {
                Ok(Ok(())) => {}
                Ok(Err(message)) => job.line(format!("\n❌ {message}")),
                Err(_) => job.line("\n❌ internal error - the task stopped unexpectedly (see the terminal)"),
            }
            lock(&job.state).done = true;
        });
        Ok(id)
    }

    pub fn job(&self, id: u64) -> Option<Arc<Job>> {
        lock(&self.jobs).get(&id).cloned()
    }

    /// The running job of each lane, so a reloaded page can reattach.
    pub fn running(&self) -> Vec<(u64, &'static str)> {
        lock(&self.jobs).values().filter(|j| !j.is_done()).map(|j| (j.id, j.lane)).collect()
    }

    /// Offer `path` as the job's downloadable result.
    pub fn result(&self, job: &Job, path: &Path) {
        lock(&self.downloadable).insert(path.to_path_buf());
        lock(&job.state).result = Some(path.to_path_buf());
    }

    pub fn may_download(&self, path: &Path) -> bool {
        lock(&self.downloadable).contains(path)
    }

    /// A typed output name: bare names land in converted/, paths are kept.
    pub fn output_path(&self, name: &str, default: &str) -> String {
        let name = name.trim();
        if name.is_empty() {
            return self.dirs.converted.join(default).to_string_lossy().into_owned();
        }
        if Path::new(name).is_absolute() || name.contains(['/', std::path::MAIN_SEPARATOR]) {
            name.to_string()
        } else {
            self.dirs.converted.join(name).to_string_lossy().into_owned()
        }
    }

    pub fn card_enabled(&self) -> bool {
        ui_settings::load_settings(&self.dirs.app).get("write_model_card").and_then(Value::as_bool).unwrap_or(true)
    }

    /// Write the Hugging Face model card next to a finished output. A card
    /// never fails a finished conversion.
    pub fn write_model_card(&self, form: &Form, job: &Job, info: CardInfo) {
        if !self.card_enabled() {
            return;
        }
        let info = CardInfo { base_model: form.s("card_base"), ..info };
        match write_card(&info) {
            Ok(path) => job.log(format!(
                "📝 Hugging Face model card: {}\n   (copy it to README.md in your Hugging Face repo)\n",
                path.display()
            )),
            Err(e) => job.line(format!("(Hugging Face model card not written: {e})")),
        }
    }

    /// Persist the run and print how it compares with the last one like it.
    #[allow(clippy::too_many_arguments)]
    pub fn record_history(
        &self,
        job: &Job,
        input: &str,
        output: &str,
        command: &str,
        loop_stats: Value,
        resumed: bool,
        seconds: f64,
    ) {
        let stamp = now_stamp("%Y-%m-%d %H:%M:%S");
        let target = if output.is_empty() { input } else { output };
        let key =
            std::fs::canonicalize(target).map_or_else(|_| target.to_string(), |p| p.to_string_lossy().into_owned());
        let bytes = std::fs::metadata(output).ok().map(|m| m.len());
        let entry = json!({
            "timestamp": stamp, "key": key, "input": input, "output": output, "command": command,
            "resumed": resumed, "loop": loop_stats, "duration_s": (seconds * 10.0).round() / 10.0,
            "output_bytes": bytes,
        });
        let Value::Object(entry) = entry else { return };
        let Ok(entries) = run_history::record(&self.dirs.history, entry, run_history::DEFAULT_KEEP) else { return };
        let line = run_history::previous(&entries, &key, Some(&stamp)).and_then(|prev| {
            let current = entries.last()?.get("loop")?.as_object()?;
            run_history::comparison_line(prev, current)
        });
        if let Some(line) = line {
            job.line(line);
        }
    }

    pub fn llamacpp_ready(&self) -> (bool, bool) {
        (
            llamacpp::quantize_binary(&self.dirs.llamacpp).is_some(),
            llamacpp::imatrix_binary(&self.dirs.llamacpp).is_some(),
        )
    }
}

/// The values of the page's inputs, by their `name`.
#[derive(Clone, Default)]
pub struct Form(pub Map<String, Value>);

impl Form {
    /// Trimmed text (numbers are formatted).
    pub fn s(&self, key: &str) -> String {
        match self.0.get(key) {
            Some(Value::String(s)) => s.trim().to_string(),
            Some(Value::Number(n)) => n.to_string(),
            _ => String::new(),
        }
    }
    /// Text with any surrounding quotes removed, as pasted from a file manager.
    pub fn path(&self, key: &str) -> String {
        self.s(key).trim_matches(['"', '\'']).to_string()
    }
    pub fn b(&self, key: &str, default: bool) -> bool {
        self.0.get(key).and_then(Value::as_bool).unwrap_or(default)
    }
    pub fn f(&self, key: &str) -> Option<f64> {
        match self.0.get(key)? {
            Value::Number(n) => n.as_f64(),
            Value::String(s) => s.trim().parse().ok(),
            _ => None,
        }
        .filter(|v: &f64| v.is_finite())
    }
    pub fn i(&self, key: &str, default: i64) -> i64 {
        self.f(key).map_or(default, |v| v as i64)
    }
    /// Text, or `default` when blank.
    pub fn or(&self, key: &str, default: &str) -> String {
        Some(self.s(key)).filter(|s| !s.is_empty()).unwrap_or_else(|| default.to_string())
    }
    /// None when blank or "none".
    pub fn opt(&self, key: &str) -> Option<String> {
        Some(self.s(key)).filter(|s| !s.is_empty() && s != "none")
    }
    pub fn set(&mut self, key: &str, value: impl Into<Value>) {
        self.0.insert(key.into(), value.into());
    }
    /// The non-empty lines of a text box.
    pub fn lines(&self, key: &str) -> Vec<String> {
        self.s(key).lines().map(|l| l.trim().trim_matches('"').to_string()).filter(|l| !l.is_empty()).collect()
    }
}

/// Newest non-empty file in `dir` whose name `keep` accepts.
pub fn newest_file(dir: &Path, keep: impl Fn(&str) -> bool) -> Option<PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .filter_map(|e| {
            let meta = e.metadata().ok()?;
            let path = e.path();
            (meta.is_file() && meta.len() > 0 && keep(&file_name(&path).to_lowercase()))
                .then(|| meta.modified().ok().map(|t| (t, path)))?
        })
        .max_by_key(|(t, _)| *t)
        .map(|(_, p)| p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_names() {
        let app = App::new(PathBuf::from("/app"));
        // compared as paths: the separator differs on Windows
        let out = |name| PathBuf::from(app.output_path(name, "d.gguf"));
        assert_eq!(out(""), Path::new("/app/converted/d.gguf"));
        assert_eq!(out("x.gguf"), Path::new("/app/converted/x.gguf"));
        assert_eq!(out("/tmp/x.gguf"), Path::new("/tmp/x.gguf"));
        assert_eq!(out("sub/x.gguf"), Path::new("sub/x.gguf"));
    }

    #[test]
    fn one_job_per_lane_and_logs_by_offset() {
        let app = App::new(PathBuf::from("/app"));
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let id = app
            .spawn("convert", move |_, job| {
                job.line("héllo");
                rx.recv().ok();
                Err("boom".into())
            })
            .unwrap();
        assert!(app.spawn("convert", |_, _| Ok(())).is_err());
        assert!(app.spawn("llm", |_, _| Ok(())).is_ok());
        tx.send(()).unwrap();
        let job = app.job(id).unwrap();
        while !job.is_done() {
            std::thread::yield_now();
        }
        let first = job.snapshot(0);
        assert_eq!(first["log"], "héllo\n\n❌ boom\n");
        assert_eq!(job.snapshot(first["next"].as_u64().unwrap() as usize)["log"], "");
        assert!(app.spawn("convert", |_, _| Ok(())).is_ok());
    }
}
