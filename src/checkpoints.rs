//! On-disk checkpoints for pause / stop-&-save / resume of conversions.
//!
//! `<app_dir>/checkpoints/<id>/checkpoint.json` plus `shards/000123*`, one
//! payload per fully processed tensor. The manifest format matches the Python
//! app's, so both can list each other's checkpoints.

use crate::util::{atomic_write, file_name, now_stamp};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const MANIFEST_NAME: &str = "checkpoint.json";
const SHARD_DIR_NAME: &str = "shards";

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Checkpoint {
    #[serde(skip)]
    pub path: PathBuf,
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub params: Map<String, Value>,
    #[serde(default)]
    pub output_path: String,
    #[serde(default)]
    pub total: usize,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub finished: bool,
    #[serde(default)]
    pub tensors: Map<String, Value>,
    /// when the manifest was last written, and whether it is behind
    #[serde(skip)]
    written: Option<Instant>,
    #[serde(skip)]
    behind: bool,
}

/// Rewriting the manifest after every tensor costs more than small tensors do.
const WRITE_EVERY: Duration = Duration::from_secs(1);

/// Stopping or failing a run drops the checkpoint, which saves what is left.
impl Drop for Checkpoint {
    fn drop(&mut self) {
        // not if it was deleted meanwhile
        if self.behind && self.path.is_dir() {
            if let Err(e) = self.write() {
                eprintln!("couldn't save the checkpoint: {e}");
            }
        }
    }
}

impl Checkpoint {
    pub fn completed_count(&self) -> usize {
        self.tensors.len()
    }
    pub fn id(&self) -> String {
        file_name(&self.path)
    }
    pub fn shard_path(&self, index: usize, suffix: &str) -> PathBuf {
        self.path.join(SHARD_DIR_NAME).join(format!("{index:06}{suffix}"))
    }
    pub fn tensor_meta(&self, index: usize) -> Option<&Map<String, Value>> {
        self.tensors.get(&index.to_string())?.as_object()
    }
    fn write(&mut self) -> std::io::Result<()> {
        atomic_write(&self.path.join(MANIFEST_NAME), &serde_json::to_vec_pretty(self)?)?;
        (self.written, self.behind) = (Some(Instant::now()), false);
        Ok(())
    }
    /// The backend must have written the tensor's shard file first.
    pub fn record_tensor(&mut self, index: usize, key: &str, mut extra: Map<String, Value>) -> std::io::Result<()> {
        extra.insert("key".into(), key.into());
        self.tensors.insert(index.to_string(), Value::Object(extra));
        self.behind = true;
        if self.written.is_none_or(|t| t.elapsed() >= WRITE_EVERY) {
            self.write()?;
        }
        Ok(())
    }
    pub fn mark_finished(&mut self) -> std::io::Result<()> {
        self.finished = true;
        self.write()
    }
    pub fn set_total(&mut self, total: usize) -> std::io::Result<()> {
        if self.total != total {
            self.total = total;
            self.write()?;
        }
        Ok(())
    }
}

pub fn checkpoint_root(app_dir: &Path) -> PathBuf {
    app_dir.join("checkpoints")
}

fn read_manifest(path: &Path) -> anyhow::Result<Checkpoint> {
    let mut cp: Checkpoint = serde_json::from_slice(&std::fs::read(path.join(MANIFEST_NAME))?)?;
    cp.path = path.to_path_buf();
    Ok(cp)
}

pub fn create_checkpoint(
    root: &Path,
    backend: &str,
    params: Map<String, Value>,
    output_path: &str,
    total: usize,
) -> anyhow::Result<Checkpoint> {
    std::fs::create_dir_all(root)?;
    let stamp = now_stamp("%Y%m%d-%H%M%S");
    for _ in 0..100 {
        let ms = chrono::Local::now().timestamp_millis() % 100_000;
        let dir = root.join(format!("{backend}-{stamp}-{ms:05}"));
        if dir.exists() {
            std::thread::sleep(std::time::Duration::from_millis(10));
            continue;
        }
        std::fs::create_dir_all(dir.join(SHARD_DIR_NAME))?;
        let mut cp = Checkpoint {
            path: dir,
            version: 1,
            backend: backend.into(),
            params,
            output_path: output_path.into(),
            total,
            created_at: now_stamp("%Y-%m-%d %H:%M:%S"),
            finished: false,
            tensors: Map::new(),
            written: None,
            behind: false,
        };
        cp.write()?;
        return Ok(cp);
    }
    anyhow::bail!("Could not allocate a unique checkpoint directory")
}

pub fn load_checkpoint(root: &Path, id: &str) -> anyhow::Result<Checkpoint> {
    anyhow::ensure!(is_plain_name(id), "invalid checkpoint id {id:?}");
    read_manifest(&root.join(id))
}

fn is_plain_name(id: &str) -> bool {
    !id.is_empty() && id != "." && id != ".." && !id.contains(['/', '\\'])
}

/// Newest first; half-written checkpoint dirs are skipped.
pub fn list_checkpoints(root: &Path) -> Vec<Checkpoint> {
    let Ok(entries) = std::fs::read_dir(root) else { return Vec::new() };
    let mut out: Vec<Checkpoint> = entries.flatten().filter_map(|e| read_manifest(&e.path()).ok()).collect();
    out.sort_by(|a, b| (&b.created_at, b.id()).cmp(&(&a.created_at, a.id())));
    out
}

pub fn delete_checkpoint(root: &Path, id: &str) -> std::io::Result<()> {
    let path = root.join(id);
    if is_plain_name(id) && path.join(MANIFEST_NAME).is_file() {
        std::fs::remove_dir_all(path)?;
    }
    Ok(())
}

pub fn summary(cp: &Checkpoint) -> String {
    let raw = ["input_path", "input"]
        .iter()
        .filter_map(|k| cp.params.get(*k).and_then(Value::as_str))
        .find(|s| !s.is_empty());
    let name = raw.map(file_name).unwrap_or_else(|| "(unknown input)".into());
    let progress = if cp.backend == "ctq" {
        "session snapshot".to_string()
    } else if cp.total > 0 {
        format!("{}/{} tensors", cp.completed_count(), cp.total)
    } else {
        format!("{} tensors", cp.completed_count())
    };
    let done = if cp.finished { " · ✅ done" } else { "" };
    format!("{} · {name} · {progress} · {}{done}", cp.backend, cp.created_at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_record_list_delete() {
        let dir = tempfile::tempdir().unwrap();
        let mut params = Map::new();
        params.insert("input_path".into(), "/x/model.safetensors".into());
        let mut cp = create_checkpoint(dir.path(), "int4", params, "/x/out", 0).unwrap();
        cp.set_total(4).unwrap();
        cp.record_tensor(0, "a.weight", Map::new()).unwrap();
        drop(cp); // saves what the throttled manifest is still missing
        let cp = load_checkpoint(dir.path(), &list_checkpoints(dir.path())[0].id()).unwrap();
        let loaded = load_checkpoint(dir.path(), &cp.id()).unwrap();
        assert_eq!(loaded.completed_count(), 1);
        assert!(summary(&loaded).starts_with("int4 · model.safetensors · 1/4 tensors · "));
        assert_eq!(list_checkpoints(dir.path()).len(), 1);
        assert!(load_checkpoint(dir.path(), "..").is_err());
        delete_checkpoint(dir.path(), &cp.id()).unwrap();
        assert!(list_checkpoints(dir.path()).is_empty());
    }
}
