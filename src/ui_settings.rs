//! Persistent UI settings (`<app_dir>/ui_settings.json`).

use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

pub fn settings_path(app_dir: &Path) -> PathBuf {
    app_dir.join("ui_settings.json")
}

/// All saved settings; empty on a missing or corrupt file.
pub fn load_settings(app_dir: &Path) -> Map<String, Value> {
    std::fs::read(settings_path(app_dir))
        .ok()
        .and_then(|raw| serde_json::from_slice(&raw).ok())
        .unwrap_or_default()
}

pub fn set_setting(app_dir: &Path, key: &str, value: Value) -> anyhow::Result<()> {
    let mut settings = load_settings(app_dir);
    settings.insert(key.to_string(), value);
    let sorted: std::collections::BTreeMap<_, _> = settings.into_iter().collect();
    crate::util::atomic_write(&settings_path(app_dir), &serde_json::to_vec_pretty(&sorted)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_corrupt_file() {
        let d = tempfile::tempdir().unwrap();
        set_setting(d.path(), "a", true.into()).unwrap();
        assert_eq!(load_settings(d.path())["a"], Value::Bool(true));
        std::fs::write(settings_path(d.path()), "{broken").unwrap();
        assert!(load_settings(d.path()).is_empty());
    }
}
