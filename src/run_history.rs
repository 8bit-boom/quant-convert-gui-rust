//! Persistent run history (`<app_dir>/run_history.json`), newest last.

use crate::util::{atomic_write, file_name, now_stamp};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::path::Path;

pub const DEFAULT_KEEP: usize = 200;
pub const HEADERS: [&str; 9] =
    ["When", "Input", "Output", "Size GB", "Wall s", "Loop s", "Tensors", "Resumed", "vs previous"];

pub type Entry = Map<String, Value>;

/// Missing or corrupt file => empty.
pub fn load(path: &Path) -> Vec<Entry> {
    std::fs::read(path).ok().and_then(|raw| serde_json::from_slice(&raw).ok()).unwrap_or_default()
}

pub fn record(path: &Path, mut entry: Entry, keep: usize) -> anyhow::Result<Vec<Entry>> {
    let mut entries = load(path);
    entry.entry("timestamp").or_insert_with(|| now_stamp("%Y-%m-%d %H:%M:%S").into());
    entries.push(entry);
    let drop = entries.len().saturating_sub(keep);
    entries.drain(..drop);
    atomic_write(path, &serde_json::to_vec_pretty(&entries)?)?;
    Ok(entries)
}

fn text<'a>(e: &'a Entry, key: &str) -> &'a str {
    e.get(key).and_then(Value::as_str).unwrap_or("")
}

/// The most recent recorded run for `key`, excluding the one stamped `before`.
pub fn previous<'a>(entries: &'a [Entry], key: &str, before: Option<&str>) -> Option<&'a Entry> {
    entries.iter().rev().find(|e| text(e, "key") == key && before.is_none_or(|b| text(e, "timestamp") != b))
}

/// '[loop]' line comparing this run's optimizer phase to `prev`'s.
pub fn comparison_line(prev: &Entry, current_loop: &Map<String, Value>) -> Option<String> {
    let prev_s = prev.get("loop")?.get("total_seconds")?.as_f64()?;
    // a run without an optimizer loop (simple rounding) recorded 0 s: nothing to compare with
    if prev_s <= 0.0 {
        return None;
    }
    if current_loop.get("tensor_count").and_then(Value::as_f64).unwrap_or(0.0) == 0.0 {
        return None;
    }
    let cur = current_loop.get("total_seconds")?.as_f64()?;
    let stamp = prev.get("timestamp").and_then(Value::as_str).unwrap_or("unknown time");
    let ratio = prev_s / cur.max(1e-9);
    let verdict = if ratio >= 1.05 {
        format!("~{ratio:.2}× faster")
    } else if ratio <= 0.95 {
        format!("~{:.2}× slower", 1.0 / ratio.max(1e-9))
    } else {
        "about the same".to_string()
    };
    Some(format!("[loop] vs run {stamp}: optimizer phase {cur:.1}s vs {prev_s:.1}s — {verdict}"))
}

/// Table rows, newest first, each compared with the previous run of the same key.
pub fn rows(entries: &[Entry]) -> Vec<Vec<Value>> {
    let mut prev_by_key: HashMap<&str, &Entry> = HashMap::new();
    let mut rendered = Vec::new();
    for e in entries {
        let key = text(e, "key");
        rendered.push((e, prev_by_key.get(key).copied()));
        prev_by_key.insert(key, e);
    }
    let empty = Map::new();
    let get = |e: &Entry, k: &str| match e.get(k) {
        Some(Value::Null) | None => Value::from(""),
        Some(v) => v.clone(),
    };
    rendered
        .into_iter()
        .rev()
        .map(|(e, prev)| {
            let lp = e.get("loop").and_then(Value::as_object).unwrap_or(&empty);
            let cmp = prev
                .and_then(|p| comparison_line(p, lp))
                .and_then(|l| l.rsplit('—').next().map(|s| s.trim().to_string()))
                .unwrap_or_default();
            let size = e
                .get("output_bytes")
                .and_then(Value::as_f64)
                .filter(|b| *b > 0.0)
                .map(|b| Value::from((b / 1e7).round() / 100.0))
                .unwrap_or_else(|| "".into());
            let name = |k: &str| {
                let raw = text(e, k);
                let n = file_name(raw);
                Value::from(if n.is_empty() { raw.to_string() } else { n })
            };
            let resumed = e.get("resumed").and_then(Value::as_bool).unwrap_or(false);
            vec![
                get(e, "timestamp"),
                name("input"),
                name("output"),
                size,
                get(e, "duration_s"),
                get(lp, "total_seconds"),
                get(lp, "tensor_count"),
                if resumed { "yes" } else { "" }.into(),
                cmp.into(),
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn entry(key: &str, secs: f64, stamp: &str) -> Entry {
        json!({"key": key, "timestamp": stamp, "output_bytes": 2.5e9,
               "loop": {"total_seconds": secs, "tensor_count": 3}})
        .as_object()
        .unwrap()
        .clone()
    }

    #[test]
    fn trims_and_compares() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("h.json");
        record(&p, entry("k", 20.0, "t1"), 2).unwrap();
        record(&p, entry("k", 10.0, "t2"), 2).unwrap();
        let all = record(&p, entry("other", 1.0, "t3"), 2).unwrap();
        assert_eq!(all.len(), 2);
        let all = vec![entry("k", 20.0, "t1"), entry("k", 10.0, "t2")];
        assert_eq!(previous(&all, "k", Some("t2")).unwrap()["timestamp"], "t1");
        let r = rows(&all);
        assert_eq!(r[0][8], "~2.00× faster");
        assert_eq!(r[0][3], 2.5);
    }

    #[test]
    fn no_verdict_against_a_run_without_a_loop() {
        let current = json!({"total_seconds": 8.5, "tensor_count": 3});
        assert_eq!(comparison_line(&entry("k", 0.0, "t"), current.as_object().unwrap()), None);
    }
}
