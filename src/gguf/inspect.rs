//! Read-only GGUF inspector: structure, type histogram, bpw, biggest tensors.

use super::{types::file_type_name, GgufFile, Value};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Default)]
struct TypeStats {
    count: u64,
    bytes: u64,
    params: u64,
}

/// A value as display text, cut off after `limit` characters.
pub fn value_text(value: &Value, limit: usize) -> String {
    let text = match value {
        Value::String(b) => String::from_utf8_lossy(b).into_owned(),
        Value::Bool(v) => if *v { "True" } else { "False" }.to_string(),
        Value::F32(v) => format!("{v:?}"),
        Value::F64(v) => format!("{v:?}"),
        Value::Array(t, items) => {
            let shown: Vec<String> = items.iter().take(8).map(|v| value_text(v, 40)).collect();
            let more = if items.len() > 8 { ", ..." } else { "" };
            format!("[{} x {}] [{}{more}]", t.name(), items.len(), shown.join(", "))
        }
        other => other.as_i64().map_or_else(|| format!("{:.0}", other.as_f64().unwrap_or(0.0)), |v| v.to_string()),
    };
    match text.char_indices().nth(limit) {
        Some((i, _)) => text[..i].to_string(),
        None => text,
    }
}

fn gb(n: u64) -> String {
    format!("{:.2} GB", n as f64 / 1e9)
}

pub fn inspect_markdown(path: &Path) -> anyhow::Result<String> {
    let file = GgufFile::open(path)?;
    let file_size = std::fs::metadata(path)?.len();
    let arch = file.architecture().unwrap_or_default();
    let file_type = file
        .get("general.file_type")
        .and_then(Value::as_i64)
        .map(|id| u32::try_from(id).ok().and_then(file_type_name).unwrap_or_else(|| id.to_string()))
        .unwrap_or_default();

    let mut per_type: Vec<(&str, TypeStats)> = Vec::new();
    let (mut total_bytes, mut total_params) = (0u64, 0u64);
    for t in &file.tensors {
        let name = t.ttype.name();
        let slot = match per_type.iter().position(|(n, _)| *n == name) {
            Some(i) => i,
            None => {
                per_type.push((name, TypeStats::default()));
                per_type.len() - 1
            }
        };
        let e = &mut per_type[slot].1;
        e.count += 1;
        e.bytes += t.nbytes;
        e.params += t.elements();
        total_bytes += t.nbytes;
        total_params += t.elements();
    }
    per_type.sort_by(|a, b| b.1.bytes.cmp(&a.1.bytes));
    let mut biggest: Vec<_> = file.tensors.iter().collect();
    biggest.sort_by(|a, b| b.nbytes.cmp(&a.nbytes));

    let bpw = if total_params > 0 { total_bytes as f64 * 8.0 / total_params as f64 } else { 0.0 };
    let or_none = |s: &str| if s.is_empty() { "(none)".to_string() } else { s.to_string() };
    let mut lines = vec![
        format!("## {}", crate::util::file_name(path)),
        String::new(),
        format!("- **Architecture:** `{}`", or_none(&arch)),
        format!("- **File type:** `{}`", or_none(&file_type)),
        format!("- **File size:** {}", gb(file_size)),
        format!("- **Tensors:** {}", file.tensors.len()),
        format!("- **Tensor payload:** {}", gb(total_bytes)),
        format!("- **Params:** {:.2} B", total_params as f64 / 1e9),
        format!("- **Bits per weight:** {bpw:.3}"),
        String::new(),
        "### Type histogram".into(),
        String::new(),
        "| Type | Tensors | Payload | Params | bpw |".into(),
        "|---|---|---|---|---|".into(),
    ];
    for (name, e) in &per_type {
        let bpw = if e.params > 0 { e.bytes as f64 * 8.0 / e.params as f64 } else { 0.0 };
        lines.push(format!("| {name} | {} | {} | {:.0} M | {bpw:.2} |", e.count, gb(e.bytes), e.params as f64 / 1e6));
    }
    lines.extend(["", "### Biggest tensors", "", "| Tensor | Type | Shape | Size |", "|---|---|---|---|"].map(String::from));
    for t in biggest.iter().take(10) {
        // gguf order (innermost first), as llama.cpp tools print it
        let shape: Vec<u64> = t.shape.iter().rev().copied().collect();
        lines.push(format!("| {} | {} | {shape:?} | {} |", t.name, t.ttype.name(), gb(t.nbytes)));
    }
    let metadata: BTreeMap<&str, &Value> = file
        .fields
        .iter()
        .filter(|(k, _)| !k.starts_with("general."))
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    if !metadata.is_empty() {
        lines.extend(["", "### Metadata", ""].map(String::from));
        lines.extend(metadata.iter().map(|(k, v)| format!("- `{k}`: {}", value_text(v, 200))));
    }
    Ok(lines.join("\n"))
}
