//! Edit a GGUF file's metadata (and tensor names) into a new file. Tensor
//! payloads are copied byte for byte from the mapped source.

use super::{inspect::value_text, GgufFile, GgufWriter, Value, ValueType};
use serde_json::Value as Json;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Arrays longer than this are read-only (tokenizer lists aren't hand-edited).
pub const ARRAY_EDIT_LIMIT: usize = 64;

/// Parse a text field into a typed scalar.
pub fn parse_scalar(vtype: ValueType, text: &str) -> anyhow::Result<Value> {
    use ValueType as T;
    if vtype == T::String {
        return Ok(Value::str(text));
    }
    let t = text.trim();
    let fail = |why: String| anyhow::anyhow!("{}: can't parse {t:?} ({why})", vtype.name());
    macro_rules! num {
        ($variant:ident, $ty:ty) => {
            Value::$variant(t.parse::<$ty>().map_err(|e| fail(e.to_string()))?)
        };
    }
    Ok(match vtype {
        T::U8 => num!(U8, u8),
        T::I8 => num!(I8, i8),
        T::U16 => num!(U16, u16),
        T::I16 => num!(I16, i16),
        T::U32 => num!(U32, u32),
        T::I32 => num!(I32, i32),
        T::U64 => num!(U64, u64),
        T::I64 => num!(I64, i64),
        T::F32 => num!(F32, f32),
        T::F64 => num!(F64, f64),
        T::Bool => match t.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Value::Bool(true),
            "false" | "0" | "no" | "off" => Value::Bool(false),
            _ => return Err(fail("expected true/false".into())),
        },
        T::String | T::Array => return Err(fail("not a scalar type".into())),
    })
}

/// Coerce a JSON list into an array of `sub_type`.
pub fn parse_array(sub_type: ValueType, json: &Json) -> anyhow::Result<Value> {
    let items = json.as_array().ok_or_else(|| anyhow::anyhow!("Array value must be a JSON list, e.g. [1, 2, 3]"))?;
    let values = items
        .iter()
        .map(|item| match item {
            Json::String(s) => parse_scalar(sub_type, s),
            Json::Bool(b) if sub_type == ValueType::Bool => Ok(Value::Bool(*b)),
            other => parse_scalar(sub_type, &other.to_string()),
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(Value::Array(sub_type, values))
}

/// A UI edit: `vtype` is a GGUF type name or "ARRAY[SUB]".
pub fn parse_value(vtype: &str, text: &str) -> anyhow::Result<Value> {
    let by_name = |n: &str| {
        (0..13u32)
            .filter_map(ValueType::from_id)
            .find(|t| t.name() == n)
            .ok_or_else(|| anyhow::anyhow!("Unknown type {n:?}"))
    };
    match vtype.strip_prefix("ARRAY[").and_then(|s| s.strip_suffix(']')) {
        Some(sub) => parse_array(by_name(sub)?, &serde_json::from_str(text)?),
        None => parse_scalar(by_name(vtype)?, text),
    }
}

/// One metadata entry as the editor shows it.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Row {
    pub key: String,
    pub vtype: String,
    pub value: String,
    pub editable: bool,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Loaded {
    pub architecture: String,
    pub rows: Vec<Row>,
    pub tensors: Vec<String>,
    pub total_bytes: u64,
}

pub fn load_for_edit(path: &Path) -> anyhow::Result<Loaded> {
    anyhow::ensure!(path.is_file(), "File not found: {}", path.display());
    let file = GgufFile::open(path).map_err(|e| anyhow::anyhow!("Not a readable GGUF: {e}"))?;
    let rows = file
        .fields
        .iter()
        .map(|(key, value)| {
            let (vtype, text, editable) = match value {
                Value::Array(t, items) if items.len() <= ARRAY_EDIT_LIMIT => {
                    let list: Vec<Json> = items
                        .iter()
                        .map(|v| match v {
                            Value::String(b) => Json::from(String::from_utf8_lossy(b).into_owned()),
                            Value::Bool(b) => Json::from(*b),
                            Value::F32(_) | Value::F64(_) => Json::from(v.as_f64()),
                            Value::U64(u) => Json::from(*u),
                            other => Json::from(other.as_i64()),
                        })
                        .collect();
                    (format!("ARRAY[{}]", t.name()), Json::from(list).to_string(), t != &ValueType::Array)
                }
                Value::Array(t, _) => (format!("ARRAY[{}]", t.name()), value_text(value, 2000), false),
                Value::U64(u) => (value.value_type().name().into(), u.to_string(), true),
                _ => (value.value_type().name().into(), value_text(value, usize::MAX), true),
            };
            Row { key: key.clone(), vtype, value: text, editable }
        })
        .collect();
    Ok(Loaded {
        architecture: file.architecture().unwrap_or_else(|| "unknown".into()),
        rows,
        tensors: file.tensors.iter().map(|t| t.name.clone()).collect(),
        total_bytes: file.tensors.iter().map(|t| t.nbytes).sum(),
    })
}

#[derive(Debug, Default)]
pub struct Edits {
    pub set: Vec<(String, Value)>,
    pub delete: HashSet<String>,
    pub renames: HashMap<String, String>,
    pub drop_tensors: HashSet<String>,
}

#[derive(Debug, serde::Serialize)]
pub struct EditStats {
    pub architecture: String,
    pub n_kv: usize,
    pub n_tensors: usize,
    pub bytes_copied: u64,
}

pub fn save_edited(src: &Path, dst: &Path, edits: &Edits) -> anyhow::Result<EditStats> {
    anyhow::ensure!(src.is_file(), "Source not found: {}", src.display());
    let same = dst == src || matches!((dst.canonicalize(), src.canonicalize()), (Ok(a), Ok(b)) if a == b);
    anyhow::ensure!(!same, "Output must differ from the input file.");
    let file = GgufFile::open(src)?;
    for old in edits.renames.keys() {
        anyhow::ensure!(file.tensor(old).is_some(), "Can't rename {old:?} - no such tensor.");
    }
    for name in &edits.drop_tensors {
        anyhow::ensure!(file.tensor(name).is_some(), "Can't drop {name:?} - no such tensor.");
    }
    anyhow::ensure!(
        !(edits.set.is_empty() && edits.delete.is_empty() && edits.renames.is_empty() && edits.drop_tensors.is_empty()),
        "Nothing to change - no edits requested."
    );
    if let Some((_, v)) = edits.set.iter().find(|(k, _)| k == "general.architecture") {
        anyhow::ensure!(v.value_type() == ValueType::String, "general.architecture must be a STRING value.");
    }

    let mut writer = GgufWriter::empty();
    let mut architecture = "unknown".to_string();
    let kept = file.fields.iter().filter(|(k, _)| !edits.delete.contains(k));
    for (key, value) in kept {
        writer.set(key, value.clone());
    }
    for (key, value) in &edits.set {
        if !edits.delete.contains(key) || key == "general.architecture" {
            writer.set(key, value.clone());
        }
    }
    let mut n_kv = 0;
    for (key, value) in writer.fields() {
        if key == "general.architecture" {
            architecture = value.as_str().map(|s| s.into_owned()).unwrap_or(architecture);
        } else {
            n_kv += 1;
        }
    }

    let (mut n_tensors, mut bytes_copied) = (0, 0);
    for t in &file.tensors {
        if edits.drop_tensors.contains(&t.name) {
            continue;
        }
        let name = edits.renames.get(&t.name).unwrap_or(&t.name);
        writer.add_tensor(name, t.shape.clone(), t.ttype, file.mapped(t))?;
        n_tensors += 1;
        bytes_copied += t.nbytes;
    }
    writer.write(dst)?;
    Ok(EditStats { architecture, n_kv, n_tensors, bytes_copied })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, TensorData};

    #[test]
    fn edits_are_applied_and_data_is_copied() {
        let dir = tempfile::tempdir().unwrap();
        let (src, dst) = (dir.path().join("a.gguf"), dir.path().join("b.gguf"));
        let mut w = GgufWriter::new("wan");
        w.set("x.n", Value::U32(1));
        w.set("x.gone", Value::Bool(true));
        w.add_tensor("a", vec![4], GgmlType::F32, TensorData::Owned(vec![1; 16])).unwrap();
        w.add_tensor("b", vec![4], GgmlType::F32, TensorData::Owned(vec![2; 16])).unwrap();
        w.write(&src).unwrap();

        let edits = Edits {
            set: vec![
                ("x.n".into(), parse_value("UINT32", "7").unwrap()),
                ("x.list".into(), parse_value("ARRAY[INT32]", "[1,-2]").unwrap()),
            ],
            delete: HashSet::from(["x.gone".to_string()]),
            renames: HashMap::from([("b".to_string(), "c".to_string())]),
            drop_tensors: HashSet::from(["a".to_string()]),
        };
        let stats = save_edited(&src, &dst, &edits).unwrap();
        assert_eq!((stats.n_kv, stats.n_tensors, stats.architecture.as_str()), (2, 1, "wan"));
        let r = GgufFile::open(&dst).unwrap();
        assert_eq!(r.get("x.n"), Some(&Value::U32(7)));
        assert!(r.get("x.gone").is_none());
        assert_eq!(r.data(r.tensor("c").unwrap()), &[2; 16]);
        let shown = load_for_edit(&dst).unwrap();
        assert_eq!(shown.rows.iter().find(|r| r.key == "x.list").unwrap().value, "[1,-2]");
        assert!(crate::gguf::inspect::inspect_markdown(&dst).unwrap().contains("**Architecture:** `wan`"));
        assert!(parse_value("UINT8", "256").is_err());
        assert!(save_edited(&src, &src, &edits).is_err());
    }
}
