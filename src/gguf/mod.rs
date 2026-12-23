//! A small GGUF v2/v3 reader and writer (little-endian).

pub mod edit;
pub mod inspect;
pub mod iq;
pub mod quantize;
pub mod types;

pub use types::GgmlType;

use memmap2::Mmap;
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

pub const MAGIC: &[u8; 4] = b"GGUF";
pub const VERSION: u32 = 3;
pub const DEFAULT_ALIGNMENT: u64 = 32;
pub const QUANT_VERSION: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueType {
    U8 = 0,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    Array,
    U64,
    I64,
    F64,
}

impl ValueType {
    pub fn from_id(id: u32) -> Option<Self> {
        use ValueType::*;
        [U8, I8, U16, I16, U32, I32, F32, Bool, String, Array, U64, I64, F64].get(id as usize).copied()
    }
    /// The GGUF spec's name, as gguf-py prints it.
    pub fn name(self) -> &'static str {
        use ValueType::*;
        match self {
            U8 => "UINT8",
            I8 => "INT8",
            U16 => "UINT16",
            I16 => "INT16",
            U32 => "UINT32",
            I32 => "INT32",
            F32 => "FLOAT32",
            Bool => "BOOL",
            String => "STRING",
            Array => "ARRAY",
            U64 => "UINT64",
            I64 => "INT64",
            F64 => "FLOAT64",
        }
    }
}

/// Strings are kept as raw bytes: tokenizer vocabularies are not always UTF-8.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(Vec<u8>),
    Array(ValueType, Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn str(s: impl Into<std::string::String>) -> Value {
        Value::String(s.into().into_bytes())
    }
    pub fn value_type(&self) -> ValueType {
        match self {
            Value::U8(_) => ValueType::U8,
            Value::I8(_) => ValueType::I8,
            Value::U16(_) => ValueType::U16,
            Value::I16(_) => ValueType::I16,
            Value::U32(_) => ValueType::U32,
            Value::I32(_) => ValueType::I32,
            Value::F32(_) => ValueType::F32,
            Value::Bool(_) => ValueType::Bool,
            Value::String(_) => ValueType::String,
            Value::Array(..) => ValueType::Array,
            Value::U64(_) => ValueType::U64,
            Value::I64(_) => ValueType::I64,
            Value::F64(_) => ValueType::F64,
        }
    }
    pub fn as_str(&self) -> Option<std::borrow::Cow<'_, str>> {
        match self {
            Value::String(b) => Some(std::string::String::from_utf8_lossy(b)),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        Some(match *self {
            Value::U8(v) => v.into(),
            Value::I8(v) => v.into(),
            Value::U16(v) => v.into(),
            Value::I16(v) => v.into(),
            Value::U32(v) => v.into(),
            Value::I32(v) => v.into(),
            Value::U64(v) => i64::try_from(v).ok()?,
            Value::I64(v) => v,
            Value::Bool(v) => v.into(),
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v.into()),
            Value::F64(v) => Some(v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }

    fn write_body(&self, out: &mut Vec<u8>) {
        match self {
            Value::U8(v) => out.push(*v),
            Value::I8(v) => out.push(*v as u8),
            Value::U16(v) => out.extend(v.to_le_bytes()),
            Value::I16(v) => out.extend(v.to_le_bytes()),
            Value::U32(v) => out.extend(v.to_le_bytes()),
            Value::I32(v) => out.extend(v.to_le_bytes()),
            Value::F32(v) => out.extend(v.to_le_bytes()),
            Value::Bool(v) => out.push(*v as u8),
            Value::String(s) => write_str(out, s),
            Value::Array(t, items) => {
                out.extend((*t as u32).to_le_bytes());
                out.extend((items.len() as u64).to_le_bytes());
                for item in items {
                    item.write_body(out);
                }
            }
            Value::U64(v) => out.extend(v.to_le_bytes()),
            Value::I64(v) => out.extend(v.to_le_bytes()),
            Value::F64(v) => out.extend(v.to_le_bytes()),
        }
    }
}

fn write_str(out: &mut Vec<u8>, s: &[u8]) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend_from_slice(s);
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// numpy order (outermost first); GGUF stores it reversed.
    pub shape: Vec<u64>,
    pub ttype: GgmlType,
    pub offset: u64,
    pub nbytes: u64,
}

impl TensorInfo {
    pub fn elements(&self) -> u64 {
        self.shape.iter().product()
    }
}

pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub fields: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub data_start: u64,
    pub map: Arc<Mmap>,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|e| *e <= self.data.len());
        let end = end.ok_or_else(|| anyhow::anyhow!("truncated GGUF file"))?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> anyhow::Result<[u8; N]> {
        Ok(self.take(N)?.try_into().expect("length checked"))
    }
    fn u32(&mut self) -> anyhow::Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> anyhow::Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn string(&mut self) -> anyhow::Result<&'a [u8]> {
        let n = usize::try_from(self.u64()?)?;
        self.take(n)
    }
    fn value(&mut self, t: ValueType, depth: u8) -> anyhow::Result<Value> {
        Ok(match t {
            ValueType::U8 => Value::U8(self.arr::<1>()?[0]),
            ValueType::I8 => Value::I8(self.arr::<1>()?[0] as i8),
            ValueType::U16 => Value::U16(u16::from_le_bytes(self.arr()?)),
            ValueType::I16 => Value::I16(i16::from_le_bytes(self.arr()?)),
            ValueType::U32 => Value::U32(self.u32()?),
            ValueType::I32 => Value::I32(i32::from_le_bytes(self.arr()?)),
            ValueType::F32 => Value::F32(f32::from_le_bytes(self.arr()?)),
            ValueType::Bool => Value::Bool(self.arr::<1>()?[0] != 0),
            ValueType::String => Value::String(self.string()?.to_vec()),
            ValueType::Array => {
                anyhow::ensure!(depth < 4, "GGUF arrays are nested too deeply");
                let et = value_type(self.u32()?)?;
                let n = usize::try_from(self.u64()?)?;
                anyhow::ensure!(n <= self.data.len() - self.pos, "truncated GGUF array");
                let mut items = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    items.push(self.value(et, depth + 1)?);
                }
                Value::Array(et, items)
            }
            ValueType::U64 => Value::U64(self.u64()?),
            ValueType::I64 => Value::I64(i64::from_le_bytes(self.arr()?)),
            ValueType::F64 => Value::F64(f64::from_le_bytes(self.arr()?)),
        })
    }
}

fn value_type(id: u32) -> anyhow::Result<ValueType> {
    ValueType::from_id(id).ok_or_else(|| anyhow::anyhow!("unknown GGUF value type {id}"))
}

fn pad(x: u64, align: u64) -> u64 {
    x.div_ceil(align) * align
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        // SAFETY: read-only mapping; the app never rewrites a file it has open (it writes to temp names).
        let map = Arc::new(unsafe { Mmap::map(&file)? });
        let mut c = Cursor { data: &map, pos: 0 };
        anyhow::ensure!(c.take(4)? == MAGIC, "not a GGUF file: {}", path.display());
        let version = c.u32()?;
        anyhow::ensure!(
            (2..=3).contains(&version),
            "unsupported GGUF version {version} (big-endian files are not supported)"
        );
        let n_tensors = c.u64()?;
        let n_kv = c.u64()?;
        let mut fields = Vec::new();
        for _ in 0..n_kv {
            let key = String::from_utf8_lossy(c.string()?).into_owned();
            let t = value_type(c.u32()?)?;
            fields.push((key, c.value(t, 0)?));
        }
        let alignment = fields
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_i64())
            .map(|v| v as u64)
            .unwrap_or(DEFAULT_ALIGNMENT);
        anyhow::ensure!(
            alignment > 0 && alignment.is_power_of_two() && alignment <= 1 << 20,
            "bad alignment {alignment}"
        );
        let mut tensors = Vec::new();
        for _ in 0..n_tensors {
            let name = String::from_utf8_lossy(c.string()?).into_owned();
            let nd = c.u32()?;
            anyhow::ensure!(nd <= 8, "tensor {name} has {nd} dimensions");
            let mut shape = Vec::new();
            for _ in 0..nd {
                shape.push(c.u64()?);
            }
            shape.reverse();
            let tid = c.u32()?;
            let ttype =
                GgmlType::from_id(tid).ok_or_else(|| anyhow::anyhow!("tensor {name}: unknown ggml type {tid}"))?;
            let offset = c.u64()?;
            let (block, bytes) = ttype.block();
            let elements = shape.iter().try_fold(1u64, |a, &b| a.checked_mul(b));
            let nbytes = elements.and_then(|e| (e / block as u64).checked_mul(bytes as u64));
            let nbytes = nbytes.ok_or_else(|| anyhow::anyhow!("tensor {name}: size overflows"))?;
            tensors.push(TensorInfo { name, shape, ttype, offset, nbytes });
        }
        let data_start = pad(c.pos as u64, alignment);
        for t in &tensors {
            let end = data_start.checked_add(t.offset).and_then(|s| s.checked_add(t.nbytes));
            anyhow::ensure!(
                end.is_some_and(|e| e <= map.len() as u64),
                "tensor {} runs past the end of the file - is it fully downloaded?",
                t.name
            );
        }
        Ok(Self { version, alignment, fields, tensors, data_start, map })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn get_str(&self, key: &str) -> Option<String> {
        self.get(key).and_then(|v| v.as_str().map(|s| s.into_owned()))
    }
    pub fn architecture(&self) -> Option<String> {
        self.get_str("general.architecture")
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
    fn range(&self, t: &TensorInfo) -> Range<usize> {
        let start = (self.data_start + t.offset) as usize;
        start..start + t.nbytes as usize
    }
    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        &self.map[self.range(t)]
    }
    /// Tensor data that can be handed to a writer without copying.
    pub fn mapped(&self, t: &TensorInfo) -> TensorData {
        TensorData::Mapped(self.map.clone(), self.range(t))
    }
}

pub enum TensorData {
    Owned(Vec<u8>),
    Mapped(Arc<Mmap>, Range<usize>),
    /// Read at write time (a checkpoint shard), so it needn't stay in memory.
    File(std::path::PathBuf, u64),
}

impl TensorData {
    pub fn len(&self) -> u64 {
        match self {
            TensorData::Owned(v) => v.len() as u64,
            TensorData::Mapped(_, r) => r.len() as u64,
            TensorData::File(_, n) => *n,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Default)]
pub struct GgufWriter {
    fields: Vec<(String, Value)>,
    tensors: Vec<(TensorInfo, TensorData)>,
    names: std::collections::HashSet<String>,
}

impl GgufWriter {
    /// Starts with `general.architecture`, like gguf-py.
    pub fn new(arch: &str) -> Self {
        let mut w = Self::default();
        w.set("general.architecture", Value::str(arch));
        w
    }
    pub fn empty() -> Self {
        Self::default()
    }
    pub fn fields(&self) -> &[(String, Value)] {
        &self.fields
    }
    /// Replaces an existing key in place, else appends.
    pub fn set(&mut self, key: &str, value: Value) {
        match self.fields.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = value,
            None => self.fields.push((key.to_string(), value)),
        }
    }
    pub fn add_tensor(&mut self, name: &str, shape: Vec<u64>, ttype: GgmlType, data: TensorData) -> anyhow::Result<()> {
        anyhow::ensure!(self.names.insert(name.to_string()), "Duplicated tensor name '{name}'");
        let (block, bytes) = ttype.block();
        let expected = shape.iter().product::<u64>() / block as u64 * bytes as u64;
        anyhow::ensure!(data.len() == expected, "tensor {name}: {} bytes, expected {expected}", data.len());
        let info = TensorInfo { name: name.into(), shape, ttype, offset: 0, nbytes: expected };
        self.tensors.push((info, data));
        Ok(())
    }

    fn alignment(&self) -> u64 {
        self.fields
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_i64())
            .filter(|v| *v > 0)
            .map_or(DEFAULT_ALIGNMENT, |v| v as u64)
    }

    /// Writes to `<path>.tmp` and renames into place.
    pub fn write(&self, path: impl AsRef<Path>) -> anyhow::Result<()> {
        let path = path.as_ref();
        if let Some(dir) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_file_name(format!("{}.tmp", crate::util::file_name(path)));
        let result = self.write_file(&tmp).and_then(|()| Ok(std::fs::rename(&tmp, path)?));
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    fn write_file(&self, path: &Path) -> anyhow::Result<()> {
        let align = self.alignment();
        let mut head = Vec::new();
        head.extend_from_slice(MAGIC);
        head.extend(VERSION.to_le_bytes());
        head.extend((self.tensors.len() as u64).to_le_bytes());
        head.extend((self.fields.len() as u64).to_le_bytes());
        for (key, value) in &self.fields {
            write_str(&mut head, key.as_bytes());
            head.extend((value.value_type() as u32).to_le_bytes());
            value.write_body(&mut head);
        }
        let mut offset = 0u64;
        for (t, _) in &self.tensors {
            write_str(&mut head, t.name.as_bytes());
            head.extend((t.shape.len() as u32).to_le_bytes());
            for d in t.shape.iter().rev() {
                head.extend(d.to_le_bytes());
            }
            head.extend(t.ttype.id().to_le_bytes());
            head.extend(offset.to_le_bytes());
            offset += pad(t.nbytes, align);
        }
        head.resize(pad(head.len() as u64, align) as usize, 0);

        let mut out = BufWriter::with_capacity(1 << 20, std::fs::File::create(path)?);
        out.write_all(&head)?;
        let zeros = vec![0u8; align as usize];
        for (t, data) in &self.tensors {
            match data {
                TensorData::Owned(v) => out.write_all(v)?,
                TensorData::Mapped(m, r) => out.write_all(&m[r.clone()])?,
                TensorData::File(p, n) => {
                    let mut src = std::fs::File::open(p)?;
                    let copied = std::io::copy(&mut src, &mut out)?;
                    anyhow::ensure!(copied == *n, "checkpoint shard {} has {copied} bytes, expected {n}", p.display());
                }
            }
            out.write_all(&zeros[..(pad(t.nbytes, align) - t.nbytes) as usize])?;
        }
        out.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_keeps_fields_and_tensors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.gguf");
        let mut w = GgufWriter::new("wan");
        w.set("general.quantization_version", Value::U32(QUANT_VERSION));
        w.set("tok", Value::Array(ValueType::String, vec![Value::String(vec![0xff, 1])]));
        w.add_tensor("a", vec![2, 3], GgmlType::F32, TensorData::Owned(vec![7; 24])).unwrap();
        w.add_tensor("b", vec![64], GgmlType::Q8_0, TensorData::Owned(vec![1; 68])).unwrap();
        assert!(w.add_tensor("a", vec![1], GgmlType::F32, TensorData::Owned(vec![0; 4])).is_err());
        w.write(&path).unwrap();
        let r = GgufFile::open(&path).unwrap();
        assert_eq!(r.architecture().as_deref(), Some("wan"));
        assert_eq!(r.fields.len(), 3);
        assert_eq!(r.tensors[0].shape, vec![2, 3]);
        assert_eq!(r.data(&r.tensors[1]), &[1u8; 68][..]);
    }

    #[test]
    fn truncated_files_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.gguf");
        let mut w = GgufWriter::new("wan");
        w.add_tensor("a", vec![256], GgmlType::F32, TensorData::Owned(vec![0; 1024])).unwrap();
        w.write(&path).unwrap();
        let full = std::fs::read(&path).unwrap();
        for cut in [3, 20, 40, full.len() - 1] {
            std::fs::write(&path, &full[..cut]).unwrap();
            assert!(GgufFile::open(&path).is_err(), "cut at {cut}");
        }
    }
}
