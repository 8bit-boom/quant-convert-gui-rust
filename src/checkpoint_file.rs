//! Read the tensors of a safetensors file or shard set as one namespace.

use crate::sharded::{find_shards, ShardError};
use crate::util::file_name;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

struct Slot {
    file: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

pub struct Checkpoint {
    maps: Vec<Mmap>,
    keys: Vec<String>,
    slots: HashMap<String, Slot>,
    pub metadata: HashMap<String, String>,
}

pub struct TensorRef<'a> {
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

impl Checkpoint {
    /// Keys come in `safe_open` order (sorted by name, per shard), so tensor
    /// indices in checkpoints are stable.
    pub fn open(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = path.as_ref();
        let set = find_shards(path)?;
        let files: Vec<PathBuf> = set.as_ref().map_or_else(|| vec![path.to_path_buf()], |s| s.files.clone());
        let mut maps = Vec::new();
        let mut keys = Vec::new();
        let mut slots: HashMap<String, Slot> = HashMap::new();
        let mut metadata = HashMap::new();
        for (i, shard) in files.iter().enumerate() {
            let f = std::fs::File::open(shard).map_err(|e| anyhow::anyhow!("{}: {e}", shard.display()))?;
            // SAFETY: inputs are only read; the app writes outputs to other paths.
            let map = unsafe { Mmap::map(&f)? };
            let bad = |e: safetensors::SafeTensorError| anyhow::anyhow!("{}: {e:?}", file_name(shard));
            let (header_len, meta) = SafeTensors::read_metadata(&map).map_err(bad)?;
            SafeTensors::deserialize(&map).map_err(bad)?; // validates offsets against the file
            for (k, v) in meta.metadata().iter().flatten() {
                metadata.entry(k.clone()).or_insert_with(|| v.clone());
            }
            let base = 8 + header_len;
            let mut infos: Vec<_> = meta.tensors().into_iter().collect();
            infos.sort_by(|a, b| a.0.cmp(&b.0));
            for (name, info) in infos {
                if let Some(prev) = slots.get(&name) {
                    return Err(ShardError(format!(
                        "Tensor '{name}' appears in both {} and {} - these shards don't belong to one checkpoint.",
                        file_name(&files[prev.file]),
                        file_name(shard)
                    ))
                    .into());
                }
                let (start, end) = info.data_offsets;
                let slot = Slot {
                    file: i,
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    start: base + start,
                    end: base + end,
                };
                slots.insert(name.clone(), slot);
                keys.push(name);
            }
            maps.push(map);
        }
        if let Some(map) = set.and_then(|s| s.weight_map) {
            let mut absent: Vec<&String> = map.keys().filter(|k| !slots.contains_key(*k)).collect();
            absent.sort();
            if let Some(first) = absent.first() {
                return Err(ShardError(format!(
                    "The index lists {} tensors not found in any shard (e.g. '{first}') - a shard is probably the wrong version or truncated.",
                    absent.len()
                ))
                .into());
            }
        }
        Ok(Self { maps, keys, slots, metadata })
    }

    pub fn keys(&self) -> &[String] {
        &self.keys
    }

    pub fn tensor(&self, key: &str) -> anyhow::Result<TensorRef<'_>> {
        let s = self.slots.get(key).ok_or_else(|| anyhow::anyhow!("no tensor named {key:?}"))?;
        Ok(TensorRef { dtype: s.dtype, shape: &s.shape, data: &self.maps[s.file][s.start..s.end] })
    }
}

impl TensorRef<'_> {
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_float(&self) -> bool {
        use Dtype::*;
        matches!(self.dtype, F64 | F32 | F16 | BF16 | F8_E4M3 | F8_E5M2)
    }

    /// Float tensors (including fp8) as f32.
    pub fn to_f32(&self) -> anyhow::Result<Vec<f32>> {
        use half::{bf16, f16};
        let d = self.data;
        Ok(match self.dtype {
            Dtype::F32 => d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            Dtype::F64 => d.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
            Dtype::F16 => d.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            Dtype::BF16 => d.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            Dtype::F8_E4M3 => d.iter().map(|&b| fp8_e4m3fn(b)).collect(),
            Dtype::F8_E5M2 => d.iter().map(|&b| fp8_e5m2(b)).collect(),
            Dtype::I64 => d.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
            Dtype::I32 => d.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect(),
            Dtype::I16 => d.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32).collect(),
            Dtype::I8 => d.iter().map(|&b| b as i8 as f32).collect(),
            Dtype::U8 | Dtype::BOOL => d.iter().map(|&b| b as f32).collect(),
            other => anyhow::bail!("unsupported tensor dtype {other:?}"),
        })
    }
}

/// float8_e4m3fn: no infinities, only S.1111.111 is NaN.
pub fn fp8_e4m3fn(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0x0F) as i32;
    let m = (b & 0x07) as f32;
    if e == 15 && m == 7.0 {
        f32::NAN
    } else if e == 0 {
        sign * m * 2f32.powi(-9)
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

fn fp8_e5m2(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 2) & 0x1F) as i32;
    let m = (b & 0x03) as f32;
    match e {
        31 if m == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        0 => sign * m * 2f32.powi(-16),
        _ => sign * (1.0 + m / 4.0) * 2f32.powi(e - 15),
    }
}
