//! INT4 ConvRot with regex-picked layers (plus INT8 rowwise for the rest), and
//! the grouped W3A8/W4A8/W5A8 formats, in comfy_kitchen's file layout.

use crate::checkpoint_file::{Checkpoint as Input, TensorRef};
use crate::checkpoints::Checkpoint;
use crate::convrot::{self, CONVROT_GROUPSIZE, GROUP_SIZE, INT4_QUANT_GROUPSIZE};
use crate::gpu;
use crate::presets::model_filters;
use crate::run_control::RunControl;
use crate::util::{compile_regex, re_search};
use rayon::prelude::*;
use safetensors::{serialize_to_file, Dtype, SafeTensors, View};
use serde_json::{json, Map, Value};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

pub const MIN_QUANTIZABLE_DIM: usize = 8;

/// target -> (weight bits, ComfyUI's comfy_quant format name)
pub fn grouped_format(target: &str) -> Option<(u32, &'static str)> {
    match target {
        "w3a8" => Some((3, "w3a8_int8")),
        "w4a8" => Some((4, "asym_w4a8_int8")),
        "w5a8" => Some((5, "w5a8_int8")),
        _ => None,
    }
}

#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub total: usize,
    pub int4_count: usize,
    pub int8_count: usize,
    pub kept_count: usize,
    pub skipped_shape_count: usize,
    pub int4_layer_names: Vec<String>,
}

pub struct Request<'a> {
    pub input_path: &'a str,
    pub output_path: &'a str,
    pub int4_regex: Option<&'a str>,
    pub preset: &'a str,
    pub exclude_regex: Option<&'a str>,
    pub fallback_int8: bool,
    /// "int4", "w3a8", "w4a8" or "w5a8"
    pub target: &'a str,
}

struct Out {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl View for &Out {
    fn dtype(&self) -> Dtype {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }
    fn data_len(&self) -> usize {
        self.data.len()
    }
}

fn out(name: impl Into<String>, dtype: Dtype, shape: Vec<usize>, data: Vec<u8>) -> Out {
    Out { name: name.into(), dtype, shape, data }
}

fn le(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// `json.dumps` with Python's default separators (ComfyUI reads either).
pub fn python_json(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let items: Vec<String> =
                m.iter().map(|(k, v)| format!("{}: {}", Value::from(k.as_str()), python_json(v))).collect();
            format!("{{{}}}", items.join(", "))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(python_json).collect::<Vec<_>>().join(", ")),
        other => other.to_string(),
    }
}

fn base_key(key: &str) -> &str {
    key.strip_suffix(".weight").unwrap_or(key)
}

fn encode_int4(w: &[f32], n: usize, k: usize, key: &str) -> (Vec<Out>, Value) {
    let (packed, scales) = gpu::int4_rows(w, k).unwrap_or_else(|| {
        let mut packed = vec![0u8; n * k / 2];
        let scales = w
            .par_chunks(k)
            .zip(packed.par_chunks_mut(k / 2))
            .map(|(row, p)| convrot::int4_row(&mut row.to_vec(), p))
            .collect();
        (packed, scales)
    });
    let tensors = vec![
        out(key, Dtype::I8, vec![n, k / 2], packed),
        out(format!("{key}_scale"), Dtype::F32, vec![n], le(&scales)),
    ];
    let entry = json!({"format": "convrot_w4a4", "convrot_groupsize": CONVROT_GROUPSIZE, "quant_group_size": INT4_QUANT_GROUPSIZE});
    (tensors, entry)
}

fn encode_grouped(w: &[f32], n: usize, k: usize, key: &str, bits: u32, format: &str) -> (Vec<Out>, Value) {
    let codebook = (bits != 5).then(|| convrot::decide_codebook(w, k, bits));
    let enc = convrot::Grouped { bits, codebook: codebook.as_deref() };
    let groups = k / GROUP_SIZE;
    let width = enc.packed_row_bytes(k);
    let (packed, s_rel, s_channel) = match gpu::grouped_rows(w, k, codebook.as_deref()) {
        Some(found) => {
            let mut packed = vec![0u8; n * width];
            for (codes, p) in found.codes.chunks(k).zip(packed.chunks_mut(width)) {
                convrot::pack_codes(codes, bits, p);
            }
            (packed, found.s_rel, found.s_channel)
        }
        None => {
            let mut packed = vec![0u8; n * width];
            let mut s_rel = vec![0u8; n * groups];
            let s_channel: Vec<f32> = w
                .par_chunks(k)
                .zip(packed.par_chunks_mut(width))
                .zip(s_rel.par_chunks_mut(groups))
                .map(|((row, p), s)| enc.encode_row(&mut row.to_vec(), p, s))
                .collect();
            (packed, s_rel, s_channel)
        }
    };
    let base = base_key(key);
    let config = json!({"format": format, "group_size": GROUP_SIZE, "convrot_groupsize": CONVROT_GROUPSIZE});
    let config_bytes = python_json(&config).into_bytes();
    let mut tensors = vec![
        out(key, Dtype::I8, vec![n, width], packed),
        out(format!("{base}.weight_s_rel"), Dtype::F8_E4M3, vec![n, groups], s_rel),
        out(format!("{base}.weight_s_channel"), Dtype::F32, vec![n], le(&s_channel)),
        out(format!("{base}.comfy_quant"), Dtype::U8, vec![config_bytes.len()], config_bytes),
    ];
    if let Some(cb) = codebook {
        tensors.push(out(format!("{base}.weight_codebook"), Dtype::F32, vec![cb.len()], le(&cb)));
    }
    (tensors, config)
}

fn encode_int8(w: &[f32], n: usize, k: usize, key: &str) -> (Vec<Out>, Value) {
    let (codes, scales) = gpu::int8_rows(w, k).unwrap_or_else(|| {
        let mut codes = vec![0u8; n * k];
        let scales = w.par_chunks(k).zip(codes.par_chunks_mut(k)).map(|(row, c)| convrot::int8_row(row, c)).collect();
        (codes, scales)
    });
    let tensors =
        vec![out(key, Dtype::I8, vec![n, k], codes), out(format!("{key}_scale"), Dtype::F32, vec![n, 1], le(&scales))];
    (tensors, json!({"format": "int8_tensorwise"}))
}

/// Kept tensors: floats become BF16, everything else is copied.
fn keep(t: &TensorRef, key: &str) -> anyhow::Result<Out> {
    if t.is_float() && t.dtype != Dtype::BF16 {
        let data = t.to_f32()?.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
        Ok(out(key, Dtype::BF16, t.shape.to_vec(), data))
    } else {
        Ok(out(key, t.dtype, t.shape.to_vec(), t.data.to_vec()))
    }
}

fn load_shard(path: &Path) -> anyhow::Result<Vec<Out>> {
    let raw = std::fs::read(path)?;
    let st = SafeTensors::deserialize(&raw).map_err(|e| anyhow::anyhow!("{}: {e:?}", path.display()))?;
    Ok(st.tensors().into_iter().map(|(n, t)| out(n, t.dtype(), t.shape().to_vec(), t.data().to_vec())).collect())
}

/// Convert, one tensor at a time. `progress(current, total, key)` is called
/// before each tensor. Returns `RunCancelled` if the user stopped the run;
/// finished tensors are then already in the checkpoint.
pub fn convert(
    req: &Request,
    control: Option<&RunControl>,
    mut checkpoint: Option<&mut Checkpoint>,
    progress: &mut dyn FnMut(usize, usize, &str),
) -> anyhow::Result<Stats> {
    let grouped = grouped_format(req.target);
    anyhow::ensure!(grouped.is_some() || req.target == "int4", "unknown target '{}'", req.target);
    let preset = model_filters().get(req.preset).cloned().unwrap_or_default();
    let int4_re = req.int4_regex.filter(|s| !s.is_empty()).map(compile_regex).transpose()?;
    let exclude_re = req.exclude_regex.filter(|s| !s.is_empty()).map(compile_regex).transpose()?;

    let input = Input::open(req.input_path)?;
    let keys = input.keys().to_vec();
    let mut stats = Stats { total: keys.len(), ..Default::default() };
    let mut tensors: Vec<Out> = Vec::new();
    let mut layers = Map::new();
    if let Some(cp) = checkpoint.as_deref_mut() {
        cp.set_total(stats.total)?;
    }

    let start = checkpoint.as_deref().map_or(0, |c| c.completed_count().min(keys.len()));
    if let Some(cp) = checkpoint.as_deref() {
        // replay finished tensors straight from their shards
        for i in 0..start {
            let meta = cp.tensor_meta(i).ok_or_else(|| anyhow::anyhow!("checkpoint is missing tensor {i}"))?;
            tensors.extend(load_shard(&cp.shard_path(i, ".safetensors"))?);
            let key = meta.get("key").and_then(Value::as_str).unwrap_or("").to_string();
            let quant = meta.get("quant").filter(|q| !q.is_null()).cloned();
            match meta.get("kind").and_then(Value::as_str) {
                Some("int4") => {
                    stats.int4_count += 1;
                    stats.int4_layer_names.push(key.clone());
                }
                Some("int8") => stats.int8_count += 1,
                _ => stats.kept_count += 1,
            }
            if let Some(q) = quant {
                layers.insert(key, q);
            }
            if meta.get("skipped_shape").and_then(Value::as_bool).unwrap_or(false) {
                stats.skipped_shape_count += 1;
            }
        }
    }

    for (i, key) in keys.iter().enumerate().skip(start) {
        let t = input.tensor(key)?;
        progress(i + 1, stats.total, key);
        if let Some(c) = control {
            c.wait_if_paused()?;
        }
        let base = base_key(key).to_string();
        let excluded = preset.exclude.iter().chain(&preset.highprec).any(|kw| key.contains(kw.as_str()))
            || exclude_re.as_ref().is_some_and(|r| re_search(r, key));
        let quantizable = t.shape.len() == 2
            && t.shape.iter().min().copied().unwrap_or(0) >= MIN_QUANTIZABLE_DIM
            && matches!(t.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16);
        let wants_int4 = !excluded && quantizable && int4_re.as_ref().map_or(grouped.is_some(), |r| re_search(r, key));
        let shape_ok = wants_int4
            && t.shape[1] % CONVROT_GROUPSIZE == 0
            && (grouped.is_some() || t.shape[1] % INT4_QUANT_GROUPSIZE == 0);
        let skipped_shape = wants_int4 && !shape_ok;
        if skipped_shape {
            stats.skipped_shape_count += 1;
        }

        let (key_tensors, entry, kind) = if shape_ok {
            let (n, k) = (t.shape[0], t.shape[1]);
            let w = t.to_f32()?;
            let (ts, entry) = match grouped {
                Some((bits, format)) => encode_grouped(&w, n, k, key, bits, format),
                None => encode_int4(&w, n, k, key),
            };
            stats.int4_count += 1;
            stats.int4_layer_names.push(base.clone());
            (ts, Some(entry), "int4")
        } else if !excluded && quantizable && req.fallback_int8 {
            let (ts, entry) = encode_int8(&t.to_f32()?, t.shape[0], t.shape[1], key);
            stats.int8_count += 1;
            (ts, Some(entry), "int8")
        } else {
            stats.kept_count += 1;
            (vec![keep(&t, key)?], None, "kept")
        };

        if let Some(q) = &entry {
            layers.insert(base.clone(), q.clone());
        }
        if let Some(cp) = checkpoint.as_deref_mut() {
            // shard first, manifest second
            serialize_to_file(key_tensors.iter().map(|o| (o.name.clone(), o)), None, &cp.shard_path(i, ".safetensors"))
                .map_err(|e| anyhow::anyhow!("writing checkpoint shard: {e:?}"))?;
            let mut extra = Map::new();
            extra.insert("kind".into(), kind.into());
            extra.insert("quant".into(), entry.unwrap_or(Value::Null));
            extra.insert("skipped_shape".into(), skipped_shape.into());
            cp.record_tensor(i, &base, extra)?;
        }
        tensors.extend(key_tensors);
    }

    let label = if req.target == "int4" { "INT4 ConvRot".to_string() } else { req.target.to_uppercase() };
    let mut metadata =
        HashMap::from([("converted_by".to_string(), format!("quant-convert-gui ({label}, comfy_kitchen layout)"))]);
    if !layers.is_empty() {
        metadata.insert("_quantization_metadata".into(), python_json(&json!({"layers": layers})));
    }

    let output = Path::new(req.output_path);
    if let Some(dir) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    // crash-atomic: write beside the target, then rename
    let tmp = output.with_file_name(format!("{}.tmp", crate::util::file_name(output)));
    let written = serialize_to_file(tensors.iter().map(|o| (o.name.clone(), o)), Some(metadata), &tmp)
        .map_err(|e| anyhow::anyhow!("writing {}: {e:?}", output.display()));
    if let Err(e) = written.and_then(|()| Ok(std::fs::rename(&tmp, output)?)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(stats)
}
