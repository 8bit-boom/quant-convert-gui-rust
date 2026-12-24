//! INT4 ConvRot with regex-picked layers (plus INT8 rowwise for the rest), the
//! grouped W3A8/W4A8/W5A8 formats in comfy_kitchen's file layout, and W6A8 as
//! `ctq --w6a8 --simple` writes it.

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
use std::sync::Mutex;
use std::time::Instant;

pub const MIN_QUANTIZABLE_DIM: usize = 8;

/// target -> (weight bits, ComfyUI's comfy_quant format name)
pub fn grouped_format(target: &str) -> Option<(u32, &'static str)> {
    match target {
        "w3a8" => Some((3, "w3a8_int8")),
        "w4a8" => Some((4, "asym_w4a8_int8")),
        "w5a8" => Some((5, "w5a8_int8")),
        "w6a8" => Some((6, "w6a8_int8")),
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
    /// grouped layers of this run that were encoded on the GPU
    pub gpu_count: usize,
}

pub struct Request<'a> {
    pub input_path: &'a str,
    pub output_path: &'a str,
    pub int4_regex: Option<&'a str>,
    pub preset: &'a str,
    pub exclude_regex: Option<&'a str>,
    pub fallback_int8: bool,
    /// "int4", "w3a8", "w4a8", "w5a8" or "w6a8"
    pub target: &'a str,
    /// only used by "w6a8"
    pub w6a8: W6a8,
}

/// ctq's options for a W6A8 file.
#[derive(Debug, Clone, Copy)]
pub struct W6a8 {
    pub comfy_quant: bool,
    pub save_metadata: bool,
    pub full_precision_matrix_mult: bool,
    /// unquantized matrices become float16 instead of bfloat16
    pub float16: bool,
}

impl Default for W6a8 {
    fn default() -> Self {
        Self { comfy_quant: true, save_metadata: true, full_precision_matrix_mult: false, float16: false }
    }
}

/// ctq never casts matrices with these in their names.
const NEVER_CAST: &[&str] = &[
    "norm",
    "bias",
    "embed_tokens",
    "lm_head",
    "shared",
    "patch_embedding",
    "ref_conv",
    "control_adapter",
    "motion_encoder.enc.net_app",
    "face_encoder.conv",
    "motion_encoder.enc.fc",
    "img_emb.proj",
    "k_norm",
    "q_norm",
    "motion_encoder.dec",
    "head.modulation",
    "casual_audio_encoder",
    "cond_encoder",
    "frame_packer",
    "tekken_model",
    "multi_modal_projector",
    "patch_conv",
    "ln_pre",
    "input_layernorm",
    "attention_norm",
    "post_attention_layernorm",
    "mm_input_projection_weight",
];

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

type Encoded = (Vec<u8>, Vec<u8>, Vec<f32>);

fn grouped_cpu(w: &[f32], k: usize, enc: &convrot::Grouped) -> Encoded {
    let (n, width, groups) = (w.len() / k, enc.packed_row_bytes(k), k / GROUP_SIZE);
    let (mut packed, mut s_rel) = (vec![0u8; n * width], vec![0u8; n * groups]);
    let s_channel = w
        .par_chunks(k)
        .zip(packed.par_chunks_mut(width))
        .zip(s_rel.par_chunks_mut(groups))
        .map_init(Vec::new, |row, ((values, p), s)| {
            row.clear();
            row.extend_from_slice(values);
            enc.encode_row(row, p, s)
        })
        .collect();
    (packed, s_rel, s_channel)
}

fn grouped_gpu(w: &[f32], k: usize, enc: &convrot::Grouped) -> Option<Encoded> {
    let found = gpu::grouped_rows(w, k, enc)?;
    let width = enc.packed_row_bytes(k);
    let mut packed = vec![0u8; w.len() / k * width];
    found
        .codes
        .par_chunks(k)
        .zip(packed.par_chunks_mut(width))
        .for_each(|(codes, p)| convrot::pack_codes(codes, enc.bits, p));
    Some((packed, found.s_rel, found.s_channel))
}

/// Values timed to choose between the CPU and the GPU.
const TRIAL: usize = 1 << 20;

/// In automatic mode the GPU is used only where it beats this machine's CPU:
/// each format is timed once, on the first tensor large enough to tell.
fn gpu_is_faster(w: &[f32], k: usize, enc: &convrot::Grouped) -> bool {
    static KNOWN: Mutex<[Option<bool>; 7]> = Mutex::new([None; 7]);
    match gpu::device() {
        gpu::Device::Gpu => return true,
        gpu::Device::Cpu => return false,
        gpu::Device::Auto => {}
    }
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(found) = known[enc.bits as usize] {
        return found;
    }
    let sample = &w[..w.len().min(k * (TRIAL / k).max(1))];
    if sample.len() < TRIAL / 2 {
        return false; // too small to matter, and to time
    }
    // the first run also compiles the shaders
    let faster = grouped_gpu(sample, k, enc).is_some() && {
        let start = Instant::now();
        let ran = grouped_gpu(sample, k, enc).is_some();
        let gpu = start.elapsed();
        let start = Instant::now();
        std::hint::black_box(grouped_cpu(sample, k, enc));
        ran && gpu < start.elapsed()
    };
    known[enc.bits as usize] = Some(faster);
    faster
}

/// (packed, s_rel, s_channel), the codebook if the format has one, and whether
/// the GPU did it.
fn encode_rows(w: &[f32], k: usize, bits: u32) -> (Encoded, Option<Vec<f32>>, bool) {
    let codebook = (bits < 5).then(|| convrot::decide_codebook(w, k, bits));
    let enc = convrot::Grouped { bits, codebook: codebook.as_deref() };
    let on_gpu = if gpu_is_faster(w, k, &enc) { grouped_gpu(w, k, &enc) } else { None };
    let used = on_gpu.is_some();
    let encoded = on_gpu.unwrap_or_else(|| grouped_cpu(w, k, &enc));
    (encoded, codebook, used)
}

fn encode_grouped(w: &[f32], n: usize, k: usize, key: &str, bits: u32, format: &str) -> (Vec<Out>, Value, bool) {
    let ((packed, s_rel, s_channel), codebook, used_gpu) = encode_rows(w, k, bits);
    let width = packed.len() / n;
    let groups = k / GROUP_SIZE;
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
    (tensors, config, used_gpu)
}

/// comfy_quant's JSON in ctq's key order, without the empty entries.
fn object(entries: Vec<(&str, Option<Value>)>) -> Value {
    Value::Object(entries.into_iter().filter_map(|(k, v)| Some((k.to_string(), v?))).collect())
}

/// A W6A8 layer: its tensors, its metadata entry and whether the GPU did it.
/// Rows whose width isn't a multiple of 256 go INT8 ConvRot-64, as in ctq.
fn encode_w6a8(w: Vec<f32>, n: usize, k: usize, key: &str, opts: &W6a8) -> (Vec<Out>, Value, bool) {
    let base = base_key(key);
    let dtype = Some(json!(if opts.float16 { "torch.float16" } else { "torch.bfloat16" }));
    let full = opts.full_precision_matrix_mult.then(|| json!(true));
    let (mut tensors, config, entry, used_gpu) = if k % CONVROT_GROUPSIZE == 0 {
        let ((packed, s_rel, s_channel), _, used_gpu) = encode_rows(&w, k, 6);
        let tensors = vec![
            out(key, Dtype::I8, vec![n, packed.len() / n], packed),
            out(format!("{base}.weight_s_rel"), Dtype::F8_E4M3, vec![n, k / GROUP_SIZE], s_rel),
            out(format!("{base}.weight_s_channel"), Dtype::F32, vec![n], le(&s_channel)),
        ];
        let common =
            vec![("format", Some(json!("w6a8_int8"))), ("orig_dtype", dtype), ("group_size", Some(json!(GROUP_SIZE)))];
        let convrot = ("convrot_groupsize", Some(json!(CONVROT_GROUPSIZE)));
        let config =
            object([common.clone(), vec![("full_precision_matrix_mult", full.clone()), convrot.clone()]].concat());
        let entry = object([common, vec![convrot, ("full_precision_matrix_mult", full)]].concat());
        (tensors, config, entry, used_gpu)
    } else {
        let mut rotated = w;
        rotated.par_chunks_mut(k).for_each(convrot::rotate_row_64);
        let (mut tensors, _) = encode_int8(&rotated, n, k, key);
        tensors[1].name = format!("{base}.weight_scale");
        let common = vec![("format", Some(json!("int8_tensorwise"))), ("orig_dtype", dtype)];
        let convrot = vec![("convrot", Some(json!(true))), ("convrot_groupsize", Some(json!(64)))];
        let per_row = vec![("per_row", Some(json!(true)))];
        let config = object(
            [common.clone(), vec![("full_precision_matrix_mult", full.clone())], convrot.clone(), per_row].concat(),
        );
        let entry = object([common, convrot, vec![("full_precision_matrix_mult", full)]].concat());
        (tensors, config, entry, false)
    };
    if opts.comfy_quant {
        let bytes = python_json(&config).into_bytes();
        tensors.push(out(format!("{base}.comfy_quant"), Dtype::U8, vec![bytes.len()], bytes));
    }
    (tensors, entry, used_gpu)
}

/// ctq's handling of the tensors it doesn't quantize: only matrices are cast to
/// the output dtype, and none that the filters or its name list protect.
fn keep_w6a8(t: &TensorRef, key: &str, protected: bool, opts: &W6a8) -> anyhow::Result<Out> {
    let target = if opts.float16 { Dtype::F16 } else { Dtype::BF16 };
    let castable = matches!(t.dtype, Dtype::F64 | Dtype::F32 | Dtype::F16 | Dtype::BF16);
    let cast = key.ends_with(".weight")
        && t.shape.len() == 2
        && castable
        && t.dtype != target
        && !protected
        && !NEVER_CAST.iter().any(|n| key.contains(n));
    if !cast {
        return Ok(out(key, t.dtype, t.shape.to_vec(), t.data.to_vec()));
    }
    let values = t.to_f32()?;
    let data = if opts.float16 {
        values.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect()
    } else {
        values.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect()
    };
    Ok(out(key, target, t.shape.to_vec(), data))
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

    let w6a8 = req.target == "w6a8";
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
                Some("removed") => {}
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
        let smallest = if w6a8 { 1 } else { MIN_QUANTIZABLE_DIM };
        let quantizable = t.shape.len() == 2
            && t.shape.iter().min().copied().unwrap_or(0) >= smallest
            && (!w6a8 || key.ends_with(".weight"))
            && matches!(t.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16);
        let wants_int4 = !excluded && quantizable && int4_re.as_ref().map_or(grouped.is_some(), |r| re_search(r, key));
        // W6A8's fallback takes multiples of 64, and leaves other widths alone
        let shape_ok = wants_int4
            && t.shape[1] % (if w6a8 { 64 } else { CONVROT_GROUPSIZE }) == 0
            && (grouped.is_some() || t.shape[1] % INT4_QUANT_GROUPSIZE == 0);
        let skipped_shape = wants_int4 && !(shape_ok && (!w6a8 || t.shape[1] % CONVROT_GROUPSIZE == 0));
        if skipped_shape {
            stats.skipped_shape_count += 1;
        }

        let removed = w6a8 && preset.remove.iter().any(|kw| key.contains(kw.as_str()));
        let (key_tensors, entry, kind) = if removed {
            (Vec::new(), None, "removed")
        } else if shape_ok && w6a8 && t.shape[1] % CONVROT_GROUPSIZE != 0 {
            let (ts, entry, _) = encode_w6a8(t.to_f32()?, t.shape[0], t.shape[1], key, &req.w6a8);
            stats.int8_count += 1;
            (ts, Some(entry), "int8")
        } else if shape_ok {
            let (n, k) = (t.shape[0], t.shape[1]);
            let w = t.to_f32()?;
            let (ts, entry) = if w6a8 {
                let (ts, entry, used_gpu) = encode_w6a8(w, n, k, key, &req.w6a8);
                stats.gpu_count += usize::from(used_gpu);
                (ts, entry)
            } else if let Some((bits, format)) = grouped {
                let (ts, entry, used_gpu) = encode_grouped(&w, n, k, key, bits, format);
                stats.gpu_count += usize::from(used_gpu);
                (ts, entry)
            } else {
                encode_int4(&w, n, k, key)
            };
            stats.int4_count += 1;
            stats.int4_layer_names.push(base.clone());
            (ts, Some(entry), "int4")
        } else if !w6a8 && !excluded && quantizable && req.fallback_int8 {
            let (ts, entry) = encode_int8(&t.to_f32()?, t.shape[0], t.shape[1], key);
            stats.int8_count += 1;
            (ts, Some(entry), "int8")
        } else {
            stats.kept_count += 1;
            let kept = if w6a8 { keep_w6a8(&t, key, excluded, &req.w6a8)? } else { keep(&t, key)? };
            (vec![kept], None, "kept")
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
    let metadata = if w6a8 {
        // ctq keeps the input's metadata and adds its own entry
        let mut metadata = input.metadata.clone();
        if req.w6a8.save_metadata && !layers.is_empty() {
            let all = json!({"format_version": "1.0", "layers": layers});
            metadata.insert("_quantization_metadata".into(), python_json(&all));
        }
        metadata
    } else {
        let by = format!("quant-convert-gui ({label}, comfy_kitchen layout)");
        let mut metadata = HashMap::from([("converted_by".to_string(), by)]);
        if !layers.is_empty() {
            metadata.insert("_quantization_metadata".into(), python_json(&json!({"layers": layers})));
        }
        metadata
    };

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
