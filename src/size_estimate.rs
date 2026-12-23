//! Estimate a conversion's output size from the safetensors header only.
//! A planning figure, not a simulation of ctq's per-layer decisions.

use crate::backends::{gguf_convert as gg, int4};
use crate::convrot::{CONVROT_GROUPSIZE, INT4_QUANT_GROUPSIZE};
use crate::options::ConvertOptions;
use crate::presets::{model_filters, PresetInfo};
use crate::sharded::{find_shards, input_exists, read_header};
use crate::util::{compile_regex, human_size, re_search};
use serde_json::Value;

const FLOAT_DTYPES: [&str; 4] = ["F64", "F32", "F16", "BF16"];
const MIN_QUANTIZABLE_DIM: u64 = 8;
/// 6-bit weights + one fp8 scale per 16 values
const W6A8_BYTES_PER_ELEM: f64 = 0.75 + 1.0 / 16.0;

fn dtype_bytes(dtype: &str) -> u64 {
    match dtype {
        "F64" | "I64" => 8,
        "F32" | "I32" => 4,
        "F16" | "BF16" | "I16" => 2,
        "I8" | "U8" | "BOOL" => 1,
        _ => 4,
    }
}

/// (bytes per element, scale overhead)
fn format_cost(format: &str) -> Option<(f64, f64)> {
    Some(match format {
        "fp8" | "int8" => (1.0, 0.01),
        "mxfp8" => (1.0, 0.03),
        "nvfp4" => (0.5, 0.08),
        _ => return None,
    })
}

#[derive(Debug, Clone)]
pub struct TensorHeader {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub nbytes: u64,
}

impl TensorHeader {
    fn elements(&self) -> f64 {
        self.nbytes as f64 / dtype_bytes(&self.dtype) as f64
    }
    fn is_linear(&self) -> bool {
        self.shape.len() == 2
            && self.shape.iter().min().copied().unwrap_or(0) >= MIN_QUANTIZABLE_DIM
            && FLOAT_DTYPES.contains(&self.dtype.as_str())
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SizeEstimate {
    pub original_bytes: u64,
    pub estimated_bytes: u64,
    pub quantized_count: usize,
    pub kept_count: usize,
    pub removed_count: usize,
    pub total_count: usize,
}

/// Parse the header(s) without loading tensor data.
pub fn read_tensor_headers(path: &str) -> anyhow::Result<Vec<TensorHeader>> {
    let files = match find_shards(path)? {
        Some(set) => set.files,
        None => vec![path.into()],
    };
    let mut out = Vec::new();
    for file in files {
        let (header, _) = read_header(&file)?;
        for (name, info) in header {
            if name == "__metadata__" {
                continue;
            }
            let Some(offsets) = info.get("data_offsets").and_then(Value::as_array).filter(|o| o.len() == 2) else {
                continue;
            };
            let nbytes = offsets[1].as_u64().unwrap_or(0).saturating_sub(offsets[0].as_u64().unwrap_or(0));
            let shape = info
                .get("shape")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_u64).collect())
                .unwrap_or_default();
            let dtype = info.get("dtype").and_then(Value::as_str).unwrap_or("F32").to_string();
            out.push(TensorHeader { name, dtype, shape, nbytes });
        }
    }
    Ok(out)
}

fn preset_info(preset: &str) -> PresetInfo {
    model_filters().get(preset).cloned().unwrap_or_default()
}

fn matches_any(name: &str, keywords: &[String]) -> bool {
    keywords.iter().any(|kw| name.contains(kw.as_str()))
}

fn optional_regex(pattern: Option<&str>) -> anyhow::Result<Option<fancy_regex::Regex>> {
    pattern.filter(|p| !p.is_empty()).map(compile_regex).transpose()
}

pub fn estimate_output_size(tensors: &[TensorHeader], opts: &ConvertOptions) -> anyhow::Result<SizeEstimate> {
    let info = preset_info(&opts.preset);
    let custom_re = match opts.custom_type.as_deref().filter(|t| !t.is_empty()) {
        Some(_) => optional_regex(opts.custom_layers.as_deref())?,
        None => None,
    };
    let exclude_re = optional_regex(opts.exclude_layers.as_deref())?;
    let mut est = SizeEstimate { total_count: tensors.len(), ..Default::default() };
    for t in tensors {
        est.original_bytes += t.nbytes;
        if matches_any(&t.name, &info.remove) {
            est.removed_count += 1;
            continue;
        }
        let mut chosen: Option<&str> = if custom_re.as_ref().is_some_and(|r| re_search(r, &t.name)) && t.is_linear() {
            opts.custom_type.as_deref()
        } else if matches_any(&t.name, &info.exclude) || matches_any(&t.name, &info.highprec) {
            None
        } else if exclude_re.as_ref().is_some_and(|r| re_search(r, &t.name)) {
            opts.fallback.as_deref()
        } else if t.is_linear() {
            Some(&opts.quant_format)
        } else {
            None
        };
        let width = if t.shape.len() == 2 { t.shape[1] } else { 0 };
        if chosen == Some("w6a8") {
            if width > 0 && width % 256 == 0 {
                est.estimated_bytes += (t.elements() * W6A8_BYTES_PER_ELEM) as u64 + 4 * t.shape[0];
                est.quantized_count += 1;
                continue;
            }
            chosen = (width > 0 && width % 64 == 0).then_some("int8");
        }
        if chosen == Some("int4") {
            if width > 0 && width % 64 == 0 {
                est.estimated_bytes += (t.elements() / 2.0) as u64 + 4 * t.shape[0];
                est.quantized_count += 1;
                continue;
            }
            chosen = None;
        }
        match chosen.and_then(format_cost) {
            Some((per, overhead)) => {
                est.estimated_bytes += (t.elements() * (per * (1.0 + overhead))) as u64;
                est.quantized_count += 1;
            }
            None => {
                est.estimated_bytes += t.nbytes;
                est.kept_count += 1;
            }
        }
    }
    Ok(est)
}

pub fn estimate_int4_mixed(
    tensors: &[TensorHeader],
    int4_regex: Option<&str>,
    preset: &str,
    exclude_regex: Option<&str>,
    fallback_int8: bool,
    target: &str,
) -> anyhow::Result<SizeEstimate> {
    let grouped = int4::grouped_format(target);
    let info = preset_info(preset);
    let int4_re = optional_regex(int4_regex)?;
    let exclude_re = optional_regex(exclude_regex)?;
    let mut est = SizeEstimate { total_count: tensors.len(), ..Default::default() };
    for t in tensors {
        est.original_bytes += t.nbytes;
        let excluded = matches_any(&t.name, &info.exclude)
            || matches_any(&t.name, &info.highprec)
            || exclude_re.as_ref().is_some_and(|r| re_search(r, &t.name));
        let wants = !excluded && t.is_linear() && int4_re.as_ref().map_or(grouped.is_some(), |r| re_search(r, &t.name));
        let shape_ok = wants
            && t.shape[1] % CONVROT_GROUPSIZE as u64 == 0
            && (grouped.is_some() || t.shape[1] % INT4_QUANT_GROUPSIZE as u64 == 0);
        let (bytes, quantized) = match grouped {
            // bits/8 per weight + one fp8 scale per 16 weights + one fp32 scale per row
            Some((bits, _)) if shape_ok => {
                ((t.elements() * (bits as f64 / 8.0 + 1.0 / 16.0)) as u64 + 4 * t.shape[0], true)
            }
            _ if shape_ok => ((t.elements() * 0.5 * 1.02) as u64, true),
            _ if !excluded && t.is_linear() && fallback_int8 => ((t.elements() * 1.01) as u64, true),
            _ => (t.nbytes, false),
        };
        est.estimated_bytes += bytes;
        if quantized {
            est.quantized_count += 1;
        } else {
            est.kept_count += 1;
        }
    }
    Ok(est)
}

/// Shares the converter's own arch detection and F32 fallback rules.
pub fn estimate_gguf(
    tensors: &[TensorHeader],
    quant_type: &str,
    preset: &str,
    exclude_regex: Option<&str>,
) -> anyhow::Result<SizeEstimate> {
    let info = preset_info(preset);
    let exclude_re = optional_regex(exclude_regex)?;
    let base = gg::label_type(quant_type);
    let per_elem = base.map_or(4.0, |t| t.bytes_per_element());
    let names: std::collections::HashSet<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    let hiprec = gg::detect_arch(|k| names.contains(k)).map_or(&[][..], |a| a.keys_hiprec);
    let mut est = SizeEstimate { total_count: tensors.len(), ..Default::default() };
    for t in tensors {
        est.original_bytes += t.nbytes;
        let n = t.elements();
        if t.shape.len() > gg::MAX_TENSOR_DIMS {
            est.estimated_bytes += (n * 4.0) as u64;
            est.kept_count += 1;
            continue;
        }
        let force_f32 = t.shape.len() == 1
            || n <= gg::QUANTIZATION_THRESHOLD as f64
            || hiprec.iter().any(|kw| t.name.contains(kw))
            || matches_any(&t.name, &info.exclude)
            || matches_any(&t.name, &info.highprec)
            || exclude_re.as_ref().is_some_and(|r| re_search(r, &t.name));
        let last = t.shape.last().copied().unwrap_or(0);
        let shape_ok = last > 0 && last % 32 == 0;
        if force_f32 || !shape_ok {
            est.estimated_bytes += (n * if force_f32 { 4.0 } else { 2.0 }) as u64;
            est.kept_count += 1;
        } else {
            let per = match base.and_then(gg::kquant_fallback) {
                Some(fb) if last % 256 != 0 => fb.bytes_per_element(),
                _ => per_elem,
            };
            est.estimated_bytes += (n * per) as u64;
            est.quantized_count += 1;
        }
    }
    Ok(est)
}

pub fn format_estimate_markdown(est: &SizeEstimate, gpu_vram_gb: Option<f64>) -> String {
    if est.total_count == 0 {
        return "Couldn't find any tensors in that file's header.".into();
    }
    let reduction = if est.original_bytes > 0 {
        100.0 * (1.0 - est.estimated_bytes as f64 / est.original_bytes as f64)
    } else {
        0.0
    };
    let change =
        if reduction >= 0.0 { format!("{reduction:.0}% smaller") } else { format!("{:.0}% larger", -reduction) };
    let removed = if est.removed_count > 0 { format!(", {} removed", est.removed_count) } else { String::new() };
    let mut lines = vec![
        format!(
            "**Original:** {}  →  **Estimated output:** ~{} ({change})",
            human_size(est.original_bytes),
            human_size(est.estimated_bytes)
        ),
        format!(
            "{} tensor(s) quantized, {} kept at full precision{removed} (of {} total).",
            est.quantized_count, est.kept_count, est.total_count
        ),
    ];
    if let Some(gb) = gpu_vram_gb.filter(|g| *g > 0.0) {
        let vram = gb * (1u64 << 30) as f64;
        let e = est.estimated_bytes as f64;
        lines.push(if e < vram * 0.8 {
            format!("✅ should fit comfortably in your {gb:.0} GB VRAM.")
        } else if e < vram {
            format!("⚠️ close to your {gb:.0} GB VRAM limit — leaves little room for activations/other models.")
        } else {
            format!("❌ likely won't fit in {gb:.0} GB VRAM on its own.")
        });
    }
    lines.push("_Estimate only, from the file's tensor shapes — it approximates ctq's per-layer choices rather than replicating them exactly. Treat it as a planning figure._".into());
    lines.join("\n\n")
}

fn headers_or_message(path: &str) -> Result<Vec<TensorHeader>, String> {
    if path.is_empty() || !input_exists(path) {
        return Err("Pick an input file first.".into());
    }
    read_tensor_headers(path).map_err(|e| format!("Couldn't read that file: {e}"))
}

pub fn estimate_from_file(path: &str, opts: &ConvertOptions, vram: Option<f64>) -> String {
    headers_or_message(path)
        .and_then(|t| estimate_output_size(&t, opts).map_err(|e| e.to_string()))
        .map_or_else(|e| e, |est| format_estimate_markdown(&est, vram))
}

pub fn estimate_gguf_from_file(
    path: &str,
    quant_type: &str,
    preset: &str,
    exclude_regex: Option<&str>,
    vram: Option<f64>,
) -> String {
    let tensors = match headers_or_message(path) {
        Ok(t) => t,
        Err(e) => return e,
    };
    let names: std::collections::HashSet<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    let Some(arch) = gg::detect_arch(|k| names.contains(k)) else {
        return format!(
            "Unknown model architecture - GGUF export only recognizes: {}. This file doesn't match any of them.",
            gg::supported_arch_names()
        );
    };
    match estimate_gguf(&tensors, quant_type, preset, exclude_regex) {
        Ok(est) => format!("Detected architecture: **{}**\n\n{}", arch.arch, format_estimate_markdown(&est, vram)),
        Err(e) => e.to_string(),
    }
}

pub fn estimate_int4_mixed_from_file(
    path: &str,
    int4_regex: Option<&str>,
    preset: &str,
    exclude_regex: Option<&str>,
    fallback_int8: bool,
    vram: Option<f64>,
    target: &str,
) -> String {
    headers_or_message(path)
        .and_then(|t| {
            estimate_int4_mixed(&t, int4_regex, preset, exclude_regex, fallback_int8, target).map_err(|e| e.to_string())
        })
        .map_or_else(|e| e, |est| format_estimate_markdown(&est, vram))
}
