//! Image/video model GGUF export. Architecture detection and the
//! F32-for-1D/small/sensitive-tensor rules follow city96/ComfyUI-GGUF's
//! `tools/convert.py` (Apache-2.0), whose loader reads these files back.

use crate::checkpoint_file::Checkpoint as Input;
use crate::checkpoints::Checkpoint;
use crate::gguf::quantize::{is_k_quant, quantize};
use crate::gguf::types::file_type_id;
use crate::gguf::{GgmlType, GgufWriter, TensorData, Value, QUANT_VERSION};
use crate::presets::{detect_family, model_filters};
use crate::run_control::RunControl;
use crate::util::{compile_regex, file_name, re_search};
use safetensors::Dtype;
use serde_json::{Map, Value as Json};

pub const MAX_TENSOR_DIMS: usize = 4;
pub const MAX_TENSOR_NAME_LENGTH: usize = 127;
/// Tensors with this many elements or fewer stay F32.
pub const QUANTIZATION_THRESHOLD: usize = 1024;

pub struct ModelArch {
    pub arch: &'static str,
    pub keys_detect: &'static [&'static [&'static str]],
    pub keys_banned: &'static [&'static str],
    pub keys_hiprec: &'static [&'static str],
}

/// ComfyUI-GGUF's exact key signatures, in its order.
pub const MODEL_ARCHES: &[ModelArch] = &[
    ModelArch {
        arch: "flux",
        keys_detect: &[&["double_blocks.0.img_attn.proj.weight"]],
        keys_banned: &["transformer_blocks.0.attn.norm_added_k.weight"],
        keys_hiprec: &[],
    },
    ModelArch {
        arch: "sd3",
        keys_detect: &[&["joint_blocks.0.x_block.attn.qkv.weight"]],
        keys_banned: &["transformer_blocks.0.attn.add_q_proj.weight"],
        keys_hiprec: &[],
    },
    ModelArch {
        arch: "aura",
        keys_detect: &[&["double_layers.3.modX.1.weight"]],
        keys_banned: &["joint_transformer_blocks.3.ff_context.out_projection.weight"],
        keys_hiprec: &[],
    },
    ModelArch {
        arch: "hidream",
        keys_detect: &[&[
            "caption_projection.0.linear.weight",
            "double_stream_blocks.0.block.ff_i.shared_experts.w3.weight",
        ]],
        keys_banned: &[],
        keys_hiprec: &[".ff_i.gate.weight", "img_emb.emb_pos"],
    },
    ModelArch {
        arch: "cosmos",
        keys_detect: &[&["blocks.0.mlp.layer1.weight", "blocks.0.adaln_modulation_cross_attn.1.weight"]],
        keys_banned: &[],
        keys_hiprec: &["pos_embedder"],
    },
    ModelArch {
        arch: "hyvid",
        keys_detect: &[&[
            "double_blocks.0.img_attn_proj.weight",
            "txt_in.individual_token_refiner.blocks.1.self_attn_qkv.weight",
        ]],
        keys_banned: &[],
        keys_hiprec: &[],
    },
    ModelArch {
        arch: "wan",
        keys_detect: &[&["blocks.0.self_attn.norm_q.weight", "text_embedding.2.weight", "head.modulation"]],
        keys_banned: &[],
        keys_hiprec: &[".modulation"],
    },
    ModelArch {
        arch: "ltxv",
        keys_detect: &[&[
            "adaln_single.emb.timestep_embedder.linear_2.weight",
            "transformer_blocks.27.scale_shift_table",
            "caption_projection.linear_2.weight",
        ]],
        keys_banned: &[],
        keys_hiprec: &["scale_shift_table"],
    },
    ModelArch {
        arch: "sdxl",
        keys_detect: &[
            &["down_blocks.0.downsamplers.0.conv.weight", "add_embedding.linear_1.weight"],
            &[
                "input_blocks.3.0.op.weight",
                "input_blocks.6.0.op.weight",
                "output_blocks.2.2.conv.weight",
                "output_blocks.5.2.conv.weight",
            ],
            &["label_emb.0.0.weight"],
        ],
        keys_banned: &[],
        keys_hiprec: &[],
    },
    ModelArch {
        arch: "sd1",
        keys_detect: &[
            &["down_blocks.0.downsamplers.0.conv.weight"],
            &[
                "input_blocks.3.0.op.weight",
                "input_blocks.6.0.op.weight",
                "input_blocks.9.0.op.weight",
                "output_blocks.2.1.conv.weight",
                "output_blocks.5.2.conv.weight",
                "output_blocks.8.2.conv.weight",
            ],
        ],
        keys_banned: &[],
        keys_hiprec: &[],
    },
    ModelArch {
        arch: "lumina2",
        keys_detect: &[&["cap_embedder.1.weight", "context_refiner.0.attention.qkv.weight"]],
        keys_banned: &[],
        keys_hiprec: &[],
    },
];

pub fn supported_arch_names() -> String {
    MODEL_ARCHES.iter().map(|a| a.arch).collect::<Vec<_>>().join(", ")
}

pub const QUANT_TYPE_CHOICES: &[&str] = &[
    "Q8_0", "Q5_1", "Q5_0", "Q4_1", "Q4_0", "F16", "BF16", "Q2_K", "Q2_K_L", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S",
    "Q4_K_M", "Q4_K_L", "Q5_K_S", "Q5_K_M", "Q5_K_L", "Q6_K", "Q6_K_L",
];

/// K-quant names as Hugging Face lists them -> the one tensor type they store
/// (llama.cpp's S/M/L mixtures are LLM-only).
pub fn kquant_base(label: &str) -> Option<GgmlType> {
    Some(match label {
        "Q2_K" | "Q2_K_L" => GgmlType::Q2_K,
        "Q3_K_S" | "Q3_K_M" | "Q3_K_L" => GgmlType::Q3_K,
        "Q4_K_S" | "Q4_K_M" | "Q4_K_L" => GgmlType::Q4_K,
        "Q5_K_S" | "Q5_K_M" | "Q5_K_L" => GgmlType::Q5_K,
        "Q6_K" | "Q6_K_L" => GgmlType::Q6_K,
        _ => return None,
    })
}

pub fn label_type(label: &str) -> Option<GgmlType> {
    kquant_base(label).or_else(|| GgmlType::from_name(label))
}

/// llama.cpp's `tensor_type_fallback`, for rows that are not a multiple of 256.
pub fn kquant_fallback(t: GgmlType) -> Option<GgmlType> {
    Some(match t {
        GgmlType::Q2_K | GgmlType::Q3_K => GgmlType::Q4_0,
        GgmlType::Q4_K => GgmlType::Q5_0,
        GgmlType::Q5_K => GgmlType::Q5_1,
        GgmlType::Q6_K => GgmlType::Q8_0,
        _ => return None,
    })
}

pub fn detect_arch(has: impl Fn(&str) -> bool) -> Option<&'static ModelArch> {
    MODEL_ARCHES.iter().find(|a| {
        a.keys_detect.iter().any(|group| group.iter().all(|k| has(k))) && !a.keys_banned.iter().any(|k| has(k))
    })
}

#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub total: usize,
    pub arch: String,
    pub quantized_count: usize,
    pub f32_kept_count: usize,
    pub high_dim_f32_count: usize,
    pub fallback_f16_count: usize,
    pub fallback_legacy_count: usize,
}

impl Stats {
    fn count(&mut self, kind: &str) {
        match kind {
            "high_dim_f32" => self.high_dim_f32_count += 1,
            "f32" => self.f32_kept_count += 1,
            "fallback_f16" => self.fallback_f16_count += 1,
            "fallback_legacy" => self.fallback_legacy_count += 1,
            _ => self.quantized_count += 1,
        }
    }
}

struct Prepared {
    shape: Vec<u64>,
    data: Vec<u8>,
    qtype: GgmlType,
    kind: &'static str,
}

struct Rules<'a> {
    arch: &'a ModelArch,
    qtype: GgmlType,
    exclude_kw: Vec<String>,
    exclude_re: Option<fancy_regex::Regex>,
}

impl Rules<'_> {
    fn prepare(&self, input: &Input, key: &str) -> anyhow::Result<Prepared> {
        let t = input.tensor(key)?;
        anyhow::ensure!(t.dtype != Dtype::BOOL || t.shape.len() < 2, "tensor {key}: unsupported dtype");
        // Video models carry 5D Conv3d weights ggml can't block-quantize;
        // ComfyUI-GGUF stores them as plain F32.
        let high_dim = t.shape.len() > MAX_TENSOR_DIMS;
        let force_f32 = high_dim
            || t.shape.len() == 1
            || t.elements() <= QUANTIZATION_THRESHOLD
            || self.arch.keys_hiprec.iter().any(|kw| key.contains(kw))
            || self.exclude_kw.iter().any(|kw| key.contains(kw.as_str()))
            || self.exclude_re.as_ref().is_some_and(|r| re_search(r, key));
        let mut qtype = if force_f32 { GgmlType::F32 } else { self.qtype };
        let mut kind = if high_dim {
            "high_dim_f32"
        } else if force_f32 {
            "f32"
        } else {
            "quantized"
        };
        let data = t.to_f32()?;
        let width = t.shape.last().copied().unwrap_or(1);
        if is_k_quant(qtype) && width % 256 != 0 && width % 32 == 0 {
            qtype = kquant_fallback(qtype).expect("every K type has a fallback");
            kind = "fallback_legacy";
        }
        let packed = match quantize(&data, width, qtype) {
            Some(p) => p,
            None => {
                // row length isn't a multiple of the block size
                qtype = GgmlType::F16;
                if !force_f32 {
                    kind = "fallback_f16";
                }
                quantize(&data, width, GgmlType::F16).expect("F16 has no block constraint")
            }
        };
        Ok(Prepared { shape: t.shape.iter().map(|&d| d as u64).collect(), data: packed, qtype, kind })
    }
}

pub struct Request<'a> {
    pub input_path: &'a str,
    pub output_path: &'a str,
    pub quant_type: &'a str,
    pub preset: &'a str,
    pub exclude_regex: Option<&'a str>,
}

/// Quantize into a GGUF file. With a checkpoint, every finished tensor's
/// packed bytes are saved so a stopped run resumes at the next tensor.
pub fn convert(
    req: &Request,
    control: Option<&RunControl>,
    mut checkpoint: Option<&mut Checkpoint>,
    progress: &mut dyn FnMut(usize, usize, &str),
) -> anyhow::Result<Stats> {
    anyhow::ensure!(
        QUANT_TYPE_CHOICES.contains(&req.quant_type),
        "Unsupported GGUF quant type '{}'. This app can only produce {}.",
        req.quant_type,
        QUANT_TYPE_CHOICES.join(", ")
    );
    let input = Input::open(req.input_path)?;
    let keys = input.keys().to_vec();
    let has: std::collections::HashSet<&str> = keys.iter().map(String::as_str).collect();
    let Some(arch) = detect_arch(|k| has.contains(k)) else {
        let hint = detect_family(&file_name(req.input_path)).map_or_else(String::new, |f| {
            format!("This looks like {} ({}), and ComfyUI-GGUF's loader has no matching architecture for it, so a GGUF file wouldn't load anywhere - use an INT8/FP8 .safetensors format instead. ", f.label, f.kind)
        });
        anyhow::bail!("{hint}Unknown model architecture - GGUF export (via this app or ComfyUI-GGUF's own loader) only recognizes: {}. If this is a diffusers-format checkpoint, convert it to the reference/checkpoint key format first (e.g. ComfyUI's 'ModelSave' node).", supported_arch_names());
    };
    let long: Vec<&String> = keys.iter().filter(|k| k.len() > MAX_TENSOR_NAME_LENGTH).collect();
    anyhow::ensure!(
        long.is_empty(),
        "{} tensor name(s) exceed GGUF's {MAX_TENSOR_NAME_LENGTH}-character limit (e.g. '{}') - this file can't be exported to GGUF.",
        long.len(),
        long.first().map_or("", |s| s.as_str())
    );

    let preset = model_filters().get(req.preset).cloned().unwrap_or_default();
    let rules = Rules {
        arch,
        qtype: label_type(req.quant_type).expect("validated above"),
        exclude_kw: preset.exclude.into_iter().chain(preset.highprec).collect(),
        exclude_re: req.exclude_regex.filter(|s| !s.is_empty()).map(compile_regex).transpose()?,
    };

    let mut stats = Stats { total: keys.len(), arch: arch.arch.into(), ..Default::default() };
    if let Some(cp) = checkpoint.as_deref_mut() {
        cp.set_total(stats.total)?;
    }
    let mut writer = GgufWriter::new(arch.arch);
    writer.set("general.quantization_version", Value::U32(QUANT_VERSION));
    // _L names beyond Q3_K_L have no llama.cpp file type: label them as _M
    let q = req.quant_type;
    let file_type = file_type_id(q)
        .or_else(|| file_type_id(&format!("{}_M", &q[..q.len().saturating_sub(2)])))
        .or_else(|| kquant_base(q).and_then(|t| file_type_id(t.name())));
    if let Some(ft) = file_type {
        writer.set("general.file_type", Value::U32(ft));
    }

    for (i, key) in keys.iter().enumerate() {
        // resume: re-add finished tensors straight from their shards
        if let Some(cp) = checkpoint.as_deref() {
            let saved = cp.tensor_meta(i).and_then(|m| {
                let qtype = GgmlType::from_name(m.get("qtype")?.as_str()?)?;
                let path = cp.shard_path(i, ".bin");
                let len = std::fs::metadata(&path).ok()?.len();
                Some((qtype, path, len, m.get("kind").and_then(Json::as_str).unwrap_or("quantized").to_string()))
            });
            if let Some((qtype, path, len, kind)) = saved {
                let t = input.tensor(key)?;
                let shape = t.shape.iter().map(|&d| d as u64).collect();
                writer.add_tensor(key, shape, qtype, TensorData::File(path, len))?;
                stats.count(&kind);
                continue;
            }
        }
        progress(i + 1, stats.total, key);
        if let Some(c) = control {
            c.wait_if_paused()?;
        }
        let p = rules.prepare(&input, key)?;
        stats.count(p.kind);
        let data = if let Some(cp) = checkpoint.as_deref_mut() {
            let path = cp.shard_path(i, ".bin");
            std::fs::write(&path, &p.data)?;
            let mut extra = Map::new();
            extra.insert("qtype".into(), p.qtype.name().into());
            extra.insert("kind".into(), p.kind.into());
            cp.record_tensor(i, key, extra)?;
            TensorData::File(path, p.data.len() as u64)
        } else {
            TensorData::Owned(p.data)
        };
        writer.add_tensor(key, p.shape, p.qtype, data)?;
    }
    writer.write(req.output_path)?;
    Ok(stats)
}
