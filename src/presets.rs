//! ctq's model presets, the video/audio model family catalog, and GPU profiles.

use crate::util::{capture, default_python, re_search};
use serde_json::Value;
use std::collections::BTreeMap;
use std::process::Command;
use std::sync::OnceLock;

#[derive(Debug, Clone, Default)]
pub struct PresetInfo {
    pub help: String,
    pub category: String,
    pub exclude: Vec<String>,
    pub highprec: Vec<String>,
    pub remove: Vec<String>,
}

pub type Filters = BTreeMap<String, PresetInfo>;

const KREA2_HIGHPREC: &[&str] = &["firs", "las", "tml", "txtfusion", "last.modulatio", "tpro"];

const FLUX3_HIGHPREC: &[&str] = &["stream_modulation", "emb_in", "txt_in", "time_in", "final_layer"];
const MOSSIMAGE_HIGHPREC: &[&str] =
    &["video_embedder", "text_embedder.proj", "time_embedding", "modulation", "final_linear_video"];

const FALLBACK: &[(&str, &str, &str)] = &[
    ("gemma4", "text", "Gemma4 text/multimodal model: skip audio, per_layer_input_gate, per_layer_projection, vision, multi_modal_projector"),
    ("qwen_vlm", "text", "Qwen VLM family: skip first/last language layers, embeddings, MTP, and the full visual encoder"),
    ("qwen35", "text", "Compatibility alias for --qwen_vlm"),
    ("t5xxl", "text", "T5-XXL text encoder: skip norms/biases, remove decoder layers"),
    ("mistral", "text", "Mistral text encoder exclusions"),
    ("visual", "text", "Visual encoder: skip MLP layers (down/up/gate proj)"),
    ("generic_text", "text", "Generic text encoder: skip MLP layers (down/up/gate proj)"),
    ("anima", "diffusion", "Anima diffusion model: keep first blocks, adaln_modulation, final/embedding layers high-precision"),
    ("lens", "diffusion", "LENS diffusion model: keep time_text_embed, img_in, norm_out, proj_out, some mod layers high-precision"),
    ("flux2", "diffusion", "Flux.2: keep modulation/guidance/time/final layers high-precision"),
    ("flux3", "diffusion", "Flux.3: keep input/time/stream-modulation/final layers high-precision"),
    ("distillation_large", "diffusion", "Chroma/distilled (large): keep distilled_guidance, final, img/txt_in high-precision"),
    ("distillation_small", "diffusion", "Chroma/distilled (small): keep only distilled_guidance high-precision"),
    ("nerf_large", "diffusion", "NeRF (large): keep nerf_blocks, distilled_guidance, txt_in high-precision"),
    ("nerf_small", "diffusion", "NeRF (small): keep nerf_blocks, distilled_guidance high-precision"),
    ("radiance", "diffusion", "Radiance model: keep img_in_patch, nerf_final_layer high-precision"),
    ("krea2", "diffusion", "Krea2 / txtfusion-style models: keep firs, las, tml, txtfusion, last.modulation, tpro layers high-precision"),
    ("ideogram4", "diffusion", "Ideogram4: keep embed_image_indicator, t_embedding, adaln_proj, final_layer, input_proj layers high-precision"),
    ("wan", "video", "WAN video model: skip embeddings, encoders, head"),
    ("hunyuan", "video", "Hunyuan Video 1.5: skip layernorm, attn norms, vision_in"),
    ("minimaxh3", "video", "MiniMax H3: keep patch/condition/final/time and token-refiner layers high-precision"),
    ("qwen", "image", "Qwen Image: skip added norms, keep time_text_embed high-precision"),
    ("zimage", "image", "Z-Image: skip cap_embedder/norms, keep x_embedder/final high-precision"),
    ("zimage_refiner", "image", "Z-Image Refiner: keep context/noise refiner high-precision"),
    ("mossimage", "image", "MOSS-Image: keep embedder/time/modulation/output layers high-precision"),
    ("boogu", "image", "Boogu: keep image_index_embedding, ref_image_patch_embedder, time_caption_embed, x_embedder high-precision"),
    ("ltxv2", "video", "LTXv2: keep some transformer blocks high-precision and exclude vae and vocoder"),
];

fn strings(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

pub fn fallback_filters() -> Filters {
    FALLBACK
        .iter()
        .map(|(name, category, help)| {
            let kept: &[&str] = match *name {
                "krea2" => KREA2_HIGHPREC,
                "flux3" => FLUX3_HIGHPREC,
                "mossimage" => MOSSIMAGE_HIGHPREC,
                _ => &[],
            };
            let highprec = kept.iter().map(|s| s.to_string()).collect();
            (
                name.to_string(),
                PresetInfo { help: help.to_string(), category: category.to_string(), highprec, ..Default::default() },
            )
        })
        .collect()
}

/// The live registry from the installed convert_to_quant, if it can be asked.
fn live_filters() -> Option<Filters> {
    const SCRIPT: &str =
        "import json\nfrom convert_to_quant.constants import MODEL_FILTERS as F\nprint(json.dumps(F, default=list))";
    let out = capture(Command::new(default_python()).args(["-c", SCRIPT]), std::time::Duration::from_secs(60)).ok()?;
    if !out.success {
        return None;
    }
    let data: serde_json::Map<String, Value> = serde_json::from_str(out.stdout.lines().last()?).ok()?;
    Some(
        data.into_iter()
            .map(|(name, v)| {
                let text = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("").to_string();
                let info = PresetInfo {
                    help: text("help"),
                    category: text("category"),
                    exclude: strings(v.get("exclude")),
                    highprec: strings(v.get("highprec")),
                    remove: strings(v.get("remove")),
                };
                (name, info)
            })
            .collect(),
    )
}

/// Cached for the life of the process (the app is restarted after updates).
pub fn model_filters() -> &'static Filters {
    static CACHE: OnceLock<Filters> = OnceLock::new();
    CACHE.get_or_init(|| {
        #[cfg(test)]
        return fallback_filters();
        #[cfg(not(test))]
        live_filters().unwrap_or_else(fallback_filters)
    })
}

pub fn preset_choices() -> Vec<String> {
    std::iter::once("none".to_string()).chain(model_filters().keys().cloned()).collect()
}

/// A ready-made size/accuracy mix for Krea2-style models (layer names like
/// `blocks.0.attn.wk`). Sizes and errors are for a 12B model whose plain W6A8
/// file is 11.86 GB.
pub struct Mix {
    /// Also the output file's suffix; empty for plain W6A8.
    pub id: &'static str,
    pub label: &'static str,
    pub format: &'static str,
    /// Layers kept at their original precision.
    pub exclude: &'static str,
    /// Layers converted to INT8 ConvRot inside a W6A8 file.
    pub int8: &'static str,
}

pub const MIXES: [Mix; 5] = [
    Mix { id: "", label: "Plain W6A8 - 11.9 GB, 1.89% error (measured)", format: "w6a8", exclude: "", int8: "" },
    Mix {
        id: "int8-wk-wv",
        label: "wk, wv in INT8 - about 12.0 GB, ~1.78% (estimate)",
        format: "w6a8",
        exclude: "",
        int8: r"attn\.(wk|wv)\.",
    },
    Mix {
        id: "int8-wk-wv-wo",
        label: "wk, wv, wo in INT8 - about 12.2 GB, ~1.72% (estimate)",
        format: "w6a8",
        exclude: "",
        int8: r"attn\.(wk|wv|wo)\.",
    },
    Mix {
        id: "bf16-wk-wv-int8-attn",
        label: "wk, wv in BF16, other attention INT8 - about 13.1 GB, ~1.44% (estimate)",
        format: "w6a8",
        exclude: r"attn\.(wk|wv)\.",
        int8: r"attn\.(wq|wo|gate)\.",
    },
    Mix {
        id: "int8-bf16-wk-wv",
        label: "All INT8 with wk, wv in BF16 - about 14.7 GB, ~1.20% (estimate)",
        format: "int8_convrot",
        exclude: r"attn\.(wk|wv)\.",
        int8: "",
    },
];

pub fn preset_label(name: &str) -> String {
    if name == "none" {
        return "none — no model-specific exclusions".into();
    }
    match model_filters().get(name) {
        Some(i) if !i.help.is_empty() => {
            let tag = if i.category.is_empty() { String::new() } else { format!("[{}] ", i.category) };
            format!("{name} — {tag}{}", i.help)
        }
        _ => name.to_string(),
    }
}

/// Best-effort preset suggestion from a filename or repo id.
pub fn suggest_preset(name_hint: &str) -> Option<String> {
    let lowered = name_hint.to_lowercase();
    if ["txtfusion", "krea", "kroma"].iter().any(|h| lowered.contains(h)) {
        return Some("krea2".into());
    }
    let preset = if ["flux3", "flux-3", "flux_3", "flux.3", "flux 3"].iter().any(|h| lowered.contains(h)) {
        "flux3"
    } else if ["mossimage", "moss-image", "moss_image", "moss image"].iter().any(|h| lowered.contains(h)) {
        "mossimage"
    } else {
        detect_family(&lowered)?.ctq_preset?
    };
    model_filters().contains_key(preset).then(|| preset.to_string())
}

/// A regex matching the layers `preset` would keep at full precision.
pub fn preset_highprec_regex(preset: &str) -> Option<String> {
    let kw = &model_filters().get(preset)?.highprec;
    if kw.is_empty() {
        return None;
    }
    Some(kw.iter().map(|k| fancy_regex::escape(k).into_owned()).collect::<Vec<_>>().join("|"))
}

pub struct Family {
    pub key: &'static str,
    pub label: &'static str,
    pub kind: &'static str,
    pub year: u16,
    pub author: &'static str,
    pub params_b: &'static [f64],
    pub ctq_preset: Option<&'static str>,
    pub gguf_arch: Option<&'static str>,
    pub patterns: &'static [&'static str],
    pub notes: &'static str,
}

/// Video first then audio, in catalog order.
pub const FAMILIES: &[Family] = &[
    Family { key: "wan", label: "Wan 2.1 / 2.2", kind: "video", year: 2025, author: "Alibaba - Wan-AI", params_b: &[1.3, 5.0, 14.0],
        ctq_preset: Some("wan"), gguf_arch: Some("wan"), patterns: &[r"(?<![a-z])wan[-_. ]?(?:v)?2"],
        notes: "Text/Image-to-Video. If your checkpoint ships as separate high-noise and low-noise expert files (Wan 2.2's 14B does), convert each file on its own." },
    Family { key: "hunyuan15", label: "Hunyuan Video 1.5", kind: "video", year: 2025, author: "Tencent", params_b: &[8.0],
        ctq_preset: Some("hunyuan"), gguf_arch: None, patterns: &[r"(?:hunyuan|hyvid|hy[-_]?video).*?1[._-]?5"],
        notes: "ctq's `hunyuan` preset is documented for exactly this model. GGUF export checks the tensor names against ComfyUI-GGUF's Hunyuan Video detection (written for the 2024 model); a 1.5 checkpoint that doesn't match is refused rather than mislabeled." },
    Family { key: "hunyuan1", label: "Hunyuan Video (2024)", kind: "video", year: 2024, author: "Tencent", params_b: &[12.0],
        ctq_preset: None, gguf_arch: Some("hyvid"), patterns: &[r"hunyuan[-_ ]?video", r"hyvid", r"hy[-_]?video"],
        notes: "Legacy. ctq's `hunyuan` preset is documented for Hunyuan Video 1.5, not this one, so it isn't auto-selected - pick it yourself if you want its norm exclusions." },
    Family { key: "ltx1", label: "LTX Video (2024)", kind: "video", year: 2024, author: "Lightricks", params_b: &[3.0],
        ctq_preset: None, gguf_arch: Some("ltxv"), patterns: &[r"ltx[-_ ]?(?:video|v)"],
        notes: "Legacy. ctq's `ltxv2` preset is for LTX Video 2, not this model, so none is auto-selected." },
    Family { key: "ltx2", label: "LTX Video 2", kind: "video", year: 2026, author: "Lightricks", params_b: &[19.0],
        ctq_preset: Some("ltxv2"), gguf_arch: None, patterns: &[r"ltx[-_ ]?(?:video|v)?[-_ ]?2(?![b\d])"],
        notes: "Video + audio in one model: the `ltxv2` preset keeps its audio stack (audio_vae, audio adaln/connectors) and the vocoder at full precision." },
    Family { key: "minimaxh3", label: "MiniMax H3", kind: "video", year: 2026, author: "MiniMax AI", params_b: &[33.0, 20.0],
        ctq_preset: Some("minimaxh3"), gguf_arch: None, patterns: &[r"minimax.*h3", r"h3.*minimax"],
        notes: "Any-to-Video + audio. By far the largest family here, so check the size estimate against your VRAM before converting." },
    Family { key: "acestep15", label: "Ace Step 1.5", kind: "audio", year: 2026, author: "StepFun", params_b: &[2.0],
        ctq_preset: None, gguf_arch: None, patterns: &[r"ace[-_ ]?step"], notes: "Music DiT." },
    Family { key: "minimaxmusic3", label: "MiniMax Music 3", kind: "audio", year: 2026, author: "Hailuo & MiniMax", params_b: &[2.0],
        ctq_preset: None, gguf_arch: None, patterns: &[r"minimax.*music", r"music.*minimax"], notes: "Music DiT." },
    Family { key: "yue2", label: "YuE2", kind: "audio", year: 2026, author: "Multimodal Art Projection", params_b: &[3.0],
        ctq_preset: None, gguf_arch: None, patterns: &[r"(?<![a-z])yue(?![a-z])"], notes: "Music DiT." },
];

/// First match wins, so the more specific patterns come first.
const DETECTION_ORDER: &[&str] =
    &["minimaxh3", "minimaxmusic3", "acestep15", "yue2", "ltx2", "ltx1", "hunyuan15", "hunyuan1", "wan"];

/// Generic starting point for DiT-style models with no preset of their own.
pub const GENERIC_DIT_SENSITIVE_REGEX: &str =
    r"(time_|timestep|t_embed|modul|adaln|scale_shift|final_layer|patch_embed|proj_out|proj_in|x_embed)";

pub fn family(key: &str) -> Option<&'static Family> {
    FAMILIES.iter().find(|f| f.key == key)
}

pub fn detect_family(name_hint: &str) -> Option<&'static Family> {
    let lowered = name_hint.to_lowercase();
    DETECTION_ORDER
        .iter()
        .filter_map(|k| family(k))
        .find(|f| f.patterns.iter().any(|p| re_search(&fancy_regex::Regex::new(p).expect("static regex"), &lowered)))
}

pub fn size_hint(f: &Family) -> String {
    f.params_b
        .iter()
        .map(|p| format!("{p}B ≈ {:.0} GB in BF16 → ≈ {:.0} GB as INT8/FP8", p * 2.0, p))
        .collect::<Vec<_>>()
        .join("; ")
}

pub fn family_note_markdown(f: &Family, preset_available: bool) -> String {
    let mut lines = vec![
        format!("**{}** — {}, {}, {}. {}", f.label, f.kind, f.author, f.year, f.notes),
        format!("**Size:** {} (weights only, rough).", size_hint(f)),
    ];
    lines.push(match f.ctq_preset {
        Some(p) if preset_available => format!("**ctq preset:** `{p}` selected for you (Model preset section)."),
        Some(p) => format!("**ctq preset:** `{p}` exists upstream but isn't in your installed convert_to_quant - update it to use the preset."),
        None => "**ctq preset:** none exists for this family. ctq still converts it (it only quantizes 2D linear weights, so conv/VAE/vocoder parts are left alone), but nothing keeps timestep/modulation/in-out layers at full precision for you - try **Advanced options → Exclude layers → \"Timestep, modulation & in/out projections\"** as a generic starting point, and check your checkpoint's actual layer names first.".into(),
    });
    lines.push(match f.gguf_arch {
        Some(a) => format!("**GGUF:** supported (ComfyUI-GGUF architecture `{a}`); 5D Conv3d tensors are stored as unquantized F32."),
        None => "**GGUF:** not available - ComfyUI-GGUF's loader has no architecture for this family, so a GGUF file wouldn't load. Use INT8/FP8 `.safetensors` instead.".into(),
    });
    lines.join("\n\n")
}

pub struct GpuProfile {
    pub key: &'static str,
    pub label: &'static str,
    pub recommended_format: &'static str,
    pub note: &'static str,
}

pub const GPU_PROFILES: &[GpuProfile] = &[
    GpuProfile { key: "not_sure", label: "Not sure / other / CPU", recommended_format: "int8_convrot",
        note: "INT8 ConvRot runs on any CUDA GPU (and CPU, slowly) - the safest default when you don't know the hardware." },
    GpuProfile { key: "ampere", label: "RTX 30-series / A100 (Ampere) - e.g. RTX 3080 Ti", recommended_format: "int8_convrot",
        note: "Ampere has full native INT8 tensor-core support but **no FP8 or NVFP4 hardware path** (those need Ada/Hopper/Blackwell). INT8 ConvRot is both the fastest and the best-quality low-bit option on this card. A 12GB card comfortably fits most diffusion transformers quantized to INT8 - keep **Low memory mode** on during conversion." },
    GpuProfile { key: "ada", label: "RTX 40-series / L40 / L4 (Ada Lovelace)", recommended_format: "fp8",
        note: "Ada adds hardware FP8 tensor cores. FP8 and INT8 ConvRot both run fast here; FP8 is usually a touch faster, INT8 ConvRot usually a touch more accurate." },
    GpuProfile { key: "hopper", label: "H100 / H200 (Hopper)", recommended_format: "fp8",
        note: "Same story as Ada: hardware FP8 tensor cores. FP8 and INT8 ConvRot both run fast here." },
    GpuProfile { key: "blackwell", label: "RTX 50-series / B100 / B200 (Blackwell)", recommended_format: "nvfp4",
        note: "Blackwell adds hardware NVFP4/MXFP8. NVFP4 is the newest 4-bit path; INT8 ConvRot remains a safe, broadly-compatible fallback." },
];

pub fn gpu_profile(key: &str) -> Option<&'static GpuProfile> {
    GPU_PROFILES.iter().find(|p| p.key == key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_and_suggestions() {
        assert_eq!(detect_family("Wan2.2_14B.safetensors").unwrap().key, "wan");
        assert!(detect_family("swan2.safetensors").is_none());
        assert_eq!(detect_family("ltx-video-2b.safetensors").unwrap().key, "ltx1");
        assert_eq!(detect_family("ltx-2-19b.safetensors").unwrap().key, "ltx2");
        assert_eq!(suggest_preset("kroma-v0.3.safetensors").as_deref(), Some("krea2"));
        assert_eq!(preset_highprec_regex("krea2").unwrap(), r"firs|las|tml|txtfusion|last\.modulatio|tpro");
    }

    #[test]
    fn flux3_and_moss_image_presets_are_suggested_and_keep_their_layers() {
        assert_eq!(suggest_preset("flux-3-klein.safetensors").as_deref(), Some("flux3"));
        assert_eq!(suggest_preset("MOSS-Image-SFT_bf16.safetensors").as_deref(), Some("mossimage"));
        let kept = |preset: &str, key: &str| {
            re_search(&crate::util::compile_regex(&preset_highprec_regex(preset).unwrap()).unwrap(), key)
        };
        assert!(kept("flux3", "emb_in.image.weight") && kept("flux3", "early_stream_modulations.txt.lin.weight"));
        assert!(!kept("flux3", "single_blocks.0.mlp_in.weight"));
        assert!(kept("mossimage", "text_embedder.proj.weight") && kept("mossimage", "video_head_modulation.weight"));
        assert!(!kept("mossimage", "layers.0.proj.ffn_down.weight"));
        assert!(!kept("mossimage", "text_embedder.blocks.0.proj.weight"));
    }

    #[test]
    fn mixes_never_give_a_layer_two_treatments() {
        for mix in &MIXES {
            for part in ["wq", "wk", "wv", "wo", "gate"] {
                let name = format!("blocks.0.attn.{part}.weight");
                let hit = |p: &str| !p.is_empty() && re_search(&crate::util::compile_regex(p).unwrap(), &name);
                assert!(!(hit(mix.exclude) && hit(mix.int8)), "{}: {name}", mix.label);
            }
        }
    }
}
