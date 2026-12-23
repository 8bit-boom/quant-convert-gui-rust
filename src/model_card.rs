//! Hugging Face model card for a finished conversion, written next to the
//! output as `<output stem>.README.md`.

use crate::util::{file_name, file_stem};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct CardInfo {
    /// ctq | int4 | grouped_int8 | gguf_image | gguf_llm
    pub kind: String,
    pub output_path: String,
    pub source: String,
    pub base_model: String,
    pub quant_label: String,
    pub pipeline_tag: String,
    pub settings: Vec<(String, String)>,
    pub summary: Vec<String>,
    pub command: String,
    pub notes: Vec<String>,
}

fn usage(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "ctq" => "This is a `.safetensors` checkpoint quantized with [convert_to_quant](https://github.com/silveroxides/convert_to_quant). Per-layer quantization metadata (`comfy_quant`) is stored in the file when that option was enabled, which lets loaders that understand it pick the right kernels. Use a ComfyUI build that supports quantized checkpoints of this format and load it like any other diffusion model checkpoint.",
        "int4" => "This is a `.safetensors` checkpoint with real INT4 ConvRot layers in [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)'s layout; layers whose shape does not suit INT4 fall back to INT8 or stay at full precision (see the summary above). It needs a loader that understands comfy-kitchen's quantized layouts - plain loaders will not read it.",
        "grouped_int8" => "This is a `.safetensors` checkpoint with grouped-scale ConvRot layers that run through INT8 math (ComfyUI's `w3a8_int8`, `asym_w4a8_int8` or `w5a8_int8`), in [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)'s layout. Load it with a ComfyUI recent enough to know the format (0.47 or newer for 3- and 5-bit); plain loaders will not read it.",
        "gguf_image" => "Put the file in `ComfyUI/models/unet/` and load it with the **Unet Loader (GGUF)** node from [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), or use a runtime that supports this architecture, such as [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp). Text encoder and VAE are separate files and are not part of this GGUF.",
        "gguf_llm" => "Run it with [llama.cpp](https://github.com/ggml-org/llama.cpp), e.g. `llama-cli -m {file} -p \"Hello\"`, or load it in any llama.cpp-based app (LM Studio, Ollama via a Modelfile, etc.).",
        _ => return None,
    })
}

fn kind_tags(kind: &str) -> &'static [&'static str] {
    match kind {
        "ctq" => &["quantized", "safetensors", "convert-to-quant"],
        "int4" => &["quantized", "safetensors", "int4"],
        "grouped_int8" => &["quantized", "safetensors", "int8"],
        "gguf_image" => &["quantized", "gguf"],
        _ => &["quantized", "gguf", "llama.cpp"],
    }
}

fn human(n: u64) -> String {
    if n as f64 >= 1e8 {
        format!("{:.2} GB", n as f64 / 1e9)
    } else {
        format!("{:.1} MB", n as f64 / 1e6)
    }
}

fn valid_repo_id(s: &str) -> bool {
    let re = fancy_regex::Regex::new(r"^[A-Za-z0-9][\w.\-]*/[\w.\-]+$").expect("static regex");
    re.is_match(s).unwrap_or(false)
}

pub fn card_path(output_path: impl AsRef<Path>) -> PathBuf {
    let p = output_path.as_ref();
    p.with_file_name(format!("{}.README.md", file_stem(p)))
}

pub fn render(info: &CardInfo, size_bytes: Option<u64>) -> anyhow::Result<String> {
    let usage = usage(&info.kind).ok_or_else(|| anyhow::anyhow!("unknown card kind {:?}", info.kind))?;
    let out = Path::new(&info.output_path);
    let base = info.base_model.trim();
    let has_base = valid_repo_id(base);

    let mut fm = vec!["---".to_string()];
    if has_base {
        fm.push(format!("base_model: {base}"));
        fm.push("base_model_relation: quantized".into());
    }
    if info.kind.starts_with("gguf") {
        fm.push("library_name: gguf".into());
    }
    if !info.pipeline_tag.is_empty() {
        fm.push(format!("pipeline_tag: {}", info.pipeline_tag));
    }
    fm.push("tags:".into());
    fm.extend(kind_tags(&info.kind).iter().map(|t| format!("- {t}")));
    fm.push("---".into());

    let mut b: Vec<String> = vec![format!("# {}", file_stem(out)), String::new()];
    b.push(if has_base {
        format!("Quantized version of [{base}](https://huggingface.co/{base}).")
    } else if !info.source.is_empty() {
        let n = file_name(info.source.trim_end_matches(['/', '\\']));
        format!("Quantized from `{}`.", if n.is_empty() { info.source.clone() } else { n })
    } else {
        "Quantized model.".into()
    });
    let add = |b: &mut Vec<String>, lines: &[&str]| b.extend(lines.iter().map(|s| s.to_string()));
    add(&mut b, &["", "Made with [quant-convert-gui](https://github.com/8bit-boom/quant-convert-gui).", ""]);
    add(&mut b, &["## Files", "", "| File | Size |", "|---|---|"]);
    let size = size_bytes.filter(|s| *s > 0).map(human).unwrap_or_else(|| "n/a".into());
    b.push(format!("| `{}` | {size} |", file_name(out)));
    add(&mut b, &["", "## Quantization", ""]);
    let mut rows: Vec<(&str, &str)> = Vec::new();
    if !info.quant_label.is_empty() {
        rows.push(("Format", &info.quant_label));
    }
    rows.extend(info.settings.iter().filter(|(_, v)| !v.trim().is_empty()).map(|(k, v)| (k.as_str(), v.as_str())));
    if !rows.is_empty() {
        add(&mut b, &["| Setting | Value |", "|---|---|"]);
        b.extend(rows.iter().map(|(k, v)| format!("| {k} | {} |", v.replace('|', "\\|").replace('\n', " "))));
        b.push(String::new());
    }
    if !info.summary.is_empty() {
        add(&mut b, &["What the converter reported:", ""]);
        b.extend(info.summary.iter().map(|s| format!("- {s}")));
        b.push(String::new());
    }
    if !info.command.is_empty() {
        add(&mut b, &["Command used:", "", "```", &info.command, "```", ""]);
    }
    add(&mut b, &["## Usage", ""]);
    b.push(usage.replace("{file}", &file_name(out)));
    add(
        &mut b,
        &[
            "",
            "## Quality",
            "",
            "No quality evaluation (perplexity, KL divergence, image comparisons) has been run on this file. \
         Quantization is lossy; compare against the original for your own use case.",
            "",
        ],
    );
    b.extend(info.notes.iter().map(|n| format!("- {n}")));
    if !info.notes.is_empty() {
        b.push(String::new());
    }
    add(&mut b, &["## License", ""]);
    let tail = if has_base {
        format!("Check the [original model page](https://huggingface.co/{base}) and set the `license:` field above to match before publishing.")
    } else {
        "Check the original model's page and add the matching `license:` field above before publishing.".into()
    };
    b.push(format!("A quantized file inherits the license of the model it was made from. {tail}"));
    b.push(String::new());
    Ok(fm.join("\n") + "\n\n" + &b.join("\n"))
}

/// Writes the card next to the output; returns its path.
pub fn write_card(info: &CardInfo) -> anyhow::Result<PathBuf> {
    let size = std::fs::metadata(&info.output_path).ok().filter(|m| m.is_file()).map(|m| m.len());
    let path = card_path(&info.output_path);
    std::fs::write(&path, render(info, size)?)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_has_base_model_only_for_valid_ids() {
        let mut info = CardInfo { kind: "gguf_llm".into(), output_path: "/m/x-Q8_0.gguf".into(), ..Default::default() };
        info.base_model = "not a repo".into();
        assert!(!render(&info, None).unwrap().contains("base_model:"));
        info.base_model = "org/model".into();
        let text = render(&info, Some(2_000_000_000)).unwrap();
        assert!(text.contains("base_model: org/model") && text.contains("| `x-Q8_0.gguf` | 2.00 GB |"));
        assert!(text.contains("llama-cli -m x-Q8_0.gguf"));
        assert_eq!(card_path("/m/x-Q8_0.gguf"), PathBuf::from("/m/x-Q8_0.README.md"));
    }
}
