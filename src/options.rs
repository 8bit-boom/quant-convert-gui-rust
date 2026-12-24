//! Translate GUI form state into a `ctq` (convert_to_quant) argument list.

use crate::util::shell_quote;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ConvertOptions {
    pub input_path: String,
    pub output_path: Option<String>,
    /// "fp8" | "int8" | "w6a8" | "int4" | "nvfp4" | "mxfp8"
    pub quant_format: String,
    pub scaling_mode: String,
    pub block_size: Option<i64>,
    pub convrot: bool,
    pub convrot_group_size: i64,
    pub dynamic_convrot: bool,
    /// false => learned/AdaRound optimization
    pub simple: bool,
    pub comfy_quant: bool,
    pub save_quant_metadata: bool,
    pub low_memory: bool,
    pub full_precision_matrix_mult: bool,
    pub preset: String,
    pub exclude_layers: Option<String>,
    pub custom_layers: Option<String>,
    pub custom_type: Option<String>,
    pub custom_scaling_mode: Option<String>,
    pub custom_convrot: bool,
    pub custom_convrot_group_size: i64,
    pub custom_simple: bool,
    pub fallback: Option<String>,
    pub fallback_simple: bool,
    pub device: Option<String>,
    pub output_dtype: String,
    pub verbose: String,
    pub calib_samples: i64,
    pub optimizer: String,
    pub num_iter: i64,
    pub manual_seed: i64,
    pub fast_math: bool,
    pub loss_sync_batch: i64,
    pub snapshot_interval: i64,
    pub compile_loop: bool,
    pub extra_flags: Vec<String>,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            input_path: String::new(),
            output_path: None,
            quant_format: "int8".into(),
            scaling_mode: "row".into(),
            block_size: None,
            convrot: true,
            convrot_group_size: 256,
            dynamic_convrot: false,
            simple: true,
            comfy_quant: true,
            save_quant_metadata: true,
            low_memory: true,
            full_precision_matrix_mult: false,
            preset: "none".into(),
            exclude_layers: None,
            custom_layers: None,
            custom_type: None,
            custom_scaling_mode: None,
            custom_convrot: false,
            custom_convrot_group_size: 256,
            custom_simple: true,
            fallback: None,
            fallback_simple: false,
            device: None,
            output_dtype: "bfloat16".into(),
            verbose: "NORMAL".into(),
            calib_samples: 3072,
            optimizer: "prodigy".into(),
            num_iter: 4000,
            manual_seed: -1,
            fast_math: false,
            loss_sync_batch: 1,
            snapshot_interval: 1,
            compile_loop: false,
            extra_flags: Vec::new(),
        }
    }
}

fn set(v: &Option<String>) -> Option<&str> {
    v.as_deref().filter(|s| !s.is_empty())
}

impl ConvertOptions {
    /// ctq's plain --w6a8 / --int4 paths never receive --checkpoint-dir/--stop-file.
    /// With custom/fallback layers they go through the unified path, which does.
    pub fn supports_native_resume(&self) -> bool {
        !matches!(self.quant_format.as_str(), "w6a8" | "int4")
            || set(&self.custom_type).is_some()
            || set(&self.fallback).is_some()
    }

    /// ctq only checkpoints plain W6A8 through its mixed-precision path. Send
    /// Learned runs there with a pattern that matches no layer, so they can be
    /// stopped and resumed. `--fast_math` would crash that path.
    pub fn make_w6a8_resumable(&mut self) {
        let mixed = set(&self.custom_layers).or(set(&self.custom_type)).or(set(&self.fallback)).is_some();
        if self.quant_format == "w6a8" && !self.simple && !mixed {
            self.custom_layers = Some(MATCH_NOTHING.into());
            self.custom_type = Some("int8".into());
            self.fast_math = false;
        }
    }

    /// Whether `make_w6a8_resumable` rerouted this run.
    pub fn rerouted_for_resume(&self) -> bool {
        self.custom_layers.as_deref() == Some(MATCH_NOTHING)
    }

    /// True when any opt-in GPU speed flag that an old ctq wouldn't understand is set.
    pub fn uses_perf_flags(&self) -> bool {
        self.fast_math || self.compile_loop || self.loss_sync_batch > 1 || self.snapshot_interval > 1
    }
}

const MATCH_NOTHING: &str = "^$";
pub const CONVROT_VALID_GROUP_SIZES: [i64; 5] = [4, 16, 64, 256, 1024];
const CUSTOM_TYPES: [&str; 4] = ["fp8", "int8", "mxfp8", "nvfp4"];

pub fn validate(o: &ConvertOptions) -> Result<(), String> {
    if o.input_path.trim().is_empty() {
        return Err("Choose an input .safetensors file first.".into());
    }
    let fmt = o.quant_format.as_str();
    if !["fp8", "int8", "w6a8", "int4", "nvfp4", "mxfp8"].contains(&fmt) {
        return Err(format!("Unknown quantization format: '{fmt}'"));
    }
    let sizes = "(4, 16, 64, 256, 1024)";
    if o.convrot {
        if fmt != "int8" {
            return Err("ConvRot is only available for INT8 quantization.".into());
        }
        if o.scaling_mode != "row" {
            return Err("ConvRot requires row-wise scaling (--scaling_mode row).".into());
        }
        if !CONVROT_VALID_GROUP_SIZES.contains(&o.convrot_group_size) {
            return Err(format!("ConvRot group size must be a power of 4 ({sizes}); got {}.", o.convrot_group_size));
        }
    }
    if !["tensor", "row", "block", "block3d", "block2d"].contains(&o.scaling_mode.as_str()) {
        return Err(format!("Unknown scaling mode: '{}'", o.scaling_mode));
    }
    let (layers, ctype) = (set(&o.custom_layers), set(&o.custom_type));
    if layers.is_some() && ctype.is_none() {
        return Err("Custom layers regex is set but no custom type was chosen — ctq needs both.".into());
    }
    if ctype.is_some() && layers.is_none() {
        return Err("Custom type is set but no custom layers regex was given — ctq needs both.".into());
    }
    if let Some(t) = ctype {
        if !CUSTOM_TYPES.contains(&t) {
            return Err(format!("Unknown custom type: '{t}'"));
        }
    }
    if o.custom_convrot && ctype != Some("int8") {
        return Err("Custom-layer ConvRot only makes sense with custom type INT8.".into());
    }
    if o.custom_convrot && !CONVROT_VALID_GROUP_SIZES.contains(&o.custom_convrot_group_size) {
        return Err(format!(
            "Custom-layer ConvRot group size must be a power of 4 ({sizes}); got {}.",
            o.custom_convrot_group_size
        ));
    }
    if let Some(f) = set(&o.fallback) {
        if !CUSTOM_TYPES.contains(&f) {
            return Err(format!("Unknown fallback type: '{f}'"));
        }
    }
    Ok(())
}

/// The argument list ctq expects (excluding the program name).
pub fn build_args(o: &ConvertOptions) -> Result<Vec<String>, String> {
    validate(o)?;
    let mut a: Vec<String> = Vec::new();
    macro_rules! push {
        ($($v:expr),+) => {{ $( a.push($v.to_string()); )+ }};
    }
    push!("-i", o.input_path);
    if let Some(out) = set(&o.output_path) {
        push!("-o", out);
    }
    match o.quant_format.as_str() {
        "int8" => push!("--int8"),
        "w6a8" => push!("--w6a8"),
        "int4" => push!("--int4"),
        "nvfp4" => push!("--nvfp4"),
        "mxfp8" => push!("--mxfp8"),
        _ => {} // fp8 is ctq's default
    }
    if matches!(o.quant_format.as_str(), "fp8" | "int8") {
        push!("--scaling_mode", o.scaling_mode);
        if o.scaling_mode.starts_with("block") {
            if let Some(b) = o.block_size.filter(|b| *b != 0) {
                push!("--block_size", b);
            }
        }
    }
    if o.convrot {
        push!("--convrot", "--convrot-group-size", o.convrot_group_size);
        if o.dynamic_convrot {
            push!("--dynamic-convrot");
        }
    }
    for (flag, on) in [
        ("--simple", o.simple),
        ("--comfy_quant", o.comfy_quant),
        ("--save-quant-metadata", o.save_quant_metadata),
        ("--low-memory", o.low_memory),
        ("--full_precision_matrix_mult", o.full_precision_matrix_mult),
    ] {
        if on {
            push!(flag);
        }
    }
    if !o.preset.is_empty() && o.preset != "none" {
        push!(format!("--{}", o.preset));
    }
    if let Some(x) = set(&o.exclude_layers) {
        push!("--exclude-layers", x);
    }
    if let (Some(layers), Some(ctype)) = (set(&o.custom_layers), set(&o.custom_type)) {
        push!("--custom-layers", layers, "--custom-type", ctype);
        if let Some(m) = set(&o.custom_scaling_mode) {
            push!("--custom-scaling-mode", m);
        }
        if o.custom_convrot {
            push!("--custom-convrot", "--custom-convrot-group-size", o.custom_convrot_group_size);
        }
        if o.custom_simple {
            push!("--custom-simple");
        }
    }
    if let Some(f) = set(&o.fallback) {
        push!("--fallback", f);
        if o.fallback_simple {
            push!("--fallback-simple");
        }
    }
    if let Some(d) = set(&o.device) {
        push!("--device", d);
    }
    if !o.output_dtype.is_empty() && o.output_dtype != "bfloat16" {
        push!("--output-dtype", o.output_dtype);
    }
    if !o.verbose.is_empty() && o.verbose != "NORMAL" {
        push!("--verbose", o.verbose);
    }
    if !o.simple {
        push!("--calib_samples", o.calib_samples, "--optimizer", o.optimizer, "--num_iter", o.num_iter);
        if o.manual_seed != -1 {
            push!("--manual_seed", o.manual_seed);
        }
        if o.fast_math {
            push!("--fast_math");
        }
        if o.loss_sync_batch > 1 {
            push!("--loss_sync_batch", o.loss_sync_batch);
        }
        if o.snapshot_interval > 1 {
            push!("--snapshot_interval", o.snapshot_interval);
        }
        if o.compile_loop {
            push!("--compile_loop");
        }
    }
    a.extend(o.extra_flags.iter().cloned());
    Ok(a)
}

/// Human-readable command line, for display/copy in the UI.
pub fn format_command(o: &ConvertOptions) -> Result<String, String> {
    let mut parts = vec!["ctq".to_string()];
    parts.extend(build_args(o)?.iter().map(|a| shell_quote(a)));
    Ok(parts.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> ConvertOptions {
        ConvertOptions { input_path: "m.safetensors".into(), ..Default::default() }
    }

    #[test]
    fn default_is_int8_convrot() {
        assert_eq!(
            build_args(&base()).unwrap().join(" "),
            "-i m.safetensors --int8 --scaling_mode row --convrot --convrot-group-size 256 --simple \
             --comfy_quant --save-quant-metadata --low-memory"
        );
    }

    #[test]
    fn validation() {
        let mut o = base();
        o.quant_format = "fp8".into();
        assert!(build_args(&o).unwrap_err().contains("ConvRot is only available"));
        o.convrot = false;
        o.custom_type = Some("int8".into());
        assert!(build_args(&o).unwrap_err().contains("no custom layers regex"));
    }

    #[test]
    fn learned_flags_and_quoting() {
        let mut o = base();
        o.simple = false;
        o.manual_seed = 7;
        o.fast_math = true;
        o.exclude_layers = Some("a|b".into());
        let cmd = format_command(&o).unwrap();
        assert!(cmd.contains("--exclude-layers 'a|b'"));
        assert!(cmd.ends_with("--num_iter 4000 --manual_seed 7 --fast_math"));
    }

    #[test]
    fn learned_w6a8_takes_the_resumable_path() {
        let mut o = ConvertOptions {
            input_path: "m.safetensors".into(),
            quant_format: "w6a8".into(),
            convrot: false,
            simple: false,
            fast_math: true,
            ..ConvertOptions::default()
        };
        assert!(!o.supports_native_resume());
        o.make_w6a8_resumable();
        assert!(o.supports_native_resume() && o.rerouted_for_resume() && !o.fast_math);
        let args = build_args(&o).unwrap().join(" ");
        assert!(args.contains("--custom-layers ^$ --custom-type int8"), "{args}");

        let mut simple = ConvertOptions { quant_format: "w6a8".into(), ..ConvertOptions::default() };
        simple.make_w6a8_resumable();
        assert!(!simple.rerouted_for_resume());
    }
}
