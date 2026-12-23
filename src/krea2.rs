//! Krea 2 (Raw / Turbo) image DiT to GGUF for ComfyUI, the K-quant plan
//! analysis, and the tensor-type plan for a patched llama-quantize.
//!
//! The GGUF holds only the diffusion transformer (`arch = krea2`, ComfyUI
//! tensor names); the text encoder and VAE stay separate safetensors.

use crate::checkpoint_file::Checkpoint;
use crate::gguf::quantize::{dequantize, quantize};
use crate::gguf::types::file_type_id;
use crate::gguf::{GgmlType, GgufFile, GgufWriter, TensorData, Value, QUANT_VERSION};
use crate::kquant_plan as kp;
use crate::util::{compile_regex, file_name, re_search};
use safetensors::Dtype;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::Instant;

/// K-quant labels (as listed on Hugging Face) -> the one ggml type they store.
const KQUANT_LABELS: &[(&str, &str)] = &[
    ("q2_k", "Q2_K"),
    ("q2_k_l", "Q2_K"),
    ("q3_k_s", "Q3_K"),
    ("q3_k_m", "Q3_K"),
    ("q3_k_l", "Q3_K"),
    ("q4_k_s", "Q4_K"),
    ("q4_k_m", "Q4_K"),
    ("q4_k_l", "Q4_K"),
    ("q5_k_s", "Q5_K"),
    ("q5_k_m", "Q5_K"),
    ("q5_k_l", "Q5_K"),
    ("q6_k", "Q6_K"),
    ("q6_k_l", "Q6_K"),
];
pub const QUANT_CHOICES: &[&str] = &[
    "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "q2_k", "q2_k_l", "q3_k_s", "q3_k_m", "q3_k_l", "q4_k_s", "q4_k_m",
    "q4_k_l", "q5_k_s", "q5_k_m", "q5_k_l", "q6_k", "q6_k_l", "bf16", "f16",
];
pub const HIPREC_PREFIXES: &[&str] = &["first.", "last.", "tproj.", "tmlp.", "txtmlp.", "txtfusion.projector."];
pub const QUANT_THRESHOLD_ELEMS: u64 = 1024;

fn kquant_label(label: &str) -> Option<&'static str> {
    KQUANT_LABELS.iter().find(|(l, _)| *l == label).map(|(_, t)| *t)
}

/// llama.cpp's fallback for rows that are not a multiple of 256.
fn kquant_fallback(base: &str) -> GgmlType {
    match base {
        "Q2_K" | "Q3_K" => GgmlType::Q4_0,
        "Q4_K" => GgmlType::Q5_0,
        "Q5_K" => GgmlType::Q5_1,
        _ => GgmlType::Q8_0,
    }
}

fn type_named(name: &str) -> GgmlType {
    GgmlType::from_name(name).expect("known ggml type")
}

const RENAME_EXACT: &[(&str, &str)] = &[
    ("img_in.weight", "first.weight"),
    ("img_in.bias", "first.bias"),
    ("time_embed.linear_1.weight", "tmlp.0.weight"),
    ("time_embed.linear_1.bias", "tmlp.0.bias"),
    ("time_embed.linear_2.weight", "tmlp.2.weight"),
    ("time_embed.linear_2.bias", "tmlp.2.bias"),
    ("time_mod_proj.weight", "tproj.1.weight"),
    ("time_mod_proj.bias", "tproj.1.bias"),
    ("txt_in.norm.weight", "txtmlp.0.scale"),
    ("txt_in.linear_1.weight", "txtmlp.1.weight"),
    ("txt_in.linear_1.bias", "txtmlp.1.bias"),
    ("txt_in.linear_2.weight", "txtmlp.3.weight"),
    ("txt_in.linear_2.bias", "txtmlp.3.bias"),
    ("final_layer.norm.weight", "last.norm.scale"),
    ("final_layer.linear.weight", "last.linear.weight"),
    ("final_layer.linear.bias", "last.linear.bias"),
    ("final_layer.scale_shift_table", "last.modulation.lin"),
];

const RENAME_PATTERNS: &[(&str, &str)] = &[
    (r"^text_fusion\.", "txtfusion."),
    (r"^transformer_blocks\.(\d+)\.", "blocks.$1."),
    (r"\.norm1\.weight$", ".prenorm.scale"),
    (r"\.norm2\.weight$", ".postnorm.scale"),
    (r"\.attn\.to_q\.weight$", ".attn.wq.weight"),
    (r"\.attn\.to_k\.weight$", ".attn.wk.weight"),
    (r"\.attn\.to_v\.weight$", ".attn.wv.weight"),
    (r"\.attn\.to_gate\.weight$", ".attn.gate.weight"),
    (r"\.attn\.to_out\.0\.weight$", ".attn.wo.weight"),
    (r"\.attn\.norm_q\.weight$", ".attn.qknorm.qnorm.scale"),
    (r"\.attn\.norm_k\.weight$", ".attn.qknorm.knorm.scale"),
    (r"\.ff\.", ".mlp."),
];

pub struct Renamer {
    patterns: Vec<(fancy_regex::Regex, &'static str)>,
    table: fancy_regex::Regex,
}

impl Default for Renamer {
    fn default() -> Self {
        let re = |p: &str| compile_regex(p).expect("static pattern");
        Self {
            patterns: RENAME_PATTERNS.iter().map(|(p, r)| (re(p), *r)).collect(),
            table: re(r"^transformer_blocks\.(\d+)\.scale_shift_table$"),
        }
    }
}

impl Renamer {
    /// HF diffusers key -> ComfyUI key.
    pub fn rename(&self, key: &str) -> String {
        if let Some((_, new)) = RENAME_EXACT.iter().find(|(k, _)| *k == key) {
            return new.to_string();
        }
        if let Ok(Some(m)) = self.table.captures(key) {
            return format!("blocks.{}.mod.lin", &m[1]);
        }
        let mut name = key.to_string();
        for (re, to) in &self.patterns {
            name = re.replace_all(&name, *to).into_owned();
        }
        name
    }
}

fn looks_like_diffusers(keys: &[String]) -> bool {
    keys.iter().any(|k| ["transformer_blocks.", "img_in.", "time_embed."].iter().any(|p| k.starts_with(p)))
}

/// The ggml type for one tensor. `quant` applies to big 2-D BF16 linears only.
fn pick_type(
    name: &str,
    shape: &[u64],
    source: Dtype,
    quant: Option<&str>,
    plan: Option<&BTreeMap<String, String>>,
) -> GgmlType {
    let n: u64 = if shape.is_empty() { 0 } else { shape.iter().product() };
    if shape.len() <= 1 || n <= QUANT_THRESHOLD_ELEMS || HIPREC_PREFIXES.iter().any(|p| name.starts_with(p)) {
        return GgmlType::F32;
    }
    let big_bf16 = source == Dtype::BF16 && shape.len() == 2;
    let width = shape[shape.len() - 1];
    if big_bf16 {
        if let Some(t) = plan.and_then(|p| p.get(name)) {
            if (kp::LADDER.contains(&t.as_str()) && t != "Q8_0" && width.is_multiple_of(256))
                || (t == "Q8_0" && width.is_multiple_of(32))
            {
                return type_named(t);
            }
        }
        if let Some(q) = quant {
            if let Some(base) = kquant_label(q) {
                if width.is_multiple_of(256) {
                    return type_named(base);
                }
                if width.is_multiple_of(32) {
                    return kquant_fallback(base);
                }
            } else if width.is_multiple_of(32) {
                return type_named(&q.to_uppercase());
            }
        }
    }
    if source == Dtype::BF16 {
        GgmlType::BF16
    } else {
        GgmlType::F16
    }
}

struct Source {
    file: Checkpoint,
    keys: Vec<String>,
    renamer: Option<Renamer>,
}

impl Source {
    fn open(src: &Path, log: &mut dyn FnMut(&str)) -> anyhow::Result<Self> {
        let len = std::fs::metadata(src).map_or(0, |m| m.len());
        log(&format!("source: {} ({:.2} GB)\n", src.display(), len as f64 / 1e9));
        let file = Checkpoint::open(src).map_err(|e| {
            anyhow::anyhow!("{e}\nIf the file is cut short, compare its size with the original and download it again.")
        })?;
        let mut keys = file.keys().to_vec();
        keys.sort();
        let renamer = looks_like_diffusers(&keys).then(Renamer::default);
        Ok(Self { file, keys, renamer })
    }

    fn name(&self, key: &str) -> String {
        self.renamer.as_ref().map_or_else(|| key.to_string(), |r| r.rename(key))
    }

    /// Shape as written to the GGUF (modulation tables are flattened).
    fn shape(&self, name: &str, shape: &[usize]) -> Vec<u64> {
        if name.ends_with(".mod.lin") && shape.len() == 2 {
            vec![(shape[0] * shape[1]) as u64]
        } else {
            shape.iter().map(|&d| d as u64).collect()
        }
    }
}

pub struct Convert<'a> {
    pub src: &'a Path,
    pub dst: &'a Path,
    /// one of QUANT_CHOICES
    pub quant: &'a str,
    pub arch: &'a str,
    pub plan: Option<&'a BTreeMap<String, String>>,
}

pub fn convert(
    req: &Convert,
    stopped: &dyn Fn() -> bool,
    log: &mut dyn FnMut(&str),
) -> anyhow::Result<BTreeMap<String, usize>> {
    anyhow::ensure!(QUANT_CHOICES.contains(&req.quant), "unknown quant type {:?}", req.quant);
    let quant = (req.quant != "bf16").then_some(req.quant);
    let st = Source::open(req.src, log)?;
    if st.renamer.is_some() {
        log("source looks like HF diffusers naming - applying rename map\n");
    }
    anyhow::ensure!(
        st.keys.iter().any(|k| k.ends_with("attn.wq.weight") || k.contains("transformer_blocks.0.attn.to_q")),
        "not a Krea 2 transformer checkpoint - no attn.wq/to_q keys found"
    );

    let name = req.quant.to_uppercase();
    // bartowski-style _L names have no file type: label them with the _M type of the family
    let file_type = file_type_id(&name)
        .or_else(|| file_type_id(&format!("{}_M", &name[..name.len() - 2])))
        .or_else(|| file_type_id(kquant_label(req.quant).unwrap_or(&name)))
        .ok_or_else(|| anyhow::anyhow!("no GGUF file type for {:?}", req.quant))?;

    if let Some(plan) = req.plan {
        let names: std::collections::HashSet<String> = st.keys.iter().map(|k| st.name(k)).collect();
        let hit = plan.keys().filter(|n| names.contains(*n)).count();
        anyhow::ensure!(
            hit > 0,
            "the plan file matches no tensor of this model (was it made for a different checkpoint?)"
        );
        let extra =
            if hit < plan.len() { format!(" ({} do not and are ignored)", plan.len() - hit) } else { String::new() };
        log(&format!("plan: {hit} of {} entries match tensors in this file{extra}\n", plan.len()));
    }

    let mut writer = GgufWriter::new(req.arch);
    writer.set("general.quantization_version", Value::U32(QUANT_VERSION));
    writer.set("general.file_type", Value::U32(file_type));
    if let Some(cfg) = st.file.metadata.get("config").filter(|c| !c.is_empty()) {
        writer.set("config", Value::str(cfg.clone()));
    }

    let mut stats: BTreeMap<String, usize> = BTreeMap::new();
    let t0 = Instant::now();
    let total = st.keys.len();
    for (i, key) in st.keys.iter().enumerate() {
        anyhow::ensure!(!stopped(), "stopped by the user");
        let t = st.file.tensor(key)?;
        anyhow::ensure!(
            !matches!(t.dtype, Dtype::F8_E4M3 | Dtype::F8_E5M2),
            "{key}: FP8 source is not supported by this converter - use the BF16 repackaging \
             (Comfy-Org/Krea-2 diffusion_models/*_bf16.safetensors)"
        );
        let name = st.name(key);
        let shape = st.shape(&name, t.shape);
        let qtype = pick_type(&name, &shape, t.dtype, quant, req.plan);
        let packed = if qtype == GgmlType::BF16 && t.dtype == Dtype::BF16 {
            t.data.to_vec()
        } else {
            let data = t.to_f32()?;
            let width = shape.last().map_or(1, |&w| w as usize);
            quantize(&data, width, qtype)
                .ok_or_else(|| anyhow::anyhow!("{name}: {} can't encode rows of {width} values", qtype.name()))?
        };
        writer.add_tensor(&name, shape, qtype, TensorData::Owned(packed))?;
        *stats.entry(qtype.name().to_string()).or_default() += 1;
        if (i + 1) % 50 == 0 || i + 1 == total {
            log(&format!(
                "[{:6.1}s] {}/{total} {name} {:?}->{}\n",
                t0.elapsed().as_secs_f64(),
                i + 1,
                t.dtype,
                qtype.name()
            ));
        }
    }
    writer.write(req.dst)?;
    let size = std::fs::metadata(req.dst)?.len();
    log(&format!("done: {} ({:.2} GB, {total} tensors)\n", req.dst.display(), size as f64 / 1e9));
    log(&format!("type histogram: {stats:?}\n"));
    Ok(stats)
}

pub struct Analyze<'a> {
    pub src: &'a Path,
    pub out: &'a Path,
    pub budget_gb: Option<f64>,
    pub budget_like: &'a str,
    pub floor: &'a str,
    pub ceiling: &'a str,
    pub sample_rows: usize,
}

fn bytes_per_elem(t: GgmlType) -> f64 {
    match t {
        GgmlType::F16 | GgmlType::BF16 => 2.0,
        GgmlType::Q4_0 => 18.0 / 32.0,
        GgmlType::Q4_1 => 20.0 / 32.0,
        GgmlType::Q5_0 => 22.0 / 32.0,
        GgmlType::Q5_1 => 24.0 / 32.0,
        GgmlType::Q8_0 => 34.0 / 32.0,
        _ => 4.0,
    }
}

/// Measure the real K-quant error of every quantizable linear on a row sample
/// and write a mixed per-tensor plan. Converts nothing.
pub fn analyze(req: &Analyze, stopped: &dyn Fn() -> bool, log: &mut dyn FnMut(&str)) -> anyhow::Result<()> {
    let ladder_name = |s: &str| kquant_label(&s.to_lowercase()).map_or_else(|| s.to_uppercase(), str::to_string);
    let st = Source::open(req.src, log)?;
    let like = ladder_name(req.budget_like);
    let sample_rows = req.sample_rows.max(8);

    let mut entries: Vec<kp::TensorEntry> = Vec::new();
    let mut fixed_bytes = 0u64;
    for key in &st.keys {
        let t = st.file.tensor(key)?;
        let name = st.name(key);
        let shape = st.shape(&name, t.shape);
        let qtype = pick_type(&name, &shape, t.dtype, Some("q4_k_m"), None);
        if qtype == GgmlType::Q4_K {
            let (rows, cols) = (shape[0] as usize, shape[1] as usize);
            let file = &st.file;
            entries.push(kp::TensorEntry {
                name,
                rows,
                cols,
                get_rows: Box::new(move |idx| {
                    let t = file.tensor(key)?;
                    let row_bytes = t.data.len() / rows.max(1);
                    let mut out = Vec::with_capacity(idx.len() * cols);
                    for &r in idx {
                        let data = &t.data[r * row_bytes..(r + 1) * row_bytes];
                        let row = crate::checkpoint_file::TensorRef { dtype: t.dtype, shape: t.shape, data };
                        out.extend(row.to_f32()?);
                    }
                    Ok(out)
                }),
            });
        } else {
            let n: u64 = if shape.is_empty() { 0 } else { shape.iter().product() };
            fixed_bytes += (n as f64 * bytes_per_elem(qtype)) as u64;
        }
    }
    anyhow::ensure!(
        !entries.is_empty(),
        "no quantizable 2-D BF16 linears with a row length that is a multiple of 256 were found \
         (the analysis needs a BF16 source)"
    );
    log(&format!(
        "analyzing {} tensors at {} on {sample_rows} sampled rows each - weights only, no images\n",
        entries.len(),
        kp::LADDER.join(", ")
    ));
    let t0 = Instant::now();
    let (measures, skipped) = kp::measure(
        &entries,
        sample_rows,
        &mut |i, n, name| {
            if i % 20 == 0 || i == n {
                log(&format!("[{:6.1}s] {i}/{n} {name}\n", t0.elapsed().as_secs_f64()));
            }
        },
        stopped,
    )?;
    // non-finite weights are left to the default rule (counted as BF16)
    let sizes: HashMap<&str, u64> = entries.iter().map(|e| (e.name.as_str(), (e.rows * e.cols * 2) as u64)).collect();
    fixed_bytes += skipped.iter().filter_map(|n| sizes.get(n.as_str())).sum::<u64>();
    if !skipped.is_empty() {
        log(&format!("warning: {} tensor(s) contain non-finite values and were left out of the plan\n", skipped.len()));
    }
    let (budget, note) = match req.budget_gb.filter(|g| *g > 0.0) {
        Some(gb) => ((gb * 1e9) as u64, format!("{gb} GB")),
        None => (kp::uniform(&measures, &like, fixed_bytes).0, format!("the size of a uniform {like}")),
    };
    let (floor, ceiling) = (ladder_name(req.floor), ladder_name(req.ceiling));
    let plan = kp::allocate(&measures, budget, fixed_bytes, &floor, &ceiling)?;
    log(&format!("\n{}\n", kp::report(&measures, &plan, fixed_bytes)));
    log(&format!(
        "\n(budget = {note}; other layers (norms, conditioning, odd shapes) are counted at their default size, {:.2} GB)\n",
        fixed_bytes as f64 / 1e9
    ));
    let meta = serde_json::json!({
        "source": file_name(req.src), "budget": note, "sample_rows": sample_rows,
        "floor": req.floor, "ceiling": req.ceiling, "tensors": measures.len(),
    });
    kp::save_plan(req.out, &plan, meta)?;
    log(&format!("plan written: {}\n", req.out.display()));
    Ok(())
}

// ---------------------------------------------------------------------------
// tensor-type plan for a krea2-patched llama-quantize
// ---------------------------------------------------------------------------

const PROXIES: [GgmlType; 3] = [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q8_0];
const MAX_SCORE_ROWS: usize = 4096;
const TIERS: [&str; 4] = ["Q6_K", "Q5_K", "Q4_K", "Q3_K"];

/// (tensor name, Q4_0 / Q5_0 error ratio), most sensitive first. A stand-in
/// for an importance matrix, which diffusion transformers don't have.
pub fn score_tensors(gguf: &Path) -> anyhow::Result<Vec<(String, f64)>> {
    let file = GgufFile::open(gguf)?;
    let mut scored = Vec::new();
    for t in &file.tensors {
        if t.shape.len() != 2
            || t.elements() <= QUANT_THRESHOLD_ELEMS
            || HIPREC_PREFIXES.iter().any(|p| t.name.starts_with(p))
            || !matches!(t.ttype, GgmlType::BF16 | GgmlType::F32 | GgmlType::F16 | GgmlType::Q8_0)
        {
            continue;
        }
        let width = t.shape[1] as usize;
        if !width.is_multiple_of(32) {
            continue;
        }
        let all = dequantize(file.data(t), t.ttype)?;
        let rows = t.shape[0] as usize;
        let data: Vec<f32> = if rows > MAX_SCORE_ROWS {
            all.chunks(width).step_by(rows / MAX_SCORE_ROWS).take(MAX_SCORE_ROWS).flatten().copied().collect()
        } else {
            all
        };
        let mut errs = HashMap::new();
        for p in PROXIES {
            if p == t.ttype {
                continue;
            }
            let Some(packed) = quantize(&data, width, p) else { continue };
            let back = dequantize(&packed, p)?;
            let sum: f64 = data.iter().zip(&back).map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2)).sum();
            errs.insert(p.name(), sum / data.len() as f64);
        }
        let (Some(coarse), Some(fine)) = (errs.get("Q4_0"), errs.get("Q5_0").or_else(|| errs.get("Q8_0"))) else {
            continue;
        };
        if errs.len() >= 2 {
            scored.push((t.name.clone(), coarse / fine.max(1e-12)));
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(scored)
}

/// Tier tensors onto the K ladder by sensitivity rank.
pub fn plan_assignment(scored: &[(String, f64)], target_bpw: f64) -> BTreeMap<String, &'static str> {
    let frac_top = (target_bpw.clamp(3.0, 6.0) - 3.0) / 3.0;
    let cuts = [frac_top * 0.5, frac_top, (1.0 + frac_top) / 2.0];
    scored
        .iter()
        .enumerate()
        .map(|(rank, (name, _))| {
            let r = rank as f64 / scored.len() as f64;
            let tier = cuts.iter().position(|c| r < *c).unwrap_or(3);
            (name.clone(), TIERS[tier])
        })
        .collect()
}

/// llama.cpp matches the names as regexes, so they are escaped.
pub fn render_tensor_types(assignment: &BTreeMap<String, &'static str>) -> String {
    assignment.iter().map(|(n, t)| format!("{}={t}\n", fancy_regex::escape(n))).collect()
}

/// Whether `text` (a tensor name) is one the plan file would match.
pub fn matches_rule(rule_name: &str, text: &str) -> bool {
    compile_regex(rule_name).is_ok_and(|re| re_search(&re, text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renames_diffusers_keys() {
        let r = Renamer::default();
        assert_eq!(r.rename("transformer_blocks.3.attn.to_q.weight"), "blocks.3.attn.wq.weight");
        assert_eq!(r.rename("transformer_blocks.3.ff.up.weight"), "blocks.3.mlp.up.weight");
        assert_eq!(r.rename("transformer_blocks.12.scale_shift_table"), "blocks.12.mod.lin");
        assert_eq!(r.rename("img_in.weight"), "first.weight");
        assert_eq!(r.rename("text_fusion.projector.weight"), "txtfusion.projector.weight");
    }

    #[test]
    fn type_rules() {
        let t = |name: &str, shape: &[u64], q: &str| pick_type(name, shape, Dtype::BF16, Some(q), None);
        assert_eq!(t("blocks.0.attn.wq.weight", &[64, 512], "q4_k_m"), GgmlType::Q4_K);
        assert_eq!(t("blocks.0.attn.wq.weight", &[64, 64], "q4_k_m"), GgmlType::Q5_0);
        assert_eq!(t("blocks.0.attn.wq.weight", &[64, 33], "q8_0"), GgmlType::BF16);
        assert_eq!(t("first.weight", &[64, 512], "q8_0"), GgmlType::F32);
        assert_eq!(t("blocks.0.prenorm.scale", &[4096], "q8_0"), GgmlType::F32);
    }

    #[test]
    fn tiers_follow_the_target() {
        let scored: Vec<(String, f64)> = (0..10).map(|i| (format!("t{i}.weight"), 10.0 - i as f64)).collect();
        assert!(plan_assignment(&scored, 6.0).values().all(|t| *t == "Q6_K" || *t == "Q5_K"));
        let low = plan_assignment(&scored, 3.0);
        assert_eq!((low["t0.weight"], low["t9.weight"]), ("Q4_K", "Q3_K"));
        let text = render_tensor_types(&low);
        let first = text.lines().next().unwrap().split('=').next().unwrap();
        assert!(matches_rule(first, "t0.weight") && !matches_rule(first, "t0Xweight"));
    }
}
