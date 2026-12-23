//! Mixed-precision GGUF recipes (our own, not Unsloth's): ordered
//! `--tensor-type REGEX=TYPE` rules for llama-quantize, size estimates from a
//! GGUF header, and an experimental "fit to a size" from an importance matrix.

use crate::gguf::{GgmlType, GgufFile, TensorInfo, Value};
use crate::util::{compile_regex, re_search};
use serde_json::{json, Value as Json};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::path::Path;

pub const LABEL: &str = "Mixed precision (our own recipe)";
const HYBRID_ARCHS: &[&str] = &["qwen35", "qwen35moe"];
/// What the recipes and the fit may use, lowest first.
const LEVELS: &[&str] = &["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"];

pub struct Preset {
    pub id: &'static str,
    pub label: &'static str,
    pub base: &'static str,
    pub embd: &'static str,
    pub output: &'static str,
    edge: u64,
    pub summary: &'static str,
    /// (role, type in the first and last layers, type in between)
    types: [(&'static str, &'static str, &'static str); 5],
}

pub const PRESETS: &[Preset] = &[
    Preset {
        id: "mixed_4",
        label: "Mixed 4-bit (balanced)",
        base: "Q4_K_M",
        embd: "Q5_K",
        output: "Q6_K",
        edge: 3,
        summary: "about 5 bits per weight on average: the attention k / v / output at 6 bits, the other attention and ffn_down at 5, ffn_up / gate of the middle layers at 4",
        types: [("attn_kvo", "Q6_K", "Q6_K"), ("attn_q", "Q6_K", "Q5_K"), ("lin", "Q6_K", "Q5_K"), ("ffn_down", "Q6_K", "Q5_K"), ("ffn_updown", "Q5_K", "Q4_K")],
    },
    Preset {
        id: "mixed_3",
        label: "Mixed 3-bit (small)",
        base: "Q3_K_M",
        embd: "Q4_K",
        output: "Q6_K",
        edge: 2,
        summary: "about 4 bits per weight on average: ffn_up / gate of the middle layers at 3 bits, the rest at 4 to 6",
        types: [("attn_kvo", "Q6_K", "Q5_K"), ("attn_q", "Q5_K", "Q4_K"), ("lin", "Q5_K", "Q4_K"), ("ffn_down", "Q5_K", "Q4_K"), ("ffn_updown", "Q4_K", "Q3_K")],
    },
    Preset {
        id: "mixed_2",
        label: "Mixed 2-bit (smallest: short answers only)",
        base: "Q2_K",
        embd: "Q4_K",
        output: "Q6_K",
        edge: 2,
        summary: "about 3 bits per weight on average: ffn_up / gate of the middle layers at 2 bits; quality drops clearly, long answers suffer most",
        types: [("attn_kvo", "Q6_K", "Q4_K"), ("attn_q", "Q5_K", "Q3_K"), ("lin", "Q5_K", "Q4_K"), ("ffn_down", "Q5_K", "Q3_K"), ("ffn_updown", "Q3_K", "Q2_K")],
    },
];

pub const FIT_ID: &str = "mixed_fit";
pub const FIT_LABEL: &str = "Mixed: fit to a size (experimental)";
const FIT_BASE: &str = "Q2_K";
const FIT_EMBD: &str = "Q4_K";
const FIT_OUTPUT: &str = "Q6_K";

const NOT_QUANTISED: &[&str] = &[
    "_norm.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_tid2eid.weight",
    "engram_gate.weight",
    "altup",
    "laurel",
    "per_layer_model_proj",
    "ssm_conv1d",
    "shortconv.conv.weight",
];

pub fn preset(id: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.id == id)
}

/// Bits per weight of a ggml type (block bytes × 8 / block length).
fn bpw(t: &str) -> f64 {
    GgmlType::from_name(t).map_or(16.0, |t| t.bytes_per_element() * 8.0)
}

fn role_names(arch: &str) -> Vec<(&'static str, Vec<&'static str>)> {
    let hybrid = HYBRID_ARCHS.contains(&arch);
    let mut kvo = vec!["attn_k", "attn_v", "attn_output", r"nextn\.eh_proj"];
    if !hybrid {
        kvo.push("attn_qkv");
    }
    let mut roles = vec![("attn_kvo", kvo), ("attn_q", vec!["attn_q"])];
    if hybrid {
        roles.push((
            "lin",
            vec!["attn_qkv_gate", "attn_qkv", "attn_gate", "ssm_out", "ssm_beta_alpha", "ssm_beta", "ssm_alpha"],
        ));
    }
    roles.push(("ffn_down", vec!["ffn_down", "ffn_down_exps", "ffn_down_shexp"]));
    roles.push((
        "ffn_updown",
        vec!["ffn_up", "ffn_gate", "ffn_up_exps", "ffn_gate_exps", "ffn_up_shexp", "ffn_gate_shexp"],
    ));
    roles
}

fn alternation(items: impl IntoIterator<Item = u64>) -> String {
    let list: Vec<String> = items.into_iter().map(|i| i.to_string()).collect();
    format!("(?:{})", list.join("|"))
}

fn block_index(name: &str) -> Option<(u64, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (n, tail) = rest.split_once('.')?;
    Some((n.parse().ok()?, tail))
}

pub type Rules = Vec<(String, &'static str)>;

/// The ordered rule list of a preset for a model, first match wins, plus notes.
pub fn build_rules(p: &Preset, arch: &str, n_layer: Option<u64>, names: &[&str]) -> (Rules, Vec<String>) {
    let mut notes = Vec::new();
    if !HYBRID_ARCHS.contains(&arch) {
        notes.push(if arch.is_empty() {
            "The architecture of the model could not be read; only the standard blk.N. names and the generic rules were used. Read the list of rules before you rely on it.".to_string()
        } else {
            format!("The architecture '{arch}' is not one this program knows the tensor names of; only the standard blk.N. names and the generic rules were used (attention k / v / output, ffn_down, ffn_up / gate, the first and last layers; no linear-attention rule). Read the list of rules before you rely on it.")
        });
    }
    // the layer(s) of a speculative-decoding head
    let mtp: BTreeSet<u64> = names
        .iter()
        .filter_map(|n| block_index(n))
        .filter(|(_, tail)| tail.contains("nextn"))
        .map(|(i, _)| i)
        .collect();
    let n_layer = n_layer.or_else(|| {
        names.iter().filter_map(|n| block_index(n)).map(|(i, _)| i).filter(|i| !mtp.contains(i)).max().map(|m| m + 1)
    });
    if n_layer.is_none() {
        notes.push("The number of layers could not be read, so the first and last layers get no extra bits.".into());
    }
    let mut edge: Vec<u64> = Vec::new();
    if let Some(n) = n_layer.filter(|n| *n > 0) {
        let set: BTreeSet<u64> = (0..p.edge.min(n)).chain(n.saturating_sub(p.edge)..n).collect();
        edge = set.into_iter().chain(mtp.iter().copied()).collect();
    }
    let roles = role_names(arch);
    let spec = |role: &str| p.types.iter().find(|t| t.0 == role).copied().expect("every role has types");
    let tail = |names: &[&str]| format!(r"\.(?:{})\.weight$", names.join("|"));
    let mut rules: Rules = Vec::new();
    if !edge.is_empty() {
        for (role, list) in &roles {
            let (_, hi, mid) = spec(role);
            if hi != mid {
                rules.push((format!(r"blk\.{}{}", alternation(edge.iter().copied()), tail(list)), hi));
            }
        }
    }
    for (role, list) in &roles {
        rules.push((tail(list), spec(role).2));
    }
    if !names.is_empty() {
        for (rx, _) in &rules {
            let re = compile_regex(rx).expect("generated rules are valid");
            if !names.iter().any(|n| !NOT_QUANTISED.iter().any(|x| n.contains(x)) && re_search(&re, n)) {
                notes.push(format!("A rule matched no tensor of this model ({rx}): the names may differ here. The tensors it was meant for follow the base type."));
            }
        }
    }
    (rules, notes)
}

/// llama-quantize options of a rule list (placed before the file names).
pub fn flags(output: &str, embd: &str, rules: &Rules) -> Vec<String> {
    let mut out: Vec<String> =
        ["--output-tensor-type", output, "--token-embedding-type", embd].map(String::from).to_vec();
    for (rx, t) in rules {
        out.push("--tensor-type".into());
        out.push(format!("{rx}={t}"));
    }
    out
}

/// The row length (ggml's ne0).
fn row_len(t: &TensorInfo) -> u64 {
    t.shape.last().copied().unwrap_or(0)
}

fn quantizable(t: &TensorInfo) -> bool {
    t.shape.len() >= 2 && t.name.ends_with("weight") && !NOT_QUANTISED.iter().any(|x| t.name.contains(x))
}

/// The type a tensor really gets when its row length doesn't fit the block size.
fn effective_type(t: &str, ncols: u64) -> &str {
    let block = |t: &str, default: u64| GgmlType::from_name(t).map_or(default, |t| t.block().0 as u64);
    if ncols.is_multiple_of(block(t, 256)) {
        return t;
    }
    let fallback = match t {
        "Q2_K" | "Q3_K" => "Q4_0",
        "Q4_K" => "Q5_0",
        "Q5_K" => "Q5_1",
        "Q6_K" => "Q8_0",
        other => other,
    };
    if ncols.is_multiple_of(block(fallback, 32)) {
        fallback
    } else {
        "F16"
    }
}

fn base_type(base: &str) -> &str {
    match base {
        "Q3_K_M" => "Q3_K",
        "Q4_K_M" => "Q4_K",
        other => other,
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Estimate {
    pub bytes: u64,
    pub gb: f64,
    pub bpw: Option<f64>,
    pub params: u64,
    pub unmatched: u64,
    pub dead_rules: Vec<String>,
    pub by_type: BTreeMap<String, u64>,
}

fn round(x: f64, places: i32) -> f64 {
    let m = 10f64.powi(places);
    (x * m).round() / m
}

pub struct Model {
    file: GgufFile,
    pub arch: String,
    pub n_layer: Option<u64>,
}

impl Model {
    /// Reads the header of a GGUF of the model (any size).
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let file = GgufFile::open(path)?;
        let arch = file.architecture().unwrap_or_default();
        let n_layer = file
            .get(&format!("{arch}.block_count"))
            .filter(|v| !matches!(v, Value::Bool(_)))
            .and_then(Value::as_i64)
            .and_then(|v| u64::try_from(v).ok());
        Ok(Self { file, arch, n_layer })
    }

    fn names(&self) -> Vec<&str> {
        self.file.tensors.iter().map(|t| t.name.as_str()).collect()
    }

    fn tied(&self) -> bool {
        self.file.tensor("output.weight").is_none()
    }

    fn params(&self) -> u64 {
        self.file.tensors.iter().map(TensorInfo::elements).sum()
    }

    /// The size of the file llama-quantize would make for `rules`.
    pub fn estimate(&self, rules: &Rules, base: &str, embd: &str, output: &str) -> anyhow::Result<Estimate> {
        let compiled = rules.iter().map(|(rx, _)| compile_regex(rx)).collect::<anyhow::Result<Vec<_>>>()?;
        let tied = self.tied();
        let mut total = self.file.data_start as f64;
        let (mut params, mut unmatched) = (0u64, 0u64);
        let mut hits = HashSet::new();
        let mut by_type = BTreeMap::new();
        for t in &self.file.tensors {
            let n = t.elements();
            let ty = if !quantizable(t) {
                t.ttype.name()
            } else if t.name == "token_embd.weight" {
                effective_type(if tied { output } else { embd }, row_len(t))
            } else if t.name == "output.weight" {
                effective_type(output, row_len(t))
            } else if let Some(i) = compiled.iter().position(|re| re_search(re, &t.name)) {
                hits.insert(i);
                effective_type(rules[i].1, row_len(t))
            } else {
                unmatched += 1;
                effective_type(base_type(base), row_len(t))
            };
            total += n as f64 * bpw(ty) / 8.0;
            params += n;
            *by_type.entry(ty.to_string()).or_insert(0) += n;
        }
        Ok(Estimate {
            bytes: total as u64,
            gb: round(total / 1e9, 2),
            bpw: (params > 0).then(|| round(total * 8.0 / params as f64, 3)),
            params,
            unmatched,
            dead_rules: rules.iter().enumerate().filter(|(i, _)| !hits.contains(i)).map(|(_, r)| r.0.clone()).collect(),
            by_type,
        })
    }

    pub fn preset_plan(&self, p: &Preset) -> anyhow::Result<Plan> {
        let (rules, mut notes) = build_rules(p, &self.arch, self.n_layer, &self.names());
        let estimate = self.estimate(&rules, p.base, p.embd, p.output)?;
        if estimate.unmatched > 0 {
            notes.push(format!(
                "{} tensors are named by no rule and follow the base type {} (the size of those is approximate).",
                estimate.unmatched, p.base
            ));
        }
        Ok(Plan {
            id: p.id,
            label: p.label,
            base: p.base,
            summary: p.summary,
            flags: flags(p.output, p.embd, &rules),
            rules: rules.iter().map(|(rx, t)| format!("{rx}={t}")).collect(),
            estimate,
            notes,
        })
    }
}

/// What llama-quantize needs for one mixed size.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Plan {
    pub id: &'static str,
    pub label: &'static str,
    pub base: &'static str,
    pub summary: &'static str,
    pub rules: Vec<String>,
    pub flags: Vec<String>,
    pub estimate: Estimate,
    pub notes: Vec<String>,
}

/// {weight name: mean squared input activation} from a GGUF importance matrix.
pub fn read_importance(path: &Path) -> anyhow::Result<HashMap<String, f64>> {
    let name = crate::util::file_name(path);
    let file = GgufFile::open(path).map_err(|e| {
        anyhow::anyhow!("The matrix {name} could not be read as a GGUF matrix here ({e}); a legacy .dat file cannot be used for fitting.")
    })?;
    let floats = |t: &TensorInfo| -> anyhow::Result<Vec<f32>> {
        anyhow::ensure!(
            t.ttype == GgmlType::F32,
            "The matrix holds its statistics in a form this program does not read (not float32)."
        );
        Ok(file.data(t).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    };
    let mut out = HashMap::new();
    for t in &file.tensors {
        let Some(base) = t.name.strip_suffix(".in_sum2") else { continue };
        let Some(counts) = file.tensor(&format!("{base}.counts")) else { continue };
        let (sums, counts) = (floats(t)?, floats(counts)?);
        let experts = counts.len().max(1);
        let per = sums.len() / experts;
        if per == 0 {
            continue;
        }
        let total: f64 = (0..experts)
            .filter(|&e| counts.get(e).is_some_and(|c| *c > 0.0))
            .map(|e| sums[e * per..(e + 1) * per].iter().map(|&v| v as f64).sum::<f64>() / counts[e] as f64)
            .sum();
        out.insert(base.to_string(), total / (per * experts) as f64);
    }
    anyhow::ensure!(!out.is_empty(), "The matrix has no per-tensor statistics this program can read (tensors named like blk.N.attn_k.weight.in_sum2 with .counts), so a size cannot be fitted from it.");
    Ok(out)
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Fit {
    pub rules: Vec<String>,
    pub flags: Vec<String>,
    pub bytes: u64,
    pub gb: f64,
    pub target_bytes: u64,
    pub fits: bool,
    pub min_bytes: u64,
    pub max_bytes: u64,
    pub upgrades: u64,
    pub missing: u64,
    pub notes: Vec<String>,
    pub estimate: Estimate,
}

/// Per-tensor assignment → one rule per (tensor role, type) naming the layers.
fn compress(assign: &[(&str, usize)]) -> Rules {
    // key: (role suffix or whole name, highest level first)
    let mut groups: BTreeMap<(String, std::cmp::Reverse<usize>), (bool, BTreeSet<u64>, String)> = BTreeMap::new();
    for &(name, level) in assign {
        match block_index(name) {
            Some((i, suffix)) => {
                groups
                    .entry((suffix.to_string(), std::cmp::Reverse(level)))
                    .or_insert_with(|| (true, BTreeSet::new(), suffix.to_string()))
                    .1
                    .insert(i);
            }
            None => {
                groups
                    .insert((format!("~{name}"), std::cmp::Reverse(level)), (false, BTreeSet::new(), name.to_string()));
            }
        }
    }
    let escape = |s: &str| s.replace('.', r"\.");
    groups
        .into_iter()
        .map(|((_, level), (in_block, layers, name))| {
            let rx = if in_block {
                format!(r"blk\.{}\.{}$", alternation(layers), escape(&name))
            } else {
                format!("^{}$", escape(&name))
            };
            (rx, LEVELS[level.0])
        })
        .collect()
}

struct Upgrade<'a> {
    priority: f64,
    name: &'a str,
    index: usize,
    level: usize,
}

impl PartialEq for Upgrade<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Upgrade<'_> {}
impl PartialOrd for Upgrade<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Upgrade<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        // highest priority first, ties by name
        self.priority.total_cmp(&other.priority).then_with(|| other.name.cmp(self.name))
    }
}

/// Start every large tensor at the lowest type, then take the upgrade with the
/// most importance per extra byte until the next one would not fit. Rounding
/// noise falls about 4× per bit; this is a guess, not a measurement.
pub fn fit(model: &Model, target_bytes: u64, importance: &HashMap<String, f64>) -> anyhow::Result<Fit> {
    let tied = model.tied();
    let mut fixed = model.file.data_start as f64;
    let mut free = Vec::new();
    for t in &model.file.tensors {
        let n = t.elements() as f64;
        if !quantizable(t) {
            fixed += n * bpw(t.ttype.name()) / 8.0;
        } else if t.name == "token_embd.weight" || t.name == "output.weight" {
            let ty = if t.name == "output.weight" || tied { FIT_OUTPUT } else { FIT_EMBD };
            fixed += n * bpw(effective_type(ty, row_len(t))) / 8.0;
        } else {
            free.push(t);
        }
    }
    anyhow::ensure!(!free.is_empty(), "This model has no tensors to fit.");
    let mut known: Vec<f64> = free.iter().filter_map(|t| importance.get(&t.name).copied()).collect();
    anyhow::ensure!(!known.is_empty(), "The matrix has no statistics for any tensor of this model, so a size cannot be fitted from it (is it the matrix of this model?).");
    known.sort_by(f64::total_cmp);
    let median = known[known.len() / 2];
    let missing = free.iter().filter(|t| !importance.contains_key(&t.name)).count() as u64;

    let type_bits = |i: usize, level: usize| bpw(effective_type(LEVELS[level], row_len(free[i])));
    let size = |i: usize, level: usize| free[i].elements() as f64 * type_bits(i, level) / 8.0;
    let priority = |i: usize, level: usize| {
        let (b0, b1) = (type_bits(i, level), type_bits(i, level + 1));
        if b1 <= b0 {
            return f64::INFINITY;
        }
        let e = importance.get(&free[i].name).copied().unwrap_or(median);
        e * (4f64.powf(-b0) - 4f64.powf(-b1)) * 8.0 / (b1 - b0)
    };

    let mut level = vec![0usize; free.len()];
    let mut total = fixed + (0..free.len()).map(|i| size(i, 0)).sum::<f64>();
    let min_bytes = total;
    let top = LEVELS.len() - 1;
    let max_bytes = fixed + (0..free.len()).map(|i| size(i, top)).sum::<f64>();
    let target = target_bytes as f64;
    let fits = min_bytes <= target;
    let mut notes = Vec::new();
    let mut upgrades = 0;
    if fits {
        let entry =
            |i: usize, lv: usize| Upgrade { priority: priority(i, lv), name: &free[i].name, index: i, level: lv };
        let mut heap: BinaryHeap<Upgrade> = (0..free.len()).map(|i| entry(i, 0)).collect();
        while let Some(u) = heap.pop() {
            let extra = size(u.index, u.level + 1) - size(u.index, u.level);
            if total + extra > target {
                break;
            }
            total += extra;
            level[u.index] = u.level + 1;
            upgrades += 1;
            if u.level + 2 < LEVELS.len() {
                heap.push(entry(u.index, u.level + 1));
            }
        }
    } else {
        notes.push(format!(
            "Even the lowest types ({}) need {:.2} GB, more than the {:.2} GB asked for; the lowest ones are given.",
            LEVELS[0],
            min_bytes / 1e9,
            target / 1e9
        ));
    }
    if fits && total >= max_bytes - 1.0 {
        notes.push(format!("The size asked for is more than the highest types ({}) can use ({:.2} GB): every tensor got the highest type.", LEVELS[top], max_bytes / 1e9));
    }
    if missing > 0 {
        notes.push(format!("{missing} tensors had no figure in the matrix; they were given the median one."));
    }
    let assign: Vec<(&str, usize)> = free.iter().zip(&level).map(|(t, &l)| (t.name.as_str(), l)).collect();
    let rules = compress(&assign);
    Ok(Fit {
        estimate: model.estimate(&rules, FIT_BASE, FIT_EMBD, FIT_OUTPUT)?,
        flags: flags(FIT_OUTPUT, FIT_EMBD, &rules),
        rules: rules.iter().map(|(rx, t)| format!("{rx}={t}")).collect(),
        bytes: total as u64,
        gb: round(total / 1e9, 2),
        target_bytes,
        fits,
        min_bytes: min_bytes as u64,
        max_bytes: max_bytes as u64,
        upgrades,
        missing,
        notes,
    })
}

/// The plan for exporting the mixed size `quant` from the 16-bit file `f16`.
/// "mixed_fit" falls back to the largest preset that fits (else the smallest).
pub fn for_export(quant: &str, f16: &Path, target_gb: Option<f64>, matrix: Option<&Path>) -> anyhow::Result<Plan> {
    let model = Model::open(f16)?;
    if let Some(p) = preset(quant) {
        return model.preset_plan(p);
    }
    anyhow::ensure!(quant == FIT_ID, "Unknown mixed size '{quant}'");
    let target = target_gb.unwrap_or(0.0) * 1e9;
    let attempt = || -> anyhow::Result<Fit> {
        let matrix = matrix.ok_or_else(|| anyhow::anyhow!("No importance matrix is available for this export (the matrix step was not asked for, or it failed), so the size could not be fitted."))?;
        anyhow::ensure!(target > 0.0, "No target size was given.");
        fit(&model, target as u64, &read_importance(matrix)?)
    };
    match attempt() {
        Ok(f) => Ok(Plan {
            id: FIT_ID,
            label: FIT_LABEL,
            base: FIT_BASE,
            summary: "experimental: made to fit a size",
            rules: f.rules,
            flags: f.flags,
            estimate: f.estimate,
            notes: f.notes,
        }),
        Err(why) => {
            let plans = PRESETS.iter().map(|p| model.preset_plan(p)).collect::<anyhow::Result<Vec<_>>>()?;
            let fitting = plans
                .iter()
                .filter(|p| target > 0.0 && p.estimate.bytes as f64 <= target)
                .max_by_key(|p| p.estimate.bytes);
            let pick = fitting.or_else(|| plans.iter().min_by_key(|p| p.estimate.bytes)).expect("there are presets");
            let mut pick = pick.clone();
            pick.notes.push(format!(
                "Fit to a size could not be done ({why}) The preset \"{}\" was used instead.",
                pick.label
            ));
            Ok(pick)
        }
    }
}

/// Everything the page shows before an export.
pub fn plan_report(gguf: &Path, target_gb: Option<f64>, matrix: Option<&Path>) -> anyhow::Result<Json> {
    let model = Model::open(gguf).map_err(|e| {
        anyhow::anyhow!("The GGUF file could not be read ({e}). Choose a complete GGUF file of this model (any size: only its tensor shapes are read).")
    })?;
    let presets = PRESETS.iter().map(|p| model.preset_plan(p)).collect::<anyhow::Result<Vec<_>>>()?;
    let fitted = target_gb.filter(|g| *g > 0.0).map(|gb| {
        let result = matrix
            .ok_or_else(|| {
                anyhow::anyhow!("Choose a saved importance matrix: the fit needs its per-tensor statistics.")
            })
            .and_then(|m| fit(&model, (gb * 1e9) as u64, &read_importance(m)?));
        match result {
            Ok(f) => json!({"ok": true, "label": FIT_LABEL, "fit": f}),
            Err(e) => json!({"ok": false, "label": FIT_LABEL, "error": e.to_string()}),
        }
    });
    Ok(json!({
        "arch": model.arch, "n_layer": model.n_layer, "params": model.params(), "recipe": LABEL,
        "presets": presets, "fit": fitted,
    }))
}
