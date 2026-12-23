//! Smart per-tensor tuner: score each tensor's quantization sensitivity with
//! the imatrix as activation importance, assign types under a size budget, and
//! emit a llama-quantize `--tensor-type-file`.
//!
//! Shapes here are numpy order (input channels LAST).

use crate::gguf::{
    quantize::{dequantize, quantize},
    GgmlType, GgufFile,
};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// Types with both an encoder and a decoder that the ranking is measured with.
pub const SCORABLE_TYPES: &[&str] = &["q4_0", "q5_0", "q8_0"];

/// Rank-mapped assignment ladder, by approximate bits per weight.
const K_LADDER: &[&str] = &["iq3_xxs", "iq3_s", "iq4_xs", "q4_0", "iq4_nl", "q4_k", "q5_k", "q6_k", "q8_0"];

pub const DEFAULT_FLOOR: &str = "q6_k";

/// Target *file* bits per weight for the GUI's size selector.
pub const FAMILY_FILE_BPW: &[(&str, f64)] = &[("~2 bpw", 2.3), ("~3 bpw", 3.3), ("~4 bpw", 4.3), ("~5 bpw", 5.5)];

/// Importance profiles: tensor name -> (values, group count), group-major.
pub type Profiles = HashMap<String, (Vec<f32>, usize)>;

fn ggml(t: &str) -> GgmlType {
    GgmlType::from_name(&t.to_ascii_uppercase()).expect("ladder types exist")
}

fn allowed_rungs(shape: &[u64]) -> Vec<&'static str> {
    let channels = shape.last().copied().unwrap_or(0);
    K_LADDER.iter().copied().filter(|t| channels % ggml(t).block().0 as u64 == 0).collect()
}

/// Token embeddings, the output head and MoE routers never fall below the floor.
pub fn is_sensitive_name(name: &str) -> bool {
    let n = name.to_lowercase();
    n.contains("token_embd") || (n.starts_with("output.") && !n.contains("attn_output")) || n.contains("ffn_gate_inp")
}

pub fn count_params(path: &Path) -> anyhow::Result<u64> {
    Ok(GgufFile::open(path)?.tensors.iter().map(|t| t.elements()).sum())
}

pub fn family_budget_bytes(family: &str, params: u64) -> u64 {
    let bpw = FAMILY_FILE_BPW.iter().find(|(f, _)| *f == family).map_or(4.3, |(_, b)| *b);
    (bpw * params as f64 / 8.0) as u64
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// Load a llama-imatrix file (current GGUF format or the legacy .dat).
pub fn load_imatrix(path: &Path) -> anyhow::Result<Profiles> {
    anyhow::ensure!(path.is_file(), "imatrix not found: {}", path.display());
    let mut head = [0u8; 4];
    std::io::Read::read_exact(&mut std::fs::File::open(path)?, &mut head)?;
    if &head != b"GGUF" {
        return load_legacy(path);
    }
    let file = GgufFile::open(path)?;
    let mut out = Profiles::new();
    for t in &file.tensors {
        let Some(name) = t.name.strip_suffix(".in_sum2") else { continue };
        let mut values = dequantize(file.data(t), t.ttype)?;
        let groups = file.tensor(&format!("{name}.counts")).map_or(1, |c| (c.elements() as usize).max(1));
        let channels = values.len() / groups;
        if channels > 0 {
            values.truncate(groups * channels);
            out.insert(name.to_string(), (values, groups));
        }
    }
    Ok(out)
}

fn load_legacy(path: &Path) -> anyhow::Result<Profiles> {
    let data = std::fs::read(path)?;
    let mut at = 0usize;
    let mut take = |n: usize| -> anyhow::Result<&[u8]> {
        let end =
            at.checked_add(n).filter(|e| *e <= data.len()).ok_or_else(|| anyhow::anyhow!("truncated imatrix file"))?;
        let s = &data[at..end];
        at = end;
        Ok(s)
    };
    let int = |b: &[u8]| i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let entries = int(take(4)?);
    let mut out = Profiles::new();
    for _ in 0..entries {
        let len = int(take(4)?).max(0) as usize;
        let name = String::from_utf8_lossy(take(len)?).into_owned();
        take(4)?; // ncall
        let values = int(take(4)?).max(0) as usize;
        let groups = int(take(4)?).max(1) as usize;
        let mut flat = floats(take(values * 4)?);
        let channels = flat.len() / groups;
        if channels > 0 {
            flat.truncate(groups * channels);
            out.insert(name, (flat, groups));
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Default)]
pub struct TensorScore {
    pub name: String,
    pub shape: Vec<u64>,
    pub rows_per_group: usize,
    /// measured importance-weighted rmse per scored type
    pub err: BTreeMap<&'static str, f64>,
    /// per-group rmse for the first scored type (MoE expert report)
    pub group_err: Vec<f64>,
    pub packed_bytes: BTreeMap<&'static str, u64>,
    /// bytes in the input file (skipped tensors)
    pub existing_bytes: u64,
    /// reason when not scored
    pub skipped: String,
}

impl TensorScore {
    fn meta(name: &str, shape: &[u64]) -> Self {
        let rows_per_group = if shape.len() >= 2 { shape[shape.len() - 2] as usize } else { 1 };
        Self { name: name.into(), shape: shape.to_vec(), rows_per_group, ..Default::default() }
    }

    pub fn is_moe(&self) -> bool {
        self.shape.len() >= 3
    }
}

/// Importance-weighted rmse per group; `profile` is (groups or 1) × channels.
fn weighted_rmse(w: &[f32], dq: &[f32], channels: usize, rows_per_group: usize, profile: &[f32]) -> Vec<f64> {
    let group_len = channels * rows_per_group;
    w.chunks_exact(group_len)
        .zip(dq.chunks_exact(group_len))
        .enumerate()
        .map(|(g, (w, dq))| {
            let mut diff2 = vec![0f64; channels];
            for (rw, rq) in w.chunks_exact(channels).zip(dq.chunks_exact(channels)) {
                for c in 0..channels {
                    let d = (rw[c] - rq[c]) as f64;
                    diff2[c] += d * d;
                }
            }
            let im = if profile.len() == channels { profile } else { &profile[g * channels..(g + 1) * channels] };
            let denom: f64 = im.iter().map(|&v| v.max(0.0) as f64 * rows_per_group as f64).sum();
            if denom > 1e-12 {
                let total: f64 = diff2.iter().zip(im).map(|(d, &v)| d * v.max(0.0) as f64).sum();
                (total / denom).sqrt()
            } else {
                (diff2.iter().sum::<f64>() / group_len as f64).sqrt()
            }
        })
        .collect()
}

/// Quantize one tensor with each candidate type and measure weighted rmse.
pub fn score_tensor(name: &str, shape: &[u64], data: &[f32], profiles: &Profiles) -> TensorScore {
    let mut score = TensorScore::meta(name, shape);
    if shape.len() < 2 {
        score.skipped = "1-D tensor (norm/scale)".into();
        return score;
    }
    if data.is_empty() {
        score.skipped = "empty tensor".into();
        return score;
    }
    let channels = *shape.last().expect("2+ dims") as usize;
    let rows_per_group = score.rows_per_group;
    let rows = data.len() / channels;
    let groups = rows / rows_per_group;
    let ones;
    let profile: &[f32] = match profiles.get(name) {
        Some((values, g)) if values.len() == g * channels && (*g == 1 || *g == groups) => values,
        _ => {
            ones = vec![1.0; channels];
            &ones
        }
    };
    for &type_name in SCORABLE_TYPES {
        let t = ggml(type_name);
        let Some(packed) = quantize(data, channels, t) else {
            continue; // the row length doesn't fit this type's blocks
        };
        let Ok(dq) = dequantize(&packed, t) else { continue };
        let per_group = weighted_rmse(data, &dq, channels, rows_per_group, profile);
        let total: f64 = per_group.iter().map(|e| e * e * rows_per_group as f64).sum();
        score.err.insert(type_name, (total / rows as f64).sqrt());
        score.packed_bytes.insert(type_name, packed.len() as u64);
        if type_name == SCORABLE_TYPES[0] {
            score.group_err = per_group;
        }
    }
    if score.err.is_empty() {
        score.skipped = format!("row length {channels} fits no scorable type");
    }
    score
}

/// Score every scorable tensor of an F32/F16/BF16 reference GGUF.
pub fn score_model(
    reference: &Path,
    imatrix: &Path,
    progress: &mut dyn FnMut(&str),
) -> anyhow::Result<Vec<TensorScore>> {
    anyhow::ensure!(reference.is_file(), "reference GGUF not found: {}", reference.display());
    let profiles = load_imatrix(imatrix)?;
    let file = GgufFile::open(reference)?;
    let total = file.tensors.len();
    let mut scores = Vec::with_capacity(total);
    for (i, t) in file.tensors.iter().enumerate() {
        if i % 10 == 0 || i + 1 == total {
            progress(&format!("scoring tensor {}/{total}...", i + 1));
        }
        if !matches!(t.ttype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
            let mut s = TensorScore::meta(&t.name, &t.shape);
            s.skipped = format!("already {}", t.ttype.name());
            s.existing_bytes = t.nbytes;
            scores.push(s);
            continue;
        }
        if is_sensitive_name(&t.name) {
            scores.push(TensorScore::meta(&t.name, &t.shape)); // pinned: don't waste time scoring
            continue;
        }
        let mut s = score_tensor(&t.name, &t.shape, &dequantize(file.data(t), t.ttype)?, &profiles);
        if s.skipped.is_empty() {
            let errs: Vec<String> = s.err.iter().map(|(k, v)| format!("{k}={v:.4e}")).collect();
            progress(&format!("  {}: {}", t.name, errs.join(", ")));
        } else {
            s.existing_bytes = t.nbytes;
        }
        scores.push(s);
    }
    Ok(scores)
}

/// Exact ggml packed size of a tensor as `type_name`.
pub fn type_bytes(shape: &[u64], type_name: &str) -> u64 {
    let t = ggml(type_name);
    let (block, bytes) = t.block();
    if block == 1 {
        return shape.iter().product::<u64>() * bytes as u64;
    }
    let cols = shape.last().copied().unwrap_or(0);
    let rows: u64 = shape.iter().rev().skip(1).product();
    rows * cols.div_ceil(block as u64) * bytes as u64
}

pub type Assignment = BTreeMap<String, &'static str>;

/// Rank tensors by measured sensitivity, then water-fill each tensor's ladder
/// around q4_k until the file meets the budget.
pub fn assign_k_ladder(scores: &[TensorScore], budget: u64) -> anyhow::Result<(Assignment, Vec<String>)> {
    let primary = SCORABLE_TYPES[0];
    let scored: Vec<&TensorScore> = scores.iter().filter(|s| s.skipped.is_empty() && !s.err.is_empty()).collect();
    anyhow::ensure!(!scored.is_empty(), "no scorable tensors - is this a float reference GGUF?");
    let sens: HashMap<&str, f64> =
        scored.iter().map(|s| (s.name.as_str(), s.err.get(primary).copied().unwrap_or(0.0))).collect();
    let ladder_index = |t: &str| K_LADDER.iter().position(|x| *x == t).expect("on the ladder");
    let (base, floor) = (ladder_index("q4_k"), ladder_index(DEFAULT_FLOOR));

    // 1-D tensors and MoE routers get no override: llama-quantize keeps them as they are
    let rungs: HashMap<&str, Vec<&'static str>> = scores
        .iter()
        .filter(|s| s.skipped.is_empty() && s.shape.len() >= 2 && !s.name.to_lowercase().contains("ffn_gate_inp"))
        .map(|s| (s.name.as_str(), allowed_rungs(&s.shape)))
        .filter(|(_, r)| !r.is_empty())
        .collect();
    let highest_not_above = |personal: &[&'static str], index: usize| {
        personal.iter().rev().copied().find(|t| ladder_index(t) <= index).unwrap_or(personal[0])
    };
    // position of each tensor on its own ladder
    let mut cur: HashMap<&str, usize> = HashMap::new();
    for s in scores {
        let Some(personal) = rungs.get(s.name.as_str()) else { continue };
        let want = highest_not_above(personal, if is_sensitive_name(&s.name) { floor } else { base });
        cur.insert(&s.name, personal.iter().position(|t| *t == want).expect("own rung"));
    }

    let bytes_of = |s: &TensorScore, cur: &HashMap<&str, usize>| {
        if !s.skipped.is_empty() {
            s.existing_bytes
        } else if let Some(&i) = cur.get(s.name.as_str()) {
            type_bytes(&s.shape, rungs[s.name.as_str()][i])
        } else {
            type_bytes(&s.shape, "f32")
        }
    };
    let mut size: u64 = scores.iter().map(|s| bytes_of(s, &cur)).sum();

    let mut movable: Vec<&TensorScore> =
        scored.iter().copied().filter(|s| !is_sensitive_name(&s.name) && rungs.contains_key(s.name.as_str())).collect();
    movable.sort_by(|a, b| sens[a.name.as_str()].total_cmp(&sens[b.name.as_str()]));
    // MoE two-zone layout: experts carry the average, the few other weights start at the top
    let (experts, others): (Vec<&TensorScore>, Vec<&TensorScore>) = movable.iter().copied().partition(|s| s.is_moe());
    let others_top: u64 =
        others.iter().map(|s| type_bytes(&s.shape, rungs[s.name.as_str()].last().expect("non-empty"))).sum();
    let two_zone = !experts.is_empty() && others_top as f64 <= 0.55 * budget as f64;
    let share = 100.0 * others_top as f64 / budget.max(1) as f64;
    let mut report = vec![format!(
        "layout: {} MoE expert stacks, {} other weights; {}",
        experts.len(),
        others.len(),
        if two_zone {
            format!("two-zone (non-expert @ q8_0 = {:.2} GB, {share:.0}% of budget)", others_top as f64 / 1e9)
        } else {
            format!("uniform (non-expert @ q8_0 would take {share:.0}% of budget)")
        }
    )];
    if two_zone {
        for s in &others {
            let top = rungs[s.name.as_str()].len() - 1;
            size -= bytes_of(s, &cur);
            cur.insert(&s.name, top);
            size += bytes_of(s, &cur);
        }
    }

    let step = |s: &TensorScore, up: bool, cur: &mut HashMap<&str, usize>, size: &mut u64| -> bool {
        let personal = &rungs[s.name.as_str()];
        let (name, pos) = cur.get_key_value(s.name.as_str()).map(|(k, v)| (*k, *v)).expect("has a rung");
        let next = if up { pos + 1 } else { pos.wrapping_sub(1) };
        if next >= personal.len() {
            return false;
        }
        *size = *size - type_bytes(&s.shape, personal[pos]) + type_bytes(&s.shape, personal[next]);
        cur.insert(name, next);
        true
    };
    // down: experts first, least sensitive first, one step per round
    for pool in [&experts, &others] {
        for _ in 0..K_LADDER.len() + 2 {
            let mut moved = false;
            for s in pool.iter() {
                if size <= budget {
                    break;
                }
                moved |= step(s, false, &mut cur, &mut size);
            }
            if !moved {
                break;
            }
        }
    }
    // up: most sensitive first
    for _ in 0..K_LADDER.len() {
        if size >= budget {
            break;
        }
        let mut moved = false;
        for s in movable.iter().rev() {
            if step(s, true, &mut cur, &mut size) {
                if size > budget {
                    step(s, false, &mut cur, &mut size);
                } else {
                    moved = true;
                }
            }
        }
        if !moved {
            break;
        }
    }

    let assignment: Assignment = cur.iter().map(|(n, &i)| (n.to_string(), rungs[n][i])).collect();
    let level = |s: &TensorScore| ladder_index(assignment[&s.name]);
    let mut up: Vec<&&TensorScore> = movable.iter().filter(|s| level(s) > base).collect();
    let mut down: Vec<&&TensorScore> = movable.iter().filter(|s| level(s) < base).collect();
    report.push(format!(
        "assignment: {} tensors upgraded, {} downgraded, estimated size {:.2} GB (budget {:.2} GB)",
        up.len(),
        down.len(),
        size as f64 / 1e9,
        budget as f64 / 1e9
    ));
    if size > budget {
        report.push("⚠️ could not reach the budget even with every movable tensor at its lowest compatible rung - raise the budget or accept a larger file.".into());
    }
    up.reverse(); // most sensitive first
    down.truncate(5);
    let list = |v: &[&&TensorScore]| {
        v.iter().take(5).map(|s| format!("{}->{}", s.name, assignment[&s.name])).collect::<Vec<_>>().join(", ")
    };
    if !up.is_empty() {
        report.push(format!("most upgraded: {}", list(&up)));
    }
    if !down.is_empty() {
        report.push(format!("most downgraded: {}", list(&down)));
    }
    Ok((assignment, report))
}

/// Exact-measured greedy over q4_0 → q5_0 / q8_0 only.
pub fn assign_legacy(scores: &[TensorScore], budget: u64) -> anyhow::Result<(Assignment, Vec<String>)> {
    let base = "q4_0";
    anyhow::ensure!(
        scores.iter().any(|s| s.skipped.is_empty() && s.packed_bytes.contains_key(base)),
        "no scorable tensors with measured sizes"
    );
    let mut assignment: Assignment = scores
        .iter()
        .filter(|s| s.skipped.is_empty())
        .map(|s| (s.name.clone(), if is_sensitive_name(&s.name) { DEFAULT_FLOOR } else { base }))
        .collect();
    let mut size: u64 = scores
        .iter()
        .filter(|s| s.skipped.is_empty())
        .map(|s| {
            let t = assignment[&s.name];
            s.packed_bytes.get(t).copied().unwrap_or_else(|| type_bytes(&s.shape, t))
        })
        .sum();
    // upgrade value: error drop per extra byte
    let mut options = Vec::new();
    for s in scores.iter().filter(|s| s.skipped.is_empty() && !is_sensitive_name(&s.name)) {
        let (Some(&e0), Some(&b0)) = (s.err.get(base), s.packed_bytes.get(base)) else { continue };
        for up in ["q5_0", "q8_0"] {
            let (Some(&e), Some(&b)) = (s.err.get(up), s.packed_bytes.get(up)) else { continue };
            if e0 > e && b > b0 {
                options.push(((e0 - e) / (b - b0) as f64, s, up, b - b0));
            }
        }
    }
    options.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut used = std::collections::HashSet::new();
    for (_, s, up, extra) in options {
        if !used.contains(&s.name) && size + extra <= budget {
            assignment.insert(s.name.clone(), up);
            size += extra;
            used.insert(&s.name);
        }
    }
    let mut report = vec![format!(
        "assignment: {} tensors upgraded (q5_0, q8_0), estimated size {:.2} GB (budget {:.2} GB)",
        used.len(),
        size as f64 / 1e9,
        budget as f64 / 1e9
    )];
    if size > budget {
        report.push("⚠️ base type alone already exceeds the budget; legacy mode cannot downgrade - use k-ladder mode or a bigger budget.".into());
    }
    Ok((assignment, report))
}

fn escape_regex(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if "()[]{}?*+-|^$\\.&~# ".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// `--tensor-type-file` content: one `name=type` token per line.
pub fn emit_tensor_type_file(assignment: &Assignment) -> String {
    let lines: Vec<String> = assignment.iter().map(|(n, t)| format!("{}={t}", escape_regex(n))).collect();
    lines.join("\n") + "\n"
}

/// The report written next to the tensor-type file.
pub fn report_markdown(scores: &[TensorScore], assignment: &Assignment, report: &[String]) -> String {
    let mut out = vec!["# Smart quant tuning report".to_string(), String::new()];
    out.extend_from_slice(report);
    out.extend(["", "## Assigned type breakdown", ""].map(String::from));
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for t in assignment.values() {
        *counts.entry(t).or_default() += 1;
    }
    let mut counts: Vec<_> = counts.into_iter().collect();
    counts.sort_by(|a, b| b.1.cmp(&a.1));
    out.extend(counts.iter().map(|(t, n)| format!("- **{t}** — {n} tensors")));
    let moe: Vec<&TensorScore> = scores.iter().filter(|s| s.is_moe() && s.group_err.len() >= 2).collect();
    if !moe.is_empty() {
        out.extend(["", "## MoE per-expert sensitivity", ""].map(String::from));
        out.push("Spread = how much harder the worst expert is vs the best. Large spread on a tensor = headroom if per-expert assignment ever lands in llama-quantize.".into());
        out.extend(
            ["", "| Tensor | Experts | rmse min (expert) | rmse max (expert) | Spread |", "|---|---|---|---|---|"]
                .map(String::from),
        );
        for s in moe {
            let at = |better: fn(f64, f64) -> bool| {
                (1..s.group_err.len()).fold(0, |b, i| if better(s.group_err[i], s.group_err[b]) { i } else { b })
            };
            let (lo, hi) = (at(|a, b| a < b), at(|a, b| a > b));
            let (emin, emax) = (s.group_err[lo], s.group_err[hi]);
            out.push(format!(
                "| {} | {} | {emin:.4e} ({lo}) | {emax:.4e} ({hi}) | x{:.2} |",
                s.name,
                s.group_err.len(),
                emax / emin.max(1e-12)
            ));
        }
    }
    out.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(name: &str, rows: u64, amplitude: f32) -> TensorScore {
        let data: Vec<f32> =
            (0..rows * 256).map(|i| ((i * 2654435761) % 1000) as f32 / 1000.0 * amplitude - amplitude / 2.0).collect();
        score_tensor(name, &[rows, 256], &data, &Profiles::new())
    }

    #[test]
    fn the_budget_decides_the_types_and_sensitive_tensors_stay_high() {
        let scores = vec![
            tensor("blk.0.a.weight", 8, 0.1),
            tensor("blk.0.b.weight", 8, 2.0),
            TensorScore::meta("token_embd.weight", &[8, 256]),
        ];
        assert!(scores[0].err["q8_0"] < scores[0].err["q4_0"]);
        let (small, _) = assign_k_ladder(&scores, 1).unwrap();
        assert_eq!(small["blk.0.a.weight"], "iq3_xxs");
        assert_eq!(small["token_embd.weight"], "q6_k");
        let (large, _) = assign_k_ladder(&scores, 1 << 30).unwrap();
        assert_eq!(large["blk.0.b.weight"], "q8_0");
        let (legacy, _) = assign_legacy(&scores, 1 << 30).unwrap();
        assert_ne!(legacy["blk.0.b.weight"], "q4_0"); // one upgrade each, best value first
        assert!(emit_tensor_type_file(&large).contains(r"blk\.0\.a\.weight=q8_0"));
        assert!(report_markdown(&scores, &large, &[]).contains("**q8_0** — 2 tensors"));
    }
}
