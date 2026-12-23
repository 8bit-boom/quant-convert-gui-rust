//! Per-tensor K-quant analysis and a size-budgeted mixed-precision plan:
//! lowest *weight-space* squared error at a size, not an image-quality measure.

use crate::gguf::{
    quantize::{dequantize, quantize},
    GgmlType,
};
use crate::util::compile_regex;
use serde_json::{json, Value};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::path::Path;

pub const LADDER: &[&str] = &["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"];
pub const PLAN_FORMAT: &str = "kquant-plan-1";

fn ggml(t: &str) -> GgmlType {
    GgmlType::from_name(t).expect("ladder types exist")
}

/// A tensor to analyse; `get_rows` returns those rows as f32.
pub struct TensorEntry<'a> {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub get_rows: Box<dyn Fn(&[usize]) -> anyhow::Result<Vec<f32>> + 'a>,
}

#[derive(Debug, Clone, Default)]
pub struct TensorMeasure {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    /// estimated sum of squared weights of the whole tensor
    pub norm2: f64,
    /// type -> estimated sum of squared error of the whole tensor
    pub err: BTreeMap<&'static str, f64>,
}

impl TensorMeasure {
    pub fn numel(&self) -> u64 {
        (self.rows * self.cols) as u64
    }
    pub fn bytes_for(&self, t: &str) -> u64 {
        (self.numel() as f64 * ggml(t).bytes_per_element()) as u64
    }
}

fn roundtrip_sse(x: &[f32], cols: usize, t: GgmlType) -> Option<f64> {
    let decoded = dequantize(&quantize(x, cols, t)?, t).ok()?;
    Some(x.iter().zip(&decoded).map(|(&a, &b)| (b as f64 - a as f64).powi(2)).sum())
}

/// Quantize + decode a row sample of every entry at every type. Returns the
/// measures and the names of tensors skipped for non-finite values.
pub fn measure(
    entries: &[TensorEntry],
    sample_rows: usize,
    progress: &mut dyn FnMut(usize, usize, &str),
    stopped: &dyn Fn() -> bool,
) -> anyhow::Result<(Vec<TensorMeasure>, Vec<String>)> {
    let (mut out, mut skipped) = (Vec::new(), Vec::new());
    for (i, e) in entries.iter().enumerate() {
        if stopped() {
            break;
        }
        let n = sample_rows.min(e.rows).max(1);
        let mut picked: Vec<usize> =
            (0..n)
                .map(|k| {
                    if n == 1 {
                        0
                    } else {
                        (k as f64 * (e.rows - 1) as f64 / (n - 1) as f64).round_ties_even() as usize
                    }
                })
                .collect();
        picked.dedup();
        let x = (e.get_rows)(&picked)?;
        if x.iter().any(|v| !v.is_finite()) {
            skipped.push(e.name.clone());
            continue;
        }
        let scale = e.rows as f64 / picked.len() as f64;
        let err = LADDER.iter().filter_map(|&t| Some((t, roundtrip_sse(&x, e.cols, ggml(t))? * scale))).collect();
        let norm2 = x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() * scale;
        out.push(TensorMeasure { name: e.name.clone(), rows: e.rows, cols: e.cols, norm2, err });
        progress(i + 1, entries.len(), &e.name);
    }
    Ok((out, skipped))
}

#[derive(Debug, Clone)]
pub struct Plan {
    pub assign: BTreeMap<String, &'static str>,
    pub total_bytes: u64,
    pub total_err: f64,
    pub fits: bool,
    pub min_bytes: u64,
    pub max_bytes: u64,
    pub budget_bytes: u64,
    pub notes: Vec<String>,
}

type Point = (u64, f64, &'static str);

/// Lower convex hull with strictly falling error, bytes ascending.
fn hull(mut points: Vec<Point>) -> Vec<Point> {
    points.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut best = f64::INFINITY;
    points.retain(|p| {
        let better = p.1 < best;
        best = best.min(p.1);
        better
    });
    let mut out: Vec<Point> = Vec::new();
    for p in points {
        while out.len() >= 2 {
            let (a, b) = (out[out.len() - 2], out[out.len() - 1]);
            if (a.1 - b.1) * ((p.0 - b.0) as f64) < (b.1 - p.1) * ((b.0 - a.0) as f64) {
                out.pop();
            } else {
                break;
            }
        }
        out.push(p);
    }
    out
}

struct Step<'a> {
    rate: f64,
    name: &'a str,
    level: usize,
}

impl PartialEq for Step<'_> {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Step<'_> {}
impl PartialOrd for Step<'_> {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Step<'_> {
    fn cmp(&self, o: &Self) -> Ordering {
        self.rate.total_cmp(&o.rate).then_with(|| o.name.cmp(self.name))
    }
}

/// Minimise total error with `fixed_bytes + tensors <= budget`, upgrading the
/// steepest error-per-byte hull segment first.
pub fn allocate(
    measures: &[TensorMeasure],
    budget: u64,
    fixed_bytes: u64,
    floor: &str,
    ceiling: &str,
) -> anyhow::Result<Plan> {
    let position = |t: &str| LADDER.iter().position(|x| *x == t).ok_or_else(|| anyhow::anyhow!("unknown type {t}"));
    let (lo, hi) = (position(floor)?, position(ceiling)?);
    anyhow::ensure!(lo <= hi, "the lowest type must not be above the highest");
    let hulls: BTreeMap<&str, Vec<Point>> = measures
        .iter()
        .map(|m| {
            let points = LADDER[lo..=hi].iter().filter_map(|&t| Some((m.bytes_for(t), *m.err.get(t)?, t))).collect();
            (m.name.as_str(), hull(points))
        })
        .filter(|(_, h)| !h.is_empty())
        .collect();
    let mut level: BTreeMap<&str, usize> = hulls.keys().map(|n| (*n, 0)).collect();
    let mut total = fixed_bytes + hulls.values().map(|h| h[0].0).sum::<u64>();
    let min_bytes = total;
    let max_bytes = fixed_bytes + hulls.values().map(|h| h[h.len() - 1].0).sum::<u64>();
    let fits = total <= budget;
    let mut notes = Vec::new();
    if fits {
        let step = |name, level: usize| {
            let h: &Vec<Point> = &hulls[name];
            Step { rate: (h[level].1 - h[level + 1].1) / (h[level + 1].0 - h[level].0) as f64, name, level }
        };
        let mut heap: BinaryHeap<Step> = hulls.iter().filter(|(_, h)| h.len() > 1).map(|(n, _)| step(n, 0)).collect();
        while let Some(s) = heap.pop() {
            let h = &hulls[s.name];
            let extra = h[s.level + 1].0 - h[s.level].0;
            if total + extra > budget {
                continue; // too big for what is left; a smaller upgrade may still fit
            }
            total += extra;
            level.insert(s.name, s.level + 1);
            if s.level + 2 < h.len() {
                heap.push(step(s.name, s.level + 1));
            }
        }
    } else {
        notes.push(format!("Even the lowest type ({floor}) needs {:.2} GB, more than the {:.2} GB asked for; the lowest types are returned.", min_bytes as f64 / 1e9, budget as f64 / 1e9));
    }
    if fits && total + 1 >= max_bytes {
        notes.push(format!("The budget is more than the highest type ({ceiling}) can use: every tensor got it."));
    }
    let assign = hulls.iter().map(|(n, h)| (n.to_string(), h[level[n]].2)).collect();
    let total_err = hulls.iter().map(|(n, h)| h[level[n]].1).sum();
    Ok(Plan { assign, total_bytes: total, total_err, fits, min_bytes, max_bytes, budget_bytes: budget, notes })
}

/// (bytes, error) if every tensor that supports `t` used it.
pub fn uniform(measures: &[TensorMeasure], t: &str, fixed_bytes: u64) -> (u64, f64) {
    let with = || measures.iter().filter(|m| m.err.contains_key(t));
    (fixed_bytes + with().map(|m| m.bytes_for(t)).sum::<u64>(), with().map(|m| m.err[t]).sum())
}

fn rel_rmse(err: f64, norm2: f64) -> f64 {
    if norm2 > 0.0 {
        (err / norm2).sqrt()
    } else {
        0.0
    }
}

pub fn report(measures: &[TensorMeasure], plan: &Plan, fixed_bytes: u64) -> String {
    let planned: Vec<(&TensorMeasure, &str)> =
        measures.iter().filter_map(|m| Some((m, *plan.assign.get(&m.name)?))).collect();
    let norm2: f64 = planned.iter().map(|(m, _)| m.norm2).sum();
    let mut lines = vec!["Mixed K-quant plan (weight-space analysis)".to_string(), String::new()];
    lines.push(format!("{:28}{:>10}{:>15}", "", "size", "weight error"));
    for t in ["Q3_K", "Q4_K", "Q5_K", "Q6_K"] {
        if measures.iter().any(|m| m.err.contains_key(t)) {
            let (b, e) = uniform(measures, t, fixed_bytes);
            lines.push(format!("  uniform {t:<18}{:>7.2} GB{:>14.4}", b as f64 / 1e9, rel_rmse(e, norm2)));
        }
    }
    lines.push(format!(
        "  mixed plan{:15}{:>7.2} GB{:>14.4}   (budget {:.2} GB)",
        "",
        plan.total_bytes as f64 / 1e9,
        rel_rmse(plan.total_err, norm2),
        plan.budget_bytes as f64 / 1e9
    ));
    lines.push("  'weight error' = relative RMS error of the planned tensors' weights; lower is better.".into());
    lines.push(String::new());
    let total_params = planned.iter().map(|(m, _)| m.numel()).sum::<u64>().max(1);
    lines.push("types chosen:".into());
    for t in LADDER {
        let of_type: Vec<_> = planned.iter().filter(|(_, x)| x == t).collect();
        if !of_type.is_empty() {
            let params: u64 = of_type.iter().map(|(m, _)| m.numel()).sum();
            lines.push(format!(
                "  {t:<5} {:>4} tensors  {:5.1}% of planned weights",
                of_type.len(),
                100.0 * params as f64 / total_params as f64
            ));
        }
    }
    let average_bpw = |items: &[(&TensorMeasure, &str)]| {
        let n: u64 = items.iter().map(|(m, _)| m.numel()).sum();
        items.iter().map(|(m, t)| m.numel() as f64 * ggml(t).bytes_per_element() * 8.0).sum::<f64>() / n.max(1) as f64
    };
    let index = compile_regex(r"\.\d+\.").expect("valid");
    let mut groups: BTreeMap<String, Vec<(&TensorMeasure, &str)>> = BTreeMap::new();
    let mut blocks: BTreeMap<u64, Vec<(&TensorMeasure, &str)>> = BTreeMap::new();
    for &(m, t) in &planned {
        groups.entry(index.replace_all(&m.name, ".N.").into_owned()).or_default().push((m, t));
        if let Some(n) =
            m.name.strip_prefix("blocks.").and_then(|r| r.split_once('.')).and_then(|(n, _)| n.parse().ok())
        {
            blocks.entry(n).or_default().push((m, t));
        }
    }
    lines.extend(["", "by tensor role (average bits per weight, lowest first):"].map(String::from));
    let mut roles: Vec<(f64, &String, usize)> =
        groups.iter().map(|(g, items)| (average_bpw(items), g, items.len())).collect();
    roles.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
    lines.extend(roles.iter().take(12).map(|(bpw, g, n)| format!("  {bpw:5.2}  {g}  ({n})")));
    if !blocks.is_empty() {
        lines.extend(["", "by block index (average bits per weight):"].map(String::from));
        let row: Vec<String> = blocks.iter().map(|(i, items)| format!("{i}:{:.1}", average_bpw(items))).collect();
        lines.extend(row.chunks(10).map(|c| format!("  {}", c.join("  "))));
    }
    lines.push(String::new());
    lines.extend(plan.notes.iter().map(|n| format!("note: {n}")));
    lines.push(
        "note: error is measured on the weights only, on a row sample. It is not an image-quality measurement.".into(),
    );
    lines.push("      Compare a uniform file and this plan with fixed-seed renders before trusting it.".into());
    lines.join("\n")
}

pub fn save_plan(path: &Path, plan: &Plan, meta: Value) -> anyhow::Result<()> {
    let doc = json!({
        "format": PLAN_FORMAT,
        "objective": "sum of squared weight error (uniform activation energy assumed)",
        "meta": meta,
        "types": plan.assign,
    });
    Ok(crate::util::atomic_write(path, serde_json::to_string_pretty(&doc)?.as_bytes())?)
}

/// tensor name -> type, validated.
pub fn load_plan(path: &Path) -> anyhow::Result<BTreeMap<String, String>> {
    let doc: Value = std::fs::read_to_string(path)
        .map_err(anyhow::Error::from)
        .and_then(|s| Ok(serde_json::from_str(&s)?))
        .map_err(|e| anyhow::anyhow!("cannot read plan file {}: {e}", path.display()))?;
    let types = doc["types"].as_object().filter(|_| doc["format"] == PLAN_FORMAT);
    let types = types.ok_or_else(|| anyhow::anyhow!("{} is not a {PLAN_FORMAT} plan file", path.display()))?;
    types
        .iter()
        .map(|(name, t)| {
            let t = t.as_str().filter(|t| LADDER.contains(t));
            let t = t.ok_or_else(|| anyhow::anyhow!("plan file uses unsupported types for {name}"))?;
            Ok((name.clone(), t.to_string()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bigger_budget_buys_less_error_and_plans_round_trip() {
        let entries: Vec<TensorEntry> = (0..3)
            .map(|k| TensorEntry {
                name: format!("blocks.{k}.w"),
                rows: 16,
                cols: 256,
                get_rows: Box::new(move |rows: &[usize]| {
                    Ok(rows
                        .iter()
                        .flat_map(|&r| (0..256).map(move |c| ((r * 256 + c) as f32 * (0.7 + k as f32)).sin()))
                        .collect())
                }),
            })
            .collect();
        let (m, skipped) = measure(&entries, 8, &mut |_, _, _| {}, &|| false).unwrap();
        assert!(skipped.is_empty());
        let small = allocate(&m, 0, 0, "Q2_K", "Q8_0").unwrap();
        let mid = allocate(&m, uniform(&m, "Q4_K", 0).0, 0, "Q2_K", "Q8_0").unwrap();
        assert!(!small.fits && mid.fits && mid.total_err < small.total_err && mid.total_bytes <= mid.budget_bytes);
        assert!(report(&m, &mid, 0).contains("types chosen"));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("plan.json");
        save_plan(&path, &mid, json!({})).unwrap();
        assert_eq!(load_plan(&path).unwrap().len(), 3);
    }
}
