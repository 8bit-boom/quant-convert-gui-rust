//! Sweep llama-quantize settings at a target bits-per-weight and rank them by
//! reconstruction error against the F16 reference.

use crate::gguf::{quantize::dequantize, GgufFile};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

const DYNAMIC3: &[&str] = &["Q3_K_L", "Q3_K_M", "Q3_K_S", "IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS"];

pub const FAMILY_CANDIDATES: &[(&str, &[&str])] = &[
    ("~2 bpw", &["Q3_K_S", "Q2_K", "Q2_K_S", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS"]),
    ("~3 bpw", DYNAMIC3),
    ("~4 bpw", &["Q4_K_M", "Q4_K_S", "Q4_1", "Q4_0", "IQ4_NL", "IQ4_XS"]),
    ("~5 bpw", &["Q5_K_M", "Q5_K_S", "Q5_1", "Q5_0", "Q6_K"]),
];

/// An embedding holding this share of the parameters gets Q8_0 variants too.
const BIG_EMBED_FRACTION: f64 = 0.15;

pub fn family_candidates(target: &str) -> &'static [&'static str] {
    FAMILY_CANDIDATES.iter().find(|(f, _)| *f == target).map_or(DYNAMIC3, |(_, c)| c)
}

pub fn family_for_bpw(bpw: f64) -> &'static str {
    match bpw {
        b if b < 2.7 => "~2 bpw",
        b if b < 3.7 => "~3 bpw",
        b if b < 4.7 => "~4 bpw",
        _ => "~5 bpw",
    }
}

#[derive(Debug, Clone, Default)]
pub struct BenchRow {
    pub quant: String,
    pub imatrix: bool,
    pub emb_q8: bool,
    pub size_bytes: u64,
    pub seconds: f64,
    /// parameter-weighted RMS of per-tensor relative L2 errors
    pub error: Option<f64>,
    pub bpw: f64,
    pub measured_params: u64,
    pub failed: Option<String>,
}

impl BenchRow {
    pub fn label(&self) -> String {
        format!(
            "{}{}{}",
            self.quant,
            if self.imatrix { " + imatrix" } else { "" },
            if self.emb_q8 { " + embQ8" } else { "" }
        )
    }
}

/// The largest shared tensors whose parameters fit `budget` (whole tensors).
fn sampled_names(reference: &GgufFile, quantized: &GgufFile, budget: Option<u64>) -> (HashSet<String>, u64) {
    let known: HashSet<&str> = reference.tensors.iter().map(|t| t.name.as_str()).collect();
    let mut shared: Vec<_> = quantized.tensors.iter().filter(|t| known.contains(t.name.as_str())).collect();
    shared.sort_by(|a, b| b.elements().cmp(&a.elements()));
    let (mut names, mut total) = (HashSet::new(), 0u64);
    for t in shared {
        if budget.is_some_and(|b| total >= b) {
            break;
        }
        names.insert(t.name.clone());
        total += t.elements();
    }
    (names, total)
}

/// Each tensor contributes ||q-r||/||r|| weighted by its parameter count, so
/// huge constant tables can't swamp the figure.
pub fn relative_error(reference: &GgufFile, quantized: &GgufFile, names: &HashSet<String>) -> anyhow::Result<f64> {
    anyhow::ensure!(!names.is_empty(), "no shared tensor names between reference and quantized file");
    let (mut num, mut den) = (0.0f64, 0.0f64);
    // file order, so the figure is reproducible
    for r in reference.tensors.iter().filter(|t| names.contains(&t.name)) {
        let q = quantized.tensor(&r.name).ok_or_else(|| anyhow::anyhow!("tensor {} is missing", r.name))?;
        anyhow::ensure!(q.elements() == r.elements(), "shape mismatch on {}", r.name);
        let a = dequantize(reference.data(r), r.ttype)?;
        let b = dequantize(quantized.data(q), q.ttype)?;
        let norm: f64 = a.iter().map(|&v| (v as f64).powi(2)).sum();
        if norm <= 0.0 {
            continue;
        }
        let diff: f64 = a.iter().zip(&b).map(|(&x, &y)| (y as f64 - x as f64).powi(2)).sum();
        num += a.len() as f64 * diff / norm;
        den += a.len() as f64;
    }
    Ok(if den > 0.0 { (num / den).sqrt() } else { 0.0 })
}

fn bits_per_weight(file: &GgufFile) -> f64 {
    let bits: u64 = file.tensors.iter().map(|t| t.nbytes * 8).sum();
    let params: u64 = file.tensors.iter().map(|t| t.elements()).sum();
    if params > 0 {
        bits as f64 / params as f64
    } else {
        0.0
    }
}

struct Variant<'a> {
    quant: &'a str,
    imatrix: Option<&'a Path>,
    emb_q8: bool,
}

fn bench_one(binary: &Path, reference: &Path, out: &Path, v: &Variant, budget: u64) -> BenchRow {
    let mut row =
        BenchRow { quant: v.quant.into(), imatrix: v.imatrix.is_some(), emb_q8: v.emb_q8, ..Default::default() };
    let mut cmd = Command::new(binary);
    if let Some(m) = v.imatrix {
        cmd.arg("--imatrix").arg(m);
    }
    if v.emb_q8 {
        cmd.args(["--token-embedding-type", "Q8_0"]);
    }
    cmd.arg(reference).arg(out).arg(v.quant);
    let start = Instant::now();
    let output = cmd.output();
    row.seconds = start.elapsed().as_secs_f64();
    let output = match output {
        Ok(o) => o,
        Err(e) => {
            row.failed = Some(format!("could not launch llama-quantize: {e}"));
            return row;
        }
    };
    if !output.status.success() {
        let text = [String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr)].concat();
        let last = text.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("");
        row.failed = Some(format!("llama-quantize exited {}: {last}", output.status.code().unwrap_or(-1)));
        return row;
    }
    row.size_bytes = std::fs::metadata(out).map(|m| m.len()).unwrap_or(0);
    if row.size_bytes == 0 {
        row.failed = Some("quantized output is empty".into());
        return row;
    }
    let measured = (|| -> anyhow::Result<(f64, f64, u64)> {
        let (r, q) = (GgufFile::open(reference)?, GgufFile::open(out)?);
        let (names, total) = sampled_names(&r, &q, Some(budget));
        Ok((bits_per_weight(&q), relative_error(&r, &q, &names)?, total))
    })();
    match measured {
        Ok((bpw, error, params)) => {
            (row.bpw, row.error, row.measured_params) = (bpw, Some(error), params);
        }
        Err(e) => row.failed = Some(format!("error measurement failed: {e}")),
    }
    row
}

pub struct Sweep<'a> {
    pub reference: &'a Path,
    pub imatrix: Option<&'a Path>,
    pub out_dir: PathBuf,
    pub quantize_bin: &'a Path,
    pub quants: &'a [&'a str],
    pub keep_outputs: bool,
    /// parameters covered by the error sample, at least
    pub error_budget: u64,
}

pub struct SweepResult {
    pub rows: Vec<BenchRow>,
    pub n_params: u64,
}

/// Quantize with every (quant × imatrix [× embQ8]) combination.
pub fn run_sweep(sweep: &Sweep, stopped: &dyn Fn() -> bool, log: &mut dyn FnMut(&str)) -> anyhow::Result<SweepResult> {
    std::fs::create_dir_all(&sweep.out_dir)?;
    let file = GgufFile::open(sweep.reference)?;
    let n_params: u64 = file.tensors.iter().map(|t| t.elements()).sum();
    let largest = file.tensors.iter().max_by_key(|t| t.elements());
    let largest_params = largest.map_or(0, |t| t.elements());
    let fraction = if n_params > 0 { largest_params as f64 / n_params as f64 } else { 0.0 };
    // never below 2x the largest tensor, or only the untouched embedding is measured
    let budget = sweep.error_budget.max(2 * largest_params);
    let emb = fraction >= BIG_EMBED_FRACTION;
    log(&format!(
        "[bench] model: arch={}, {:.2}B params, largest tensor {} ({:.0}M, {:.0}% of params){}\n",
        file.architecture().unwrap_or_else(|| "unknown".into()),
        n_params as f64 / 1e9,
        largest.map_or("?", |t| t.name.as_str()),
        largest_params as f64 / 1e6,
        fraction * 100.0,
        if emb { ", adding Q8_0 token-embedding variants" } else { "" }
    ));
    drop(file);
    let imatrix_variants: Vec<Option<&Path>> = match sweep.imatrix {
        Some(m) if emb => vec![Some(m)],
        Some(m) => vec![Some(m), None],
        None => vec![None],
    };
    let emb_variants: &[bool] = if emb { &[false, true] } else { &[false] };
    let mut rows = Vec::new();
    'sweep: for quant in sweep.quants {
        for &imatrix in &imatrix_variants {
            for &emb_q8 in emb_variants {
                if stopped() {
                    log("[bench] stopped.\n");
                    break 'sweep;
                }
                let v = Variant { quant, imatrix, emb_q8 };
                let out = sweep.out_dir.join(format!(
                    "bench-{quant}{}{}.gguf",
                    if imatrix.is_some() { "-imatrix" } else { "" },
                    if emb_q8 { "-embq8" } else { "" }
                ));
                let row = bench_one(sweep.quantize_bin, sweep.reference, &out, &v, budget);
                log(&match &row.failed {
                    Some(why) => format!("[bench] {}: FAILED — {why}\n", row.label()),
                    None => format!(
                        "[bench] {}: {:.1} MB, {:.2} bpw, {:.1}s, error {:.3e}, ~{:.0}M params sampled\n",
                        row.label(),
                        row.size_bytes as f64 / 1e6,
                        row.bpw,
                        row.seconds,
                        row.error.unwrap_or(0.0),
                        row.measured_params as f64 / 1e6
                    ),
                });
                rows.push(row);
                if !sweep.keep_outputs {
                    let _ = std::fs::remove_file(&out);
                }
            }
        }
    }
    Ok(SweepResult { rows, n_params })
}

/// (best quality, smallest, best value); None when no row succeeded.
pub fn best_settings(rows: &[BenchRow]) -> Option<[(&'static str, &BenchRow); 3]> {
    let ok = || rows.iter().filter(|r| r.failed.is_none());
    let error = |r: &BenchRow| r.error.unwrap_or(f64::INFINITY);
    let quality = ok().min_by(|a, b| error(a).total_cmp(&error(b)))?;
    let smallest = ok().min_by_key(|r| r.size_bytes)?;
    let per_byte = |r: &BenchRow| error(r) / r.size_bytes.max(1) as f64;
    let value = ok().min_by(|a, b| per_byte(a).total_cmp(&per_byte(b)))?;
    Some([("best_quality", quality), ("smallest", smallest), ("best_value", value)])
}

pub fn format_report(result: &SweepResult) -> String {
    let rule = "-".repeat(62);
    let mut lines = vec![
        format!("{:<24} {:>9} {:>6} {:>8} {:>11}", "setting", "size MB", "bpw", "time s", "rel err"),
        rule.clone(),
    ];
    for r in &result.rows {
        lines.push(match &r.failed {
            Some(why) => format!("{:<24} FAILED: {why}", r.label()),
            None => format!(
                "{:<24} {:>9.1} {:>6.2} {:>8.1} {:>11.3e}",
                r.label(),
                r.size_bytes as f64 / 1e6,
                r.bpw,
                r.seconds,
                r.error.unwrap_or(0.0)
            ),
        });
    }
    if let Some(most) = result.rows.iter().map(|r| r.measured_params).max().filter(|m| *m > 0) {
        lines.push(format!(
            "(rel err measured on the largest tensors, ~{:.0}M of {:.2}B params)",
            most as f64 / 1e6,
            result.n_params as f64 / 1e9
        ));
    }
    if let Some(picks) = best_settings(&result.rows) {
        lines.push(rule);
        lines.extend(picks.iter().map(|(name, row)| format!("{name:<24} {}", row.label())));
    }
    lines.join("\n")
}
