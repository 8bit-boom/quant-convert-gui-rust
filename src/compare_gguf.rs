//! Compare quantized GGUFs against a full-precision reference without running
//! the model: dequantize a sample of rows of every shared tensor and measure
//! the error, optionally weighted by an importance matrix.

use crate::gguf::quantize::dequantize;
use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::smart_quant::{load_imatrix, Profiles};
use crate::util::file_name;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn is_float(t: GgmlType) -> bool {
    matches!(t, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

#[derive(serde::Serialize)]
pub struct TensorCmp {
    pub name: String,
    pub qtype: String,
    pub rows_sampled: usize,
    pub rel_l2: f64,
    /// importance-weighted relative error
    pub w_rel_l2: f64,
    pub cos: f64,
    pub snr_db: f64,
    pub ref_elems: usize,
    pub cand_bytes: u64,
}

pub struct FileReport {
    pub path: PathBuf,
    pub file_bytes: u64,
    pub total_params: u64,
    pub tensors: Vec<TensorCmp>,
    pub skipped: BTreeMap<String, usize>,
}

impl FileReport {
    pub fn bpw(&self) -> f64 {
        if self.total_params == 0 {
            0.0
        } else {
            self.file_bytes as f64 * 8.0 / self.total_params as f64
        }
    }
    fn global(&self, pick: impl Fn(&TensorCmp) -> f64) -> f64 {
        let (num, den) = self
            .tensors
            .iter()
            .fold((0.0, 0.0), |(n, d), t| (n + pick(t).powi(2) * t.ref_elems as f64, d + t.ref_elems as f64));
        if den > 0.0 {
            (num / den).sqrt()
        } else {
            f64::NAN
        }
    }
    pub fn rel_l2(&self) -> f64 {
        self.global(|t| t.rel_l2)
    }
    pub fn w_rel_l2(&self) -> f64 {
        self.global(|t| t.w_rel_l2)
    }
}

/// Evenly spaced row numbers, both ends included.
fn sample_indices(rows: usize, max: usize) -> Vec<usize> {
    if rows <= max {
        return (0..rows).collect();
    }
    let step = (rows - 1) as f64 / (max.max(2) - 1) as f64;
    let mut out: Vec<usize> = (0..max).map(|i| (i as f64 * step) as usize).collect();
    if let Some(last) = out.last_mut().filter(|_| max > 1) {
        *last = rows - 1;
    }
    out.dedup();
    out
}

fn read_rows(file: &GgufFile, t: &TensorInfo, width: usize, rows: &[usize]) -> anyhow::Result<Vec<f32>> {
    let row_bytes =
        t.ttype.row_bytes(width).ok_or_else(|| anyhow::anyhow!("row length {width} doesn't fit {}", t.ttype.name()))?;
    let data = file.data(t);
    let mut packed = Vec::with_capacity(rows.len() * row_bytes);
    for &r in rows {
        packed.extend_from_slice(&data[r * row_bytes..(r + 1) * row_bytes]);
    }
    dequantize(&packed, t.ttype)
}

fn compare_file(
    reference: &GgufFile,
    path: &Path,
    profiles: Option<&Profiles>,
    max_rows: usize,
    log: &mut dyn FnMut(&str),
) -> anyhow::Result<FileReport> {
    let cand = GgufFile::open(path)?;
    let mut rep = FileReport {
        path: path.to_path_buf(),
        file_bytes: std::fs::metadata(path)?.len(),
        total_params: 0,
        tensors: Vec::new(),
        skipped: BTreeMap::new(),
    };
    let by_name: std::collections::HashMap<&str, &TensorInfo> =
        reference.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let n = cand.tensors.len();
    for (i, ct) in cand.tensors.iter().enumerate() {
        if i % 100 == 0 || i + 1 == n {
            log(&format!("  tensor {}/{n}\n", i + 1));
        }
        let mut skip = |why: String| *rep.skipped.entry(why).or_default() += 1;
        let Some(rt) = by_name.get(ct.name.as_str()) else {
            skip("missing-in-reference".into());
            continue;
        };
        if rt.shape != ct.shape {
            skip("shape-mismatch".into());
            continue;
        }
        rep.total_params += ct.elements();
        if is_float(ct.ttype) && !is_float(rt.ttype) {
            skip("ref-quantized-cand-float".into());
            continue;
        }
        let width = rt.shape.last().copied().unwrap_or(1) as usize;
        let n_rows = if rt.shape.len() < 2 { 1 } else { rt.elements() as usize / width.max(1) };
        if n_rows < 2 || width < 2 {
            skip("1-D-or-scalar".into());
            continue;
        }
        if !is_float(rt.ttype) {
            skip(format!("ref-read:not a float tensor: {}", rt.ttype.name()));
            continue;
        }
        let rows = sample_indices(n_rows, max_rows);
        let ref_rows = read_rows(reference, rt, width, &rows)?;
        let cand_rows = match read_rows(&cand, ct, width, &rows) {
            Ok(v) if v.len() == ref_rows.len() => v,
            _ => {
                skip(format!("dequant-fail:{}", ct.ttype.name()));
                continue;
            }
        };

        // importance weights, one row of weights per expert group
        let profile = profiles.and_then(|p| p.get(&ct.name)).filter(|(v, g)| v.len() / (*g).max(1) == width);
        let rows_per_group = rt.shape[rt.shape.len() - 2].max(1) as usize;

        let (mut diff2, mut ref2, mut cand2, mut dot, mut w_num, mut w_den) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (k, &row) in rows.iter().enumerate() {
            let weights = profile.map(|(v, g)| {
                let group = (row / rows_per_group).min(g - 1);
                &v[group * width..(group + 1) * width]
            });
            for c in 0..width {
                let a = f64::from(ref_rows[k * width + c]);
                let b = f64::from(cand_rows[k * width + c]);
                let w = weights.map_or(1.0, |w| f64::from(w[c]));
                let d = (b - a) * (b - a);
                diff2 += d;
                ref2 += a * a;
                cand2 += b * b;
                dot += a * b;
                w_num += w * d;
                w_den += w * a * a;
            }
        }
        rep.tensors.push(TensorCmp {
            name: ct.name.clone(),
            qtype: ct.ttype.name().to_string(),
            rows_sampled: rows.len(),
            rel_l2: if ref2 > 0.0 { (diff2 / ref2).sqrt() } else { f64::NAN },
            w_rel_l2: if w_den > 0.0 { (w_num / w_den).sqrt() } else { f64::NAN },
            cos: dot / (ref2.sqrt() * cand2.sqrt()).max(1e-12),
            snr_db: 10.0 * (ref2 / diff2.max(1e-30)).log10(),
            ref_elems: ref_rows.len(),
            cand_bytes: ct.nbytes,
        });
    }
    Ok(rep)
}

fn report(reps: &[FileReport], reference: &Path, top: usize, seconds: f64) -> String {
    let mut out = format!("\nreference: {}\n", reference.display());
    out += &format!("{:<44} {:>6} {:>8} {:>8} {:>7}\n", "candidate", "bpw", "relL2%", "wRelL2%", "SNR dB");
    for r in reps {
        out += &format!(
            "{:<44} {:6.2} {:8.3} {:8.3} {:7.1}\n",
            file_name(&r.path),
            r.bpw(),
            100.0 * r.rel_l2(),
            100.0 * r.w_rel_l2(),
            -20.0 * r.rel_l2().max(1e-12).log10()
        );
    }
    if reps.len() > 1 {
        if let Some(best) = reps.iter().min_by(|a, b| a.w_rel_l2().total_cmp(&b.w_rel_l2())) {
            out += &format!("\nbest weighted error: {}\n", file_name(&best.path));
        }
    }
    for r in reps {
        let mut by_type: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        for t in &r.tensors {
            by_type.entry(&t.qtype).or_default().push(t.w_rel_l2);
        }
        let mut types: Vec<_> = by_type.into_iter().collect();
        types.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));
        out += &format!("\n{} — per-type weighted rel error:\n", file_name(&r.path));
        for (t, v) in types {
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            let max = v.iter().copied().fold(f64::MIN, f64::max);
            out += &format!("  {t:<10} n={:<4} wRelL2% mean={:7.3} max={:7.3}\n", v.len(), 100.0 * mean, 100.0 * max);
        }
        let mut worst: Vec<&TensorCmp> = r.tensors.iter().collect();
        worst.sort_by(|a, b| b.w_rel_l2.total_cmp(&a.w_rel_l2));
        out += &format!("  worst {top} tensors (weighted):\n");
        for t in worst.into_iter().take(top) {
            out += &format!("    {:7.3}%  {:<8} {}\n", t.w_rel_l2 * 100.0, t.qtype, t.name);
        }
        if !r.skipped.is_empty() {
            out += &format!("  skipped: {:?}\n", r.skipped);
        }
    }
    out += &format!("\ncompared in {seconds:.1}s\n");
    out
}

pub struct Options<'a> {
    pub reference: &'a Path,
    pub candidates: &'a [PathBuf],
    pub imatrix: Option<&'a Path>,
    /// 0 = every row
    pub sample_rows: usize,
    pub top: usize,
    pub json: Option<&'a Path>,
}

pub fn run(o: &Options, log: &mut dyn FnMut(&str)) -> anyhow::Result<()> {
    let t0 = Instant::now();
    anyhow::ensure!(o.reference.is_file(), "reference not found: {}", o.reference.display());
    let profiles = o.imatrix.map(load_imatrix).transpose()?;
    if let (Some(p), Some(path)) = (&profiles, o.imatrix) {
        log(&format!("imatrix: {} ({} tensors)\n", path.display(), p.len()));
    }
    let reference = GgufFile::open(o.reference)?;
    if reference.tensors.iter().any(|t| !is_float(t.ttype) && t.nbytes > 1 << 20) {
        log("warning: reference has quantized tensors; metrics will be vs those\n");
    }
    let max_rows = if o.sample_rows > 0 { o.sample_rows } else { usize::MAX };
    let mut reps = Vec::new();
    for path in o.candidates {
        if !path.is_file() {
            log(&format!("candidate not found: {}\n", path.display()));
            continue;
        }
        log(&format!("scoring {} ...\n", file_name(path)));
        reps.push(compare_file(&reference, path, profiles.as_ref(), max_rows, log)?);
    }
    anyhow::ensure!(!reps.is_empty(), "no candidate could be read");
    let seconds = t0.elapsed().as_secs_f64();
    log(&report(&reps, o.reference, o.top, seconds));
    if let Some(path) = o.json {
        let files: Vec<_> = reps
            .iter()
            .map(|r| {
                serde_json::json!({
                    "path": r.path, "bytes": r.file_bytes, "bpw": (r.bpw() * 1e4).round() / 1e4,
                    "rel_l2": r.rel_l2(), "w_rel_l2": r.w_rel_l2(), "tensors": r.tensors,
                })
            })
            .collect();
        let payload = serde_json::json!({
            "reference": o.reference, "imatrix": o.imatrix, "sample_rows": o.sample_rows,
            "seconds": (seconds * 100.0).round() / 100.0, "files": files,
        });
        std::fs::write(path, serde_json::to_vec_pretty(&payload)?)?;
        log(&format!("json report: {}\n", path.display()));
    }
    Ok(())
}
