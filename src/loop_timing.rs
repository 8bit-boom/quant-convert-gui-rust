//! Per-tensor optimizer-loop timing, read from ctq's log output.

use crate::util::compile_regex;
use fancy_regex::Regex;
use serde_json::{json, Value};

struct Frame {
    elapsed: u64,
    done: u64,
    total: u64,
    ms_per_iter: Option<f64>,
}

struct Tensor {
    name: String,
    seconds: f64,
    done: u64,
    total: u64,
}

pub struct LoopPhaseTimer {
    /// tqdm frame: "Optimizing ... 1460/2000 [00:11<00:03, 8.1it/s]"
    frame_re: Regex,
    /// "(12/264) Processing (INT8): blocks.0.mlp.up.weight"
    header_re: Regex,
    current: Option<String>,
    last: Option<Frame>,
    tensors: Vec<Tensor>,
}

impl Default for LoopPhaseTimer {
    fn default() -> Self {
        Self {
            frame_re: compile_regex(r"Optimizing\b.*?(\d+)\s*/\s*(\d+)\s*\[(\d+):(\d{2})(?::(\d{2}))?<(?:(?:[^,]*,\s*)(\d+(?:\.\d+)?)(it/s|s/it))?").expect("valid"),
            header_re: compile_regex(r"^\((\d+)/(\d+)\)\s+Processing \(([^)]+)\):\s*(\S+)").expect("valid"),
            current: None,
            last: None,
            tensors: Vec::new(),
        }
    }
}

impl LoopPhaseTimer {
    /// Consume one log line; returns a summary line when a phase closes.
    pub fn feed(&mut self, line: &str) -> Option<String> {
        let mut out = None;
        if let Ok(Some(h)) = self.header_re.captures(line) {
            let name = h.get(4).map(|m| m.as_str().to_string());
            out = self.close();
            self.current = name;
            self.last = None;
        } else if line.contains("Skipping tensor:") && self.current.is_some() {
            out = self.close();
        }
        if self.current.is_none() {
            return out;
        }
        if let Ok(Some(m)) = self.frame_re.captures(line) {
            let number = |i: usize| m.get(i).and_then(|g| g.as_str().parse::<u64>().ok());
            let (Some(done), Some(total), Some(a), Some(b)) = (number(1), number(2), number(3), number(4)) else {
                return out;
            };
            let elapsed = match number(5) {
                Some(c) => a * 3600 + b * 60 + c,
                None => a * 60 + b,
            };
            let ms_per_iter = m.get(6).and_then(|g| g.as_str().parse::<f64>().ok()).filter(|r| *r > 0.0).map(|rate| {
                if m.get(7).is_some_and(|u| u.as_str() == "it/s") {
                    1000.0 / rate
                } else {
                    rate * 1000.0
                }
            });
            self.last = Some(Frame { elapsed, done, total, ms_per_iter });
        }
        out
    }

    /// Close the last open tensor and return the overall summary.
    pub fn finish(&mut self) -> String {
        let mut lines: Vec<String> = self.close().into_iter().collect();
        if self.tensors.is_empty() {
            lines.push(
                "[loop] No optimizer-loop timing found (simple mode, or ctq build without tqdm progress output)."
                    .into(),
            );
        } else {
            let (seconds, iters) = self.totals();
            lines.push(format!(
                "[loop] Optimizer phase total: {seconds:.1}s across {} tensor(s) (~{:.1} ms/iter) — the GPU speed flags affect exactly this phase.",
                self.tensors.len(),
                1000.0 * seconds / iters as f64
            ));
        }
        lines.join("\n")
    }

    fn totals(&self) -> (f64, u64) {
        let seconds = self.tensors.iter().map(|t| t.seconds).sum();
        let iters = self.tensors.iter().map(|t| t.done.max(1)).sum::<u64>().max(1);
        (seconds, iters)
    }

    /// Per-tensor breakdown for the run history.
    pub fn stats(&self) -> Value {
        let round = |x: f64| (x * 1000.0).round() / 1000.0;
        let (seconds, iters) = self.totals();
        json!({
            "tensor_count": self.tensors.len(),
            "total_seconds": round(seconds),
            "total_iters": iters,
            "avg_ms_per_iter": round(1000.0 * seconds / iters as f64),
            "tensors": self.tensors.iter().map(|t| json!({
                "name": t.name, "seconds": round(t.seconds), "iters": t.done, "total_iters": t.total,
                "ms_per_iter": round(1000.0 * t.seconds / t.done.max(1) as f64),
            })).collect::<Vec<_>>(),
        })
    }

    fn close(&mut self) -> Option<String> {
        let name = self.current.take()?;
        let f = self.last.take()?;
        // tqdm has 1 s granularity: estimate sub-second phases as 0.5 s
        let sub_second = f.elapsed == 0;
        let seconds = if sub_second { 0.5 } else { f.elapsed as f64 };
        let (ms, elapsed) = if sub_second {
            (f.ms_per_iter.unwrap_or(0.0), "<0.5s".to_string())
        } else {
            (1000.0 * seconds / f.done.max(1) as f64, format!("~{seconds:.1}s"))
        };
        let chars: Vec<char> = name.chars().collect();
        let short = if chars.len() <= 48 {
            name.clone()
        } else {
            format!("…{}", chars[chars.len() - 47..].iter().collect::<String>())
        };
        self.tensors.push(Tensor { name, seconds, done: f.done, total: f.total });
        Some(format!("[loop] {short}: optimizer {elapsed} ({}/{} iters, ~{ms:.1} ms/iter)", f.done, f.total))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_each_tensor_from_the_log() {
        let mut t = LoopPhaseTimer::default();
        assert!(t.feed("(1/2) Processing (INT8): a.weight").is_none());
        assert!(t.feed("Optimizing:  73%|###  | 1460/2000 [00:11<00:03, 8.1it/s]").is_none());
        let line = t.feed("(2/2) Processing (INT8): b.weight").unwrap();
        assert!(line.contains("a.weight") && line.contains("~11.0s"), "{line}");
        t.feed("Optimizing: 100%| 200/200 [00:00<00:00, 500.0it/s]");
        assert!(t.finish().contains("across 2 tensor(s)"));
        assert_eq!(t.stats()["tensor_count"], 2);
    }
}
