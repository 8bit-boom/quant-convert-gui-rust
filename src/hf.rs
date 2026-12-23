//! Downloads from the Hugging Face Hub: single files, shard sets, whole model
//! repos, and Unsloth's published importance matrices.

use crate::sharded::{parse_shard_name, shard_file_name};
use serde_json::Value;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

const INDEX_SUFFIX: &str = ".safetensors.index.json";
const MAX_PUBLISHED_MATRIX: u64 = 4 << 30;
/// Unsloth's own names, in its order; `.gguf_file` is renamed to `.gguf`.
const MATRIX_NAMES: &[&str] = &["imatrix_unsloth.dat", "imatrix_unsloth.gguf_file", "imatrix_unsloth.gguf"];
/// Weight formats a safetensors repo doesn't need.
const SKIP_SUFFIXES: &[&str] = &[".bin", ".onnx", ".msgpack", ".h5", ".pth", ".ckpt", ".gguf", ".tflite"];

/// `HF_ENDPOINT` (mirrors, tests) or huggingface.co.
pub fn endpoint() -> String {
    let e = std::env::var("HF_ENDPOINT").ok().filter(|e| !e.is_empty());
    e.unwrap_or_else(|| "https://huggingface.co".into()).trim_end_matches('/').to_string()
}

fn env_token() -> Option<String> {
    ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"]
        .iter()
        .find_map(|k| std::env::var(k).ok())
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

pub fn agent() -> ureq::Agent {
    // Authorization is never forwarded on a redirect (ureq's default), so the
    // token reaches the Hub only, not its CDN.
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(120))
        .try_proxy_from_env(true)
        .user_agent("quant-convert-gui")
        .build()
}

fn get(url: &str, token: Option<&str>) -> Result<ureq::Response, Box<ureq::Error>> {
    let mut request = agent().get(url);
    let token = token.map(str::trim).filter(|t| !t.is_empty()).map(String::from).or_else(env_token);
    if let Some(t) = token.filter(|_| url.starts_with(&format!("{}/", endpoint()))) {
        request = request.set("Authorization", &format!("Bearer {t}"));
    }
    request.call().map_err(Box::new)
}

/// Percent-encode a path, keeping `/`.
fn quote(path: &str) -> String {
    path.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' | b'/' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    pub repo_id: String,
    pub revision: String,
    pub filename: String,
}

impl Target {
    pub fn resolve_url(&self) -> String {
        format!("{}/{}/resolve/{}/{}", endpoint(), quote(&self.repo_id), quote(&self.revision), quote(&self.filename))
    }

    fn sibling(&self, name: &str) -> Target {
        let folder = self.filename.rsplit_once('/').map(|(f, _)| f);
        let filename = folder.map_or_else(|| name.to_string(), |f| format!("{f}/{name}"));
        Target { filename, ..self.clone() }
    }
}

pub fn parse_url(url: &str) -> anyhow::Result<Target> {
    let url = url.trim();
    let parsed = ["https://huggingface.co/", "http://huggingface.co/"]
        .iter()
        .find_map(|p| url.strip_prefix(p))
        .and_then(|rest| {
            let rest = rest.split(['?', '#']).next()?;
            let mut parts = rest.splitn(5, '/');
            let (owner, repo, kind, revision, filename) =
                (parts.next()?, parts.next()?, parts.next()?, parts.next()?, parts.next()?);
            let ok =
                matches!(kind, "blob" | "resolve") && [owner, repo, revision, filename].iter().all(|p| !p.is_empty());
            ok.then(|| Target {
                repo_id: format!("{owner}/{repo}"),
                revision: revision.into(),
                filename: percent_decode(filename),
            })
        });
    parsed.ok_or_else(|| {
        anyhow::anyhow!("That doesn't look like a Hugging Face file URL. Expected something like https://huggingface.co/<owner>/<repo>/blob/main/<file>.safetensors")
    })
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = (b[i] == b'%').then(|| s.get(i + 1..i + 3)).flatten().and_then(|h| u8::from_str_radix(h, 16).ok());
        match hex {
            Some(v) => {
                out.push(v);
                i += 3;
            }
            None => {
                out.push(b[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Progress of the current file: (bytes so far, total or 0).
pub type Progress<'a> = &'a mut dyn FnMut(&str, u64, u64);

/// Stream `url` into `dest` through a `.part` file.
pub fn download_to(
    url: &str,
    dest: &Path,
    token: Option<&str>,
    progress: Progress,
    stopped: &dyn Fn() -> bool,
) -> anyhow::Result<()> {
    let name = crate::util::file_name(dest);
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let response = get(url, token).map_err(|e| match *e {
        ureq::Error::Status(401 | 403, _) => anyhow::anyhow!(
            "The Hub refused {name}: the repo may be private or need you to accept its terms - set a token."
        ),
        ureq::Error::Status(code, _) => anyhow::anyhow!("The Hub answered HTTP {code} for {name}."),
        other => anyhow::anyhow!("Could not download {name}: {other}"),
    })?;
    let total: u64 = response.header("Content-Length").and_then(|v| v.parse().ok()).unwrap_or(0);
    if let (Some(dir), true) = (dest.parent(), total > 0) {
        if crate::util::free_space(dir).is_some_and(|free| free < total) {
            anyhow::bail!(
                "Not enough free disk space in {} for {name} ({})",
                dir.display(),
                crate::util::human_size(total)
            );
        }
    }
    let part = dest.with_file_name(format!("{name}.part"));
    let result = (|| -> anyhow::Result<()> {
        let mut reader = response.into_reader();
        let mut out = std::fs::File::create(&part)?;
        let mut buf = vec![0u8; 1 << 20];
        let mut got = 0u64;
        loop {
            anyhow::ensure!(!stopped(), "Download stopped.");
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
            got += n as u64;
            progress(&name, got, total);
        }
        anyhow::ensure!(total == 0 || got == total, "The download of {name} was cut off. Try again.");
        std::fs::rename(&part, dest)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    result
}

/// A repo-relative path that stays inside the destination folder.
fn safe_join(dir: &Path, name: &str) -> anyhow::Result<PathBuf> {
    let p = Path::new(name);
    let plain = p.components().all(|c| matches!(c, std::path::Component::Normal(_)));
    anyhow::ensure!(plain && !name.is_empty() && !name.contains('\\'), "unsafe file name from the Hub: {name:?}");
    Ok(dir.join(p))
}

fn fetch(
    t: &Target,
    dir: &Path,
    token: Option<&str>,
    progress: Progress,
    stopped: &dyn Fn() -> bool,
) -> anyhow::Result<PathBuf> {
    let base = t.filename.rsplit('/').next().unwrap_or(&t.filename);
    let dest = safe_join(dir, base)?;
    download_to(&t.resolve_url(), &dest, token, progress, stopped)?;
    Ok(dest)
}

/// Download a file URL into `dir`. A link to one shard or to a shard index
/// downloads the whole set and returns the index (or the first shard).
pub fn download(
    url: &str,
    dir: &Path,
    token: Option<&str>,
    progress: Progress,
    stopped: &dyn Fn() -> bool,
) -> anyhow::Result<PathBuf> {
    let target = parse_url(url)?;
    let base = target.filename.rsplit('/').next().unwrap_or(&target.filename).to_string();
    let shard = parse_shard_name(&base);
    if shard.is_none() && !base.ends_with(INDEX_SUFFIX) {
        return fetch(&target, dir, token, progress, stopped);
    }
    let (names, mut index) = if base.ends_with(INDEX_SUFFIX) {
        let index = fetch(&target, dir, token, progress, stopped)?;
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(&index)?)?;
        let map =
            doc["weight_map"].as_object().ok_or_else(|| anyhow::anyhow!("the shard index {base} has no weight_map"))?;
        let names: std::collections::BTreeSet<String> =
            map.values().filter_map(|v| v.as_str().map(String::from)).collect();
        (names.into_iter().collect::<Vec<_>>(), Some(index))
    } else {
        let name = shard.expect("checked above");
        let names = (1..=name.total).map(|i| shard_file_name(&name.prefix, i, name.total, name.width)).collect();
        (names, None)
    };
    if index.is_none() {
        // the index is optional: plenty of repos ship shards without one
        let name = parse_shard_name(&base).map(|s| format!("{}{INDEX_SUFFIX}", s.prefix));
        index = name.and_then(|n| fetch(&target.sibling(&n), dir, token, &mut |_, _, _| {}, stopped).ok());
    }
    let mut first = None;
    for name in &names {
        let local = fetch(&target.sibling(name), dir, token, progress, stopped)?;
        first.get_or_insert(local);
    }
    index.or(first).ok_or_else(|| anyhow::anyhow!("the shard index lists no files"))
}

fn api_json(url: &str, token: Option<&str>) -> Result<Value, Box<ureq::Error>> {
    let response = get(url, token)?;
    serde_json::from_reader(response.into_reader().take(1 << 26))
        .map_err(|e| Box::new(ureq::Error::from(std::io::Error::from(e))))
}

fn siblings(info: &Value) -> impl Iterator<Item = (&str, Option<u64>)> {
    info["siblings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|s| Some((s["rfilename"].as_str()?, s["size"].as_u64())))
}

/// Download a whole model repo (config, tokenizer, safetensors), as LLM → GGUF
/// conversion needs. Files already present at the right size are kept.
pub fn download_repo(
    repo_id: &str,
    dir: &Path,
    token: Option<&str>,
    revision: &str,
    progress: Progress,
    stopped: &dyn Fn() -> bool,
) -> anyhow::Result<PathBuf> {
    let url = format!("{}/api/models/{}/revision/{}?blobs=true", endpoint(), quote(repo_id), quote(revision));
    let info = api_json(&url, token).map_err(|e| anyhow::anyhow!("Couldn't list {repo_id}: {e}"))?;
    std::fs::create_dir_all(dir)?;
    let wanted =
        siblings(&info).filter(|(n, _)| !n.starts_with("original/") && !SKIP_SUFFIXES.iter().any(|s| n.ends_with(s)));
    for (name, size) in wanted {
        let dest = safe_join(dir, name)?;
        if size.is_some() && std::fs::metadata(&dest).ok().map(|m| m.len()) == size {
            continue;
        }
        let target = Target { repo_id: repo_id.into(), revision: revision.into(), filename: name.into() };
        download_to(&target.resolve_url(), &dest, token, progress, stopped)?;
    }
    Ok(dir.to_path_buf())
}

/// `owner/name` → `unsloth/<name>-GGUF`; None for a local folder.
pub fn published_matrix_repo(base: &str) -> Option<String> {
    let mut name = base.trim();
    if name.is_empty() || Path::new(name).is_dir() {
        return None;
    }
    for suffix in ["-unsloth-bnb-4bit", "-bnb-4bit"] {
        name = name.strip_suffix(suffix).unwrap_or(name);
    }
    Some(if name.ends_with("-GGUF") {
        name.to_string()
    } else {
        format!("unsloth/{}-GGUF", name.rsplit('/').next().unwrap_or(name))
    })
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PublishedMatrix {
    pub base: String,
    pub repo: String,
    pub file: String,
    pub size: Option<u64>,
    pub url: String,
    pub cache_file: PathBuf,
    pub cached: bool,
}

pub fn lookup_matrix(base: &str, cache: &Path) -> anyhow::Result<PublishedMatrix> {
    let shown = if base.trim().is_empty() { "This model" } else { base };
    let repo = published_matrix_repo(base).ok_or_else(|| {
        anyhow::anyhow!("{shown} is a folder on this computer, so it has no published matrix on the Hub. Use the original model's Hugging Face id (e.g. google/gemma-3-4b-it).")
    })?;
    let url = format!("{}/api/models/{}?blobs=true", endpoint(), quote(&repo));
    let info = api_json(&url, None).map_err(|e| match *e {
        ureq::Error::Status(401 | 404, _) => anyhow::anyhow!("There is no published matrix for {base}: the Hub has no repository {repo} (or it is private). Measure a matrix yourself with llama-imatrix instead."),
        ureq::Error::Status(403, _) => anyhow::anyhow!("The Hub refused the lookup: {repo} needs you to accept its terms on its Hugging Face page and set HF_TOKEN."),
        other => anyhow::anyhow!("huggingface.co could not be reached ({other}). Only this download needs the internet."),
    })?;
    let found = MATRIX_NAMES.iter().find_map(|n| siblings(&info).find(|(f, _)| f == n));
    let (file, size) = found.ok_or_else(|| {
        anyhow::anyhow!(
            "{repo} exists but holds none of {}: Unsloth publishes no matrix for {base}.",
            MATRIX_NAMES.join(", ")
        )
    })?;
    let local = file.strip_suffix(".gguf_file").map_or_else(|| file.to_string(), |s| format!("{s}.gguf"));
    let cache_file = safe_join(&cache.join(repo.replace('/', "--")), &local)?;
    let cached = std::fs::metadata(&cache_file).is_ok_and(|m| size.is_none_or(|s| s == m.len()));
    Ok(PublishedMatrix {
        base: base.into(),
        url: format!("{}/{}/resolve/main/{file}", endpoint(), quote(&repo)),
        file: file.into(),
        repo,
        size,
        cache_file,
        cached,
    })
}

pub fn download_matrix(m: &PublishedMatrix, progress: Progress, stopped: &dyn Fn() -> bool) -> anyhow::Result<PathBuf> {
    if !m.cached {
        if let Some(size) = m.size.filter(|s| *s > MAX_PUBLISHED_MATRIX) {
            anyhow::bail!(
                "The published matrix is {:.1} GB, far more than a matrix should be; not downloaded.",
                size as f64 / 1e9
            );
        }
        download_to(&m.url, &m.cache_file, None, progress, stopped)?;
    }
    Ok(m.cache_file.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_urls_and_repo_names() {
        let t = parse_url("https://huggingface.co/o/r/blob/main/sub/my%20file.safetensors?download=true").unwrap();
        assert_eq!((t.repo_id.as_str(), t.filename.as_str()), ("o/r", "sub/my file.safetensors"));
        assert_eq!(t.sibling("x.json").filename, "sub/x.json");
        assert!(t.resolve_url().ends_with("/o/r/resolve/main/sub/my%20file.safetensors"));
        assert!(parse_url("https://example.com/o/r/blob/main/f").is_err());
        assert_eq!(
            published_matrix_repo("google/gemma-3-4b-it-bnb-4bit").as_deref(),
            Some("unsloth/gemma-3-4b-it-GGUF")
        );
        assert_eq!(published_matrix_repo("a/b-GGUF").as_deref(), Some("a/b-GGUF"));
        assert!(safe_join(Path::new("/tmp/x"), "../y").is_err() && safe_join(Path::new("/tmp/x"), "/etc/y").is_err());
    }
}
