//! Sharded safetensors checkpoints (`model-00001-of-00005.safetensors` plus an
//! optional index). INT4 and GGUF read the shards in place; ctq only reads one
//! file, so `merge` streams the raw bytes into one.

use crate::util::file_name;
use serde_json::{Map, Value};
use sha1::{Digest, Sha1};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const INDEX_SUFFIX: &str = ".safetensors.index.json";
const COPY_CHUNK: usize = 16 * 1024 * 1024;
const MAX_HEADER: u64 = 256 * 1024 * 1024;

/// The shard set is incomplete, ambiguous or inconsistent, or a file is bad.
#[derive(Debug)]
pub struct ShardError(pub String);

impl std::fmt::Display for ShardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ShardError {}

fn err<T>(msg: impl Into<String>) -> Result<T, ShardError> {
    Err(ShardError(msg.into()))
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShardName {
    pub prefix: String,
    pub idx: u32,
    pub total: u32,
    pub width: usize,
}

/// Parse `<prefix>-00001-of-00005.safetensors`.
pub fn parse_shard_name(name: &str) -> Option<ShardName> {
    let stem = name.strip_suffix(".safetensors")?;
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (prefix, idx) = rest.rsplit_once('-')?;
    let digits = |s: &str| (3..=6).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit());
    if prefix.is_empty() || !digits(idx) || !digits(total) {
        return None;
    }
    Some(ShardName { prefix: prefix.into(), idx: idx.parse().ok()?, total: total.parse().ok()?, width: idx.len() })
}

pub fn shard_file_name(prefix: &str, idx: u32, total: u32, width: usize) -> String {
    format!("{prefix}-{idx:0width$}-of-{total:0width$}.safetensors")
}

#[derive(Debug, Clone)]
pub struct ShardSet {
    /// every shard, in order, all verified to exist
    pub files: Vec<PathBuf>,
    pub logical_name: String,
    pub index_path: Option<PathBuf>,
    pub weight_map: Option<HashMap<String, String>>,
}

impl ShardSet {
    /// The index if there is one, else the first shard.
    pub fn entry_path(&self) -> &Path {
        self.index_path.as_deref().unwrap_or(&self.files[0])
    }
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().filter_map(|p| std::fs::metadata(p).ok()).map(|m| m.len()).sum()
    }
}

/// Filename stem with any shard/index suffix removed, for output naming.
pub fn logical_stem(path: impl AsRef<Path>) -> String {
    let path = path.as_ref();
    if path.is_dir() {
        return match from_directory(path) {
            Ok(Some(s)) => s.logical_name,
            _ => file_name(path),
        };
    }
    let name = file_name(path);
    if let Some(stem) = name.strip_suffix(INDEX_SUFFIX) {
        return stem.to_string();
    }
    match parse_shard_name(&name) {
        Some(s) => s.prefix,
        None => crate::util::file_stem(path),
    }
}

fn parent_of(path: &Path) -> &Path {
    path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

fn from_index(index_path: &Path) -> Result<ShardSet, ShardError> {
    let name = file_name(index_path);
    let data: Value = std::fs::read(index_path)
        .map_err(|e| e.to_string())
        .and_then(|raw| serde_json::from_slice(&raw).map_err(|e| e.to_string()))
        .map_err(|e| ShardError(format!("Couldn't read the shard index {name}: {e}")))?;
    let Some(map) = data.get("weight_map") else {
        return err(format!("Couldn't read the shard index {name}: 'weight_map'"));
    };
    let weight_map: Option<HashMap<String, String>> =
        serde_json::from_value(map.clone()).ok().filter(|m: &HashMap<_, _>| !m.is_empty());
    let Some(weight_map) = weight_map else { return err(format!("{name} has an empty or invalid weight_map.")) };

    let mut names: Vec<&String> = weight_map.values().collect::<BTreeSet<_>>().into_iter().collect();
    // shard names come from a file: never let them point outside the folder
    if names.iter().any(|n| n.contains(['/', '\\']) || n.as_str() == "..") {
        return err(format!("{name} has an empty or invalid weight_map."));
    }
    let dir = parent_of(index_path);
    let missing: Vec<&str> = names.iter().filter(|n| !dir.join(n).is_file()).map(|n| n.as_str()).collect();
    if !missing.is_empty() {
        let more = if missing.len() > 5 { format!(" (and {} more)", missing.len() - 5) } else { String::new() };
        return err(format!(
            "{name} lists {} shard files but {} are missing: {}{more}. Download them into the same folder first.",
            names.len(),
            missing.len(),
            missing[..missing.len().min(5)].join(", ")
        ));
    }
    names.sort_by_key(|n| (parse_shard_name(n).map_or(0, |s| s.idx), n.to_string()));
    Ok(ShardSet {
        files: names.iter().map(|n| dir.join(n)).collect(),
        logical_name: name
            .strip_suffix(INDEX_SUFFIX)
            .map(str::to_string)
            .unwrap_or_else(|| crate::util::file_stem(index_path)),
        index_path: Some(index_path.to_path_buf()),
        weight_map: Some(weight_map),
    })
}

fn dir_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn from_shard_file(path: &Path, parsed: &ShardName) -> Result<ShardSet, ShardError> {
    let dir = parent_of(path);
    let ShardName { prefix, total, width, .. } = parsed;
    let mut found: BTreeMap<u32, PathBuf> = BTreeMap::new();
    for name in dir_names(dir) {
        if let Some(s) = parse_shard_name(&name) {
            if &s.prefix == prefix && s.total == *total {
                found.insert(s.idx, dir.join(name));
            }
        }
    }
    let missing: Vec<u32> = (1..=*total).filter(|i| !found.contains_key(i)).collect();
    if !missing.is_empty() {
        let names: Vec<String> = missing.iter().take(5).map(|i| shard_file_name(prefix, *i, *total, *width)).collect();
        let more = if missing.len() > 5 { format!(" (and {} more)", missing.len() - 5) } else { String::new() };
        return err(format!(
            "Sharded checkpoint '{prefix}' is incomplete: {} of {total} shard files are missing - {}{more}. Download them into the same folder first.",
            missing.len(),
            names.join(", ")
        ));
    }
    let index = dir.join(format!("{prefix}{INDEX_SUFFIX}"));
    if index.is_file() {
        return from_index(&index);
    }
    Ok(ShardSet {
        files: found.into_values().collect(),
        logical_name: prefix.clone(),
        index_path: None,
        weight_map: None,
    })
}

fn from_directory(dir: &Path) -> Result<Option<ShardSet>, ShardError> {
    let names = dir_names(dir);
    let dir_label = file_name(dir);
    let indexes: Vec<&String> = names.iter().filter(|n| n.ends_with(INDEX_SUFFIX)).collect();
    match indexes.len() {
        0 => {}
        1 => return from_index(&dir.join(indexes[0])).map(Some),
        n => {
            let list = indexes.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ");
            return err(format!(
                "{dir_label}/ contains {n} shard indexes ({list}). Point at the one you want directly."
            ));
        }
    }
    let mut groups: BTreeMap<(String, u32), (PathBuf, ShardName)> = BTreeMap::new();
    for name in &names {
        if let Some(s) = parse_shard_name(name) {
            groups.entry((s.prefix.clone(), s.total)).or_insert((dir.join(name), s));
        }
    }
    match groups.len() {
        0 => Ok(None),
        1 => {
            let (path, parsed) = groups.into_values().next().expect("one group");
            from_shard_file(&path, &parsed).map(Some)
        }
        n => {
            let list = groups.keys().map(|k| k.0.as_str()).collect::<Vec<_>>().join(", ");
            err(format!("{dir_label}/ contains {n} different shard sets ({list}). Point at one shard file directly."))
        }
    }
}

/// The ShardSet `path` belongs to, or None for a plain single file. Errors on
/// an incomplete or ambiguous set - never returns a partial one.
pub fn find_shards(path: impl AsRef<Path>) -> Result<Option<ShardSet>, ShardError> {
    let p = path.as_ref();
    if p.is_dir() {
        return from_directory(p);
    }
    let name = file_name(p);
    if name.ends_with(INDEX_SUFFIX) {
        return if p.is_file() { from_index(p).map(Some) } else { Ok(None) };
    }
    match parse_shard_name(&name) {
        Some(parsed) => from_shard_file(p, &parsed).map(Some),
        None => Ok(None),
    }
}

/// A file, or a folder holding a shard set (even an incomplete one, so the
/// caller gets the specific missing-shard message).
pub fn input_exists(path: impl AsRef<Path>) -> bool {
    let p = path.as_ref();
    p.is_file() || (p.is_dir() && !matches!(from_directory(p), Ok(None)))
}

/// One line for logs, e.g. '5 shards, 26.10 GB (index: model.safetensors.index.json)'.
pub fn describe(path: impl AsRef<Path>) -> Result<String, ShardError> {
    Ok(find_shards(path)?
        .map(|s| {
            let idx = s
                .index_path
                .as_ref()
                .map(|p| format!(", index: {}", file_name(p)))
                .unwrap_or_else(|| ", no index file".into());
            format!("{} shards, {}{idx}", s.files.len(), crate::util::human_size(s.total_bytes()))
        })
        .unwrap_or_default())
}

/// (header JSON, byte offset where tensor data starts) for one file.
pub fn read_header(path: impl AsRef<Path>) -> Result<(Map<String, Value>, u64), ShardError> {
    let path = path.as_ref();
    let name = file_name(path);
    let io = |e: std::io::Error| ShardError(format!("{name}: {e}"));
    let mut f = File::open(path).map_err(io)?;
    let mut raw = [0u8; 8];
    if f.read_exact(&mut raw).is_err() {
        return err(format!("{name} is too small to be a safetensors file."));
    }
    let n = u64::from_le_bytes(raw);
    let size = f.metadata().map_err(io)?.len();
    if n > MAX_HEADER || n > size.saturating_sub(8) {
        return err(format!("{name} has a truncated header - is it fully downloaded?"));
    }
    let mut body = vec![0u8; n as usize];
    f.read_exact(&mut body).map_err(io)?;
    let header = serde_json::from_slice(&body)
        .map_err(|e| ShardError(format!("Couldn't parse {name}'s safetensors header: {e}")))?;
    Ok((header, 8 + n))
}

struct Entry {
    shard: usize,
    start: u64,
    len: u64,
}

fn merge_plan(set: &ShardSet) -> Result<(Vec<u8>, Vec<Entry>, u64), ShardError> {
    let mut metadata = Map::new();
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut tensors = Vec::new();
    for (i, shard) in set.files.iter().enumerate() {
        let (mut header, data_start) = read_header(shard)?;
        if let Some(Value::Object(m)) = header.shift_remove("__metadata__") {
            for (k, v) in m {
                metadata.entry(k).or_insert(v);
            }
        }
        let mut items = Vec::new();
        for (name, info) in header {
            let offsets = info.get("data_offsets").and_then(Value::as_array);
            let range =
                offsets.and_then(|o| Some((o.first()?.as_u64()?, o.get(1)?.as_u64()?))).filter(|(lo, hi)| hi >= lo);
            let Some((lo, hi)) = range else {
                return err(format!("{}: tensor '{name}' has bad data_offsets", file_name(shard)));
            };
            items.push((lo, hi, name, info));
        }
        items.sort_by_key(|t| t.0);
        for (lo, hi, name, info) in items {
            if let Some(&other) = seen.get(&name) {
                return err(format!(
                    "Tensor '{name}' appears in both {} and {}.",
                    file_name(&set.files[other]),
                    file_name(shard)
                ));
            }
            seen.insert(name.clone(), i);
            tensors.push((name, info, Entry { shard: i, start: data_start + lo, len: hi - lo }));
        }
    }
    let mut header = Map::new();
    if !metadata.is_empty() {
        header.insert("__metadata__".into(), Value::Object(metadata));
    }
    let mut cursor = 0u64;
    let mut plan = Vec::new();
    for (name, info, entry) in tensors {
        header.insert(
            name,
            serde_json::json!({"dtype": info.get("dtype"), "shape": info.get("shape"), "data_offsets": [cursor, cursor + entry.len]}),
        );
        cursor += entry.len;
        plan.push(entry);
    }
    let mut body = serde_json::to_vec(&header).map_err(|e| ShardError(e.to_string()))?;
    body.resize(body.len().div_ceil(8) * 8, b' '); // safetensors wants data 8-byte aligned
    let mut bytes = (body.len() as u64).to_le_bytes().to_vec();
    bytes.extend(body);
    Ok((bytes, plan, cursor))
}

/// Same shard set (names, sizes, mtimes) => same cache file.
pub fn merged_path_for(set: &ShardSet, merge_dir: &Path) -> std::io::Result<PathBuf> {
    let mut h = Sha1::new();
    for p in &set.files {
        let m = std::fs::metadata(p)?;
        let mtime = m.modified()?.duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        h.update(format!("{}:{}:{mtime}", file_name(p), m.len()));
    }
    let hex: String = h.finalize().iter().take(4).map(|b| format!("{b:02x}")).collect();
    Ok(merge_dir.join(format!("{}-{hex}.safetensors", set.logical_name)))
}

/// Stream the shards into one file, reporting (done, total, shard name).
/// Written to a temp name and renamed; an identical existing file is reused.
pub fn merge(set: &ShardSet, out_path: &Path, progress: &mut dyn FnMut(u64, u64, &str)) -> anyhow::Result<()> {
    let (header, plan, data_total) = merge_plan(set)?;
    let expected = header.len() as u64 + data_total;
    if std::fs::metadata(out_path).is_ok_and(|m| m.is_file() && m.len() == expected) {
        progress(expected, expected, "(already merged - reusing)");
        return Ok(());
    }
    let dir = parent_of(out_path);
    std::fs::create_dir_all(dir)?;
    if let Some(free) = crate::util::free_space(dir) {
        if free < expected + (64 << 20) {
            let gb = |n: u64| n as f64 / (1u64 << 30) as f64;
            return Err(ShardError(format!(
                "Merging needs about {:.1} GB free in {} but only {:.1} GB is available. Free some space, or convert to INT4/GGUF, which read shards in place without merging.",
                gb(expected), dir.display(), gb(free)
            ))
            .into());
        }
    }
    let tmp = out_path.with_file_name(format!("{}.partial", file_name(out_path)));
    let result = (|| -> anyhow::Result<()> {
        let mut out = File::create(&tmp)?;
        out.write_all(&header)?;
        let mut done = header.len() as u64;
        let mut handles: HashMap<usize, File> = HashMap::new();
        let mut buf = vec![0u8; COPY_CHUNK];
        for e in plan {
            let shard = &set.files[e.shard];
            if let std::collections::hash_map::Entry::Vacant(slot) = handles.entry(e.shard) {
                slot.insert(File::open(shard)?);
            }
            let src = handles.get_mut(&e.shard).expect("just inserted");
            src.seek(SeekFrom::Start(e.start))?;
            let mut left = e.len;
            while left > 0 {
                let n = src.read(&mut buf[..(left.min(COPY_CHUNK as u64) as usize)])?;
                anyhow::ensure!(
                    n > 0,
                    ShardError(format!("{} ended early - is it fully downloaded?", file_name(shard)))
                );
                out.write_all(&buf[..n])?;
                left -= n as u64;
                done += n as u64;
                progress(done, expected, &file_name(shard));
            }
        }
        out.flush()?;
        std::fs::rename(&tmp, out_path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// One entry per shard set for file pickers: (path, total bytes, shards, complete).
pub fn collapse_listing(files: &[PathBuf]) -> Vec<(PathBuf, u64, u32, bool)> {
    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    let mut groups: BTreeMap<(PathBuf, String, u32), Vec<PathBuf>> = BTreeMap::new();
    let mut out = Vec::new();
    for f in files {
        match parse_shard_name(&file_name(f)) {
            Some(s) => groups.entry((parent_of(f).to_path_buf(), s.prefix, s.total)).or_default().push(f.clone()),
            None => out.push((f.clone(), size(f), 1, true)),
        }
    }
    for ((parent, prefix, total), mut members) in groups {
        members.sort();
        let index = parent.join(format!("{prefix}{INDEX_SUFFIX}"));
        let bytes = members.iter().map(|p| size(p)).sum();
        let complete = members.len() == total as usize;
        let entry = if index.is_file() { index } else { members.swap_remove(0) };
        out.push((entry, bytes, total, complete));
    }
    out
}
