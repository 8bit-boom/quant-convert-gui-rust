//! GPU versions of the app's own encoders, as `wgpu` compute shaders (Vulkan,
//! Metal or DirectX 12, so NVIDIA, AMD, Intel and Apple GPUs).
//!
//! Every function returns `None` when the GPU is not used or fails, and the
//! caller then runs the CPU code. A GPU may round divisions and fuse
//! multiply-adds differently, so its output can differ slightly from the CPU's;
//! `check` measures by how much on this machine.

mod check;

use crate::convrot;

pub use check::{check, VALUES};

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

const GGUF_WGSL: &str = include_str!("gguf.wgsl");
const CONVROT_WGSL: &str = include_str!("convrot.wgsl");

/// Below this many values the transfer costs more than the GPU saves.
const SMALL: usize = 1 << 14;
/// Values per submission: short enough to stay clear of driver watchdogs.
const BATCH: usize = 1 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// a real GPU if there is one, else the CPU
    Auto,
    /// any adapter, including software renderers (for testing), whatever the size
    Gpu,
    Cpu,
}

impl Device {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Some(Self::Auto),
            "gpu" => Some(Self::Gpu),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }
}

static DEVICE: AtomicU8 = AtomicU8::new(0);

pub fn set_device(d: Device) {
    DEVICE.store(d as u8, Ordering::Relaxed);
}

thread_local! {
    /// the GPU test forces the GPU on its own thread; other jobs keep their setting
    static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn device() -> Device {
    if FORCED.get() {
        return Device::Gpu;
    }
    match DEVICE.load(Ordering::Relaxed) {
        1 => Device::Gpu,
        2 => Device::Cpu,
        _ => Device::Auto,
    }
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    software: bool,
    gguf: wgpu::ShaderModule,
    convrot: wgpu::ShaderModule,
    pipelines: Mutex<HashMap<&'static str, wgpu::ComputePipeline>>,
    /// one job at a time: error scopes and GPU memory are shared
    busy: Mutex<()>,
}

fn open() -> Result<Gpu, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let options =
        wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
    let adapter = pollster::block_on(instance.request_adapter(&options)).map_err(|e| e.to_string())?;
    let info = adapter.get_info();
    let descriptor = wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() };
    let (device, queue) = pollster::block_on(adapter.request_device(&descriptor)).map_err(|e| e.to_string())?;
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = |label, source: &str| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        })
    };
    let (gguf, convrot) = (module("gguf", GGUF_WGSL), module("convrot", CONVROT_WGSL));
    if let Some(e) = pollster::block_on(scope.pop()) {
        return Err(format!("the shaders do not compile on this driver: {e}"));
    }
    // a lost or broken device must not take the program down
    device.on_uncaptured_error(std::sync::Arc::new(|e| eprintln!("GPU error: {e}")));
    Ok(Gpu {
        name: format!("{} ({:?})", info.name, info.backend),
        software: info.device_type == wgpu::DeviceType::Cpu,
        device,
        queue,
        gguf,
        convrot,
        pipelines: Mutex::default(),
        busy: Mutex::new(()),
    })
}

fn adapter() -> &'static Result<Gpu, String> {
    static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();
    // a driver that panics while loading counts as no GPU
    GPU.get_or_init(|| std::panic::catch_unwind(open).unwrap_or_else(|_| Err("the graphics driver crashed".into())))
}

/// The GPU to use for `values` numbers, if any.
fn active(values: usize) -> Option<&'static Gpu> {
    let want = device();
    if want == Device::Cpu || values == 0 || (want == Device::Auto && values < SMALL) {
        return None;
    }
    adapter().as_ref().ok().filter(|g| want == Device::Gpu || !g.software)
}

/// One line saying where the app's own encoders run.
pub fn describe() -> String {
    if device() == Device::Cpu {
        return "CPU (GPU turned off)".into();
    }
    match adapter() {
        Ok(g) if !g.software || device() == Device::Gpu => format!("GPU: {}", g.name),
        Ok(g) => format!("CPU (only a software renderer was found: {})", g.name),
        Err(e) => format!("CPU (no usable GPU: {e})"),
    }
}

/// One kernel dispatch: entry point, buffers by binding number, invocations.
struct Pass<'a> {
    entry: &'static str,
    bindings: &'a [(u32, &'a wgpu::Buffer)],
    count: usize,
}

impl Gpu {
    fn buffer(&self, size: usize, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = (size.max(4) as u64).next_multiple_of(4);
        self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false })
    }
    fn storage(&self, size: usize) -> wgpu::Buffer {
        self.buffer(size, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST)
    }
    fn floats(&self, data: &[f32]) -> wgpu::Buffer {
        let b = self.storage(data.len() * 4);
        self.queue.write_buffer(&b, 0, bytemuck::cast_slice(data));
        b
    }
    fn params(&self, values: [u32; 4]) -> wgpu::Buffer {
        let b = self.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        self.queue.write_buffer(&b, 0, bytemuck::cast_slice(&values));
        b
    }

    fn pipeline(&self, module: &wgpu::ShaderModule, entry: &'static str) -> wgpu::ComputePipeline {
        let mut cache = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        cache
            .entry(entry)
            .or_insert_with(|| {
                self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .clone()
    }

    /// Run the passes in order, then read `outputs` back.
    fn run(
        &self,
        module: &wgpu::ShaderModule,
        passes: &[Pass],
        outputs: &[(&wgpu::Buffer, usize)],
    ) -> Option<Vec<Vec<u32>>> {
        let _one = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let invalid = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for p in passes {
            let pipeline = self.pipeline(module, p.entry);
            let entries: Vec<_> = p
                .bindings
                .iter()
                .map(|(binding, b)| wgpu::BindGroupEntry { binding: *binding, resource: b.as_entire_binding() })
                .collect();
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(p.count.div_ceil(64) as u32, 1, 1);
        }
        let staging: Vec<wgpu::Buffer> = outputs
            .iter()
            .map(|(b, size)| {
                let s = self.buffer(*size, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
                encoder.copy_buffer_to_buffer(b, 0, &s, 0, s.size());
                s
            })
            .collect();
        self.queue.submit([encoder.finish()]);
        for s in &staging {
            s.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        }
        let waited = self.device.poll(wgpu::PollType::wait_indefinitely());
        let errors = [pollster::block_on(invalid.pop()), pollster::block_on(memory.pop())];
        if let Some(e) = errors.into_iter().flatten().next() {
            eprintln!("GPU error, using the CPU instead: {e}");
            return None;
        }
        waited.ok()?;
        staging.iter().map(|s| Some(bytemuck::cast_slice(&s.slice(..).get_mapped_range().ok()?).to_vec())).collect()
    }
}

/// Shaders assume finite numbers; anything else takes the CPU path.
fn finite(data: &[f32]) -> bool {
    data.iter().all(|v| v.is_finite())
}

/// Encode GGUF blocks. `entry` is the shader for the type, each block is
/// `block` values in and `bytes` bytes out.
pub(crate) fn encode_blocks(entry: &'static str, data: &[f32], block: usize, bytes: usize) -> Option<Vec<u8>> {
    let gpu = active(data.len())?;
    if !finite(data) {
        return None;
    }
    let words = bytes.div_ceil(4);
    let mut out = Vec::with_capacity(data.len() / block * bytes);
    for chunk in data.chunks(block * (BATCH / block)) {
        let n = chunk.len() / block;
        let (src, dst) = (gpu.floats(chunk), gpu.storage(n * words * 4));
        let params = gpu.params([n as u32, block as u32, words as u32, 0]);
        let pass = Pass { entry, bindings: &[(0, &src), (1, &dst), (2, &params)], count: n };
        let result = gpu.run(&gpu.gguf, &[pass], &[(&dst, n * words * 4)])?;
        for padded in bytemuck::cast_slice::<u32, u8>(&result[0]).chunks_exact(words * 4) {
            out.extend_from_slice(&padded[..bytes]);
        }
    }
    Some(out)
}

/// Rows of width `k` in batches of about `BATCH` values.
fn row_batches(data: &[f32], k: usize) -> impl Iterator<Item = &[f32]> {
    data.chunks(k * (BATCH / k).max(1))
}

/// The ConvRot rotation of rows of width `k` (a multiple of 256), left on the GPU.
fn rotate(gpu: &Gpu, rows: &[f32]) -> Option<wgpu::Buffer> {
    let (src, out) = (gpu.floats(rows), gpu.storage(rows.len() * 4));
    let groups = rows.len() / 256;
    let params = gpu.params([groups as u32, 256, 0, 0]);
    let pass = Pass { entry: "rotate", bindings: &[(0, &src), (2, &params), (3, &out)], count: groups };
    gpu.run(&gpu.convrot, &[pass], &[])?;
    Some(out)
}

/// Row scales (from each row's largest magnitude), then codes packed into words.
fn scale_and_code(
    gpu: &Gpu,
    src: &wgpu::Buffer,
    values: usize,
    k: usize,
    scale: fn(f32) -> f32,
    codes: (&'static str, usize),
) -> Option<(Vec<u32>, Vec<f32>)> {
    let rows = values / k;
    let words = values.div_ceil(codes.1);
    let largest = gpu.storage(rows * 4);
    let params = gpu.params([rows as u32, k as u32, 0, 0]);
    let pass = [Pass { entry: "row_max", bindings: &[(0, src), (2, &params), (3, &largest)], count: rows }];
    let result = gpu.run(&gpu.convrot, &pass, &[(&largest, rows * 4)])?;
    let scales: Vec<f32> = result[0].iter().map(|&v| scale(f32::from_bits(v))).collect();
    let (divisors, out) = (gpu.floats(&scales), gpu.storage(words * 4));
    let params = gpu.params([words as u32, k as u32, 0, 0]);
    let bindings = [(0, src), (1, &out), (2, &params), (4, &divisors)];
    let pass = [Pass { entry: codes.0, bindings: &bindings, count: words }];
    let mut result = gpu.run(&gpu.convrot, &pass, &[(&out, words * 4)])?;
    Some((result.pop()?, scales))
}

/// Per-row INT8: (codes, row scales).
pub(crate) fn int8_rows(w: &[f32], k: usize) -> Option<(Vec<u8>, Vec<f32>)> {
    let gpu = active(w.len())?;
    if !finite(w) {
        return None;
    }
    let (mut codes, mut scales) = (Vec::with_capacity(w.len()), Vec::with_capacity(w.len() / k));
    for chunk in row_batches(w, k) {
        let src = gpu.floats(chunk);
        let (words, s) = scale_and_code(gpu, &src, chunk.len(), k, convrot::int8_scale, ("int8_codes", 4))?;
        codes.extend_from_slice(&bytemuck::cast_slice::<u32, u8>(&words)[..chunk.len()]);
        scales.extend(s);
    }
    Some((codes, scales))
}

/// ConvRot INT4: (packed nibbles, row scales). `k` is a multiple of 256.
pub(crate) fn int4_rows(w: &[f32], k: usize) -> Option<(Vec<u8>, Vec<f32>)> {
    let gpu = active(w.len())?;
    if !finite(w) {
        return None;
    }
    let (mut packed, mut scales) = (Vec::with_capacity(w.len() / 2), Vec::with_capacity(w.len() / k));
    for chunk in row_batches(w, k) {
        let rotated = rotate(gpu, chunk)?;
        let (words, s) = scale_and_code(gpu, &rotated, chunk.len(), k, convrot::int4_scale, ("int4_codes", 8))?;
        packed.extend_from_slice(bytemuck::cast_slice(&words));
        scales.extend(s);
    }
    Some((packed, scales))
}

/// What the GPU found for rows of the grouped W3A8/W4A8/W5A8 formats.
pub(crate) struct GroupedCodes {
    /// one stored code per value
    pub codes: Vec<u8>,
    /// one e4m3 byte per 16 values
    pub s_rel: Vec<u8>,
    /// one per row
    pub s_channel: Vec<f32>,
}

/// `codebook` is `None` for the uniform 5-bit levels. `k` is a multiple of 256.
pub(crate) fn grouped_rows(w: &[f32], k: usize, codebook: Option<&[f32]>) -> Option<GroupedCodes> {
    let gpu = active(w.len())?;
    if !finite(w) {
        return None;
    }
    let levels: Vec<f32> = codebook.map_or_else(|| (-15..=15).map(|v| v as f32).collect(), <[f32]>::to_vec);
    let uniform = u32::from(codebook.is_none());
    let table = gpu.floats(&levels);
    let per_row = k / 16;
    let mut out = GroupedCodes { codes: Vec::with_capacity(w.len()), s_rel: Vec::new(), s_channel: Vec::new() };
    for chunk in row_batches(w, k) {
        let rows = chunk.len() / k;
        let groups = rows * per_row;
        let rotated = rotate(gpu, chunk)?;
        let params = gpu.params([groups as u32, per_row as u32, uniform, levels.len() as u32]);
        let row_params = gpu.params([rows as u32, per_row as u32, uniform, levels.len() as u32]);
        let fitted = gpu.storage(groups * 8);
        let channel = gpu.storage(rows * 4);
        let pass =
            [Pass { entry: "fit", bindings: &[(0, &rotated), (2, &params), (3, &fitted), (5, &table)], count: groups }];
        let fit = gpu.run(&gpu.convrot, &pass, &[(&fitted, groups * 8)])?;
        let pass = [Pass { entry: "channel", bindings: &[(0, &fitted), (2, &row_params), (3, &channel)], count: rows }];
        let largest = gpu.run(&gpu.convrot, &pass, &[(&channel, rows * 4)])?;
        let mut s_channel: Vec<f32> = largest[0].iter().map(|&v| convrot::channel_scale(f32::from_bits(v))).collect();
        // `codes` reads both from one buffer: s_channel, then the group scales
        let mut scales = s_channel.clone();
        scales.extend(fit[0][..groups].iter().map(|&v| f32::from_bits(v)));
        let scales = gpu.floats(&scales);
        let dst = gpu.storage(groups * 20);
        let pass = [Pass {
            entry: "codes",
            bindings: &[(0, &rotated), (1, &dst), (2, &params), (4, &scales), (5, &table)],
            count: groups,
        }];
        let result = gpu.run(&gpu.convrot, &pass, &[(&dst, groups * 20)])?;
        for group in result[0].chunks_exact(5) {
            out.codes.extend_from_slice(bytemuck::cast_slice(&group[..4]));
            out.s_rel.push(group[4] as u8);
        }
        out.s_channel.append(&mut s_channel);
    }
    Some(out)
}
