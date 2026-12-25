# Quant Convert GUI (Rust)

A browser-based GUI for quantizing `.safetensors` models to **FP8**, **INT8**,
**INT8 ConvRot**, **W3A8–W6A8**, **NVFP4**, **INT4 ConvRot** or **GGUF**, and for
turning text LLMs into GGUF with llama.cpp.

This is a Rust port of
[quant-convert-gui](https://github.com/8bit-boom/quant-convert-gui). It is one
binary that serves its own web page.

## Install

You need [Rust](https://rustup.rs). Python is only needed for the formats `ctq`
writes and for the LLM tab, and setup installs it for you.

```bash
./install.sh        # Windows: install.bat
```

That builds the app, uses [pixi](https://pixi.sh) to install Python, PyTorch
(matched to your NVIDIA driver) and
[`ctq`](https://github.com/8bit-boom/convert_to_quant) into `.pixi` in the app's
folder, and starts it at <http://127.0.0.1:7860>. pixi is downloaded from its
GitHub releases if you don't have it, and no installed Python is needed. The
**Install everything missing** button on the Environment tab does the same from
the page. Later: `./run.sh` to start, `./update.sh` to update.

To build only:

```bash
cargo build --release
```

```bash
./target/release/quant-convert-gui
```

## Who does the work

| Output | Done by |
|---|---|
| FP8, INT8, INT8 ConvRot, NVFP4, MXFP8, INT4 (every layer) | `ctq`, run as a subprocess |
| W6A8 with Learned rounding or mixed-precision layers | `ctq`, which saves progress after each finished layer |
| W6A8 with Simple rounding | this app, on the GPU or CPU, with stop and resume |
| INT4 (layers picked by regex), W3A8, W4A8, W5A8 | this app, on the GPU or CPU |
| Image / video GGUF, Krea 2 GGUF | this app, on the GPU or CPU |
| LLM → GGUF, importance matrices, quantizing, perplexity | llama.cpp (the app clones and builds it) |
| GGUF inspector, metadata editor, comparison, Modelfile | this app |

## GPU

The app's own encoders (INT4, W3A8–W5A8, INT8 rows, and the GGUF types Q4_0 to
Q8_0 and Q2_K to Q6_K) run as compute shaders through `wgpu`: Vulkan, Metal or
DirectX 12, so NVIDIA, AMD, Intel and Apple GPUs, with no CUDA toolkit. Without
a usable GPU, or if it fails, they run on the CPU.

For W3A8 to W6A8, automatic mode times the CPU against the GPU on the first
large layer and uses the faster one; `--device gpu` always uses the GPU.

**Test your GPU** with the button on the Environment tab, or:

```bash
./target/release/quant-convert-gui gpu-check
```

It compares each kernel with the CPU code and times both. If bytes differ (GPUs
round differently), it checks that the error against the weights is no worse. A faster
card does not guarantee a faster conversion: the cheap types (Q4_0–Q8_0, INT8,
INT4) spend much of their time moving data to and from the GPU. If the test
shows the CPU winning, untick "Use the GPU" or pass `--device cpu`.

What the other tools do:

- `ctq` uses CUDA through PyTorch.
- llama.cpp is built with CUDA when an NVIDIA GPU and the CUDA toolkit are found
  (Metal on macOS). `llama-quantize` itself only runs on the CPU.

**Is Learned worth it for your model?** On the Convert tab, open *Test Simple
vs Learned on this model*. It converts a few layers both ways and reports each
one's weight error and time (W6A8, INT8 ConvRot, plain INT8). Weight error is
not image quality, so compare images too.

**Size / accuracy mixes.** For Krea2-style models, the Convert tab has ready-made
mixes that keep some layers in INT8 ConvRot or BF16 inside a smaller file. Each
gets its own output filename. Only the plain W6A8 error was measured; the other
percentages are estimates, so compare the result on your model.

**For W6A8, use Simple.** `ctq` calibrates Learned rounding on random data (3072
samples by default). In layers wider than that it fits the samples at the cost of
new inputs: on a test layer twice as wide, weight error rose from 2.05% to 2.49%.
With at least twice as many samples as the layer is wide it changed almost
nothing. A full-model comparison of a Kroma-based checkpoint agreed: Simple had
the lower weight error (2.07% against 2.20%) and about the same output error on
real inputs. INT8 rowwise was more accurate than both, in a larger file.

**For INT8 rowwise, Simple is enough too.** On the same checkpoint, Simple and
Learned both had 0.907% weight error and nearly the same model output error
(1.401% and 1.392%); 0.0004% of the stored weight values differed. Other formats
and calibration on real data were not tested.

## Command line

```text
quant-convert-gui [--host H] [--port P] [--no-browser]   # opens the page in your browser
quant-convert-gui gpu-check        # test the GPU kernels
quant-convert-gui --device cpu ... # auto (default), gpu or cpu; or QUANT_GUI_DEVICE
quant-convert-gui setup            # install PyTorch and ctq with pixi
quant-convert-gui update           # upgrade ctq and llama.cpp, if set up
quant-convert-gui krea2 --src S.safetensors --dst D.gguf --quant q8_0
quant-convert-gui krea2 --src S.safetensors --analyze plan.json
quant-convert-gui krea2-plan MODEL.gguf --target-bpw 4
quant-convert-gui compare REF.gguf CAND.gguf...
quant-convert-gui modelfile MODEL.gguf
```

Files (`downloads/`, `converted/`, `checkpoints/`, `llama.cpp/`, …) are kept in
the current directory, or in `QUANT_GUI_HOME`. `QUANT_GUI_PYTHON` picks the
Python that runs `ctq`, and `QUANT_GUI_TORCH` (`cu130`, `cu128`, ..., `cpu`,
`pypi`) the PyTorch that setup installs.

## Security

The app reads and writes files and runs programs on the machine it runs on. It
listens on `127.0.0.1` only, refuses requests with a foreign `Host` or `Origin`,
and only lets the browser download files the current session produced.

`--host` / `QUANT_GUI_HOST` can expose it on a network. **There is no
authentication**: anyone who can reach the port can use it. Don't do that on a
network you don't trust.

## Differences from the Python version

- INT4, W3A8–W6A8 and GGUF encoding use the GPU through `wgpu` rather than
  PyTorch or Triton. The "Device override" box only affects `ctq`.
- INT4 and W3A8–W5A8 are reimplemented rather than calling `comfy-kitchen`.
  On the test tensors the integer codes matched, except for a few rounding ties
  in W3A8/W4A8, and scales differed by about one part in a million.
- There are no file uploads in the browser. Type the path of a file on the
  machine running the app.
- Download resume and the llama.cpp build-parallelism box were not ported.
- The smart per-tensor tuner and the Krea 2 K-quant planner read tensor shapes
  in the right order. The Python version reversed rows and columns in places,
  so the two can assign different types.
- A run is no longer compared with an earlier one that had no optimizer loop.
- Resume checkpoints from the Python version are not guaranteed to load.

## What has been tested

`cargo test` covers the GGUF block encoders and IQ decoders against reference
output from ggml / gguf-py, among other things.

The following was also compared with the Python original during the port, on
small synthetic models: the image GGUF converter (every quant type), the Krea 2
converter and analyzer, GGUF comparison, and INT4 / W3A8–W5A8.

The web UI was driven in Chromium on Linux, including real `ctq` 1.4.2 (on the
CPU) and a llama.cpp build on a tiny model.

Built-in W6A8 was compared with `ctq` on a small test model: the same weight
codes and group scales except for about one value in 100,000 (float rounding),
row scales equal to within 0.0001%. Both try four e4m3 group scales either side
of the fitted one, which lowered weight error by about 2.7% in that test
compared with trying one, as ComfyUI's own quantizer does. Unlike `ctq` it
leaves biases as they were (`ctq` adjusts them from random calibration inputs)
and keeps all-zero layers zero. Its output has not been loaded in ComfyUI yet.

The GPU kernels are checked against the CPU code in CI. On a software Vulkan
driver their output is identical. On DirectX 12 (software) and Metal (a virtual
Apple GPU) some bytes differ because those drivers round differently; the test
compares the quantization error of both to tell that apart from a fault.

**Not tested:** any physical GPU (including speed), real-size models, running the
app on Windows and macOS, Hugging Face downloads, the `setup` command, and
`ctq`'s own stop/resume checkpoints (only against a stand-in).
