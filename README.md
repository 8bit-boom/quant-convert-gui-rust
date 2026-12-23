# Quant Convert GUI (Rust)

A browser-based GUI for quantizing `.safetensors` models to **FP8**, **INT8**,
**INT8 ConvRot**, **W3A8–W6A8**, **NVFP4**, **INT4 ConvRot** or **GGUF**, and for
turning text LLMs into GGUF with llama.cpp.

This is a Rust port of
[quant-convert-gui](https://github.com/8bit-boom/quant-convert-gui). It is one
binary that serves its own web page.

## Install

You need [Rust](https://rustup.rs). Python 3.10+ is only needed for the formats
`ctq` writes and for the LLM tab.

```bash
./install.sh        # Windows: install.bat
```

That builds the app, creates `.venv` with PyTorch (matched to your NVIDIA driver)
and [`ctq`](https://github.com/8bit-boom/convert_to_quant), and starts it at
<http://127.0.0.1:7860>. Later: `./run.sh` to start, `./update.sh` to update.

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
| FP8, INT8, INT8 ConvRot, W6A8, NVFP4, MXFP8, INT4 (every layer) | `ctq`, run as a subprocess |
| INT4 (layers picked by regex), W3A8, W4A8, W5A8 | this app, on the CPU |
| Image / video GGUF, Krea 2 GGUF | this app, on the CPU |
| LLM → GGUF, importance matrices, quantizing, perplexity | llama.cpp (the app clones and builds it) |
| GGUF inspector, metadata editor, comparison, Modelfile | this app |

## Command line

```text
quant-convert-gui [--host H] [--port P]
quant-convert-gui setup            # create .venv with PyTorch and ctq
quant-convert-gui update           # upgrade ctq and llama.cpp, if set up
quant-convert-gui krea2 --src S.safetensors --dst D.gguf --quant q8_0
quant-convert-gui krea2 --src S.safetensors --analyze plan.json
quant-convert-gui krea2-plan MODEL.gguf --target-bpw 4
quant-convert-gui compare REF.gguf CAND.gguf...
quant-convert-gui modelfile MODEL.gguf
```

Files (`downloads/`, `converted/`, `checkpoints/`, `llama.cpp/`, …) are kept in
the current directory, or in `QUANT_GUI_HOME`. `QUANT_GUI_PYTHON` picks the
Python that runs `ctq`.

## Security

The app reads and writes files and runs programs on the machine it runs on. It
listens on `127.0.0.1` only, refuses requests with a foreign `Host` or `Origin`,
and only lets the browser download files the current session produced.

`--host` / `QUANT_GUI_HOST` can expose it on a network. **There is no
authentication**: anyone who can reach the port can use it. Don't do that on a
network you don't trust.

## Differences from the Python version

- INT4, W3A8–W5A8 and GGUF encoding run on the CPU. The "Device override" box
  only affects `ctq`, and the Triton GPU Q8_0 path is not ported.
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

**Not tested:** anything on a GPU, real-size models, Windows and macOS, Hugging
Face downloads, the `setup` command, and `ctq`'s own stop/resume checkpoints
(only against a stand-in).
