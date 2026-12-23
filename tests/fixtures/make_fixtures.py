"""Regenerate the golden files in this folder.

K-quant bytes come from real ggml (the original project's kquants_golden.npz);
legacy types and all decoders come from gguf-py, the reference the Python app used.

    python make_fixtures.py <path to kquants_golden.npz>   # needs numpy + gguf
"""
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as T, quants

out = Path(__file__).parent
z = np.load(sys.argv[1])
x = z["x"].astype(np.float32)
x.tofile(out / "blocks.f32")
for name in ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"):
    z[name].tofile(out / f"{name}.bin")
    np.asarray(quants.dequantize(z[name], T[name]), np.float32).tofile(out / f"{name}.dec")
for name in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "BF16", "F16"):
    packed = np.asarray(quants.quantize(x, T[name]))
    packed.tofile(out / f"{name}.bin")
    np.asarray(quants.dequantize(packed, T[name]), np.float32).tofile(out / f"{name}.dec")
