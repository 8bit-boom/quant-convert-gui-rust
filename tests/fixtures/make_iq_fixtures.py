"""Random IQ blocks and what gguf-py decodes them to: python make_iq_fixtures.py <output dir>"""
import pathlib
import sys

import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType as T
from gguf.quants import dequantize

out = pathlib.Path(sys.argv[1])
rng = np.random.default_rng(7)
for name in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS"):
    size = GGML_QUANT_SIZES[T[name]][1]
    blocks = rng.integers(0, 256, (4, size), dtype=np.uint8)
    # a finite, ordinary half-float block scale (IQ1_M packs its scale in the last 8 bytes)
    if name == "IQ1_M":
        for i, nibble in enumerate((0x5, 0xA, 0xC, 0x3)):  # 0x3CA5
            blocks[:, size - 8 + 2 * i + 1] = (blocks[:, size - 8 + 2 * i + 1] & 0x0F) | (nibble << 4)
    else:
        blocks[:, 0], blocks[:, 1] = 0xA5, 0x3C
    blocks.tofile(out / f"{name}.iq")
    dequantize(blocks, T[name]).astype(np.float32).tofile(out / f"{name}.iqdec")
