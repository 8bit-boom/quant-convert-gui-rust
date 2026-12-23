"""Regenerate the IQ-quant codebooks from gguf-py (MIT, (c) Georgi Gerganov):
    python make_tables.py <output dir>
"""
import pathlib
import sys

import numpy as np
from gguf import GGMLQuantizationType as T
from gguf.quants import _type_traits

out = pathlib.Path(sys.argv[1])
for name in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S"):
    cls = _type_traits[T[name]]
    cls.init_grid()
    cls.grid.astype(np.int8).tofile(out / f"{name.lower()}.bin")
(out / "ksigns.bin").write_bytes(_type_traits[T.IQ2_XXS].ksigns)
