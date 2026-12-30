#!/usr/bin/env python3
"""Merge a LoRA for ACE Music v1 Flash's language model into its GGUF, once and for all:

	convert/merge_ace_lora.py ACE-Music-V1-Flash-lm-BF16.gguf LORA.safetensors[:S] OUT.gguf

The same sum as `--ace-lora` (SPEC_LORA.md section 7), in float64: W += S * alpha / rank * B @ A,
rounded once to the BF16 of the file. Everything else in the file stays as it is, byte for byte.
Needs numpy and llama.cpp's gguf-py (found beside this repo's llama.cpp).
"""
import json, os, re, shutil, struct, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "llama.cpp" / "gguf-py"))
from gguf import GGUFReader


def read_lora(path):
	with open(path, "rb") as f:
		size = struct.unpack("<Q", f.read(8))[0]
		header = json.loads(f.read(size))
	meta = header.pop("__metadata__", {})
	data = np.memmap(path, np.uint8, "r", 8 + size)
	return meta, {k: data[slice(*v["data_offsets"])].view("<f4").reshape(v["shape"]) for k, v in header.items() if v["dtype"] == "F32" or sys.exit(f"{k}: only F32 adapters")}


def to_bf16(x):
	"""float32 -> bf16, nearest, ties to even."""
	bits = x.astype(np.float32).view(np.uint32)
	return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def main():
	if len(sys.argv) != 4:
		sys.exit(__doc__)
	model, lora, out = sys.argv[1:]
	m = re.fullmatch(r"(.+):([-+.\deE]+)", lora)
	lora, strength = (m[1], float(m[2])) if m else (lora, 1.0)
	meta, factors = read_lora(lora)
	if os.path.exists(out):
		sys.exit(f"{out} exists")
	shutil.copyfile(model, out + ".part")
	reader = GGUFReader(out + ".part", "r+")
	tensors = {t.name: t for t in reader.tensors}
	merged = 0
	for key in sorted(k[:-2] for k in factors if k.endswith("/A")):
		a, b = factors[key + "/A"].astype(np.float64), factors[key + "/B"].astype(np.float64)
		layer, _, name = key.partition("/")
		t = tensors[f"model.language_model.layers.{layer}.{name.replace('/', '.')}.weight"]
		if t.tensor_type.name != "BF16":
			sys.exit(f"{t.name} is {t.tensor_type.name}: merge into the BF16 file, quantize after")
		raw = t.data.view(np.uint16).reshape(b.shape[0], a.shape[1])
		w = (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
		raw[:] = to_bf16(w + strength * float(meta.get("alpha", len(a))) / len(a) * (b @ a))
		merged += 1
	reader.data.flush()
	os.rename(out + ".part", out)
	print(f"merged {merged} of {len(factors) // 2} pairs at strength {strength} into {out}")


main()
