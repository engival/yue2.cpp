#!/usr/bin/env python3
"""Merge a LoRA for ACE Music v1 Flash's language model into its GGUF, once and for all:

	python3 convert/merge_ace_lora.py ACE-Music-V1-Flash-lm-BF16.gguf LORA.safetensors[:S] OUT.gguf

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
	factors = {}
	for key, v in header.items():
		raw = data[slice(*v["data_offsets"])]
		if v["dtype"] == "BF16":
			x = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
		elif v["dtype"] in ("F16", "F32"):
			x = raw.view("<f" + v["dtype"][1:].replace("16", "2").replace("32", "4"))
		else:
			sys.exit(f"{key} is {v['dtype']}: only F32, F16 and BF16 adapters")
		if not np.isfinite(x).all():
			sys.exit(f"{key} holds a non-finite value")
		factors[key] = x.reshape(v["shape"])
	return meta, factors


def pairs(factors, tensors):
	"""{GGUF tensor: (A, B)}; ends the run at the first key that is not half of a pair that fits."""
	found = {}
	for key in sorted(factors):
		m = re.fullmatch(r"(\d+)/(.+)/[AB]", key) or sys.exit(f"{key} maps to no ACE tensor")
		name = f"model.language_model.layers.{m[1]}.{m[2].replace('/', '.')}.weight"
		a, b = (factors.get(key[:-1] + half) for half in "AB")
		if a is None or b is None:
			sys.exit(f"{key} has no other half")
		if name not in tensors:
			sys.exit(f"{key}: the model has no {name}")
		t = tensors[name]
		shape = [int(n) for n in t.shape]
		if t.tensor_type.name != "BF16":
			sys.exit(f"{name} is {t.tensor_type.name}: merge into the BF16 file, quantize after")
		if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1] or [a.shape[1], b.shape[0]] != shape:
			sys.exit(f"{key}: A {a.shape} and B {b.shape} do not fit {name}, {shape[::-1]}")
		found[name] = (a, b)
	return found or sys.exit("the adapter is empty")


def to_bf16(x):
	"""float32 -> bf16, nearest, ties to even."""
	bits = x.astype(np.float32).view(np.uint32)
	return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def main():
	if len(sys.argv) != 4:
		sys.exit(__doc__)
	model, lora, out = sys.argv[1:]
	m = re.fullmatch(r"(.+):([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", lora)
	lora, strength = (m[1], float(m[2])) if m else (lora, 1.0)
	meta, factors = read_lora(lora)
	if os.path.exists(out):
		sys.exit(f"{out} exists")
	alpha = float(meta["alpha"]) if "alpha" in meta else None
	if alpha is not None and not (np.isfinite(alpha) and alpha > 0):
		sys.exit(f"alpha {alpha} is not a number above 0")
	found = pairs(factors, {t.name: t for t in GGUFReader(model).tensors})
	shutil.copyfile(model, out + ".part")
	reader = GGUFReader(out + ".part", "r+")
	tensors = {t.name: t for t in reader.tensors}
	for name, (a, b) in found.items():
		a, b = a.astype(np.float64), b.astype(np.float64)
		raw = tensors[name].data.view(np.uint16).reshape(b.shape[0], a.shape[1])
		w = (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
		raw[:] = to_bf16(w + strength * (alpha or len(a)) / len(a) * (b @ a))
	reader.data.flush()
	os.rename(out + ".part", out)
	print(f"merged {len(found)} pairs at strength {strength} into {out}")


main()
