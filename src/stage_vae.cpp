// yue2-vae — YuE2 Oobleck audio VAE decoder on ggml.
// See SPEC.md (sections 1, 3, 4) and src/STATUS.md.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include "stage_vae.hpp"

#include "common/device.hpp"
#include "common/flac.hpp"
#include "common/gguf_kv.hpp"
#include "common/opus.hpp"
#include "common/util.hpp"

#include "npy.hpp"
#include "wav.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <vector>

// Everything below is private to this translation unit: the three stages each
// have their own Model / Builder / Graph, and `yue2` links all three.
namespace
{

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

// Debug probes (--probe-dir): keep named intermediates live so they can be read
// back and diffed against another backend. Off by default; costs memory (it also
// blocks op fusion, since a fused chain's inner nodes may not be graph outputs).
static bool        g_probe = false;
static std::string g_probe_dir;

// ---------------------------------------------------------------------------
// model
// ---------------------------------------------------------------------------

struct Config
{
	int channels           = 64;
	std::vector<int> c_mults = {1, 2, 4, 8, 16, 32};
	std::vector<int> strides = {2, 2, 4, 4, 5, 6};
	int latent_dim         = 64;
	int out_channels       = 2;
	int sample_rate        = 48000;
	int downsampling_ratio = 1920;
	int core_frames        = 1024;
	int halo_frames        = 16;
	// Ruach Studio's YuE2-VAE-RS x3 layout ("yue2-vae.*" keys): residual units
	// at the latent rate before the blocks, extra units per block, and the
	// ConvTranspose1d output_padding = stride % 2 m-a-p's decoder leaves out.
	int  pre_units      = 0;
	int  extra_units    = 0;
	bool output_padding = false;
};

struct Model
{
	Config cfg;
	ggml_context *        wctx   = nullptr;   // weight metadata
	ggml_backend_buffer_t wbuf   = nullptr;   // weight storage
	std::map<std::string, ggml_tensor *> tensors;

	ggml_tensor * get(const std::string & name) const
	{
		auto it = tensors.find(name);
		if (it == tensors.end())
		{
			die("missing tensor '%s' in the GGUF", name.c_str());
		}
		return it->second;
	}

	ggml_tensor * opt(const std::string & name) const
	{
		auto it = tensors.find(name);
		return it == tensors.end() ? nullptr : it->second;
	}
};

static bool ends_with(const std::string & s, const char * suf)
{
	const size_t n = strlen(suf);
	return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

// Ruach Studio's YuE2-VAE-RS x3 GGUF speaks the same architecture name and
// graph family under its own "yue2-vae.*" keys (hyphen to the end of yue2-vae).
static bool is_ruach_gguf(gguf_context * gc)
{
	return gguf_find_key(gc, "yue2-vae.latent_channels") >= 0
	    || gguf_find_key(gc, "yue2-vae.upsampling_ratios") >= 0;
}

// One GGUF tensor as F32, widening F16 (the file types the loader accepts).
static void read_gguf_tensor_f32(FILE * f, gguf_context * gc, size_t data_offset, const char * path,
	const char * name, std::vector<float> & out)
{
	const int64_t idx = gguf_find_tensor(gc, name);
	if (idx < 0)
	{
		die("'%s' has no tensor '%s'", path, name);
	}
	const int64_t * ne    = gguf_get_tensor_ne(gc, idx);
	const int64_t   nelem = ne[0] * ne[1] * ne[2] * ne[3];
	const ggml_type type  = gguf_get_tensor_type(gc, idx);
	const size_t    nbytes = gguf_get_tensor_size(gc, idx);
	std::vector<uint8_t> raw(nbytes);
	if (!file_seek64(f, data_offset + gguf_get_tensor_offset(gc, idx)) ||
	    fread(raw.data(), 1, nbytes, f) != nbytes)
	{
		die("truncated tensor data for '%s'", name);
	}
	out.resize((size_t) nelem);
	if (type == GGML_TYPE_F32)
	{
		memcpy(out.data(), raw.data(), (size_t) nelem * sizeof(float));
	} else if (type == GGML_TYPE_F16) {
		ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw.data(), out.data(), nelem);
	} else {
		die("tensor '%s' has unsupported type %s", name, ggml_type_name(type));
	}
}

// torch._weight_norm(v, g, 0) folded: row r of the flat [rows, m] data is
// g[r] * v[r] / ||v[r]|| (double accumulation, narrowed once).
static void fold_weight_norm_ruach(const std::vector<float> & g, const std::vector<float> & v,
	size_t rows, std::vector<float> & out)
{
	const size_t m = v.size() / rows;
	out.resize(v.size());
	for (size_t r = 0; r < rows; r++)
	{
		const float * vr = v.data() + r * m;
		double        sq = 0.0;
		for (size_t i = 0; i < m; i++)
		{
			sq += (double) vr[i] * (double) vr[i];
		}
		const double norm = std::sqrt(sq);
		for (size_t i = 0; i < m; i++)
		{
			out[r * m + i] = (float) ((double) g[r] * (double) vr[i] / norm);
		}
	}
}

// Ruach Studio's YuE2-VAE-RS x3 GGUF (goldhub/YuE2-VAE-RS-x3): module names
// differ from m-a-p's (decoder.conv1, decoder.pre.N, decoder.block.N /
// res_unitJ / snake1 / conv_t1, decoder.conv2), the weight norm is raw
// (weight_g / weight_v) and SnakeBeta alpha/beta are log-scale. Translate
// everything here to the canonical decoder.layers.* names the graph reads.
static void load_ruach_tensors(const char * path, gguf_context * gc, FILE * f, size_t data_offset,
	ggml_backend_t backend, Model & model)
{
	const Config & c     = model.cfg;
	const int      depth = (int) c.strides.size();
	const int      units = 3 + c.extra_units;

	enum PlainKind { COPY, SNAKE_ALPHA, SNAKE_BETA };
	struct Fold  { std::string name, src_v, src_g; int stride; };
	struct Plain { std::string name, src; PlainKind kind; };
	std::vector<Fold>  folds;
	std::vector<Plain> plains;

	const auto add_snake = [&](const std::string & src, const std::string & dst)
	{
		plains.push_back({ dst + ".alpha", src + ".alpha", SNAKE_ALPHA });
		plains.push_back({ dst + ".beta",  src + ".beta",  SNAKE_BETA });
	};
	const auto add_conv = [&](const std::string & src, const std::string & dst, int stride, bool bias)
	{
		folds.push_back({ dst + ".weight", src + ".weight_v", src + ".weight_g", stride });
		if (bias)
		{
			plains.push_back({ dst + ".bias", src + ".bias", COPY });
		}
	};
	const auto add_unit = [&](const std::string & src, const std::string & dst)
	{
		add_snake(src + ".snake1", dst + ".layers.0");
		add_conv (src + ".conv1",  dst + ".layers.1", 0, true);
		add_snake(src + ".snake2", dst + ".layers.2");
		add_conv (src + ".conv2",  dst + ".layers.3", 0, true);
	};

	add_conv("decoder.conv1", "decoder.layers.0", 0, true);
	for (int p = 0; p < c.pre_units; p++)
	{
		add_unit("decoder.pre." + std::to_string(p), "decoder.pre." + std::to_string(p));
	}
	for (int b = 0; b < depth; b++)
	{
		const std::string src = "decoder.block." + std::to_string(b);
		const std::string dst = "decoder.layers." + std::to_string(b + 1);
		add_snake(src + ".snake1", dst + ".layers.0");
		add_conv (src + ".conv_t1", dst + ".layers.1", c.strides[depth - 1 - b], true);
		for (int j = 1; j <= units; j++)
		{
			add_unit(src + ".res_unit" + std::to_string(j), dst + ".layers." + std::to_string(j + 1));
		}
	}
	add_snake("decoder.snake1", "decoder.layers." + std::to_string(depth + 1));
	add_conv ("decoder.conv2", "decoder.layers." + std::to_string(depth + 2), 0, false);

	// Every tensor in the file must be one this layout expects.
	std::set<std::string> used;
	for (const Fold & t : folds)
	{
		used.insert(t.src_v);
		used.insert(t.src_g);
	}
	for (const Plain & t : plains)
	{
		used.insert(t.src);
	}
	for (int64_t i = 0; i < gguf_get_n_tensors(gc); i++)
	{
		const char * name = gguf_get_tensor_name(gc, i);
		if (used.count(name) == 0)
		{
			die("%s: unexpected tensor '%s' — not the YuE2-VAE-RS x3 layout", path, name);
		}
	}

	for (const Plain & t : plains)
	{
		const int64_t idx = gguf_find_tensor(gc, t.src.c_str());
		if (idx < 0)
		{
			die("%s: missing tensor '%s'", path, t.src.c_str());
		}
		ggml_tensor * g = ggml_new_tensor_1d(model.wctx, GGML_TYPE_F32, gguf_get_tensor_ne(gc, idx)[0]);
		ggml_set_name(g, t.name.c_str());
		model.tensors[t.name] = g;
	}
	for (const Fold & t : folds)
	{
		const int64_t idx_v = gguf_find_tensor(gc, t.src_v.c_str());
		const int64_t idx_g = gguf_find_tensor(gc, t.src_g.c_str());
		if (idx_v < 0 || idx_g < 0)
		{
			die("%s: missing tensor '%s'", path, (idx_v < 0 ? t.src_v : t.src_g).c_str());
		}
		const int64_t * ne = gguf_get_tensor_ne(gc, idx_v);
		const int64_t * ng = gguf_get_tensor_ne(gc, idx_g);
		// weight_g is [1, 1, rows] in GGUF order (a [rows, 1, 1] torch tensor);
		// rows is ne[2] for both Conv1d ([K, Cin, Cout]) and ConvTranspose1d
		// ([2s, Cout, Cin]).
		if (ne[3] != 1 || ng[0] != 1 || ng[1] != 1 || ng[3] != 1 || ng[2] != ne[2])
		{
			die("%s: '%s' / '%s' is not a weight-norm pair", path, t.src_g.c_str(), t.src_v.c_str());
		}
		// ConvTranspose1d weights become a kernel-2 Conv1d weight [2, Cin,
		// s * Cout] (see Builder::conv_transpose1d).
		if (t.stride > 0 && ne[0] != 2 * t.stride)
		{
			die("'%s': kernel %lld, expected 2 * stride = %d", t.src_v.c_str(), (long long) ne[0], 2 * t.stride);
		}
		ggml_tensor * g = t.stride > 0
			? ggml_new_tensor_3d(model.wctx, GGML_TYPE_F32, 2, ne[2], t.stride * ne[1])
			: ggml_new_tensor_3d(model.wctx, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
		ggml_set_name(g, t.name.c_str());
		model.tensors[t.name] = g;
	}

	model.wbuf = ggml_backend_alloc_ctx_tensors(model.wctx, backend);
	if (model.wbuf == nullptr)
	{
		die("failed to allocate weight buffer");
	}

	std::vector<float> g, v, w, y;
	for (const Plain & t : plains)
	{
		read_gguf_tensor_f32(f, gc, data_offset, path, t.src.c_str(), y);
		if (t.kind == SNAKE_ALPHA)
		{
			for (float & x : y)
			{
				x = (float) std::exp((double) x);
			}
		} else if (t.kind == SNAKE_BETA) {
			// beta is log-scale; the graph multiplies by 1 / (beta + 1e-9)
			for (float & x : y)
			{
				x = 1.0f / ((float) std::exp((double) x) + 1e-9f);
			}
		}
		ggml_backend_tensor_set(model.tensors[t.name], y.data(), 0, y.size() * sizeof(float));
	}
	for (const Fold & t : folds)
	{
		read_gguf_tensor_f32(f, gc, data_offset, path, t.src_g.c_str(), g);
		read_gguf_tensor_f32(f, gc, data_offset, path, t.src_v.c_str(), v);
		fold_weight_norm_ruach(g, v, g.size(), w);
		if (t.stride > 0)
		{
			const int64_t * ne = gguf_get_tensor_ne(gc, gguf_find_tensor(gc, t.src_v.c_str()));
			const int64_t   k_n = ne[0], cout = ne[1], cin = ne[2];
			const int64_t   s   = t.stride;
			// Output block t (s samples) of the transposed conv is x[t] * w[0:s] +
			// x[t - 1] * w[s:2s]: tap kk = 1 reads x[t], tap kk = 0 reads x[t - 1].
			std::vector<float> re(w.size());
			for (int64_t co = 0; co < cout; co++)
			{
				for (int64_t j = 0; j < s; j++)
				{
					for (int64_t ci = 0; ci < cin; ci++)
					{
						for (int64_t kk = 0; kk < 2; kk++)
						{
							re[(size_t) (kk + 2 * (ci + cin * (j + s * co)))] =
								w[(size_t) (j + s * (1 - kk) + k_n * (co + cout * ci))];
						}
					}
				}
			}
			ggml_backend_tensor_set(model.tensors[t.name], re.data(), 0, re.size() * sizeof(float));
		} else {
			ggml_backend_tensor_set(model.tensors[t.name], w.data(), 0, w.size() * sizeof(float));
		}
	}
}

static void load_model(const char * path, ggml_backend_t backend, Model & model)
{
	gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
	gguf_context * gc = gguf_init_from_file(path, gp);
	if (gc == nullptr)
	{
		die("cannot open GGUF '%s'", path);
	}

	const int64_t arch_id = gguf_find_key(gc, "general.architecture");
	if (arch_id >= 0 && strcmp(gguf_get_val_str(gc, arch_id), "yue2-vae") != 0)
	{
		die("GGUF general.architecture is '%s', expected 'yue2-vae'", gguf_get_val_str(gc, arch_id));
	}

	Config & c = model.cfg;
	const bool ruach = is_ruach_gguf(gc);
	if (ruach)
	{
		c.latent_dim     = kv_i32(gc, "yue2-vae.latent_channels", 64);
		c.sample_rate    = kv_i32(gc, "yue2-vae.sampling_rate", 48000);
		c.halo_frames    = kv_i32(gc, "yue2-vae.halo_frames", 60);
		c.pre_units      = kv_i32(gc, "yue2-vae.decoder_pre_units", 0);
		c.extra_units    = kv_i32(gc, "yue2-vae.decoder_extra_units", 0);
		c.output_padding = true;
		if (!kv_bool(gc, "yue2-vae.weights_f32", true))
		{
			die("'%s': yue2-vae.weights_f32 is false; this decoder is float32 only", path);
		}
		// upsampling_ratios is in execution order (6, 5, 4, 4, 2, 2); c.strides
		// keeps m-a-p's config order, which the graph walks backwards.
		std::vector<int> ratios = kv_i32_array(gc, "yue2-vae.upsampling_ratios", {});
		if (ratios.empty())
		{
			die("'%s': no yue2-vae.upsampling_ratios", path);
		}
		std::reverse(ratios.begin(), ratios.end());
		c.strides             = ratios;
		c.downsampling_ratio  = 1;
		for (int s : c.strides)
		{
			c.downsampling_ratio *= s;
		}
		c.channels = c.latent_dim;
	} else {
		c.channels           = kv_i32(gc, "yue2vae.channels",           c.channels);
		c.c_mults            = kv_i32_array(gc, "yue2vae.c_mults",      c.c_mults);
		c.strides            = kv_i32_array(gc, "yue2vae.strides",      c.strides);
		c.latent_dim         = kv_i32(gc, "yue2vae.latent_dim",         c.latent_dim);
		c.out_channels       = kv_i32(gc, "yue2vae.out_channels",       c.out_channels);
		c.sample_rate        = kv_i32(gc, "yue2vae.sample_rate",        c.sample_rate);
		c.downsampling_ratio = kv_i32(gc, "yue2vae.downsampling_ratio", c.downsampling_ratio);
		c.core_frames        = kv_i32(gc, "yue2vae.decode_core_frames", c.core_frames);
		c.halo_frames        = kv_i32(gc, "yue2vae.decode_halo_frames", c.halo_frames);
	}

	int ratio = 1;
	for (int s : c.strides)
	{
		ratio *= s;
	}
	if (ratio != c.downsampling_ratio)
	{
		die("strides product %d != downsampling_ratio %d", ratio, c.downsampling_ratio);
	}

	const int64_t n_tensors = gguf_get_n_tensors(gc);
	if (n_tensors == 0)
	{
		die("GGUF contains no tensors");
	}

	ggml_init_params ip = {
		/*.mem_size   =*/ ggml_tensor_overhead() * (size_t) (n_tensors + 8),
		/*.mem_buffer =*/ nullptr,
		/*.no_alloc   =*/ true,
	};
	model.wctx = ggml_init(ip);

	FILE * f = fopen(path, "rb");
	if (f == nullptr)
	{
		die("cannot reopen GGUF '%s'", path);
	}
	const size_t data_offset = gguf_get_data_offset(gc);

	if (ruach)
	{
		load_ruach_tensors(path, gc, f, data_offset, backend, model);
		fclose(f);
		gguf_free(gc);
		return;
	}

	// Each decoder block's ConvTranspose1d weight ([2s, Cout, Cin] in ggml order)
	// is rearranged at load into a kernel-2 Conv1d weight [2, Cin, s * Cout]; see
	// Builder::conv_transpose1d.
	std::map<std::string, int> transposed;   // weight name -> stride
	for (size_t i = 0; i < c.strides.size(); i++)
	{
		transposed["decoder.layers." + std::to_string(i + 1) + ".layers.1.weight"] = c.strides[c.strides.size() - 1 - i];
	}

	// Everything lives as F32 on the backend: the graph feeds conv weights to
	// mul_mat as src1, which must be F32. F16 tensors in the file are widened at load.
	for (int64_t i = 0; i < n_tensors; i++)
	{
		const char * name = gguf_get_tensor_name(gc, i);
		const int64_t * ne = gguf_get_tensor_ne(gc, i);
		auto tr = transposed.find(name);
		if (tr != transposed.end())
		{
			const int s = tr->second;
			if (ne[0] != 2 * s)
			{
				die("'%s': kernel %lld, expected 2 * stride = %d", name, (long long) ne[0], 2 * s);
			}
			ggml_tensor * t = ggml_new_tensor_3d(model.wctx, GGML_TYPE_F32, 2, ne[2], s * ne[1]);
			ggml_set_name(t, name);
			model.tensors[name] = t;
			continue;
		}
		ggml_tensor * t = ggml_new_tensor_4d(model.wctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
		ggml_set_name(t, name);
		model.tensors[name] = t;
	}

	model.wbuf = ggml_backend_alloc_ctx_tensors(model.wctx, backend);
	if (model.wbuf == nullptr)
	{
		die("failed to allocate weight buffer");
	}

	std::vector<uint8_t> raw;
	std::vector<float>   conv;
	for (int64_t i = 0; i < n_tensors; i++)
	{
		const std::string name = gguf_get_tensor_name(gc, i);
		const ggml_type type   = gguf_get_tensor_type(gc, i);
		const size_t   nbytes  = gguf_get_tensor_size(gc, i);
		ggml_tensor * t = model.tensors[name];
		const int64_t nelem = ggml_nelements(t);

		raw.resize(nbytes);
		if (!file_seek64(f, data_offset + gguf_get_tensor_offset(gc, i)) ||
		    fread(raw.data(), 1, nbytes, f) != nbytes)
		{
			die("truncated tensor data for '%s'", name.c_str());
		}

		float * src = nullptr;
		if (type == GGML_TYPE_F32)
		{
			src = (float *) raw.data();
		} else if (type == GGML_TYPE_F16) {
			conv.resize((size_t) nelem);
			ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw.data(), conv.data(), nelem);
			src = conv.data();
		} else {
			die("tensor '%s' has unsupported type %s", name.c_str(), ggml_type_name(type));
		}

		// SnakeBeta beta is stored already exponentiated; the graph multiplies
		// by its reciprocal, so fold 1/(beta + 1e-9) in here.
		if (ends_with(name, ".beta"))
		{
			if (src != conv.data())
			{
				conv.assign(src, src + nelem);
				src = conv.data();
			}
			for (int64_t k = 0; k < nelem; k++)
			{
				src[k] = 1.0f / (src[k] + 1e-9f);
			}
		}

		// Output block t (s samples) of the transposed conv is x[t] * w[0:s] +
		// x[t - 1] * w[s:2s]: tap kk = 1 reads x[t], tap kk = 0 reads x[t - 1].
		auto tr = transposed.find(name);
		if (tr != transposed.end())
		{
			const int64_t * ne  = gguf_get_tensor_ne(gc, i);
			const int64_t   k_n = ne[0], cout = ne[1], cin = ne[2];
			const int64_t   s   = tr->second;
			std::vector<float> re((size_t) nelem);
			for (int64_t co = 0; co < cout; co++)
			{
				for (int64_t j = 0; j < s; j++)
				{
					for (int64_t ci = 0; ci < cin; ci++)
					{
						for (int64_t kk = 0; kk < 2; kk++)
						{
							re[(size_t) (kk + 2 * (ci + cin * (j + s * co)))] =
								src[j + s * (1 - kk) + k_n * (co + cout * ci)];
						}
					}
				}
			}
			ggml_backend_tensor_set(t, re.data(), 0, (size_t) nelem * sizeof(float));
			continue;
		}

		ggml_backend_tensor_set(t, src, 0, (size_t) nelem * sizeof(float));
	}
	fclose(f);
	gguf_free(gc);
}

// ---------------------------------------------------------------------------
// graph
// ---------------------------------------------------------------------------

struct Builder
{
	ggml_context * ctx;
	const Model *  model;
	ggml_type      im2col_type;
	std::vector<ggml_tensor *> * probes = nullptr;

	ggml_tensor * probe(ggml_tensor * t, const std::string & name)
	{
		// Skip the very large intermediates (im2col of the wide layers) so a
		// probe run still fits in VRAM.
		if (probes != nullptr && ggml_nelements(t) <= 16 * 1024 * 1024)
		{
			ggml_set_name(t, name.c_str());
			ggml_set_output(t);
			probes->push_back(t);
		}
		return t;
	}

	// x: [L, Cin, 1]; weight: [K, Cin, Cout]
	ggml_tensor * conv1d(ggml_tensor * x, const std::string & prefix, int pad, int dil)
	{
		ggml_tensor * w = model->get(prefix + ".weight");
		ggml_tensor * im2col = ggml_im2col(ctx, w, x, 1, 0, pad, 0, dil, 0, false, im2col_type);
		probe(im2col, prefix + ".im2col");
		ggml_tensor * r = ggml_mul_mat(ctx,
			ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]),
			ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1], w->ne[2]));
		probe(r, prefix + ".mm");
		r = ggml_reshape_3d(ctx, r, im2col->ne[1], w->ne[2], im2col->ne[2]);
		ggml_tensor * b = model->opt(prefix + ".bias");
		if (b != nullptr)
		{
			r = ggml_add(ctx, r, ggml_reshape_3d(ctx, b, 1, b->ne[0], 1));
		}
		return r;
	}

	// torch ConvTranspose1d(stride=s, kernel=2s, padding=p, output_padding=op),
	// as a kernel-2 Conv1d with s * Cout outputs over x padded by one frame each
	// side (weight rearranged at load). The mul_mat gives [L + 1, s, Cout] — s
	// output samples per block — so permute the s phases into time, then crop p
	// samples off each end (and keep op extra at the tail). Same math as
	// ggml_conv_transpose_1d, but on im2col + mul_mat — ggml-vulkan's
	// conv_transpose_1d kernel was 82% of the decode on the Arc.
	ggml_tensor * conv_transpose1d(ggml_tensor * x, const std::string & prefix, int stride, int pad, int out_pad)
	{
		ggml_tensor * w = model->get(prefix + ".weight");   // [2, Cin, s * Cout]
		ggml_tensor * im2col = ggml_im2col(ctx, w, x, 1, 0, 1, 0, 1, 0, false, im2col_type);
		ggml_tensor * r = ggml_mul_mat(ctx,
			ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]),
			ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1], w->ne[2]));
		const int64_t blocks = im2col->ne[1];
		r = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, r, blocks, stride, w->ne[2] / stride), 1, 0, 2, 3));
		r = ggml_reshape_2d(ctx, r, stride * blocks, r->ne[2]);
		if (pad > 0 || out_pad > 0)
		{
			const int64_t len = r->ne[0] - 2 * pad + out_pad;
			GGML_ASSERT(len > 0);
			r = ggml_cont(ctx, ggml_view_2d(ctx, r, len, r->ne[1], r->nb[1], (size_t) pad * r->nb[0]));
		}
		ggml_tensor * b = model->opt(prefix + ".bias");
		if (b != nullptr)
		{
			r = ggml_add(ctx, r, ggml_reshape_3d(ctx, b, 1, b->ne[0], 1));
		}
		return r;
	}

	// x + sin(x * alpha)^2 * inv_beta   (inv_beta folded at load)
	ggml_tensor * snake(ggml_tensor * x, const std::string & prefix)
	{
		ggml_tensor * a  = model->get(prefix + ".alpha");
		ggml_tensor * ib = model->get(prefix + ".beta");
		ggml_tensor * t  = probe(ggml_mul(ctx, x, ggml_reshape_3d(ctx, a, 1, a->ne[0], 1)), prefix + ".sinarg");
		ggml_tensor * s  = probe(ggml_sin(ctx, t), prefix + ".sin");
		s = ggml_sqr(ctx, s);
		s = ggml_mul(ctx, s, ggml_reshape_3d(ctx, ib, 1, ib->ne[0], 1));
		return probe(ggml_add(ctx, x, s), prefix + ".out");
	}

	ggml_tensor * residual_unit(ggml_tensor * x, const std::string & prefix, int dil)
	{
		ggml_tensor * h = snake(x, prefix + ".layers.0");
		h = conv1d(h, prefix + ".layers.1", 3 * dil, dil);
		h = snake(h, prefix + ".layers.2");
		h = conv1d(h, prefix + ".layers.3", 0, 1);
		return ggml_add(ctx, x, h);
	}

	ggml_tensor * decoder_block(ggml_tensor * x, const std::string & prefix, int stride, int n_units, int out_pad)
	{
		static const int dilations[] = { 1, 3, 9 };
		const int pad = (stride + 1) / 2;   // ceil(stride / 2)
		x = snake(x, prefix + ".layers.0");
		x = conv_transpose1d(x, prefix + ".layers.1", stride, pad, out_pad);
		for (int j = 0; j < n_units; j++)
		{
			x = residual_unit(x, prefix + ".layers." + std::to_string(2 + j), dilations[j % 3]);
		}
		return x;
	}
};

struct Graph
{
	ggml_context * ctx   = nullptr;
	ggml_cgraph *  gf    = nullptr;
	ggml_tensor *  input = nullptr;
	ggml_tensor *  out   = nullptr;
	std::vector<ggml_tensor *> probes;
	std::vector<uint8_t> buf;
};

static const size_t GRAPH_NODES = 4096;

static void build_graph(const Model & model, int64_t frames, ggml_type im2col_type, Graph & g)
{
	g.buf.resize(ggml_tensor_overhead() * GRAPH_NODES + ggml_graph_overhead_custom(GRAPH_NODES, false));
	ggml_init_params ip = { g.buf.size(), g.buf.data(), /*.no_alloc =*/ true };
	g.ctx = ggml_init(ip);
	g.gf  = ggml_new_graph_custom(g.ctx, GRAPH_NODES, false);

	Builder b { g.ctx, &model, im2col_type };
	if (g_probe)
	{
		b.probes = &g.probes;
	}
	const Config & c = model.cfg;

	g.input = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, frames, c.latent_dim, 1);
	ggml_set_name(g.input, "latent");
	ggml_set_input(g.input);

	ggml_tensor * x = b.conv1d(g.input, "decoder.layers.0", 3, 1);

	// Ruach's x3 decoder adds residual units at the latent rate before the blocks.
	static const int dilations[] = { 1, 3, 9 };
	for (int p = 0; p < c.pre_units; p++)
	{
		x = b.residual_unit(x, "decoder.pre." + std::to_string(p), dilations[p % 3]);
	}

	const int depth = (int) c.strides.size();   // 6 decoder blocks
	for (int i = 0; i < depth; i++)
	{
		const int stride = c.strides[depth - 1 - i];
		const int out_pad = c.output_padding ? stride % 2 : 0;
		x = b.decoder_block(x, "decoder.layers." + std::to_string(i + 1), stride, 3 + c.extra_units, out_pad);
	}

	x = b.snake(x, "decoder.layers." + std::to_string(depth + 1));
	x = b.conv1d(x, "decoder.layers." + std::to_string(depth + 2), 3, 1);

	ggml_set_output(x);
	ggml_set_name(x, "audio");
	g.out = x;
	ggml_build_forward_expand(g.gf, x);
}

// Per block, torch's ConvTranspose1d output length is stride * L + out_pad -
// (stride % 2): an odd stride loses one sample to ceil(stride / 2) padding with
// no output_padding (m-a-p's 1920*T - 64) and keeps it when output_padding = 1
// (Ruach's x3, 1920*T). The conv1d layers preserve length.
static int64_t output_length(const Config & c, int64_t frames)
{
	int64_t len = frames;
	const int depth = (int) c.strides.size();
	for (int i = 0; i < depth; i++)
	{
		const int stride = c.strides[depth - 1 - i];
		const int out_pad = c.output_padding ? stride % 2 : 0;
		len = (int64_t) stride * len - (stride % 2) + out_pad;
	}
	return len;
}

// ---------------------------------------------------------------------------
// runner
// ---------------------------------------------------------------------------

// Read every probed tensor back and print max |value|; with a non-empty
// --probe-dir also write each one as <dir>/<name>.npy ([ne1, ne0]).
static void dump_probes(const Graph & g)
{
	if (g.probes.empty())
	{
		return;
	}
	std::vector<float> host;
	for (ggml_tensor * t : g.probes)
	{
		host.resize((size_t) ggml_nelements(t));
		ggml_backend_tensor_get(t, host.data(), 0, ggml_nbytes(t));
		float mx = 0.0f;
		for (float v : host)
		{
			mx = std::max(mx, std::fabs(v));
		}
		printf("probe %-52s ne=[%6lld,%5lld] max|v|=%.6g\n",
		       ggml_get_name(t), (long long) t->ne[0], (long long) t->ne[1], mx);
		if (!g_probe_dir.empty())
		{
			const std::string path = g_probe_dir + "/" + ggml_get_name(t) + ".npy";
			const std::string err  = npy::save(path.c_str(), { t->ne[1], t->ne[0] }, host.data());
			if (!err.empty())
			{
				die("%s", err.c_str());
			}
		}
	}
}

struct Runner
{
	const Model *  model;
	ggml_backend_t backend;
	ggml_type      im2col_type;
	std::map<int64_t, ggml_gallocr_t> allocs;

	~Runner()
	{
		for (auto & kv : allocs)
		{
			ggml_gallocr_free(kv.second);
		}
	}

	// latent: [frames, latent_dim] in ggml layout (time fastest).
	// out:    [output_length(cfg, frames), out_channels], channel-major.
	void decode(const float * latent, int64_t frames, std::vector<float> & out, int64_t * us_compute)
	{
		Graph g;
		build_graph(*model, frames, im2col_type, g);

		auto it = allocs.find(frames);
		if (it == allocs.end())
		{
			ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
			if (!ggml_gallocr_reserve(ga, g.gf))
			{
				die("failed to reserve compute buffer for %lld frames", (long long) frames);
			}
			it = allocs.emplace(frames, ga).first;
		}
		if (!ggml_gallocr_alloc_graph(it->second, g.gf))
		{
			die("failed to allocate the compute graph");
		}

		ggml_backend_tensor_set(g.input, latent, 0, (size_t) frames * model->cfg.latent_dim * sizeof(float));

		const int64_t t0 = now_us();
		if (ggml_backend_graph_compute(backend, g.gf) != GGML_STATUS_SUCCESS)
		{
			die("graph compute failed");
		}
		const int64_t t1 = now_us();
		if (us_compute != nullptr)
		{
			*us_compute = t1 - t0;
		}

		dump_probes(g);

		const int64_t expect = output_length(model->cfg, frames);
		if (g.out->ne[0] != expect || g.out->ne[1] != model->cfg.out_channels)
		{
			die("unexpected output shape [%lld, %lld], expected [%lld, %d]",
			    (long long) g.out->ne[0], (long long) g.out->ne[1],
			    (long long) expect, model->cfg.out_channels);
		}

		out.resize((size_t) ggml_nelements(g.out));
		ggml_backend_tensor_get(g.out, out.data(), 0, ggml_nbytes(g.out));
		ggml_free(g.ctx);
	}
};

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

static void usage(const char * argv0)
{
	fprintf(stderr,
		"usage: %s -m vae.gguf -i latent.npy -o out.wav|out.flac|out.opus\n"
		"           [--gpu N] [--cpu] [--threads N] [--opus-bitrate 160]\n"
		"           [--core-frames 256] [--halo-frames 16] [--im2col f32|f16]\n"
		"           [--frames N] [--npy out.npy] [--full] [--vk-f16-matmul]\n"
		"           [--probe] [--probe-dir DIR]   # debug: dump intermediates\n", argv0);
}

} // namespace

VaeParams parse_vae_args(const char * argv0, int argc, char ** argv)
{
	VaeParams p;
	for (int i = 1; i < argc; i++)
	{
		const std::string a = argv[i];
		if (a == "-m" || a == "--model")
		{
			p.model = need(argc, argv, i);
		} else if (a == "-i" || a == "--input") {
			p.input = need(argc, argv, i);
		} else if (a == "-o" || a == "--output") {
			p.output = need(argc, argv, i);
		} else if (a == "--npy") {
			p.npy_out = need(argc, argv, i);
		} else if (a == "--device") {
			p.device = need(argc, argv, i);
		} else if (a == "--cpu") {
			p.device = "cpu";
		} else if (a == "--gpu") {
			p.gpu = atoi(need(argc, argv, i));
		} else if (a == "--threads" || a == "-t") {
			p.threads = atoi(need(argc, argv, i));
		} else if (a == "--core-frames") {
			p.core_frames = atoi(need(argc, argv, i));
		} else if (a == "--halo-frames") {
			p.halo_frames = atoi(need(argc, argv, i));
		} else if (a == "--opus-bitrate") {
			p.opus_bitrate = atoi(need(argc, argv, i));
			if (p.opus_bitrate < opus::BITRATE_MIN || p.opus_bitrate > opus::BITRATE_MAX)
			{
				die("--opus-bitrate must be between %d and %d kbit/s", opus::BITRATE_MIN, opus::BITRATE_MAX);
			}
		} else if (a == "--vk-f16-matmul") {
			p.vk_f16_matmul = true;
		} else if (a == "--probe") {
			g_probe = true;
		} else if (a == "--probe-dir") {
			g_probe     = true;
			g_probe_dir = need(argc, argv, i);
		} else if (a == "--frames") {
			p.frames = atoll(need(argc, argv, i));
		} else if (a == "--im2col") {
			const std::string v = need(argc, argv, i);
			if (v == "f32")
			{
				p.im2col_type = GGML_TYPE_F32;
			} else if (v == "f16") {
				p.im2col_type = GGML_TYPE_F16;
			} else {
				die("--im2col must be f32 or f16");
			}
		} else if (a == "--full") {
			p.full = true;
		} else if (a == "-h" || a == "--help") {
			usage(argv0);
			exit(0);
		} else {
			usage(argv0);
			die("unknown argument '%s'", argv[i]);
		}
	}

	if (p.model.empty() || p.input.empty())
	{
		usage(argv0);
		die("-m and -i are required");
	}
	if (p.output.empty() && p.npy_out.empty())
	{
		usage(argv0);
		die("at least one of -o / --npy is required");
	}
	// An Opus-less build says so here rather than after the decode, with the
	// output name already in hand and nothing written yet.
	const std::string opus_err = opus::check_support(p.output);
	if (!opus_err.empty())
	{
		die("%s", opus_err.c_str());
	}
	if (p.core_frames < 1)
	{
		die("--core-frames must be >= 1");
	}
	if (p.halo_frames < 16)
	{
		die("--halo-frames must be >= 16 for this decoder");
	}
	return p;
}

// The device and the weights, everything of a run that does not depend on the song.
struct VaeSession
{
	ggml_backend_t backend = nullptr;
	Model          model;
};

static VaeSession * vae_open(const VaeParams & p)
{
	// backend ---------------------------------------------------------------
	// Every Conv1d here is im2col + mul_mat, and fp16 operand staging silently
	// costs ~1.7e-4 relative error per conv, which the decoder's ~40 SnakeBeta
	// non-linearities amplify into a ~65 dB noise floor with occasional ~85 ms
	// bursts. vulkan_want_exact_f32() selects the genuinely-F32 pipelines.
	if (p.device == "vulkan" && !p.vk_f16_matmul)
	{
		vulkan_want_exact_f32();
	}

	VaeSession * s = new VaeSession;
	ggml_backend_t backend = s->backend = init_compute_backend(p.device, p.gpu, p.threads);
	printf("backend: %s (%s)\n",
	       ggml_backend_name(backend),
	       ggml_backend_dev_description(ggml_backend_get_device(backend)));

	// model -----------------------------------------------------------------
	Model & model = s->model;
	int64_t t0 = now_us();
	load_model(p.model.c_str(), backend, model);
	printf("load:    %.3f s (%zu tensors, %.1f MiB)\n",
	       (now_us() - t0) / 1e6, model.tensors.size(),
	       ggml_backend_buffer_get_size(model.wbuf) / 1024.0 / 1024.0);
	return s;
}

void vae_close(VaeSession * s)
{
	if (s == nullptr)
	{
		return;
	}
	ggml_free(s->model.wctx);
	ggml_backend_buffer_free(s->model.wbuf);
	ggml_backend_free(s->backend);
	delete s;
}

int run_vae(const VaeParams & p)
{
	ggml_time_init();

	VaeSession * session = p.session != nullptr ? *p.session : nullptr;
	if (session == nullptr)
	{
		session = vae_open(p);
		if (p.session != nullptr)
		{
			*p.session = session;
		}
	}
	const ggml_backend_t backend = session->backend;
	const Model &        model   = session->model;
	if (model.cfg.output_padding)
	{
		// YuE2-VAE-RS x3: float32 only (its weights and the exact-F32 Vulkan
		// pipelines; fp16 matmul staging costs ~40 dB above 4 kHz). The
		// standalone `yue2 vae` defaults are already exact; refuse opt-ins.
		if (p.im2col_type == GGML_TYPE_F16)
		{
			die("--im2col f16: the YuE2-VAE-RS x3 decoder is float32 only");
		}
		if (p.device == "vulkan" && p.vk_f16_matmul)
		{
			die("--vk-f16-matmul: the YuE2-VAE-RS x3 decoder is float32 only");
		}
	}

	// latent ----------------------------------------------------------------
	npy::Array in;
	const std::string err = npy::load(p.input.c_str(), in);
	if (!err.empty())
	{
		die("%s", err.c_str());
	}

	const int C = model.cfg.latent_dim;
	int64_t frames = 0;
	std::vector<float> latent;   // ggml layout: [T, C], time fastest
	if (in.shape.size() == 2 && in.shape[1] == C)
	{
		// [T, C] C-order -> transpose
		frames = in.shape[0];
		latent.resize((size_t) frames * C);
		for (int64_t t = 0; t < frames; t++)
		{
			for (int c = 0; c < C; c++)
			{
				latent[(size_t) c * frames + t] = in.data[(size_t) t * C + c];
			}
		}
		printf("latent:  %s shape [%lld, %d] (interpreted as [T, C])\n",
		       p.input.c_str(), (long long) frames, C);
	} else if ((in.shape.size() == 2 && in.shape[0] == C) ||
	           (in.shape.size() == 3 && in.shape[0] == 1 && in.shape[1] == C)) {
		frames = in.shape.back();
		latent.assign(in.data.begin(), in.data.end());
		printf("latent:  %s shape [%s%d, %lld] (interpreted as [C, T])\n",
		       p.input.c_str(), in.shape.size() == 3 ? "1, " : "", C, (long long) frames);
	} else {
		std::string s;
		for (size_t i = 0; i < in.shape.size(); i++)
		{
			s += (i ? ", " : "") + std::to_string(in.shape[i]);
		}
		die("latent shape [%s] is not [T, %d], [%d, T] or [1, %d, T]", s.c_str(), C, C, C);
	}

	if (p.frames > 0)
	{
		if (p.frames > frames)
		{
			die("--frames %lld exceeds the %lld frames in the latent",
			    (long long) p.frames, (long long) frames);
		}
		// latent is [C, T] with time fastest; cropping T means a per-channel copy
		std::vector<float> cropped((size_t) p.frames * C);
		for (int c = 0; c < C; c++)
		{
			memcpy(&cropped[(size_t) c * p.frames], &latent[(size_t) c * frames], (size_t) p.frames * sizeof(float));
		}
		latent.swap(cropped);
		frames = p.frames;
		printf("frames:  limited to %lld\n", (long long) frames);
	}
	if (frames < 1)
	{
		die("empty latent");
	}

	// decode ----------------------------------------------------------------
	Runner runner { &model, backend, p.im2col_type, {} };
	const int64_t total = output_length(model.cfg, frames);
	std::vector<float> audio((size_t) total * model.cfg.out_channels, 0.0f);

	const int64_t t_dec0 = now_us();
	if (p.full)
	{
		int64_t us = 0;
		std::vector<float> tile;
		runner.decode(latent.data(), frames, tile, &us);
		audio.swap(tile);
		printf("decode:  untiled, %lld frames, %.3f s\n", (long long) frames, us / 1e6);
	} else {
		const int64_t core  = p.core_frames;
		int64_t       halo  = p.halo_frames;
		if (halo < model.cfg.halo_frames)
		{
			// The x3 decoder's receptive field is 60 frames each side: 16 would
			// bring the tile seams back (-27 to -51 dB in Ruach's measurements).
			printf("halo:    %lld -> %d (the decoder's required context)\n",
			       (long long) halo, model.cfg.halo_frames);
			halo = model.cfg.halo_frames;
		}
		const int64_t ratio = model.cfg.downsampling_ratio;
		const int64_t tiles = (frames + core - 1) / core;
		int64_t index = 0;
		std::vector<float> tile;
		std::vector<float> sub;
		for (int64_t start = 0; start < frames; start += core)
		{
			const int64_t end   = std::min(frames, start + core);
			const int64_t left  = std::max((int64_t) 0, start - halo);
			const int64_t right = std::min(frames, end + halo);
			const int64_t n     = right - left;

			sub.resize((size_t) n * C);
			for (int c = 0; c < C; c++)
			{
				memcpy(&sub[(size_t) c * n], &latent[(size_t) c * frames + left], (size_t) n * sizeof(float));
			}

			int64_t us = 0;
			runner.decode(sub.data(), n, tile, &us);

			const int64_t tile_len   = output_length(model.cfg, n);
			const int64_t out_start  = start * ratio;
			const int64_t out_end    = std::min(end * ratio, total);
			const int64_t crop_start = (start - left) * ratio;
			const int64_t len        = out_end - out_start;
			if (crop_start + len > tile_len)
			{
				die("tile did not cover its requested output core");
			}
			for (int c = 0; c < model.cfg.out_channels; c++)
			{
				memcpy(&audio[(size_t) c * total + out_start],
				       &tile[(size_t) c * tile_len + crop_start],
				       (size_t) len * sizeof(float));
			}
			index++;
			printf("tile %lld/%lld: frames [%lld, %lld) ctx %lld, %.3f s\n",
			       (long long) index, (long long) tiles,
			       (long long) start, (long long) end, (long long) n, us / 1e6);
		}
	}
	printf("total:   %.3f s for %lld samples/ch (%.2f s audio)\n",
	       (now_us() - t_dec0) / 1e6, (long long) total, (double) total / model.cfg.sample_rate);

	// output ----------------------------------------------------------------
	if (!p.npy_out.empty())
	{
		const std::string e = npy::save(p.npy_out.c_str(),
			{ (int64_t) model.cfg.out_channels, total }, audio.data());
		if (!e.empty())
		{
			die("%s", e.c_str());
		}
		printf("wrote:   %s [%d, %lld]\n", p.npy_out.c_str(), model.cfg.out_channels, (long long) total);
	}
	if (!p.output.empty())
	{
		// Encode to a sibling temp name and rename on success, so a mid-stream
		// encoder error cannot leave a truncated song that looks finished.
		// Character devices (-o /dev/null) are written in place: renaming over
		// one would replace the device node.
		const bool atomic = !std::filesystem::exists(p.output) ||
		                    std::filesystem::is_regular_file(p.output);
		const std::string path = atomic ? p.output + ".partial" : p.output;

		// .flac goes through libFLAC as 24-bit PCM (what soundfile wrote for the
		// reference pipeline), .opus through libopusenc at --opus-bitrate;
		// anything else stays float WAV.
		std::string e;
		if (ends_with(p.output, ".flac"))
		{
			e = flac::save_f32_24(path.c_str(), audio.data(),
				model.cfg.out_channels, total, model.cfg.sample_rate, p.tags);
		} else if (opus::wanted(p.output)) {
			e = opus::save_f32(path.c_str(), audio.data(),
				model.cfg.out_channels, total, model.cfg.sample_rate, p.opus_bitrate, p.tags);
		} else {
			e = wav::save_f32(path.c_str(), audio.data(),
				model.cfg.out_channels, total, model.cfg.sample_rate);
		}
		if (!e.empty())
		{
			if (atomic)
			{
				std::error_code rm;
				std::filesystem::remove(path, rm);
			}
			die("%s", e.c_str());
		}
		if (atomic)
		{
			std::error_code mv;
			std::filesystem::rename(path, p.output, mv);
			if (mv)
			{
				die("cannot rename %s to %s: %s", path.c_str(), p.output.c_str(),
				    mv.message().c_str());
			}
		}
		printf("wrote:   %s\n", p.output.c_str());
	}

	if (p.session == nullptr)
	{
		vae_close(session);
	}
	return 0;
}

VaeModelInfo vae_model_info(const std::string & path)
{
	VaeModelInfo info;
	gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
	gguf_context * gc = gguf_init_from_file(path.c_str(), gp);
	if (gc == nullptr)
	{
		return info;   // run_vae reports the unreadable file with the path
	}
	info.ruach       = is_ruach_gguf(gc);
	info.halo_frames = info.ruach
		? kv_i32(gc, "yue2-vae.halo_frames", 60)
		: kv_i32(gc, "yue2vae.decode_halo_frames", 16);
	gguf_free(gc);
	return info;
}
