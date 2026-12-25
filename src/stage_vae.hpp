// Stage 1 — Oobleck VAE decoder (latent -> 48 kHz stereo). SPEC.md, src/STATUS.md.
#pragma once

#include "ggml.h"

#include "common/opus.hpp"
#include "common/tags.hpp"

#include <cstdint>
#include <string>

// Holds the loaded weights between songs, as NarSession does for the NAR.
struct VaeSession;

struct VaeParams
{
	std::string model;
	std::string input;
	std::string output;
	std::string npy_out;
	std::string device    = "vulkan";   // the CPU is never a default or a fallback: --cpu asks for it
	int       gpu         = 0;
	int       threads     = 0;
	int       core_frames = 256;
	int       halo_frames = 16;
	ggml_type im2col_type = GGML_TYPE_F32;
	int64_t   frames      = 0;     // 0 = all
	bool      full        = false;
	bool      vk_f16_matmul = false;
	int       opus_bitrate  = opus::BITRATE_DEFAULT;   // --opus-bitrate, kbit/s, for an .opus output
	VaeSession ** session = nullptr;   // see NarParams::session
	vorbis::Tags tags;   // Vorbis comments for a .flac or .opus output; `yue2 song` fills them
};

VaeParams parse_vae_args(const char * argv0, int argc, char ** argv);
int       run_vae(const VaeParams & p);
void      vae_close(VaeSession * s);

// What a VAE GGUF is, from its metadata alone: the Ruach Studio YuE2-VAE-RS x3
// layout ("yue2-vae.*" keys) is float32 only and outputs 1920*T samples (no -64).
struct VaeModelInfo
{
	bool ruach       = false;
	int  halo_frames = 16;
};
VaeModelInfo vae_model_info(const std::string & path);
