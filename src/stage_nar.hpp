// Stage 3 — NAR flow matching (semantic tokens -> [T, 64] latent).
// SPEC_NAR.md, src/STATUS_NAR.md, src/STATUS_NAR_PERF.md.
#pragma once

#include "common/lora.hpp"

#include <cstdint>
#include <string>
#include <vector>

// Holds the loaded weights between songs; made by the first run_nar that is given one.
struct NarSession;

// automatic: per song, from the memory that is free when its NAR starts, the first of
// everything loaded / one set of weights at a time / that and pieces which fits.
enum class LowMemory { off, on, automatic };

// What run_nar did, for the caller's records.
struct NarPlan
{
	bool    low_memory   = false;
	int64_t piece_frames = 0;     // 0 = the song was not cut
};

// What `song`, `batch` and `render` cut a song into with --low-memory: 90 s.
static const int64_t LOW_MEMORY_PIECE = 2250;

struct NarParams
{
	std::string ar_model;
	std::string model;
	std::string artifacts;
	std::string prefix_path;
	std::string codec_path;
	std::string noise_path;
	std::string output;
	std::string dump_dir;
	std::string device        = "vulkan";   // the CPU is never a default or a fallback: --cpu asks for it
	int      gpu              = 0;
	int      threads          = 0;
	int      steps            = 16;         // the reference's ode_steps is 32: --steps 32
	int64_t  context          = 24576;
	int64_t  query_chunk      = 1024;
	int64_t  prefill_block    = 512;
	int64_t  frames           = 0;     // 0 = all
	// Render the song in overlapping pieces of at most this many frames (0 = whole).
	// Each piece starts with `overlap_frames` the piece before already made, held
	// fixed, and runs `tail_frames` past what is kept of it. 25 frames = 1 s.
	int64_t  piece_frames     = 0;
	int64_t  overlap_frames   = 250;
	int64_t  tail_frames      = 50;
	// Only the weights in use are on the device: the AR's for a piece's prefill,
	// then the NAR's for its ODE.
	LowMemory low_memory      = LowMemory::off;
	// automatic only: the piece to cut to when the whole song does not fit (0 = never
	// cut), and what else must fit beside weights that stay loaded in `session`.
	int64_t  auto_piece       = LOW_MEMORY_PIECE;
	int64_t  beside_weights   = 0;
	NarPlan * plan            = nullptr;   // out
	bool     vk_f16_matmul    = false;
	bool     widen_f16        = false;
	bool     dump_kv_all      = false;
	bool     flash_attn       = false;
	bool     kv_f16           = false;
	bool     have_seed        = false;
	uint64_t seed             = 0;

	// --nar-lora FILE[:S], stacked in command-line order and folded into the NAR
	// weights while they are read (SPEC_LORA.md).
	std::vector<lora::Spec> nar_lora;

	// `yue2 song` hands the tokens and the noise over in memory rather than
	// through prefix.npy / semantic.npy / nar_noise.npy (SPEC_SINGLE.md §2.3).
	// The files are still written, by the caller; these just skip the reload.
	const std::vector<int32_t> * prefix_in = nullptr;
	const std::vector<int32_t> * codec_in  = nullptr;
	const std::vector<float>   * noise_in  = nullptr;

	// Not null: run_nar loads into *session if it is empty, uses what is there
	// otherwise, and leaves it loaded for nar_close(). The caller keeps the models,
	// the device, the precision and the adapters the same from run to run.
	NarSession ** session = nullptr;
};

NarParams parse_nar_args(const char * argv0, int argc, char ** argv);
LowMemory parse_low_memory(const std::string & arg);   // --low-memory[=auto|on|off]
int64_t   parse_seconds(const char * flag, const char * value);   // -> frames
int       run_nar(const NarParams & p);
void      nar_close(NarSession * s);
