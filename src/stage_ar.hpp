// Stage 2 — ABC plan + semantic codec tokens on libllama. SPEC_AR.md, src/STATUS_AR.md.
#pragma once

#include "common/lora.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// Speculative semantic decoding with an EAGLE-3 draft head (SPEC_DRAFT.md §5).
// The same flags on `yue2 ar`, `song` and `batch`; `file` empty = off.
struct DraftParams
{
	std::string file;
	int         k       = 2;
	double      lambda  = 1.0;     // 1 = exact, > 1 = lossy (§4.3)
	bool        q_raw   = false;   // --draft-q raw: q is a plain softmax, not the sampler's shape
	int         window  = 0;       // draft KV rows kept, 0 = the whole song
	bool        trace   = false;   // DIR/draft_trace.npy
	// Hidden, for §6.1 only: the head is loaded and the target's layer inputs are
	// extracted for the whole job, but nothing is drafted — prices the extraction.
	bool        extract_only = false;
};

struct ArParams
{
	std::string model;
	std::string ace_model;         // --ace: ACE Music's language model, for "writers"
	std::vector<lora::Spec> ace_lora;   // --ace-lora, merged into it
	std::string request_path;
	std::string artifacts;
	std::string dump_logits;
	std::string requests;          // --requests jobs.json: a batch instead of one request
	std::string device   = "vulkan";
	int         gpu      = 0;
	int         threads  = 0;
	int         parallel = 4;
	bool        greedy   = false;
	bool        has_seed = false;
	uint64_t    seed     = 0;
	std::string cot;
	int         max_abc      = 0;
	int         max_semantic = 0;
	bool        continue_on_error = false;
	bool        verify_sampler    = false;   // run the frozen stage-5 sampler beside the new one
	bool        stop_runaway      = false;   // --stop-runaway: see Runaway
	bool        prefix_only       = false;   // tokenize request + given abc, write prefix.npy, decode nothing
	bool        guidance_trace    = false;   // --guidance-trace: DIR/guidance_trace.npy, diagnostics only
	bool        cursor_trace      = true;    // --no-cursor-trace: no DIR/cursor_trace.npy, cursor_map.json
	int         live_cursor       = 0;       // --live-cursor: a CursorMode (lyric_cursor.hpp)
	DraftParams draft;
};

// One song in a batch: exactly the per-song options `yue2 song` takes, minus
// the ones that are per process (device, GGUFs, sampling limits). SPEC_BATCH §3.1.
struct ArJob
{
	std::string request_path;
	std::string base_dir;          // what a relative path inside the request resolves against
	std::string artifacts;
	std::string out;               // the FLAC `yue2 batch` writes; `yue2 ar` ignores it
	std::string noise_path;
	bool        has_seed = false;
	uint64_t    seed     = 0;
	// --guidance-trace, per job because it writes into the job's own artifacts
	// directory: a job that has none (a `yue2 song` without --artifacts) traces
	// nothing. Never a key of a `--jobs` file; the command line sets it.
	bool        trace    = false;
	// The same rule for cursor_trace.npy, which is on unless --no-cursor-trace.
	bool        cursor   = false;
};

// What the AR decode loop needs for a whole batch. Per-job overrides are in ArJob.
struct ArBatchParams
{
	std::string model;
	std::string ace_model;                  // ACE Music's language model, for "writers"
	std::vector<lora::Spec> ace_lora;       // merged into it
	std::string device   = "vulkan";
	int         gpu      = 0;
	int         threads  = 0;
	int         parallel = 4;
	bool        greedy   = false;
	std::string cot;
	int         max_abc      = 0;
	int         max_semantic = 0;
	bool        continue_on_error = false;
	bool        verify_sampler    = false;   // SPEC_SAMPLER.md §4
	bool        prefix_only       = false;
	bool        stop_runaway      = false;   // --stop-runaway: see Runaway
	int         live_cursor       = 0;       // --live-cursor: a CursorMode (lyric_cursor.hpp)
	DraftParams draft;
	// Called from the decode loop as each song finishes, with its index: its
	// result is filled in and its artifacts are on disk, the others still decode.
	// A song stopped as a runaway score comes here too, with ok == false.
	std::function<void(size_t)> on_job;
};

// protocol.SongResult timing, as plan.json / result.json record it.
struct GenStats
{
	int    output_tokens   = 0;   // content + end token, as torch counts them
	int    content_tokens  = 0;
	int    prefix_tokens   = 0;
	double seconds         = 0;
	double prefill_seconds = 0;
	double ttft_seconds    = 0;
	double output_tps      = 0;
	bool   truncated       = false;
	// SPEC_GUIDANCE §3: how many sequences this song decoded at once at the most
	// (1 unguided), how many semantic steps had more than one, and what
	// prefilling the extra ones cost. Song-level, carried on both phases.
	int    cfg_branches    = 1;
	int    guided_steps    = 0;
	double branch_prefill_seconds = 0;
	// SPEC_KEEP §4: the leading codes this song took from an earlier render
	// instead of sampling them, and what prefilling them cost.
	int    kept_frames     = 0;
	double keep_prefill_seconds = 0;
	// SPEC_SECTIONS §3: the cuts the score phase made, and what re-prefilling
	// the score under each entry's own tags cost.
	int    section_cuts    = 0;
	double section_prefill_seconds = 0;
	// SPEC_DRAFT §5: the semantic phase's speculative rounds, all zero without
	// --draft. tested_per_depth[j] = rounds whose accept walk reached depth
	// j + 1, accepted_per_depth[j] = of those, the ones that accepted there —
	// the ratio is the conditional acceptance the trainer reports per depth.
	int              draft_rounds   = 0;
	int              draft_proposed = 0;
	int              draft_accepted = 0;
	std::vector<int> tested_per_depth;
	std::vector<int> accepted_per_depth;
	double           draft_seconds  = 0;   // draft decodes + encoder + feed
	double           verify_seconds = 0;   // the K+1-row target decodes
};

// What the abc phase of a score-template job did with its holes. SPEC_TEMPLATE
// §5: it reaches result.json and the batch summary, for template jobs only.
struct TemplateStats
{
	int holes          = 0;
	int retries        = 0;   // attempts that were rolled back and drawn again
	int rest_filled    = 0;   // holes that exhausted their attempts
	int primer_tokens  = 0;   // fed as context, dropped from the emitted score
	int given_tokens   = 0;
	int sampled_tokens = 0;   // every draw, including the ones that were rolled back
	int offlength_bars = 0;   // written bars that do not hold M:/L: note units
	int continued_tokens = 0; // written freely after %%yue2-continue, up to ABC_END
	int chord_lines    = 0;   // of the holes, the ones a %%yue2-chords directive opened
};

// --stop-runaway: why a score was cut off as stuck. Such a song keeps its score
// and has no semantic tokens (SPEC_BATCH §3.5).
struct Runaway
{
	std::string trigger;        // "" = it was not, else "unsung_bars" or "tokens"
	int         tokens    = 0;  // of score, when it was stopped
	int         bars      = 0;  // the Vocal voice's, up to there
	int         unsung    = 0;  // of those, how many at the end hold no note

	std::string describe() const;
};

// What `yue2 song` needs from the AR stage without re-reading the artifacts.
struct ArResult
{
	std::vector<int32_t> prefix_sem;    // == prefix.npy
	std::vector<int32_t> codes;         // == semantic.npy
	GenStats             abc;
	GenStats             semantic;
	uint64_t             seed = 0;      // the seed this run actually used
	std::string          cot;
	double               cfg_scale = 1.0;
	std::string          negative_style;      // "" unless the request carried one (SPEC_NEGATIVE)
	bool                 negative_lyrics = false; // the negative branch sang the lyrics (§7)
	double               cfg_score = 1.0;     // the score phase's guidance (§8), 1 = unguided
	double               score_tempo = 0;     // the forced Q: (§10), 0 = the model's own
	std::string          score_key;           // the forced K: (§11), "" = the model's own
	double               score_temperature = 0; // the score phase's temperature (§12), 0 = the default
	std::string          card;          // ggml device description
	bool                 ok        = false;   // false until the job's artifacts are on disk
	std::string          error;               // why not, when ok == false
	Runaway              runaway;             // and whether that was --stop-runaway
	bool                 is_template = false; // the request carried an "abc_template"
	TemplateStats        tpl;
	int                  parallel  = 1;       // how this song was decoded — see SPEC_BATCH §6
	int                  slot      = 0;
	int                  batch_jobs = 1;
	std::string          draft_type;          // the head's weight type, "" without --draft
};

ArParams parse_ar_args(const char * argv0, int argc, char ** argv);

// The --draft* flags, shared by the three parsers: true when argv[i] was one of
// them (i is advanced past its value). check_draft_args settles the values once
// the whole command line is read.
bool parse_draft_arg(const std::string & a, int argc, char ** argv, int & i, DraftParams & d);
void check_draft_args(const DraftParams & d, int live_cursor);

// Reads a `--jobs` / `--requests` JSON array into `jobs`. `need_out` picks which
// per-job path is required: the FLAC for `yue2 batch`, the artifacts directory
// for `yue2 ar`. Returns "" or the error message; duplicate `out` or `artifacts`
// paths are an error here, before anything loads.
std::string load_jobs_file(const std::string & path, bool need_out, std::vector<ArJob> & jobs);

// `out` may be null; the artifacts are written either way.
int run_ar(const ArParams & p, ArResult * out);

// The AR stage for a whole batch: one llama context, up to p.parallel songs
// decoded in lockstep. `results` is resized to jobs.size(); a job that was
// rejected has ok == false. Returns 0 when every job succeeded.
int run_ar_batch(const ArBatchParams & p, const std::vector<ArJob> & jobs,
	std::vector<ArResult> & results);

// `yue2 trace`: the cursor files (README "Lyric and score cursors") for songs made without them.
struct TraceParams
{
	std::string              model;
	std::vector<std::string> artifacts;
	std::string              device  = "vulkan";
	int                      gpu     = 0;
	int                      threads = 0;
};

TraceParams parse_trace_args(const char * argv0, int argc, char ** argv);
// One JSON line per directory on stdout. Returns 0 when every one has got its files.
int run_trace(const TraceParams & p);

// Reads a request file for ACE's writer (SPEC_ACE.md §2): its "ace" block over
// style, lyrics, seed, score_key and score_tempo. "" or the error; options the
// request has and ACE does not use are named on stderr.
struct AceJob;
std::string load_ace_job(const std::string & path, AceJob & job);
