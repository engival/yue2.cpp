// ACE Music V1 Flash's language model as a writer of scores beside YuE2's
// (SPEC_ACE.md). The model is acemusic.cpp's, vendored in src/ace/ and seen by
// src/ace_writer.cpp alone: nothing of it, nor of ggml, shows here.
//
// Built with -DYUE2_ACE=OFF, YUE2_HAVE_ACE is undefined and the functions are
// inline stubs: ace_check refuses every job before one of them could run.
//
// The model's recurrent state cannot be rewound, so a writer only ever appends.
// Going back is ace_restore, to the one state ace_save copied. What was written
// and not read by the model yet waits in a queue that the next ace_write feeds.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

// The score's sampling recipe; its repetition penalty is the release's.
struct AceSampling
{
	double temperature = 0.7;
	int    top_k       = 30;
	double top_p       = 0.9;
};

// What a request asks of ACE, its "ace" block with the defaults filled in.
struct AceJob
{
	std::string caption;
	std::string lyrics;
	std::string plan;                     // a ready plan (YAML fields), "" = ACE writes it. It must agree
	                                      // with language, key and tempo where they are set
	bool        rewrite_caption = true;   // false: the plan carries the caption as written
	std::string language;                 // of the vocals, a code like "en"; "" = the plan's choice
	std::string key;                      // as a K: line has it ("Gm"), "" = the plan's choice
	double      tempo = 0;                // quarter notes per minute, 0 = the plan's choice
	uint64_t    seed  = 0;
	AceSampling score;
};

enum AceStop
{
	ACE_CLOSED,   // ACE ended the score
	ACE_BUDGET,   // no token left for it
	ACE_PAUSED,   // `pause` asked; the next ace_write goes on from here
};

struct AceStats
{
	int    plan_tokens   = 0;   // of the plan kept, given and forced ones included
	double plan_seconds  = 0;   // every attempt, prefill included
	int    score_prefix  = 0;   // tokens prefilled before the score
	int    score_tokens  = 0;
	double score_seconds = 0;   // prefill included
};

// What ace_finish leaves.
struct AceScore
{
	std::string score;      // without its closing tag; complete bars only when the budget ended it
	std::string plan;       // the plan ACE read (YAML fields): as AceJob::plan it gives the same score again
	std::string followed;   // the plan with the tempo, key and metre the score states instead,
	                        // where the job gave none; a given plan stays as it is
	std::string changes;    // what differs in it, "bpm 130 -> 128", "" = nothing
	std::string departs;    // where the score is not in the key or tempo the job asked, "" = nowhere
};

struct AceWriter;

#ifdef YUE2_HAVE_ACE

constexpr bool ace_built = true;

// What is wrong with a job, without a model: "" or the error.
std::string ace_check(const AceJob & job);

// Loads the model. nullptr with `err` set when the file is not one, or when the
// device is not to be had.
AceWriter * ace_open(const std::string & model, const std::string & device, int gpu, std::string & err);
void ace_close(AceWriter * w);

// Everything below returns "" or the error, and an error for a call that has no
// place at that point. After a failed ace_plan or ace_write only ace_plan goes on.

// The plan stage, then the state at the start of the score. A second call starts
// another song and drops the saved state. A given plan is read as it is.
std::string ace_plan(AceWriter & w, const AceJob & job);

// Writes the score on until it ends or `pause` returns true. `pause` sees the
// whole score so far after every token. No token goes on past a line end, but one
// can hold several: after a section line, blank lines may follow in the same token.
// The first call prefills.
std::string ace_write(AceWriter & w, const std::function<bool(const std::string & score)> & pause, AceStop & why);

// Whole lines of another writer, as if ACE had written them: before the first
// ace_write, or after a pause at a line end.
std::string ace_append(AceWriter & w, const std::string & text);

// Copies the state of a score that has not ended (one state is kept, the last),
// and goes back to it, also from the end, as often as wanted. The first
// ace_save of a song allocates a second cache.
std::string ace_save(AceWriter & w);
std::string ace_restore(AceWriter & w);

// After ACE_CLOSED or ACE_BUDGET.
std::string ace_finish(AceWriter & w, AceScore & out);

AceStats ace_stats(const AceWriter & w);

#else

constexpr bool ace_built = false;

inline std::string ace_check(const AceJob &) { return "built without ACE Music support (-DYUE2_ACE=ON)"; }
inline AceWriter * ace_open(const std::string &, const std::string &, int, std::string & err)
{
	err = ace_check(AceJob());
	return nullptr;
}
inline void ace_close(AceWriter *) {}
inline std::string ace_plan(AceWriter &, const AceJob & job) { return ace_check(job); }
inline std::string ace_write(AceWriter &, const std::function<bool(const std::string &)> &, AceStop &)
{
	return ace_check(AceJob());
}
inline std::string ace_append(AceWriter &, const std::string &) { return ace_check(AceJob()); }
inline std::string ace_save(AceWriter &) { return ace_check(AceJob()); }
inline std::string ace_restore(AceWriter &) { return ace_check(AceJob()); }
inline std::string ace_finish(AceWriter &, AceScore &) { return ace_check(AceJob()); }
inline AceStats ace_stats(const AceWriter &) { return AceStats(); }

#endif
