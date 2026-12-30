// See ace_writer.hpp. The plan stage and the close of the score follow
// lm_run_stages (src/ace/stages.h) for one song, the write loop lm_decode
// (src/ace/generate.h) for one sequence that can pause and go back, and the music stage
// likewise: the same evaluations in the same order, so the tokens are the upstream tool's.

#include "ace_writer.hpp"

#include "common/device.hpp"
#include "common/gguf_kv.hpp"
#include "common/lora.hpp"
#include "common/util.hpp"

// Everything the vendored headers include, first, so that inside the namespace
// below their own #includes are no-ops.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "yyjson.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef _MSC_VER
#pragma warning(disable : 4505)   // vendored static functions nobody calls; reported at the end of the file
#endif

namespace
{

// Upstream reports to stderr. Its progress, "[LM] Graph: ...", is dropped while
// `quiet_progress` is set, what went wrong is not.
bool quiet_progress = false;

template <typename... Args>
void upstream_log(FILE * to, const char * format, Args... args)
{
	if (quiet_progress && strncmp(format, "[LM] ", 5) == 0 && strstr(format, "FATAL") == nullptr &&
	    strstr(format, "exceeds") == nullptr)
	{
		return;
	}
	fprintf(to, format, args...);
}
void upstream_log(FILE * to, const char * text)
{
	fputs(text, to);
}

#define fprintf upstream_log
#include "stages.h"
#undef fprintf

// What a loaded model takes besides its tensors: its caches and compute buffers. Writing a
// score alone 330 MB, up to 420 behind the longest prompt. Taking turns it also reads what
// YuE2 wrote in one piece: 450 MB behind a score of 1900 tokens, and more behind a longer one. With codes
// the cache of the longest song alone is 450.
const uint64_t ACE_WORK_ALONE = 448ull << 20;
const uint64_t ACE_WORK_TURNS = 1024ull << 20;

// The most codes of another writer's that ACE reads at once.
const int PLAY_PIECE = 1024;

int code_points(const std::string & s)
{
	int n = 0;
	for (char c : s)
	{
		n += ((unsigned char) c & 0xC0) != 0x80;
	}
	return n;
}

// The score stage. A failed evaluation leaves the cache in no known state: ACE_IDLE.
enum WriterState
{
	ACE_IDLE,      // no plan yet
	ACE_WRITING,   // ace_write goes on
	ACE_ENDED,
	ACE_PLAYING,   // the music stage: ace_play goes on
};

// The plan values a job sets, spelled as the plan spells them.
LMPlan given_values(const AceJob & job)
{
	LMPlan given;
	if (!job.opening.empty())
	{
		lm_score_metas(job.opening, &given.bpm, &given.keyscale, &given.timesignature);
	} else if (!job.key.empty()) {
		// "Gm" is "G minor"
		lm_score_metas("K:" + job.key + "\n", &given.bpm, &given.keyscale, &given.timesignature);
	}
	if (job.opening.empty() && job.tempo > 0)
	{
		given.bpm = text_float((float) job.tempo);
	}
	given.language = job.language.empty() ? "" : lm_plan_text("language", job.language);
	return given;
}

// Two tempos as text. A score's is known to one decimal (lm_score_metas).
bool same_tempo(const std::string & a, const std::string & b)
{
	double x, y;
	return lm_number(a, &x) && lm_number(b, &y) && std::fabs(x - y) < 0.051;
}

// "" or where a given plan says something else than the job.
std::string plan_conflict(const char * field, const std::string & has, const char * option, const std::string & wants)
{
	return "ACE's \"plan\" has " + (has.empty() ? std::string("no ") + field : std::string(field) + " \"" + has + "\"") +
	       " and " + option + " asks for \"" + wants + "\": make them agree or drop one";
}

} // namespace

struct AceWriter
{
	LM           lm = {};
	BPETokenizer tok;
	LMTokens     tokens = {};
	std::string  device;       // backend_init keeps a pointer to it while the model loads
	LMCache      cache = {};   // of the score stage; the plan stage has its own

	LMJob        job;
	LMPlan       given;        // the plan values the job sets
	LMSong       song;
	int          limit = 0;    // most tokens of the score
	WriterState  state = ACE_IDLE;

	// The score so far. A token's place in `ids` is also its place in the seed's stream.
	struct Written
	{
		std::vector<int> queue;   // not read by the model yet
		bool             drawn = false;   // the queue is the token drawn last, and nothing else
		std::vector<int> ids;
		std::string      text;
	};
	Written      now;
	bool         has_saved = false;
	Written      saved;
	LMCache      saved_cache = {};

	// The music stage: every writer's codes as tokens, and those the model has not read.
	std::vector<int> codes;
	std::vector<int> unread;

	std::vector<float>       logits;
	std::vector<LMCandidate> candidates;
	AceStats                 stats;
};

// lm_eval knows its graph's cache by its address alone, and a cache that replaces
// another has the same one: every time a cache is made, the graph has to go.
static void forget_graph(AceWriter & w)
{
	static_graph_release(&w.lm.graph.graph, w.lm.sched);
	w.lm.graph.built = false;
}

// Between two caches of one set. Not through LMCache::views, as lm_cache_copy does:
// with a single set those hold the first key/value head only (ggml_n_dims drops
// the trailing 1 they are cut along).
static void copy_cache(const LMCache & from, LMCache & to)
{
	for (size_t i = 0; i < from.slots.size(); i++)
	{
		const Qwen35Slot & a = from.slots[i];
		const Qwen35Slot & b = to.slots[i];
		if (a.k != nullptr)
		{
			ggml_backend_tensor_copy(a.k, b.k);
			ggml_backend_tensor_copy(a.v, b.v);
		} else {
			ggml_backend_tensor_copy(a.conv, b.conv);
			ggml_backend_tensor_copy(a.delta, b.delta);
		}
	}
	to.pos = from.pos;
}

std::string ace_check(const AceJob & job)
{
	std::string user;
	if (!lm_user_prompt(text_strip(job.caption), text_strip(job.lyrics), &user))
	{
		return "ACE needs a caption (\"style\", or \"caption\" in \"ace\")";
	}
	// lm_user_prompt cuts what is too long: a full block counts as cut.
	if (code_points(user) >= LM_USER_PROMPT_MAX)
	{
		return "ACE's caption and lyrics are too long: together they may hold " +
		       std::to_string(LM_USER_PROMPT_MAX - 1 - (int) strlen("# Caption\n\n\n# Lyric\n\n")) + " characters";
	}
	if (!job.rewrite_caption &&
	    (code_points(job.caption) > LM_PLAN_CAPTION_MAX || job.caption.find(LM_THINK_START) != std::string::npos ||
	     job.caption.find(LM_THINK_END) != std::string::npos || job.caption.find("<|") != std::string::npos))
	{
		return "with \"rewrite_caption\": false ACE's caption must fit " + std::to_string(LM_PLAN_CAPTION_MAX) +
		       " characters and hold no <think>, </think> or <|";
	}
	if (job.plan.empty())
	{
		return "";
	}
	LMPlan fields;
	double seconds;
	if (!lm_plan_parse(lm_plan_wrap(job.plan), &fields) || !lm_plan_duration(fields, &seconds))
	{
		return "ACE's \"plan\" must be YAML fields, one per line, with a \"duration\" in seconds";
	}
	if (fields.language != job.language && !job.language.empty())
	{
		return plan_conflict("language", fields.language, "\"language\"", job.language);
	}
	if (!job.opening.empty())
	{
		return "";
	}
	const LMPlan given = given_values(job);
	if (!given.keyscale.empty() && fields.keyscale != given.keyscale)
	{
		return plan_conflict("keyscale", fields.keyscale, "\"score_key\"", given.keyscale);
	}
	double bpm;
	if (!given.bpm.empty() && !(lm_number(fields.bpm, &bpm) && (float) bpm == (float) job.tempo))
	{
		return plan_conflict("bpm", fields.bpm, "\"score_tempo\"", given.bpm);
	}
	return "";
}

std::string ace_plan_departs(const AceJob & job)
{
	LMPlan fields;
	if (job.plan.empty() || job.opening.empty() || !lm_plan_parse(lm_plan_wrap(job.plan), &fields))
	{
		return "";
	}
	const LMPlan stated = given_values(job);
	std::string  out;
	for (const LMPlanField & field : LM_PLAN_FIELDS)
	{
		const std::string & plan  = fields.*field.value;
		const std::string & score = stated.*field.value;
		if (score.empty() || plan == score || field.value == &LMPlan::language ||
		    (field.value == &LMPlan::bpm && same_tempo(plan, score)))
		{
			continue;
		}
		out += (out.empty() ? "" : ", ") + std::string(field.key) + " \"" + plan + "\" and the score \"" + score + "\"";
	}
	return out;
}

std::string ace_model_error(const std::string & model)
{
	if (!std::filesystem::exists(model))
	{
		return model + " is missing: run `hf download Serveurperso/ACE-Music-V1-Flash-GGUF " + ACE_MODEL_FILE +
		       "` and name the file, or link it there";
	}
	gguf_init_params params = { true, nullptr };
	gguf_context *   header = gguf_init_from_file(model.c_str(), params);
	if (header == nullptr)
	{
		return "cannot read " + model;
	}
	const std::string arch = kv_str(header, "general.architecture");
	gguf_free(header);
	return arch == "acemusic-lm" ? "" :
		model + " is not ACE Music's language model (architecture \"" + arch + "\", wanted \"acemusic-lm\")";
}

void ace_check_adapters(const std::string & model, const std::vector<lora::Spec> & adapters)
{
	if (adapters.empty())
	{
		return;
	}
	lora::Merge merge(lora::ACE_LAYOUT);
	merge.load(adapters);

	ggml_context *   shapes = nullptr;
	gguf_init_params params = { true, &shapes };
	gguf_context *   header = gguf_init_from_file(model.c_str(), params);
	if (header == nullptr)
	{
		die("cannot read %s", model.c_str());
	}
	std::map<std::string, ggml_tensor *> tensors;
	for (ggml_tensor * t = ggml_get_first_tensor(shapes); t != nullptr; t = ggml_get_next_tensor(shapes, t))
	{
		tensors[t->name] = t;
	}
	merge.bind(tensors);
	gguf_free(header);
	ggml_free(shapes);
}

static ggml_backend_dev_t writer_device(const std::string & device, int gpu)
{
	return device == "cpu" ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) : vulkan_device(gpu);
}

std::string ace_memory_error(const std::string & model, const std::string & device, int gpu, bool turns, uint64_t other)
{
	std::error_code ec;
	const uint64_t  size = std::filesystem::file_size(model, ec);
	if (ec)
	{
		return "cannot read " + model;
	}
	const ggml_backend_dev_t dev   = writer_device(device, gpu);
	size_t                   free  = 0;
	size_t                   total = 0;
	ggml_backend_dev_memory(dev, &free, &total);
	const uint64_t need = size + (turns ? ACE_WORK_TURNS : ACE_WORK_ALONE);
	if (total == 0 || need + other <= free)      // 0: the backend cannot say
	{
		return "";
	}
	const double GIB = 1 << 30;
	char         text[200];
	snprintf(text, sizeof(text), "ACE's model needs %.2f GiB of memory beside the %.2f GiB for YuE2's, and %s has %.2f GiB free",
	         need / GIB, other / GIB, ggml_backend_dev_name(dev), free / GIB);
	const std::string both = text;
	snprintf(text, sizeof(text), "ACE's model needs %.2f GiB of memory, and %s has %.2f GiB free",
	         need / GIB, ggml_backend_dev_name(dev), free / GIB);
	return other > 0 ? both : text;
}

// The adapters into the loaded weights, tensor by tensor: back from the device, widened,
// merged, narrowed to the type they had. No other tensor is touched.
static void merge_adapters(LM & lm, lora::Merge & merge)
{
	std::map<std::string, ggml_tensor *> tensors;
	for (ggml_tensor * t = ggml_get_first_tensor(lm.wctx.ctx); t != nullptr; t = ggml_get_next_tensor(lm.wctx.ctx, t))
	{
		tensors[t->name] = t;
	}
	merge.bind(tensors);

	std::vector<uint8_t> bytes;
	std::vector<float>   wide;
	for (const auto & kv : tensors)
	{
		if (!merge.targets(kv.first))
		{
			continue;
		}
		ggml_tensor * t = kv.second;
		const int64_t n = ggml_nelements(t);
		bytes.resize(ggml_nbytes(t));
		wide.resize((size_t) n);
		ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
		if (t->type == GGML_TYPE_BF16)
		{
			ggml_bf16_to_fp32_row((const ggml_bf16_t *) bytes.data(), wide.data(), n);
		} else if (t->type == GGML_TYPE_F16) {
			ggml_fp16_to_fp32_row((const ggml_fp16_t *) bytes.data(), wide.data(), n);
		} else {
			memcpy(wide.data(), bytes.data(), bytes.size());
		}
		merge.apply(kv.first, wide.data(), t->ne[0], t->ne[1]);
		if (t->type == GGML_TYPE_BF16)
		{
			ggml_fp32_to_bf16_row(wide.data(), (ggml_bf16_t *) bytes.data(), n);
		} else if (t->type == GGML_TYPE_F16) {
			ggml_fp32_to_fp16_row(wide.data(), (ggml_fp16_t *) bytes.data(), n);
		} else {
			memcpy(bytes.data(), wide.data(), bytes.size());
		}
		ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
	}
	merge.report();
}

AceWriter * ace_open(const std::string & model, const std::vector<lora::Spec> & adapters, const std::string & device, int gpu,
                     bool turns, std::string & err)
{
	// The vendored loader exits on a file of another kind, and when memory runs out.
	err = ace_model_error(model);
	err = err.empty() ? ace_memory_error(model, device, gpu, turns, 0) : err;
	if (!err.empty())
	{
		return nullptr;
	}

	ace_check_adapters(model, adapters);
	lora::Merge merge(lora::ACE_LAYOUT);
	merge.load(adapters);

	quiet_progress = turns;
	std::unique_ptr<AceWriter> w(new AceWriter());
	w->device        = ggml_backend_dev_name(writer_device(device, gpu));
	g_backend_device = w->device.c_str();

	// backend_load installs a log callback of its own: put the caller's back.
	ggml_log_callback log;
	void *            log_data;
	ggml_log_get(&log, &log_data);
	const bool ok = load_bpe_from_gguf(&w->tok, model.c_str()) && lm_tokens_load(&w->tok, &w->tokens) &&
	                lm_load(&w->lm, model.c_str());
	ggml_log_set(log, log_data);
	g_backend_device = nullptr;
	if (!ok)
	{
		err = "cannot load " + model;
		return nullptr;
	}
	// The vendored code shares one backend among all its models, whatever device a later one asks for.
	const std::string got = ggml_backend_dev_name(ggml_backend_get_device(w->lm.backend));
	if (got != w->device)
	{
		err = "ACE's model was to run on " + w->device + " and got " + got;
		ace_close(w.release());
		return nullptr;
	}
	if (!merge.empty())
	{
		merge_adapters(w->lm, merge);
	}
	return w.release();
}

void ace_close(AceWriter * w)
{
	if (w == nullptr)
	{
		return;
	}
	lm_cache_free(&w->cache);
	lm_cache_free(&w->saved_cache);
	lm_free(&w->lm);
	delete w;
}

std::string ace_plan(AceWriter & w, const AceJob & job)
{
	const double t0 = now_seconds();
	w.state     = ACE_IDLE;
	w.has_saved = false;
	w.stats     = AceStats();
	w.song      = LMSong();
	w.given     = given_values(job);
	lm_cache_free(&w.saved_cache);
	const std::string err = ace_check(job);
	if (!err.empty())
	{
		return err;
	}

	LMJob & j      = w.job;
	j              = LMJob();
	j.caption      = text_strip(job.caption);
	j.lyrics       = text_strip(job.lyrics);
	j.lock_caption = !job.rewrite_caption;
	j.abc          = true;
	j.plan         = job.plan.empty() ? "" : lm_plan_wrap(job.plan);
	j.max_duration = LM_DURATION_MAX;
	j.seed         = (int64_t) job.seed;
	for (int i = 0; i < 3; i++)
	{
		j.sampling[i] = LM_SAMPLING_DEFAULTS[i];
	}
	j.sampling[LM_STAGE_ABC].temperature = (float) job.score.temperature;
	j.sampling[LM_STAGE_ABC].top_k       = job.score.top_k;
	j.sampling[LM_STAGE_ABC].top_p       = (float) job.score.top_p;

	std::string user;
	lm_user_prompt(j.caption, j.lyrics, &user);
	std::string forced;
	if (!j.plan.empty())
	{
		// Through the tokenizer, as upstream has it, but never back to the model: ace_check
		// has seen that it agrees with the job, so no value is forced.
		const std::vector<int> ids = bpe_encode_special(&w.tok, j.plan);
		w.stats.plan_tokens = (int) ids.size();
		if (!lm_close_plan(j, LMPlan(), bpe_decode(&w.tok, ids), false, &w.song, &forced))
		{
			return "ACE's \"plan\" cannot be read";
		}
	} else {
		// The tempo opens the plan, so a given one stands before ACE starts. A plan
		// that departs from a later given value is cut there and written on.
		const std::vector<int> opening = w.given.bpm.empty() ? std::vector<int>() :
			bpe_encode_special(&w.tok, std::string(LM_THINK_START) + "\nbpm: " + w.given.bpm + "\n");
		const std::vector<int> prefix  = lm_chat_ids(&w.tok, w.tokens, user, true, "");
		std::vector<int>       ids     = opening;
		for (int attempt = 0;;)
		{
			std::vector<LMSequence> seqs = { { prefix, ids, std::min(LM_PLAN_LIMIT, LM_CONTEXT - (int) prefix.size()),
				j.seed + attempt * LM_PLAN_SEED_STRIDE, 0, false } };
			forget_graph(w);
			if (!lm_generate(&w.lm, &w.tok, w.tokens, LM_STAGE_PLAN, j.sampling[LM_STAGE_PLAN], &seqs))
			{
				return "ACE's plan stage failed";
			}
			w.stats.plan_tokens = (int) seqs[0].ids.size();
			if (!lm_close_plan(j, w.given, bpe_decode(&w.tok, seqs[0].ids), true, &w.song, &forced))
			{
				if (++attempt >= LM_PLAN_ATTEMPTS)
				{
					return "ACE wrote no plan that can be read";
				}
				fprintf(stderr, "ace: unreadable plan, attempt %d\n", attempt + 1);
				ids = opening;
			} else if (!forced.empty()) {
				ids = bpe_encode_special(&w.tok, forced);
			} else {
				break;
			}
		}
	}
	if (!w.song.error.empty())
	{
		return w.song.error;
	}

	w.now       = AceWriter::Written();
	w.now.queue = lm_chat_ids(&w.tok, w.tokens, user, true, w.song.plan + LM_ABC_START);
	w.limit     = std::min(LM_ABC_LIMIT, LM_CONTEXT - (int) w.now.queue.size());
	w.limit     = job.limit > 0 ? std::min(w.limit, job.limit) : w.limit;
	w.stats.score_prefix = (int) w.now.queue.size();
	if (w.limit < 1)
	{
		return "ACE's plan leaves no room for a score";
	}
	forget_graph(w);
	lm_cache_free(&w.cache);
	if (!lm_cache_alloc(&w.lm, &w.cache, 1, w.stats.score_prefix + w.limit))
	{
		return "no memory for ACE's cache";
	}
	w.state = ACE_WRITING;
	w.stats.plan_seconds = now_seconds() - t0;
	return "";
}

std::string ace_write(AceWriter & w, const std::function<bool(const std::string & score)> & pause, AceStop & why)
{
	if (w.state != ACE_WRITING)
	{
		return w.state == ACE_ENDED ? "ACE's score has ended" : "ACE has no plan to write a score for";
	}
	const double t0 = now_seconds();
	int          row0, rows;
	lm_stage_rows(w.tokens, LM_STAGE_ABC, &row0, &rows);
	w.logits.resize((size_t) rows);
	AceWriter::Written & now = w.now;
	for (bool writing = true; writing;)
	{
		if (!lm_eval(&w.lm, &w.cache, now.queue.data(), (int) now.queue.size(), 1, 0, row0, rows, w.logits.data()))
		{
			w.state = ACE_IDLE;
			return "ACE's score stage failed";
		}
		lm_distribution(w.logits.data(), w.tokens, LM_STAGE_ABC, w.job.sampling[LM_STAGE_ABC], now.ids, w.candidates);
		const int token = lm_draw(w.candidates, w.job.seed, (int64_t) now.ids.size());
		now.ids.push_back(token);
		now.text += bpe_decode(&w.tok, { token });
		now.queue.assign(1, token);
		now.drawn = true;

		writing = false;
		if (lm_stage_stops(w.tokens, LM_STAGE_ABC, token, now.text))
		{
			why     = ACE_CLOSED;
			w.state = ACE_ENDED;
		} else if ((int) now.ids.size() >= w.limit) {
			why     = ACE_BUDGET;
			w.state = ACE_ENDED;
		} else if (pause && pause(now.text)) {
			why = ACE_PAUSED;
		} else {
			writing = true;
		}
	}
	w.stats.score_seconds += now_seconds() - t0;
	return "";
}

int ace_room(const AceWriter & w, const std::string & text)
{
	return w.state != ACE_WRITING ? 0 : w.limit - (int) (w.now.ids.size() + bpe_encode(&w.tok, text).size());
}

std::string ace_append(AceWriter & w, const std::string & text)
{
	if (w.state != ACE_WRITING)
	{
		return "ACE is not writing a score that text could be added to";
	}
	if (text.empty())
	{
		return "";
	}
	if (text.back() != '\n' || (!w.now.text.empty() && w.now.text.back() != '\n'))
	{
		return "text is added to ACE's score in whole lines, at a line end";
	}
	if (text.find(LM_ABC_END) != std::string::npos)
	{
		return std::string("text for ACE's score holds ") + LM_ABC_END;
	}
	// Never as added tokens: the repetition penalty indexes the ordinary vocabulary by these ids.
	const std::vector<int> ids = bpe_encode(&w.tok, text);
	if (w.now.ids.size() + ids.size() >= (size_t) w.limit)
	{
		return "the text leaves ACE no room to go on";
	}
	w.now.drawn = false;
	w.now.queue.insert(w.now.queue.end(), ids.begin(), ids.end());
	w.now.ids.insert(w.now.ids.end(), ids.begin(), ids.end());
	w.now.text += text;
	return "";
}

std::string ace_retake(AceWriter & w, const std::string & text)
{
	AceWriter::Written & now = w.now;
	if (w.state != ACE_WRITING || !now.drawn)
	{
		return "ACE has no token that could be taken back";
	}
	const std::vector<int> ids = bpe_encode(&w.tok, text);
	if (ids.empty() || text.find(LM_ABC_END) != std::string::npos || now.ids.size() + ids.size() > (size_t) w.limit)
	{
		return "no text that could stand in ACE's score, or no room for it";
	}
	now.text.resize(now.text.size() - bpe_decode(&w.tok, now.queue).size());
	now.ids.pop_back();
	now.ids.insert(now.ids.end(), ids.begin(), ids.end());
	now.text += text;
	now.queue = ids;
	now.drawn = false;
	return "";
}

std::string ace_save(AceWriter & w)
{
	if (w.state != ACE_WRITING)
	{
		return "ACE is not writing a score that could be saved";
	}
	if (w.saved_cache.buf == nullptr && !lm_cache_alloc(&w.lm, &w.saved_cache, 1, w.cache.max_seq))
	{
		lm_cache_free(&w.saved_cache);
		return "no memory for a copy of ACE's cache";
	}
	copy_cache(w.cache, w.saved_cache);
	w.saved     = w.now;
	w.has_saved = true;
	return "";
}

std::string ace_restore(AceWriter & w)
{
	if (w.state == ACE_IDLE || !w.has_saved)
	{
		return "ACE has no saved state";
	}
	copy_cache(w.saved_cache, w.cache);
	w.now   = w.saved;
	w.state = ACE_WRITING;
	return "";
}

// The plan as the music stage reads it: one ACE wrote takes on what the score states.
static bool follow_score(const AceWriter & w, const std::string & score, std::string & plan)
{
	plan = w.song.plan;
	return !w.job.plan.empty() || lm_plan_follow_score(w.song.plan, score, w.given, &plan);
}

std::string ace_finish(AceWriter & w, AceScore & out)
{
	if (w.state != ACE_ENDED)
	{
		return "ACE's score has not ended";
	}
	out = AceScore();
	const std::string & text = w.now.text;
	const size_t        end  = text.find(LM_ABC_END);
	out.score = end != std::string::npos ? text.substr(0, end) : lm_score_complete_prefix(text);
	if (end == std::string::npos)
	{
		if (out.score.empty())
		{
			return "ACE's score has no complete bar";
		}
		out.score += "\n";
	}
	out.plan = lm_plan_body(w.song.plan);
	std::string followed;
	LMPlan      fields;
	if (!follow_score(w, out.score, followed) || !lm_plan_parse(followed, &fields))
	{
		return "ACE's plan cannot follow the tempo, key and metre of its score";
	}
	out.followed = lm_plan_body(followed);
	if (w.job.plan.empty())
	{
		for (const LMPlanField & field : LM_PLAN_FIELDS)
		{
			const std::string & before = w.song.fields.*field.value;
			const std::string & after  = fields.*field.value;
			if (before != after)
			{
				out.changes += (out.changes.empty() ? "" : ", ") + std::string(field.key) + " " + before + " -> " + after;
			}
		}
	}

	std::string bpm, keyscale, timesignature;
	lm_score_metas(out.score, &bpm, &keyscale, &timesignature);
	if (!w.given.keyscale.empty() && keyscale != w.given.keyscale)
	{
		out.departs = "score_key asks for " + w.given.keyscale + ", the score is in " + (keyscale.empty() ? "another key" : keyscale);
	}
	if (!w.given.bpm.empty() && !same_tempo(bpm, w.given.bpm))
	{
		out.departs += (out.departs.empty() ? "" : "; ") + std::string("score_tempo asks for ") + w.given.bpm +
		               ", the score has " + (bpm.empty() ? "no tempo that can be read" : bpm);
	}
	return "";
}

std::string ace_perform(AceWriter & w, const std::string & score, int limit, int & room)
{
	if (w.state == ACE_IDLE)
	{
		return "ACE has no plan to play a score by";
	}
	if (score.empty() || score.find(LM_ABC_END) != std::string::npos)
	{
		return "ACE plays a whole score, without its closing tag";
	}
	const double t0 = now_seconds();
	std::string  user, plan;
	lm_user_prompt(w.job.caption, w.job.lyrics, &user);
	if (!follow_score(w, score, plan))
	{
		return "ACE's plan cannot follow the tempo, key and metre of the score";
	}
	w.state  = ACE_IDLE;
	w.codes.clear();
	w.unread = lm_chat_ids(&w.tok, w.tokens, user, true, plan + LM_ABC_START + score + LM_ABC_END + LM_MUSIC_START);
	w.stats.music_prefix = (int) w.unread.size();
	room     = std::min(limit, LM_CONTEXT - w.stats.music_prefix);
	if (room < 1)
	{
		room    = 0;
		w.state = ACE_ENDED;
		return "";
	}
	w.limit = room;
	forget_graph(w);
	lm_cache_free(&w.saved_cache);
	lm_cache_free(&w.cache);
	w.has_saved = false;
	if (!lm_cache_alloc(&w.lm, &w.cache, 1, w.stats.music_prefix + room))
	{
		return "no memory for ACE's cache";
	}
	w.state = ACE_PLAYING;
	w.stats.music_seconds += now_seconds() - t0;
	return "";
}

std::string ace_play(AceWriter & w, std::vector<int32_t> & codes, int until, bool may_end, bool & ended)
{
	ended = false;
	if (w.state != ACE_PLAYING)
	{
		return w.state == ACE_ENDED ? "ACE has ended the song" : "ACE has no score to play";
	}
	if (codes.size() < w.codes.size() || std::max(codes.size(), (size_t) std::max(until, 0)) > (size_t) w.limit)
	{
		return "the codes do not go on from those ACE has, or there are too many";
	}
	for (size_t i = 0; i < codes.size(); i++)
	{
		const int token = w.tokens.first_code + codes[i];
		if (codes[i] < 0 || codes[i] >= w.tokens.n_codes || (i < w.codes.size() && token != w.codes[i]))
		{
			return "the codes do not go on from those ACE has";
		}
		if (i >= w.codes.size())
		{
			w.codes.push_back(token);
			w.unread.push_back(token);
		}
	}
	const double t0 = now_seconds();
	int          row0, rows;
	lm_stage_rows(w.tokens, LM_STAGE_MUSIC, &row0, &rows);
	w.logits.resize((size_t) rows);
	do
	{
		// Empty only when the call before this one drew nothing: the logits are still that one's.
		// The prefix in one piece, as upstream; a whole song's codes behind it would take 0.8 GB.
		for (size_t fed = 0; fed < w.unread.size();)
		{
			const int left = (int) (w.unread.size() - fed);
			const int lead = w.stats.music_prefix - w.cache.pos[0];
			const int n    = std::min(left, lead > 0 ? lead : PLAY_PIECE);
			if (!lm_eval(&w.lm, &w.cache, w.unread.data() + fed, n, 1, 0, row0, rows, w.logits.data()))
			{
				w.state = ACE_IDLE;
				return "ACE's music stage failed";
			}
			fed += (size_t) n;
		}
		w.unread.clear();
		if ((int) w.codes.size() >= until)
		{
			break;
		}
		const auto draw = [&]()
		{
			lm_distribution(w.logits.data(), w.tokens, LM_STAGE_MUSIC, w.job.sampling[LM_STAGE_MUSIC], w.codes, w.candidates);
			return lm_draw(w.candidates, w.job.seed + LM_MUSIC_SEED_OFFSET, (int64_t) w.codes.size());
		};
		int token = draw();
		// Again without the end, rather than without it from the start: so a turn's codes do not
		// depend on whether another one is to come.
		if (!may_end && lm_stage_stops(w.tokens, LM_STAGE_MUSIC, token, ""))
		{
			w.logits[(size_t) (w.tokens.eos - row0)]    = -INFINITY;
			w.logits[(size_t) (w.tokens.im_end - row0)] = -INFINITY;
			token = draw();
		}
		if (lm_stage_stops(w.tokens, LM_STAGE_MUSIC, token, ""))
		{
			ended   = true;
			w.state = ACE_ENDED;
			break;
		}
		codes.push_back(token - w.tokens.first_code);
		w.codes.push_back(token);
		w.unread.assign(1, token);
		w.stats.music_tokens++;
	} while ((int) w.codes.size() < until);
	w.stats.music_seconds += now_seconds() - t0;
	return "";
}

std::string ace_text(const AceWriter & w)
{
	return w.now.text.substr(0, w.now.text.find(LM_ABC_END));
}

std::string ace_plan_read(const AceWriter & w)
{
	return lm_plan_body(w.song.plan);
}

AceStats ace_stats(const AceWriter & w)
{
	AceStats st     = w.stats;
	st.score_tokens = (int) w.now.ids.size();
	return st;
}
