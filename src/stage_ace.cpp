#include "stage_ace.hpp"

#include "ace_writer.hpp"
#include "stage_ar.hpp"
#include "stage_song.hpp"

#include "common/fileio.hpp"
#include "common/util.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace
{

void usage(const char * argv0)
{
	fprintf(stderr,
	        "usage: %s --request R.json --artifacts DIR [options]\n"
	        "\n"
	        "  ACE Music v1 Flash writes the song's plan and score: DIR/score.abc, DIR/ace_plan.yaml\n"
	        "  (the plan it read), DIR/ace_plan_followed.yaml (that plan in the score's own key, metre\n"
	        "  and tempo), DIR/ace_score.json. The model is by ACE Music, https://acemusic.ai; its\n"
	        "  weights have a licence of their own (NOTICE.md).\n"
	        "\n"
	        "  -m, --model FILE   ACE's language model GGUF (default: %s beside yue2)\n"
	        "  --ace-lora FILE[:S]   merge a LoRA into it at strength S (1), repeatable\n"
	        "  --seed N           in place of the request's\n"
	        "  --device vulkan|cpu, --cpu, --gpu N\n",
	        argv0, ACE_MODEL_FILE);
}

void quiet_log(enum ggml_log_level level, const char * text, void * /*user*/)
{
	if (level >= GGML_LOG_LEVEL_WARN)
	{
		fputs(text, stderr);
	}
}

} // namespace

std::string ace_model_path(const std::string & given)
{
	return !given.empty() ? given : (std::filesystem::path(gguf_home_dir()) / ACE_MODEL_FILE).string();
}

AceScoreParams parse_ace_score_args(const char * argv0, int argc, char ** argv)
{
	AceScoreParams p;
	for (int i = 1; i < argc; i++)
	{
		const std::string a = argv[i];
		if (a == "--request")
		{
			p.request_path = need(argc, argv, i);
		} else if (a == "--artifacts") {
			p.artifacts = need(argc, argv, i);
		} else if (a == "-m" || a == "--model") {
			p.model = need(argc, argv, i);
		} else if (a == "--ace-lora") {
			p.lora.push_back(lora::parse_arg(need(argc, argv, i), "--ace-lora"));
		} else if (a == "--device") {
			p.device = need(argc, argv, i);
		} else if (a == "--cpu") {
			p.device = "cpu";
		} else if (a == "--gpu") {
			p.gpu = atoi(need(argc, argv, i));
		} else if (a == "--seed") {
			p.has_seed = true;
			p.seed     = parse_seed_arg("--seed", need(argc, argv, i));
		} else if (a == "-h" || a == "--help") {
			usage(argv0);
			exit(0);
		} else {
			usage(argv0);
			die("unknown argument %s", a.c_str());
		}
	}
	if (p.request_path.empty() || p.artifacts.empty())
	{
		usage(argv0);
		die("--request and --artifacts are required");
	}
	if (p.device != "cpu" && p.device != "vulkan")
	{
		die("--device must be cpu or vulkan");
	}
	return p;
}

int run_ace_score(const AceScoreParams & p)
{
	AceJob      job;
	std::string err = load_ace_job(p.request_path, job);
	if (!err.empty())
	{
		die("%s", err.c_str());
	}
	if (p.has_seed)
	{
		job.seed = p.seed;
	}
	err = ace_check(job);
	if (!err.empty())
	{
		die("%s", err.c_str());
	}
	const std::string model = ace_model_path(p.model);

	ggml_log_set(quiet_log, nullptr);
	const double t0 = now_seconds();
	AceWriter *  w  = ace_open(model, p.lora, p.device, p.gpu, false, err);
	if (w == nullptr)
	{
		die("%s", err.c_str());
	}
	const double load_seconds = now_seconds() - t0;

	std::error_code ec;
	std::filesystem::create_directories(p.artifacts, ec);
	if (ec)
	{
		ace_close(w);
		die("cannot create %s: %s", p.artifacts.c_str(), ec.message().c_str());
	}

	AceScore written;
	AceStop  why = ACE_CLOSED;
	err = ace_plan(*w, job);
	if (err.empty())
	{
		err = ace_write(*w, nullptr, why);
	}
	if (err.empty())
	{
		err = ace_finish(*w, written);
	}
	const AceStats st = ace_stats(*w);
	ace_close(w);
	if (!err.empty())
	{
		die("%s", err.c_str());
	}
	if (why == ACE_BUDGET)
	{
		fprintf(stderr, "warning: ACE did not end the score; its complete bars are kept\n");
	}

	// ACE gets the key and the tempo through its plan, and the score need not follow.
	if (!written.departs.empty())
	{
		fprintf(stderr, "warning: %s\n", written.departs.c_str());
	}
	if (!written.changes.empty())
	{
		fprintf(stderr, "ace_plan_followed.yaml, from what the score states: %s\n", written.changes.c_str());
	}

	const std::string dir = p.artifacts + "/";
	write_file_or_die(dir + "ace_plan.yaml", written.plan);
	write_file_or_die(dir + "ace_plan_followed.yaml", written.followed);
	write_file_or_die(dir + "score.abc", written.score);
	json out = json::object();
	out["model"]           = std::filesystem::path(model).filename().string();
	if (!p.lora.empty())
	{
		out["lora"] = lora_record(p.lora);
	}
	out["seed"]            = job.seed;
	out["caption"]         = job.caption;
	out["lyrics"]          = job.lyrics;
	out["rewrite_caption"] = job.rewrite_caption;
	out["language"]        = job.language;
	out["score_key"]       = job.key;
	out["score_tempo"]     = job.tempo;
	out["plan_given"]      = !job.plan.empty();
	out["score_sampling"]  = { { "temperature", job.score.temperature }, { "top_k", job.score.top_k },
	                           { "top_p", job.score.top_p } };
	out["truncated"]       = why == ACE_BUDGET;
	out["plan_tokens"]     = st.plan_tokens;
	out["score_tokens"]    = st.score_tokens;
	out["load_seconds"]    = load_seconds;
	out["plan_seconds"]    = st.plan_seconds;
	out["score_seconds"]   = st.score_seconds;
	write_file_or_die(dir + "ace_score.json", dump_py(out));

	printf("plan:    %d tokens, %.1f s\n", st.plan_tokens, st.plan_seconds);
	printf("score:   %d tokens after a prefix of %d, %.1f s (%.1f tokens/s)\n", st.score_tokens, st.score_prefix,
	       st.score_seconds, st.score_seconds > 0 ? st.score_tokens / st.score_seconds : 0.0);
	printf("wrote:   %sscore.abc, ace_plan.yaml, ace_plan_followed.yaml, ace_score.json (model loaded in %.1f s)\n", dir.c_str(), load_seconds);
	return 0;
}
