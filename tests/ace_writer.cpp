// yue2-ace-writer: a model test of src/ace_writer.hpp through its interface alone.
// Pausing at every section line, saving and going back, adding text, taking a token
// back, a small limit, a plan for a score that has begun, a song started over in the
// middle, the codes in turns, and every call at a point where it has no place.
//
//	build_ace/yue2-ace-writer -m ACE-Music-V1-Flash-lm-BF16.gguf [--gpu N | --cpu]
//
// Exit 0 = every case held.

#include "ace_writer.hpp"

#include "common/lora.hpp"
#include "common/util.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace
{

int failures = 0;

void check(bool ok, const std::string & what)
{
	printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
	failures += !ok;
}

void must(const std::string & err)
{
	if (!err.empty())
	{
		die("%s", err.c_str());
	}
}

// Whether the last line that is not blank is a whole "% label" line.
bool at_section(const std::string & score)
{
	const size_t last = score.find_last_not_of('\n');
	if (score.empty() || score.back() != '\n' || last == std::string::npos)
	{
		return false;
	}
	const size_t before = score.rfind('\n', last);
	return score.compare(before == std::string::npos ? 0 : before + 1, 2, "% ") == 0;
}

// ace_write, with the score as it stands afterwards. `at` pauses at section lines.
AceStop write(AceWriter & w, bool at, std::string & score)
{
	AceStop why = ACE_CLOSED;
	must(ace_write(w, [&](const std::string & s) { score = s; return at && at_section(s); }, why));
	return why;
}

// The score of a writer that has ended.
std::string finished(AceWriter & w)
{
	AceScore out;
	must(ace_finish(w, out));
	return out.score;
}

} // namespace

int main(int argc, char ** argv)
{
	std::string model, device = "vulkan";
	int         gpu = 0;
	for (int i = 1; i < argc; i++)
	{
		const std::string a = argv[i];
		if (a == "-m")
		{
			model = need(argc, argv, i);
		} else if (a == "--gpu") {
			gpu = atoi(need(argc, argv, i));
		} else if (a == "--cpu") {
			device = "cpu";
		} else {
			die("unknown argument %s", a.c_str());
		}
	}
	if (model.empty())
	{
		die("usage: %s -m ACE-Music-V1-Flash-lm-BF16.gguf [--gpu N | --cpu]", argv[0]);
	}

	AceJob job;
	job.caption = "slow waltz, upright bass, brushed drums, a low female voice";
	job.lyrics  = "[Verse]\nRain on the tin and the kettle is on\nAll of the lamps in the harbour are gone\n\n"
	              "[Chorus]\nStay for a while, the water is wide\nStay for a while and wait for the tide\n\n"
	              "[Verse]\nSalt on the window and sand on the floor\nSomebody left the wind at the door\n\n"
	              "[Chorus]\nStay for a while, the water is wide\nStay for a while and wait for the tide\n";
	job.seed    = 1;

	std::string err;
	AceWriter * w = ace_open(model, {}, device, gpu, true, err);
	if (w == nullptr)
	{
		die("%s", err.c_str());
	}
	AceStop     why = ACE_CLOSED;
	AceScore    out;
	std::string text;

	// Calls before there is a plan.
	check(!ace_write(*w, nullptr, why).empty(), "ace_write before ace_plan is an error");
	check(!ace_append(*w, "z4|\n").empty(), "ace_append before ace_plan is an error");
	check(!ace_save(*w).empty() && !ace_restore(*w).empty(), "ace_save, ace_restore before ace_plan are errors");
	check(!ace_finish(*w, out).empty(), "ace_finish before ace_plan is an error");

	// The whole score, and the calls after its end.
	must(ace_plan(*w, job));
	check(!ace_restore(*w).empty(), "ace_restore with nothing saved is an error");
	check(write(*w, false, text) == ACE_CLOSED, "the score ends by itself");
	must(ace_finish(*w, out));
	const AceScore whole = out;
	const int      n     = ace_stats(*w).score_tokens;
	check(!ace_write(*w, nullptr, why).empty(), "ace_write after the end is an error");
	check(!ace_append(*w, "z4|\n").empty() && !ace_save(*w).empty(), "ace_append, ace_save after the end are errors");
	check(finished(*w) == whole.score && ace_stats(*w).score_tokens == n, "and they changed nothing");

	// The plan it read gives the score again, without a plan stage.
	job.plan = whole.plan;
	must(ace_plan(*w, job));
	write(*w, false, text);
	check(finished(*w) == whole.score, "the plan given back gives the same score");

	// Paused at every section line. `cuts` = the score at each.
	std::vector<std::string> cuts;
	must(ace_plan(*w, job));
	while (write(*w, true, text) == ACE_PAUSED)
	{
		// a blank line after a section line may come as a token of its own
		if (cuts.empty() || text.find_last_not_of('\n') != cuts.back().find_last_not_of('\n'))
		{
			cuts.push_back(text);
		}
	}
	check(finished(*w) == whole.score, "paused at " + std::to_string(cuts.size()) + " section lines: the same score");
	if (cuts.size() < 3)
	{
		die("the score has %zu section lines, the other cases need 3", cuts.size());
	}

	// Saved at the second section line, written to the end, back, to the end, and once more.
	must(ace_plan(*w, job));
	while (write(*w, true, text) == ACE_PAUSED && text != cuts[1]) {}
	must(ace_save(*w));
	write(*w, false, text);
	check(finished(*w) == whole.score, "written on after ace_save: the same score");
	for (int i = 0; i < 2; i++)
	{
		must(ace_restore(*w));
		write(*w, false, text);
		check(finished(*w) == whole.score, "written on after ace_restore: the same score");
	}

	// ACE's own next section as another writer's text. Fed in one piece it is not
	// bit-equal to being written, so whether ACE goes on alike is only reported.
	const std::string next = cuts[2].substr(cuts[1].size());
	must(ace_restore(*w));
	check(!ace_append(*w, "z4|").empty(), "ace_append of half a line is an error");
	check(!ace_append(*w, "z4|</abc>\n").empty(), "ace_append of the closing tag is an error");
	must(ace_append(*w, next));
	const int before = ace_stats(*w).score_tokens;
	write(*w, false, text);
	check(text.compare(0, cuts[2].size(), cuts[2]) == 0 && ace_stats(*w).score_tokens > before,
	      "after ace_append ACE goes on behind the text");
	printf("     and the score is %s\n", finished(*w) == whole.score ? "the same" : "another one");

	// Text before ACE has written anything.
	must(ace_plan(*w, job));
	must(ace_append(*w, cuts[0]));
	write(*w, false, text);
	check(text.compare(0, cuts[0].size(), cuts[0]) == 0 && text.size() > cuts[0].size(), "ACE goes on behind an opening");
	printf("     and the score is %s\n", finished(*w) == whole.score ? "the same" : "another one");

	// A song paused after its first token and started over: the cache is another one
	// at the same address, and the evaluation graph must not outlive the old one.
	for (int i = 0; i < 2; i++)
	{
		must(ace_plan(*w, job));
		must(ace_write(*w, [&](const std::string & s) { text = s; return true; }, why));
	}
	check(why == ACE_PAUSED && whole.score.compare(0, text.size(), text) == 0, "started over after one token");
	write(*w, false, text);
	check(finished(*w) == whole.score, "and written on: the same score");

	// The token of a pause taken back, and another text in its place.
	must(ace_plan(*w, job));
	check(!ace_retake(*w, "X").empty(), "ace_retake before ace_write is an error");
	must(ace_write(*w, [&](const std::string & s) { text = s; return s.find("\nK") != std::string::npos; }, why));
	const int had = ace_stats(*w).score_tokens;
	check(ace_retake(*w, "\nK:F#m\n").empty(), "ace_retake after a pause");
	check(!ace_retake(*w, "\nK:F#m\n").empty(), "and only once");
	const std::string forced = ace_text(*w);
	const size_t      kept   = forced.size() - std::min(forced.size(), strlen("\nK:F#m\n"));
	check(kept > 0 && forced.substr(kept) == "\nK:F#m\n" && text.compare(0, kept, forced, 0, kept) == 0 &&
	      ace_stats(*w).score_tokens > had, "the text stands in the token's place");
	write(*w, false, text);
	check(text.compare(0, forced.size(), forced) == 0 && text.size() > forced.size(), "and ACE goes on behind it");

	// A small limit: it ends the score, and text that leaves no room is refused before.
	AceJob small  = job;
	small.limit   = 60;
	must(ace_plan(*w, small));
	const int room = ace_room(*w, "");
	check(room == 60 && ace_room(*w, cuts[0]) < room, "ace_room with a limit of 60: " + std::to_string(room) + ", behind an opening " +
	      std::to_string(ace_room(*w, cuts[0])));
	check(ace_room(*w, cuts[2]) <= 0 && !ace_append(*w, cuts[2]).empty(), "text over the limit is an error");
	check(write(*w, false, text) == ACE_BUDGET && ace_stats(*w).score_tokens == 60 &&
	      whole.score.compare(0, ace_text(*w).size(), ace_text(*w)) == 0, "and the score ends there, the same so far");

	// The codes: in one go, in pieces, and behind another writer's.
	std::vector<int32_t> codes;
	bool                 ended  = false;
	int                  frames = 0;
	must(ace_plan(*w, job));
	check(!ace_play(*w, codes, 10, true, ended).empty(), "ace_play before ace_perform is an error");
	const auto play = [&](std::vector<int32_t> & c, int until, bool may_end) { must(ace_play(*w, c, until, may_end, ended)); };
	must(ace_perform(*w, whole.score, 9000, frames));
	check(frames == 9000, "room for " + std::to_string(frames) + " codes");
	check(!ace_write(*w, nullptr, why).empty() && !ace_append(*w, "z4|\n").empty() && !ace_save(*w).empty(),
	      "ace_write, ace_append, ace_save after ace_perform are errors");
	play(codes, 9000, true);
	check(ended && codes.size() > 500, "ACE ends the song after " + std::to_string(codes.size()) + " codes");
	const std::vector<int32_t> song = codes;
	check(!ace_play(*w, codes, 9000, true, ended).empty(), "ace_play after the end is an error");

	must(ace_perform(*w, whole.score, 0, frames));
	check(frames == 0 && !ace_play(*w, codes, 1, true, ended).empty(), "no room for codes is no error, playing then is");
	must(ace_perform(*w, whole.score, 300, frames));
	codes.clear();
	for (int until = 0; until <= 300; until += 60)
	{
		play(codes, until, until == 300);
	}
	check(codes == std::vector<int32_t>(song.begin(), song.begin() + 300), "played in pieces: the same codes");
	check(!ace_play(*w, codes, 301, true, ended).empty(), "more codes than ace_perform was told are an error");
	codes[7]++;
	check(!ace_play(*w, codes, 300, true, ended).empty(), "other codes than it has are an error");

	// Another writer's codes in the middle (the song's own from further on), then ACE again.
	// The same in a fresh cache, read one by one as they were drawn and then in one piece.
	std::vector<int32_t> mixed;
	must(ace_perform(*w, whole.score, 400, frames));
	play(mixed, 100, false);
	mixed.insert(mixed.end(), song.begin() + 300, song.begin() + 400);
	const std::vector<int32_t> given = mixed;
	play(mixed, 400, false);
	must(ace_perform(*w, whole.score, 400, frames));
	for (size_t i = 0; i < 100; i++)
	{
		codes.assign(given.begin(), given.begin() + (long) i);
		play(codes, (int) i, false);
	}
	check(codes.size() == 99, "ace_play with nothing to draw only reads");
	codes = given;
	play(codes, 400, false);
	check(codes == mixed && mixed.size() == 400, "a turn resumed = the turn after a fresh prefill in the same order");
	must(ace_perform(*w, whole.score, 400, frames));
	codes = given;
	play(codes, 400, false);
	size_t alike = given.size();
	while (alike < 400 && codes[alike] == mixed[alike]) { alike++; }
	printf("     after a prefill in one piece %zu of 300 codes are the same\n", alike - given.size());

	// Behind its own last code ACE wants to end. It cannot while another writer is to come.
	codes = song;
	must(ace_perform(*w, whole.score, (int) song.size() + 100, frames));
	play(codes, (int) song.size() + 100, false);
	check(!ended && codes.size() == song.size() + 100, "without may_end the song goes on");

	// Memory: nothing fits beside something that takes all there is.
	check(ace_memory_error(model, device, gpu, true, 0).empty() && !ace_memory_error(model, device, gpu, true, UINT64_MAX / 4).empty(),
	      ace_memory_error(model, device, gpu, true, UINT64_MAX / 4));

	// A plan for a score that has begun: its key, tempo and metre.
	AceJob joins  = job;
	joins.plan    = "";
	joins.opening = "X:1\nT:\nM:3/4\nL:1/16\nQ:1/4=91\nK:F#m\n% intro\n";
	must(ace_plan(*w, joins));
	const std::string plan = ace_plan_read(*w);
	check(plan.find("bpm: 91\n") != std::string::npos && plan.find("F# minor") != std::string::npos &&
	      plan.find("timesignature: ") != std::string::npos, "the plan has the opening's key and tempo");
	printf("%s\n", plan.c_str());
	joins.plan = plan;
	check(ace_plan_departs(joins).empty(), "and does not depart from it: " + ace_plan_departs(joins));
	joins.plan = whole.plan;
	check(!ace_plan_departs(joins).empty() && ace_check(joins).empty(), "another plan does, which is no error: " +
	      ace_plan_departs(joins));

	// A plan that disagrees with the job is refused.
	job.tempo = 299;
	check(ace_plan(*w, job).find("score_tempo") != std::string::npos, "a plan of another tempo is an error");
	check(!ace_write(*w, nullptr, why).empty(), "ace_write after a failed ace_plan is an error");

	ace_close(w);
	printf("%s: %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
	return failures == 0 ? 0 : 1;
}
