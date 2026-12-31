// yue2-guidance — SPEC_GUIDANCE.md §5.8: table tests for the weight curves, for
// the "needed at or after t" rule that decides when a branch is decoded, and for
// every request error of §2.3/§2.4 — plus SPEC_KEEP §5.7's file-free half, the
// "semantic_keep" rules that are decided without opening the file, and
// SPEC_NEGATIVE §2's "negative_style" and §7's "negative_lyrics" errors and
// prefix text, §8's "cfg_score" rules and the span its blend covers, and
// §9/§10's header watch, header check and "score_tempo" rules. None of it
// touches llama, a model or a device, so this runs anywhere.
//
// Like tests/bars.cpp it *includes* stage_ar.cpp rather than linking it: the
// functions under test live in that file's anonymous namespace, and including
// it guarantees the code under test is the code that ships.
//
//	build_guidance/yue2-guidance [-v]
//
// Exit 0 = every case matched.

#include "stage_ar.cpp"

namespace
{

int  failures = 0;
int  checked  = 0;
bool verbose  = false;

void check(bool ok, const char * what, const std::string & got, const std::string & want)
{
	checked++;
	if (ok)
	{
		if (verbose)
		{
			printf("ok   %-34s %s\n", what, got.c_str());
		}
		return;
	}
	failures++;
	printf("FAIL %-34s got %s, wanted %s\n", what, got.c_str(), want.c_str());
}

// ------------------------------------------------------------ the curves ---

std::vector<Keyframe> curve(const std::vector<std::pair<int, double>> & kf)
{
	std::vector<Keyframe> out;
	for (size_t i = 0; i < kf.size(); i++)
	{
		Keyframe k;
		k.offset = kf[i].first;
		k.weight = kf[i].second;
		out.push_back(k);
	}
	return out;
}

struct CurveCase
{
	std::vector<std::pair<int, double>> kf;
	int                                 off;
	double                              weight;
	const char *                        why;
};

const CurveCase CURVE_CASES[] =
{
	// --- one keyframe holds everywhere ------------------------------------
	{ {{0, 5}},                     0,    5,   "a single keyframe at 0" },
	{ {{0, 5}},                  9999,    5,   "and it holds forever" },
	{ {{40, 5}},                    0,    5,   "the first weight holds before the first offset" },

	// --- the README's presets ---------------------------------------------
	{ {{0, 5}},                    12,    5,   "the band changes at a section" },
	{ {{0, 11}, {60, 11}, {85, 3}}, 0,   11,   "a new lead voice: the plateau" },
	{ {{0, 11}, {60, 11}, {85, 3}},60,   11,   "still the plateau at its end" },
	{ {{0, 11}, {60, 11}, {85, 3}},85,    3,   "the ramp's end" },
	{ {{0, 11}, {60, 11}, {85, 3}},70,    7.8, "linear between 60 and 85" },
	{ {{0, 11}, {60, 11}, {85, 3}},999,   3,   "the last weight holds after the last" },
	{ {{0, 0}, {750, 5}},         375,    2.5, "gradual colouring, half way" },

	// --- steps and edges ---------------------------------------------------
	{ {{10, 1}, {10, 5}},           9,    1,   "before a step, the first weight" },
	{ {{10, 1}, {10, 5}},          10,    5,   "at a step, the later keyframe wins" },
	{ {{10, 1}, {10, 5}},          11,    5,   "after it, the later weight holds" },
	{ {{0, 1}, {10, 1}, {10, 5}},   5,    1,   "a step after a plateau" },
	{ {{0, 1}, {10, 1}, {10, 5}},  10,    5,   "and the step still wins at its offset" },
	{ {{0, 4}, {8, -4}},            4,    0,   "a curve may cross zero" },
	{ {{0, -2}},                    3,   -2,   "and be negative throughout" },
};

struct NeededCase
{
	std::vector<std::pair<int, double>> kf;
	int                                 off;
	bool                                needed;
	const char *                        why;
};

const NeededCase NEEDED_CASES[] =
{
	{ {{0, 5}},                     0,   true,  "a constant non-zero curve is always needed" },
	{ {{0, 5}},                 99999,   true,  "including past its last keyframe" },
	{ {{0, 0}},                     0,   false, "a constant zero curve is never needed" },
	{ {{0, 11}, {85, 0}},           0,   true,  "a ramp down to zero, at its start" },
	{ {{0, 11}, {85, 0}},          84,   true,  "one frame before it lands" },
	{ {{0, 11}, {85, 0}},          85,   false, "at zero, with nothing after it" },
	{ {{0, 11}, {85, 0}},          86,   false, "and after it" },
	{ {{0, 0}, {750, 5}},           0,   true,  "a ramp up from zero" },
	{ {{0, 0}, {750, 0}, {900, 4}}, 10,  true,  "a zero stretch with a push behind it" },
	{ {{0, 4}, {10, 0}, {20, 0}},  10,   false, "zero from here to the end" },
	{ {{0, 4}, {10, 0}, {20, 0}},   9,   true,  "but not one frame earlier" },
};

void run_curves()
{
	for (size_t i = 0; i < sizeof(CURVE_CASES) / sizeof(CURVE_CASES[0]); i++)
	{
		const CurveCase & c   = CURVE_CASES[i];
		const double      got = curve_at(curve(c.kf), c.off);
		check(std::fabs(got - c.weight) < 1e-9, "curve_at", strf("%g", got),
		      strf("%g (%s)", c.weight, c.why));
	}
	for (size_t i = 0; i < sizeof(NEEDED_CASES) / sizeof(NEEDED_CASES[0]); i++)
	{
		const NeededCase & c   = NEEDED_CASES[i];
		const bool         got = curve_needed_from(curve(c.kf), c.off);
		check(got == c.needed, "curve_needed_from", got ? "needed" : "not needed",
		      strf("%s (%s)", c.needed ? "needed" : "not needed", c.why));
	}
}

// ------------------------------------------------- the --guidance-trace math ---

// softmax / TV / argmax on hand-sized rows: the three pure functions behind a
// row of guidance_trace.npy, with the expectations worked out on paper.
void run_trace_math()
{
	std::vector<double> p;
	std::vector<double> q;

	// Two equal logits: half the mass each, and log(sum exp) = log 2.
	{
		const float         row[] = { 0.0f, 0.0f };
		const double        logz  = softmax_row(row, 2, p);
		check(std::fabs(p[0] - 0.5) < 1e-12 && std::fabs(p[1] - 0.5) < 1e-12 &&
		      std::fabs(logz - std::log(2.0)) < 1e-12,
		      "softmax_row", strf("%g %g, logZ %g", p[0], p[1], logz),
		      strf("0.5 0.5, logZ %g (two equal logits)", std::log(2.0)));
		// log p_0 = row[0] - logZ, which is what column 7 reports.
		check(std::fabs((row[0] - logz) + std::log(2.0)) < 1e-12, "softmax_row logp",
		      strf("%g", row[0] - logz), strf("%g (a token of probability 0.5)", -std::log(2.0)));
	}

	// The same two logits a thousand nats up: the maximum is subtracted, so
	// nothing overflows and the distribution is unchanged.
	{
		const float  row[] = { 1000.0f, 1000.0f };
		const double logz  = softmax_row(row, 2, q);
		check(std::fabs(q[0] - 0.5) < 1e-12 && std::fabs(logz - (1000.0 + std::log(2.0))) < 1e-9,
		      "softmax_row (offset)", strf("%g, logZ %g", q[0], logz),
		      strf("0.5, logZ %g (max-subtracted)", 1000.0 + std::log(2.0)));
		check(std::fabs(tv_distance(p, q)) < 1e-12, "tv_distance (same)",
		      strf("%g", tv_distance(p, q)), "0 (a constant shift is no distance at all)");
	}

	// exp(1) : 1 : 1 — the shares are e/(e+2), 1/(e+2), 1/(e+2).
	{
		const float  row[] = { 1.0f, 0.0f, 0.0f };
		const double logz  = softmax_row(row, 3, p);
		const double want  = std::exp(1.0) / (std::exp(1.0) + 2.0);
		check(std::fabs(p[0] - want) < 1e-12 &&
		      std::fabs(logz - (1.0 + std::log(1.0 + 2.0 * std::exp(-1.0)))) < 1e-12,
		      "softmax_row (skewed)", strf("%g, logZ %g", p[0], logz),
		      strf("%g, logZ %g", want, 1.0 + std::log(1.0 + 2.0 * std::exp(-1.0))));
	}

	// Two distributions sharing no mass are a full total variation apart, and
	// 0.5 vs 0.25 over two ids is a quarter.
	{
		const float one[]  = { 0.0f, -1000.0f };
		const float other[] = { -1000.0f, 0.0f };
		softmax_row(one, 2, p);
		softmax_row(other, 2, q);
		check(std::fabs(tv_distance(p, q) - 1.0) < 1e-9, "tv_distance (disjoint)",
		      strf("%g", tv_distance(p, q)), "1 (no shared mass)");

		const float even[]   = { 0.0f, 0.0f };
		const float lopsided[] = { 0.0f, (float) std::log(3.0) };
		softmax_row(even, 2, p);
		softmax_row(lopsided, 2, q);
		// 1e-6: log 3 is only a float here, which is the precision the real rows
		// come in at too.
		check(std::fabs(tv_distance(p, q) - 0.25) < 1e-6, "tv_distance (0.5 vs 0.25)",
		      strf("%g", tv_distance(p, q)), "0.25 (half of |0.5-0.25| twice)");
	}

	// argmax: the first of a tie, and a negative row has one too.
	{
		const float tie[]  = { 2.0f, 2.0f, 1.0f };
		const float down[] = { -9.0f, -3.0f, -7.0f };
		check(argmax_row(tie, 3) == 0 && argmax_row(down, 3) == 1, "argmax_row",
		      strf("%d %d", argmax_row(tie, 3), argmax_row(down, 3)),
		      "0 1 (the first of a tie; the least negative)");
	}
}

// -------------------------------------------------------- the score clock ---
// SPEC_SECTIONS §6 found the planner's label vocabulary to be a closed set of
// bare `% name` lines, and §4 turns the bar a label sits on into a semantic
// frame. The scores below are that shape, cut down to what the clock reads.

// A header, a labelled section of `body` on the Vocal voice with an Ins line
// under it, and a second label. `% intro` is line 9, the body line 11, `% verse`
// line 14 — the numbers the cases below expect.
std::string score_of(const char * meter, const char * tempo, const char * body)
{
	return std::string("X:1\nT:\nM:") + meter + "\nL:1/16\nQ:" + tempo +
	       "\nV: Vocal clef=treble\nV: Ins clef=treble\nK:C\n"
	       "% intro\nV: Vocal\n" + body + "\nV: Ins\nZ9|\n"
	       "% verse\nV: Vocal\nC16|\n";
}

struct ClockCase
{
	std::string  score;
	const char * section;
	int          nth;
	int          lead;
	bool         found;
	int          line;
	int          bar;
	double       seconds;
	int          frame;
	const char * why;
};

void run_clock()
{
	const ClockCase CASES[] =
	{
		{ score_of("4/4", "1/4=120", "z16|z16|"), "verse", 1, 35, true, 14, 2, 4.0,   65,
		  "4/4 at Q=120 is 50 frames a bar" },
		{ score_of("4/4", "1/4=120", "z16|z16|"), "intro", 1, 35, true,  9, 0, 0.0,    1,
		  "the first label sits at bar 0, and the lead clamps to frame 1" },
		{ score_of("3/4", "1/4=120", "z12|z12|"), "verse", 1, 35, true, 14, 2, 3.0,   40,
		  "3/4 at Q=120 is 37.5 frames a bar" },
		{ score_of("6/8", "1/4=120", "z12|z12|"), "verse", 1, 35, true, 14, 2, 3.0,   40,
		  "6/8 counted in the quarters Q: names" },
		{ score_of("4/4", "1/4=90",  "z16|z16|"), "verse", 1, 35, true, 14, 2, 8.0 / 1.5, 98,
		  "Q=90 is 66.67 frames a bar, and the frame is rounded once" },
		{ score_of("4/4", "1/4=120", "z16|[M:3/4]z12|z12|"), "verse", 1, 35, true, 14, 3, 5.0, 90,
		  "an inline [M:3/4] changes the bars behind it" },
		{ score_of("4/4", "1/4=120", "z16|z16|"), "verse", 1, 250, true, 14, 2, 4.0,   1,
		  "a lead longer than the song so far clamps to frame 1" },
		{ score_of("4/4", "1/4=120", "z16|z16|"), "verse", 2, 35, false, 0, 0, 0.0,    0,
		  "a second verse the score never writes" },
		{ score_of("4/4", "1/4=120", "z16|z16|"), "outro", 1, 35, false, 0, 0, 0.0,    0,
		  "a label the score never writes" },
		{ score_of("4/4", "1/4=120", "Z4|"),      "verse", 1, 35, true, 14, 4, 8.0,  165,
		  "a multi-measure rest is four bars" },
		{ std::string("X:1\nM:4/4\nL:1/16\nQ:1/4=120\nK:C\n%%yue2-gen bars=4\n% verse\nz16|\n"),
		  "verse", 1, 0, true, 7, 0, 0.0, 1,
		  "%%yue2-gen is a directive, not a label" },
		{ std::string("X:1\nM:4/4\nL:1/16\nQ:1/4=120\nK:C\nz16|\n% verse\nz16|\n"),
		  "verse", 1, 0, true, 7, 1, 2.0, 50,
		  "a score with no V: line at all counts its body lines" },
	};

	for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++)
	{
		const ClockCase &         c = CASES[i];
		std::vector<SectionEntry> es(1);
		es[0].section = c.section;
		es[0].nth     = c.nth;
		es[0].lead    = c.lead;
		sections_locate(c.score, es);
		sections_frames(es);

		const bool ok = es[0].found == c.found &&
		                (!c.found || (es[0].line == c.line && es[0].bar == c.bar &&
		                              std::fabs(es[0].seconds - c.seconds) < 1e-9 &&
		                              es[0].frame == c.frame));
		check(ok, strf("clock(case %zu)", i + 1).c_str(),
		      es[0].found ? strf("line %d, bar %d, %.4f s, frame %d",
		                         es[0].line, es[0].bar, es[0].seconds, es[0].frame)
		                  : std::string("not found"),
		      c.found ? strf("line %d, bar %d, %.4f s, frame %d (%s)",
		                     c.line, c.bar, c.seconds, c.frame, c.why)
		              : strf("not found (%s)", c.why));
	}
}

// Several entries over one score: the nth counted over every label line of that
// name, the strictly-increasing clamp, and an entry the score orders the other
// way round going unfound rather than moving the song (§2, §4).
void run_sections_multi()
{
	// intro, verse 1, interlude, verse 2, chorus 1 — the shape §6's survey found,
	// with the planner's own interlude between the verses. One bar each, 4/4 at
	// Q=120, so every label sits two seconds after the one before it.
	const std::string score =
		"X:1\nM:4/4\nL:1/16\nQ:1/4=120\nV: Vocal\nV: Ins\nK:C\n"
		"% intro\nV: Vocal\nz16|\nV: Ins\nZ1|\n"
		"% verse\nV: Vocal\nz16|\nV: Ins\nZ1|\n"
		"% interlude\nV: Vocal\nz16|\nV: Ins\nZ1|\n"
		"% verse\nV: Vocal\nz16|\nV: Ins\nZ1|\n"
		"% chorus\nV: Vocal\nz16|\n";

	{
		// The second verse is the *fourth* label: per-name counting steps over
		// the interlude the planner put between them.
		std::vector<SectionEntry> es(2);
		es[0].section = "verse";
		es[0].nth     = 2;
		es[0].lead    = 0;
		es[1].section = "chorus";
		es[1].lead    = 0;
		sections_locate(score, es);
		sections_frames(es);
		check(es[0].found && es[0].bar == 3 && es[0].frame == 150 &&
		      es[1].found && es[1].bar == 4 && es[1].frame == 200,
		      "sections(per-name nth)",
		      strf("verse 2 bar %d frame %d, chorus 1 bar %d frame %d",
		           es[0].bar, es[0].frame, es[1].bar, es[1].frame),
		      "verse 2 bar 3 frame 150, chorus 1 bar 4 frame 200");
	}
	{
		// Both leads are long enough to land on or before the entry ahead: the
		// frames are pushed apart rather than allowed to collide.
		std::vector<SectionEntry> es(2);
		es[0].section = "verse";
		es[0].nth     = 2;
		es[0].lead    = 150;
		es[1].section = "chorus";
		es[1].lead    = 200;
		sections_locate(score, es);
		sections_frames(es);
		check(es[0].frame == 1 && es[1].frame == 2, "sections(increasing clamp)",
		      strf("%d %d", es[0].frame, es[1].frame),
		      "1 2 (clamped to >= 1, then strictly increasing)");
	}
	{
		// The score plays the verse before the chorus, so an entry list that asks
		// for the chorus first leaves the verse unfound.
		std::vector<SectionEntry> es(2);
		es[0].section = "chorus";
		es[1].section = "verse";
		sections_locate(score, es);
		sections_frames(es);
		check(es[0].found && !es[1].found, "sections(order is the score's)",
		      strf("chorus %s, verse %s", es[0].found ? "found" : "not found",
		           es[1].found ? "found" : "not found"),
		      "chorus found, verse not found");
	}
	{
		// A plan is one guidance entry per section entry, compacted to the found
		// ones by sections_compile; the plain-swap test is what decides whether
		// the song needs a second KV stream at all (§4).
		std::vector<SectionEntry> es(1);
		es[0].section = "verse";
		es[0].style   = "brass band";
		const std::vector<GuidanceEntry> plan = sections_plan(es);
		check(plan.size() == 1 && plan[0].has_style && plan[0].style == "brass band" &&
		      !plan[0].has[BRANCH_PREVIOUS] && !plan[0].has[BRANCH_BLANK] &&
		      sections_plain_swap(es), "sections(plan of a plain swap)",
		      strf("%zu entries, plain swap %d", plan.size(), (int) sections_plain_swap(es)),
		      "1 entry carrying the style, plain swap 1");
		es[0].has[BRANCH_BLANK] = true;
		check(!sections_plain_swap(es), "sections(plan with an against)",
		      sections_plain_swap(es) ? "plain swap" : "needs a branch",
		      "needs a branch");
	}
}

// ------------------------------------------------------- the request form ---

// The smallest request the parser accepts, with `extra` spliced in.
std::string request_with(const std::string & extra)
{
	return "{\"style\": \"slow waltz, upright bass\", \"lyrics\": \"[Verse]\\nrain on the tin\\n\""
	       + (extra.empty() ? std::string() : ", " + extra) + "}";
}

// "semantic_keep" belongs to one exact score, so every case below that is not
// about the missing score carries one (SPEC_KEEP §2).
#define KEEP_ABC "\"abc\": \"X:1\\nM:3/4\\nK:C\\n\""

struct RequestCase
{
	const char * extra;
	const char * err;     // a substring of the expected error, nullptr = must be accepted
	const char * why;
};

const RequestCase REQUEST_CASES[] =
{
	// --- accepted ----------------------------------------------------------
	{ "",                                                             nullptr,
	  "no guidance at all" },
	{ "\"cfg_scale\": 3",                                             nullptr,
	  "plain classifier-free guidance" },
	{ "\"cfg_scale\": 1.0, \"abc_template\": \"X:1\\nK:C\\n%%yue2-gen bars=4\\n\"", nullptr,
	  "cfg_scale 1 is not guidance, so a template is fine" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[0, 2]]}}]", nullptr,
	  "a blank push from the start" },
	{ "\"guidance\": [{\"frame\": 3400, \"style\": \"brass band\", "
	  "\"against\": {\"previous\": [[0, 11], [60, 11], [85, 3]], \"blank\": [[0, 2]]}}]", nullptr,
	  "the worked example of §2.3" },
	{ "\"guidance\": [{\"frame\": 100, \"against\": {\"blank\": [[0, 0], [750, 5]]}}], "
	  "\"cfg_scale\": 1.0",                                           nullptr,
	  "an explicit cfg_scale of 1 beside a guidance block" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[0, 2]]}}, "
	  "{\"frame\": 1, \"style\": \"brass band\", \"against\": {\"previous\": [[0, 5]]}}]", nullptr,
	  "two entries, the second cutting to new tags" },

	// --- the exclusions of §2.4 --------------------------------------------
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[0, 2]]}}], \"cfg_scale\": 3",
	  "not both",              "guidance and a cfg_scale that is not 1" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[0, 2]]}}], "
	  "\"abc_template\": \"X:1\\nK:C\\n%%yue2-gen bars=4\\n\"",
	  "not supported yet",     "guidance with a score template" },
	{ "\"cfg_scale\": 3, \"abc_template\": \"X:1\\nK:C\\n%%yue2-gen bars=4\\n\"",
	  "not supported yet",     "cfg_scale with a score template" },

	// --- the entry rules of §2.3 -------------------------------------------
	{ "\"guidance\": [{\"frame\": 10, \"against\": {\"previous\": [[0, 5]]}}]",
	  "needs a \"style\"",     "a previous branch with no new prefix to leave behind" },
	{ "\"guidance\": [{\"frame\": 0, \"style\": \"brass band\", "
	  "\"against\": {\"previous\": [[0, 5]]}}]",
	  "at frame 0 is the request's own", "nothing was in force before frame 0" },
	{ "\"guidance\": [{\"frame\": 0, \"style\": \"brass band\"}]",
	  "at frame 0 is the request's own", "a cut with nothing to cut away from" },
	{ "\"guidance\": [{\"frame\": 10, \"style\": \"slow waltz, upright bass\", "
	  "\"against\": {\"previous\": [[0, 5]]}}]",
	  "already in force",      "the entry's style is the request's own" },
	{ "\"guidance\": [{\"frame\": 10, \"against\": {\"blank\": [[0, 2]]}}, "
	  "{\"frame\": 10, \"against\": {\"blank\": [[0, 3]]}}]",
	  "strictly increasing",   "two entries at one frame" },
	{ "\"guidance\": [{\"frame\": 20, \"against\": {\"blank\": [[0, 2]]}}, "
	  "{\"frame\": 10, \"against\": {\"blank\": [[0, 3]]}}]",
	  "strictly increasing",   "entries out of order" },

	// --- the curve rules of §2.3 -------------------------------------------
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": []}}]",
	  "non-empty list",        "an empty curve" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[10, 2], [5, 2]]}}]",
	  "must not decrease",     "offsets going backwards" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[-1, 2]]}}]",
	  "offset must be in",     "a negative offset" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[0, 21]]}}]",
	  "weight must be finite", "a weight past the ceiling" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[0, 2, 3]]}}]",
	  "must be [offset, weight]", "a keyframe that is not a pair" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [0, 2]}}]",
	  "must be [offset, weight]", "a flat list instead of keyframes" },

	// --- shape and strictness ----------------------------------------------
	{ "\"guidance\": []",                    "non-empty list of entries", "an empty block" },
	{ "\"guidance\": {\"frame\": 0}",        "non-empty list of entries", "an object, not a list" },
	{ "\"guidance\": [{\"against\": {\"blank\": [[0, 2]]}}]",
	  "needs a \"frame\"",     "an entry with no frame" },
	{ "\"guidance\": [{\"frame\": -1, \"against\": {\"blank\": [[0, 2]]}}]",
	  "\"frame\" must be an integer", "a negative frame" },
	{ "\"guidance\": [{\"frame\": 0, \"weight\": 2}]",
	  "unknown key \"weight\"", "an unknown key inside an entry" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"silence\": [[0, 2]]}}]",
	  "unknown branch \"silence\"", "an unknown branch inside against" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {}}]",
	  "non-empty object",      "an empty against" },
	{ "\"guidance\": [{\"frame\": 0, \"style\": 7, \"against\": {\"blank\": [[0, 2]]}}]",
	  "\"style\" must be a string", "a style that is not text" },

	// --- "semantic_keep", SPEC_KEEP §2 -------------------------------------
	// Only the rules that need no file: the ones that do (the codes, the
	// length, the codec range) are checked where load_keep_codes reads it.
	{ KEEP_ABC ", \"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}", nullptr,
	  "the worked example of SPEC_KEEP §2" },
	{ KEEP_ABC ", \"cfg_scale\": 3, "
	  "\"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}", nullptr,
	  "a plain cfg_scale: its blank branch is born at step N" },
	{ KEEP_ABC ", \"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}, "
	  "\"guidance\": [{\"frame\": 100, \"style\": \"brass band\", "
	  "\"against\": {\"previous\": [[0, 5]]}}]", nullptr,
	  "a cut at frame == N, the normal case" },
	{ "\"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}",
	  "needs the score its codes were sung to", "kept codes with no score to sing them to" },
	{ "\"abc_template\": \"X:1\\nK:C\\n%%yue2-gen bars=4\\n\", "
	  "\"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}", nullptr, "kept codes and a template" },
	{ KEEP_ABC ", \"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}, "
	  "\"guidance\": [{\"frame\": 99, \"against\": {\"blank\": [[0, 2]]}}]",
	  "guidance frame 99 is inside the kept 100 frames", "an entry under the cut" },
	{ KEEP_ABC ", \"semantic_keep\": {\"file\": \"r/semantic.npy\"}",
	  "needs a \"frames\"",    "no implicit \"all of it\"" },
	{ KEEP_ABC ", \"semantic_keep\": {\"frames\": 100}",
	  "needs a \"file\"",      "frames with nothing to take them from" },
	{ KEEP_ABC ", \"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 0}",
	  "\"frames\" must be an integer", "keeping nothing" },
	{ KEEP_ABC ", \"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 1.5}",
	  "\"frames\" must be an integer", "a fractional frame count" },
	{ KEEP_ABC ", \"semantic_keep\": {\"file\": \"\", \"frames\": 100}",
	  "\"file\" must be a path", "an empty path" },
	{ KEEP_ABC ", \"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100, "
	  "\"from\": 0}",
	  "unknown key \"from\"",  "an unknown key inside semantic_keep" },
	{ KEEP_ABC ", \"semantic_keep\": \"r/semantic.npy\"",
	  "must be an object",     "the block given as a bare path" },

	// --- SPEC_SECTIONS §2 --------------------------------------------------
	{ "\"sections\": [{\"section\": \"verse\", \"nth\": 2, \"style\": \"brass band\"}]",
	  nullptr,                 "the plain swap of §2" },
	{ "\"sections\": [{\"section\": \"chorus\", \"style\": \"brass band\", "
	  "\"lead_frames\": 0, \"against\": {\"previous\": [[0, 4], [250, 2]], "
	  "\"blank\": [[0, 2]]}}]",
	  nullptr,                 "the worked example of §2, with curves" },
	{ "\"sections\": [{\"section\": \"verse\", \"nth\": 2, \"style\": \"brass band\"}, "
	  "{\"section\": \"verse\", \"nth\": 4, \"style\": \"marching band\"}]",
	  nullptr,                 "two entries on the same label, in order" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\"}], "
	  "\"cfg_scale\": 1.0",    nullptr,
	  "an explicit cfg_scale of 1 beside a sections block" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\"}], "
	  "\"guidance\": [{\"frame\": 10, \"against\": {\"blank\": [[0, 2]]}}]",
	  "not both",              "sections beside the frames it compiles into" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\"}], \"cfg_scale\": 3",
	  "not in \"cfg_scale\"",  "sections beside a cfg_scale that is not 1" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\"}], "
	  "\"abc_template\": \"X:1\\nK:C\\n%%yue2-gen bars=4\\n\"",
	  "not supported yet",     "sections with a score template" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\"}], "
	  "\"cot\": \"off\"",
	  "cot=off has none",      "sections with no score phase to name labels in" },
	{ "\"sections\": [{\"section\": \"verse\", \"nth\": 4, \"style\": \"brass band\"}, "
	  "{\"section\": \"verse\", \"nth\": 2, \"style\": \"marching band\"}]",
	  "cannot come after",     "two entries on one label, out of order" },
	{ "\"sections\": [{\"section\": \"verse\", \"nth\": 2, \"style\": \"brass band\"}, "
	  "{\"section\": \"verse\", \"nth\": 2, \"style\": \"marching band\"}]",
	  "cannot come after",     "two entries on the same label occurrence" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"slow waltz, upright bass\", "
	  "\"against\": {\"previous\": [[0, 5]]}}]",
	  "already in force",      "the entry's style is the request's own" },
	{ "\"sections\": [{\"section\": \"verse\", \"nth\": 1, \"style\": \"brass band\"}, "
	  "{\"section\": \"chorus\", \"style\": \"brass band\", "
	  "\"against\": {\"previous\": [[0, 5]]}}]",
	  "already in force",      "the second entry repeats the first entry's tags" },
	{ "\"sections\": [{\"section\": \"verse\"}]",
	  "needs a \"style\"",     "an entry with no tags to change to" },
	{ "\"sections\": [{\"style\": \"brass band\"}]",
	  "needs a \"section\"",   "an entry that names no label" },
	{ "\"sections\": [{\"section\": \"\", \"style\": \"brass band\"}]",
	  "must be a label name",  "an empty label" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"\"}]",
	  "must be the tag string","empty tags" },
	{ "\"sections\": [{\"section\": \"verse\", \"nth\": 0, \"style\": \"brass band\"}]",
	  "must be an integer in [1", "nth below 1" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\", "
	  "\"lead_frames\": 251}]",
	  "must be an integer in [0", "a lead past the 250-frame ceiling" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\", "
	  "\"lead_frames\": -1}]",
	  "must be an integer in [0", "a negative lead" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\", \"frame\": 100}]",
	  "unknown key \"frame\"", "a guidance key inside a sections entry" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\", "
	  "\"against\": {\"bank\": [[0, 2]]}}]",
	  "unknown branch",        "a misspelt branch kind" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\", \"against\": {}}]",
	  "non-empty object",      "an empty against" },
	{ "\"sections\": []",
	  "non-empty list",        "an empty sections block" },
	{ "\"sections\": {\"section\": \"verse\", \"style\": \"brass band\"}",
	  "non-empty list",        "the block given as one entry" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\"}], "
	  KEEP_ABC ", \"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}",
	  nullptr,                 "sections beside a semantic_keep (the frames are the score's)" },

	// --- "negative_style", SPEC_NEGATIVE §2 --------------------------------
	{ "\"cfg_scale\": 3, \"negative_style\": \"children's song\"", nullptr,
	  "the worked example of SPEC_NEGATIVE §2" },
	{ "\"cot\": \"off\", \"negative_style\": \"children's song\"", nullptr,
	  "cot=off's 1.01 default counts as a cfg_scale" },
	{ "\"cfg_scale\": 0.5, \"negative_style\": \"children's song\"", nullptr,
	  "a cfg_scale below 1 carries a weight too (pulled towards the style)" },
	{ "\"negative_style\": null",                                     nullptr,
	  "null is today's blank branch" },
	{ KEEP_ABC ", \"cfg_scale\": 3, \"negative_style\": \"children's song\", "
	  "\"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}", nullptr,
	  "a negative branch born at step N" },
	{ "\"negative_style\": \"children's song\"",
	  "does nothing at cfg_scale 1", "no cfg_scale: the branch would weigh 0" },
	{ "\"cfg_scale\": 1.0, \"negative_style\": \"children's song\"",
	  "does nothing at cfg_scale 1", "an explicit cfg_scale of 1" },
	{ "\"cot\": \"off\", \"cfg_scale\": 1.0, \"negative_style\": \"children's song\"",
	  "does nothing at cfg_scale 1", "cot=off with its 1.01 turned off again" },
	{ "\"cfg_scale\": 3, \"negative_style\": \"\"",
	  "must be non-empty text", "an empty negative style" },
	{ "\"cfg_scale\": 3, \"negative_style\": \" \\n\\t \"",
	  "must be non-empty text", "whitespace only" },
	{ "\"cfg_scale\": 3, \"negative_style\": 7",
	  "\"negative_style\" must be a string", "a negative style that is not text" },
	{ "\"cfg_scale\": 3, \"negative_style\": [\"children's song\"]",
	  "\"negative_style\" must be a string", "a list of tags instead of the text" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[0, 2]]}}], "
	  "\"negative_style\": \"children's song\"",
	  "\"negative_style\" with \"guidance\" is not supported", "beside a guidance block" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\"}], "
	  "\"negative_style\": \"children's song\"",
	  "\"negative_style\" with \"sections\" is not supported", "beside a sections block" },
	{ "\"handover\": [{\"section\": \"verse\", \"nth\": 2, \"style\": \"brass band\"}], "
	  "\"negative_style\": \"children's song\"",
	  "\"negative_style\" with \"handover\" is not supported", "beside a handover" },
	{ "\"cfg_scale\": 3, \"negative_style\": \"children's song\", "
	  "\"abc_template\": \"X:1\\nK:C\\n%%yue2-gen bars=4\\n\"",
	  "not supported yet",     "a template is already out with cfg_scale" },

	// --- "negative_lyrics", SPEC_NEGATIVE §7.2 -----------------------------
	{ "\"cfg_scale\": 3, \"negative_style\": \"children's song\", \"negative_lyrics\": true",
	  nullptr,                 "the first example of SPEC_NEGATIVE §7.2" },
	{ "\"cfg_scale\": 3, \"negative_lyrics\": true", nullptr,
	  "no negative style: empty tags, the same lyrics" },
	{ "\"cot\": \"off\", \"negative_lyrics\": true", nullptr,
	  "cot=off's 1.01 default counts here too" },
	{ KEEP_ABC ", \"cfg_scale\": 3, \"negative_lyrics\": true, "
	  "\"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}", nullptr,
	  "a lyric-carrying negative branch born at step N" },
	{ "\"negative_lyrics\": false",                                   nullptr,
	  "false is stage 11 exactly, even with no cfg_scale" },
	{ "\"negative_lyrics\": null",                                    nullptr,
	  "null is absent" },
	{ "\"cfg_scale\": 3, \"negative_style\": \"children's song\", \"negative_lyrics\": false",
	  nullptr,                 "false beside a negative style is the stage-11 branch" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[0, 2]]}}], "
	  "\"negative_lyrics\": false",
	  nullptr,                 "false beside a guidance block changes nothing" },
	{ "\"negative_lyrics\": true",
	  "\"negative_lyrics\" does nothing at cfg_scale 1", "no cfg_scale: the branch would weigh 0" },
	{ "\"cfg_scale\": 1.0, \"negative_lyrics\": true",
	  "\"negative_lyrics\" does nothing at cfg_scale 1", "an explicit cfg_scale of 1" },
	{ "\"cot\": \"off\", \"cfg_scale\": 1.0, \"negative_lyrics\": true",
	  "\"negative_lyrics\" does nothing at cfg_scale 1", "cot=off with its 1.01 turned off again" },
	{ "\"cfg_scale\": 3, \"negative_lyrics\": \"true\"",
	  "\"negative_lyrics\" must be true, false or null", "a string that reads true" },
	{ "\"cfg_scale\": 3, \"negative_lyrics\": 1",
	  "\"negative_lyrics\" must be true, false or null", "a number for a flag" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[0, 2]]}}], "
	  "\"negative_lyrics\": true",
	  "\"negative_lyrics\" with \"guidance\" is not supported", "beside a guidance block" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\"}], "
	  "\"negative_lyrics\": true",
	  "\"negative_lyrics\" with \"sections\" is not supported", "beside a sections block" },
	{ "\"handover\": [{\"section\": \"verse\", \"nth\": 2, \"style\": \"brass band\"}], "
	  "\"negative_lyrics\": true",
	  "\"negative_lyrics\" with \"handover\" is not supported", "beside a handover" },

	// --- "cfg_score", SPEC_NEGATIVE §8.2 -----------------------------------
	{ "\"cfg_score\": 2, \"negative_style\": \"children's song\", \"negative_lyrics\": true, "
	  "\"cfg_scale\": 3",       nullptr, "the worked example of §8.2" },
	{ "\"cfg_score\": 2, \"negative_style\": \"children's song\", \"negative_lyrics\": true",
	  nullptr,                 "cfg_scale 1: the score is guided, the semantic phase is not" },
	{ "\"cfg_score\": 1.5, \"negative_lyrics\": true", nullptr,
	  "no negative style: empty tags, the same lyrics, cfg_scale 1" },
	{ "\"cfg_score\": 0.5, \"negative_lyrics\": true", nullptr,
	  "below 1 pulls the score towards the negative" },
	{ "\"cfg_score\": 20, \"negative_lyrics\": true", nullptr,  "the ceiling itself" },
	{ "\"cfg_score\": 1",                                          nullptr,
	  "1 is the unguided score phase, with no negative needed" },
	{ "\"cfg_score\": 1.0, \"abc\": \"X:1\\nK:C\\n\"",           nullptr,
	  "1 beside a given score changes nothing" },
	{ "\"cfg_score\": null, \"negative_style\": \"children's song\"",
	  "does nothing at cfg_scale 1 and cfg_score 1", "null is absent, so the negative weighs 0" },
	{ "\"cfg_score\": \"2\", \"negative_lyrics\": true",
	  "\"cfg_score\" must be a number", "a string for a scale" },
	{ "\"cfg_score\": [2], \"negative_lyrics\": true",
	  "\"cfg_score\" must be a number", "a list for a scale" },
	{ "\"cfg_score\": 0, \"negative_lyrics\": true",
	  "cfg_score must be finite and in (0, 20]", "zero" },
	{ "\"cfg_score\": -1, \"negative_lyrics\": true",
	  "cfg_score must be finite and in (0, 20]", "a negative scale" },
	{ "\"cfg_score\": 20.5, \"negative_lyrics\": true",
	  "cfg_score must be finite and in (0, 20]", "past the ceiling" },
	{ "\"cfg_score\": 2",
	  "\"cfg_score\" needs \"negative_lyrics\": true", "no negative at all" },
	{ "\"cfg_score\": 2, \"cfg_scale\": 3, \"negative_style\": \"children's song\"",
	  "\"cfg_score\" needs \"negative_lyrics\": true", "a negative without the lyrics" },
	{ "\"cfg_score\": 2, \"negative_style\": \"children's song\", \"negative_lyrics\": false, "
	  "\"cfg_scale\": 3",
	  "\"cfg_score\" needs \"negative_lyrics\": true", "an explicit false" },
	{ "\"cfg_score\": 2, \"negative_lyrics\": true, \"abc\": \"X:1\\nK:C\\n\"",
	  "\"cfg_score\" with \"abc\"", "a given score: no score phase" },
	{ "\"cfg_score\": 2, \"negative_lyrics\": true, "
	  "\"abc_template\": \"X:1\\nK:C\\n%%yue2-gen bars=4\\n\"",
	  "\"cfg_score\" with \"abc_template\" is not supported", "a score template" },
	{ "\"cfg_score\": 2, \"negative_lyrics\": true, \"cot\": \"off\"",
	  "\"cfg_score\" guides the score phase, and cot=off has none", "cot=off" },
	{ KEEP_ABC ", \"cfg_score\": 2, \"negative_lyrics\": true, "
	  "\"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}",
	  "\"cfg_score\" with \"semantic_keep\"", "kept codes sing a given score" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[0, 2]]}}], "
	  "\"cfg_score\": 2, \"negative_lyrics\": true",
	  "\"cfg_score\" with \"guidance\" is not supported", "beside a guidance block" },
	{ "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\"}], "
	  "\"cfg_score\": 2, \"negative_lyrics\": true",
	  "\"cfg_score\" with \"sections\" is not supported", "beside a sections block" },
	{ "\"handover\": [{\"section\": \"verse\", \"nth\": 2, \"style\": \"brass band\"}], "
	  "\"cfg_score\": 2, \"negative_lyrics\": true",
	  "\"cfg_score\" with \"handover\" is not supported", "beside a handover" },

	// --- "score_tempo", SPEC_NEGATIVE §10.2 ---------------------------------
	{ "\"score_tempo\": 90",                    nullptr, "the worked example of §10.2" },
	{ "\"score_tempo\": 92.5",                  nullptr, "a tempo need not be whole" },
	{ "\"score_tempo\": 20",                    nullptr, "the floor itself" },
	{ "\"score_tempo\": 300",                   nullptr, "the ceiling itself" },
	{ "\"score_tempo\": null",                  nullptr, "null is absent" },
	{ "\"score_tempo\": 140, \"cfg_score\": 2, \"negative_lyrics\": true", nullptr,
	  "with a guided score phase" },
	{ "\"score_tempo\": 60, \"cot\": \"melody\"", nullptr, "cot=melody writes a header too" },
	{ "\"score_tempo\": \"90\"",
	  "\"score_tempo\" must be a number or null", "a string for a tempo" },
	{ "\"score_tempo\": true",
	  "\"score_tempo\" must be a number or null", "a flag for a tempo" },
	{ "\"score_tempo\": 0",
	  "score_tempo must be in [20, 300] quarter notes per minute", "zero is not absent" },
	{ "\"score_tempo\": 19.9",
	  "score_tempo must be in [20, 300] quarter notes per minute", "under the floor" },
	{ "\"score_tempo\": 301",
	  "score_tempo must be in [20, 300] quarter notes per minute", "past the ceiling" },
	{ "\"score_tempo\": 90, \"abc\": \"X:1\\nK:C\\n\"",
	  "\"score_tempo\" with \"abc\"", "a given score has its own Q:" },
	{ "\"score_tempo\": 90, "
	  "\"abc_template\": \"X:1\\nK:C\\n%%yue2-gen bars=4\\n\"",
	  "\"score_tempo\" with \"abc_template\"", "a template gives the header" },
	{ "\"score_tempo\": 90, \"cot\": \"off\"",
	  "\"score_tempo\" forces the score's Q: line, and cot=off writes no score", "cot=off" },
	{ KEEP_ABC ", \"score_tempo\": 90, "
	  "\"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}",
	  "\"score_tempo\" with \"semantic_keep\"", "kept codes sing a given score" },
	{ "\"handover\": [{\"section\": \"verse\", \"nth\": 2, \"style\": \"brass band\"}], "
	  "\"score_tempo\": 90",
	  "\"score_tempo\" with \"handover\"", "a handover reuses its base take's score" },

	// --- "score_key", SPEC_NEGATIVE §11 -------------------------------------
	{ "\"score_key\": \"Gm\"",                 nullptr, "a minor key" },
	{ "\"score_key\": \"Eb\"",                 nullptr, "a flat major key" },
	{ "\"score_key\": \"D#m\"",                nullptr, "six sharps, as the planner writes it" },
	{ "\"score_key\": \"C#\"",                 nullptr, "seven sharps" },
	{ "\"score_key\": \"Abm\"",                nullptr, "seven flats" },
	{ "\"score_key\": null",                   nullptr, "null is absent" },
	{ "\"score_key\": \"Gm\", \"score_tempo\": 90, \"cfg_score\": 2, \"negative_lyrics\": true", nullptr,
	  "with a forced tempo and a guided score phase" },
	{ "\"score_key\": \"\"",         "\"score_key\" must be a key", "empty is not absent" },
	{ "\"score_key\": 3",            "\"score_key\" must be a key", "a number for a key" },
	{ "\"score_key\": \"H\"",        "\"score_key\" must be a key", "no such tonic" },
	{ "\"score_key\": \"gm\"",       "\"score_key\" must be a key", "a lower-case tonic" },
	{ "\"score_key\": \"G minor\"",  "\"score_key\" must be a key", "not the planner's spelling" },
	{ "\"score_key\": \"Gm\\nK:C\"", "\"score_key\" must be a key", "a newline does not get in" },
	{ "\"score_key\": \"G#\"",       "\"score_key\" must be a key", "eight sharps" },
	{ "\"score_key\": \"Dbm\"",      "\"score_key\" must be a key", "eight flats" },
	{ "\"score_key\": \"Gm\", \"abc\": \"X:1\\nK:C\\n\"",
	  "\"score_key\" with \"abc\"", "a given score has its own K:" },
	{ "\"score_key\": \"Gm\", "
	  "\"abc_template\": \"X:1\\nK:C\\n%%yue2-gen bars=4\\n\"",
	  "\"score_key\" with \"abc_template\"", "a template gives the header" },
	{ "\"score_key\": \"Gm\", \"cot\": \"off\"",
	  "\"score_key\" forces the score's K: line, and cot=off writes no score", "cot=off" },
	{ KEEP_ABC ", \"score_key\": \"Gm\", "
	  "\"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}",
	  "\"score_key\" with \"semantic_keep\"", "kept codes sing a given score" },
	{ "\"handover\": [{\"section\": \"verse\", \"nth\": 2, \"style\": \"brass band\"}], "
	  "\"score_key\": \"Gm\"",
	  "\"score_key\" with \"handover\"", "a handover reuses its base take's score" },

	// --- "ace", SPEC_ACE §2 -------------------------------------------------
	{ "\"ace\": {}",                           nullptr, "every default" },
	{ "\"ace\": null",                         nullptr, "null is absent" },
	{ "\"ace\": {\"caption\": \"a\", \"lyrics\": \"b\", \"plan\": \"bpm: 90\", \"language\": \"en\", "
	  "\"seed\": 2, \"rewrite_caption\": false, "
	  "\"score_sampling\": {\"temperature\": 0.9, \"top_k\": 20, \"top_p\": 1}}", nullptr, "every key" },
	{ "\"writers\": null",                     nullptr, "null is absent" },
	{ "\"writers\": [{\"score\": \"ace\"}, {\"section\": \"verse\", \"score\": \"yue2\"}, "
	  "{\"section\": \"bridge\", \"score\": \"ace\"}, {\"section\": \"*\", \"score\": \"yue2\"}, "
	  "{\"section\": \"chorus\", \"nth\": 3, \"score\": \"ace\", \"semantic\": \"yue2\"}]", nullptr, "every form" },
	{ "\"writers\": [{\"section\": \"bridge\", \"score\": \"ace\"}], \"score_key\": \"Gm\", \"score_tempo\": 90, "
	  "\"score_temperature\": 0.5, \"cfg_scale\": 2", nullptr, "with a forced header and a guided render" },
	{ "\"writers\": [{\"score\": \"ace\"}], "
	  "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\"}]", nullptr, "beside sections" },
	{ "\"writers\": \"ace\"",               "\"writers\": must be a non-empty list of entries, or an object", "a name" },
	{ "\"writers\": {\"score\": {\"intro\": \"ace\", \"*\": \"yue2\"}, \"semantic\": {\"intro\": \"yue2\", \"verse\": \"ace\", "
	  "\"bridge 2\": {\"by\": \"ace\", \"lead_frames\": 0}}}", nullptr, "a cast" },
	{ "\"writers\": {\"semantic\": {\"verse\": \"ace\"}}, \"sections\": [{\"section\": \"verse\", \"style\": \"loud\"}]", nullptr, "a cast beside sections" },
	{ KEEP_ABC ", \"writers\": {\"semantic\": {\"verse\": \"ace\"}}", nullptr, "a cast at a given score" },
	{ KEEP_ABC ", \"writers\": [{\"section\": \"verse\", \"semantic\": \"ace\"}]", nullptr, "a list at a given score" },
	{ KEEP_ABC ", \"writers\": {\"score\": {}, \"semantic\": {\"verse\": \"ace\"}}", "is not supported with \"abc\" and a \"score\"", "a cast that writes a given score" },
	{ "\"writers\": {}",                     "\"writers\": needs a \"score\" or a \"semantic\"", "an empty cast" },
	{ "\"writers\": {\"verse\": \"ace\"}",   "\"writers\": unknown key \"verse\" (score, semantic)", "a cast without a phase" },
	{ "\"writers\": {\"score\": \"ace\"}",   "\"score\" must be an object", "a phase for one writer" },
	{ "\"writers\": {\"score\": {\"\": \"ace\"}}", "a key is a label name", "a key of no name" },
	{ "\"writers\": {\"score\": {\"verse\": \"suno\"}}", "\"score\", \"verse\" must be \"yue2\" or \"ace\"", "a cast's third writer" },
	{ "\"writers\": {\"score\": {\"verse\": {\"by\": \"ace\"}}}", "\"score\", \"verse\" must be \"yue2\" or \"ace\"", "a score's lead" },
	{ "\"writers\": {\"score\": {\"intro\": \"ace\", \"*\": {\"vocal\": \"yue2\", \"ins\": \"ace\"}}}", nullptr, "a split by voice" },
	{ "\"writers\": {\"score\": {\"intro\": \"ace\", \"*\": {\"ins\": \"ace\", \"vocal\": \"yue2\"}}}", nullptr, "a split by voice, fields in the other order" },
	{ "\"writers\": {\"score\": {\"*\": {\"vocal\": \"ace\", \"ins\": \"yue2\"}}}", "or { \"vocal\": \"yue2\", \"ins\": \"ace\" }", "the split the other way" },
	{ "\"writers\": {\"score\": {\"*\": {\"ins\": \"ace\"}}}", "or { \"vocal\": \"yue2\", \"ins\": \"ace\" }", "half a split" },
	{ "\"writers\": {\"semantic\": {\"*\": {\"vocal\": \"yue2\", \"ins\": \"ace\"}}}", "unknown key", "a split of the codes" },
	{ "\"writers\": {\"semantic\": {\"verse\": {\"lead_frames\": 9}}}", "\"by\" must be", "a lead of nobody's" },
	{ "\"writers\": {\"semantic\": {\"verse\": {\"by\": \"ace\", \"lead_frames\": 251}}}", "\"lead_frames\" must be an integer in [0, 250]", "a cast's lead" },
	{ "\"writers\": {\"semantic\": {\"verse\": {\"by\": \"ace\", \"frame\": 251}}}", "unknown key \"frame\" (by, lead_frames)", "a cast's frame" },
	{ "\"writers\": {\"semantic\": {\"verse\": \"ace\"}}, \"cfg_scale\": 2", "is not supported with a \"cfg_scale\"", "a guided cast" },
	{ "\"writers\": []",                     "\"writers\": must be a non-empty list", "no entries" },
	{ "\"writers\": [\"ace\"]",              "entry 1 is not an object", "a bare name" },
	{ "\"writers\": [{\"section\": \"verse\"}]", "entry 1 needs a \"score\" or a \"semantic\"", "no writer" },
	{ "\"writers\": [{\"score\": \"suno\"}]",  "\"score\" must be \"yue2\" or \"ace\"", "a third writer" },
	{ "\"writers\": [{\"score\": null}]",      "\"score\" must be \"yue2\" or \"ace\"", "null for a writer" },
	{ "\"writers\": [{\"score\": \"ace\", \"semantic\": \"ace\"}, {\"section\": \"verse\", \"score\": \"yue2\"}, "
	  "{\"section\": \"bridge\", \"semantic\": \"ace\", \"frame\": 2000}, "
	  "{\"section\": \"*\", \"semantic\": \"yue2\", \"lead_frames\": 0}]", nullptr, "every form of the codes" },
	{ "\"writers\": [{\"score\": \"ace\", \"semantic\": \"ace\"}], "
	  "\"sections\": [{\"section\": \"verse\", \"style\": \"brass band\"}]", nullptr, "ACE's codes beside sections" },
	{ "\"writers\": [{\"semantic\": \"suno\"}]", "\"semantic\" must be \"yue2\" or \"ace\"", "a third player" },
	{ "\"writers\": [{\"section\": \"verse\", \"semantic\": \"ace\", \"frame\": 0}]", "\"frame\" must be an integer in [1", "frame 0" },
	{ "\"writers\": [{\"section\": \"verse\", \"semantic\": \"ace\", \"lead_frames\": 251}]",
	  "\"lead_frames\" must be an integer in [0, 250]", "a long lead" },
	{ "\"writers\": [{\"semantic\": \"ace\", \"frame\": 9}]", "they need a \"section\" and a \"semantic\"", "a frame of the start" },
	{ "\"writers\": [{\"section\": \"verse\", \"score\": \"ace\", \"frame\": 9}]",
	  "they need a \"section\" and a \"semantic\"", "a frame of the score" },
	{ "\"writers\": [{\"section\": \"verse\", \"semantic\": \"ace\", \"frame\": 9, \"lead_frames\": 9}]", "one of them", "both" },
	{ "\"writers\": [{\"section\": \"verse\", \"semantic\": \"ace\", \"frame\": 900}, {\"section\": \"*\", \"score\": \"ace\"}, "
	  "{\"section\": \"bridge\", \"semantic\": \"yue2\", \"frame\": 900}]", "entry 3: frame 900 is not behind entry 1's 900",
	  "frames out of order" },
	{ "\"writers\": [{\"semantic\": \"ace\"}], \"cfg_scale\": 2", "is not supported with a \"cfg_scale\"", "a guided render" },
	{ "\"writers\": [{\"semantic\": \"ace\"}], \"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[0, 1.0]]}}]",
	  "is not supported with \"guidance\"", "a guidance block" },
	{ "\"writers\": [{\"score\": \"ace\", \"form\": 1}]", "entry 1: unknown key \"form\"", "an unknown key" },
	{ "\"writers\": [{\"score\": \"ace\"}, {\"score\": \"yue2\"}]", "entry 2 needs a \"section\"", "a second start" },
	{ "\"writers\": [{\"nth\": 2, \"score\": \"ace\"}]", "entry 1 needs a \"section\"", "nth of nothing" },
	{ "\"writers\": [{\"section\": \"*\", \"nth\": 2, \"score\": \"ace\"}]", "has no \"nth\"", "nth of any" },
	{ "\"writers\": [{\"section\": \"verse\", \"nth\": 0, \"score\": \"ace\"}]", "\"nth\" must be an integer", "nth 0" },
	{ "\"writers\": [{\"section\": \"verse\", \"nth\": 2, \"score\": \"ace\"}, "
	  "{\"section\": \"verse\", \"score\": \"yue2\"}]", "entry 2: % verse 1 cannot come after", "out of order" },
	{ KEEP_ABC ", \"writers\": [{\"score\": \"ace\"}]", "\"writers\" is not supported with \"abc\"", "a given score" },
	{ KEEP_ABC ", \"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}, \"writers\": {\"semantic\": {\"*\": \"ace\"}}",
	  nullptr, "ACE behind kept codes" },
	{ "\"abc_template\": \"X:1\\nK:C\\n%%yue2-continue\\n\", \"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}, "
	  "\"writers\": {\"semantic\": {\"*\": \"ace\"}}", nullptr, "ACE behind kept codes, at a score that is written on" },
	{ KEEP_ABC ", \"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}, \"sections\": [{\"section\": \"verse\", \"style\": \"brass band\"}], "
	  "\"writers\": {\"semantic\": {\"*\": \"ace\"}}", "\"writers\" is not supported with \"semantic_keep\" and \"sections\"", "kept codes and sections" },
	{ "\"abc_template\": \"X:1\\nK:C\\n%%yue2-gen bars=4\\n\", \"writers\": [{\"score\": \"ace\"}]",
	  "that does not end in %%yue2-continue", "a template with nothing left to write" },
	{ "\"abc_template\": \"X:1\\nK:C\\n%%yue2-continue\\n\", \"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}, "
	  "\"writers\": {\"score\": {\"*\": \"ace\"}}", nullptr, "ACE writes a given opening on, YuE2 sings behind kept codes" },
	{ "\"abc_template\": \"X:1\\nK:C\\n%%ace-continue\\n\", \"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}",
	  nullptr, "%%ace-continue says the same" },
	{ "\"abc_template\": \"X:1\\nK:C\\n%%ace-continue\\n\", \"writers\": {\"semantic\": {\"verse\": \"ace\"}}", nullptr, "%%ace-continue and a cast of the codes" },
	{ "\"abc_template\": \"X:1\\nK:C\\n%%ace-continue\\n\", \"writers\": {\"score\": {\"*\": \"yue2\"}}", "which gives all of the rest to ACE", "two say who goes on" },
	{ "\"abc_template\": \"X:1\\nK:C\\n%%ace-continue\\nz|\\n\"", "%%ace-continue must be the template's last line", "bars behind it" },
	{ "\"abc_template\": \"X:1\\nK:C\\n%%ace-continue\\n\", \"cot\": \"melody\"", "\"writers\" is not supported with \"cot\"", "ACE writes both voices" },
	{ "\"cfg_score\": 2, \"negative_lyrics\": true, \"writers\": [{\"score\": \"ace\"}]",
	  "\"writers\" is not supported with \"cfg_score\"", "a guided score" },
	{ "\"handover\": [{\"section\": \"verse\", \"nth\": 2, \"style\": \"brass band\"}], "
	  "\"writers\": [{\"score\": \"ace\"}]", "\"writers\" is not supported with \"handover\"", "a handover" },
	{ "\"cot\": \"melody\", \"writers\": [{\"score\": \"ace\"}]",
	  "\"writers\" is not supported with \"cot\"", "cot=melody" },
	{ "\"ace\": []",                           "\"ace\": must be an object", "a list" },
	{ "\"ace\": {\"captoin\": \"a\"}",         "unknown key \"captoin\"", "a misspelt key" },
	{ "\"ace\": {\"lyrics\": 3}",              "\"lyrics\" must be a string", "lyrics that are not text" },
	{ "\"ace\": {\"plan\": \" \\n\"}",         "\"plan\" requires nonempty text", "an empty plan" },
	{ "\"ace\": {\"language\": \"English\"}",  "\"language\" must be the code", "a name for a code" },
	{ "\"ace\": {\"seed\": -1}",               "\"seed\" must be a non-negative integer", "a negative seed" },
	{ "\"ace\": {\"seed\": 9223372036854775808}", "\"seed\" must be a non-negative integer", "a seed of 2**63" },
	{ "\"ace\": {\"rewrite_caption\": 0}",     "must be true or false", "a number for a switch" },
	{ "\"ace\": {\"score_sampling\": {\"temperature\": 0}}", "\"temperature\" must be a number in", "greedy" },
	{ "\"ace\": {\"score_sampling\": {\"top_k\": 2.5}}",     "\"top_k\" must be an integer in", "a fraction" },
	{ "\"ace\": {\"score_sampling\": {\"top_p\": 1.1}}",     "\"top_p\" must be a number in", "top_p above 1" },
	{ "\"ace\": {\"score_sampling\": {\"min_p\": 0.1}}",     "unknown key \"min_p\"", "an unknown recipe key" },

	// --- "score_temperature", SPEC_NEGATIVE §12 -----------------------------
	{ "\"score_temperature\": 0.95",          nullptr, "a hotter score phase" },
	{ "\"score_temperature\": 2",             nullptr, "the upper bound" },
	{ "\"score_temperature\": null",          nullptr, "null is absent" },
	{ "\"score_temperature\": 0.9, \"score_key\": \"Gm\", \"score_tempo\": 90, \"cfg_score\": 2, "
	  "\"negative_lyrics\": true", nullptr, "with every other score option" },
	{ "\"score_temperature\": 0.9, "
	  "\"abc_template\": \"X:1\\nK:C\\n%%yue2-continue\\n\"", nullptr, "a continued score is sampled" },
	{ "\"score_temperature\": 0",    "\"score_temperature\" must be a number above 0", "0 is --greedy" },
	{ "\"score_temperature\": -1",   "\"score_temperature\" must be a number above 0", "negative" },
	{ "\"score_temperature\": 2.1",  "\"score_temperature\" must be a number above 0", "too hot" },
	{ "\"score_temperature\": \"1\"", "\"score_temperature\" must be a number above 0", "a string" },
	{ "\"score_temperature\": 0.9, \"abc\": \"X:1\\nK:C\\n\"",
	  "\"score_temperature\" with \"abc\"", "a given score is not sampled" },
	{ "\"score_temperature\": 0.9, \"cot\": \"off\"",
	  "\"score_temperature\" is the score phase's", "cot=off" },
	{ "\"handover\": [{\"section\": \"verse\", \"nth\": 2, \"style\": \"brass band\"}], "
	  "\"score_temperature\": 0.9",
	  "\"score_temperature\" with \"handover\"", "a handover reuses its base take's score" },
};

void run_requests()
{
	for (size_t i = 0; i < sizeof(REQUEST_CASES) / sizeof(REQUEST_CASES[0]); i++)
	{
		const RequestCase & c    = REQUEST_CASES[i];
		const std::string   what = strf("request(case %zu)", i + 1);
		Request             req;
		std::string         err;
		try
		{
			err = parse_request_json(json::parse(request_with(c.extra)), "R", req);
		}
		catch (const std::exception & e)
		{
			check(false, what.c_str(), e.what(), "valid JSON in the case itself");
			continue;
		}
		if (err.empty())
		{
			err = validate_request(req);
		}

		if (c.err == nullptr)
		{
			check(err.empty(), what.c_str(), err.empty() ? "accepted" : err, strf("accepted (%s)", c.why));
			continue;
		}
		check(err.find(c.err) != std::string::npos, what.c_str(),
		      err.empty() ? "accepted" : err, strf("an error containing \"%s\" (%s)", c.err, c.why));
	}
}

// ------------------------------------------------------- --draft's guard ---
// SPEC_DRAFT §1: every request and flag a draft head cannot speculate for is an
// error, and the ones it can are not.

const RequestCase DRAFT_CASES[] =
{
	{ "",                                              nullptr, "an unguided song" },
	{ "\"cfg_scale\": 1.0",                            nullptr, "cfg_scale 1 is unguided" },
	{ "\"cot\": \"off\", \"cfg_scale\": 1.0",          nullptr, "cot=off with cfg_scale 1" },
	{ "\"abc_template\": \"X:1\\nK:C\\n%%yue2-gen bars=4\\n\"", nullptr, "a score template" },
	{ "\"sections\": [{\"section\": \"Chorus\", \"style\": \"brass band\"}]", nullptr,
	  "a plain-swap sections block" },
	{ "\"cfg_scale\": 3",                              "does not support guidance", "cfg_scale" },
	{ "\"cot\": \"off\"",                              "does not support guidance",
	  "cot=off alone defaults to cfg_scale 1.01" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[0, 2]]}}]",
	  "does not support guidance", "a guidance block" },
	{ "\"cfg_score\": 1.5, \"negative_lyrics\": true", "does not support guidance", "cfg_score" },
	{ "\"sections\": [{\"section\": \"Chorus\", \"style\": \"brass band\", "
	  "\"against\": {\"previous\": [[0, 5]]}}]",       "does not support guidance",
	  "sections with an against" },
	{ KEEP_ABC ", \"semantic_keep\": {\"file\": \"r/semantic.npy\", \"frames\": 100}",
	  "does not support \"semantic_keep\"", "semantic_keep" },
	{ KEEP_ABC ", \"handover\": [{\"section\": \"chorus\"}]",
	  "does not support \"handover\"", "handover" },
};

struct DraftFlagCase
{
	bool         greedy;
	bool         verify;
	bool         prefix_only;
	int          parallel;
	const char * err;
};

const DraftFlagCase DRAFT_FLAG_CASES[] =
{
	{ false, false, false, 1, nullptr },
	{ true,  false, false, 1, "--greedy" },
	{ false, true,  false, 1, "--verify-sampler" },
	{ false, false, true,  1, "--prefix-only" },
	{ false, false, false, 2, "--parallel 1" },
};

void run_draft_guard()
{
	for (size_t i = 0; i < sizeof(DRAFT_CASES) / sizeof(DRAFT_CASES[0]); i++)
	{
		const RequestCase & c    = DRAFT_CASES[i];
		const std::string   what = strf("draft request(case %zu)", i + 1);
		Request             req;
		std::string         err = parse_request_json(json::parse(request_with(c.extra)), "R", req);
		if (err.empty())
		{
			err = validate_request(req);
		}
		if (!err.empty())
		{
			check(false, what.c_str(), err, strf("a valid request (%s)", c.why));
			continue;
		}
		err = draft_request_error(req);
		if (c.err == nullptr)
		{
			check(err.empty(), what.c_str(), err.empty() ? "accepted" : err, strf("accepted (%s)", c.why));
			continue;
		}
		check(err.find(c.err) != std::string::npos, what.c_str(),
		      err.empty() ? "accepted" : err, strf("an error containing \"%s\" (%s)", c.err, c.why));
	}
	for (size_t i = 0; i < sizeof(DRAFT_FLAG_CASES) / sizeof(DRAFT_FLAG_CASES[0]); i++)
	{
		const DraftFlagCase & c    = DRAFT_FLAG_CASES[i];
		const std::string     what = strf("draft flags(case %zu)", i + 1);
		const std::string     err  = draft_params_error(c.greedy, c.verify, c.prefix_only, c.parallel);
		if (c.err == nullptr)
		{
			check(err.empty(), what.c_str(), err.empty() ? "accepted" : err, "accepted");
			continue;
		}
		check(err.find(c.err) != std::string::npos, what.c_str(),
		      err.empty() ? "accepted" : err, strf("an error containing \"%s\"", c.err));
	}
}

// ------------------------------------------------------------ the plan ------

struct PlanCase
{
	const char * extra;
	size_t       entries;
	double       weight0;   // the blank weight at frame 0, when there is one
	double       scalar;    // what request.json records as cfg_scale
	const char * why;
};

const PlanCase PLAN_CASES[] =
{
	{ "",                       0, 0,    1.0,  "no guidance: no branch, no plan" },
	{ "\"cfg_scale\": 1.0",     0, 0,    1.0,  "cfg_scale 1 is the unguided path" },
	{ "\"cfg_scale\": 3",       1, 2,    3.0,  "cfg_scale c is the blank branch at c - 1" },
	{ "\"cot\": \"off\"",       1, 0.01, 1.01, "cot=off defaults to 1.01, as the reference does" },
	{ "\"cot\": \"off\", \"cfg_scale\": 1.0", 0, 0, 1.0,
	  "and asking for 1.0 turns it off again" },
	{ "\"guidance\": [{\"frame\": 0, \"against\": {\"blank\": [[0, 2]]}}]", 1, 2, 1.0,
	  "a guidance block leaves cfg_scale at 1" },
	{ "\"cfg_scale\": 3, \"negative_style\": \"children's song\"", 1, 2, 3.0,
	  "a negative style changes the branch's prefix, not its plan" },
	{ "\"cot\": \"off\", \"negative_style\": \"children's song\"", 1, 0.01, 1.01,
	  "and rides cot=off's 1.01 the same way" },
	{ "\"cfg_scale\": 3, \"negative_lyrics\": true", 1, 2, 3.0,
	  "negative_lyrics changes the branch's prefix, not its plan" },
	{ "\"negative_lyrics\": false", 0, 0, 1.0,
	  "and false alone asks for no branch at all" },
	{ "\"cfg_score\": 2, \"negative_lyrics\": true, \"cfg_scale\": 3", 1, 2, 3.0,
	  "cfg_score leaves the semantic plan as cfg_scale's" },
};

void run_plans()
{
	for (size_t i = 0; i < sizeof(PLAN_CASES) / sizeof(PLAN_CASES[0]); i++)
	{
		const PlanCase &  c    = PLAN_CASES[i];
		const std::string what = strf("guidance_plan(case %zu)", i + 1);
		Request           req;
		std::string       err  = parse_request_json(json::parse(request_with(c.extra)), "R", req);
		if (err.empty())
		{
			err = validate_request(req);
		}
		if (!err.empty())
		{
			check(false, what.c_str(), err, "an accepted request");
			continue;
		}

		const std::vector<GuidanceEntry> plan   = guidance_plan(req);
		const double                     scalar = req.has_guidance ? 1.0 : cfg_scalar(req);
		if (plan.size() != c.entries)
		{
			check(false, what.c_str(), strf("%zu entries", plan.size()),
			      strf("%zu (%s)", c.entries, c.why));
			continue;
		}
		const double w = plan.empty() ? 0 : curve_at(plan[0].curve[BRANCH_BLANK], 0);
		check(std::fabs(w - c.weight0) < 1e-9 && std::fabs(scalar - c.scalar) < 1e-9,
		      what.c_str(), strf("weight %g, cfg_scale %g", w, scalar),
		      strf("weight %g, cfg_scale %g (%s)", c.weight0, c.scalar, c.why));
		check(is_guided(req) == (c.entries > 0), what.c_str(),
		      is_guided(req) ? "guided" : "unguided",
		      strf("%s (%s)", c.entries > 0 ? "guided" : "unguided", c.why));
	}
}

// ------------------------------------------------- the negative prefix text ---

// SPEC_NEGATIVE §3: the negative branch is the positive recipe with the tags
// swapped and the lyrics empty; everything else (cot, score) is the request's.
// The tokens need the vocab, so the model-side half is in STATUS_NEGATIVE.md.
// An accepted request built from `extra`, or false with the failure counted.
bool accepted_request(const char * what, const std::string & extra, Request & req)
{
	std::string err = parse_request_json(json::parse(request_with(extra)), "R", req);
	if (err.empty())
	{
		err = validate_request(req);
	}
	if (!err.empty())
	{
		check(false, what, err, "an accepted request");
		return false;
	}
	return true;
}

void run_negative()
{
	Request req;
	if (accepted_request("negative_request", "\"cfg_scale\": 3, \"cot\": \"melody\", "
	                     "\"negative_style\": \"children's song\"", req))
	{
		const Request     neg  = negative_request(req);
		const std::string want = std::string(instruction("melody")) +
		                         "\n[Tags]\nchildren's song\n[Lyrics]\n\n";
		check(neg.text() == want, "negative_request text", neg.text(), want);
		check(neg.cot == req.cot && neg.cfg_scale == req.cfg_scale && req.lyrics != "" &&
		      req.style == "slow waltz, upright bass", "negative_request copy",
		      "cot " + neg.cot + ", style " + req.style, "the request itself untouched");
		check(negative_label(req) == "negative style \"children's song\"", "negative_label(style)",
		      negative_label(req), "the stage-11 wording");
	}

	// SPEC_NEGATIVE §7.2: "negative_lyrics" keeps the song's lyrics, so the text
	// is the positive one with the tags swapped...
	Request lyr;
	if (accepted_request("negative_request(lyrics)", "\"cfg_scale\": 3, \"cot\": \"melody\", "
	                     "\"negative_style\": \"children's song\", \"negative_lyrics\": true", lyr))
	{
		const std::string want = std::string(instruction("melody")) +
		                         "\n[Tags]\nchildren's song\n[Lyrics]\n[Verse]\nrain on the tin\n\n";
		check(negative_request(lyr).text() == want, "negative_request text(lyrics)",
		      negative_request(lyr).text(), want);
		check(lyr.replaces_blank(), "replaces_blank(lyrics)", "blank", "a negative branch");
		check(negative_label(lyr) == "negative style \"children's song\" with the song's lyrics",
		      "negative_label(lyrics)", negative_label(lyr), "the style, with the lyrics");
	}

	// ... with no negative style, empty tags — still the whole text() recipe,
	// not the blank's bare instruction ...
	Request tags;
	if (accepted_request("negative_request(no style)", "\"cfg_scale\": 3, \"negative_lyrics\": true", tags))
	{
		const std::string want = std::string(instruction("full")) +
		                         "\n[Tags]\n\n[Lyrics]\n[Verse]\nrain on the tin\n\n";
		check(negative_request(tags).text() == want, "negative_request text(no style)",
		      negative_request(tags).text(), want);
		check(negative_label(tags) == "an empty style with the song's lyrics",
		      "negative_label(no style)", negative_label(tags), "an empty style");
	}

	// ... and with the song's own style as the negative, it is the song itself
	// (SPEC_NEGATIVE §7.4 item 2's model-side check rests on this).
	Request self;
	if (accepted_request("negative_request(self)", "\"cfg_scale\": 3, \"negative_style\": "
	                     "\"slow waltz, upright bass\", \"negative_lyrics\": true", self))
	{
		check(negative_request(self).text() == self.text(), "negative_request text(self)",
		      negative_request(self).text(), self.text());
	}

	// SPEC_NEGATIVE §8.2: at cfg_scale 1 a cfg_score song has no semantic plan,
	// yet it is guided — the score phase has a branch — so it runs at
	// --parallel 1 and the context is sized for the branch.
	Request score;
	if (accepted_request("cfg_score(cfg_scale 1)", "\"cfg_score\": 2, \"negative_lyrics\": true", score))
	{
		check(score_guided(score) && is_guided(score) && guidance_plan(score).empty(),
		      "cfg_score(cfg_scale 1)", strf("score %d, guided %d, plan %zu",
		      (int) score_guided(score), (int) is_guided(score), guidance_plan(score).size()),
		      "score 1, guided 1, plan 0");
	}
	Request unscored;
	if (accepted_request("cfg_score(1)", "\"cfg_score\": 1", unscored))
	{
		check(!score_guided(unscored) && !is_guided(unscored), "cfg_score(1)",
		      is_guided(unscored) ? "guided" : "unguided", "unguided");
	}

	// false, or absent, is stage 11: no branch of its own without a style.
	Request off;
	if (accepted_request("negative_lyrics(false)", "\"cfg_scale\": 3, \"negative_lyrics\": false", off))
	{
		check(!off.replaces_blank(), "replaces_blank(false)",
		      off.replaces_blank() ? "a negative branch" : "blank", "blank");
	}
}

// --------------------------------------------------------------- the ace job ---

// SPEC_ACE §2: what ACE is asked defaults to the request's own fields.
void run_ace()
{
	Request req;
	AceJob  job;
	if (accepted_request("ace_job(defaults)", "\"seed\": 7, \"score_key\": \"Gm\", \"score_tempo\": 90", req))
	{
		const std::string err = ace_job(req, job);
		check(err.empty() && job.caption == req.style && job.lyrics == req.lyrics && job.seed == 7 &&
		      job.key == "Gm" && job.tempo == 90 && job.rewrite_caption && job.plan.empty() && job.language.empty(),
		      "ace_job(defaults)", err + job.caption, "the request's own fields");
	}
	Request own;
	if (accepted_request("ace_job(own)", "\"seed\": 7, \"ace\": {\"caption\": \"a\", \"lyrics\": \"b\", \"seed\": 9, "
	                     "\"rewrite_caption\": false, \"score_sampling\": {\"top_k\": 20}}", own))
	{
		const std::string err = ace_job(own, job);
		check(err.empty() && job.caption == "a" && job.lyrics == "b" && job.seed == 9 && !job.rewrite_caption &&
		      job.score.top_k == 20 && job.score.temperature == 0.7 && job.key.empty() && job.tempo == 0,
		      "ace_job(own)", err + job.caption, "the ace block's");
	}
}

// ----------------------------------------------------------- the writers' turns ---

// SPEC_ACE §2, "A cast by section name".
WriterCast cast_of(const char * writers)
{
	WriterCast        cast;
	const std::string err = parse_cast(json::parse(writers), cast);
	check(err.empty(), "parse_cast", err, "");
	return cast;
}

void run_cast()
{
	// The keys against each other, whatever their order.
	WriterCast keys = cast_of("{\"semantic\": {\"*\": \"ace\", \"verse\": \"yue2\", \"verse 2\": \"ace\", \"pre chorus 2\": \"yue2\"}}");
	const struct { const char * section; int nth; const char * key; } finds[] = {
		{ "verse", 1, "verse" }, { "verse", 2, "verse 2" }, { "verse", 22, "verse" }, { "outro", 1, "*" },
		{ "pre chorus", 2, "pre chorus 2" }, { "pre chorus 2", 1, "pre chorus 2" }, { "Verse", 1, "*" },
	};
	for (const auto & f : finds)
	{
		const CastKey * key = cast_find(keys.semantic, f.section, f.nth);
		check(key != nullptr && key->name == f.key, strf("cast_find(%s, %d)", f.section, f.nth).c_str(), key ? key->name : "none", f.key);
	}
	check(cast_find(keys.score, "verse", 1) == nullptr && !cast_opens(keys, keys.score) && cast_opens(keys, keys.semantic) &&
	      !cast_opens(WriterCast(), keys.semantic), "cast_opens", "", "");

	// 4/4 at 120: a bar is 50 frames. A section of `bars` bars, sung throughout.
	const std::string head = "X:1\nM:4/4\nL:1/4\nQ:1/4=120\nK:C\n";
	const auto        part = [](const char * label, int bars)
	{
		std::string line;
		for (int i = 0; i < bars; i++) { line += "c4|"; }
		return bars == 0 ? strf("%% %s\n", label)
		                 : strf("%% %s\nV: Vocal\n%s\nV: Ins\nZ%d|\n", label, line.c_str(), bars);
	};
	const std::string song = head + part("intro", 2) + part("verse", 4) + part("chorus", 4) + part("interlude", 1) +
		part("verse", 4) + part("chorus", 4) + part("bridge", 2) + part("chorus", 4) + part("outro", 1);
	const std::string odd = head + part("verse", 1) + part("fill", 1) + part("verse", 0) + part("chorus", 1) + part("fill", 2);
	const struct { const char * name; const std::string & score; const char * writers; std::string score_turns, code_turns, notes; } cases[] = {
		{ "the experiment", song, "{\"score\": {\"intro\": \"ace\", \"*\": \"yue2\"}, \"semantic\": {\"intro\": \"yue2\", "
		  "\"verse\": \"ace\", \"chorus\": \"yue2\", \"bridge 2\": \"ace\", \"*\": \"yue2\"}}",
		  "ace  1-11;yue2 verse 1 12-50;", "yue2 intro 1 0;ace verse 1 65;yue2 chorus 1 265;ace verse 2 515;yue2 chorus 2 715;", "" },
		{ "bridge as well", song, "{\"semantic\": {\"verse\": \"ace\", \"bridge\": \"ace\"}}",
		  "yue2  1-50;", "yue2 intro 1 0;ace verse 1 65;yue2 chorus 1 265;ace verse 2 515;yue2 chorus 2 715;ace bridge 1 915;yue2 chorus 3 1015;", "" },
		{ "one of three choruses", song, "{\"semantic\": {\"chorus 3\": \"ace\"}}", "yue2  1-50;",
		  "yue2 intro 1 0;ace chorus 3 1015;yue2 outro 1 1215;", "" },
		{ "ACE but for the interlude", song, "{\"score\": {\"*\": \"ace\", \"interlude\": \"yue2\"}, \"semantic\": {\"*\": \"ace\", \"interlude\": \"yue2\"}}",
		  "ace  1-21;yue2 interlude 1 22-26;ace verse 2 27-50;", "ace intro 1 0;yue2 interlude 1 465;ace verse 2 515;", "" },
		{ "no intro in the score", odd, "{\"score\": {\"intro\": \"ace\"}, \"semantic\": {\"intro\": \"ace\"}}",
		  "ace  1-6;yue2 verse 1 7-26;", "yue2 verse 1 0;", "" },
		{ "short ones, and one without a bar", odd, "{\"semantic\": {\"verse\": \"ace\", \"fill 2\": \"ace\"}}",
		  "yue2  1-26;", "ace verse 1 0;yue2 fill 1 15;ace fill 2 115;", "3: no codes of its own: entry 4 takes them from frame 65;" },
		{ "labels at the end without a bar", odd + "% outro\n% end\n", "{\"semantic\": {\"verse\": \"ace\", \"outro\": \"ace\"}}",
		  "yue2  1-28;", "ace verse 1 0;yue2 fill 1 15;", "3: no codes of its own: entry 4 takes them from frame 65;"
		  "6: no codes of its own: the score ends at its label;7: no codes of its own: the score ends at its label;" },
		{ "nothing but a label", head + "% outro\n", "{\"semantic\": {\"outro\": \"ace\"}}", "yue2  1-6;", "yue2  0 0;",
		  "1: no codes of its own: the score ends at its label;" },
		{ "no section at all", head, "{\"semantic\": {\"*\": \"ace\"}}", "yue2  1-5;", "ace  0 0;", "" },
	};
	for (const auto & c : cases)
	{
		WriterTurns t = writers_start({}, cast_of(c.writers));
		for (size_t from = 0; from < c.score.size();)      // a token goes no further than its line's end
		{
			const size_t next = c.score.find('\n', from) + 1;
			writers_read(t, c.score.substr(from, next - from));
			from = next;
		}
		std::string pens, plays, notes;
		for (const WriterTurn & w : t.turns)
		{
			pens += strf("%s %s%s %d-%d;", w.ace ? "ace" : "yue2", w.section.c_str(), w.section.empty() ? "" : strf(" %d", w.nth).c_str(), w.first, w.last);
		}
		for (const CodeTurn & k : code_turns(t.entries, t.cast, score_end(c.score)))
		{
			plays += strf("%s %s %d %d;", k.ace ? "ace" : "yue2", k.section.c_str(), k.nth, k.first);
		}
		for (size_t i = 0; i < t.entries.size(); i++)
		{
			notes += t.entries[i].note.empty() ? "" : strf("%zu: %s;", i + 1, t.entries[i].note.c_str());
		}
		check(pens == c.score_turns, strf("cast(%s): score", c.name).c_str(), pens, c.score_turns);
		check(plays == c.code_turns, strf("cast(%s): codes", c.name).c_str(), plays, c.code_turns);
		check(notes == c.notes, strf("cast(%s): notes", c.name).c_str(), notes, c.notes);
	}

	// The Ins voice apart: ACE has its blocks from `V: Ins` until they have Vocal's bars, but not the header's
	// voices, nor a block of another writer's section, nor one when it has no room.
	{
		const std::string voices = head + "V: Vocal clef=treble\nV: Ins clef=treble\n";
		const std::string tail   = "% intro\nV: Vocal\nZ2|\nV: Ins\nc4|c4|\n% verse\nV: Vocal\nc4|[M:3/4]c3|\nc3|\nV: Ins\n\nZ2|\nc3|\n"
			"V: Vocal\nc3|\nV: Ins\nZ|\n% bridge\nV: Vocal\nc3|\nV: Ins\nZ|\n";
		const std::string cast   = "{\"score\": {\"intro\": \"ace\", \"bridge\": \"yue2\", \"*\": {\"vocal\": \"yue2\", \"ins\": \"ace\"}}}";
		for (const bool over : { false, true })
		{
			WriterTurns t = writers_start({}, cast_of(cast.c_str()));
			t.over = over;
			std::string pens;
			const std::string score = voices + tail;
			for (size_t from = 0; from < score.size();)
			{
				const size_t next   = score.find('\n', from) + 1;
				const bool   before = t.ace();
				const bool   change = writers_read(t, score.substr(from, next - from));
				check(change == (before != t.ace()), "split: change", "", "");
				pens += t.ace() ? 'A' : 'y';
				from  = next;
			}
			const std::string want = over ? "AAAAAAAAAAAAyyyyyyyyyyyyyyyyyyyyy" : "AAAAAAAAAAAAyyyyAAAyyyAyyyyyyyyyy";
			check(pens.substr(0, want.size()) == want.substr(0, pens.size()), over ? "split: no room" : "split: whose line is next", pens, want);
			check(t.ahead == 0 && t.turns.size() == 2 && t.stray == 0, "split: turns", "", "");
		}
		Meter three;
		three.m_num = 3;
		const struct { const char * text; int bars; const char * out; const char * name; } blocks[] = {
			{ "c4|\"A|b\"d4|\n", 2, "c4|\"A|b\"d4|\n", "as it should be" },
			{ "\nZ2|\n\nZ2|\n\n\n", 4, "Z2|\nZ2|\n", "blank lines go" },
			{ "Z2|\nc4|d4|\n", 4, "Z2|\nc4|d4|\n", "two lines" },
			{ "c4|d4|e4|f4|\n", 2, "c4|d4|\n", "too long" },
			{ "c4|Z4|\n", 3, "c4|\nZ2|\n", "a rest too long" },
			{ "c4|\nV: Vocal\n", 2, "c4|\nZ|\n", "the next voice too early" },
			{ "c4|d4", 2, "c4|\nZ|\n", "a bar that is not whole" },
			{ "c4|d4\n", 2, "c4|d4|\n", "a last bar line left out" },
			{ "M:9/8\ng36|\n", 1, "Z|\n", "a meter of its own" },
			{ "% verse\n", 4, "Z4|\n", "a label" },
			{ "", 1, "Z|\n", "nothing" },
		};
		for (const auto & b : blocks)
		{
			const std::string out = ins_block(b.text, b.bars, three);
			check(out == b.out, strf("ins_block(%s)", b.name).c_str(), out, b.out);
		}

		// A new meter stands in both voices.
		const std::string turn   = "V: Vocal\nM:9/8\nZ|\nV: Ins\n";
		const std::string fields = block_fields(voices + "% verse\nV: Vocal\nM:3/4\nc3|\nV: Ins\nM:3/4\nZ|\n" + turn);
		check(fields == "M:9/8\n" && block_fields(voices + "% verse\nV: Vocal\nc4|\nV: Ins\n").empty(), "split: a block's meter", fields, "M:9/8\n");

		// ACE goes on behind a line of the meter, and bars too many in one block do not shorten the next.
		WriterTurns t = writers_start({}, cast_of(cast.c_str()));
		const std::string lines[] = { voices + "% verse\n" + turn, "M:9/8\n", "Z|\n", "Z3|\nV: Vocal\nZ4|\nV: Ins\n" };
		const bool        ace[]   = { true, true, false, true };
		for (size_t i = 0; i < 4; i++)
		{
			for (size_t from = 0; from < lines[i].size(); from = lines[i].find('\n', from) + 1)
			{
				writers_read(t, lines[i].substr(from, lines[i].find('\n', from) + 1 - from));
			}
			check(t.ins == ace[i], strf("split: block by block, %zu", i).c_str(), "", "");
		}
		check(t.ahead == 4 && t.stray == 3, "split: bars too many", strf("%d ahead, %d stray", t.ahead, t.stray), "4 ahead, 3 stray");
	}

	// What decided on something, for writers.json; and ACE that does not write its start or a section.
	{
		WriterTurns t = writers_start({}, cast_of("{\"score\": {\"intro\": \"ace\", \"verse 9\": \"ace\", \"verse\": \"ace\"}}"));
		writers_refuse(t, "no");
		const bool first = !t.ace();
		writers_read(t, head + "% intro\n");
		const bool again = t.ace();
		writers_refuse(t, "no");
		writers_read(t, "z4|\n% verse\n");
		writers_read(t, "z4|\n% verse\nz4|\n");
		const std::string got = strf("%zu turns, met %d %d %d, note \"%s\"", t.turns.size(), t.cast.score[0].met, t.cast.score[2].met,
			t.cast.score[1].met, t.entries[0].note.c_str());
		check(first && again && got == "2 turns, met 1 2 0, note \"no\"", "cast: refused turns", got, "2 turns, met 1 2 0, note \"no\"");
	}

	// Sections without a label, by their words. 4/4 at 120: a bar is 50 frames.
	{
		//                   line 7                                          12
		const std::string unnamed = head + "% verse\nV: Vocal\nc4|d4|\nV: Ins\nG4|A4|\n" "V: Vocal\ne4|f2 g2|\nV: Ins\nB4|C4|\n"
		//   16                                             21
			"% fill\nV: Vocal\na4|b4|\nV: Ins\nD4|E4|\n" "% verse\nV: Vocal\nc4|d4|\nV: Ins\nF4|G4|\n" "% outro\nV: Vocal\ne4|f4|\nV: Ins\nA4|B4|\n";
		const ScoreNotes notes = score_notes(unnamed);
		const auto       note  = [&](const char * bar) { return notes.byte_note[unnamed.find(bar)]; };
		// Tag, nth, the bar it begins at (or a note in it), its block's line, bar, bars, confidence.
		struct Section { const char * tag; int nth; int note; int line; int bar; int bars; float sure; };
		const auto map_of = [&](const std::vector<Section> & sections)
		{
			ScoreMap map;
			for (size_t i = 0; i < notes.begin.size(); i++) { map.sung.note.push_back((int) i); }
			for (const Section & s : sections)
			{
				LyricSection l;
				l.tag        = s.tag;
				l.nth        = s.nth;
				l.line       = (int) map.sections.size();
				l.sung       = s.note;
				l.confidence = s.sure;
				l.score_line = s.line;
				l.bar        = s.bar;
				l.bars       = s.bars;
				map.sections.push_back(l);
			}
			return map;
		};
		const int  e4 = note("e4|f2"), g2 = note("g2|"), a4 = note("a4|"), c4 = note("c4|d4|\nV: Ins\nF4");
		const Section verse = { "Verse", 1, 0, 7, 0, 2, 1 }, bridge = { "Bridge", 1, e4, 11, 0, 2, 0.9f }, pickup = { "Bridge", 1, g2, 11, 1, 2, 0.9f },
			middle = { "Chorus", 1, a4 + 1, 16, 1, 2, 0.8f }, second = { "Verse", 2, c4, 21, 0, 2, 1 };
		const struct { const char * name; const char * writers; std::vector<Section> sections; std::string code_turns, notes; } maps[] = {
			{ "up to a label", "{\"semantic\": {\"bridge\": \"ace\"}}", { verse, bridge, second }, "yue2 verse 1 0;ace bridge 1 65 (0.90);yue2 fill 1 165;", "" },
			{ "up to a lyric section", "{\"semantic\": {\"BRIDGE 1\": \"ace\", \"fill\": \"ace\", \"chorus 1\": \"yue2\"}}", { verse, bridge, middle, second },
			  "yue2 verse 1 0;ace bridge 1 65 (0.90);yue2 chorus 1 215 (0.80);", "" },
			{ "from a pickup, over its own label", "{\"semantic\": {\"bridge\": \"ace\"}}", { verse, pickup, second },
			  "yue2 verse 1 0;ace bridge 1 115 (0.90);yue2 verse 2 265;", "3: it has the words of the lyrics' [Bridge] 1;" },
			{ "doubtful", "{\"semantic\": {\"bridge\": \"ace\"}}", { verse, { "Bridge", 1, e4, 11, 0, 2, 0.4f }, second }, "yue2 verse 1 0;",
			  "[Bridge] 1 of the lyrics may begin at line 11, bar 1: confidence 0.40, below 0.5 it is not used" },
			{ "not in the score", "{\"semantic\": {\"bridge\": \"ace\"}}", { verse, { "Bridge", 1, -1, 0, 0, 0, 0 }, second }, "yue2 verse 1 0;",
			  "[Bridge] 1 of the lyrics is on no note of it" },
			{ "the second of a name", "{\"semantic\": {\"bridge 2\": \"ace\"}}", { verse, bridge, { "Bridge", 2, a4 + 1, 16, 1, 2, 1 }, second },
			  "yue2 verse 1 0;ace bridge 2 215 (1.00);yue2 verse 2 265;", "" },
			{ "a list and its *", "[{\"section\": \"bridge\", \"semantic\": \"ace\"}, {\"section\": \"*\", \"semantic\": \"yue2\"}]", { verse, bridge, second },
			  "yue2  0 0;ace bridge 1 65 (0.90);yue2 fill 1 165;", "" },
			{ "a list, up to a lyric section", "[{\"section\": \"bridge\", \"semantic\": \"ace\"}, {\"section\": \"*\", \"semantic\": \"yue2\"}]", { verse, bridge, { "Chorus", 1, g2, 11, 1, 2, 0.8f } },
			  "yue2  0 0;ace bridge 1 65 (0.90);yue2 chorus 1 115 (0.80);", "" },
			{ "a list, over its own label", "[{\"section\": \"bridge\", \"semantic\": \"ace\"}, {\"section\": \"*\", \"semantic\": \"yue2\"}]", { verse, pickup, second },
			  "yue2  0 0;ace bridge 1 115 (0.90);yue2 verse 2 265;", "" },
			{ "a list out of order", "[{\"section\": \"verse\", \"nth\": 2, \"semantic\": \"ace\"}, {\"section\": \"bridge\", \"semantic\": \"yue2\"}]", { verse, bridge, second },
			  "yue2  0 0;ace verse 2 265;", "[Bridge] 1 of the lyrics begins at line 11, bar 1: not behind entry 1" },
		};
		for (const auto & c : maps)
		{
			const json               writers = json::parse(c.writers);
			std::vector<WriterEntry> list;
			WriterCast               cast;
			const std::string        err = writers.is_object() ? parse_cast(writers, cast) : parse_writers(writers, list);
			check(err.empty(), "writers_map: parse", err, "");
			WriterTurns    t   = writers_start(list, cast);
			const ScoreMap map = map_of(c.sections);
			writers_read(t, unnamed);
			check(writers_want_map(t, map.sections), strf("writers_want_map(%s)", c.name).c_str(), "no", "yes");
			writers_map(t, unnamed, notes, map);
			std::string plays, said;
			for (const CodeTurn & k : code_turns(t.entries, t.cast, score_end(unnamed)))
			{
				plays += strf("%s %s %d %d%s;", k.ace ? "ace" : "yue2", k.section.c_str(), k.nth, k.first,
				              k.mapped ? strf(" (%.2f)", t.entries[(size_t) k.entry].sure).c_str() : "");
			}
			for (size_t i = 0; i < t.entries.size(); i++)
			{
				said += (t.entries[i].note.empty() ? "" : strf("%zu: %s;", i + 1, t.entries[i].note.c_str())) + t.entries[i].why;
			}
			for (const CastKey & key : t.cast.semantic) { said += key.why; }
			check(plays == c.code_turns, strf("writers_map(%s)", c.name).c_str(), plays, c.code_turns);
			check(said == c.notes, strf("writers_map(%s): notes", c.name).c_str(), said, c.notes);
		}
		WriterTurns labelled = writers_start({}, cast_of("{\"semantic\": {\"verse\": \"ace\", \"*\": \"ace\", \"solo\": \"ace\"}}"));
		writers_read(labelled, unnamed);
		check(!writers_want_map(labelled, map_of({ verse, bridge, second }).sections), "writers_want_map: every key has its labels", "yes", "no");

		// The notes of a section that begins in the middle of a bar: of the accompaniment the bars from the next one on.
		WriterTurns t = writers_start({}, cast_of("{\"semantic\": {\"bridge\": \"ace\"}}"));
		writers_read(t, unnamed);
		writers_map(t, unnamed, notes, map_of({ verse, pickup, { "Chorus", 1, a4 + 1, 16, 1, 2, 0.8f } }));
		std::string of;
		for (size_t i = 0; i < notes.begin.size(); i++)
		{
			of += t.entries[1].notes[i] ? unnamed.substr((size_t) notes.begin[i], 1) : "";
		}
		check(t.entries[1].label == "bridge" && of == "gaD", "writers_map: the notes from a pickup to the middle of a block", of, "gaD");
		std::vector<float> rows;
		for (const int n : { e4, e4, g2, a4 })
		{
			for (int i = 0; i < 20; i++)
			{
				rows.resize(rows.size() + CURSOR_COLUMNS, 0.0f);
				rows[rows.size() - CURSOR_COLUMNS + CT_NOTE] = (float) n;
			}
		}
		check(entry_frame(rows, unnamed, notes, t.entries[1]) == 40, "entry_frame", strf("%d", entry_frame(rows, unnamed, notes, t.entries[1])), "40");
	}

	// A section heard 100 frames ahead of the clock moves those behind it; two short ones stay apart.
	{
		WriterTurns t = writers_start({}, cast_of("{\"semantic\": {\"verse\": \"ace\", \"interlude\": {\"by\": \"ace\", \"lead_frames\": 90}}}"));
		writers_read(t, song);
		std::vector<CodeTurn> turns = code_turns(t.entries, t.cast);      // yue2, verse 1 at 100, chorus 300, interlude 500, verse 2 550 is ACE's too
		turns[1].heard = 0;
		turns[1].first = 1;
		code_turns_drift(turns, t.entries, 1);
		const std::string got = strf("%d %d, %d %d, %d", turns[2].first, turns[2].look, turns[3].first, turns[3].look, turns[3].limit);
		check(got == "188 250, 310 450, 1150", "code_turns_drift", got, "188 250, 310 450, 1150");
		turns[2].heard = 200;
		turns[2].first = 320;
		code_turns_drift(turns, t.entries, 2);
		check(turns[3].first == 321 && turns[3].look == 450, "code_turns_drift: in order", strf("%d", turns[3].first), "321");
	}

	// Kept codes: the turn they end in goes on from there, a section still to be measured has not begun.
	{
		const struct { const char * name; int frames, heard; const char * turns; } cases[] = {
			{ "in the first section",               60, -1, "yue2 60 -1;ace 65 125;yue2 265 325;ace 465 525;yue2 715 775;" },
			{ "verse 1 is heard in them",          150, 80, "ace 150 -1;yue2 265 325;ace 465 525;yue2 715 775;" },
			{ "by the clock it has begun, unheard", 150, -1, "yue2 150 -1;ace 65 200;yue2 265 325;ace 465 525;yue2 715 775;" },
		};
		for (const auto & c : cases)
		{
			WriterTurns t = writers_start({}, cast_of("{\"semantic\": {\"verse\": \"ace\", \"interlude\": \"ace\"}}"));
			writers_read(t, song);
			std::vector<CodeTurn> turns = code_turns(t.entries, t.cast);
			for (size_t i = 1; i < turns.size(); i++)
			{
				turns[i].look = turns[i].clock + CODES_LOOK;
			}
			if (c.heard >= 0)
			{
				turns[1].first = turns[1].heard = c.heard;
				turns[1].look  = -1;
			}
			code_turns_keep(turns, t.entries, c.frames);
			std::string got;
			for (const CodeTurn & k : turns)
			{
				got += strf("%s %d %d;", k.ace ? "ace" : "yue2", k.first, k.look);
			}
			check(got == c.turns, strf("code_turns_keep(%s)", c.name).c_str(), got, c.turns);
		}
	}
}

// SPEC_ACE §3: whose turn it is, read off the score. Each step is what the writer in
// turn wrote next, cut into tokens anywhere, and whether it loses the pen with it.
void run_writers()
{
	const std::vector<WriterEntry> middle = { { "bridge", 1, true }, { "*", 1, false }, { "chorus", 3, true } };
	const std::vector<WriterEntry> opens  = { { "", 1, true }, { "verse", 1, true }, { "verse", 2, false } };
	struct
	{
		const char *                                   name;
		const std::vector<WriterEntry> &               entries;
		std::vector<std::pair<const char *, bool>>     steps;
		const char *                                   turns;   // "writer section nth first-last;"
		const char *                                   found;   // line per entry, 0 = never came
	} cases[] = {
		{ "middle", middle,
		  { { "X:1\nK:C\n% ver", false }, { "se\nz4|\n", false }, { "% bridge\n", true }, { "z4|\n", false },
		    { "% ", false }, { "chorus", false }, { "\n", true }, { "z4|\n% chorus\nz4|\n% chorus\n", true } },
		  "yue2  0 1-5;ace bridge 1 6-7;yue2 chorus 1 8-11;ace chorus 3 12-11;", "5 7 11" },
		{ "blank lines behind the section line", middle, { { "X:1\n% bridge\n\n\n", true }, { "z4|\n", false } },
		  "yue2  0 1-4;ace bridge 1 5-5;", "2 0 0" },
		{ "\"*\" waits for its bridge", middle, { { "% verse\n% chorus\n% verse\n", false } }, "yue2  0 1-3;", "0 0 0" },
		{ "a bridge that never comes holds up nobody", middle, { { "% chorus\n% chorus\n% chorus\n", true } },
		  "yue2  0 1-3;ace chorus 3 4-3;", "0 0 3" },
		{ "ACE opens and keeps an entry of its own", opens, { { "X:1\n% verse\n", false }, { "z4|\n% verse\n", true } },
		  "ace  0 1-4;yue2 verse 2 5-4;", "1 2 4" },
		{ "a comment, a directive, a label that only starts alike", middle,
		  { { "%%bridge\nz4| % bridge\n% bridge 2\n", false } }, "yue2  0 1-3;", "0 0 0" },
	};
	for (const auto & c : cases)
	{
		WriterTurns t = writers_start(c.entries);
		for (size_t i = 0; i < c.steps.size(); i++)
		{
			const bool lost = writers_read(t, c.steps[i].first);
			check(lost == c.steps[i].second, strf("writers(%s), step %zu", c.name, i + 1).c_str(), lost ? "handed over" : "kept",
			      c.steps[i].second ? "handed over" : "kept");
		}
		std::string turns, found;
		for (const WriterTurn & w : t.turns)
		{
			turns += strf("%s %s %d %d-%d;", w.ace ? "ace" : "yue2", w.section.c_str(), w.nth, w.first, w.last);
		}
		for (const WriterEntry & e : t.entries)
		{
			found += strf("%s%d", found.empty() ? "" : " ", e.line);
		}
		check(turns == c.turns, strf("writers(%s): turns", c.name).c_str(), turns, c.turns);
		check(found == c.found, strf("writers(%s): entries", c.name).c_str(), found, c.found);
	}

	// "*" passed by, by an entry of a name behind it: it cannot come any more, which is no
	// surprise worth a warning. A "*" nothing passed has no note.
	{
		WriterTurns t = writers_start(middle);
		writers_read(t, "% bridge\n");
		const bool open = t.entries[1].note.empty();
		writers_read(t, "z4|\n% chorus\n");
		const bool taken = t.entries[1].found && t.entries[1].note.empty();
		WriterTurns o = writers_start({ { "verse", 1, true }, { "verse", 2, false }, { "*", 1, true }, { "chorus", 1, true } });
		writers_read(o, "% verse\n");
		writers_read(o, "% chorus\n");
		check(open && taken && !o.entries[2].found && o.entries[2].note == "overtaken by a later entry" &&
		      o.entries[1].note.empty() && o.entries[3].found, "writers: \"*\" overtaken", o.entries[2].note, "overtaken by a later entry");
	}

	// A turn that is not taken, in the middle and at the start, and one that ends early.
	{
		WriterTurns t = writers_start(middle);
		writers_read(t, "X:1\n% bridge\n");
		writers_refuse(t, "no");
		const bool stays = !t.ace() && t.turns.size() == 1 && t.entries[0].found && t.entries[0].note == "no";
		const bool on    = !writers_read(t, "z4|\n% verse\n") && writers_read(t, "% chorus\n% chorus\n% chorus\n");
		writers_read(t, "V: Vocal\nz4|\nV: Ins\nZ|\n");
		writers_yield(t);
		writers_read(t, "z4|\n");
		check(stays && on && t.turns.size() == 3 && !t.ace() && t.turns[1].first == 8 && t.turns[1].last == 11 &&
		      t.turns[2].first == 12 && t.turns[2].last == 12 && t.turns[2].section.empty(), "writers_refuse, writers_yield",
		      strf("%zu turns, the last from %d", t.turns.size(), t.turns.back().first), "3 turns, the last from 12");
		WriterTurns o = writers_start(opens);
		writers_refuse(o, "no");
		check(!o.ace() && o.turns.size() == 1 && writers_read(o, "% verse\n"), "writers_refuse at the start", "", "");
	}

	// Whose turn it is at the codes: "writer first-last" per turn. 4/4 at 120: a bar is 50 frames.
	{
		const std::string song = "X:1\nM:4/4\nL:1/4\nQ:1/4=120\nK:C\n% intro\nV: Vocal\nZ4|\nV: Ins\nZ4|\n"
		                         "% verse\nV: Vocal\nc4|c4|\nV: Ins\nZ2|\n% bridge\nV: Vocal\nc4|c4|\nV: Ins\nZ2|\n"
		                         "% chorus\nV: Vocal\nc4|c4|\nV: Ins\nZ2|\n% end\n";
		const auto entry = [](const char * section, bool codes, int frame = -1)
		{
			WriterEntry e;
			e.section = section;
			e.codes   = codes;
			e.frame   = frame;
			return e;
		};
		const struct { const char * name; std::vector<WriterEntry> entries; int frames; std::string turns, notes; } spans[] = {
			{ "intro",             { entry("", true), entry("verse", false) },            500, "ace 0-164;yue2 165-499;", "|" },
			{ "its own frame",     { entry("", true), entry("verse", false, 177) },       500, "ace 0-176;yue2 177-499;", "|" },
			{ "middle",            { entry("bridge", true), entry("*", false) },          500, "yue2 0-264;ace 265-364;yue2 365-499;", "|" },
			{ "the first section", { entry("intro", true), entry("*", false) },           500, "ace 0-164;yue2 165-499;", "|" },
			{ "no change",         { entry("", false), entry("verse", false) },           500, "yue2 0-499;", "|" },
			{ "ACE keeps it",      { entry("", true), entry("verse", true), entry("bridge", false) }, 500, "ace 0-264;yue2 265-499;", "||" },
			{ "never comes",       { entry("", true), entry("outro", false) },            500, "ace 0-499;", "|" },
			{ "never comes, but has a frame", { entry("", true), entry("outro", false, 90) }, 500, "ace 0-89;yue2 90-499;", "|" },
			{ "the song is over",  { entry("", true), entry("bridge", false) },           265, "ace 0-264;",
			  "|no codes of its own: frame 265 is behind the song's end at 265" },
			{ "a label at the end", { entry("bridge", true), entry("end", false) },       500, "yue2 0-264;ace 265-499;",
			  "|no codes of its own: the score ends at its label" },
			{ "a label at the end, but it has a frame", { entry("bridge", true), entry("end", false, 480) }, 500, "yue2 0-264;ace 265-479;yue2 480-499;", "|" },
			{ "overtaken",         { entry("verse", true, 300), entry("bridge", false) }, 500, "yue2 0-499;",
			  "no codes of its own: entry 2 takes them from frame 265|" },
		};
		for (const auto & c : spans)
		{
			WriterTurns t = writers_start(c.entries);
			writers_read(t, song);
			std::vector<CodeTurn> turns = code_turns(t.entries, WriterCast(), score_end(song));
			code_turns_close(turns, t.entries, turns.size() - 1, c.frames);
			std::string got, notes;
			for (const CodeTurn & k : turns)
			{
				got += strf("%s %d-%d;", k.ace ? "ace" : "yue2", k.first, k.last);
			}
			for (size_t i = 0; i < t.entries.size(); i++)
			{
				notes += (i > 0 ? "|" : "") + t.entries[i].note;
			}
			check(got == c.turns, strf("code_turns(%s)", c.name).c_str(), got, c.turns);
			check(notes == c.notes, strf("code_turns(%s): notes", c.name).c_str(), notes, c.notes);
		}

		// The section of a "*" by its name, and where the clock has it.
		WriterTurns t = writers_start({ entry("bridge", true), entry("*", false) });
		writers_read(t, song);
		std::vector<CodeTurn> turns = code_turns(t.entries);
		check(turns.size() == 3 && turns[2].section == "chorus" && turns[2].nth == 1 && turns[2].clock == 400 && turns[2].line == 21,
		      "code_turns: the section of a \"*\"", strf("%s, line %d", turns.back().section.c_str(), turns.back().line), "chorus, line 21");

		// ACE out of room: in its turn, before it, before the song.
		std::vector<CodeTurn> in = turns, before = turns, start = code_turns(t.entries);
		start.erase(start.begin());
		code_turns_yield(in, t.entries, 1, 300);
		code_turns_yield(before, t.entries, 1, 265);
		code_turns_yield(start, t.entries, 0, 0);
		check(in.size() == 3 && !in[2].ace && in[2].first == 300 && before.size() == 1 && !before[0].ace && start.size() == 1 &&
		      !start[0].ace && start[0].first == 0 && t.entries[0].note.find("no room for codes from frame 300 on") != std::string::npos,
		      "code_turns_yield", strf("%zu, %zu, %zu turns", in.size(), before.size(), start.size()), "3, 1, 1 turns");

		// ... and the song ends right there, or a frame later.
		for (int frames : { 300, 301 })
		{
			std::vector<CodeTurn> end = in;
			t.entries[1].note.clear();
			code_turns_close(end, t.entries, 2, frames);
			const std::string got = strf("%zu turns to %d, \"%s\"", end.size(), end.back().last, t.entries[1].note.c_str());
			const std::string want = strf("%d turns to %d, \"\"", frames == 300 ? 2 : 3, frames - 1);
			check(got == want, "code_turns_close behind code_turns_yield", got, want);
		}

		// The token limit came before a turn that was still to be placed.
		std::vector<CodeTurn> cut = turns;
		t.entries[0].note.clear();
		code_turns_close(cut, t.entries, 0, 270);
		check(cut.size() == 1 && cut[0].last == 269 && t.entries[0].note == "no codes of its own: the song ended at 270, before the "
		      "section was looked for", "code_turns_close at a turn not begun", t.entries[0].note, "YuE2 to 269");

		// ACE's turn was placed behind the beginning of the next one, or before it.
		std::vector<CodeTurn> none = turns, some = turns;
		t.entries[0].note.clear();
		const bool skipped = code_turns_skip(none, t.entries, 0, 365), stays = !code_turns_skip(some, t.entries, 0, 364);
		check(skipped && stays && none.size() == 1 && !none[0].ace && some.size() == 3 && !code_turns_skip(some, t.entries, 1, 400) &&
		      t.entries[0].note == "no codes of its own: entry 2 takes them from frame 365", "code_turns_skip", t.entries[0].note, "one turn");

		// Where the trace has a section: the frame its notes come to stay.
		const ScoreNotes notes = score_notes(song);
		std::vector<float> rows;
		const auto play = [&](const char * label, int frames)
		{
			const size_t at = song.find(label);
			const int    n  = (int) (std::lower_bound(notes.begin.begin(), notes.begin.end(), (int) at) - notes.begin.begin());
			for (int i = 0; i < frames; i++)
			{
				std::vector<float> row(CURSOR_COLUMNS, 0.0f);
				row[CT_NOTE] = (float) n;
				rows.insert(rows.end(), row.begin(), row.end());
			}
		};
		play("% intro", 100);
		play("% bridge", 10);      // a glance ahead
		play("% intro", 90);
		play("% verse", 60);
		play("% bridge", 7);       // too short to tell
		const std::string got = strf("%d %d %d %d %d %d", section_frame(rows, song, notes, 6), section_frame(rows, song, notes, 11),
			section_frame(rows, song, notes, 16), section_frame(rows, song, notes, 21), section_frame(rows, song, notes, 0),
			section_frame(rows, song, notes, 99));
		check(got == "0 200 -1 -1 -1 -1", "section_frame", got, "0 200 -1 -1 -1 -1");

		// A cast's section is looked for behind the one in progress only.
		play("% intro", 40);
		play("% verse", 40);
		check(section_frame(rows, song, notes, 11, 201) == 201 && section_frame(rows, song, notes, 11, 260) == 307,
		      "section_frame from a frame on", strf("%d", section_frame(rows, song, notes, 11, 260)), "307");
	}

	run_cast();

	// Where a part that has to be cut can end: whole lines, both voices equally far.
	const std::string head = "X:1\nK:C\n% verse\nV: Vocal\n\"C\"c4|d4|\nV: Ins\nZ2|\n% bridge\n";
	const std::string two  = "V: Vocal\ne4|z4|\nV: Ins\nZ2|\n";
	const struct { const char * name; std::string part, want; } parts[] = {
		{ "whole",                       two,                                             two },
		{ "a bare V: line",              two + "V: Vocal\n",                              two },
		{ "one voice ahead",             two + "V: Vocal\ne4|f4|\nV: Ins\n",             two },
		{ "one voice short of a bar",    two + "V: Vocal\ne4|f4|\nV: Ins\nZ|\n",         two },
		{ "half a line",                 two + "V: Vocal\ne4|f4|\nV: Ins\nZ",            two },
		{ "a section line",              two + "% chorus\nV: Vocal\nV",                  two },
		{ "a field and a blank line",    two + "\nM:3/4\n",                              two + "\n" },
		{ "nothing whole",               "V: Vocal\ne4|z4|\nV: Ins\n",                   "" },
		{ "nothing",                     "",                                              "" },
	};
	for (const auto & p : parts)
	{
		const std::string got = whole_bars(head, p.part);
		check(got == p.want, strf("whole_bars(%s)", p.name).c_str(), got, p.want);
	}
	check(whole_bars("", head).size() == head.size() - strlen("% bridge\n") && whole_bars("", "X:1\nK:C\n").empty(),
	      "whole_bars(from the start)", whole_bars("", head), "up to the bridge");

	// Without an entry for the start, and without "writers" at all, YuE2 has the pen.
	WriterTurns none;
	check(!writers_start(middle).ace() && writers_start(opens).ace() && !none.ace() &&
	      !writers_read(none, "K:Gm\n% bridge\n"), "writers_start", "", "");

	check(drop_line("a\nb\nc") == "a\nb\n" && drop_line("a\nb\n") == "a\n" && drop_line("a\n").empty() &&
	      drop_line("").empty(), "drop_line", drop_line("a\nb\nc"), "a, b");

	Request req;
	req.score_key   = "Gm";
	req.score_tempo = 97.5;
	const ForcedLine q = forced_line(req, CUT_TEMPO, "Q:1/4=", 2);
	const ForcedLine k = forced_line(req, CUT_KEY_INSERT, "%", 0);
	check(q.text == "1/4=97.5\n" && q.wrote == "1/4=" && !q.insert, "forced_line(Q:)", q.text + q.wrote, "1/4=97.5");
	check(k.text == "K:Gm\n" && k.wrote.empty() && k.insert, "forced_line(no K:)", k.text + k.wrote, "K:Gm");
}

// ----------------------------------------------------------- the row spans ---

// SPEC_NEGATIVE §8.2: a branch row carries exactly the ids the phase's sampler
// visits, packed. The abc span must be sample_step's abc segments ([0, EOD) and
// ABC_END); the semantic one the stage-7 run [MUSIC_END, codec end), in order,
// since the guided semantic path is byte-identical only if it is.
void run_spans()
{
	check(SPAN_ABC.total() == EOD + 1 && SPAN_ABC.id(0) == 0 && SPAN_ABC.id(EOD - 1) == EOD - 1 &&
	      SPAN_ABC.id(EOD) == ABC_END, "span(abc)",
	      strf("%d ids, last %d", SPAN_ABC.total(), SPAN_ABC.id(SPAN_ABC.total() - 1)),
	      "[0, EOD) then ABC_END");
	bool contiguous = SPAN_SEM.total() == CODEC_OFFSET + CODEC_SIZE - MUSIC_END;
	for (int i = 0; contiguous && i < SPAN_SEM.total(); i++)
	{
		contiguous = SPAN_SEM.id(i) == MUSIC_END + i && SPAN_SEM.index(MUSIC_END + i) == i;
	}
	check(contiguous, "span(semantic)", contiguous ? "contiguous" : "not the stage-7 run",
	      "MUSIC_END + i at every i");

	const int outside[] = { EOD, ABC_START, ABC_END + 1, MUSIC_START, -1, VOCAB_SIZE };
	bool      none      = true;
	for (size_t i = 0; i < sizeof(outside) / sizeof(outside[0]); i++)
	{
		none = none && SPAN_ABC.index(outside[i]) == -1;
	}
	check(none && SPAN_ABC.index(ABC_END) == EOD && SPAN_ABC.index(0) == 0 &&
	      SPAN_SEM.index(ABC_END) == -1, "span.index", none ? "outside ids are -1" : "an outside id mapped",
	      "-1 off the span, ABC_END packed at EOD");

	// pack_row: the two ranges end to end.
	std::vector<float> full((size_t) VOCAB_SIZE);
	for (size_t i = 0; i < full.size(); i++)
	{
		full[i] = (float) i;
	}
	std::vector<float> packed((size_t) SPAN_ABC.total());
	pack_row(full.data(), SPAN_ABC, packed.data());
	check(packed[0] == 0 && packed[(size_t) EOD - 1] == (float) (EOD - 1) &&
	      packed[(size_t) EOD] == (float) ABC_END, "pack_row(abc)",
	      strf("%g %g %g", packed[0], packed[(size_t) EOD - 1], packed[(size_t) EOD]),
	      strf("0 %d %d", EOD - 1, ABC_END));
}

// ------------------------------------------------------------ the header ---

// Every way of cutting `text` into pieces: `cuts` is a bit mask over the
// len - 1 places between two characters.
std::vector<std::string> split_by(const std::string & text, unsigned cuts)
{
	std::vector<std::string> out(1);
	for (size_t i = 0; i < text.size(); i++)
	{
		out.back() += text[i];
		if (i + 1 < text.size() && (cuts >> i) & 1)
		{
			out.emplace_back();
		}
	}
	return out;
}

// Feeds `head` whole and unforced, then `tail` in pieces, as tokens would
// arrive. Returns the offset into head + tail where the watch closed the header
// or cut, or npos; `piece` is set to the piece that did it.
size_t watch_at(HeaderWatch & w, const std::string & head, const std::vector<std::string> & tail,
	bool force, size_t & piece)
{
	size_t at = header_scan(w, head, false);
	if (w.cut != CUT_NONE || w.state != HEADER_OPEN)
	{
		piece = 0;
		return at;
	}
	size_t base = head.size();
	for (size_t i = 0; i < tail.size(); i++)
	{
		at = header_scan(w, tail[i], force);
		if (w.cut != CUT_NONE || w.state != HEADER_OPEN)
		{
			piece = i + 1;
			return base + at;
		}
		base += tail[i].size();
	}
	return std::string::npos;
}

// SPEC_NEGATIVE §9.2 / §10.2: the watch decides on text, never on how the text
// was cut into tokens. §9.4 item 4 and §10.3 item 5.
void run_header()
{
	const std::string head = "X:1\nT:\nM:6/8\nL:1/32\nQ:1/4=78\nV: Vocal clef=treble\n"
	                         "V: Ins clef=treble";
	const std::string key  = "\nK:Eb\n";

	// The header closes on the newline that ends the K: line, whatever piece
	// carries it, with or without a tempo to force (the Q: line is behind it).
	for (int force = 0; force < 2; force++)
	{
		int bad = 0;
		for (unsigned cuts = 0; cuts < (1u << (key.size() - 1)); cuts++)
		{
			const std::vector<std::string> tail = split_by(key, cuts);
			HeaderWatch w;
			size_t      piece = 0;
			const size_t at   = watch_at(w, head, tail, force != 0, piece);
			bad += at == head.size() + key.size() && piece == tail.size() && w.state == HEADER_KEY &&
			       w.cut == CUT_NONE ? 0 : 1;
		}
		check(bad == 0, force ? "header(K: splits, forced)" : "header(K: splits)",
		      strf("%d of %u splits wrong", bad, 1u << (key.size() - 1)), "every split closes on the last newline");
	}

	// The Q: line of a score_tempo job is cut right after its `Q:`, in the piece
	// that completes it; nothing is cut or closed before.
	{
		const std::string pre  = "X:1\nT:\nM:6/8\nL:1/32";
		const std::string text = "\nQ:1/4=78\n";
		int               bad  = 0;
		for (unsigned cuts = 0; cuts < (1u << (text.size() - 1)); cuts++)
		{
			const std::vector<std::string> tail = split_by(text, cuts);
			HeaderWatch w;
			size_t      piece = 0;
			const size_t at   = watch_at(w, pre, tail, true, piece);
			bad += at == pre.size() + 3 && w.cut == CUT_TEMPO && w.tempo && w.state == HEADER_OPEN ? 0 : 1;
		}
		check(bad == 0, "header(Q: splits)", strf("%d of %u splits wrong", bad,
		      1u << (text.size() - 1)), "every split cuts after \"Q:\"");
	}

	// No Q: line: the cut goes in front of the K: line, or of the line that
	// closes the header without one; unforced, the same text cuts nothing.
	struct InsertCase
	{
		const char * text;
		size_t       at;
		HeaderState  unforced;
		const char * why;
	};
	const InsertCase inserts[] = {
		{ "X:1\nM:6/8\nL:1/32\nV: Vocal\nK:Eb\n",  26, HEADER_KEY,  "before K:" },
		{ "X:1\nM:6/8\nL:1/32\n% intro\n",          17, HEADER_BODY, "before a % line" },
		{ "X:1\nM:6/8\n|z4|\n",                      10, HEADER_BODY, "before a bar line" },
		{ "X:1\nM:6/8\nabc\nV: Vocal\n",            14, HEADER_BODY, "before V: after a loose line" },
	};
	for (size_t i = 0; i < sizeof(inserts) / sizeof(inserts[0]); i++)
	{
		const InsertCase & c = inserts[i];
		HeaderWatch        f;
		const size_t       at = header_scan(f, c.text, true);
		HeaderWatch        u;
		header_scan(u, c.text, false);
		check(at == c.at && f.cut == CUT_INSERT && u.cut == CUT_NONE && u.state == c.unforced,
		      strf("header(insert %zu)", i + 1).c_str(),
		      strf("at %zu, cut %d, unforced %d", at, (int) f.cut, (int) u.state),
		      strf("at %zu, a CUT_INSERT, unforced %d (%s)", c.at, (int) c.unforced, c.why));
	}

	// A score_key job cuts right after `K:`, in the piece that completes it, and
	// the forced value then closes the header (§11).
	{
		int bad = 0;
		for (unsigned cuts = 0; cuts < (1u << (key.size() - 1)); cuts++)
		{
			const std::vector<std::string> tail = split_by(key, cuts);
			HeaderWatch w;
			size_t      at   = header_scan(w, head, false, true);
			size_t      base = at;
			for (size_t i = 0; i < tail.size() && w.cut == CUT_NONE; i++)
			{
				at    = base + header_scan(w, tail[i], false, true);
				base += tail[i].size();
			}
			const bool cut = at == head.size() + 3 && w.cut == CUT_KEY && w.state == HEADER_OPEN;
			header_scan(w, "Gm\n", false);
			bad += cut && w.state == HEADER_KEY ? 0 : 1;
		}
		check(bad == 0, "header(K: cut splits)", strf("%d of %u splits wrong", bad,
		      1u << (key.size() - 1)), "every split cuts after \"K:\"");

		// No K: line: it goes in front of the line that opens the body, after a
		// missing Q: line when both are forced. A Q: line alone is left be.
		const std::string bare = "X:1\nM:6/8\nQ:1/4=78\n% intro\n";
		HeaderWatch       k;
		const size_t      ka   = header_scan(k, bare, false, true);
		check(ka == 19 && k.cut == CUT_KEY_INSERT && k.state == HEADER_OPEN, "header(K: insert)",
		      strf("at %zu, cut %d", ka, (int) k.cut), "at 19, a CUT_KEY_INSERT");

		HeaderWatch  b;
		const size_t first = header_scan(b, "X:1\n% intro\n", true, true);
		const bool   tempo = first == 4 && b.cut == CUT_INSERT;
		header_scan(b, "Q:1/4=90\n", false);
		const size_t then  = header_scan(b, "% intro\n", true, true);
		check(tempo && then == 0 && b.cut == CUT_KEY_INSERT, "header(Q: then K: insert)",
		      strf("tempo at %zu, then %zu, cut %d", first, then, (int) b.cut), "4, then 0, a CUT_KEY_INSERT");
	}

	// The §9.2 fallback, unforced: where guidance starts without a K: line.
	struct BodyCase
	{
		const char * text;
		size_t       at;          // npos = the header is still open
		HeaderState  state;
		const char * why;
	};
	const BodyCase bodies[] = {
		{ "X:1\nT:\n% intro\nV: Vocal\n",               8,  HEADER_BODY, "a comment line" },
		{ "X:1\nT:\nz4|z4|\n",                           10, HEADER_BODY, "a bar line mid-line" },
		{ "X:1\nT:\nfoo\nV: Vocal\n",                   12, HEADER_BODY, "V: after a loose line" },
		{ "X:1\nT:\nV: Vocal clef=treble\nV: Vocal\n",  std::string::npos, HEADER_OPEN,
		  "V: lines alone are the header's" },
		{ "X:1\nT:\nM/8\nL:1/32\n",                     std::string::npos, HEADER_OPEN,
		  "a broken field is loose, not a body" },
		{ "X:1\nT:\n\nL:1/32\nV: x\n",                 std::string::npos, HEADER_OPEN,
		  "a blank line is not loose" },
		{ "X:1\nM:C|\nK:C\n",                            13, HEADER_KEY,
		  "a | in a field is not a bar line" },
	};
	for (size_t i = 0; i < sizeof(bodies) / sizeof(bodies[0]); i++)
	{
		const BodyCase & c  = bodies[i];
		HeaderWatch      w;
		const size_t     at = header_scan(w, c.text, false);
		const size_t     got = w.state == HEADER_OPEN ? std::string::npos : at;
		check(got == c.at && w.state == c.state, strf("header(body %zu)", i + 1).c_str(),
		      strf("at %zu, state %d", got, (int) w.state),
		      strf("at %zu, state %d (%s)", c.at, (int) c.state, c.why));
	}

	// §9.3: the fields a score is timed by.
	struct MissingCase
	{
		const char * abc;
		const char * missing;
	};
	const MissingCase missing[] = {
		{ "X:1\nT:\nM:6/8\nL:1/32\nQ:1/4=78\nV: Vocal\nK:Eb\n% intro\n", "" },
		{ "X:1\nT:\nL:1/32\nQ:1/4=78\nK:Eb\n",                           "M:" },
		{ "X:1\nT:\nM/8\nL:1/32\nQ:1/4=60\nK:Eb\n",                     "M:" },
		{ "X:1\nM:C|\nL: 1/8 \nK:C\n",                                    "" },
		{ "X:1\nM:none\nL:1/8\nK:Am\n",                                   "" },
		{ "X:1\nM:6/\nL:1/8x\nK:\n",                                      "M:, L:, K:" },
		{ "X:1\nM:3/4\nL:1/8\nV: Vocal\nz4|\nK:C\n",                    "K:" },
		{ "X:1\nM:3/4\nK:C\nL:1/8\n",                                     "L:" },
		{ "",                                                               "M:, L:, K:" },
	};
	for (size_t i = 0; i < sizeof(missing) / sizeof(missing[0]); i++)
	{
		const std::string got = score_header_missing(missing[i].abc);
		check(got == missing[i].missing, strf("score_header_missing(%zu)", i + 1).c_str(),
		      "\"" + got + "\"", strf("\"%s\"", missing[i].missing));
	}
}

} // namespace

int main(int argc, char ** argv)
{
	for (int i = 1; i < argc; i++)
	{
		verbose = verbose || std::string(argv[i]) == "-v";
	}

	run_curves();
	run_trace_math();
	run_clock();
	run_sections_multi();
	run_requests();
	run_draft_guard();
	run_plans();
	run_negative();
	run_ace();
	run_writers();
	run_spans();
	run_header();

	printf("%s: %d cases, %d failures\n", failures == 0 ? "PASS" : "FAIL", checked, failures);
	return failures == 0 ? 0 : 1;
}
