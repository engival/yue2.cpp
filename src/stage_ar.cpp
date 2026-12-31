// yue2-ar — YuE2-3B autoregressive stages (ABC plan + semantic codec tokens)
// on libllama. See SPEC_AR.md §1 and §3; the reference semantics live in
// venv_yue2/.../yue2/{protocol,sampling,pipeline}.py.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include "stage_ar.hpp"

#include "ace_writer.hpp"
#include "draft_accept.hpp"
#include "draft_eagle3.hpp"
#include "lyric_cursor.hpp"
#include "score_map.hpp"

#include "common/device.hpp"
#include "common/fileio.hpp"
#include "common/util.hpp"

#include "npy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// Private to this translation unit: stage_ar/stage_nar/stage_vae each have
// their own Config / Model / Builder / Graph, and `yue2` links all three.
namespace
{

// --------------------------------------------------------------- protocol ---

static const int EOD           = 151643;
static const int ABC_START     = 151847;
static const int ABC_END       = 151848;
static const int MUSIC_START   = 151851;
static const int MUSIC_END     = 151852;
static const int CODEC_OFFSET  = 151853;
static const int CODEC_SIZE    = 32768;
static const int VOCAB_SIZE    = 184704;
static const int CONTEXT       = 24576;

static const char * INSTRUCTION_OFF =
	"Generate music with codec tokens from the given conditions.";
static const char * INSTRUCTION_MELODY =
	"Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.";
static const char * INSTRUCTION_FULL =
	"Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.";

static const char * instruction(const std::string & cot)
{
	if (cot == "off")
	{
		return INSTRUCTION_OFF;
	}
	if (cot == "melody")
	{
		return INSTRUCTION_MELODY;
	}
	return INSTRUCTION_FULL;
}

struct Sampling
{
	double temperature;
	double top_p;
	int    top_k;
	double repetition_penalty;
	int    penalty_window;
	int    min_tokens;
	int    max_tokens;
};

// yue2_generation_config.json / protocol.GenerationConfig defaults.
static Sampling sampling_abc()
{
	Sampling s = {0.7, 0.9, 30, 1.005, 100, 32, 4096};
	return s;
}

static Sampling sampling_semantic()
{
	Sampling s = {1.0, 0.95, 100, 1.2, 50, 200, 9000};
	return s;
}

// -------------------------------------------------------------- guidance ---

// SPEC_GUIDANCE.md. The semantic phase can be decoded beside up to two negative
// branches, all three conditioned on the same generated history:
//
//	L = B + sum_i w_i(t) * (B - N_i)
//
// `previous` is the positive prefix that was in force before the entry opened
// it, `blank` is the reference's negative prefix (§2.2). Each carries a weight
// curve in frames after its entry's frame; 25 frames = 1 s of audio.
enum BranchKind { BRANCH_PREVIOUS = 0, BRANCH_BLANK = 1, BRANCH_KINDS = 2 };

static const char * branch_name(int kind)
{
	return kind == BRANCH_PREVIOUS ? "previous" : "blank";
}

// What a keyframe's weight may be, and how far out a keyframe may sit. The
// offset ceiling is only there to keep the arithmetic in int range; a curve that
// reaches past the semantic phase is legal and simply never gets there.
static const double GUIDANCE_MAX_WEIGHT = 20.0;
static const int    GUIDANCE_MAX_OFFSET = 1000000;

// "score_tempo", quarter notes per minute (SPEC_NEGATIVE §10.2).
static const double SCORE_TEMPO_MIN = 20.0;
static const double SCORE_TEMPO_MAX = 300.0;
// --stop-runaway: a score is stuck after this many Vocal bars in a row without a
// note, or at this share of the score's token limit.
const int RUNAWAY_BARS    = 50;
const int RUNAWAY_PERCENT = 95;

// "score_temperature" (SPEC_NEGATIVE §12): above this the score is noise.
static const double SCORE_TEMPERATURE_MAX = 2.0;

struct Keyframe
{
	int    offset = 0;   // frames after the entry's frame
	double weight = 0;
};

struct GuidanceEntry
{
	int                   frame     = 0;
	bool                  has_style = false;
	std::string           style;               // the tags of the new positive prefix
	bool                  has[BRANCH_KINDS]  = { false, false };
	std::vector<Keyframe> curve[BRANCH_KINDS];
	bool                  reached   = false;   // the decode loop got this far
};

// The semantic codec's frame rate, and what SPEC_SECTIONS §2 allows a
// "lead_frames" and an "nth" to be.
static const double SEMANTIC_FPS      = 25.0;
static const int    SECTIONS_LEAD     = 35;
static const int    SECTIONS_MAX_LEAD = 250;
static const int    SECTIONS_MAX_NTH  = 999;

// SPEC_ACE §4: how long before a section is heard to begin its codes change hands (a word
// can begin some frames before the section's first note), how far behind the score's clock it is
// looked for first, and in what steps up to where after that.
static const int    CODES_LEAD       = 12;
static const int    CODES_LOOK       = 25;
static const int    CODES_LOOK_NEAR  = 50;      // as CODES_LOOK, where the section before was heard
static const int    CODES_LOOK_STEP  = 250;
static const float  MAP_SURE         = 0.5f;    // the score map's confidence in a section, to go by it
static const int    CODES_LOOK_LIMIT = 750;
// How far from where its section is heard an entry's own "frame" goes without a word.
static const int    CODES_FAR        = 50;

// SPEC_SECTIONS.md: one "sections" entry — the tags a named score label and
// everything after it is written under. The `against` curves are exactly a
// guidance entry's, so an entry compiles into one (sections_plan); the fields
// below the blank line are what resolving it against the score fills in.
struct SectionEntry
{
	std::string           section;                 // the label, as the score writes it after "% "
	int                   nth     = 1;             // which occurrence of it, 1-based
	std::string           style;                   // the tags from that label on
	int                   lead    = SECTIONS_LEAD; // frames before its bar line to swap at
	bool                  has[BRANCH_KINDS] = { false, false };
	std::vector<Keyframe> curve[BRANCH_KINDS];

	bool                  found   = false;   // the label turned up in the score
	int                   line    = 0;       // its 1-based line number in score.abc
	int                   bar     = 0;       // bars of Vocal written before it
	double                seconds = 0;       // where that bar starts, in seconds
	int                   frame   = 0;       // the semantic step the swap is at
};

// SPEC_HANDOVER §2/§4. What a "handover" entry may ask for, and the window the
// offset is measured over: two takes of one score share 2-3 % identical tokens
// at the lag one runs ahead of the other and next to none at every other lag.
static const double HANDOVER_SECONDS     = 5.0;   // the intrusion X, in seconds
static const double HANDOVER_MIN_SECONDS = 0.2;
static const double HANDOVER_MAX_SECONDS = 30.0;
static const int    HANDOVER_RANGE       = 100;   // lags tried either way
static const int    HANDOVER_SPAN        = 750;   // frames of song a rate is measured over
static const int    HANDOVER_LO          = 150;   // and never before this frame
static const double HANDOVER_MIN_Z       = 6.0;   // under this the peak is not believed
static const int    HANDOVER_MIN_HITS    = 6;     // nor under this many agreeing frames
static const int    HANDOVER_TAIL        = 25;    // frames a leg runs past the next cut

// SPEC_HANDOVER.md: one "handover" entry — where the song changes hands, and to
// which take of the same score. The fields below the blank line are filled in
// as the song is rendered, and are what handover.json records (§6).
struct HandoverEntry
{
	bool        has_frame = false;             // "frame": the base take's own timeline
	int         frame     = 0;
	bool        has_at    = false;             // or "at": a time in the base take's audio
	json        at_json;                       // as the request wrote it (§6)
	std::string section;                       // or a label, through stage 8's resolver
	int         nth       = 1;
	int         lead      = SECTIONS_LEAD;
	bool        has_style = false;             // the engine renders this style's take
	std::string style;
	std::string take;                          // or an earlier render's artifacts directory
	double      seconds   = HANDOVER_SECONDS;  // the intrusion X
	bool        auto_off  = true;              // "offset": "auto"
	int         offset    = 0;

	bool        found     = false;   // the label turned up in the base score
	int         line      = 0;       // its 1-based line number there
	int         bar       = 0;       // bars of Vocal written before it
	double      bar_seconds = 0;     // where that bar starts, in seconds
	int         cut       = 0;       // the frame the song changes hands at
	int         x         = 0;       // the intrusion, in frames
	size_t      idx       = 0;       // which take takes over
	double      z         = 0;       // how far the offset's peak stands out
	int         hits      = 0;       // frames of the window that agree at it
	bool        has_z     = false;   // a given offset is not measured
	bool        confident = true;
	int         measured  = 0;       // the lag that was not believed, when it was not
	bool        reached   = false;   // the song got as far as the cut
	int         gave      = 0;       // frames of the final song this leg contributed
	std::string note;                // why it was skipped, "" when it was not
};

// One take: a full render of one score under one style, and the stream a leg is
// forced through. `label` is the `take_<k>` the engine wrote it to, or the
// directory an entry named (SPEC_HANDOVER §2).
struct HandoverTake
{
	std::string          style;
	std::string          label;
	std::string          dir;      // "" for a take the engine renders
	std::string          score;    // its score.abc, held for the §2 comparison
	std::vector<int32_t> codes;    // empty until the engine has rendered it

	// What the log calls it: the last element of the path, as the keep line of
	// SPEC_KEEP §4 shows a file. handover.json carries the whole label.
	std::string name() const
	{
		return std::filesystem::path(label).filename().string();
	}
};

// The curve's weight `off` frames into its entry: linear between keyframes, the
// first weight before the first and the last weight after the last. Two
// keyframes at one offset are a step, and the later one wins at that offset —
// which is what the `off <= kf[i].offset` return gives, since the scan below
// stops on the *last* keyframe at or before `off` (§2.3).
static double curve_at(const std::vector<Keyframe> & kf, int off)
{
	size_t i = 0;
	while (i + 1 < kf.size() && kf[i + 1].offset <= off)
	{
		i++;
	}
	if (off <= kf[i].offset || i + 1 == kf.size())
	{
		return kf[i].weight;
	}
	const double span = kf[i + 1].offset - kf[i].offset;
	return kf[i].weight + (kf[i + 1].weight - kf[i].weight) * ((off - kf[i].offset) / span);
}

// Is the curve non-zero anywhere at or after `off`? A branch whose curve is not
// is dropped and stops being decoded — that is what keeps guidance's cost to the
// transition window (§4.3). The pieces are linear, so a piece whose two ends are
// both zero is zero throughout and the ends are all that has to be looked at.
static bool curve_needed_from(const std::vector<Keyframe> & kf, int off)
{
	if (kf.back().weight != 0)
	{
		return true;
	}
	for (size_t i = 0; i + 1 < kf.size(); i++)
	{
		if (kf[i + 1].offset < off)
		{
			continue;
		}
		if (curve_at(kf, std::max(off, kf[i].offset)) != 0 || kf[i + 1].weight != 0)
		{
			return true;
		}
	}
	return false;
}

// One entry of the "writers" block (SPEC_ACE §2): from this section on, whose turn
// it is to write the score, and the codes. The second block is filled in as the score is read.
struct WriterEntry
{
	std::string section;          // "" = from the start of the score, header included; "*" = the
	                              // section after the entry before, whatever it is
	int         nth   = 1;
	bool        ace   = false;    // the score; else YuE2
	bool        codes = false;    // the semantic codes likewise
	int         frame = -1;       // where the codes change hands, -1 = where the section is heard to
	int         lead  = CODES_LEAD;      // begin, and this many frames before

	bool        found   = false;
	int         line    = 0;      // 1-based line of the score the label is on
	std::string note    = "";     // why it could have none, or had none though its section came
	std::string label   = "";     // the section that came, and which of that name
	int         label_n = 0;
	double      seconds = 0;      // where its first bar starts by the score's clock
	int         cursor  = -1;     // of a cast: the frame at which the finished song's trace has it begin

	// A section the score has no label for, found by its words (writers_map): `line` is its block's.
	bool              mapped = false;
	int               bar    = 0;        // the bar of the block it begins in
	float             sure   = 0;        // the map's confidence
	std::vector<char> notes  = {};       // per note of the score: whether it is the section's
	std::string       why    = "";       // why it was not found that way

	bool ins = false;             // YuE2 has the score but for the Ins voice, which is ACE's (SPEC_ACE §3a)
};

// "writers" as a cast by section name (SPEC_ACE §2). Its entries are made as the score's labels come.
struct CastKey
{
	std::string name;             // a label, a label and which of that name, or "*"
	bool        ace  = false;
	int         lead = CODES_LEAD;
	int         met  = 0;         // the sections it decided on
	std::string why  = "";        // why it met none, if the lyrics have it
	bool        ins  = false;     // of the score: YuE2's but for the Ins voice, which is ACE's
};

struct WriterCast
{
	bool                 on = false;
	std::vector<CastKey> score;
	std::vector<CastKey> semantic;
};

struct Request
{
	std::string style;
	std::string lyrics;
	std::string cot        = "full";
	uint64_t    seed       = 831001;
	bool        has_abc    = false;
	std::string abc;
	bool        has_tpl    = false;   // "abc_template": SPEC_TEMPLATE.md
	std::string abc_template;
	bool        has_cfg    = false;
	double      cfg_scale  = 1.0;
	bool        has_negative = false;             // "negative_style": SPEC_NEGATIVE.md
	std::string negative_style;                   // the negative branch's [Tags]
	bool        negative_lyrics = false;          // the negative branch keeps the lyrics (§7)
	double      cfg_score  = 1.0;                 // "cfg_score": the abc phase's guidance (§8)
	bool        has_tempo  = false;               // "score_tempo": the forced Q: (§10)
	double      score_tempo = 0;                  // quarter notes per minute
	std::string score_key;                        // "score_key": the forced K: (§11), "" = the model's own
	double      score_temperature = 0;            // "score_temperature": the abc phase's (§12), 0 = the default
	bool        has_guidance = false;             // "guidance": SPEC_GUIDANCE.md
	std::vector<GuidanceEntry> guidance;
	bool        has_keep   = false;               // "semantic_keep": SPEC_KEEP.md
	std::string keep_file;                        // a semantic.npy of an earlier render
	int         keep_frames = 0;                  // N, how many of its leading codes to keep
	bool        has_sections = false;             // "sections": SPEC_SECTIONS.md
	std::vector<SectionEntry> sections;
	bool        has_handover = false;             // "handover": SPEC_HANDOVER.md
	std::vector<HandoverEntry> handover;
	json        handover_json;                    // the block as the request wrote it (§6)
	std::string base_take;                        // an earlier render to use as the base take
	json        ace;                              // "ace": SPEC_ACE.md §2, checked, null = absent
	bool        has_writers = false;              // "writers": likewise
	std::vector<WriterEntry> writers;             // as a list, or
	WriterCast  cast;                             // as a cast
	bool        writers_score = false;            // either of them says who writes the score
	std::string id         = "song";

	std::string text() const
	{
		return std::string(instruction(cot)) + "\n[Tags]\n" + style + "\n[Lyrics]\n" + lyrics + "\n";
	}

	// The blank branch of cfg_scale gets a prefix of its own (SPEC_NEGATIVE §3, §7).
	bool replaces_blank() const
	{
		return has_negative || negative_lyrics;
	}
};

// protocol.SongRequest.guidance: the effective cfg scalar, 1.01 for cot=off.
static double cfg_scalar(const Request & r)
{
	return r.has_cfg ? r.cfg_scale : (r.cot == "off" ? 1.01 : 1.0);
}

// Every cut of a "sections" request is a plain swap when no entry names an
// `against`: nothing is ever pushed against, so the song owns one KV stream all
// the way through and needs no rule about --parallel (SPEC_SECTIONS §4).
static bool sections_plain_swap(const std::vector<SectionEntry> & es)
{
	for (size_t i = 0; i < es.size(); i++)
	{
		if (es[i].has[BRANCH_PREVIOUS] || es[i].has[BRANCH_BLANK])
		{
			return false;
		}
	}
	return true;
}

// SPEC_NEGATIVE §8: the negative branch is decoded beside the score as well,
// from abc step 0. Absent, null and 1 are the unguided abc phase.
static bool score_guided(const Request & r)
{
	return r.cfg_score != 1.0;
}

// Either request form asks for branches beside the positive sequence.
static bool is_guided(const Request & r)
{
	if (r.has_sections)
	{
		return !sections_plain_swap(r.sections);
	}
	return r.has_guidance || cfg_scalar(r) != 1.0 || score_guided(r);
}

// SPEC_DRAFT §1: the requests a draft head cannot speculate for, "" when it
// can. A plain-swap "sections", a template and cot=off with cfg_scale 1 are
// fine; cot=off alone is guided (its cfg_scale defaults to 1.01).
static std::string draft_request_error(const Request & r)
{
	if (is_guided(r))
	{
		return "--draft does not support guidance (guidance, cfg_scale, cfg_score or "
		       "sections with an \"against\"; cot=off needs \"cfg_scale\": 1)";
	}
	if (r.has_keep)
	{
		return "--draft does not support \"semantic_keep\"";
	}
	if (r.has_handover)
	{
		return "--draft does not support \"handover\"";
	}
	if (r.has_writers)
	{
		return "--draft does not support \"writers\"";
	}
	return "";
}

// The entries the decode loop runs, so that both request forms are one
// mechanism: plain `cfg_scale = c` is the blank branch live from semantic step 0
// with the constant weight c - 1 (SPEC_GUIDANCE §2.2).
static std::vector<GuidanceEntry> guidance_plan(const Request & r)
{
	if (r.has_guidance)
	{
		return r.guidance;
	}
	std::vector<GuidanceEntry> out;
	const double               c = cfg_scalar(r);
	if (c != 1.0)
	{
		GuidanceEntry g;
		Keyframe      k;
		k.offset             = 0;
		k.weight             = c - 1.0;
		g.has[BRANCH_BLANK]  = true;
		g.curve[BRANCH_BLANK].push_back(k);
		out.push_back(g);
	}
	return out;
}

// The guidance entries a "sections" request compiles into: one per entry, in
// order, the frame still unknown — the score phase fills it in when it finds the
// label (SPEC_SECTIONS §3). Built before the score is written, so the context is
// sized on every entry's prefix head like any guided song's, and compacted down
// to the entries that were found once it is (sections_compile).
static std::vector<GuidanceEntry> sections_plan(const std::vector<SectionEntry> & es)
{
	std::vector<GuidanceEntry> out;
	for (size_t i = 0; i < es.size(); i++)
	{
		GuidanceEntry g;
		g.frame     = es[i].frame;
		g.has_style = true;
		g.style     = es[i].style;
		for (int k = 0; k < BRANCH_KINDS; k++)
		{
			g.has[k]   = es[i].has[k];
			g.curve[k] = es[i].curve[k];
		}
		out.push_back(g);
	}
	return out;
}

// ------------------------------------------------------------------ utils ---

static void quiet_log(enum ggml_log_level level, const char * text, void * /*user*/)
{
	if (level >= GGML_LOG_LEVEL_WARN)
	{
		fputs(text, stderr);
	}
}

// die() with the message handed back instead of printed: a batch validates every
// request before the model loads, and --continue-on-error turns a bad one into a
// recorded status rather than an exit.
static std::string strf(const char * fmt, ...)
{
	char    buf[2048];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	return buf;
}

// draft_request_error's counterpart for the process-wide flags, at the clamped
// parallel (SPEC_DRAFT §1).
static std::string draft_params_error(bool greedy, bool verify_sampler, bool prefix_only,
	int parallel)
{
	if (greedy)
	{
		return "--draft does not support --greedy";
	}
	if (verify_sampler)
	{
		return "--draft does not support --verify-sampler";
	}
	if (prefix_only)
	{
		return "--draft does not support --prefix-only";
	}
	if (parallel > 1)
	{
		return strf("--draft needs --parallel 1 (this batch decodes %d songs side by side)",
		            parallel);
	}
	return "";
}

// -------------------------------------------------------- score templates ---

// SPEC_TEMPLATE.md. A template is score text in which a `%%yue2-gen` line is a
// hole the model writes, and `%%yue2-primer-begin` / `%%yue2-primer-end` bracket
// lines that are fed as context and then dropped from the emitted score.
//
// Everything in this section is pure text work — no llama, no Request — so the
// bar counter the holes are validated against can be table-tested on its own
// (tests/bars.cpp).

// Attempts at one hole before it is filled with rests.
static const int TEMPLATE_ATTEMPTS = 4;

// The largest `bars=N` a hole may ask for.
static const int TEMPLATE_MAX_BARS = 9999;

// What a `ZN|\n` rest-fill costs, for the context arithmetic below.
static const int TEMPLATE_REST_TOKENS = 6;

// The emitted score is re-tokenized in one go at the end, so BPE merges across
// the segment seams make it a few tokens shorter or longer than the sum of the
// pieces the abc phase counted. The context guard carries this much slack.
static const int TEMPLATE_SEAM_MARGIN = 64;

enum TplKind { TPL_GIVEN, TPL_PRIMER, TPL_HOLE, TPL_CONTINUE, TPL_CHORDS };

// What a forced stretch of score counts for: score text (fed and emitted), a
// primer (fed only), or the out-of-order feed of a `%%yue2-chords` directive,
// which is rolled back before anything is emitted.
enum GiveKind { GIVE_SCORE, GIVE_PRIMER, GIVE_SCRATCH };

// The `M:` and `L:` a bar's length is measured against, with ABC's defaults.
struct Meter
{
	int m_num = 4;
	int m_den = 4;
	int l_num = 1;
	int l_den = 8;
};

struct TplSeg
{
	TplKind     kind = TPL_GIVEN;
	std::string text;            // given / primer: whole lines, newlines kept
	                             // chords: the two lines below it (`B`), newlines kept
	std::string head;            // chords: the voice header line above it (`A`)
	int         bars = 0;        // hole / chords: the bar count its line must have
	std::string above;           // hole / chords: the body line the budget scales from
	Meter       meter;           // hole / chords: the meter in force where it sits
	bool        ace  = false;    // continue: ACE Music writes the rest (%%ace-continue)
};

struct BarCount
{
	int bars      = 0;   // bars holding at least one note or rest
	int offlength = 0;   // of those, how many do not hold M:/L: note units
};

static long long gcd_ll(long long a, long long b)
{
	while (b != 0)
	{
		const long long t = a % b;
		a = b;
		b = t;
	}
	return a < 0 ? -a : a;
}

static void add_frac(long long & num, long long & den, long long n, long long d)
{
	num = num * d + n * den;
	den = den * d;
	const long long g = gcd_ll(num, den);
	if (g > 1)
	{
		num /= g;
		den /= g;
	}
}

static bool is_note_letter(char c)
{
	return (c >= 'a' && c <= 'g') || (c >= 'A' && c <= 'G');
}

// A body line is a line that carries music: not a comment, and not a `K:`-style
// field — which is also what rules out `w:` lyrics and the `V:` voice switches.
static bool is_body_line(const std::string & line)
{
	const size_t i = line.find_first_not_of(" \t\r");
	if (i == std::string::npos || line[i] == '%')
	{
		return false;
	}
	return !(i + 1 < line.size() && isalpha((unsigned char) line[i]) && line[i + 1] == ':');
}

// Removes what the bar counter must not see: `"..."` chord symbols, `!...!`
// decorations and `[K:...]` inline fields — the letter-colon test is what keeps
// a `[CEG]` chord. An unquoted `%` ends the line: the rest is a comment.
//
// Both delimiters are only honoured when they close. An unpaired `"` or `!`
// used to swallow everything after it, which silently turned a bar into none.
// A decoration is a short word, so `!` closes before the next space or bar line
// or it is not a decoration at all.
static std::string strip_line(const std::string & line)
{
	std::string out;
	for (size_t i = 0; i < line.size(); i++)
	{
		const char c = line[i];
		if (c == '%')
		{
			break;
		}
		if (c == '"')
		{
			const size_t end = line.find('"', i + 1);
			if (end != std::string::npos)
			{
				i = end;
				continue;
			}
		} else if (c == '!') {
			const size_t end = line.find_first_of("! |", i + 1);
			if (end != std::string::npos && line[end] == '!')
			{
				i = end;
				continue;
			}
		} else if (c == '[' && i + 2 < line.size() &&
		           isalpha((unsigned char) line[i + 1]) && line[i + 2] == ':') {
			const size_t end = line.find(']', i + 1);
			if (end != std::string::npos)
			{
				i = end;
				continue;
			}
		}
		out.push_back(c);
	}
	return out;
}

static size_t bar_line_at(const std::string & s, size_t i);

// The Vocal voice of a score so far, or another: its bars, and how many of the last ones
// in a row hold no note. `Zn` is n bars. What --stop-runaway watches.
struct VocalBars
{
	int bars   = 0;
	int unsung = 0;
};

static VocalBars vocal_bars(const std::string & score, const std::string & voice = "Vocal")
{
	VocalBars   out;
	bool        vocal = false;
	size_t      at    = 0;
	while (at < score.size())
	{
		const size_t      nl   = std::min(score.find('\n', at), score.size());
		const std::string line = score.substr(at, nl - at);
		at = nl + 1;
		if (line.compare(0, 2, "V:") == 0)
		{
			const size_t name = line.find_first_not_of(" \t", 2);
			vocal = name != std::string::npos && line.compare(name, voice.size(), voice) == 0;
			continue;
		}
		if (!vocal || !is_body_line(line))
		{
			continue;
		}

		const std::string s     = strip_line(line);
		int               rests = 0;       // bars the one being read is worth if nothing is sung
		bool              sung  = false;
		size_t            i     = 0;
		while (i <= s.size())
		{
			const size_t bl = i < s.size() ? bar_line_at(s, i) : 1;
			if (bl > 0)
			{
				out.bars   += sung ? 1 : rests;
				out.unsung  = sung ? 0 : out.unsung + rests;
				rests = 0;
				sung  = false;
				i += bl;
				continue;
			}
			const char c = s[i++];
			if (is_note_letter(c))
			{
				sung = true;
			} else if (c == 'z' || c == 'x') {
				rests = std::max(rests, 1);
			} else if (c == 'Z' || c == 'X') {
				int n = 0;
				while (i < s.size() && isdigit((unsigned char) s[i]) && n < 100000)
				{
					n = n * 10 + (s[i++] - '0');
				}
				rests += std::max(n, 1);
			}
		}
	}
	return out;
}

// Whether the lyrics hold anything to sing besides [section] labels: a song that
// is meant to be instrumental has a Vocal voice of rests and is not stuck.
static bool has_words(const std::string & lyrics)
{
	bool label = false;
	for (const char c : lyrics)
	{
		if (c == '[')
		{
			label = true;
		} else if (c == ']' || c == '\n') {
			label = false;
		} else if (!label && (isalnum((unsigned char) c) || (unsigned char) c >= 0x80)) {
			return true;
		}
	}
	return false;
}

// The length of the bar line at `i`, or 0. `|`, `||`, `|]`, `[|`, `|:`, `:|` and
// `::` each count as one bar line (SPEC_TEMPLATE §4).
static size_t bar_line_at(const std::string & s, size_t i)
{
	const char c = s[i];
	const char d = i + 1 < s.size() ? s[i + 1] : '\0';
	if (c == '|')
	{
		return d == '|' || d == ']' || d == ':' ? 2 : 1;
	}
	if ((c == '[' || c == ':') && d == '|')
	{
		return 2;
	}
	return c == ':' && d == ':' ? 2 : 0;
}

// ABC note length after the pitch: `2`, `/2`, `/`, `//`, `3/2`.
static void parse_length(const std::string & s, size_t & i, long long & num, long long & den)
{
	num = 1;
	den = 1;
	long long v   = 0;
	bool      got = false;
	while (i < s.size() && isdigit((unsigned char) s[i]) && v < 100000)
	{
		v   = v * 10 + (s[i++] - '0');
		got = true;
	}
	if (got && v > 0)
	{
		num = v;
	}
	if (i < s.size() && s[i] == '/')
	{
		long long halves = 0;
		while (i < s.size() && s[i] == '/')
		{
			i++;
			halves++;
		}
		long long d  = 0;
		bool      gd = false;
		while (i < s.size() && isdigit((unsigned char) s[i]) && d < 100000)
		{
			d  = d * 10 + (s[i++] - '0');
			gd = true;
		}
		den = gd && d > 0 ? d : (1LL << std::min<long long>(halves, 20));
	}
}

// SPEC_TEMPLATE §4: a bar is a maximal run between bar lines that holds at least
// one note or rest; `Z` is one bar and `Zn` is n; a trailing run with no closing
// bar line still counts. Bar *length* is measured beside the count but is never
// a reason to reject a line — the reference model's own scores are not always
// exact and the semantic stage follows the score loosely.
//
// Broken rhythm (`a>b`) needs no handling: it moves duration from one note to
// its neighbour and leaves the bar's total alone.
static BarCount count_bars(const std::string & line, const Meter & m)
{
	const std::string s = strip_line(line);

	// note units per bar, as a multiple of L:
	const long long tgt_num = (long long) m.m_num * m.l_den;
	const long long tgt_den = (long long) m.m_den * m.l_num;

	BarCount  out;
	long long num      = 0;   // units of the bar being scanned
	long long den      = 1;
	int       extra    = 0;   // bars a multi-measure rest adds to it
	bool      sounded  = false;
	int       tup_left = 0;
	long long tup_num  = 1;
	long long tup_den  = 1;

	auto take_note = [&](size_t & j)
	{
		long long n = 1;
		long long d = 1;
		parse_length(s, j, n, d);
		if (tup_left > 0)
		{
			n *= tup_num;
			d *= tup_den;
			tup_left--;
		}
		add_frac(num, den, n, d);
		sounded = true;
	};

	auto close_bar = [&]()
	{
		if (!sounded)
		{
			return;
		}
		out.bars += 1 + extra;
		if (extra == 0 && num != 0 && num * tgt_den != tgt_num * den)
		{
			out.offlength++;
		}
		num     = 0;
		den     = 1;
		extra   = 0;
		sounded = false;
	};

	size_t i = 0;
	while (i < s.size())
	{
		const size_t bl = bar_line_at(s, i);
		if (bl > 0)
		{
			close_bar();
			i += bl;
			continue;
		}
		const char c = s[i];
		if (c == '{')
		{
			// grace notes carry no time of their own
			const size_t end = s.find('}', i + 1);
			i = end == std::string::npos ? s.size() : end + 1;
			continue;
		}
		if (c == '(' && i + 1 < s.size() && isdigit((unsigned char) s[i + 1]))
		{
			// (p[:q[:r]] — p notes in the time of q, over the next r notes.
			long long v[3] = {0, 0, 0};
			int       n    = 0;
			i++;
			while (true)
			{
				while (i < s.size() && isdigit((unsigned char) s[i]) && v[n] < 1000)
				{
					v[n] = v[n] * 10 + (s[i++] - '0');
				}
				if (n == 2 || i >= s.size() || s[i] != ':')
				{
					break;
				}
				i++;
				n++;
			}
			if (v[0] > 0)
			{
				tup_den  = v[0];
				tup_num  = v[1] > 0 ? v[1] : (v[0] == 2 || v[0] == 4 || v[0] == 8 ? 3 : 2);
				tup_left = (int) (v[2] > 0 ? v[2] : v[0]);
			}
			continue;
		}
		if (c == 'Z')
		{
			i++;
			long long n   = 0;
			bool      got = false;
			while (i < s.size() && isdigit((unsigned char) s[i]) && n < 100000)
			{
				n   = n * 10 + (s[i++] - '0');
				got = true;
			}
			extra  += (int) ((got && n > 0 ? n : 1) - 1);
			sounded = true;
			continue;
		}
		if (c == '[')
		{
			// `[1` / `[2` are repeat endings, not chords, and the bars inside
			// them are bars. A real chord closes inside its own bar; a `[` that
			// does not is an ordinary character, so an unclosed one cannot
			// swallow the bar lines after it.
			if (i + 1 < s.size() && isdigit((unsigned char) s[i + 1]))
			{
				i++;
				while (i < s.size() && isdigit((unsigned char) s[i]))
				{
					i++;
				}
				continue;
			}
			const size_t end = s.find_first_of("]|", i + 1);
			if (end == std::string::npos || s[end] != ']')
			{
				i++;
				continue;
			}
			// a chord sounds as one note; its length follows the `]`
			i = end + 1;
			take_note(i);
			continue;
		}
		if (is_note_letter(c) || c == 'z' || c == 'x')
		{
			i++;
			while (i < s.size() && (s[i] == ',' || s[i] == '\''))
			{
				i++;
			}
			take_note(i);
			continue;
		}
		i++;
	}
	close_bar();
	return out;
}

// `M:` and `L:` as a header field line gives them. `C` is 4/4 and `C|` is 2/2.
static void read_meter_field(const std::string & line, Meter & m)
{
	std::string v = line.substr(2);
	const size_t a = v.find_first_not_of(" \t");
	const size_t b = v.find_last_not_of(" \t\r");
	v = a == std::string::npos ? std::string() : v.substr(a, b - a + 1);
	if (v.empty())
	{
		return;
	}
	int num = 0;
	int den = 0;
	if (v[0] == 'C')
	{
		num = v.size() > 1 && v[1] == '|' ? 2 : 4;
		den = num;
	} else if (sscanf(v.c_str(), "%d/%d", &num, &den) != 2 || num <= 0 || den <= 0) {
		return;
	}
	if (line[0] == 'M')
	{
		m.m_num = num;
		m.m_den = den;
	} else {
		m.l_num = num;
		m.l_den = den;
	}
}

static bool starts_with(const std::string & s, const char * prefix)
{
	const size_t n = strlen(prefix);
	return s.size() >= n && s.compare(0, n, prefix) == 0;
}

// `%%yue2-gen` and `%%yue2-chords` take nothing, or `bars=N` with real
// whitespace between the two — `%%yue2-genbars=3` is a typo, not a directive
// with an argument. `bars` comes back 0 when the directive carries no argument
// (the caller's default applies); the return is "" or the reason it is not one.
static std::string parse_bars_arg(const std::string & trimmed, const char * name, size_t lineno,
	int & bars)
{
	bars = 0;

	const std::string args = trimmed.substr(strlen(name));
	if (!args.empty() && args.find_first_of(" \t") != 0)
	{
		return strf("line %zu: unknown directive \"%s\"", lineno, trimmed.c_str());
	}
	const size_t arg = args.find_first_not_of(" \t");
	if (arg == std::string::npos)
	{
		return "";
	}
	const std::string value = args.substr(arg);
	if (!starts_with(value, "bars="))
	{
		return strf("line %zu: %s takes nothing but bars=N (got \"%s\")",
		            lineno, name, value.c_str());
	}
	// strtol, not sscanf: %d on an overflowing literal is undefined.
	errno = 0;
	const char * digits = value.c_str() + strlen("bars=");
	char *       endp   = nullptr;
	const long   n      = strtol(digits, &endp, 10);
	if (errno != 0 || endp == digits || *endp != '\0')
	{
		return strf("line %zu: %s takes nothing but bars=N (got \"%s\")",
		            lineno, name, value.c_str());
	}
	if (n < 1 || n > TEMPLATE_MAX_BARS)
	{
		return strf("line %zu: bars=%ld — a hole holds between 1 and %d bars",
		            lineno, n, TEMPLATE_MAX_BARS);
	}
	bars = (int) n;
	return "";
}

// A line as the *tests* see it. What is fed to the model is always the line
// exactly as the template wrote it, `\r` and all.
static std::string trim_line(const std::string & line)
{
	const size_t head = line.find_first_not_of(" \t");
	const size_t tail = line.find_last_not_of(" \t\r");
	return head == std::string::npos ? std::string() : line.substr(head, tail - head + 1);
}

// A `V:` voice header, the only line a `%%yue2-chords` directive may sit between.
static bool is_voice_line(const std::string & trimmed)
{
	return starts_with(trimmed, "V:");
}

// Splits a template into the ordered segments the abc phase walks. Returns "" or
// the reason the template is not usable; every request error of SPEC_TEMPLATE §2
// is reported here, before anything loads.
static std::string parse_template(const std::string & text, std::vector<TplSeg> & segs)
{
	segs.clear();

	Meter       meter;
	std::string above;        // nearest given body line above the next hole
	bool        in_primer = false;
	size_t      lineno    = 0;
	size_t      i         = 0;
	while (i < text.size())
	{
		const size_t      nl    = text.find('\n', i);
		const size_t      stop  = nl == std::string::npos ? text.size() : nl;
		const std::string whole = text.substr(i, (nl == std::string::npos ? text.size() : nl + 1) - i);
		std::string       line  = text.substr(i, stop - i);
		i = nl == std::string::npos ? text.size() : nl + 1;
		lineno++;

		const std::string trimmed = trim_line(line);
		// Past %%yue2-continue or %%ace-continue the score is the model's: nothing may follow it but
		// blank lines (§2).
		if (!segs.empty() && segs.back().kind == TPL_CONTINUE)
		{
			if (!trimmed.empty())
			{
				return strf("line %zu: %%%%%s-continue must be the template's last line", lineno, segs.back().ace ? "ace" : "yue2");
			}
			continue;
		}
		if (!starts_with(trimmed, "%%yue2-") && !starts_with(trimmed, "%%ace-"))
		{
			// A primer is context, not score: it may not decide a hole's meter or
			// its default bar count (SPEC_TEMPLATE §2 — the block is dropped, so a
			// default taken from it would refer to a line the score never holds).
			if (!in_primer)
			{
				if (starts_with(trimmed, "M:") || starts_with(trimmed, "L:"))
				{
					read_meter_field(trimmed, meter);
				}
				if (is_body_line(trimmed))
				{
					above = trimmed;
				}
			}
			const TplKind kind = in_primer ? TPL_PRIMER : TPL_GIVEN;
			if (segs.empty() || segs.back().kind != kind)
			{
				TplSeg seg;
				seg.kind = kind;
				segs.push_back(seg);
			}
			segs.back().text += whole;
			continue;
		}

		if (trimmed == "%%yue2-primer-begin")
		{
			if (in_primer)
			{
				return strf("line %zu: %%%%yue2-primer-begin inside a primer block", lineno);
			}
			in_primer = true;
			continue;
		}
		if (trimmed == "%%yue2-primer-end")
		{
			if (!in_primer)
			{
				return strf("line %zu: %%%%yue2-primer-end without a primer block", lineno);
			}
			in_primer = false;
			continue;
		}
		if (trimmed == "%%yue2-continue" || trimmed == "%%ace-continue")
		{
			if (in_primer)
			{
				return strf("line %zu: %s inside a primer block", lineno, trimmed.c_str());
			}
			TplSeg seg;
			seg.kind = TPL_CONTINUE;
			seg.ace  = trimmed == "%%ace-continue";
			segs.push_back(seg);
			continue;
		}
		if (starts_with(trimmed, "%%yue2-chords"))
		{
			if (in_primer)
			{
				return strf("line %zu: %%%%yue2-chords inside a primer block — a primer "
				            "holds given lines only", lineno);
			}

			TplSeg seg;
			seg.kind  = TPL_CHORDS;
			seg.meter = meter;
			const std::string err = parse_bars_arg(trimmed, "%%yue2-chords", lineno, seg.bars);
			if (!err.empty())
			{
				return err;
			}

			// `A`, the voice header above it, is peeled off the given segment it
			// ends: the decode checkpoints there, and that has to be a segment
			// boundary (SPEC_TEMPLATE §2).
			if (segs.empty() || segs.back().kind != TPL_GIVEN)
			{
				return strf("line %zu: %%%%yue2-chords must sit directly under a given "
				            "V: voice header", lineno);
			}
			std::string & prev  = segs.back().text;
			size_t        start = 0;
			if (prev.size() >= 2)
			{
				const size_t cut = prev.rfind('\n', prev.size() - 2);
				start = cut == std::string::npos ? 0 : cut + 1;
			}
			seg.head = prev.substr(start);
			if (!is_voice_line(trim_line(seg.head)))
			{
				return strf("line %zu: %%%%yue2-chords must sit directly under a given "
				            "V: voice header (the line above it is \"%s\")",
				            lineno, trim_line(seg.head).c_str());
			}
			prev.erase(start);
			if (prev.empty())
			{
				segs.pop_back();
			}

			// `B`, the other voice's header and its body line, immediately below.
			std::string body;
			for (int k = 0; k < 2; k++)
			{
				if (i >= text.size())
				{
					return strf("line %zu: %%%%yue2-chords needs the other voice's V: "
					            "header and its body line below it", lineno);
				}
				const size_t      bnl   = text.find('\n', i);
				const size_t      bstop = bnl == std::string::npos ? text.size() : bnl;
				const std::string bwhole = text.substr(i, (bnl == std::string::npos
				                                           ? text.size() : bnl + 1) - i);
				const std::string bline = trim_line(text.substr(i, bstop - i));
				i = bnl == std::string::npos ? text.size() : bnl + 1;
				lineno++;
				if (starts_with(bline, "%%yue2-"))
				{
					return strf("line %zu: %%%%yue2-chords needs the other voice's V: "
					            "header and its body line below it, not \"%s\"",
					            lineno, bline.c_str());
				}
				if (k == 0 ? !is_voice_line(bline) : !is_body_line(bline))
				{
					return strf("line %zu: %%%%yue2-chords needs the other voice's V: "
					            "header and its body line below it (got \"%s\")",
					            lineno, bline.c_str());
				}
				seg.text += bwhole;
				if (k == 1)
				{
					body = bline;
				}
			}
			seg.above = body;
			above     = body;
			if (seg.bars == 0)
			{
				seg.bars = count_bars(body, meter).bars;
				if (seg.bars < 1)
				{
					return strf("line %zu: the body line below holds no bars; give "
					            "%%%%yue2-chords an explicit bars=N", lineno);
				}
			}
			segs.push_back(seg);
			continue;
		}
		if (!starts_with(trimmed, "%%yue2-gen"))
		{
			return strf("line %zu: unknown directive \"%s\"", lineno, trimmed.c_str());
		}
		if (in_primer)
		{
			return strf("line %zu: %%%%yue2-gen inside a primer block — a primer holds "
			            "given lines only", lineno);
		}

		TplSeg seg;
		seg.kind  = TPL_HOLE;
		seg.above = above;
		seg.meter = meter;

		const std::string err = parse_bars_arg(trimmed, "%%yue2-gen", lineno, seg.bars);
		if (!err.empty())
		{
			return err;
		}
		if (seg.bars == 0)
		{
			if (above.empty())
			{
				return strf("line %zu: %%%%yue2-gen needs bars=N — there is no body line "
				            "above it to take the bar count from (a primer block's lines "
				            "do not count: they never reach the score)", lineno);
			}
			seg.bars = count_bars(above, meter).bars;
			if (seg.bars < 1)
			{
				return strf("line %zu: the body line above holds no bars; give %%%%yue2-gen "
				            "an explicit bars=N", lineno);
			}
		}
		segs.push_back(seg);
	}

	if (in_primer)
	{
		return "the last %%yue2-primer-begin was never closed by %%yue2-primer-end";
	}
	return "";
}

// --------------------------------------------------------- score sections ---

// SPEC_SECTIONS.md. A planner-written score marks its sections with a comment
// line of its own — `% intro`, `% verse`, `% chorus`, `% interlude`, `% bridge`,
// `% outro` — and a "sections" entry names one of them. What the semantic phase
// needs is *when* that label is, so the clock below walks the score line by line
// and keeps the bar count and the elapsed seconds of the `V: Vocal` voice, which
// is the one that carries the song's bars.
//
// Pure text work, like the template parser above it: the same clock runs over a
// score as the model writes it (Runner::sections_token) and over a score the
// request gave in "abc" (sections_locate), and it is table-tested on its own
// (tests/guidance.cpp).
struct ScoreClock
{
	Meter     meter;                  // M:/L: in force, inline [M:…] included
	long long q_num   = 1;            // the note Q: counts, …
	long long q_den   = 4;            // … as a fraction of a whole note, …
	double    q_bpm   = 120;          // … and how many of them go by in a minute
	bool      vocal   = true;         // the voice the body lines belong to
	int       line    = 0;            // completed lines, the last one included
	int       bars    = 0;            // bars of Vocal completed
	double    seconds = 0;            // where the next bar starts
	std::unordered_map<std::string, int> seen;   // label lines, by name
};

// Seconds of one bar of `m` at the tempo the clock carries: a bar is m_num/m_den
// of a whole note, and `Q:` says how many q_num/q_den notes go by in a minute.
static double bar_seconds(const ScoreClock & c, const Meter & m)
{
	if (c.q_bpm <= 0 || c.q_num <= 0 || c.q_den <= 0 || m.m_den <= 0)
	{
		return 0;
	}
	return 60.0 * ((double) m.m_num * c.q_den) / ((double) m.m_den * (double) c.q_num) / c.q_bpm;
}

// `Q:` as the planner writes it (`Q:1/4=120`), plus ABC's other forms: a bare
// `Q:120` counts unit note lengths, and a quoted label is not a tempo.
static void read_tempo_field(const std::string & line, ScoreClock & c)
{
	std::string  v = line.substr(2);
	const size_t q = v.find('"');
	if (q != std::string::npos)
	{
		v.erase(q);
	}
	long long num = 0;
	long long den = 0;
	double    bpm = 0;
	if (sscanf(v.c_str(), " %lld/%lld = %lf", &num, &den, &bpm) == 3)
	{
		if (num > 0 && den > 0 && bpm > 0)
		{
			c.q_num = num;
			c.q_den = den;
			c.q_bpm = bpm;
		}
		return;
	}
	if (sscanf(v.c_str(), " %lf", &bpm) == 1 && bpm > 0)
	{
		c.q_num = c.meter.l_num;
		c.q_den = c.meter.l_den;
		c.q_bpm = bpm;
	}
}

// The bars one body line holds and what they take, honouring an inline `[M:…]`:
// the line is cut at the bar line the change follows and each piece counted
// under the meter in force over it. A change that does not sit at a bar line
// takes effect at the next one — the bar it is inside keeps the length it
// started with — which is also what keeps a cut from counting one bar twice.
static int body_line_clock(const std::string & line, ScoreClock & c, double & seconds)
{
	int    bars  = 0;
	size_t start = 0;   // the piece being measured starts here
	size_t open  = 0;   // and the bar inside it starts here
	seconds = 0;

	auto take = [&](const std::string & piece)
	{
		const BarCount bc = count_bars(piece, c.meter);
		bars    += bc.bars;
		seconds += bc.bars * bar_seconds(c, c.meter);
	};

	for (size_t i = 0; i < line.size(); i++)
	{
		const char ch = line[i];
		if (ch == '%')
		{
			break;
		}
		// The two delimiters count_bars honours, so that a `|` inside a chord
		// symbol or a decoration is not taken for a bar line here either.
		if (ch == '"' || ch == '!')
		{
			const size_t end = ch == '"' ? line.find('"', i + 1)
			                             : line.find_first_of("! |", i + 1);
			if (end != std::string::npos && line[end] == ch)
			{
				i = end;
			}
			continue;
		}
		const size_t bl = bar_line_at(line, i);
		if (bl > 0)
		{
			i    += bl - 1;
			open  = i + 1;
			continue;
		}
		if (ch != '[' || i + 3 >= line.size() || line[i + 1] != 'M' || line[i + 2] != ':')
		{
			continue;
		}
		const size_t end = line.find(']', i + 3);
		if (end == std::string::npos)
		{
			continue;
		}
		take(line.substr(start, open - start));
		start = open;
		read_meter_field("M:" + line.substr(i + 3, end - i - 3), c.meter);
		i = end;
	}
	take(line.substr(start));
	return bars;
}

// One completed score line, without its newline. Returns the label it is —
// `% verse` comes back as "verse" — or "" for anything else.
static std::string clock_line(ScoreClock & c, const std::string & line)
{
	c.line++;
	const size_t i = line.find_first_not_of(" \t\r");
	if (i == std::string::npos)
	{
		return "";
	}
	if (line[i] == '%')
	{
		// `%%…` is a directive, not a label, and a label is a name and nothing
		// else — the vocabulary of §6's survey.
		if (i + 1 < line.size() && line[i + 1] == '%')
		{
			return "";
		}
		const size_t a = line.find_first_not_of(" \t", i + 1);
		const size_t b = line.find_last_not_of(" \t\r");
		if (a == std::string::npos || a > b)
		{
			return "";
		}
		const std::string name = line.substr(a, b - a + 1);
		c.seen[name]++;
		return name;
	}
	if (i + 1 < line.size() && isalpha((unsigned char) line[i]) && line[i + 1] == ':')
	{
		// A field line. The ones that move the clock are the meter, the unit note
		// length, the tempo and the voice switch; a `V:` with fields behind it is
		// the header's own definition and names the same voice.
		if (line[i] == 'M' || line[i] == 'L')
		{
			read_meter_field(line.substr(i), c.meter);
		} else if (line[i] == 'Q') {
			read_tempo_field(line.substr(i), c);
		} else if (line[i] == 'V') {
			const size_t a = line.find_first_not_of(" \t", i + 2);
			const size_t b = a == std::string::npos ? a : line.find_first_of(" \t\r", a);
			c.vocal = a != std::string::npos &&
			          line.substr(a, b == std::string::npos ? b : b - a) == "Vocal";
		}
		return "";
	}
	if (!c.vocal)
	{
		return "";
	}
	double seconds = 0;
	c.bars    += body_line_clock(line, c, seconds);
	c.seconds += seconds;
	return "";
}

// The score's header as the model writes it, read one token's text at a time
// (SPEC_NEGATIVE §9.2, §10.2). It is over at the newline that ends the first
// `K:` line, or — a header that never writes one — at the first sign of a body:
// a line opening with `%` or `|`, a `|` in a line that is not a field (`M:C|`
// is one), or a line opening with `V` once a line that is not a field has gone
// by. Pure text work, table-tested in
// tests/guidance.cpp.
enum HeaderState { HEADER_OPEN, HEADER_KEY, HEADER_BODY };
enum HeaderCut   { CUT_NONE, CUT_TEMPO, CUT_INSERT, CUT_KEY, CUT_KEY_INSERT };

struct HeaderWatch
{
	HeaderState state = HEADER_OPEN;
	std::string line;              // the line being written, as far as it has come
	bool        loose = false;     // a completed line that is not a field
	bool        tempo = false;     // a line has opened with `Q:`
	HeaderCut   cut   = CUT_NONE;  // why the last scan stopped short
};

static bool field_line(const std::string & line)
{
	return line.size() >= 2 && isalpha((unsigned char) line[0]) && line[1] == ':';
}

// Reads `text` into the watch and returns how much of it was read: all of it,
// or less when the header closed inside it (the rest is body) or when a forced
// field wants the text cut there. With `force` (a score_tempo job) CUT_TEMPO
// stops right after a line's opening `Q:`, and CUT_INSERT before the first
// character of a line that would close a header that has had no `Q:` line.
// With `force_key` (a score_key job, §11) CUT_KEY stops right after the opening
// `K:`, and CUT_KEY_INSERT before a line that would open the body without one.
static size_t header_scan(HeaderWatch & w, const std::string & text, bool force, bool force_key = false)
{
	w.cut = CUT_NONE;
	for (size_t i = 0; i < text.size() && w.state == HEADER_OPEN; i++)
	{
		const char c = text[i];
		if (c == '\n')
		{
			if (starts_with(w.line, "K:"))
			{
				w.state = HEADER_KEY;
				return i + 1;
			}
			w.loose = w.loose || (!w.line.empty() && !field_line(w.line));
			w.line.clear();
			continue;
		}
		if (w.line.empty() && (c == 'K' || c == '%' || c == '|' || (c == 'V' && w.loose)))
		{
			if (force && !w.tempo)
			{
				w.cut = CUT_INSERT;
				return i;
			}
			if (c != 'K')
			{
				if (force_key)
				{
					w.cut = CUT_KEY_INSERT;
					return i;
				}
				w.state = HEADER_BODY;
				return i + 1;
			}
		}
		w.line += c;
		if (c == '|' && !field_line(w.line))
		{
			w.state = HEADER_BODY;
			return i + 1;
		}
		if (w.line == "Q:")
		{
			w.tempo = true;
			if (force)
			{
				w.cut = CUT_TEMPO;
				return i + 1;
			}
		}
		if (force_key && w.line == "K:")
		{
			w.cut = CUT_KEY;
			return i + 1;
		}
	}
	return text.size();
}

// What a cut of header_scan puts into the header (SPEC_NEGATIVE §10.2, §11): the
// rest of a line whose `Q:` / `K:` the writer has begun, or a whole line.
struct ForcedLine
{
	const char * field;
	std::string  value;
	std::string  text;    // what follows the cut, newline included
	bool         insert;
	std::string  wrote;   // of the token cut, what the writer had behind the field
};

static ForcedLine forced_line(const Request & r, HeaderCut cut, const std::string & piece, size_t at)
{
	const bool   key    = cut == CUT_KEY || cut == CUT_KEY_INSERT;
	const bool   insert = cut == CUT_INSERT || cut == CUT_KEY_INSERT;
	const size_t eol    = piece.find('\n', at);
	ForcedLine   f;
	f.field = key ? "K:" : "Q:";
	f.value = key ? r.score_key : strf("1/4=%g", r.score_tempo);
	f.text  = (insert ? f.field : "") + f.value + "\n";
	f.insert = insert;
	f.wrote  = insert ? "" : piece.substr(at, eol == std::string::npos ? eol : eol - at);
	return f;
}

// A key as the planner writes one: a tonic A–G, `#` or `b`, and `m` for minor —
// and one that has a signature, at most seven sharps or flats (G# major has
// eight; it is written Ab).
static bool valid_key(const std::string & key)
{
	const char * fifths = "FCGDAEB";
	const char * tonic  = key.empty() ? nullptr : strchr(fifths, key[0]);
	if (tonic == nullptr)
	{
		return false;
	}
	int    sharps = (int) (tonic - fifths) - 1;
	size_t i      = 1;
	if (i < key.size() && (key[i] == '#' || key[i] == 'b'))
	{
		sharps += key[i] == '#' ? 7 : -7;
		i++;
	}
	if (i < key.size() && key[i] == 'm')
	{
		sharps -= 3;
		i++;
	}
	return i == key.size() && std::abs(sharps) <= 7;
}

// SPEC_NEGATIVE §9.3: the header fields a score cannot be timed without, as
// "M:, K:" — "" when every one is there and well formed. The header is every
// line up to the first `K:` line, or up to the first line that is not a field
// and holds a `|`.
static std::string score_header_missing(const std::string & abc)
{
	bool   m    = false;
	bool   l    = false;
	bool   k    = false;
	size_t from = 0;
	while (from < abc.size() && !k)
	{
		const size_t      nl   = abc.find('\n', from);
		const std::string line = abc.substr(from, nl == std::string::npos ? nl : nl - from);
		from = nl == std::string::npos ? abc.size() : nl + 1;
		if (!field_line(line) && line.find('|') != std::string::npos)
		{
			break;
		}
		std::string  v = line.size() > 2 ? line.substr(2) : std::string();
		const size_t a = v.find_first_not_of(" \t");
		const size_t b = v.find_last_not_of(" \t\r");
		v = a == std::string::npos ? std::string() : v.substr(a, b - a + 1);
		int  num = 0;
		int  den = 0;
		char end = 0;
		const bool fraction = sscanf(v.c_str(), "%d/%d%c", &num, &den, &end) == 2 && num > 0 && den > 0;
		if (starts_with(line, "M:"))
		{
			m = m || fraction || v == "C" || v == "C|" || v == "none";
		} else if (starts_with(line, "L:")) {
			l = l || fraction;
		} else if (starts_with(line, "K:")) {
			k = !v.empty();
			break;
		}
	}
	std::string out;
	const char * names[] = { "M:", "L:", "K:" };
	const bool   have[]  = { m, l, k };
	for (int i = 0; i < 3; i++)
	{
		if (!have[i])
		{
			out += (out.empty() ? "" : ", ") + std::string(names[i]);
		}
	}
	return out;
}

// §9.3's one warning, naming what is missing; true when nothing is. A header
// without them is not an error: the clock falls back on ABC's defaults.
static bool header_check(const std::string & abc, const std::string & tag)
{
	const std::string missing = score_header_missing(abc);
	if (!missing.empty())
	{
		fprintf(stderr, "%swarning: the score's header has no well-formed %s — anything that "
		        "times its bars reads ABC's defaults (M:4/4, L:1/8) instead\n", tag.c_str(),
		        missing.c_str());
	}
	return missing.empty();
}

// Walks a score that is already written and fills in every entry it finds. The
// entries are matched in the order the request lists them and `nth` is counted
// over every label line of that name from the top of the score, which is what
// makes an entry naming a label *before* the one already matched simply go
// unfound rather than reorder the song (§2).
static void sections_locate(const std::string & score, std::vector<SectionEntry> & es)
{
	ScoreClock c;
	size_t     next = 0;
	size_t     from = 0;
	while (next < es.size())
	{
		const size_t      nl   = score.find('\n', from);
		const std::string name = clock_line(c, score.substr(from, nl == std::string::npos
		                                                          ? nl : nl - from));
		if (name == es[next].section && c.seen[name] == es[next].nth)
		{
			es[next].found   = true;
			es[next].line    = c.line;
			es[next].bar     = c.bars;
			es[next].seconds = c.seconds;
			next++;
		}
		if (nl == std::string::npos)
		{
			break;
		}
		from = nl + 1;
	}
}

// Whose turn it is to write the score, read off the score as it is written
// (SPEC_ACE §3). Table-tested in tests/guidance.cpp.
struct WriterTurn
{
	bool        ace;
	std::string section;          // the label line that began it, "" = the start of the score
	int         nth;
	int         first;            // lines of the score
	int         last;
	int         ins = 0;          // of YuE2's lines: the blocks of the Ins voice in them that ACE wrote
};

struct WriterTurns
{
	std::vector<WriterEntry> entries;      // the request's, or one for every section a cast has met
	WriterCast               cast;
	size_t                   next = 0;     // the first entry that can still come
	ScoreClock               clock;
	std::string              line;         // the line being written, as far as it has come
	std::vector<WriterTurn>  turns;        // the last one is the turn in progress
	int                      given = 0;    // lines a template gave (or its holes got) before the first turn

	// A section whose Ins voice is ACE's (SPEC_ACE §3a). A block of it is no turn of its own.
	bool split  = false;                   // the section in progress is one
	bool over   = false;                   // ACE has no room left: YuE2 writes both voices
	bool ins    = false;                   // ACE is to write a block, `ahead` bars
	int  ahead  = 0;                       // bars Vocal is ahead of Ins
	int  stray  = 0;                       // bars YuE2 wrote into Ins behind a block of ACE's that was whole
	int  from   = 0;                       // the line YuE2 writes both voices from, with `over`
	int  blocks = 0;                       // that ACE wrote,
	int  played = 0;                       // of them with a note,
	int  mended = 0;                       // and those cut or filled up to the bars of Vocal

	bool ace() const { return !turns.empty() && (ins || turns.back().ace); }
};

// The key that decides on a section: "verse 2" goes before "verse", and "*" is for what no
// other one names. nullptr = none does, and the section is YuE2's.
static CastKey * cast_find(std::vector<CastKey> & keys, const std::string & section, int nth)
{
	for (const std::string & name : { section + " " + std::to_string(nth), section, std::string("*") })
	{
		for (CastKey & key : keys)
		{
			if (key.name == name) { return &key; }
		}
	}
	return nullptr;
}

// Who has the start of a song, before its first section: whoever has the intro.
static bool cast_opens(const WriterCast & cast, const std::vector<CastKey> & keys)
{
	std::vector<CastKey> copy  = keys;
	const CastKey *      intro = cast.on ? cast_find(copy, "intro", 1) : nullptr;
	return intro != nullptr && intro->ace;
}

static WriterTurns writers_start(const std::vector<WriterEntry> & entries, const WriterCast & cast = WriterCast())
{
	WriterTurns t;
	t.entries = entries;
	t.cast    = cast;
	t.turns.push_back({ cast_opens(cast, cast.score), "", 0, 1, 0 });
	if (!entries.empty() && entries[0].section.empty())
	{
		t.entries[0].found = true;
		t.entries[0].line  = 1;
		t.turns[0].ace     = entries[0].ace;
		t.next             = 1;
	}
	return t;
}

// A change of the meter or the key inside a score: a line of its own in either voice, before the music it is for.
static bool meter_or_key(const std::string & line)
{
	return line.compare(0, 2, "M:") == 0 || line.compare(0, 2, "K:") == 0;
}

// Reads what the writer in turn wrote next, and returns true when a section line
// in it gives the score to the other one. The line itself, and blank lines the same
// token brought, are still its own. No token of either vocabulary goes on past a
// line end, so nothing else can follow.
//
// Unlike "sections", an entry whose section does not come does not hold up a named
// one behind it: the entries say who writes a section, whatever came before it.
static bool writers_read(WriterTurns & t, const std::string & text)
{
	if (t.turns.empty())
	{
		return false;      // a request without "writers"
	}
	const bool writer = t.ace();
	const bool before = t.turns.back().ace;
	for (const char c : text)
	{
		if (c != '\n')
		{
			t.line += c;
			continue;
		}
		const int         sung = t.clock.bars;
		const std::string name = clock_line(t.clock, t.line);
		const bool        body = is_body_line(t.line);
		if (body)
		{
			t.ahead += t.clock.vocal ? t.clock.bars - sung : -count_bars(t.line, t.clock.meter).bars;
		}
		if (t.ins)
		{
			t.ins = t.ahead > 0 && (body || meter_or_key(t.line) || t.line.find_first_not_of(" \t\r") == std::string::npos);
		} else if (t.split && !t.over && !body && !t.clock.vocal && t.ahead > 0 && t.line.compare(0, 2, "V:") == 0) {
			t.ins = true;
		} else if (t.clock.vocal && t.ahead < 0 && t.line.compare(0, 2, "V:") == 0) {
			// Every block is counted for itself: bars too many in the last one are not owed by the next.
			t.stray += t.split && !t.over ? -t.ahead : 0;
			t.ahead  = 0;
		}
		t.line.clear();
		WriterTurn & turn = t.turns.back();
		turn.last = t.clock.line;
		if (turn.ace != before)
		{
			// Blank lines behind the section line that ended a turn.
			t.turns[t.turns.size() - 2].last = t.clock.line;
			turn.first                       = t.clock.line + 1;
			continue;
		}
		if (t.cast.on && !name.empty())
		{
			WriterEntry     e;
			CastKey * const pen  = cast_find(t.cast.score, name, t.clock.seen[name]);
			CastKey * const play = cast_find(t.cast.semantic, name, t.clock.seen[name]);
			e.section = name;
			e.nth     = t.clock.seen[name];
			if (pen != nullptr)
			{
				e.ace = pen->ace;
				e.ins = pen->ins;
				pen->met++;
			}
			if (play != nullptr)
			{
				e.codes = play->ace;
				e.lead  = play->lead;
				play->met++;
			}
			t.next = t.entries.size();      // it is taken below, as a list's is
			t.entries.push_back(e);
		}
		size_t at = name.empty() ? t.entries.size() : t.next;
		while (at < t.entries.size() && (t.entries[at].section != name || t.entries[at].nth != t.clock.seen[name]))
		{
			at++;
		}
		// "*" is any section, once those before it have come.
		if (at == t.entries.size() && !name.empty() && t.next < at && t.entries[t.next].section == "*")
		{
			at = t.next;
		}
		if (at < t.entries.size())
		{
			WriterEntry & e = t.entries[at];
			e.found   = true;
			e.line    = t.clock.line;
			e.label   = name;
			e.label_n = t.clock.seen[name];
			e.seconds = t.clock.seconds;
			for (; t.next < at; t.next++)
			{
				if (t.entries[t.next].section == "*")
				{
					t.entries[t.next].note = "overtaken by a later entry";
				}
			}
			t.next  = at + 1;
			t.split = e.ins;
			if (e.ace != before)
			{
				t.turns.push_back({ e.ace, name, t.clock.seen[name], t.clock.line + 1, t.clock.line });
			}
		}
	}
	return t.ace() != writer;
}

// The opening of a score, given whole: it is nobody's turn, and the writer of the section it ends in goes on.
static void writers_given(WriterTurns & t, const std::string & text)
{
	for (size_t from = 0; from < text.size();)
	{
		const size_t end = std::min(text.find('\n', from), text.size() - 1) + 1;
		writers_read(t, text.substr(from, end - from));      // a line at a time: it reads up to one change of hands
		from = end;
	}
	t.given = t.clock.line;
	t.turns.assign(1, { t.turns.back().ace, "", 0, t.given + 1, t.given });
}

// What ACE wrote for a block of the Ins voice, made to hold `bars` bars, as the Vocal block above it does: its lines
// of music up to there, a line that goes on further cut at the bar line, and rests for what is missing. No blank
// lines: behind one YuE2 takes the block for unfinished and writes more of it.
static std::string ins_block(const std::string & text, int bars, const Meter & meter)
{
	std::string out;
	int         have = 0;
	for (size_t from = 0; from < text.size() && have < bars;)
	{
		const size_t end  = std::min(text.find('\n', from), text.size());
		std::string  line = text.substr(from, end - from);
		from = end + 1;
		if (line.find_first_not_of(" \t\r") == std::string::npos)
		{
			continue;
		}
		if (!is_body_line(line))
		{
			break;
		}
		// A line that has ended without its last bar line.
		const size_t tail = line.rfind('|');
		if (end < text.size() && line.find_first_not_of(" \t\r]:", tail == std::string::npos ? 0 : tail + 1) != std::string::npos)
		{
			line += "|";
		}
		// Back from its last bar line until it fits; a bar without its line is not whole.
		size_t cut = line.rfind('|');
		while (cut != std::string::npos && have + count_bars(line.substr(0, cut + 1), meter).bars > bars)
		{
			cut = cut == 0 ? std::string::npos : line.rfind('|', cut - 1);
		}
		if (cut == std::string::npos)
		{
			break;
		}
		line  = line.substr(0, cut + 1);
		have += count_bars(line, meter).bars;
		out  += line + "\n";
	}
	if (have < bars)
	{
		out += bars - have == 1 ? std::string("Z|\n") : strf("Z%d|\n", bars - have);
	}
	return out;
}

// The changes of meter and key that the last Vocal block of `score` begins with. The Ins block has the same ones:
// they are written for ACE, which could choose others.
static std::string block_fields(const std::string & score)
{
	std::string  out;
	const size_t voice = score.rfind("\nV: Vocal");
	size_t       from  = voice == std::string::npos ? voice : score.find('\n', voice + 1);
	while (from != std::string::npos && from + 1 < score.size())
	{
		const size_t      end  = std::min(score.find('\n', from + 1), score.size());
		const std::string line = score.substr(from + 1, end - from - 1);
		if (!meter_or_key(line))
		{
			break;
		}
		out  += line + "\n";
		from  = end;
	}
	return out;
}

// `text` without its blank lines.
static std::string drop_blank(const std::string & text)
{
	std::string out;
	for (const char c : text)
	{
		if (c != '\n' || (!out.empty() && out.back() != '\n')) { out += c; }
	}
	return out;
}

// The turn that has just begun is not taken: the writer before goes on, YuE2 when
// there was none. `note` is for the entry that asked for the turn.
static void writers_refuse(WriterTurns & t, const std::string & note)
{
	if (t.next > 0)      // else the start of a cast's score, which is no section
	{
		t.entries[t.next - 1].note = note;
	}
	if (t.turns.size() > 1)
	{
		t.turns.pop_back();
	} else {
		t.turns.back().ace = false;
	}
}

// The other writer goes on from here, at no section line.
static void writers_yield(WriterTurns & t)
{
	t.turns.push_back({ !t.ace(), "", 0, t.clock.line + 1, t.clock.line });
}

// `text` without its last line, complete or not.
static std::string drop_line(const std::string & text)
{
	const size_t nl = text.size() < 2 ? std::string::npos : text.rfind('\n', text.size() - 2);
	return nl == std::string::npos ? "" : text.substr(0, nl + 1);
}

// `part`, written on from `before`, up to its last place where a line of bars has
// ended and Vocal and Ins have got equally many from it; "" = there is none.
static std::string whole_bars(const std::string & before, std::string part)
{
	const int vocal = vocal_bars(before).bars;
	const int ins   = vocal_bars(before, "Ins").bars;
	while (!part.empty())
	{
		const size_t end = part.find_last_not_of(" \t\r\n");
		if (part.back() == '\n' && end != std::string::npos && part[end] == '|')
		{
			const int more = vocal_bars(before + part).bars - vocal;
			if (more > 0 && vocal_bars(before + part, "Ins").bars - ins == more)
			{
				break;
			}
		}
		part = drop_line(part);
	}
	return part;
}

// Whose turn it is at the semantic codes (SPEC_ACE §4), from a frame on. Table-tested
// in tests/guidance.cpp.
struct CodeTurn
{
	bool        ace;
	int         first;            // its first frame, and
	int         last   = -1;      // its last, once the song is written
	int         entry  = -1;      // the entry that asked for it, -1 = none: the start, or no room for ACE
	std::string section = "";     // that one's section, "" = none
	int         nth    = 0;
	int         line   = 0;       // the label's line, 0 = the score has none
	bool        mapped = false;   // it has no label, its words are there
	int         clock  = -1;      // where the score's clock has the section's first bar
	int         cursor = -1;      // where the cursor's trace of the song has the section begin
	int         heard  = -1;      // the same as measured on the way, which `first` is from
	int         look   = -1;      // the writer before plays up to here, then `first` is measured; -1 = `first` stands
	int         limit  = -1;      // no further than about here, if the section is not heard
	int         ending = -1;      // YuE2's turn: the first frame at which it drew the song's end and went on
	const char * by    = "clock"; // what `first` is from: "frame", "cursor", "clock", "start"

	int         stop() const { return look < 0 ? first : look; }
	std::string name() const { return strf(mapped ? "[%s] %d" : "%% %s %d", section.c_str(), nth); }
};

// Where a score ends by its clock.
static double score_end(const std::string & score)
{
	ScoreClock c;
	for (size_t from = 0; from < score.size();)
	{
		const size_t end = std::min(score.find('\n', from), score.size());
		clock_line(c, score.substr(from, end - from));
		from = end + 1;
	}
	return c.seconds;
}

// Adds to what an entry has to say for itself.
static void writer_note(WriterEntry & e, const std::string & note)
{
	e.note += (e.note.empty() ? "" : "; ") + note;
}

// The turns of a score that is written, in order, the writers alternating, by the score's
// clock: players run ahead of it, so Runner::place_turn measures. An entry that names its
// frame needs no section in the score. One that would begin no later than the entry ahead of
// it leaves that one no frames. In a cast that takes a section without a bar: any other one gets
// its frames, and the first section has the start of the song. Nor has a label at `end`, where the
// score ends.
static std::vector<CodeTurn> code_turns(std::vector<WriterEntry> & entries, const WriterCast & cast = WriterCast(),
	double end = INFINITY)
{
	std::vector<CodeTurn> all = { { cast_opens(cast, cast.semantic), 0 } };
	for (size_t i = 0; i < entries.size(); i++)
	{
		const WriterEntry & e = entries[i];
		if (e.section.empty())
		{
			all[0].ace   = e.codes;
			all[0].entry = (int) i;
			continue;
		}
		if (!e.found && e.frame < 0)
		{
			continue;
		}
		if (e.frame < 0 && e.seconds >= end)
		{
			writer_note(entries[i], "no codes of its own: the score ends at its label");
			continue;
		}
		CodeTurn t;
		t.ace     = e.codes;
		t.entry   = (int) i;
		t.section = e.found ? e.label : e.section;
		t.nth     = e.found ? e.label_n : e.nth;
		t.line    = e.line;
		t.mapped  = e.mapped;
		t.clock   = e.found ? (int) llround(e.seconds * SEMANTIC_FPS) : -1;
		t.first   = e.frame >= 0 ? e.frame : std::max(t.clock - SECTIONS_LEAD, 0);
		t.by      = e.frame >= 0 ? "frame" : "clock";
		if (cast.on && (all.back().entry < 0 || (all.size() == 1 && t.clock == 0)))
		{
			t.first = 0;
			t.by    = "start";
		} else if (cast.on && t.clock > all.back().clock) {
			t.first = std::max(t.first, all.back().first + 1);
		}
		while (!all.empty() && all.back().first >= t.first)
		{
			if (cast.on ? all.back().line > 0 && all.back().ace != t.ace : all.back().first > 0)
			{
				writer_note(entries[(size_t) all.back().entry],
				            strf("no codes of its own: entry %zu takes them from frame %d", i + 1, t.first));
			}
			all.pop_back();
		}
		all.push_back(t);
	}
	std::vector<CodeTurn> out;
	for (const CodeTurn & t : all)
	{
		if (out.empty() || out.back().ace != t.ace)
		{
			out.push_back(t);
		}
	}
	return out;
}

// A cast's turn `at` was heard to begin `drift` frames from where the clock has it: those behind it
// are looked for that much from their places too. From one section to the next that moves by a second
// at most (1613 of them: 98 % within 40 frames), while by the end of a song it can be ten.
static void code_turns_drift(std::vector<CodeTurn> & turns, const std::vector<WriterEntry> & entries, size_t at)
{
	const int drift = turns[at].heard - turns[at].clock;
	for (size_t i = at + 1; i < turns.size(); i++)
	{
		CodeTurn & t = turns[i];
		t.first = std::max(t.clock + drift - entries[(size_t) t.entry].lead, turns[i - 1].first + 1);
		t.look  = std::max(t.clock + drift + CODES_LOOK_NEAR, t.first + 1);
		t.limit = t.clock + drift + CODES_LOOK_LIMIT;
	}
}

// The first `frames` codes are kept ones, nobody's turn. Whoever's section they end in goes on from there: that is
// the last turn that begins no later. One that is still to be measured (`look`) has not begun.
static void code_turns_keep(std::vector<CodeTurn> & turns, std::vector<WriterEntry> & entries, int frames)
{
	size_t at = 0;
	for (size_t i = 1; i < turns.size(); i++)
	{
		at = turns[i].look < 0 && turns[i].first <= frames ? i : at;
	}
	for (size_t i = 0; i < at; i++)
	{
		if (turns[i].entry >= 0)
		{
			writer_note(entries[(size_t) turns[i].entry], "no codes of its own: its frames are kept ones");
		}
	}
	const CodeTurn first = { turns[at].ace, frames };
	turns.erase(turns.begin(), turns.begin() + (long) at);
	turns[0] = first;
	for (size_t i = 1; i < turns.size(); i++)
	{
		if (turns[i].look >= 0)
		{
			turns[i].look  = std::max(turns[i].look, frames + CODES_LOOK_NEAR);
			turns[i].limit = std::max(turns[i].limit, turns[i].look);
		}
	}
}

// ACE has no room for codes from `frame` on, in its turn `at` or before it has begun:
// YuE2 has the rest of the song.
static void code_turns_yield(std::vector<CodeTurn> & turns, std::vector<WriterEntry> & entries, size_t at, int frame)
{
	for (size_t i = at; i < turns.size(); i++)
	{
		if (turns[i].ace && turns[i].entry >= 0)
		{
			writer_note(entries[(size_t) turns[i].entry], strf("ACE had no room for codes from frame %d on", frame));
		}
	}
	turns.erase(turns.begin() + (long) (turns[at].first < frame ? at + 1 : at), turns.end());
	if (turns.empty() || turns.back().ace)
	{
		turns.push_back({ false, frame });
	}
}

// The turn after `at` was placed at `frame`, where the one behind it already begins: it has no
// codes, and as that one has the other writer, `at` goes on.
static bool code_turns_skip(std::vector<CodeTurn> & turns, std::vector<WriterEntry> & entries, size_t at, int frame)
{
	if (at + 2 >= turns.size() || turns[at + 2].stop() > frame)
	{
		return false;
	}
	writer_note(entries[(size_t) turns[at + 1].entry],
	            strf("no codes of its own: entry %d takes them from frame %d", turns[at + 2].entry + 1, turns[at + 2].stop()));
	turns.erase(turns.begin() + (long) at + 1, turns.begin() + (long) at + 3);
	return true;
}

// The song has ended after `frames`, in its turn `at`: every turn gets its last one, and an
// entry that was not reached a note.
static void code_turns_close(std::vector<CodeTurn> & turns, std::vector<WriterEntry> & entries, size_t at, int frames)
{
	while (turns.size() > at + 1 || (turns.size() > 1 && turns.back().first >= frames))
	{
		if (turns.back().entry >= 0)      // else code_turns_yield's, whose entry has its note
		{
			writer_note(entries[(size_t) turns.back().entry],
			            turns.back().first >= frames
			            ? strf("no codes of its own: frame %d is behind the song's end at %d", turns.back().first, frames)
			            : strf("no codes of its own: the song ended at %d, before the section was looked for", frames));
		}
		turns.pop_back();
	}
	for (size_t i = 0; i < turns.size(); i++)
	{
		turns[i].last = (i + 1 < turns.size() ? turns[i + 1].first : frames) - 1;
	}
}

// The frame a section begins at, by the score cursor's trace (`rows`, CURSOR_COLUMNS each):
// the first whose note is one of the section's, and so are most of the second from there on.
// `of` says of each note of the score whether it is the section's; `start` = the first frame it can be at; -1 = the
// section has no notes or was not played.
static int notes_frame(const std::vector<float> & rows, const std::vector<char> & of, int start)
{
	const int  n    = (int) (rows.size() / CURSOR_COLUMNS);
	const int  span = (int) SEMANTIC_FPS;
	const auto in   = [&](int f)
	{
		const float at = rows[(size_t) f * CURSOR_COLUMNS + CT_NOTE];
		return at >= 0 && at < (float) of.size() && of[(size_t) at] != 0;
	};
	int        held  = 0;       // frames of [f, f + span) in the section
	int        found = -1;
	for (int f = n - 1; f >= start; f--)
	{
		held += (int) in(f) - (f + span < n ? (int) in(f + span) : 0);
		found = in(f) && held * 2 > span ? f : found;
	}
	return found;
}

// The same of the section whose label is on line `line`, 1-based.
static int section_frame(const std::vector<float> & rows, const std::string & score, const ScoreNotes & notes, int line,
	int start = 0)
{
	size_t from = 0;
	for (int i = 0; i < line && from != std::string::npos; i++)
	{
		from = score.find('\n', from);
		from = from == std::string::npos ? from : from + 1;
	}
	if (line < 1 || from == std::string::npos)
	{
		return -1;
	}
	const size_t      next = score.compare(from, 2, "% ") == 0 ? from : score.find("\n% ", from);
	std::vector<char> of;
	for (const int at : notes.begin)
	{
		of.push_back((size_t) at >= from && (size_t) at < next);
	}
	return notes_frame(rows, of, start);
}

// The same of an entry's section.
static int entry_frame(const std::vector<float> & rows, const std::string & score, const ScoreNotes & notes, const WriterEntry & e,
	int start = 0)
{
	return e.mapped ? notes_frame(rows, e.notes, start) : section_frame(rows, score, notes, e.line, start);
}

// SPEC_ACE §2, "A section without a label". A lyric section as the score map has it, where the score's
// clock and the cursor can use it.
struct MappedPlace
{
	const LyricSection * section;
	int                  note;       // the Vocal note it begins on
	size_t               at;         // that note's byte,
	size_t               bar;        // and its bar's
	size_t               own;        // the label right behind the block it begins at the end of: a pickup, the label is the section's own
	size_t               label;      // the first label that is another section's; both npos = none
};

static MappedPlace mapped_place(const std::string & score, const ScoreNotes & notes, const ScoreMap & map, const LyricSection & s)
{
	MappedPlace p = { &s, map.sung.note[(size_t) s.sung], 0, 0, std::string::npos, std::string::npos };
	p.at  = (size_t) notes.begin[(size_t) p.note];
	p.bar = score.find_last_of("|\n", p.at) + 1;
	const auto   label  = [&](size_t from) { const size_t nl = score.find("\n% ", from); return nl == std::string::npos ? nl : nl + 1; };
	const bool   opens  = p.note == 0 || (size_t) notes.begin[(size_t) p.note - 1] < p.bar;      // its bar
	const size_t block  = score.find("\nV: Vocal", p.at);
	p.label = label(p.at);
	if (p.label != std::string::npos && p.label < block && s.bar + 1 == s.bars && (s.bars > 1 || !opens))
	{
		p.own   = p.label;
		p.label = label(p.own);
	}
	return p;
}

// Per note of the score: whether it is played from the place on. A block has the bars of one voice after
// those of the other, so of the others it is the bars from there on, a bar that has begun not among them.
static std::vector<char> notes_from(const std::string & score, const ScoreNotes & notes, const MappedPlace & p)
{
	const auto block = [&](size_t at) { const size_t v = score.rfind("\nV: Vocal", at); return v == std::string::npos ? 0 : v + 1; };
	const auto bar   = [&](size_t at)      // of its voice in its block
	{
		const size_t from = score.find('\n', score.rfind("\nV:", at) + 1) + 1;
		const size_t to   = score.find_last_of("|\n", at) + 1;
		ScoreClock   c;
		double       seconds;
		return to <= from ? 0 : body_line_clock(score.substr(from, to - from), c, seconds);
	};
	const bool        begun = p.note > 0 && (size_t) notes.begin[(size_t) p.note - 1] >= p.bar;
	const int         first = bar(p.at) + (int) begun;
	std::vector<char> from;
	for (size_t i = 0; i < notes.begin.size(); i++)
	{
		const size_t at = (size_t) notes.begin[i];
		from.push_back(notes.voice[i] == "Vocal" ? (int) i >= p.note
		               : block(at) != block(p.at) ? at > p.at : bar(at) >= first);
	}
	return from;
}

static std::string lower(std::string text)
{
	for (char & c : text) { c = (char) tolower((unsigned char) c); }
	return text;
}

// The key for a lyric section, by its tag in any case; `unmet` = of those that no label has met, without "*".
static CastKey * cast_find_tag(std::vector<CastKey> & keys, const LyricSection & s, bool unmet)
{
	for (const std::string & name : { lower(s.tag) + " " + std::to_string(s.nth), lower(s.tag), std::string("*") })
	{
		for (CastKey & key : keys)
		{
			if (lower(key.name) == name && !(unmet && (key.met > 0 || name == "*"))) { return &key; }
		}
	}
	return nullptr;
}

// A list's entry that has neither come nor a frame, and the lyric section it names.
static bool entry_unmet(const WriterEntry & e)
{
	return !e.found && e.frame < 0 && !e.section.empty() && e.section != "*";
}
static bool entry_names(const WriterEntry & e, const LyricSection & s)
{
	return lower(e.section) == lower(s.tag) && e.nth == s.nth;
}

// Whether a section is asked for at the codes that the score has no label for and the lyrics have.
static bool writers_want_map(WriterTurns & t, const std::vector<LyricSection> & sections)
{
	return std::any_of(sections.begin(), sections.end(), [&](const LyricSection & s)
	{
		return cast_find_tag(t.cast.semantic, s, true) != nullptr ||
		       std::any_of(t.entries.begin(), t.entries.end(), [&](const WriterEntry & e) { return !t.cast.on && entry_unmet(e) && entry_names(e, s); });
	});
}

// Finds those sections by their words. In a cast they become entries among the others, and what follows one, the next lyric
// section or the next label, takes the codes from it. In a list the entry gets its place, and a "*" behind it that one.
// The score, and who wrote it, stay as they are.
static void writers_map(WriterTurns & t, const std::string & score, const ScoreNotes & notes, const ScoreMap & map)
{
	std::vector<MappedPlace> places;         // the sections to rely on, in the score's order
	for (const LyricSection & s : map.sections)
	{
		if (s.sung >= 0 && s.confidence >= MAP_SURE)
		{
			places.push_back(mapped_place(score, notes, map, s));
		}
	}
	std::stable_sort(places.begin(), places.end(), [](const MappedPlace & a, const MappedPlace & b) { return a.at < b.at; });
	for (MappedPlace & p : places)
	{
		// The label behind a pickup is another section's after all, if that one begins with it, or before.
		const auto n = std::find_if(places.begin(), places.end(), [&](const MappedPlace & x) { return x.at > p.at; });
		if (p.own != std::string::npos && n != places.end() && std::min(score.find('|', p.own), score.size()) >= n->at)
		{
			p.label = p.own;
			p.own   = std::string::npos;
		}
	}
	const auto line_of = [&](size_t at) { return 1 + (int) std::count(score.begin(), score.begin() + (std::ptrdiff_t) at, '\n'); };
	const auto behind  = [&](const MappedPlace & p) -> const MappedPlace *      // the section that ends it, nullptr = a label or none does
	{
		for (const MappedPlace & n : places)
		{
			if (n.at > p.at) { return n.at < p.label ? &n : nullptr; }
		}
		return nullptr;
	};
	const auto fill = [&](WriterEntry & e, const MappedPlace & p)
	{
		e.found   = true;
		e.mapped  = true;
		e.line    = p.section->score_line;
		e.bar     = p.section->bar;
		e.sure    = p.section->confidence;
		e.label   = lower(p.section->tag);
		e.label_n = p.section->nth;
		e.seconds = score_end(score.substr(0, p.bar));
		e.notes   = notes_from(score, notes, p);
		const MappedPlace *     n     = behind(p);
		const std::vector<char> after = n != nullptr ? notes_from(score, notes, *n) : std::vector<char>(e.notes.size(), 0);
		for (size_t i = 0; i < e.notes.size(); i++)
		{
			e.notes[i] = e.notes[i] && !after[i] && (size_t) notes.begin[i] < p.label;
		}
	};
	const auto place_of = [&](const LyricSection & s, std::string & why) -> const MappedPlace *
	{
		for (const MappedPlace & p : places)
		{
			if (p.section == &s) { return &p; }
		}
		why = strf("[%s] %d of the lyrics %s", s.tag.c_str(), s.nth, s.sung < 0 ? "is on no note of it"
		           : strf("may begin at line %d, bar %d: confidence %.2f, below %.1f it is not used", s.score_line, s.bar + 1, s.confidence, MAP_SURE).c_str());
		return nullptr;
	};

	if (!t.cast.on)
	{
		for (size_t i = 0; i < t.entries.size(); i++)
		{
			WriterEntry & e = t.entries[i];
			const auto    s = std::find_if(map.sections.begin(), map.sections.end(), [&](const LyricSection & x) { return entry_names(e, x); });
			const MappedPlace * p = entry_unmet(e) && s != map.sections.end() ? place_of(*s, e.why) : nullptr;
			if (p == nullptr)
			{
				continue;
			}
			for (size_t k = 0; k < t.entries.size() && e.why.empty(); k++)
			{
				const WriterEntry & o = t.entries[k];
				if (o.found && k != i && (k < i) != (std::make_pair(o.line, o.bar) < std::make_pair(p->section->score_line, p->section->bar)))
				{
					e.why = strf("[%s] %d of the lyrics begins at line %d, bar %d: not %s entry %zu", s->tag.c_str(), s->nth,
					             p->section->score_line, p->section->bar + 1, k < i ? "behind" : "before", k + 1);
				}
			}
			if (!e.why.empty())
			{
				continue;
			}
			fill(e, *p);
			if (!t.turns.empty() && e.ace != (i > 0 && t.entries[i - 1].ace))
			{
				writer_note(e, "the score has no label for it, so only the codes change hands");
			}
			if (i + 1 == t.entries.size() || t.entries[i + 1].section != "*")
			{
				continue;
			}
			WriterEntry &       any = t.entries[i + 1];
			const MappedPlace * n   = behind(*p);
			if (n != nullptr)
			{
				fill(any, *n);
			} else if (p->label != std::string::npos) {
				const std::string before = score.substr(0, p->label);
				any.found   = true;
				any.line    = line_of(p->label);
				any.label   = score.substr(p->label + 2, score.find('\n', p->label) - p->label - 2);
				any.seconds = score_end(before);
				for (size_t at = before.find("\n% " + any.label + "\n"); at != std::string::npos; at = before.find("\n% " + any.label + "\n", at + 1))
				{
					any.label_n++;
				}
				any.label_n++;
			}
			any.note = any.found ? "" : any.note;
		}
		return;
	}

	std::vector<std::pair<const MappedPlace *, CastKey *>> met;
	for (const LyricSection & s : map.sections)
	{
		CastKey *           key = cast_find_tag(t.cast.semantic, s, true);
		const MappedPlace * p   = key == nullptr ? nullptr : place_of(s, key->why);
		if (p != nullptr && std::none_of(met.begin(), met.end(), [&](const std::pair<const MappedPlace *, CastKey *> & m) { return m.first->at == p->at; }))
		{
			met.push_back({ p, key });
		}
	}
	const auto label_at = [&](size_t at) -> WriterEntry *
	{
		for (WriterEntry & e : t.entries)
		{
			if (!e.mapped && at != std::string::npos && e.line == line_of(at)) { return &e; }
		}
		return nullptr;
	};
	std::vector<WriterEntry> added;
	const auto               add = [&](const MappedPlace & p, bool ace, int lead)
	{
		WriterEntry e;
		fill(e, p);
		e.section = e.label;
		e.nth     = e.label_n;
		e.codes   = ace;
		e.lead    = lead;
		for (const WriterEntry & l : t.entries) { e.ace = l.line < e.line ? l.ace : e.ace; }
		added.push_back(e);
	};
	for (const auto & m : met)
	{
		add(*m.first, m.second->ace, m.second->lead);
		m.second->met++;
		m.second->why.clear();
		if (WriterEntry * own = label_at(m.first->own))
		{
			own->codes = m.second->ace;
			writer_note(*own, strf("it has the words of the lyrics' [%s] %d", m.first->section->tag.c_str(), m.first->section->nth));
		}
	}
	for (const auto & m : met)
	{
		const MappedPlace * n = behind(*m.first);
		if (n == nullptr || std::any_of(added.begin(), added.end(), [&](const WriterEntry & e) { return e.line == n->section->score_line && e.bar == n->section->bar; }))
		{
			continue;
		}
		const WriterEntry * own = label_at(n->own);
		const CastKey *     key = cast_find_tag(t.cast.semantic, *n->section, false);
		add(*n, own != nullptr ? own->codes : key != nullptr && key->ace, own != nullptr ? own->lead : key != nullptr ? key->lead : CODES_LEAD);
	}
	t.entries.insert(t.entries.end(), added.begin(), added.end());
	std::stable_sort(t.entries.begin(), t.entries.end(), [](const WriterEntry & a, const WriterEntry & b)
	{
		return std::make_pair(a.line, a.bar) < std::make_pair(b.line, b.bar);
	});
}

// The semantic step each found entry swaps at: `lead_frames` before the bar line
// it names, never before frame 1 and never at or before the entry ahead of it
// (§4).
static void sections_frames(std::vector<SectionEntry> & es)
{
	long long prev = 0;
	for (size_t i = 0; i < es.size(); i++)
	{
		if (!es[i].found)
		{
			continue;
		}
		const long long f = llround(es[i].seconds * SEMANTIC_FPS) - es[i].lead;
		es[i].frame = (int) std::max(std::max(f, (long long) 1), prev + 1);
		prev        = es[i].frame;
	}
}

// SPEC_SECTIONS §4: `semantic_keep` combines, but an entry that lands inside the
// kept frames is the error SPEC_KEEP §2 makes of a guidance frame there. A keep
// request carries its score in "abc", so this is decided before the model loads.
static std::string sections_keep_check(const Request & r, const std::vector<SectionEntry> & es)
{
	if (!r.has_keep)
	{
		return "";
	}
	for (size_t i = 0; i < es.size(); i++)
	{
		if (es[i].found && es[i].frame < r.keep_frames)
		{
			return strf("\"sections\" entry %zu: %% %s %d lands on frame %d, inside the kept "
			            "%d frames", i + 1, es[i].section.c_str(), es[i].nth, es[i].frame,
			            r.keep_frames);
		}
	}
	return "";
}

// -------------------------------------------------------- style handover ---

// SPEC_HANDOVER.md. One score, one full take per style: at a cut the incoming
// style's renderer is forced through its OWN take up to x frames before the cut
// and then through the last x frames of the song so far, and samples on from
// there. Two takes of one score do not run at the same pace, so the incoming
// one is read at its own clock — `off` frames ahead of the song — and that
// offset is measurable from the tokens alone (§4).
//
// Everything in this block is pure integer work on the two streams: no model,
// no audio, and table-tested on its own (tests/handover.cpp).
struct OffsetFit
{
	int    offset    = 0;
	double z         = 0;   // how far the peak stands out of the 201 rates
	int    hits      = 0;   // frames that agree at it, not the share of them
	bool   confident = false;
	int    measured  = 0;   // the peak itself, which a fit that is not believed drops
};

// The frames in [lo, cut) at which the song and the take agree when the take is
// read `k` frames ahead, and how many were compared at all: frames the take
// does not reach are skipped rather than counted as a miss.
static int offset_hits(const std::vector<int32_t> & song, const std::vector<int32_t> & take,
	int lo, int cut, int k, int & counted)
{
	int hit = 0;
	counted = 0;
	for (int t = lo; t < cut; t++)
	{
		const long long u = (long long) t - k;
		if (u < 0 || u >= (long long) take.size())
		{
			continue;
		}
		counted++;
		hit += song[(size_t) t] == take[(size_t) u] ? 1 : 0;
	}
	return hit;
}

// The best lag over -HANDOVER_RANGE…HANDOVER_RANGE and how far it stands out:
// z = (max - mean) / std over every rate tried. Ties go to the smallest |k|,
// and at equal |k| to the negative one — a take that agrees at no lag at all
// agrees at lag 0, and a tie between +k and -k is read as the take running
// behind rather than ahead.
//
// z alone is not enough to believe a lag. Over a short window one coincidental
// hit at one lag and none at the others is a z of 14, so the peak also has to
// hold at least HANDOVER_MIN_HITS frames that agree — an absolute count, which
// noise does not reach and two takes of one score pass several times over
// (2-3 % of a 750-frame window is ~20).
static OffsetFit offset_scan(const std::vector<int32_t> & song, const std::vector<int32_t> & take,
	int lo, int cut)
{
	std::vector<double> rate;
	std::vector<int>    hits;
	rate.reserve((size_t) (2 * HANDOVER_RANGE + 1));
	hits.reserve((size_t) (2 * HANDOVER_RANGE + 1));
	for (int k = -HANDOVER_RANGE; k <= HANDOVER_RANGE; k++)
	{
		int       counted = 0;
		const int hit     = offset_hits(song, take, lo, cut, k, counted);
		hits.push_back(hit);
		rate.push_back(counted > 0 ? (double) hit / (double) counted : 0.0);
	}

	size_t best = 0;
	for (size_t i = 1; i < rate.size(); i++)
	{
		const int k = (int) i - HANDOVER_RANGE;
		const int b = (int) best - HANDOVER_RANGE;
		if (rate[i] > rate[best] ||
		    (rate[i] == rate[best] && (std::abs(k) < std::abs(b) ||
		                               (std::abs(k) == std::abs(b) && k < b))))
		{
			best = i;
		}
	}

	double mean = 0;
	for (size_t i = 0; i < rate.size(); i++)
	{
		mean += rate[i];
	}
	mean /= (double) rate.size();
	double var = 0;
	for (size_t i = 0; i < rate.size(); i++)
	{
		var += (rate[i] - mean) * (rate[i] - mean);
	}
	var /= (double) rate.size();

	OffsetFit fit;
	fit.offset    = (int) best - HANDOVER_RANGE;
	fit.z         = var > 0 ? (rate[best] - mean) / std::sqrt(var) : 0;
	fit.hits      = hits[best];
	fit.confident = fit.z >= HANDOVER_MIN_Z && fit.hits >= HANDOVER_MIN_HITS;
	fit.measured  = fit.offset;
	return fit;
}

// §4: the last HANDOVER_SPAN frames before the cut, and the whole song from
// HANDOVER_LO on when that window is too flat to believe. A fit that is still
// flat is dropped for offset 0 — the song so far is re-indexed onto its own
// clock either way (§5), so 0 is the neutral guess and a lag that was measured
// out of noise is worse than none. The peak stays in `measured` and the entry
// says it was not believed.
static OffsetFit handover_offset(const std::vector<int32_t> & song,
	const std::vector<int32_t> & take, int cut)
{
	const int lo  = std::max(HANDOVER_LO, cut - HANDOVER_SPAN);
	OffsetFit fit = offset_scan(song, take, lo, cut);
	if (!fit.confident && lo > HANDOVER_LO)
	{
		fit = offset_scan(song, take, HANDOVER_LO, cut);
	}
	if (!fit.confident)
	{
		fit.offset = 0;
	}
	return fit;
}

// The intrusion X of §2, in frames.
static int handover_x(double seconds)
{
	return (int) llround(seconds * SEMANTIC_FPS);
}

// The forced history of one leg (§5): the incoming take up to x frames before
// the cut, in its own clock, then the last x frames of the song so far. `cut -
// off` codes all told, which is the leg's "semantic_keep" frame count. Returns
// "" or the reason this entry cannot be played.
static std::string handover_keep(const std::vector<int32_t> & song,
	const std::vector<int32_t> & take, int cut, int x, int off, std::vector<int32_t> & out)
{
	if ((size_t) cut > song.size())
	{
		return strf("the song ended at frame %zu, before the cut at %d", song.size(), cut);
	}
	if (cut - x - off < 1 || cut - x < 1)
	{
		return strf("a cut at frame %d with a %d-frame intrusion at offset %+d leaves "
		            "nothing before it", cut, x, off);
	}
	if ((size_t) (cut - off) > take.size())
	{
		return strf("frame %d of the take (cut %d, offset %+d) is past its %zu frames",
		            cut - off, cut, off, take.size());
	}
	out.assign(take.begin(), take.begin() + (cut - x - off));
	out.insert(out.end(), song.begin() + (cut - x), song.begin() + cut);
	return "";
}

// Where each entry cuts (§2). A "frame" is the base take's own timeline and
// needs no score — nor does an "at", which became a frame as it was parsed; a
// label goes through stage 8's resolver and clock against the base score, the
// entries that name one in the order they are given.
static void handover_locate(const std::string & score, std::vector<HandoverEntry> & es)
{
	std::vector<SectionEntry> secs;
	std::vector<size_t>       which;
	for (size_t i = 0; i < es.size(); i++)
	{
		if (es[i].has_frame)
		{
			es[i].found = true;
			es[i].cut   = es[i].frame;
			continue;
		}
		SectionEntry s;
		s.section = es[i].section;
		s.nth     = es[i].nth;
		s.lead    = es[i].lead;
		secs.push_back(s);
		which.push_back(i);
	}
	sections_locate(score, secs);
	sections_frames(secs);
	for (size_t k = 0; k < secs.size(); k++)
	{
		HandoverEntry & e = es[which[k]];
		e.found       = secs[k].found;
		e.line        = secs[k].line;
		e.bar         = secs[k].bar;
		e.bar_seconds = secs[k].seconds;
		e.cut         = secs[k].frame;
	}
}

// How an error names where an entry cuts (§2): an entry that wrote an "at" is
// named by that text — the time the reader typed — with the frame it came to
// beside it; anything else by the frame alone.
static std::string handover_where(const HandoverEntry & h, int frame)
{
	if (!h.has_at)
	{
		return strf("frame %d", frame);
	}
	const std::string at = h.at_json.is_string() ? h.at_json.get<std::string>()
	                                             : h.at_json.dump();
	return strf("%s (frame %d)", at.c_str(), frame);
}

// §2: "Cuts must be strictly increasing; order in the array = order in the
// song." Across the two forms only the resolved frames can say so, which is why
// this is checked once the score has been walked.
static std::string handover_cuts_check(const std::vector<HandoverEntry> & es)
{
	int         prev = 0;
	size_t      at   = 0;
	std::string where;
	for (size_t i = 0; i < es.size(); i++)
	{
		if (!es[i].found)
		{
			continue;
		}
		if (prev > 0 && es[i].cut <= prev)
		{
			return strf("\"handover\" entry %zu cuts at %s, which is not after entry "
			            "%zu's %s — entries are in the order the song plays them",
			            i + 1, handover_where(es[i], es[i].cut).c_str(), at, where.c_str());
		}
		prev  = es[i].cut;
		at    = i + 1;
		where = handover_where(es[i], es[i].cut);
	}
	return "";
}

// ------------------------------------------------------------- generation ---

// Sampling order for the candidate list: score descending, id ascending on ties.
// Hoisted out of sample_step so the bounded heap, the frozen reference's
// nth_element and the final sort share one definition. As a heap comparator it
// makes a *min*-heap: the front is the smallest score held.
static bool by_score_desc(const std::pair<float, int> & a, const std::pair<float, int> & b)
{
	return a.first > b.first;
}

static bool by_score_then_id(const std::pair<float, int> & a, const std::pair<float, int> & b)
{
	return a.first != b.first ? a.first > b.first : a.second < b.second;
}

// sample_step_ref: the stage-5 sampler, frozen. --verify-sampler and
// yue2-sampler-diff run it beside the one below (SPEC_SAMPLER.md §4).
#include "sampler_ref.hpp"

// Scratch for one sequence's sampler. Every buffer is bounded by top_k or
// penalty_window (a few hundred entries), never by n_vocab — the whole point of
// SPEC_SAMPLER §3 is that a decode step allocates nothing.
struct SampleScratch
{
	std::vector<std::pair<llama_token, float>> pen;    // penalised ids, ascending by id
	std::vector<std::pair<float, int>>         heap;   // <= top_k, min-heap by score
	std::vector<std::pair<float, int>>         cand;   // the top-k survivors
	std::vector<double>                        prob;
};

// Visits every *allowed* id in ascending order and hands the callback its
// penalised — still untempered — score. `seg` is the allowed set as up to two
// ascending, disjoint id ranges; `pen` is sorted by id, so one cursor walks it
// alongside the ranges instead of a lookup per id.
template <typename F>
static void scan_allowed(const float * logits, const int seg[2][2],
	const std::vector<std::pair<llama_token, float>> & pen, F && f)
{
	size_t pi = 0;
	for (int g = 0; g < 2; g++)
	{
		for (int i = seg[g][0]; i < seg[g][1]; i++)
		{
			while (pi < pen.size() && pen[pi].first < i)
			{
				pi++;
			}
			f(i, pi < pen.size() && pen[pi].first == i ? pen[pi].second : logits[i]);
		}
	}
}

// One sampling step, mirroring sampling.distribution() exactly: allowed mask →
// min_tokens end mask → window penalty → temperature → top-k → top-p → sample.
//
// NOTE: do not "simplify" this into llama.cpp's sampler chain. llama's
// repetition penalty is a flat logit<=0 ? *p : /p once per windowed token, not
// YuE2's penalty**freq, and its top-p breaks on cum_sum >= p rather than
// cumsum - p > top_p — both differ from the reference at the boundary.
//
// Sparse since stage 6 (SPEC_SAMPLER.md). The mask is gone: the allowed set is
// at most two id ranges, so it is iterated rather than written. The penalty
// touches at most penalty_window ids, so it is a sorted side list rather than a
// mutated copy of 184 704 floats. Only the top_k largest can ever be drawn, so
// the k-th largest is found with a bounded min-heap rather than nth_element over
// every finite entry. Everything from the sort down is the stage-5 code
// operating on the same small candidate vector.
//
// Why the threshold is still taken on *tempered* values (SPEC_SAMPLER §2): x/t
// for t > 0 is monotone, so the k-th largest could be selected untempered and
// tempered afterwards — but distinct x can round to the same float after the
// division, which would add a tied survivor at the boundary that the stage-5
// code kept. Rather than bound that collapse, both passes divide: the second
// pass is a compare per allowed id and the divide is one instruction beside it,
// and for the semantic phase — the long one, and the only one where temperature
// is 1 — there is no divide at all.
//
// Split since stage 12 (SPEC_DRAFT §3.1): shape_step is everything above the
// draw and consumes no RNG, so the speculative path can shape a distribution it
// only compares against. It returns the argmax when greedy (temperature 0),
// else -1 with sc.cand / sc.prob holding the distribution, p descending and id
// ascending on ties. `history` is read for its last penalty_window ids only.
static llama_token shape_step(const float * logits, int n_vocab, const Sampling & s,
	const std::vector<llama_token> & history, int step,
	bool phase_abc, bool legacy_off, SampleScratch & sc, bool mask_end = false)
{
	const float ninf = -std::numeric_limits<float>::infinity();
	const int   end  = phase_abc ? ABC_END : MUSIC_END;

	// The allowed set, ascending: abc is [0, EOD) then ABC_END, semantic is
	// MUSIC_END then the codec block. `end` is masked out below min_tokens.
	int seg[2][2];
	if (phase_abc)
	{
		seg[0][0] = 0;
		seg[0][1] = std::min(EOD, n_vocab);
		seg[1][0] = std::min(end, n_vocab);
		seg[1][1] = std::min(end + 1, n_vocab);
	} else {
		seg[0][0] = std::min(end, n_vocab);
		seg[0][1] = std::min(end + 1, n_vocab);
		seg[1][0] = std::min(CODEC_OFFSET, n_vocab);
		seg[1][1] = std::min(CODEC_OFFSET + CODEC_SIZE, n_vocab);
	}
	// `mask_end` is the same mask kept up for a whole hole of a score template:
	// a hole writes one line, so it may never end the score (SPEC_TEMPLATE §3).
	if (step < s.min_tokens || mask_end)
	{
		const int e = phase_abc ? 1 : 0;
		seg[e][1] = seg[e][0];
	}

	// window penalty over the last penalty_window generated ids. Outside the
	// allowed set the stage-5 code penalised a -inf that stayed -inf, so those
	// ids are simply never visited here.
	sc.pen.clear();
	if (s.repetition_penalty != 1.0 && !history.empty())
	{
		const size_t from = history.size() > (size_t) s.penalty_window
		                    ? history.size() - (size_t) s.penalty_window : 0;
		std::unordered_map<llama_token, int> freq;
		for (size_t i = from; i < history.size(); i++)
		{
			freq[history[i]]++;
		}
		for (const auto & kv : freq)
		{
			if (kv.first < 0 || kv.first >= n_vocab)
			{
				continue;
			}
			const float alpha = (float) std::pow(s.repetition_penalty, (double) kv.second);
			const float v     = logits[kv.first];
			sc.pen.push_back(std::make_pair(kv.first, v < 0 ? v * alpha : v / alpha));
		}
		std::sort(sc.pen.begin(), sc.pen.end());
	}

	// greedy: argmax over the penalised scores, first index on a tie (torch
	// semantics). A fully masked step returns 0, as it did before.
	if (s.temperature == 0)
	{
		int   best = 0;
		float top  = ninf;
		scan_allowed(logits, seg, sc.pen, [&](int i, float v)
		{
			if (v > top)
			{
				top  = v;
				best = i;
			}
		});
		return (llama_token) best;
	}

	if (s.top_k < 1)
	{
		// The stage-5 code indexed cand.begin() + (top_k - 1) here; this is the
		// same contract stated instead of trusted. After the greedy return, which
		// never looked at top_k.
		die("top_k must be >= 1 (got %d)", s.top_k);
	}

	// float division, like torch's float32 tensor / float scalar
	const float t      = (float) s.temperature;
	const bool  temper = s.temperature != 1;

	// One scan: count the candidates (everything still finite) and keep the
	// top_k largest in a min-heap, whose front is then the k-th largest value.
	sc.heap.clear();
	size_t n_cand = 0;
	scan_allowed(logits, seg, sc.pen, [&](int i, float v)
	{
		const float x = temper ? v / t : v;
		if (!(x > ninf))
		{
			return;
		}
		n_cand++;
		if ((int) sc.heap.size() < s.top_k)
		{
			sc.heap.push_back(std::make_pair(x, i));
			std::push_heap(sc.heap.begin(), sc.heap.end(), by_score_desc);
		} else if (x > sc.heap.front().first) {
			std::pop_heap(sc.heap.begin(), sc.heap.end(), by_score_desc);
			sc.heap.back() = std::make_pair(x, i);
			std::push_heap(sc.heap.begin(), sc.heap.end(), by_score_desc);
		}
	});
	if (n_cand == 0)
	{
		die("every token was masked out (step %d)", step);
	}

	// top-k: keep everything >= the k-th largest value — ties included, so more
	// than k can survive. Below the boundary the heap already *is* the whole
	// candidate set and the second scan is skipped.
	sc.cand.clear();
	if (n_cand <= (size_t) s.top_k)
	{
		sc.cand = sc.heap;
	} else {
		const float threshold = sc.heap.front().first;
		sc.cand.reserve((size_t) s.top_k + 8);
		scan_allowed(logits, seg, sc.pen, [&](int i, float v)
		{
			const float x = temper ? v / t : v;
			if (x > ninf && !(x < threshold))
			{
				sc.cand.push_back(std::make_pair(x, i));
			}
		});
	}

	std::sort(sc.cand.begin(), sc.cand.end(), by_score_then_id);

	// softmax over the surviving scores
	sc.prob.assign(sc.cand.size(), 0.0);
	{
		const double top = sc.cand[0].first;
		double       sum = 0;
		for (size_t i = 0; i < sc.cand.size(); i++)
		{
			sc.prob[i] = std::exp((double) sc.cand[i].first - top);
			sum       += sc.prob[i];
		}
		for (size_t i = 0; i < sc.prob.size(); i++)
		{
			sc.prob[i] /= sum;
		}
	}

	// top-p: drop where cumsum - p > top_p, always keeping the head
	if (s.top_p < 1)
	{
		const size_t keep_head = legacy_off ? 3 : 1;
		double       cum       = 0;
		size_t       n         = sc.cand.size();
		for (size_t i = 0; i < sc.cand.size(); i++)
		{
			cum += sc.prob[i];
			if (i >= keep_head && cum - sc.prob[i] > s.top_p)
			{
				n = i;
				break;
			}
		}
		sc.cand.resize(n);
		sc.prob.resize(n);
		double sum = 0;
		for (size_t i = 0; i < sc.prob.size(); i++)
		{
			sum += sc.prob[i];
		}
		for (size_t i = 0; i < sc.prob.size(); i++)
		{
			sc.prob[i] /= sum;
		}
	}
	return -1;
}

// One draw from [0, 1): every RNG use of the sampler and of the speculative
// rounds goes through this, one draw each (SPEC_DRAFT §3.3 step 3).
static double uniform01(std::mt19937_64 & rng)
{
	std::uniform_real_distribution<double> uniform(0.0, 1.0);
	return uniform(rng);
}

// The draw half of sample_step: inverse CDF over what shape_step left.
static llama_token draw_step(const SampleScratch & sc, std::mt19937_64 & rng)
{
	return (llama_token) sc.cand[inverse_cdf(sc.prob.data(), sc.prob.size(), uniform01(rng))].second;
}

static llama_token sample_step(const float * logits, int n_vocab, const Sampling & s,
	const std::vector<llama_token> & history, int step,
	bool phase_abc, bool legacy_off, std::mt19937_64 & rng,
	SampleScratch * scratch = nullptr, bool mask_end = false)
{
	SampleScratch     local;
	SampleScratch &   sc     = scratch != nullptr ? *scratch : local;
	const llama_token greedy = shape_step(logits, n_vocab, s, history, step, phase_abc,
	                                      legacy_off, sc, mask_end);
	return greedy >= 0 ? greedy : draw_step(sc, rng);
}

// LLAMA_BUILD_COMMON is OFF, so this is common/common.cpp's common_batch_add.
// llama_batch_init leaves every member uninitialised (llama.h:954-960) and
// llama_batch_get_one pins seq_id to 0 and pos to NULL — neither can write to a
// slot other than 0, which is the whole point here.
static void batch_add(llama_batch & b, llama_token id, llama_pos pos, int slot, bool want_logits)
{
	const int i = b.n_tokens;
	b.token[i]     = id;
	b.pos[i]       = pos;
	b.n_seq_id[i]  = 1;
	b.seq_id[i][0] = (llama_seq_id) slot;
	b.logits[i]    = want_logits ? 1 : 0;
	b.n_tokens     = i + 1;
}

// --live-cursor: the capture on the batch context, null without the flag. Every
// llama_decode on that context but a replay arms it first (lyric_cursor.hpp).
static LyricCursor * g_live_cursor = nullptr;
// Its status line, null without one. Wiped before anything else is printed.
static CursorView *  g_cursor_view = nullptr;

static void status_clear()
{
	if (g_cursor_view != nullptr)
	{
		g_cursor_view->clear();
	}
}

// Decodes `feed` into one slot in n_batch-sized chunks, so a prefill larger than
// the batch is a loop here instead of llama.cpp's GGML_ASSERT(n_tokens_all <=
// n_batch) abort. Only the last token asks for logits; the returned index is
// that token's position in the final batch, the only index
// llama_get_logits_ith will accept for it (llama.h:1037-1041).
static int decode_feed(llama_context * ctx, llama_batch & b,
	const std::vector<llama_token> & feed, int slot, llama_pos & pos, const char * what)
{
	const size_t n_batch = (size_t) llama_n_batch(ctx);
	size_t       off     = 0;
	int          last    = -1;
	while (off < feed.size())
	{
		const size_t n = std::min(feed.size() - off, n_batch);
		b.n_tokens = 0;
		for (size_t i = 0; i < n; i++)
		{
			batch_add(b, feed[off + i], pos++, slot, off + i + 1 == feed.size());
		}
		last = (int) n - 1;
		if (g_live_cursor != nullptr)
		{
			g_live_cursor->arm(b, llama_n_seq_max(ctx) > 1, false);
		}
		const int ret = llama_decode(ctx, b);
		if (g_live_cursor != nullptr)
		{
			g_live_cursor->disarm();
		}
		if (ret != 0)
		{
			die("llama_decode returned %d on the %s prefix of slot %d", ret, what, slot);
		}
		off += n;
	}
	return last;
}

// ------------------------------------------------------------- artifacts ---

// ---- --guidance-trace: what the branches did to a step ----------------------
// Pure functions on one row of logits, so tests/guidance.cpp checks them on
// small arrays with no model and no device. They run only when the flag is on.

// One row of guidance_trace.npy. The columns are in README.md.
static const int TRACE_COLUMNS = 8;

// One row of draft_trace.npy, per emitted token (SPEC_DRAFT §5): frame, depth
// (1..K accepted draft, K+1 bonus, 0 residual), accepted (1 draft, 0 bonus,
// 2 residual), p(tok), q(tok), Σmin(p, q) at that depth, H(p), p_max.
static const int DRAFT_TRACE_COLUMNS = 8;

// softmax over `n` logits, in double and with the row's maximum subtracted.
// Returns log(sum exp(row)) — so `row[i] - the return value` is log p_i, which
// is where the sampled token's log-probability comes from without going back
// through the probabilities.
static double softmax_row(const float * row, int n, std::vector<double> & out)
{
	out.assign((size_t) n, 0.0);
	double top = row[0];
	for (int i = 1; i < n; i++)
	{
		top = (double) row[i] > top ? (double) row[i] : top;
	}
	double sum = 0;
	for (int i = 0; i < n; i++)
	{
		out[(size_t) i] = std::exp((double) row[i] - top);
		sum += out[(size_t) i];
	}
	for (int i = 0; i < n; i++)
	{
		out[(size_t) i] /= sum;
	}
	return top + std::log(sum);
}

// Total variation: 0.5 * sum |p - q|, 0 for two identical distributions and 1
// for two that share no mass.
static double tv_distance(const std::vector<double> & p, const std::vector<double> & q)
{
	if (p.size() != q.size())
	{
		die("guidance trace: a TV distance between %zu and %zu probabilities",
		    p.size(), q.size());
	}
	double sum = 0;
	for (size_t i = 0; i < p.size(); i++)
	{
		sum += std::fabs(p[i] - q[i]);
	}
	return 0.5 * sum;
}

// The first index holding the row's maximum.
static int argmax_row(const float * row, int n)
{
	int best = 0;
	for (int i = 1; i < n; i++)
	{
		if (row[i] > row[best])
		{
			best = i;
		}
	}
	return best;
}

static json json_request(const Request & r)
{
	json out = json::object();
	out["style"]     = r.style;
	out["lyrics"]    = r.lyrics;
	out["cot"]       = r.cot;
	out["seed"]      = r.seed;
	out["abc"]       = r.has_abc ? json(r.abc) : json(nullptr);
	out["cfg_scale"] = r.has_cfg ? json(r.cfg_scale) : json(nullptr);
	// Deliberately *not* "abc_template": request.json has to stay loadable by
	// the reference's `SongRequest(**request.json)`, which raises on an unknown
	// key. A template job records its template as `template.abc` beside this
	// file, and lands the score it wrote in `abc` — so the artifacts directory
	// is a plain request that reproduces the song (SPEC_TEMPLATE §5).
	//
	// A handover is the exception SPEC_HANDOVER §6 asks for: the block is copied
	// in as the request wrote it, because the song is the legs and nothing else
	// in the directory would reproduce them. Such a request.json is the one form
	// the reference's SongRequest(**request.json) cannot load — it describes a
	// song only this engine renders.
	if (r.has_handover)
	{
		out["handover"] = r.handover_json;
		if (!r.base_take.empty())
		{
			out["base_take"] = r.base_take;
		}
	}
	out["id"]        = r.id;
	return out;
}

static json json_timing(const GenStats & st)
{
	json out = json::object();
	out["seconds"]         = st.seconds;
	out["prefill_seconds"] = st.prefill_seconds;
	out["ttft_seconds"]    = st.ttft_seconds;
	out["output_tokens"]   = st.output_tokens;
	out["content_tokens"]  = st.content_tokens;
	out["output_tps"]      = st.output_tps;
	out["prefix_tokens"]   = st.prefix_tokens;
	// SPEC_GUIDANCE §3: the most sequences this song ever decoded at once, the
	// steps that had more than one, and what prefilling the branches cost.
	out["cfg_branches"]            = st.cfg_branches;
	out["guided_steps"]            = st.guided_steps;
	out["branch_prefill_seconds"]  = st.branch_prefill_seconds;
	// SPEC_KEEP §4: the leading codes this song did not sample, and their cost.
	out["kept_frames"]             = st.kept_frames;
	out["keep_prefill_seconds"]    = st.keep_prefill_seconds;
	// SPEC_SECTIONS §3: the cuts the score phase made, and what they cost.
	out["section_cuts"]             = st.section_cuts;
	out["section_prefill_seconds"]  = st.section_prefill_seconds;
	out["execution"]       = "eager";
	out["attention"]       = "llama.cpp";
	return out;
}

// The `against` curves of one entry, as a guidance.json / sections.json entry
// carries them: nothing at all when the entry opens no branch.
static json json_against(const bool has[BRANCH_KINDS],
	const std::vector<Keyframe> curve[BRANCH_KINDS])
{
	json out = json::object();
	for (int k = 0; k < BRANCH_KINDS; k++)
	{
		if (!has[k])
		{
			continue;
		}
		json list = json::array();
		for (size_t c = 0; c < curve[k].size(); c++)
		{
			json kf = json::array();
			kf.push_back(curve[k][c].offset);
			kf.push_back(curve[k][c].weight);
			list.push_back(kf);
		}
		out[branch_name(k)] = list;
	}
	return out;
}

// The guidance plan as the artifacts record it: the request's own block, plus
// whether the decode loop ever got to each entry (SPEC_GUIDANCE §3).
static json json_guidance(const std::vector<GuidanceEntry> & guide)
{
	json out = json::array();
	for (size_t i = 0; i < guide.size(); i++)
	{
		const GuidanceEntry & g = guide[i];
		json                  e = json::object();
		e["frame"] = g.frame;
		if (g.has_style)
		{
			e["style"] = g.style;
		}
		const json against = json_against(g.has, g.curve);
		if (!against.empty())
		{
			e["against"] = against;
		}
		e["reached"] = g.reached;
		out.push_back(e);
	}
	return out;
}

// The sections block as resolved against the score (SPEC_SECTIONS §5).
// `reached` here is "the label turned up in the written score"; whether the
// decode then got as far as the frame it resolved to is guidance.json's own
// `reached`, on the entry this one compiled into.
static json json_sections(const std::vector<SectionEntry> & es)
{
	json out = json::array();
	for (size_t i = 0; i < es.size(); i++)
	{
		const SectionEntry & s = es[i];
		json                 e = json::object();
		e["section"]     = s.section;
		e["nth"]         = s.nth;
		e["style"]       = s.style;
		e["lead_frames"] = s.lead;
		const json against = json_against(s.has, s.curve);
		if (!against.empty())
		{
			e["against"] = against;
		}
		e["reached"] = s.found;
		e["line"]    = s.found ? json(s.line)    : json(nullptr);
		e["bar"]     = s.found ? json(s.bar)     : json(nullptr);
		e["seconds"] = s.found ? json(s.seconds) : json(nullptr);
		e["frame"]   = s.found ? json(s.frame)   : json(nullptr);
		out.push_back(e);
	}
	return out;
}

// writers.json (SPEC_ACE §3, §4): the entries as they were met, who wrote which lines of
// score.abc and, when ACE was asked for codes, which frames. `ace` is what its part took,
// null when it had none.
static json json_writers(const WriterTurns & t, const std::vector<CodeTurn> & codes, const json & ace)
{
	const auto at = [](int frame) { return frame < 0 ? json(nullptr) : json(frame); };
	json cast    = json::array();
	for (const bool pen : { true, false })
	{
		for (const CastKey & key : pen ? t.cast.score : t.cast.semantic)
		{
			cast.push_back({ { "phase", pen ? "score" : "semantic" }, { "section", key.name }, { "writer", key.ace ? "ace" : "yue2" },
			                 { "reached", key.met > 0 }, { "sections", key.met } });
			if (key.ins)
			{
				cast.back()["ins"] = "ace";
			}
			if (!key.why.empty())
			{
				cast.back()["note"] = key.why;
			}
		}
	}
	json entries = json::array();
	for (const WriterEntry & e : t.entries)
	{
		entries.push_back({ { "section", e.section.empty() ? json(nullptr) : json(e.section) }, { "nth", e.nth },
		                    { "score", t.turns.empty() ? json(nullptr) : json(e.ace ? "ace" : "yue2") }, { "reached", e.found },
		                    { "line", e.found ? json(e.line) : json(nullptr) } });
		if (e.ins)
		{
			entries.back()["ins"] = "ace";
		}
		if (!codes.empty())
		{
			entries.back()["semantic"] = e.codes ? "ace" : "yue2";
			if (t.cast.on)
			{
				entries.back()["clock_frame"]  = (int) llround(e.seconds * SEMANTIC_FPS);
				entries.back()["cursor_frame"] = at(e.cursor);
			} else {
				entries.back()["frame"] = at(e.frame);
			}
		}
		if (e.mapped)
		{
			entries.back()["found_by"]   = "map";
			entries.back()["bar"]        = e.bar;
			entries.back()["confidence"] = std::round((double) e.sure * 1000) / 1000;
		}
		if (!e.note.empty() || !e.why.empty())
		{
			entries.back()["note"] = e.note.empty() ? e.why : e.note;
		}
	}
	json turns = json::array();
	for (const WriterTurn & w : t.turns)
	{
		turns.push_back({ { "writer", w.ace ? "ace" : "yue2" },
		                  { "section", w.section.empty() ? json(nullptr) : json(w.section) },
		                  { "nth", w.section.empty() ? json(nullptr) : json(w.nth) },
		                  { "first_line", w.first }, { "last_line", w.last } });
		if (w.ins > 0)
		{
			turns.back()["ins_blocks"] = w.ins;
		}
	}
	json out = { { "entries", entries }, { "turns", turns } };
	if (t.blocks > 0 || t.over)
	{
		out["ins_blocks"] = { { "written", t.blocks }, { "with_notes", t.played }, { "mended", t.mended } };
		if (t.over)
		{
			out["ins_blocks"]["yue2_from_line"] = t.from;
		}
	}
	if (t.given > 0)
	{
		out["given_lines"] = t.given;
	}
	if (t.cast.on)
	{
		out["cast"] = cast;
	}
	if (!codes.empty())
	{
		json spans = json::array();
		for (const CodeTurn & c : codes)
		{
			spans.push_back({ { "writer", c.ace ? "ace" : "yue2" },
			                  { "section", c.section.empty() ? json(nullptr) : json(c.section) },
			                  { "nth", c.section.empty() ? json(nullptr) : json(c.nth) },
			                  { "first_frame", c.first }, { "last_frame", c.last },
			                  { "clock_frame", at(c.clock) }, { "heard_frame", at(c.heard) }, { "cursor_frame", at(c.cursor) },
			                  { "placed_by", c.entry < 0 || c.section.empty() ? json(nullptr) : json(c.by) } });
			if (c.mapped)
			{
				spans.back()["found_by"] = "map";
			}
			if (c.ending >= 0)
			{
				spans.back()["wanted_end_frame"] = c.ending;
			}
		}
		out["codes"] = spans;
	}
	out["ace"] = ace;
	return out;
}

// The handover as it was played (SPEC_HANDOVER §6): where each entry cut, which
// take took over, how far ahead that take was running and how much of the final
// song it contributed. `take` is the directory an entry named or the `take_<k>`
// the engine rendered; `note` is there only when the entry was skipped.
static json json_handover(const std::vector<HandoverEntry> & es,
	const std::vector<HandoverTake> & takes)
{
	json out = json::array();
	for (size_t i = 0; i < es.size(); i++)
	{
		const HandoverEntry & h = es[i];
		json                  e = json::object();
		e["section"] = h.has_frame ? json(nullptr) : json(h.section);
		e["nth"]     = h.has_frame ? json(nullptr) : json(h.nth);
		e["line"]    = h.has_frame || !h.found ? json(nullptr) : json(h.line);
		e["bar"]     = h.has_frame || !h.found ? json(nullptr) : json(h.bar);
		e["seconds"] = h.has_frame || !h.found ? json(nullptr) : json(h.bar_seconds);
		e["at"]      = h.has_at ? h.at_json : json(nullptr);
		e["frame"]   = h.found ? json(h.cut) : json(nullptr);
		e["take"]    = takes[h.idx].label;
		e["style"]   = takes[h.idx].style;
		e["x"]       = h.x;
		e["offset"]  = h.offset;
		e["z"]       = h.has_z ? json(h.z) : json(nullptr);
		e["hits"]      = h.has_z ? json(h.hits) : json(nullptr);
		e["confident"] = h.confident;
		e["measured"]  = h.confident ? json(nullptr) : json(h.measured);
		e["reached"] = h.reached;
		e["frames"]  = h.gave;
		if (!h.note.empty())
		{
			e["note"] = h.note;
		}
		out.push_back(e);
	}
	return out;
}

static json json_int_array(const std::vector<llama_token> & ids)
{
	json out = json::array();
	for (size_t i = 0; i < ids.size(); i++)
	{
		out.push_back((int) ids[i]);
	}
	return out;
}

static void save_i32_or_die(const std::string & path, const std::vector<int32_t> & v)
{
	const std::vector<int64_t> shape = { (int64_t) v.size() };
	const std::string          err   = npy::save_i32(path.c_str(), shape,
	                                                 v.empty() ? nullptr : v.data());
	if (!err.empty())
	{
		die("%s", err.c_str());
	}
}

struct Artifacts
{
	std::string              dir;
	const Request *          req           = nullptr;
	const GenStats *         st_abc        = nullptr;
	std::vector<llama_token> abc_ids;
	std::vector<llama_token> prefix_sem;
	std::vector<int32_t>     codes;
	std::string              abc_text;
	bool                     have_abc_text = false;
	// SPEC_NEGATIVE §9.3: plan.json says so only when it is false. §10.2: what
	// the model had begun to write on the Q: line, read only for a score_tempo job.
	bool                     header_ok     = true;
	json                     tempo_sampled;
	std::string              template_text;     // "" unless the request was a template
	// null unless the request carried a "guidance" block; a plain `cfg_scale`
	// is in request.json and needs no file of its own (SPEC_GUIDANCE §3).
	const std::vector<GuidanceEntry> * guidance = nullptr;
	// null unless the request carried a "sections" block: the entries as they
	// resolved against the score, which is what says where the tags changed
	// (SPEC_SECTIONS §5). The compiled entries stay in `guidance` above.
	const std::vector<SectionEntry> *  sections = nullptr;
	// null unless the request carried a "semantic_keep": the codes it kept, for
	// the frame count and the digest plan.json records (SPEC_KEEP §4).
	const std::vector<int32_t> *       keep     = nullptr;
	// null unless the request carried a "handover": the entries as they were
	// played, which is what says where the song changed hands (SPEC_HANDOVER §6).
	const json *                       handover = nullptr;
	// null unless the request carried "writers"; the plan ACE read, "" when it had
	// no turn (SPEC_ACE §3).
	const json *                       writers  = nullptr;
	std::string                        ace_plan;
	// null unless --guidance-trace traced this song: TRACE_COLUMNS floats per
	// traced step, written as guidance_trace.npy. A diagnostic, so it is not in
	// plan.json and not in the manifest.
	const std::vector<float> *         trace    = nullptr;
	// The same for the abc steps of a cfg_score job: guidance_trace_abc.npy
	// (SPEC_NEGATIVE §8.3).
	const std::vector<float> *         trace_abc = nullptr;
	// null unless the request carried a "negative_style" or "negative_lyrics" and
	// its branch was built: written as negative_prefix.npy, to be read back with
	// the tokenizer.
	// Like the trace it is not in the manifest (SPEC_NEGATIVE §4).
	const std::vector<llama_token> *   negative = nullptr;
	// null unless --draft-trace: written as draft_trace.npy, a diagnostic like
	// the guidance trace (SPEC_DRAFT §5).
	const std::vector<float> *         draft_trace = nullptr;
	// null unless --stop-runaway cut the score: there is no semantic phase then.
	const Runaway *                    runaway = nullptr;
};

static json json_runaway(const Runaway & r)
{
	json out = json::object();
	out["trigger"]     = r.trigger;
	out["tokens"]      = r.tokens;
	out["vocal_bars"]  = r.bars;
	out["unsung_bars"] = r.unsung;
	return out;
}

static void write_artifacts(const Artifacts & a)
{
	std::error_code ec;
	std::filesystem::create_directories(a.dir, ec);
	if (ec)
	{
		die("cannot create %s: %s", a.dir.c_str(), ec.message().c_str());
	}
	const std::string dir = a.dir + "/";

	// An earlier render's trace does not describe this one, which may get none.
	std::filesystem::remove(dir + "cursor_trace.npy", ec);
	std::filesystem::remove(dir + "cursor_map.json", ec);
	std::filesystem::remove(dir + "score_map.json", ec);
	// Nor do its writers: result.json takes them from this file.
	std::filesystem::remove(dir + "writers.json", ec);
	std::filesystem::remove(dir + "ace_plan.yaml", ec);

	if (a.have_abc_text)
	{
		write_file_or_die(dir + "score.abc", a.abc_text);
	}
	// The template as the request gave it, directives and primer and all — the
	// one thing about a template job that request.json cannot carry.
	if (!a.template_text.empty())
	{
		write_file_or_die(dir + "template.abc", a.template_text);
	}
	// Not in request.json, for the same reason "abc_template" is not: it has to
	// stay loadable by the reference's SongRequest(**request.json).
	if (a.guidance != nullptr)
	{
		write_file_or_die(dir + "guidance.json", dump_py(json_guidance(*a.guidance)));
	}
	if (a.sections != nullptr)
	{
		write_file_or_die(dir + "sections.json", dump_py(json_sections(*a.sections)));
	}
	if (a.handover != nullptr)
	{
		write_file_or_die(dir + "handover.json", dump_py(*a.handover));
	}
	if (a.writers != nullptr)
	{
		write_file_or_die(dir + "writers.json", dump_py(*a.writers));
	}
	if (!a.ace_plan.empty())
	{
		write_file_or_die(dir + "ace_plan.yaml", a.ace_plan);
	}
	if (a.trace != nullptr)
	{
		const std::vector<int64_t> shape = { (int64_t) (a.trace->size() / TRACE_COLUMNS),
		                                     (int64_t) TRACE_COLUMNS };
		const std::string          err   = npy::save((dir + "guidance_trace.npy").c_str(), shape,
		                                             a.trace->empty() ? nullptr : a.trace->data());
		if (!err.empty())
		{
			die("%s", err.c_str());
		}
	}
	if (a.trace_abc != nullptr)
	{
		const std::vector<int64_t> shape = { (int64_t) (a.trace_abc->size() / TRACE_COLUMNS),
		                                     (int64_t) TRACE_COLUMNS };
		const std::string          err   = npy::save((dir + "guidance_trace_abc.npy").c_str(), shape,
		                                             a.trace_abc->empty() ? nullptr : a.trace_abc->data());
		if (!err.empty())
		{
			die("%s", err.c_str());
		}
	}
	if (a.draft_trace != nullptr)
	{
		const std::vector<int64_t> shape = { (int64_t) (a.draft_trace->size() / DRAFT_TRACE_COLUMNS),
		                                     (int64_t) DRAFT_TRACE_COLUMNS };
		const std::string          err   = npy::save((dir + "draft_trace.npy").c_str(), shape,
		                                             a.draft_trace->empty() ? nullptr : a.draft_trace->data());
		if (!err.empty())
		{
			die("%s", err.c_str());
		}
	}
	save_i32_or_die(dir + "abc_tokens.npy", std::vector<int32_t>(a.abc_ids.begin(), a.abc_ids.end()));
	save_i32_or_die(dir + "prefix.npy",     std::vector<int32_t>(a.prefix_sem.begin(), a.prefix_sem.end()));
	if (a.runaway == nullptr)
	{
		save_i32_or_die(dir + "semantic.npy", a.codes);
	} else {
		// An earlier run's would pass for this score's.
		std::filesystem::remove(dir + "semantic.npy", ec);
	}
	if (a.negative != nullptr)
	{
		save_i32_or_die(dir + "negative_prefix.npy",
		                std::vector<int32_t>(a.negative->begin(), a.negative->end()));
	}

	write_file_or_die(dir + "request.json", dump_py(json_request(*a.req)));

	{
		json plan         = json::object();
		plan["request"]   = json_request(*a.req);
		plan["timing"]    = json_timing(*a.st_abc);
		plan["truncated"] = a.st_abc->truncated;
		plan["prefix"]    = json_int_array(a.prefix_sem);
		plan["abc_ids"]   = json_int_array(a.abc_ids);
		plan["abc"]       = a.have_abc_text ? json(a.abc_text) : json(nullptr);
		if (a.runaway != nullptr)
		{
			plan["runaway"] = json_runaway(*a.runaway);
		}
		if (a.guidance != nullptr)
		{
			plan["guidance"] = json_guidance(*a.guidance);
		}
		if (a.sections != nullptr)
		{
			plan["sections"] = json_sections(*a.sections);
		}
		if (a.handover != nullptr)
		{
			plan["handover"] = *a.handover;
		}
		if (a.writers != nullptr)
		{
			plan["writers"] = *a.writers;
		}
		// Not in request.json, like "guidance": SongRequest(**request.json)
		// would raise on it (SPEC_NEGATIVE §4).
		if (a.req->has_negative)
		{
			plan["negative_style"] = a.req->negative_style;
		}
		if (a.req->negative_lyrics)
		{
			plan["negative_lyrics"] = true;
		}
		if (score_guided(*a.req))
		{
			plan["cfg_score"] = a.req->cfg_score;
		}
		if (a.req->has_tempo)
		{
			plan["score_tempo"]         = a.req->score_tempo;
			plan["score_tempo_sampled"] = a.tempo_sampled;
		}
		if (!a.req->score_key.empty())
		{
			plan["score_key"] = a.req->score_key;
		}
		if (a.req->score_temperature != 0)
		{
			plan["score_temperature"] = a.req->score_temperature;
		}
		if (!a.header_ok)
		{
			plan["score_header_ok"] = false;
		}
		// What of this song came from an earlier render, and enough of a digest
		// to tell which. The path is deliberately not here: an artifacts
		// directory has to stay relocatable and carry no local paths (§4).
		if (a.keep != nullptr)
		{
			json keep     = json::object();
			keep["frames"] = (int) a.keep->size();
			keep["sha256"] = hash_sha256_hex(a.keep->data(), a.keep->size() * sizeof(int32_t));
			plan["semantic_keep"] = keep;
		}
		write_file_or_die(dir + "plan.json", dump_py(plan));
	}

	{
		std::vector<std::string> names = { "plan.json", "abc_tokens.npy", "prefix.npy" };
		if (a.have_abc_text)
		{
			names.push_back("score.abc");
		}
		if (!a.template_text.empty())
		{
			names.push_back("template.abc");
		}
		if (a.guidance != nullptr)
		{
			names.push_back("guidance.json");
		}
		if (a.sections != nullptr)
		{
			names.push_back("sections.json");
		}
		if (a.handover != nullptr)
		{
			names.push_back("handover.json");
		}
		if (a.writers != nullptr)
		{
			names.push_back("writers.json");
		}
		if (!a.ace_plan.empty())
		{
			names.push_back("ace_plan.yaml");
		}
		json manifest = json::object();
		for (size_t i = 0; i < names.size(); i++)
		{
			manifest[names[i]] = sha256_file_hex(dir + names[i]);
		}
		write_file_or_die(dir + "plan_manifest.json", dump_py(manifest));
	}
}

// -------------------------------------------------------------------- main ---

static int parse_int_arg(const char * name, const char * text, int lo)
{
	errno = 0;
	char *      endp  = nullptr;
	const long  value = strtol(text, &endp, 10);
	if (errno != 0 || endp == text || *endp != '\0' || value < lo || value > CONTEXT)
	{
		die("%s must be an integer in [%d, %d] (got \"%s\")", name, lo, CONTEXT, text);
	}
	return (int) value;
}

static int parse_positive_arg(const char * name, const char * text)
{
	return parse_int_arg(name, text, 1);
}

// One `[offset, weight]` list. SPEC_GUIDANCE §2.3: non-empty, offsets
// non-decreasing and >= 0, weights finite and within +-GUIDANCE_MAX_WEIGHT.
static std::string parse_curve(const json & v, const char * what, std::vector<Keyframe> & out)
{
	if (!v.is_array() || v.empty())
	{
		return strf("\"%s\" must be a non-empty list of [offset, weight] pairs", what);
	}
	for (size_t i = 0; i < v.size(); i++)
	{
		const json & kf = v[i];
		if (!kf.is_array() || kf.size() != 2 || !kf[0].is_number_integer() || !kf[1].is_number())
		{
			return strf("\"%s\" keyframe %zu must be [offset, weight]", what, i + 1);
		}
		Keyframe k;
		const long long offset = kf[0].get<long long>();
		if (offset < 0 || offset > GUIDANCE_MAX_OFFSET)
		{
			return strf("\"%s\" keyframe %zu: offset must be in [0, %d] frames",
			            what, i + 1, GUIDANCE_MAX_OFFSET);
		}
		k.offset = (int) offset;
		k.weight = kf[1].get<double>();
		if (!std::isfinite(k.weight) || std::fabs(k.weight) > GUIDANCE_MAX_WEIGHT)
		{
			return strf("\"%s\" keyframe %zu: weight must be finite and within +-%g",
			            what, i + 1, GUIDANCE_MAX_WEIGHT);
		}
		if (!out.empty() && k.offset < out.back().offset)
		{
			return strf("\"%s\" keyframe %zu: offsets must not decrease", what, i + 1);
		}
		out.push_back(k);
	}
	return "";
}

// The `against` object of a guidance or a sections entry: one curve per branch
// kind and nothing else (SPEC_GUIDANCE §2.3).
static std::string parse_against(const json & v, bool has[BRANCH_KINDS],
	std::vector<Keyframe> curve[BRANCH_KINDS])
{
	if (!v.is_object() || v.empty())
	{
		return "\"against\" must be a non-empty object (previous, blank)";
	}
	for (json::const_iterator a = v.begin(); a != v.end(); ++a)
	{
		const int kind = a.key() == "previous" ? BRANCH_PREVIOUS
		                 : a.key() == "blank"   ? BRANCH_BLANK : -1;
		if (kind < 0)
		{
			return strf("\"against\": unknown branch \"%s\" (previous, blank)",
			            a.key().c_str());
		}
		const std::string err = parse_curve(a.value(), a.key().c_str(), curve[kind]);
		if (!err.empty())
		{
			return strf("\"against\": %s", err.c_str());
		}
		has[kind] = true;
	}
	return "";
}

// The "guidance" block. New in stage 7, so it is strict: an unknown key inside
// an entry or inside "against" is an error rather than something ignored.
static std::string parse_guidance(const json & v, std::vector<GuidanceEntry> & out)
{
	if (!v.is_array() || v.empty())
	{
		return "must be a non-empty list of entries";
	}
	for (size_t i = 0; i < v.size(); i++)
	{
		const json & e = v[i];
		if (!e.is_object())
		{
			return strf("entry %zu is not an object", i + 1);
		}
		GuidanceEntry g;
		bool          has_frame = false;
		for (json::const_iterator it = e.begin(); it != e.end(); ++it)
		{
			const std::string & key = it.key();
			if (key == "frame")
			{
				if (!it.value().is_number_integer() || it.value().get<long long>() < 0 ||
				    it.value().get<long long>() > CONTEXT)
				{
					return strf("entry %zu: \"frame\" must be an integer in [0, %d]",
					            i + 1, CONTEXT);
				}
				g.frame   = it.value().get<int>();
				has_frame = true;
			} else if (key == "style") {
				if (!it.value().is_string())
				{
					return strf("entry %zu: \"style\" must be a string", i + 1);
				}
				g.has_style = true;
				g.style     = it.value().get<std::string>();
			} else if (key == "against") {
				const std::string err = parse_against(it.value(), g.has, g.curve);
				if (!err.empty())
				{
					return strf("entry %zu: %s", i + 1, err.c_str());
				}
			} else {
				return strf("entry %zu: unknown key \"%s\" (frame, style, against)",
				            i + 1, key.c_str());
			}
		}
		if (!has_frame)
		{
			return strf("entry %zu needs a \"frame\"", i + 1);
		}
		out.push_back(g);
	}
	return "";
}

// The "sections" block (SPEC_SECTIONS §2). Strict like "guidance": `section`
// and `style` are both required, and an unknown key is an error.
static std::string parse_sections(const json & v, std::vector<SectionEntry> & out)
{
	if (!v.is_array() || v.empty())
	{
		return "must be a non-empty list of entries";
	}
	for (size_t i = 0; i < v.size(); i++)
	{
		const json & e = v[i];
		if (!e.is_object())
		{
			return strf("entry %zu is not an object", i + 1);
		}
		SectionEntry s;
		bool         has_style = false;
		for (json::const_iterator it = e.begin(); it != e.end(); ++it)
		{
			const std::string & key = it.key();
			if (key == "section")
			{
				if (!it.value().is_string() || it.value().get<std::string>().empty())
				{
					return strf("entry %zu: \"section\" must be a label name, as the score "
					            "writes it after the \"%% \"", i + 1);
				}
				s.section = it.value().get<std::string>();
			} else if (key == "nth") {
				if (!it.value().is_number_integer() || it.value().get<long long>() < 1 ||
				    it.value().get<long long>() > SECTIONS_MAX_NTH)
				{
					return strf("entry %zu: \"nth\" must be an integer in [1, %d]",
					            i + 1, SECTIONS_MAX_NTH);
				}
				s.nth = it.value().get<int>();
			} else if (key == "style") {
				if (!it.value().is_string() || it.value().get<std::string>().empty())
				{
					return strf("entry %zu: \"style\" must be the tag string that holds from "
					            "this section on", i + 1);
				}
				s.style   = it.value().get<std::string>();
				has_style = true;
			} else if (key == "lead_frames") {
				if (!it.value().is_number_integer() || it.value().get<long long>() < 0 ||
				    it.value().get<long long>() > SECTIONS_MAX_LEAD)
				{
					return strf("entry %zu: \"lead_frames\" must be an integer in [0, %d] "
					            "(25 frames = 1 s)", i + 1, SECTIONS_MAX_LEAD);
				}
				s.lead = it.value().get<int>();
			} else if (key == "against") {
				const std::string err = parse_against(it.value(), s.has, s.curve);
				if (!err.empty())
				{
					return strf("entry %zu: %s", i + 1, err.c_str());
				}
			} else {
				return strf("entry %zu: unknown key \"%s\" (section, nth, style, "
				            "lead_frames, against)", i + 1, key.c_str());
			}
		}
		if (s.section.empty())
		{
			return strf("entry %zu needs a \"section\"", i + 1);
		}
		if (!has_style)
		{
			return strf("entry %zu needs a \"style\": the tags from this section on", i + 1);
		}
		out.push_back(s);
	}
	return "";
}

// Digits and nothing else, at least one of them.
static bool all_digits(const std::string & s)
{
	for (size_t i = 0; i < s.size(); i++)
	{
		if (s[i] < '0' || s[i] > '9')
		{
			return false;
		}
	}
	return !s.empty();
}

// Seconds as a player writes them: "78.6", "1:18.6", "1:18" — at most one
// colon, seconds under 60 when there is one, the fraction optional and a digit
// on both sides of the point when there is one. No sign, no space, nothing
// before or after (§2). Returns false on anything else.
static bool parse_clock(const std::string & s, double & out)
{
	const size_t      colon = s.find(':');
	const std::string mins  = colon == std::string::npos ? std::string() : s.substr(0, colon);
	const std::string secs  = colon == std::string::npos ? s : s.substr(colon + 1);
	const size_t      dot   = secs.find('.');
	// A second colon makes the seconds part "2:3", which is not digits either.
	// The lengths are what keeps the conversions below in range; a cut is at
	// most CONTEXT frames into the song anyway.
	if (secs.size() > 24 || mins.size() > 9 ||
	    (colon != std::string::npos && !all_digits(mins)))
	{
		return false;
	}
	if (dot == std::string::npos ? !all_digits(secs)
	                             : !(all_digits(secs.substr(0, dot)) &&
	                                 all_digits(secs.substr(dot + 1))))
	{
		return false;
	}
	out = std::atof(secs.c_str());
	if (colon == std::string::npos)
	{
		return true;
	}
	if (out >= 60)
	{
		return false;
	}
	out += (double) std::atoi(mins.c_str()) * 60;
	return true;
}

// "at" (§2): a time in the base take's audio, as a number of seconds or as one
// of the string forms. Returns false on anything else — a JSON type that is
// neither, a number that is negative or not finite, or a string that is not a
// clock.
static bool parse_at(const json & v, double & seconds)
{
	if (v.is_number())
	{
		seconds = v.get<double>();
		return std::isfinite(seconds) && seconds >= 0;
	}
	return v.is_string() && parse_clock(v.get<std::string>(), seconds);
}

// The "handover" block (SPEC_HANDOVER §2). Strict like "sections": an entry
// says where the song changes hands, in one of the three forms, and what takes
// over, in one of the three. Unknown keys are errors.
static std::string parse_handover(const json & v, std::vector<HandoverEntry> & out)
{
	if (!v.is_array() || v.empty())
	{
		return "must be a non-empty list of entries";
	}
	for (size_t i = 0; i < v.size(); i++)
	{
		const json & e = v[i];
		if (!e.is_object())
		{
			return strf("entry %zu is not an object", i + 1);
		}
		HandoverEntry h;
		// Which of the three ways of saying where, and whether the two keys
		// that belong to a label were written: both are rules of their own, and
		// a "frame" and an "at" are the same field once parsed.
		bool key_frame = false;
		bool key_label = false;
		for (json::const_iterator it = e.begin(); it != e.end(); ++it)
		{
			const std::string & key = it.key();
			if (key == "frame")
			{
				key_frame = true;
				if (!it.value().is_number_integer() || it.value().get<long long>() < 1 ||
				    it.value().get<long long>() > CONTEXT)
				{
					return strf("entry %zu: \"frame\" must be an integer in [1, %d]",
					            i + 1, CONTEXT);
				}
				h.frame     = it.value().get<int>();
				h.has_frame = true;
			} else if (key == "at") {
				double seconds = 0;
				if (!parse_at(it.value(), seconds))
				{
					return strf("entry %zu: \"at\" must be a time in the base take's audio — "
					            "seconds as a number (78.6) or as a string (\"78.6\", "
					            "\"1:18.6\", \"1:18\")", i + 1);
				}
				// Rounded as a double: a number like 1e30 is a finite time, and
				// no integer holds its frame.
				const double frame = std::round(seconds * SEMANTIC_FPS);
				if (frame < 1 || frame > CONTEXT)
				{
					return strf("entry %zu: \"at\" is frame %.0f, and a cut must be in "
					            "[1, %d] — 25 frames = 1 s", i + 1, frame, CONTEXT);
				}
				h.frame     = (int) frame;
				h.has_frame = true;
				h.has_at    = true;
				h.at_json   = it.value();
			} else if (key == "section") {
				if (!it.value().is_string() || it.value().get<std::string>().empty())
				{
					return strf("entry %zu: \"section\" must be a label name, as the score "
					            "writes it after the \"%% \"", i + 1);
				}
				h.section = it.value().get<std::string>();
			} else if (key == "nth") {
				key_label = true;
				if (!it.value().is_number_integer() || it.value().get<long long>() < 1 ||
				    it.value().get<long long>() > SECTIONS_MAX_NTH)
				{
					return strf("entry %zu: \"nth\" must be an integer in [1, %d]",
					            i + 1, SECTIONS_MAX_NTH);
				}
				h.nth = it.value().get<int>();
			} else if (key == "lead_frames") {
				key_label = true;
				if (!it.value().is_number_integer() || it.value().get<long long>() < 0 ||
				    it.value().get<long long>() > SECTIONS_MAX_LEAD)
				{
					return strf("entry %zu: \"lead_frames\" must be an integer in [0, %d] "
					            "(25 frames = 1 s)", i + 1, SECTIONS_MAX_LEAD);
				}
				h.lead = it.value().get<int>();
			} else if (key == "style") {
				if (!it.value().is_string() || it.value().get<std::string>().empty())
				{
					return strf("entry %zu: \"style\" must be the tag string the engine "
					            "renders this take under", i + 1);
				}
				h.style     = it.value().get<std::string>();
				h.has_style = true;
			} else if (key == "take") {
				if (!it.value().is_string() || it.value().get<std::string>().empty())
				{
					return strf("entry %zu: \"take\" must be the artifacts directory of an "
					            "earlier render of this score", i + 1);
				}
				h.take = it.value().get<std::string>();
			} else if (key == "seconds") {
				if (!it.value().is_number() ||
				    it.value().get<double>() < HANDOVER_MIN_SECONDS ||
				    it.value().get<double>() > HANDOVER_MAX_SECONDS)
				{
					return strf("entry %zu: \"seconds\" must be a number in [%g, %g] — the "
					            "intrusion, 5 s blends and 1 s cuts", i + 1,
					            HANDOVER_MIN_SECONDS, HANDOVER_MAX_SECONDS);
				}
				h.seconds = it.value().get<double>();
			} else if (key == "offset") {
				if (it.value().is_string() && it.value().get<std::string>() == "auto")
				{
					h.auto_off = true;
				} else if (it.value().is_number_integer() &&
				           std::abs(it.value().get<long long>()) <= HANDOVER_RANGE) {
					h.auto_off = false;
					h.offset   = it.value().get<int>();
				} else {
					return strf("entry %zu: \"offset\" must be \"auto\" or an integer in "
					            "[-%d, %d] — frames the incoming take runs ahead of the song",
					            i + 1, HANDOVER_RANGE, HANDOVER_RANGE);
				}
			} else {
				return strf("entry %zu: unknown key \"%s\" (section, nth, lead_frames, frame, "
				            "at, style, take, seconds, offset)", i + 1, key.c_str());
			}
		}
		std::vector<std::string> where;
		if (!h.section.empty())
		{
			where.push_back("\"section\"");
		}
		if (key_frame)
		{
			where.push_back("\"frame\"");
		}
		if (h.has_at)
		{
			where.push_back("\"at\"");
		}
		if (where.size() > 1)
		{
			return strf("entry %zu: %s and %s are two ways to say where the cut is — "
			            "name the label, the frame or the time, not both", i + 1,
			            where[0].c_str(), where[1].c_str());
		}
		if (where.empty())
		{
			return strf("entry %zu needs a \"section\" (with an optional \"nth\"), a "
			            "\"frame\" or an \"at\": where the song changes hands", i + 1);
		}
		if (key_label && h.section.empty())
		{
			return strf("entry %zu: \"nth\" and \"lead_frames\" say which %% label the cut "
			            "is at — they belong to a \"section\", not to a frame or a time",
			            i + 1);
		}
		if (h.has_style && !h.take.empty())
		{
			return strf("entry %zu: \"style\" and \"take\" are two ways to name what takes "
			            "over — the tags to render, or a render to read", i + 1);
		}
		out.push_back(h);
	}
	return "";
}

// The "semantic_keep" block (SPEC_KEEP §2): the start of an earlier render,
// forced as history instead of being sampled. Strict like "guidance" — both
// keys are required and an unknown one is an error rather than something
// ignored. The file itself is read later, once the base directory is known.
static std::string parse_semantic_keep(const json & v, Request & req)
{
	if (!v.is_object())
	{
		return "must be an object with a \"file\" and a \"frames\"";
	}
	bool has_frames = false;
	for (json::const_iterator it = v.begin(); it != v.end(); ++it)
	{
		const std::string & key = it.key();
		if (key == "file")
		{
			if (!it.value().is_string() || it.value().get<std::string>().empty())
			{
				return "\"file\" must be a path to a semantic.npy";
			}
			req.keep_file = it.value().get<std::string>();
		} else if (key == "frames") {
			if (!it.value().is_number_integer() || it.value().get<long long>() < 1 ||
			    it.value().get<long long>() > CONTEXT)
			{
				return strf("\"frames\" must be an integer in [1, %d]", CONTEXT);
			}
			req.keep_frames = it.value().get<int>();
			has_frames      = true;
		} else {
			return strf("unknown key \"%s\" (file, frames)", key.c_str());
		}
	}
	if (req.keep_file.empty())
	{
		return "needs a \"file\"";
	}
	if (!has_frames)
	{
		// Deliberately no implicit "all of it": the last frames of a render are
		// where it ended, and keeping them by accident keeps the ending too.
		return "needs a \"frames\": how many leading codes of the file to keep";
	}
	return "";
}

// "ace" (SPEC_ACE §2): what ACE Music's model is asked for where it differs from
// the request's own fields. Overwrites the members of `job` it has a key for.
static std::string parse_ace(const json & v, AceJob & job)
{
	if (!v.is_object())
	{
		return "must be an object";
	}
	for (auto it = v.begin(); it != v.end(); ++it)
	{
		const std::string & key   = it.key();
		const json &        value = it.value();
		if (key == "caption" || key == "lyrics" || key == "plan" || key == "language")
		{
			if (value.is_null())
			{
				continue;
			}
			if (!value.is_string())
			{
				return strf("\"%s\" must be a string", key.c_str());
			}
			const std::string text = value.get<std::string>();
			if (key == "language" && (text.size() < 2 || text.size() > 3 ||
			    text.find_first_not_of("abcdefghijklmnopqrstuvwxyz") != std::string::npos))
			{
				return "\"language\" must be the code of the vocals' language (\"en\")";
			}
			if (key == "plan" && text.find_first_not_of(" \t\n\r\f\v") == std::string::npos)
			{
				return "\"plan\" requires nonempty text";
			}
			(key == "caption" ? job.caption : key == "lyrics" ? job.lyrics : key == "plan" ? job.plan : job.language) = text;
		} else if (key == "seed") {
			if (value.is_null())
			{
				continue;
			}
			if (!value.is_number_unsigned() || value.get<uint64_t>() >= (uint64_t) 1 << 63)
			{
				return "\"seed\" must be a non-negative integer below 2**63";
			}
			job.seed = value.get<uint64_t>();
		} else if (key == "rewrite_caption") {
			if (value.is_null())
			{
				continue;
			}
			if (!value.is_boolean())
			{
				return "\"rewrite_caption\" must be true or false";
			}
			job.rewrite_caption = value.get<bool>();
		} else if (key == "score_sampling") {
			if (value.is_null())
			{
				continue;
			}
			if (!value.is_object())
			{
				return "\"score_sampling\" must be an object";
			}
			// The bounds are the release's (src/ace/sampling.h, lm_sampling_valid).
			for (auto s = value.begin(); s != value.end(); ++s)
			{
				if (s.key() == "top_k")
				{
					if (!s.value().is_number_integer() || s.value().get<int64_t>() < 1 || s.value().get<int64_t>() > 1000)
					{
						return "\"top_k\" must be an integer in [1, 1000]";
					}
					job.score.top_k = s.value().get<int>();
				} else if (s.key() == "temperature") {
					if (!s.value().is_number() || !(s.value().get<double>() >= 0.05 && s.value().get<double>() <= 2))
					{
						return "\"temperature\" must be a number in [0.05, 2]";
					}
					job.score.temperature = s.value().get<double>();
				} else if (s.key() == "top_p") {
					if (!s.value().is_number() || !(s.value().get<double>() >= 0.01 && s.value().get<double>() <= 1))
					{
						return "\"top_p\" must be a number in [0.01, 1]";
					}
					job.score.top_p = s.value().get<double>();
				} else {
					return strf("\"score_sampling\": unknown key \"%s\" (temperature, top_k, top_p)", s.key().c_str());
				}
			}
		} else {
			return strf("unknown key \"%s\" (caption, lyrics, plan, language, seed, rewrite_caption, "
			            "score_sampling)", key.c_str());
		}
	}
	return "";
}

// "writers" as an object: { "score": { "intro": "ace", "*": "yue2" }, "semantic": { "verse": "ace" } }.
static std::string parse_cast(const json & v, WriterCast & out)
{
	if (v.empty())
	{
		return "needs a \"score\" or a \"semantic\"";
	}
	const auto writer = [](const json & value) { return value == "yue2" || value == "ace"; };
	for (auto phase = v.begin(); phase != v.end(); ++phase)
	{
		const bool pen = phase.key() == "score";
		if (!pen && phase.key() != "semantic")
		{
			return strf("unknown key \"%s\" (score, semantic)", phase.key().c_str());
		}
		if (!phase.value().is_object())
		{
			return strf("\"%s\" must be an object: a section's name and who has it, \"yue2\" or \"ace\"", phase.key().c_str());
		}
		for (auto it = phase.value().begin(); it != phase.value().end(); ++it)
		{
			const std::string where = strf("\"%s\", \"%s\"", phase.key().c_str(), it.key().c_str());
			const json &      value = it.value();
			CastKey           key;
			key.name = it.key();
			if (key.name.empty())
			{
				return where + ": a key is a label name, as the score writes it after the \"% \"";
			}
			if (!pen && value.is_object())
			{
				for (auto field = value.begin(); field != value.end(); ++field)
				{
					if (field.key() != "by" && field.key() != "lead_frames")
					{
						return strf("%s: unknown key \"%s\" (by, lead_frames)", where.c_str(), field.key().c_str());
					}
				}
				if (!value.contains("by") || !writer(value["by"]))
				{
					return where + ": \"by\" must be \"yue2\" or \"ace\"";
				}
				const json lead = value.value("lead_frames", json(CODES_LEAD));
				if (!lead.is_number_integer() || lead.get<long long>() < 0 || lead.get<long long>() > SECTIONS_MAX_LEAD)
				{
					return strf("%s: \"lead_frames\" must be an integer in [0, %d]", where.c_str(), SECTIONS_MAX_LEAD);
				}
				key.lead = lead.get<int>();
				key.ace  = value["by"] == "ace";
			} else if (writer(value)) {
				key.ace = value == "ace";
			} else if (pen && value.is_object() && value.size() == 2 && value.value("vocal", json()) == "yue2" && value.value("ins", json()) == "ace") {
				key.ins = true;
			} else {
				return where + (pen ? " must be \"yue2\" or \"ace\", or { \"vocal\": \"yue2\", \"ins\": \"ace\" }"
				                    : " must be \"yue2\", \"ace\" or { \"by\": ..., \"lead_frames\": ... }");
			}
			(pen ? out.score : out.semantic).push_back(key);
		}
	}
	out.on = true;
	return "";
}

// "writers" as a list (SPEC_ACE §2). A missing "score" leaves the pen where it was.
static std::string parse_writers(const json & v, std::vector<WriterEntry> & out)
{
	if (!v.is_array() || v.empty())
	{
		return "must be a non-empty list of entries, or an object with a cast for \"score\" and \"semantic\"";
	}
	for (size_t i = 0; i < v.size(); i++)
	{
		if (!v[i].is_object())
		{
			return strf("entry %zu is not an object", i + 1);
		}
		WriterEntry e;
		e.ace = !out.empty() && out.back().ace;
		for (auto it = v[i].begin(); it != v[i].end(); ++it)
		{
			const std::string & key   = it.key();
			const json &        value = it.value();
			if (key == "section")
			{
				if (!value.is_string() || value.get<std::string>().empty())
				{
					return strf("entry %zu: \"section\" must be a label name, as the score "
					            "writes it after the \"%% \"", i + 1);
				}
				e.section = value.get<std::string>();
			} else if (key == "nth") {
				if (!value.is_number_integer() || value.get<long long>() < 1 ||
				    value.get<long long>() > SECTIONS_MAX_NTH)
				{
					return strf("entry %zu: \"nth\" must be an integer in [1, %d]", i + 1, SECTIONS_MAX_NTH);
				}
				e.nth = value.get<int>();
			} else if (key == "score" || key == "semantic") {
				if (value != "yue2" && value != "ace")
				{
					return strf("entry %zu: \"%s\" must be \"yue2\" or \"ace\"", i + 1, key.c_str());
				}
				(key == "score" ? e.ace : e.codes) = value == "ace";
			} else if (key == "frame") {
				if (!value.is_number_integer() || value.get<long long>() < 1 || value.get<long long>() > CONTEXT)
				{
					return strf("entry %zu: \"frame\" must be an integer in [1, %d], 25 to the second", i + 1, CONTEXT);
				}
				e.frame = value.get<int>();
			} else if (key == "lead_frames") {
				if (!value.is_number_integer() || value.get<long long>() < 0 ||
				    value.get<long long>() > SECTIONS_MAX_LEAD)
				{
					return strf("entry %zu: \"lead_frames\" must be an integer in [0, %d]", i + 1, SECTIONS_MAX_LEAD);
				}
				e.lead = value.get<int>();
			} else {
				return strf("entry %zu: unknown key \"%s\" (section, nth, score, semantic, frame, lead_frames)",
				            i + 1, key.c_str());
			}
		}
		if (!v[i].contains("score") && !v[i].contains("semantic"))
		{
			return strf("entry %zu needs a \"score\" or a \"semantic\"", i + 1);
		}
		if (e.section.empty() && (i > 0 || v[i].contains("nth")))
		{
			return strf("entry %zu needs a \"section\": only the first entry can hold from the start of "
			            "the score", i + 1);
		}
		if (e.section == "*" && v[i].contains("nth"))
		{
			return strf("entry %zu: \"*\" is the section after the entry before, and has no \"nth\"", i + 1);
		}
		if (v[i].contains("frame") || v[i].contains("lead_frames"))
		{
			if (e.section.empty() || !v[i].contains("semantic"))
			{
				return strf("entry %zu: \"frame\" and \"lead_frames\" say where the codes change hands: they need "
				            "a \"section\" and a \"semantic\"", i + 1);
			}
			if (v[i].contains("frame") && v[i].contains("lead_frames"))
			{
				return strf("entry %zu: \"frame\" is the frame itself, \"lead_frames\" is counted back from the "
				            "section's beginning: one of them", i + 1);
			}
			for (size_t k = 0; k < out.size(); k++)
			{
				if (e.frame >= 0 && out[k].frame >= e.frame)
				{
					return strf("entry %zu: frame %d is not behind entry %zu's %d", i + 1, e.frame, k + 1, out[k].frame);
				}
			}
		}
		out.push_back(e);
	}
	return "";
}

// Whether ACE has a turn to hope for: at the codes, and at anything.
static bool cast_ace(const std::vector<CastKey> & keys)
{
	return std::any_of(keys.begin(), keys.end(), [](const CastKey & key) { return key.ace || key.ins; });
}
static bool codes_want_ace(const Request & r)
{
	return cast_ace(r.cast.semantic) || std::any_of(r.writers.begin(), r.writers.end(), [](const WriterEntry & e) { return e.codes; });
}
static bool writers_want_ace(const Request & r)
{
	return codes_want_ace(r) || cast_ace(r.cast.score) ||
	       std::any_of(r.writers.begin(), r.writers.end(), [](const WriterEntry & e) { return e.ace; });
}

// What ACE is asked to write for a request that parsed: the request's own fields,
// then its "ace" block over them.
static std::string ace_job(const Request & r, AceJob & job)
{
	job         = AceJob();
	job.caption = r.style;
	job.lyrics  = r.lyrics;
	job.key     = r.score_key;
	job.tempo   = r.has_tempo ? r.score_tempo : 0;
	job.seed    = r.seed;
	return r.ace.is_null() ? "" : parse_ace(r.ace, job);
}

// The request as JSON, with `where` naming it in the error messages. Split out
// of parse_request so tests/guidance.cpp can drive the request errors of
// SPEC_GUIDANCE §2.3/§2.4 without a file on disk.
static std::string parse_request_json(const json & root, const std::string & where, Request & req)
{
	const char * path = where.c_str();
	if (!root.is_object())
	{
		return strf("%s: expected a JSON object", path);
	}

	// A request cannot pick the VAE's matmul precision: `yue2 song`/`yue2 batch`
	// decode it in the process that ran the NAR, and ggml-vulkan fixes operand
	// staging at device init (SPEC_SINGLE.md §2.2). This runs before any model
	// loads.
	if (root.contains("vk_f16_matmul"))
	{
		return strf("%s: \"vk_f16_matmul\": song/batch decode the VAE in-process at the "
		            "NAR's Vulkan precision; for the exact-F32 decode run the stage on its "
		            "own: yue2 vae -m yue2-vae-f32.gguf -i ARTIFACTS/latent.npy -o OUT.flac",
		            path);
	}

	if (root.contains("style") && root["style"].is_string())
	{
		req.style = root["style"].get<std::string>();
	} else if (root.contains("tags") && root["tags"].is_string()) {
		req.style = root["tags"].get<std::string>();
	} else {
		return strf("%s: needs a \"style\" (or \"tags\") string", path);
	}
	if (root.contains("lyrics") && root["lyrics"].is_string())
	{
		req.lyrics = root["lyrics"].get<std::string>();
	} else {
		return strf("%s: needs a \"lyrics\" string (or a \"lyrics_file\")", path);
	}
	if (root.contains("cot") && !root["cot"].is_null())
	{
		if (!root["cot"].is_string())
		{
			return strf("%s: \"cot\" must be a string", path);
		}
		req.cot = root["cot"].get<std::string>();
	}
	if (root.contains("seed") && !root["seed"].is_null())
	{
		// protocol.SongRequest: an integer in [0, 2**63). Read it as an exact
		// uint64 — never through a double, which loses seeds above 2**53.
		const json & v = root["seed"];
		if (!v.is_number_unsigned())
		{
			return strf("%s: \"seed\" must be a non-negative integer below 2**63", path);
		}
		req.seed = v.get<uint64_t>();
	}
	if (root.contains("id") && !root["id"].is_null())
	{
		if (!root["id"].is_string())
		{
			return strf("%s: \"id\" must be a string", path);
		}
		req.id = root["id"].get<std::string>();
	}
	if (root.contains("abc") && !root["abc"].is_null())
	{
		if (!root["abc"].is_string())
		{
			return strf("%s: \"abc\" must be a string or null", path);
		}
		req.has_abc = true;
		req.abc     = root["abc"].get<std::string>();
	}
	if (root.contains("abc_template") && !root["abc_template"].is_null())
	{
		if (!root["abc_template"].is_string())
		{
			return strf("%s: \"abc_template\" must be a string or null", path);
		}
		req.has_tpl      = true;
		req.abc_template = root["abc_template"].get<std::string>();
	}
	if (root.contains("cfg_scale") && !root["cfg_scale"].is_null())
	{
		if (!root["cfg_scale"].is_number())
		{
			return strf("%s: \"cfg_scale\" must be a number or null", path);
		}
		req.has_cfg   = true;
		req.cfg_scale = root["cfg_scale"].get<double>();
	}
	if (root.contains("negative_style") && !root["negative_style"].is_null())
	{
		if (!root["negative_style"].is_string())
		{
			return strf("%s: \"negative_style\" must be a string or null: the tags the song "
			            "is pushed away from", path);
		}
		req.has_negative   = true;
		req.negative_style = root["negative_style"].get<std::string>();
	}
	if (root.contains("negative_lyrics") && !root["negative_lyrics"].is_null())
	{
		if (!root["negative_lyrics"].is_boolean())
		{
			return strf("%s: \"negative_lyrics\" must be true, false or null: whether the "
			            "negative branch sings the song's lyrics", path);
		}
		req.negative_lyrics = root["negative_lyrics"].get<bool>();
	}
	if (root.contains("cfg_score") && !root["cfg_score"].is_null())
	{
		if (!root["cfg_score"].is_number())
		{
			return strf("%s: \"cfg_score\" must be a number or null: the guidance scale of "
			            "the score phase", path);
		}
		req.cfg_score = root["cfg_score"].get<double>();
	}
	if (root.contains("score_tempo") && !root["score_tempo"].is_null())
	{
		if (!root["score_tempo"].is_number())
		{
			return strf("%s: \"score_tempo\" must be a number or null: the score's tempo in "
			            "quarter notes per minute", path);
		}
		req.has_tempo   = true;
		req.score_tempo = root["score_tempo"].get<double>();
	}
	if (root.contains("score_key") && !root["score_key"].is_null())
	{
		// Checked here and not in validate_request: "" is the unset value there.
		if (!root["score_key"].is_string() || !valid_key(root["score_key"].get<std::string>()))
		{
			return strf("%s: \"score_key\" must be a key the way a score's K: line has it, or "
			            "null: a tonic A-G with # or b, then m for minor, at most seven sharps "
			            "or flats (\"Gm\", \"Eb\", \"F#m\")", path);
		}
		req.score_key = root["score_key"].get<std::string>();
	}
	if (root.contains("score_temperature") && !root["score_temperature"].is_null())
	{
		// Checked here and not in validate_request: 0 is the unset value there.
		if (!root["score_temperature"].is_number() ||
		    !(root["score_temperature"].get<double>() > 0) ||
		    root["score_temperature"].get<double>() > SCORE_TEMPERATURE_MAX)
		{
			return strf("%s: \"score_temperature\" must be a number above 0 and at most %g, or "
			            "null: the sampling temperature of the score phase (default %g)", path,
			            SCORE_TEMPERATURE_MAX, sampling_abc().temperature);
		}
		req.score_temperature = root["score_temperature"].get<double>();
	}
	if (root.contains("guidance") && !root["guidance"].is_null())
	{
		const std::string err = parse_guidance(root["guidance"], req.guidance);
		if (!err.empty())
		{
			return strf("%s: \"guidance\": %s", path, err.c_str());
		}
		req.has_guidance = true;
	}
	if (root.contains("sections") && !root["sections"].is_null())
	{
		const std::string err = parse_sections(root["sections"], req.sections);
		if (!err.empty())
		{
			return strf("%s: \"sections\": %s", path, err.c_str());
		}
		req.has_sections = true;
	}
	if (root.contains("handover") && !root["handover"].is_null())
	{
		const std::string err = parse_handover(root["handover"], req.handover);
		if (!err.empty())
		{
			return strf("%s: \"handover\": %s", path, err.c_str());
		}
		req.has_handover  = true;
		req.handover_json = root["handover"];
	}
	if (root.contains("base_take") && !root["base_take"].is_null())
	{
		if (!root["base_take"].is_string() || root["base_take"].get<std::string>().empty())
		{
			return strf("%s: \"base_take\" must be the artifacts directory of an earlier "
			            "render to use as the base take", path);
		}
		req.base_take = root["base_take"].get<std::string>();
	}
	if (root.contains("semantic_keep") && !root["semantic_keep"].is_null())
	{
		const std::string err = parse_semantic_keep(root["semantic_keep"], req);
		if (!err.empty())
		{
			return strf("%s: \"semantic_keep\": %s", path, err.c_str());
		}
		req.has_keep = true;
	}
	if (root.contains("writers") && !root["writers"].is_null())
	{
		const json &      writers = root["writers"];
		const std::string err     = writers.is_object() ? parse_cast(writers, req.cast) : parse_writers(writers, req.writers);
		if (!err.empty())
		{
			return strf("%s: \"writers\": %s", path, err.c_str());
		}
		req.has_writers   = true;
		req.writers_score = req.cast.on ? writers.contains("score")
		                    : std::any_of(writers.begin(), writers.end(), [](const json & e) { return e.contains("score"); });
	}
	// %%ace-continue is a "score" in "writers": ACE writes all that is left. (A template's errors are validate_request's.)
	std::vector<TplSeg> segs;
	if (req.has_tpl && parse_template(req.abc_template, segs).empty() && !segs.empty() && segs.back().ace)
	{
		if (req.writers_score)
		{
			return strf("%s: \"writers\" has a \"score\" and the \"abc_template\" ends in %%%%ace-continue, which gives all of the rest to ACE: "
			            "end it in %%%%yue2-continue, and \"writers\" says who goes on", path);
		}
		if (req.writers.empty())
		{
			req.cast.on = true;
			CastKey rest;
			rest.name = "*";
			rest.ace  = true;
			req.cast.score.push_back(rest);
		} else {
			if (!req.writers[0].section.empty())
			{
				req.writers.insert(req.writers.begin(), WriterEntry());
			}
			for (WriterEntry & e : req.writers)
			{
				e.ace = true;
			}
		}
		req.has_writers = req.writers_score = true;
	}
	if (root.contains("ace") && !root["ace"].is_null())
	{
		AceJob            job;
		const std::string err = parse_ace(root["ace"], job);
		if (!err.empty())
		{
			return strf("%s: \"ace\": %s", path, err.c_str());
		}
		req.ace = root["ace"];
	}
	return "";
}

// Returns "" or the reason the file is not a usable request. A batch validates
// every job before the model loads (SPEC_BATCH §3.1), so this reports rather
// than exits; the single-request paths turn a non-empty return into die().
static std::string parse_request(const std::string & path, const std::string & base_dir,
	Request & req)
{
	std::string text;
	const std::string err = read_file(path, text);
	if (!err.empty())
	{
		return err;
	}
	json root;
	try
	{
		// Strict: rejects trailing garbage, bad escapes and lone surrogates.
		root = json::parse(text);
	}
	catch (const std::exception & e)
	{
		return strf("%s: %s", path.c_str(), e.what());
	}
	const std::string files = resolve_request_files(root, base_dir);
	if (!files.empty())
	{
		return strf("%s: %s", path.c_str(), files.c_str());
	}
	return parse_request_json(root, path, req);
}

// protocol.SongRequest.__post_init__, so anything we accept can still be read
// back by SymbolicPlan.load() -> SongRequest(**request.json).
static std::string validate_request(const Request & r)
{
	if (r.cot != "off" && r.cot != "melody" && r.cot != "full")
	{
		return strf("cot must be off, melody or full (got \"%s\")", r.cot.c_str());
	}
	if (r.seed >= (uint64_t) 1 << 63)
	{
		return "seed must be an integer in [0, 2**63)";
	}

	// id: [A-Za-z0-9][A-Za-z0-9_.-]{0,179}
	bool id_ok = !r.id.empty() && r.id.size() <= 180 && isalnum((unsigned char) r.id[0]);
	for (size_t i = 1; id_ok && i < r.id.size(); i++)
	{
		const unsigned char c = (unsigned char) r.id[i];
		id_ok = isalnum(c) || c == '_' || c == '.' || c == '-';
	}
	if (!id_ok)
	{
		return strf("id must be a filename-safe identifier matching "
		            "[A-Za-z0-9][A-Za-z0-9_.-]{0,179} (got \"%s\")", r.id.c_str());
	}

	if (r.has_abc)
	{
		if (r.cot == "off")
		{
			return "external ABC requires cot=melody or cot=full, not off";
		}
		if (r.abc.find_first_not_of(" \t\n\r\f\v") == std::string::npos)
		{
			return "external ABC requires nonempty text";
		}
	}
	if (r.has_tpl)
	{
		if (r.has_abc)
		{
			return "\"abc\" and \"abc_template\" are mutually exclusive: the first sings a "
			       "score as given, the second lets the model write some of its lines";
		}
		if (r.cot == "off")
		{
			return "\"abc_template\" needs cot=melody or cot=full — cot=off has no abc phase "
			       "to write the holes in";
		}
		if (r.abc_template.find_first_not_of(" \t\n\r\f\v") == std::string::npos)
		{
			return "\"abc_template\" requires nonempty text";
		}
		std::vector<TplSeg> segs;
		const std::string   err = parse_template(r.abc_template, segs);
		if (!err.empty())
		{
			return strf("\"abc_template\": %s", err.c_str());
		}
	}
	if (r.has_cfg && (!std::isfinite(r.cfg_scale) || r.cfg_scale < 0 || r.cfg_scale > 20))
	{
		return strf("cfg_scale must be finite and in [0, 20] (got %g)", r.cfg_scale);
	}

	// SPEC_NEGATIVE §8.2. The score phase guided against the §7 negative: it
	// needs a score to write, and the one mechanism per request. Checked before
	// the negative's own rules, so a request that combines them hears about
	// cfg_score first.
	if (!std::isfinite(r.cfg_score) || r.cfg_score <= 0 || r.cfg_score > GUIDANCE_MAX_WEIGHT)
	{
		return strf("cfg_score must be finite and in (0, 20] (got %g)", r.cfg_score);
	}
	if (score_guided(r))
	{
		if (r.has_keep)
		{
			return "\"cfg_score\" with \"semantic_keep\": the kept codes were sung to a score "
			       "the request gives, so there is no score phase to guide";
		}
		if (r.has_abc)
		{
			return "\"cfg_score\" with \"abc\": the score is given, so there is no score phase "
			       "to guide";
		}
		if (r.has_tpl)
		{
			return "\"cfg_score\" with \"abc_template\" is not supported: the template's lines "
			       "are not ours to change, and its holes re-prefill the slot";
		}
		if (r.cot == "off")
		{
			return "\"cfg_score\" guides the score phase, and cot=off has none — use "
			       "cot=melody or cot=full";
		}
		if (r.has_guidance || r.has_sections || r.has_handover)
		{
			return strf("\"cfg_score\" with %s is not supported: it guides the score against "
			            "the negative of a plain \"cfg_scale\", one mechanism per request",
			            r.has_guidance ? "\"guidance\""
			            : r.has_sections ? "\"sections\"" : "\"handover\"");
		}
		if (!r.negative_lyrics)
		{
			return "\"cfg_score\" needs \"negative_lyrics\": true — a negative without the "
			       "song's lyrics would push the score away from the words it places, not "
			       "from a style";
		}
	}

	// SPEC_ACE §2.
	if (r.has_writers)
	{
		std::vector<TplSeg> segs;      // parsed without an error above
		const bool          ends = r.has_tpl && (!parse_template(r.abc_template, segs).empty() || segs.empty() || segs.back().kind != TPL_CONTINUE);
		const std::pair<bool, const char *> refused[] = {
			{ r.has_abc && r.writers_score, "\"abc\" and a \"score\": the score is given, so nobody writes one. \"semantic\" is" },
			{ ends && r.writers_score, "a \"score\" and an \"abc_template\" that does not end in %%yue2-continue: nothing is left to write. \"semantic\" is" },
			{ score_guided(r), "\"cfg_score\": the score's guidance would have to follow every turn" },
			{ r.has_handover,  "\"handover\": every take of one sings the base take's score" },
			{ r.cot != "full", "\"cot\" other than full: ACE writes a melody and its accompaniment" },
			{ r.has_keep && r.has_sections, "\"semantic_keep\" and \"sections\" together" },
		};
		for (const std::pair<bool, const char *> & no : refused)
		{
			if (no.first)
			{
				return strf("\"writers\" is not supported with %s", no.second);
			}
		}
		if (codes_want_ace(r) && (r.has_guidance || cfg_scalar(r) != 1.0))
		{
			return strf("\"semantic\": \"ace\" in \"writers\" is not supported with %s",
			            r.has_guidance ? "\"guidance\"" : "a \"cfg_scale\" other than 1");
		}
		for (size_t i = 0; i < r.writers.size(); i++)
		{
			for (size_t k = 0; k < i; k++)
			{
				if (r.writers[i].section != "*" && r.writers[k].section == r.writers[i].section &&
				    r.writers[k].nth >= r.writers[i].nth)
				{
					return strf("\"writers\" entry %zu: %% %s %d cannot come after entry %zu's %% %s %d: "
					            "entries are in the order of the song", i + 1, r.writers[i].section.c_str(),
					            r.writers[i].nth, k + 1, r.writers[k].section.c_str(), r.writers[k].nth);
				}
			}
		}
	}

	// SPEC_NEGATIVE §10.2: the tempo is forced into a header the model writes,
	// so there has to be one.
	if (r.has_tempo)
	{
		if (!std::isfinite(r.score_tempo) || r.score_tempo < SCORE_TEMPO_MIN ||
		    r.score_tempo > SCORE_TEMPO_MAX)
		{
			return strf("score_tempo must be in [%g, %g] quarter notes per minute (got %g)",
			            SCORE_TEMPO_MIN, SCORE_TEMPO_MAX, r.score_tempo);
		}
		if (r.has_keep)
		{
			return "\"score_tempo\" with \"semantic_keep\": the kept codes were sung to a score "
			       "the request gives, so there is no header to force";
		}
		if (r.has_abc)
		{
			return "\"score_tempo\" with \"abc\": the score is given — write its Q: line instead";
		}
		if (r.has_tpl)
		{
			return "\"score_tempo\" with \"abc_template\": the template gives the header — "
			       "write its Q: line instead";
		}
		if (r.has_handover)
		{
			return "\"score_tempo\" with \"handover\": a handover reuses its base take's score, "
			       "so there is no header to force";
		}
		if (r.cot == "off")
		{
			return "\"score_tempo\" forces the score's Q: line, and cot=off writes no score — "
			       "use cot=melody or cot=full";
		}
	}

	// SPEC_NEGATIVE §11: likewise for the key.
	if (!r.score_key.empty())
	{
		if (r.has_keep)
		{
			return "\"score_key\" with \"semantic_keep\": the kept codes were sung to a score "
			       "the request gives, so there is no header to force";
		}
		if (r.has_abc)
		{
			return "\"score_key\" with \"abc\": the score is given — transpose it instead "
			       "(scripts/abc_transpose.lua)";
		}
		if (r.has_tpl)
		{
			return "\"score_key\" with \"abc_template\": the template gives the header — "
			       "write its K: line instead";
		}
		if (r.has_handover)
		{
			return "\"score_key\" with \"handover\": a handover reuses its base take's score, "
			       "so there is no header to force";
		}
		if (r.cot == "off")
		{
			return "\"score_key\" forces the score's K: line, and cot=off writes no score — "
			       "use cot=melody or cot=full";
		}
	}

	// SPEC_NEGATIVE §12: it needs a score phase, and a template has one (its
	// holes and what follows %%yue2-continue are sampled).
	if (r.score_temperature != 0)
	{
		if (r.has_abc)
		{
			return "\"score_temperature\" with \"abc\": the score is given, so none of it is "
			       "sampled";
		}
		if (r.has_handover)
		{
			return "\"score_temperature\" with \"handover\": a handover reuses its base take's "
			       "score, so none of it is sampled";
		}
		if (r.cot == "off")
		{
			return "\"score_temperature\" is the score phase's, and cot=off writes no score — "
			       "use cot=melody or cot=full";
		}
	}

	// SPEC_NEGATIVE §2. The negative style replaces the blank branch of a plain
	// cfg_scale, so it needs that branch to exist and to carry a weight — in the
	// semantic phase, or in the score phase (§8.2).
	if (r.has_negative)
	{
		if (r.negative_style.find_first_not_of(" \t\n\r\f\v") == std::string::npos)
		{
			return "\"negative_style\" must be non-empty text: the tags the song is pushed "
			       "away from";
		}
		if (r.has_guidance || r.has_sections || r.has_handover)
		{
			return strf("\"negative_style\" with %s is not supported: it replaces the blank "
			            "branch of a plain \"cfg_scale\", one mechanism per request",
			            r.has_guidance ? "\"guidance\""
			            : r.has_sections ? "\"sections\"" : "\"handover\"");
		}
		if (cfg_scalar(r) == 1.0 && !score_guided(r))
		{
			return "\"negative_style\" does nothing at cfg_scale 1 and cfg_score 1: its branch is "
			       "weighted cfg_scale - 1 = 0 and cfg_score - 1 = 0; set \"cfg_scale\", e.g. 3";
		}
	}
	// SPEC_NEGATIVE §7.2: the same two rules for the lyrics. false is stage 11
	// exactly, so only true is checked.
	if (r.negative_lyrics)
	{
		if (r.has_guidance || r.has_sections || r.has_handover)
		{
			return strf("\"negative_lyrics\" with %s is not supported: it changes the blank "
			            "branch of a plain \"cfg_scale\", one mechanism per request",
			            r.has_guidance ? "\"guidance\""
			            : r.has_sections ? "\"sections\"" : "\"handover\"");
		}
		if (cfg_scalar(r) == 1.0 && !score_guided(r))
		{
			return "\"negative_lyrics\" does nothing at cfg_scale 1 and cfg_score 1: its branch is "
			       "weighted cfg_scale - 1 = 0 and cfg_score - 1 = 0; set \"cfg_scale\", e.g. 3";
		}
	}

	// SPEC_GUIDANCE §2.3 and §2.4.
	if (r.has_guidance)
	{
		if (r.has_cfg && r.cfg_scale != 1.0)
		{
			return "\"guidance\" and \"cfg_scale\" are two ways to ask for the same "
			       "machinery: give the blend curves in \"guidance\", or a single scalar in "
			       "\"cfg_scale\", not both";
		}
		// The tags in force before the entry being checked.
		std::string style      = r.style;
		int         prev_frame = -1;
		for (size_t i = 0; i < r.guidance.size(); i++)
		{
			const GuidanceEntry & g = r.guidance[i];
			if (g.frame <= prev_frame)
			{
				return strf("\"guidance\" entry %zu: entries must be strictly increasing "
				            "in \"frame\" (got %d after %d)", i + 1, g.frame, prev_frame);
			}
			prev_frame = g.frame;
			if (g.has_style && g.frame == 0)
			{
				// The cut relabels the sequence the song has been decoding and
				// prefills its replacement; at frame 0 there is nothing to
				// relabel, and "these tags from the first frame on" is what the
				// request's own "style" already says. It is also what keeps
				// prefix.npy — the frame-0 positive prefix, and what the NAR
				// reads — the prefix the song actually started from. With this,
				// §2.3's "previous is not allowed at frame 0" needs no rule of
				// its own: it needs a style, and a style cannot be there.
				return strf("\"guidance\" entry %zu: a \"style\" at frame 0 is the request's "
				            "own \"style\"; put it there instead", i + 1);
			}
			if (g.has[BRANCH_PREVIOUS])
			{
				if (!g.has_style)
				{
					return strf("\"guidance\" entry %zu: \"against\".\"previous\" needs a "
					            "\"style\" — without one there is nothing to push against",
					            i + 1);
				}
				if (g.style == style)
				{
					return strf("\"guidance\" entry %zu: \"style\" is the one already in "
					            "force, so \"against\".\"previous\" would push against "
					            "itself", i + 1);
				}
			}
			if (g.has_style)
			{
				style = g.style;
			}
		}
	}
	// SPEC_SECTIONS §2. One mechanism per request: "sections" *is* guidance, so
	// it cannot be given beside the block or the scalar it compiles into.
	if (r.has_sections)
	{
		if (r.has_guidance)
		{
			return "\"sections\" and \"guidance\" are two ways to ask for the same "
			       "machinery: \"sections\" compiles into guidance entries, so give the "
			       "sections or the frames, not both";
		}
		if (r.has_cfg && r.cfg_scale != 1.0)
		{
			return "\"sections\" and \"cfg_scale\" are two ways to ask for the same "
			       "machinery: put the push under an entry's \"against\", not in "
			       "\"cfg_scale\"";
		}
		if (r.has_tpl)
		{
			return "\"sections\" with \"abc_template\" is not supported yet: a template "
			       "re-prefills the slot per hole, and a cut re-prefills it per section";
		}
		if (r.cot == "off")
		{
			return "\"sections\" names labels in a score, and cot=off has none — use "
			       "cot=melody or cot=full";
		}
		// The tags in force before the entry being checked, as SPEC_GUIDANCE's
		// own chain does it.
		std::string style = r.style;
		for (size_t i = 0; i < r.sections.size(); i++)
		{
			const SectionEntry & s = r.sections[i];
			for (size_t k = 0; k < i; k++)
			{
				// Two entries on the same label are the only ordering the request
				// can be held to before the score exists: across labels the order
				// is the score's, and an entry the score puts too early is simply
				// never found (§2).
				if (r.sections[k].section == s.section && r.sections[k].nth >= s.nth)
				{
					return strf("\"sections\" entry %zu: %% %s %d cannot come after "
					            "entry %zu's %% %s %d — entries are in the order the song "
					            "plays them", i + 1, s.section.c_str(), s.nth, k + 1,
					            r.sections[k].section.c_str(), r.sections[k].nth);
				}
			}
			if (s.has[BRANCH_PREVIOUS] && s.style == style)
			{
				return strf("\"sections\" entry %zu: \"style\" is the one already in force, "
				            "so \"against\".\"previous\" would push against itself", i + 1);
			}
			style = s.style;
		}
	}
	// SPEC_HANDOVER §2. One mechanism per request, as for "sections": a handover
	// drives the tags by rendering whole takes and forcing their codes, so it
	// has no use for a branch, a curve or a keep of its own — every one of them
	// would be a second answer to the same question.
	if (r.has_handover)
	{
		if (r.has_guidance || r.has_sections)
		{
			return strf("\"handover\" and %s are two ways to change the tags mid-song: a "
			            "handover swaps the whole history, not the prefix",
			            r.has_guidance ? "\"guidance\"" : "\"sections\"");
		}
		if (r.has_cfg && r.cfg_scale != 1.0)
		{
			return "\"handover\" with \"cfg_scale\": the legs are rendered as plain takes, "
			       "with no branch to push against";
		}
		if (r.has_keep)
		{
			return "\"handover\" with \"semantic_keep\": a handover forces the history of "
			       "every leg itself, so the keep would be overwritten";
		}
		if (r.has_tpl)
		{
			return "\"handover\" with \"abc_template\" is not supported yet: every take has "
			       "to sing one score, and a template writes some of its lines per render";
		}
		if (r.cot == "off")
		{
			return "\"handover\" needs the score every take sings, and cot=off has none — "
			       "use cot=melody or cot=full";
		}
		// What can be held to §2's "cuts must be strictly increasing" before the
		// score exists: the entries that name a frame, which are in order among
		// themselves whatever the labels between them resolve to. The rest is
		// checked once the base score has been walked (handover_cuts_check).
		int         prev = 0;
		size_t      at   = 0;
		std::string where;
		for (size_t i = 0; i < r.handover.size(); i++)
		{
			const HandoverEntry & h = r.handover[i];
			if (!h.has_frame)
			{
				continue;
			}
			if (prev > 0 && h.frame <= prev)
			{
				return strf("\"handover\" entry %zu: %s is not after entry %zu's "
				            "%s — entries are in the order the song plays them",
				            i + 1, handover_where(h, h.frame).c_str(), at, where.c_str());
			}
			prev  = h.frame;
			at    = i + 1;
			where = handover_where(h, h.frame);
			// The intrusion has to fit before the cut. Against the song that is
			// arithmetic on the frame alone; against the take it needs the
			// offset, which only a given one is (§5).
			const int x = handover_x(h.seconds);
			if (h.frame - x < 1)
			{
				return strf("\"handover\" entry %zu: a cut at %s has less than the "
				            "%d-frame intrusion before it", i + 1,
				            handover_where(h, h.frame).c_str(), x);
			}
			if (!h.auto_off && h.frame - x - h.offset < 1)
			{
				return strf("\"handover\" entry %zu: a cut at %s with a %d-frame "
				            "intrusion at offset %+d leaves nothing of the take before it",
				            i + 1, handover_where(h, h.frame).c_str(), x, h.offset);
			}
		}
	} else if (!r.base_take.empty()) {
		return "\"base_take\" is the take a \"handover\" hands over from; without one there "
		       "is nothing for it to do";
	}
	// SPEC_KEEP §2. Everything here is decided without opening the file; the
	// rules that need its contents are checked where it is read, still before
	// the model loads.
	if (r.has_keep)
	{
		if (!r.has_abc && !r.has_tpl)
		{
			return "\"semantic_keep\" needs the score its codes were sung to, in \"abc\", or its "
			       "opening in \"abc_template\" — a freshly written score would not match them";
		}
		for (size_t i = 0; i < r.guidance.size(); i++)
		{
			// frame == N is the normal case: the cut is the first sampled step.
			// A plain cfg_scale needs no rule of its own — its blank branch is
			// simply born at step N.
			if (r.guidance[i].frame < r.keep_frames)
			{
				return strf("\"guidance\" entry %zu: guidance frame %d is inside the kept "
				            "%d frames", i + 1, r.guidance[i].frame, r.keep_frames);
			}
		}
	}
	if (r.has_tpl && (r.has_guidance || cfg_scalar(r) != 1.0))
	{
		return strf("%s with \"abc_template\" is not supported yet: the template's abc phase "
		            "re-prefills the slot, and the branches would have to follow it",
		            r.has_guidance ? "\"guidance\"" : "classifier-free guidance");
	}
	return "";
}

// The request as one job's decode loop needs it: parsed, the command-line
// overrides applied, validated. `guidance` comes back as the effective cfg
// scalar the artifacts record — 1.0 whenever the request drives the branches
// through its own "guidance" block, which guidance.json then carries
// (SPEC_GUIDANCE §3).
static std::string prepare_request(const std::string & path, const std::string & base_dir,
	const std::string & cot_override, bool has_seed, uint64_t seed, Request & req, double & guidance)
{
	std::string err = parse_request(path, base_dir, req);
	if (!err.empty())
	{
		return err;
	}
	if (!cot_override.empty())
	{
		req.cot = cot_override;
	}
	if (has_seed)
	{
		req.seed = seed;
	}
	err = validate_request(req);
	if (!err.empty())
	{
		return strf("%s: %s", path.c_str(), err.c_str());
	}
	guidance = req.has_guidance ? 1.0 : cfg_scalar(req);
	return "";
}

// Where a relative path inside a request resolves from: the directory of the
// file the request was read out of (SPEC_KEEP §2).
static std::string dir_of(const std::string & path)
{
	return std::filesystem::path(path).parent_path().string();
}

// A path a request names, resolved against the file the request was read out
// of — the rule "semantic_keep" follows and "handover" follows with it
// (SPEC_KEEP §2, SPEC_HANDOVER §2).
static std::string request_relative(const std::string & base, const std::string & rel)
{
	std::filesystem::path path = rel;
	if (path.is_relative() && !base.empty())
	{
		path = std::filesystem::path(base) / path;
	}
	return path.string();
}

// The kept codes of SPEC_KEEP §2, through the NAR's `--codec` reader: a 1-D
// int32 .npy, every value a codec index. `max_steps` is the semantic phase's
// own cap, which kept steps count against like any other (§3), so a request
// that keeps all of it would have nothing left to sample. Runs at validation
// time, before the model loads; `name` comes back as the basename, which is all
// the artifacts and the log line ever show of the path.
static std::string load_keep_codes(const Request & r, const std::string & base, int max_steps,
	std::vector<int32_t> & out, std::string & name)
{
	const std::filesystem::path path = request_relative(base, r.keep_file);
	name = path.filename().string();

	npy::ArrayI32     codec;
	const std::string err = npy::load_i32(path.string().c_str(), codec);
	if (!err.empty())
	{
		return strf("\"semantic_keep\": %s", err.c_str());
	}
	if (codec.shape.size() != 1)
	{
		return strf("\"semantic_keep\": %s must be a 1-D int32 array, as the NAR's --codec is",
		            path.string().c_str());
	}
	if ((size_t) r.keep_frames > codec.data.size())
	{
		return strf("\"semantic_keep\": \"frames\" %d exceeds the %zu codes in %s",
		            r.keep_frames, codec.data.size(), name.c_str());
	}
	if (r.keep_frames >= max_steps)
	{
		return strf("\"semantic_keep\": \"frames\" %d leaves nothing to sample under the "
		            "%d-step semantic cap", r.keep_frames, max_steps);
	}
	out.assign(codec.data.begin(), codec.data.begin() + r.keep_frames);
	for (size_t i = 0; i < out.size(); i++)
	{
		// A `semantic.npy` the AR stage wrote holds codes, never token ids and
		// never an end marker — generate() drops MUSIC_END — so this one check
		// is also the SPEC's "the end marker cannot be kept".
		if (out[i] < 0 || out[i] >= CODEC_SIZE)
		{
			return strf("\"semantic_keep\": %s[%zu] = %d is not a codec index in [0, %d)",
			            name.c_str(), i, (int) out[i], CODEC_SIZE);
		}
	}
	return "";
}

// llama_tokenize's size-then-fill idiom, with both return values checked.
static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text,
	const char * what)
{
	std::vector<llama_token> ids;
	const int n = -llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, false, false);
	if (n < 0)
	{
		die("tokenizing the %s failed", what);
	}
	ids.resize((size_t) n);
	if (llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
	                   ids.data(), (int32_t) ids.size(), false, false) < 0)
	{
		die("tokenizing the %s failed", what);
	}
	return ids;
}

static std::string detokenize(const llama_vocab * vocab, const std::vector<llama_token> & ids)
{
	std::vector<char> buf(ids.size() * 8 + 64);
	int               n = llama_detokenize(vocab, ids.data(), (int32_t) ids.size(),
	                                       buf.data(), (int32_t) buf.size(), false, false);
	if (n < 0)
	{
		buf.resize((size_t) (-n) + 1);
		n = llama_detokenize(vocab, ids.data(), (int32_t) ids.size(),
		                     buf.data(), (int32_t) buf.size(), false, false);
	}
	if (n < 0)
	{
		die("detokenizing the abc ids failed");
	}
	return std::string(buf.data(), (size_t) n);
}

// One token's text, exactly its share of detokenize() over the ids around it
// (no special tokens, no leading space stripped).
static std::string token_text(const llama_vocab * vocab, llama_token token)
{
	char      buf[256];
	const int n = llama_token_to_piece(vocab, token, buf, (int32_t) sizeof(buf), 0, false);
	if (n < 0)
	{
		die("token %d has no text", (int) token);
	}
	return std::string(buf, (size_t) n);
}

// protocol.token_prefixes without abc ids: [EOD] + tokenize(text) + [ABC_START].
// The abc phase's whole prefix, and the head of every semantic one — including
// the head of a guidance entry that changes the tags (SPEC_GUIDANCE §4.4).
static std::vector<llama_token> prefix_head(const llama_vocab * vocab, const std::string & text)
{
	std::vector<llama_token>       out(1, (llama_token) EOD);
	const std::vector<llama_token> ids = tokenize(vocab, text, "request text");
	out.insert(out.end(), ids.begin(), ids.end());
	out.push_back(ABC_START);
	return out;
}

// protocol.token_prefixes with abc ids: the semantic phase's prefix. A cot=off
// job has no abc ids, which is that branch of the reference verbatim
// (base + [ABC_START, ABC_END, MUSIC_START]).
static std::vector<llama_token> semantic_prefix(const std::vector<llama_token> & head,
	const std::vector<llama_token> & abc_ids)
{
	std::vector<llama_token> out = head;
	out.insert(out.end(), abc_ids.begin(), abc_ids.end());
	out.push_back(ABC_END);
	out.push_back(MUSIC_START);
	return out;
}

// protocol.negative_prefix: the instruction with no tags and no lyrics, then the
// positive branch's exact score. The instruction is tokenized on its own, so its
// last token is not the one the positive prefix holds — where ".\n" merges — and
// the positive prefix may not be sliced to get this (SPEC_GUIDANCE §2.2).
static std::vector<llama_token> blank_prefix(const llama_vocab * vocab, const Request & r,
	const std::vector<llama_token> & abc_ids)
{
	std::vector<llama_token>       out(1, (llama_token) EOD);
	const std::vector<llama_token> ids = tokenize(vocab, instruction(r.cot), "negative instruction");
	out.insert(out.end(), ids.begin(), ids.end());
	if (r.cot == "off")
	{
		out.push_back(MUSIC_START);
		return out;
	}
	out.push_back(ABC_START);
	return semantic_prefix(out, abc_ids);
}

// SPEC_NEGATIVE §3: the request the negative branch is the prefix of — the
// positive one with the tags swapped for "negative_style" and no lyrics, so that
// the lyric push of cfg_scale is kept and the negative style comes on top of it.
// With "negative_lyrics" (§7) the lyrics stay, so the branch differs from the
// song in its tags alone; without a "negative_style" those tags are "".
static Request negative_request(const Request & r)
{
	Request out = r;
	out.style   = r.negative_style;
	if (!r.negative_lyrics)
	{
		out.lyrics.clear();
	}
	return out;
}

// What the negative branch is, for the log lines (SPEC_NEGATIVE §4, §7.3).
static std::string negative_label(const Request & r)
{
	if (!r.has_negative)
	{
		return "an empty style with the song's lyrics";
	}
	return strf("negative style \"%s\"%s", r.negative_style.c_str(),
	            r.negative_lyrics ? " with the song's lyrics" : "");
}

// The prefix that replaces blank_prefix when the request carries a
// "negative_style" or "negative_lyrics": the positive prefix's own recipe on
// negative_request, then the positive branch's exact score. cot=off ends the
// text in [MUSIC_START] with no score, which is what blank_prefix does for that
// mode.
static std::vector<llama_token> negative_prefix(const llama_vocab * vocab, const Request & r,
	const std::vector<llama_token> & abc_ids)
{
	std::vector<llama_token> out = prefix_head(vocab, negative_request(r).text());
	if (r.cot == "off")
	{
		out.back() = MUSIC_START;   // prefix_head's closing [ABC_START]
		return out;
	}
	return semantic_prefix(out, abc_ids);
}


// The weight type config.json records for a draft head (SPEC_DRAFT §5).
static std::string ftype_name(llama_ftype t)
{
	switch (t)
	{
		case LLAMA_FTYPE_ALL_F32:        return "F32";
		case LLAMA_FTYPE_MOSTLY_F16:     return "F16";
		case LLAMA_FTYPE_MOSTLY_BF16:    return "BF16";
		case LLAMA_FTYPE_MOSTLY_Q8_0:    return "Q8_0";
		case LLAMA_FTYPE_MOSTLY_Q4_K_M:  return "Q4_K_M";
		default:                         return strf("ftype %d", (int) t);
	}
}

// `vocab_only` loads the tokenizer and no weights, on no device (--prefix-only).
// `log` gets the two lines on what was loaded.
static llama_model * load_model(const std::string & path, const std::string & device, int gpu,
	std::string & backend_name, ggml_backend_dev_t * devices, bool vocab_only = false, FILE * log = stdout)
{
	llama_model_params mparams = llama_model_default_params();
	backend_name = "CPU";
	if (vocab_only)
	{
		mparams.vocab_only   = true;
		mparams.devices      = devices;
		mparams.n_gpu_layers = 0;
		backend_name         = "none (tokenizer only)";
	} else if (device == "cpu") {
		// An empty device list keeps llama on the CPU backend and skips Vulkan
		// instance creation entirely.
		mparams.devices      = devices;
		mparams.n_gpu_layers = 0;
	} else if (device == "vulkan") {
		devices[0]           = vulkan_device(gpu);
		mparams.devices      = devices;
		mparams.n_gpu_layers = 999;
		backend_name         = std::string("Vulkan") + std::to_string(gpu) + " (" +
		                       ggml_backend_dev_description(devices[0]) + ")";
	} else {
		die("--device must be cpu or vulkan");
	}

	const double  t_load = now_seconds();
	llama_model * model  = llama_model_load_from_file(path.c_str(), mparams);
	if (model == nullptr)
	{
		die("cannot load %s", path.c_str());
	}
	fprintf(log, "backend: %s\n", backend_name.c_str());
	fprintf(log, "model:   %s (%.2f s)\n", path.c_str(), now_seconds() - t_load);
	return model;
}

// ----------------------------------------------------------- batch decode ---

enum Phase { PHASE_ABC, PHASE_SEM, PHASE_DONE };

// How often the decode loop prints its one progress line.
static const double PROGRESS_SECONDS = 10.0;

// Everything about one song that outlives the slot it is decoded in.
struct JobState
{
	Request                  req;
	std::vector<llama_token> prefix_abc;
	std::vector<llama_token> abc_ids;
	std::vector<llama_token> prefix_sem;
	std::string              abc_text;
	bool                     have_abc_text = false;
	// SPEC_NEGATIVE §9.3: the header has the M:, L: and K: fields the score is
	// timed by. §10.2: what the model had begun to write on the Q: line
	// score_tempo cut, null when there was no Q: line to cut.
	bool                     header_ok = true;
	json                     tempo_sampled;
	bool                     do_abc        = false;
	double                   guidance      = 1.0;

	// SPEC_TEMPLATE.md, all unused unless the request carries an "abc_template".
	bool                     is_template   = false;
	std::vector<TplSeg>      segs;
	std::vector<int>         budget;       // per segment, the hole's sampled-token ceiling
	// Suffix sums over the segments, indexed 0..segs.size(): what is still to be
	// fed, what of that still reaches the score, and how many holes are left.
	// They are what tells a hole how much context it may take (§3).
	std::vector<int>         tail_fed;
	std::vector<int>         tail_given;
	std::vector<int>         tail_holes;
	std::string              tpl_text;     // the emitted score, grown segment by segment
	size_t                   emitted      = 0;   // tokens of it, counted piece by piece
	TemplateStats            tpl;

	// SPEC_GUIDANCE.md, empty unless the request asked for branches. `guide` is
	// the normalised plan (a plain `cfg_scale` is one entry at frame 0), `heads`
	// the prefix head of every entry that changes the tags — tokenized once, at
	// sizing time, so the cut itself is a splice.
	std::vector<GuidanceEntry>            guide;
	std::vector<std::vector<llama_token>> heads;
	// SPEC_NEGATIVE §4: the prefix that replaced the blank one, for
	// negative_prefix.npy. Empty unless the request carried a "negative_style"
	// or "negative_lyrics".
	std::vector<llama_token>              negative_prefix;
	int                                   max_branches = 1;   // live sequences at once
	int                                   guided_steps = 0;
	double                                branch_seconds = 0; // prefilling them

	// --guidance-trace: TRACE_COLUMNS floats per semantic step that had a live
	// branch, written as guidance_trace.npy. Empty unless the flag is on.
	std::vector<float>                    trace;
	std::vector<float>                    trace_abc;   // the same, per abc step of a cfg_score job
	double                                trace_seconds = 0;
	double                                trace_abc_seconds = 0;

	// --draft-trace: DRAFT_TRACE_COLUMNS floats per semantic token a speculative
	// round emitted, written as draft_trace.npy (SPEC_DRAFT §5).
	std::vector<float>                    draft_trace;

	// SPEC_KEEP.md, empty unless the request carried a "semantic_keep": the N
	// leading codes of an earlier render, read at validation time, forced as
	// history instead of being sampled.
	std::vector<int32_t>     keep_codes;
	std::string              keep_name;     // its basename, all the log line shows
	double                   keep_seconds = 0;

	// The lyrics as the cursors count them (lyric_cursor.hpp).
	LyricWords               words;

	// SPEC_SECTIONS.md, empty unless the request carried a "sections": the
	// entries as they resolve against the score, which `guide` above is compiled
	// from once they have (sections_compile). `plain_swap` says no entry opens a
	// branch, so the song owns one KV stream and may decode beside others (§4).
	std::vector<SectionEntry> sections;
	bool                      plain_swap  = false;
	double                    sec_seconds = 0;   // re-prefilling the score phase at a cut

	// SPEC_ACE §3, empty unless the request carried "writers".
	WriterTurns              writers;
	std::string              ace_plan;       // the plan ACE read, "" = it had no turn
	json                     ace_stats;
	int                      ace_bars    = 0;     // of Vocal, up to the end of ACE's last turn
	int                      ace_tokens  = 0;     // of the score, those of ACE's lines
	double                   ace_seconds = 0;     // and what its turns took, loading included
	bool                     ace_over    = false; // it cannot go on: no room, or lines of its were cut
	// SPEC_ACE §4, empty unless ACE is asked for codes.
	std::vector<CodeTurn>    codes;
	size_t                   code_turn   = 0;     // of them, the one in progress
	int                      ace_frames  = 0;
	double                   ace_play_seconds = 0;   // of ACE's turns at the codes, loading included

	// SPEC_HANDOVER §5: a leg's codes are handed back in memory and spliced into
	// the song, so it writes no artifacts directory of its own.
	bool                     no_files = false;

	Runaway                  runaway;        // set when --stop-runaway cut the score
	GenStats                 st_abc;
	GenStats                 st_sem;
	bool                     ok    = true;   // false once the job is rejected
	std::string              tag;            // "[k/N name] ", empty for a single job
};

// One shadow sequence of a guided song: the same generated history under a
// different prefix. SPEC_GUIDANCE §4.1.
struct Branch
{
	int                      slot    = -1;   // llama seq_id, >= 1
	int                      kind    = BRANCH_BLANK;
	llama_pos                pos     = 0;    // tokens this slot holds
	int                      i_batch = -1;   // row in the batch last submitted
	bool                     live    = false;
	double                   weight  = 0;    // w_i at the step being sampled
	std::vector<llama_token> prefix;         // what it is (re-)prefilled from
	std::vector<float>       row;            // its logits over the phase's RowSpan, packed
	// A cfg_score branch only: every token fed to it in the score phase, the
	// prefix included — checked against negative_prefix at the transition
	// (SPEC_NEGATIVE §8.2).
	std::vector<llama_token> fed;
};

// One KV stream of the shared context, and the phase it is in. SPEC_BATCH §4.3.
struct Seq
{
	int                      slot     = 0;   // == the llama seq_id
	int                      home     = 0;   // the slot it starts every job in
	int                      job      = -1;  // -1 = idle
	Phase                    phase    = PHASE_DONE;
	std::vector<llama_token> history;        // the current phase's output and penalty window
	int                      step     = 0;
	std::mt19937_64          rng;
	SampleScratch            scratch;      // the sampler's buffers, reused every step
	llama_pos                pos      = 0;   // tokens this slot holds in the cache
	llama_token              next     = 0;   // fed by the next lockstep batch
	llama_token              sampled  = 0;   // sampled from this step's logits, not applied yet
	int                      i_batch  = -1;  // index in the batch last submitted
	llama_token              last_fed = 0;   // last token a feed put into the cache
	double                   t_phase0 = 0;

	// The template walk (SPEC_TEMPLATE §3), untouched by a job without one.
	size_t                   seg       = 0;  // the segment being fed or sampled
	bool                     in_hole   = false;
	bool                     tpl_cont  = false;   // past %%yue2-continue: sampling freely to ABC_END
	bool                     tpl_full  = false;   // the job's sampled-token cap is spent
	int                      attempt   = 0;  // 1..TEMPLATE_ATTEMPTS within the hole
	llama_pos                hole_pos  = 0;  // where the hole's tokens start
	size_t                   hole_hist = 0;  // history size there
	int                      hole_step = 0;
	llama_token              hole_prev = 0;  // the token before it, re-decoded on a rollback
	std::vector<llama_token> hole_ids;       // sampled and decoded inside the hole
	std::string              carry;          // the closing token's text, fed with the next segment

	// %%yue2-chords: where the slot stood before the out-of-order feed, so the
	// whole of it can be undone and the three lines fed in template order (§3).
	llama_pos                chk_pos   = 0;
	size_t                   chk_hist  = 0;
	int                      chk_step  = 0;

	// Guidance (SPEC_GUIDANCE §4.1), all unused unless the job carries a plan.
	// The primary's slot moves when an entry changes the positive prefix, so
	// `slot` above is not `home` for the whole song.
	bool                     guided    = false;
	bool                     traced    = false; // --guidance-trace, and this song is guided
	size_t                   g_next    = 0;   // the next entry of the plan to take effect
	int                      g_entry   = -1;  // the entry in force, -1 before the first
	Branch                   branch[BRANCH_KINDS];
	std::vector<float>       blend;           // n_vocab floats: the blended row

	// The sections walk (SPEC_SECTIONS §3), unused unless the job writes its own
	// score and carries a "sections". `line_ids` are the tokens of the line being
	// written; `line_pre` is the text a token left behind when it closed one.
	ScoreClock               clock;
	std::vector<llama_token> line_ids;
	std::string              line_pre;
	size_t                   sec_next  = 0;   // the next entry to look for
	int                      sec_cuts  = 0;   // cuts this score phase made

	// The score's header as it is written, watched only by a job that has a
	// use for it: cfg_score, score_tempo and score_key (SPEC_NEGATIVE §9.2, §10.2, §11).
	HeaderWatch              header;
};

// The resolved sections become the guidance plan: a frame each from the bar the
// score phase recorded, and only the entries whose label turned up. `heads` is
// compacted with them, so a cut still finds its prefix head where the plan says
// (SPEC_SECTIONS §4).
static void sections_compile(JobState & js)
{
	sections_frames(js.sections);

	std::vector<GuidanceEntry>            guide;
	std::vector<std::vector<llama_token>> heads;
	for (size_t i = 0; i < js.sections.size(); i++)
	{
		if (!js.sections[i].found)
		{
			continue;
		}
		guide.push_back(js.guide[i]);
		guide.back().frame = js.sections[i].frame;
		heads.push_back(js.heads[i]);
	}
	js.guide = guide;
	js.heads = heads;
}

// cursor_trace.npy, a CursorColumn row per semantic frame, and cursor_map.json,
// which says what its indices count. Returns an error, empty when written.
static std::string cursor_write(const std::string & dir, const std::vector<float> & rows,
	const LyricWords & w, const LyricCursor & c)
{
	const std::vector<int64_t> shape = { (int64_t) (rows.size() / CURSOR_COLUMNS), CURSOR_COLUMNS };
	const std::string          err   = npy::save((dir + "/cursor_trace.npy").c_str(), shape, rows.data());
	if (!err.empty())
	{
		return err;
	}
	json words = json::array();
	for (size_t i = 0; i < w.words.size(); i++)
	{
		words.push_back(json::array({ w.words[i], w.word_line[i] }));
	}
	const ScoreNotes & n     = c.notes();
	json               notes = json::array();
	for (size_t i = 0; i < n.begin.size(); i++)
	{
		notes.push_back(json::array({ c.score().substr((size_t) n.begin[i], (size_t) (n.end[i] - n.begin[i])),
		                              n.voice[i], n.begin[i] }));
	}
	json m = json::object();
	m["frame_rate"] = 25;
	m["columns"]    = json::array({ "word", "line", "lyric_mass", "lyric_peak", "lyric_token",
	                                "note", "score_mass", "score_peak", "score_token" });
	m["lines"]      = w.lines;
	m["words"]      = words;
	m["notes"]      = notes;
	m["score_token_byte"] = c.score_token_byte();
	return write_file(dir + "/cursor_map.json", dump_py(m));
}

// score_map.json, or another `file`: the word of every sung note, and where in the score each section of the
// lyrics begins (score_map.hpp). Notes, words and lines are numbered as in cursor_map.json.
// Returns an error, empty when written or when there is nothing to map.
static std::string score_map_write(const std::string & file, const std::string & tag, const LyricWords & w, const ScoreMap & map,
	FILE * log = stdout)
{
	if (map.sung.note.empty())
	{
		return "";
	}
	const auto thousandths = [](float x)
	{
		return std::round((double) x * 1000) / 1000;
	};
	json notes  = json::array();
	json places = json::array();
	int  placed = 0;
	int  unsure = 0;
	for (size_t k = 0; k < map.sung.note.size(); k++)
	{
		notes.push_back(json::array({ map.sung.note[k], map.words.word[k], w.word_line[(size_t) map.words.word[k]], thousandths(map.words.confidence[k]) }));
	}
	for (const LyricSection & s : map.sections)
	{
		json e = json::object();
		e["tag"]  = s.tag;
		e["nth"]  = s.nth;
		e["line"] = s.line < 0 ? json(nullptr) : json(s.line);
		e["note"] = s.sung < 0 ? json(nullptr) : json(map.sung.note[(size_t) s.sung]);
		if (s.sung >= 0)
		{
			placed++;
			unsure += s.confidence < 0.5f;
			e["confidence"] = thousandths(s.confidence);
			e["score_line"] = s.score_line;
			e["bar"]        = s.bar;
			e["bars"]       = s.bars;
			e["label"]      = s.label;
		}
		places.push_back(e);
	}
	json m = json::object();
	m["columns"]  = json::array({ "note", "word", "line", "confidence" });
	m["notes"]    = notes;
	m["sections"] = places;
	fprintf(log, "%sscore map: words for %zu sung notes; %d of %zu lyric sections found in the score%s\n", tag.c_str(),
	       map.sung.note.size(), placed, map.sections.size(), unsure == 0 ? "" : strf(", %d of them doubtful", unsure).c_str());
	return write_file(file, dump_py(m));
}

// The shared decode loop: one llama_decode per step carrying one token for each
// active slot, then one state-machine step per slot. SPEC_BATCH §4.4.
struct Runner
{
	llama_context *            ctx     = nullptr;
	const llama_vocab *        vocab   = nullptr;
	llama_memory_t             mem     = nullptr;
	llama_batch                batch   = {};
	int                        n_vocab = 0;
	Sampling                   s_abc   = sampling_abc();
	Sampling                   s_sem   = sampling_semantic();
	uint32_t                   n_ctx_seq = 0;
	int                        parallel  = 1;
	int                        n_streams = 1;   // KV streams: parallel, or 3 when guided
	std::string                card;
	const std::vector<ArJob> * jobs    = nullptr;
	std::vector<JobState> *    states  = nullptr;
	std::vector<ArResult> *    results = nullptr;
	const std::function<void(size_t)> * on_job = nullptr;
	std::vector<Seq>           seqs;
	size_t                     queued  = 0;   // next unstarted job
	int                        active  = 0;

	// §4.7 item 3: an idle slot between two active ones splits the step into two
	// ubatches. Counted here so the drain phase can be reported, not fixed.
	int    steps_whole = 0;
	int    steps_holed = 0;
	double time_whole  = 0;
	double time_holed  = 0;
	int    decodes     = 0;

	// --verify-sampler: every step also runs the frozen stage-5 sampler on a
	// copy of the sequence's RNG and dies on the first disagreement.
	bool      verify   = false;
	long long verified = 0;

	bool      stop_runaway      = false;   // --stop-runaway
	bool      continue_on_error = false;

	// SPEC_ACE §3, §4: null but from ACE's first turn to its last. "writers" needs
	// parallel 1, so it is the one sequence's.
	AceWriter * ace = nullptr;
	std::string ace_model;
	std::vector<lora::Spec> ace_lora;
	json                    ace_lora_files;      // their record, hashed once per run
	std::string ace_device;
	int         ace_gpu = 0;

	// --guidance-trace: the two distributions a traced step compares, kept here
	// so that tracing a step allocates nothing after the first one.
	std::vector<double> trace_p;
	std::vector<double> trace_q;
	std::vector<float>  trace_row;     // the primary's row, packed over the phase's span
	std::vector<float>  trace_blend;   // and the blended one

	// Batch-level progress, so a driver watching a pipe sees the loop is alive.
	// Printed from run() at most every PROGRESS_SECONDS, never per step.
	long long sampled     = 0;   // tokens drawn since the loop started
	double    t_loop0     = 0;
	double    t_progress  = 0;

	// SPEC_DRAFT: the EAGLE-3 head, null without --draft. --draft needs parallel
	// 1, so its state is the one sequence's. The rest is a round's scratch.
	Eagle3 *                 draft      = nullptr;
	DraftParams              dp;
	std::vector<DraftDist>   draft_q;      // q_1 .. q_K
	DraftDist                draft_p;      // the p being tested
	std::vector<llama_token> draft_ids;    // d_1 .. d_K
	std::vector<llama_token> draft_hist;   // the penalty window's tail ++ what is drafted on it
	std::vector<double>      draft_w;      // residual weights
	SampleScratch            draft_sc;

	void        enter(Seq & q, int job);
	void        feed_tokens(Seq & q, const std::vector<llama_token> & tokens, size_t expect_pos,
	                        const char * what);
	void        feed(Seq & q, const std::vector<llama_token> & tokens, size_t expect_pos,
	                 const char * what);
	llama_token sample(Seq & q, const float * logits, bool end_barred = false);
	void        apply(Seq & q, llama_token token);
	void        semantic_done(Seq & q, bool closed);
	void        draw(Seq & q);
	bool        runaway(Seq & q, llama_token token);
	void        score_done(Seq & q, bool closed, const std::vector<llama_token> & unfed);

	// SPEC_ACE §3: ACE's turn at the score, and its model freed.
	void        ace_turn(Seq & q);
	void        continue_writers(Seq & q);
	std::vector<llama_token> score_tokens(const Seq & q) const;
	std::string ace_write_turn(Seq & q);
	std::string ace_write_ins(Seq & q);
	void        ace_free(JobState & js);
	void        ace_done(JobState & js);
	std::string ace_begin(JobState & js, const std::string & opening);
	// SPEC_ACE §4: ACE's turn at the codes, its room for them known after the first.
	void        code_turn_due(Seq & q);
	void        codes_cast(Seq & q);
	bool        place_turn(Seq & q, CodeTurn & next);
	std::vector<llama_token> song_tokens(const Seq & q, size_t codes) const;
	void        ace_codes(Seq & q, const std::vector<llama_token> & unfed);
	void        play_on(Seq & q, size_t begun, const std::vector<llama_token> & unfed);
	std::string ace_play_turn(Seq & q, const std::vector<llama_token> & unfed);
	int         ace_frame_room = -1;

	// Guidance (SPEC_GUIDANCE §4.2, §4.3). Everything below returns at once for
	// a job with no plan.
	int           free_slot(const Seq & q) const;
	llama_pos     prefill_branch(Seq & q, int slot, const std::vector<llama_token> & prefix,
	                             const char * what, int & i_batch);
	void          branch_drop(Seq & q, Branch & b, const char * why);
	void          take_entry(Seq & q, size_t idx);
	void          guidance_enter(Seq & q);
	void          guidance_step(Seq & q);
	void          guidance_clear(Seq & q);
	void          fetch_row(Branch & b, Phase phase);
	// SPEC_NEGATIVE §8: the negative branch of cfg_score, born beside the score
	// and carried into the semantic phase (or dropped) at the transition.
	void          score_enter(Seq & q);
	void          score_close(Seq & q, const std::vector<llama_token> & bridge);
	void          score_guide(Seq & q, int first_step);
	// SPEC_NEGATIVE §9.2, §10.2: the header watch, and the forced Q: line.
	bool          header_token(Seq & q, llama_token token);
	void          header_forced(Seq & q, const ForcedLine & line);
	const float * blend_row(Seq & q, const float * primary);
	void          trace_step(Seq & q, const float * primary, llama_token token);

	// SPEC_KEEP §3: the semantic phase entered on an earlier render's codes.
	void        keep_enter(Seq & q);
	void        keep_turns(Seq & q);
	void        given_score_enter(Seq & q);

	// SPEC_SECTIONS §3: the score phase, watching the lines go by for the labels
	// the request named and re-prefilling the slot at each one.
	void        sections_token(Seq & q, llama_token token, bool cut = true);
	void        sections_cut(Seq & q, size_t idx);

	// The template walk. give() feeds one forced stretch of score; the rest is
	// the hole state machine. SPEC_TEMPLATE §3.
	void        give(Seq & q, const std::string & text, GiveKind kind, const char * what);
	bool        abc_fits(const Seq & q, size_t extra) const;
	bool        sem_fits(const Seq & q, size_t extra) const;
	void        template_step(Seq & q);
	void        open_hole(Seq & q);
	void        open_chords(Seq & q);
	void        finish_chords(Seq & q, const std::string & line);
	void        template_token(Seq & q, llama_token token);
	void        fail_hole(Seq & q, const std::string & why);
	void        rollback_hole(Seq & q);
	void        rest_fill(Seq & q);
	void        template_done(Seq & q);
	void        start_continue(Seq & q);
	void        continue_token(Seq & q, llama_token token);
	void        finish_continue(Seq & q, const char * stopped_by);

	// SPEC_DRAFT §3: the head's boundary after the semantic prefix, one
	// speculative round, and the distributions it compares.
	void        draft_prime(Seq & q);
	void        draft_round(Seq & q);
	void        draft_dist(const float * logits, int step, bool legacy_off, bool raw, DraftDist & out);
	void        draft_trace_row(JobState & js, int frame, int depth, int accepted, llama_token tok,
	                            const DraftDist * q);

	void        finish_job(Seq & q);
	void        fail_job(Seq & q, const std::string & err);
	void        leave(Seq & q);
	void        progress();

	// The lyric and score cursors, null when no job writes a trace and there is no
	// --live-cursor; `view` is that flag's display, null without it.
	LyricCursor * cursor = nullptr;
	CursorView *  view   = nullptr;
	void          cursor_show(Seq & q);
	void          cursor_trace(Seq & q);
	std::string   cursor_replay(Seq & q, std::vector<float> & rows);
	std::string   cursor_replay(Seq & q, const std::vector<llama_token> & feed, int first, std::vector<float> & rows);
	std::string   score_map_now(Seq & q, ScoreMap & out);
	std::string   slot_keep(const Seq & q, std::vector<uint8_t> & kept);
	void          slot_put_back(const Seq & q, const std::vector<uint8_t> & kept);
	void          score_map_test(Seq & q);

	void        run();
};

llama_token Runner::sample(Seq & q, const float * logits, bool end_barred)
{
	if (logits == nullptr)
	{
		die("llama_get_logits_ith(%d) returned NULL for slot %d", q.i_batch, q.slot);
	}
	JobState &       js  = (*states)[q.job];
	const bool       abc = q.phase == PHASE_ABC;
	Sampling         s   = abc ? s_abc : s_sem;
	GenStats &       st  = abc ? js.st_abc : js.st_sem;

	// The job's own (SPEC_NEGATIVE §12); --greedy, already 0 here, wins.
	if (abc && js.req.score_temperature != 0 && s.temperature != 0)
	{
		s.temperature = js.req.score_temperature;
	}

	const bool legacy_off = abc ? false : js.req.cot == "off";

	// The reference runs first, on a copy of the RNG, so the sampler proper is
	// still the one that advances the real stream — the sequence is exactly what
	// it would have been without the flag. Both must also consume the same
	// number of draws, which is what the state comparison checks.
	std::mt19937_64 rng_ref;
	llama_token     ref = 0;
	if (verify)
	{
		rng_ref = q.rng;
		ref     = sample_step_ref(logits, n_vocab, s, q.history, q.step, abc, legacy_off,
		                          rng_ref, q.in_hole || end_barred);
	}

	const llama_token token = sample_step(logits, n_vocab, s, q.history, q.step,
	                                      abc, legacy_off, q.rng, &q.scratch, q.in_hole || end_barred);
	if (verify)
	{
		if (token != ref)
		{
			die("--verify-sampler: slot %d %s step %d sampled %d, the stage-5 sampler "
			    "sampled %d", q.slot, abc ? "abc" : "semantic", q.step,
			    (int) token, (int) ref);
		}
		if (!(rng_ref == q.rng))
		{
			die("--verify-sampler: slot %d %s step %d — the two samplers drew a "
			    "different number of times", q.slot, abc ? "abc" : "semantic", q.step);
		}
		verified++;
	}

	// The song does not end while another writer's codes are still to come (SPEC_ACE §4). Drawn
	// again rather than masked: up to here YuE2's codes are those of a request without writers.
	if (token == MUSIC_END && !end_barred && js.code_turn + 1 < js.codes.size())
	{
		int & ending = js.codes[js.code_turn].ending;
		ending = ending < 0 ? q.step : ending;
		return sample(q, logits, true);
	}

	sampled++;
	if (st.ttft_seconds == 0)
	{
		st.ttft_seconds = now_seconds() - q.t_phase0;
	}
	return token;
}

// The ids a phase's sampler can visit, as sample_step lays them out: two
// ascending ranges, packed end to end into a branch row, and the whole of what
// the blend writes (§2.1). The semantic ones — MUSIC_END and the codec block —
// sit next to each other, so its packed row is one contiguous run of the vocab;
// the abc phase's are [0, EOD) and ABC_END (SPEC_NEGATIVE §8.2).
struct RowSpan
{
	int first[2];
	int len[2];

	int total() const
	{
		return len[0] + len[1];
	}

	// The vocab id at packed index `i`.
	int id(int i) const
	{
		return i < len[0] ? first[0] + i : first[1] + (i - len[0]);
	}

	// The packed index of vocab id `v`, -1 when the sampler never visits it.
	int index(int v) const
	{
		if (v >= first[0] && v < first[0] + len[0])
		{
			return v - first[0];
		}
		if (v >= first[1] && v < first[1] + len[1])
		{
			return len[0] + (v - first[1]);
		}
		return -1;
	}
};

static const RowSpan SPAN_ABC = { { 0, ABC_END },          { EOD, 1 } };
static const RowSpan SPAN_SEM = { { MUSIC_END, CODEC_OFFSET }, { 1, CODEC_SIZE } };

static const RowSpan & phase_span(Phase phase)
{
	return phase == PHASE_ABC ? SPAN_ABC : SPAN_SEM;
}

// The span's entries of a full logits row, packed.
static void pack_row(const float * logits, const RowSpan & sp, float * out)
{
	memcpy(out, logits + sp.first[0], (size_t) sp.len[0] * sizeof(float));
	memcpy(out + sp.len[0], logits + sp.first[1], (size_t) sp.len[1] * sizeof(float));
}

// The lowest KV stream this song is not already using. Live slots are kept
// contiguous from 0 that way, which is what `split_equal` wants (SPEC_BATCH
// §4.7 item 3); a guided song runs at parallel 1, so no other Seq competes.
int Runner::free_slot(const Seq & q) const
{
	for (int s = 0; s < n_streams; s++)
	{
		if (s == q.slot)
		{
			continue;
		}
		bool used = false;
		for (int k = 0; k < BRANCH_KINDS; k++)
		{
			used = used || (q.branch[k].live && q.branch[k].slot == s);
		}
		if (!used)
		{
			return s;
		}
	}
	die("guidance: no free KV stream among %d for slot %d", n_streams, q.slot);
}

// Prefills a sequence with `prefix` followed by every code generated so far but
// the one still pending in `q.next` — the state every sequence of a guided song
// shares (§4.3). Its own llama_decode calls, never the lockstep batch. Returns
// the position the slot then stands at, and hands back the last token's logits
// row index, which is this branch's row for the step about to be sampled *only*
// at the semantic entry, where nothing is pending; mid-song the lockstep decode
// of `q.next` produces it.
llama_pos Runner::prefill_branch(Seq & q, int slot, const std::vector<llama_token> & prefix,
	const char * what, int & i_batch)
{
	JobState &               js   = (*states)[q.job];
	const double             t0   = now_seconds();
	std::vector<llama_token> feed = prefix;
	if (!q.history.empty())
	{
		feed.insert(feed.end(), q.history.begin(), q.history.end() - 1);
	}
	// What the slot will hold at the end: this prefix and, at the most, a whole
	// semantic phase of codes. Sized for in run_ar_batch (§4.5); checked here
	// because that estimate is the only thing between it and a decode error.
	if (prefix.size() + (size_t) s_sem.max_tokens > (size_t) n_ctx_seq)
	{
		die("%sguidance: the %s prefix %zu + max_tokens %d exceeds the allocated "
		    "%u-token context", js.tag.c_str(), what, prefix.size(), s_sem.max_tokens, n_ctx_seq);
	}
	const llama_pos held = llama_memory_seq_pos_max(mem, slot);
	if (held != -1)
	{
		die("%sguidance: slot %d still holds %d tokens before the %s prefix enters it",
		    js.tag.c_str(), slot, (int) held + 1, what);
	}

	llama_pos pos = 0;
	i_batch = decode_feed(ctx, batch, feed, slot, pos, what);
	decodes++;
	if ((size_t) (llama_memory_seq_pos_max(mem, slot) + 1) != feed.size())
	{
		die("%sguidance: the %s prefill left %d tokens in slot %d, it fed %zu",
		    js.tag.c_str(), what, (int) llama_memory_seq_pos_max(mem, slot) + 1, slot, feed.size());
	}
	js.branch_seconds += now_seconds() - t0;
	status_clear();
	printf("%sguidance: step %d: %s prefilled into slot %d (%zu + %zu tokens)\n",
	       js.tag.c_str(), q.step, what, slot, prefix.size(), feed.size() - prefix.size());
	return pos;
}

void Runner::branch_drop(Seq & q, Branch & b, const char * why)
{
	llama_memory_seq_rm(mem, b.slot, -1, -1);
	const llama_pos held = llama_memory_seq_pos_max(mem, b.slot);
	if (held != -1)
	{
		die("guidance: slot %d still holds %d tokens after the %s branch was dropped",
		    b.slot, (int) held + 1, branch_name(b.kind));
	}
	status_clear();
	printf("%sguidance: step %d: %s branch dropped from slot %d (%s)\n",
	       (*states)[q.job].tag.c_str(), q.step, branch_name(b.kind), b.slot, why);
	b.live = false;
	b.pos  = 0;
	b.slot = -1;
}

// One guidance entry takes effect. A new `style` is the cut (§4.3): the old
// primary sequence already *is* "previous prefix + history", so it is relabelled
// rather than recomputed, and the new prefix is prefilled into a free slot.
void Runner::take_entry(Seq & q, size_t idx)
{
	JobState &      js = (*states)[q.job];
	GuidanceEntry & g  = js.guide[idx];
	g.reached = true;

	if (g.has_style)
	{
		Branch & prev = q.branch[BRANCH_PREVIOUS];
		if (prev.live)
		{
			// Three slots always suffice because the outgoing entry's `previous`
			// goes before this entry's takes its place.
			branch_drop(q, prev, "replaced by the entry that follows it");
		}
		const std::vector<llama_token> np = semantic_prefix(js.heads[idx], js.abc_ids);
		const int                      old_slot = q.slot;
		q.slot = -1;
		if (g.has[BRANCH_PREVIOUS])
		{
			prev.slot   = old_slot;
			prev.pos    = q.pos;
			prev.live   = true;
			prev.prefix.clear();     // it is never re-prefilled: see guidance_step
			status_clear();
			printf("%sguidance: step %d: slot %d relabelled as the previous branch\n",
			       js.tag.c_str(), q.step, old_slot);
		} else {
			llama_memory_seq_rm(mem, old_slot, -1, -1);
			if (llama_memory_seq_pos_max(mem, old_slot) != -1)
			{
				die("%sguidance: slot %d still holds tokens after the cut cleared it",
				    js.tag.c_str(), old_slot);
			}
		}
		// A plain swap has no branch to keep out of the way, and the slot it just
		// cleared is the one to use: with one stream per song, free_slot's "lowest
		// stream this song is not using" would hand out a neighbour's (§4).
		const int slot = js.plain_swap ? old_slot : free_slot(q);
		q.pos  = prefill_branch(q, slot, np, "new positive", q.i_batch);
		q.slot = slot;
	}
	q.g_entry = (int) idx;
}

// Called for a guided sequence before the batch that yields the logits of
// semantic step `q.step`: takes every entry whose frame has come, then prefills
// or drops branches so that exactly the ones still needed are live (§4.3).
void Runner::guidance_step(Seq & q)
{
	JobState & js = (*states)[q.job];
	while (q.g_next < js.guide.size() && js.guide[q.g_next].frame <= q.step)
	{
		take_entry(q, q.g_next++);
	}
	if (q.g_entry < 0)
	{
		return;
	}

	const GuidanceEntry & g   = js.guide[(size_t) q.g_entry];
	const int             off = q.step - g.frame;
	int                   live = 1;
	for (int k = 0; k < BRANCH_KINDS; k++)
	{
		Branch &   b    = q.branch[k];
		const bool need = g.has[k] && curve_needed_from(g.curve[k], off);
		if (need && !b.live)
		{
			// `previous` is only ever born at a cut, where it is relabelled; and
			// "needed at or after off" only ever goes from true to false, so a
			// branch this entry needs later was live when the entry was taken.
			if (b.prefix.empty())
			{
				die("%sguidance: the %s branch is needed at step %d and has no prefix",
				    js.tag.c_str(), branch_name(k), q.step);
			}
			b.slot = free_slot(q);
			b.pos  = prefill_branch(q, b.slot, b.prefix, branch_name(k), b.i_batch);
			b.live = true;
			fetch_row(b, q.phase);
			if (k == BRANCH_BLANK && js.req.replaces_blank())
			{
				status_clear();
				printf("%sguidance: %s (%zu tokens) replaces the blank branch\n",
				       js.tag.c_str(), negative_label(js.req).c_str(), b.prefix.size());
			}
		} else if (!need && b.live) {
			branch_drop(q, b, "its curve is zero from here on");
		}
		// A needed branch whose weight happens to be 0 is still decoded: its KV
		// has to stay in step with the history.
		b.weight = need ? curve_at(g.curve[k], off) : 0;
		live    += b.live ? 1 : 0;
	}
	js.max_branches = std::max(js.max_branches, live);
}

// The semantic phase of a guided job is about to start: the branch prefixes are
// known (the score is written), and whatever step 0 needs is prefilled *before*
// the primary's own feed, so that the primary's is the last decode and its
// logits are the live ones when the first token is sampled (§4.3).
void Runner::guidance_enter(Seq & q)
{
	JobState & js = (*states)[q.job];
	if (js.guide.empty())
	{
		return;
	}
	// A cfg_score song's negative branch is live already: it wrote the score
	// beside the primary and took the bridge (score_close), so it is kept, and
	// guidance_step finds it needed and live rather than prefilling it.
	const bool carried = q.branch[BRANCH_BLANK].live;
	q.guided  = true;
	q.traced  = (*jobs)[q.job].trace;
	q.g_next  = 0;
	q.g_entry = -1;
	q.blend.assign((size_t) n_vocab, 0.0f);
	for (int k = 0; k < BRANCH_KINDS; k++)
	{
		if (carried && k == BRANCH_BLANK)
		{
			continue;
		}
		q.branch[k]      = Branch();
		q.branch[k].kind = k;
		q.branch[k].row.assign((size_t) SPAN_SEM.total(), 0.0f);
	}
	// Both places a blank branch is born — the semantic entry and the end of a
	// "semantic_keep" prefill — come through here (SPEC_NEGATIVE §3).
	if (js.req.replaces_blank())
	{
		js.negative_prefix            = negative_prefix(vocab, js.req, js.abc_ids);
		q.branch[BRANCH_BLANK].prefix = js.negative_prefix;
	} else {
		q.branch[BRANCH_BLANK].prefix = blank_prefix(vocab, js.req, js.abc_ids);
	}
	guidance_step(q);
}

// SPEC_NEGATIVE §8.2: a cfg_score job's score phase is about to start. The
// negative branch is prefilled with the positive abc prefix's own recipe on
// negative_request — before the primary's feed, so the primary's decode is the
// last one and its logits are live — and it is the one negative stream of the
// song: it gets every abc token the primary gets, then the bridge
// (score_close), then every code. Weight 0 while the header is written, then
// cfg_score - 1 (score_guide, SPEC_NEGATIVE §9.2).
void Runner::score_enter(Seq & q)
{
	JobState & js = (*states)[q.job];
	if (!score_guided(js.req))
	{
		return;
	}
	q.guided  = true;
	q.traced  = (*jobs)[q.job].trace;
	q.g_next  = 0;
	q.g_entry = -1;
	q.blend.assign((size_t) n_vocab, 0.0f);
	for (int k = 0; k < BRANCH_KINDS; k++)
	{
		q.branch[k]      = Branch();
		q.branch[k].kind = k;
	}
	Branch & b = q.branch[BRANCH_BLANK];
	b.prefix = prefix_head(vocab, negative_request(js.req).text());
	// Its whole score phase, and the longest bridge (a truncated score's last
	// token + ABC_END + MUSIC_START), so a step appends without reallocating.
	b.fed.reserve(b.prefix.size() + (size_t) s_abc.max_tokens + 3);
	b.fed.assign(b.prefix.begin(), b.prefix.end());
	b.slot   = free_slot(q);
	b.pos    = prefill_branch(q, b.slot, b.prefix, "negative", b.i_batch);
	b.live   = true;
	b.weight = 0;   // until the header is written: score_guide (§9.2)
	fetch_row(b, PHASE_ABC);
	js.max_branches = std::max(js.max_branches, 2);
	status_clear();
	printf("%sguidance: score phase guided at %g by %s\n", js.tag.c_str(), js.req.cfg_score,
	       negative_label(js.req).c_str());
}

// The header is written (SPEC_NEGATIVE §9.2): from `first_step`, the next abc
// step, on, the score branch carries its weight. Where the song and its negative agree most,
// amplifying their small differences only broke the header's syntax.
void Runner::score_guide(Seq & q, int first_step)
{
	JobState & js = (*states)[q.job];
	if (!score_guided(js.req))
	{
		return;
	}
	q.branch[BRANCH_BLANK].weight = js.req.cfg_score - 1.0;
	if (q.header.state == HEADER_KEY)
	{
		status_clear();
		printf("%sguidance: score phase guided at %g from abc step %d (after K:)\n",
		       js.tag.c_str(), js.req.cfg_score, first_step);
		return;
	}
	status_clear();
	fprintf(stderr, "%swarning: the score reached its body without a K: line; the score phase "
	        "is guided at %g from abc step %d\n", js.tag.c_str(), js.req.cfg_score, first_step);
}

// A forced header line is in: the watch reads past it, and it is said.
void Runner::header_forced(Seq & q, const ForcedLine & line)
{
	JobState & js = (*states)[q.job];
	const bool tempo = line.field[0] == 'Q';
	if (tempo)
	{
		js.tempo_sampled = line.insert ? json(nullptr) : json(line.wrote);
	}
	header_scan(q.header, line.text, false);
	status_clear();
	printf("%sscore: %s forced to %s (the model wrote %s)\n", js.tag.c_str(),
	       tempo ? "tempo" : "key", line.value.c_str(),
	       line.insert ? strf("no %s", line.field).c_str() : strf("\"%s%s\"", line.field, line.wrote.c_str()).c_str());
}

// One sampled abc token while the header is being written, before apply() takes
// it. It moves the watch, and the header's end is where cfg_score's guidance
// starts. For a score_tempo or score_key job it may also be the token a cut
// falls in (SPEC_NEGATIVE §10.2, §11): the line's own `Q:` / `K:` is kept and
// the rest of the line forced, or a whole line goes in ahead of the line that
// would have closed a header without one. Then, as a template hole's closing token (SPEC_TEMPLATE
// §3), the token is never fed: the part of its text before the cut and the
// forced text are re-tokenized and fed — to the score branch too — and enter
// the history like a given line, and the next token is drawn from there.
// Returns true when that happened and the token is spent.
bool Runner::header_token(Seq & q, llama_token token)
{
	JobState &        js    = (*states)[q.job];
	const std::string piece = token_text(vocab, token);
	const size_t      cut   = header_scan(q.header, piece, js.req.has_tempo,
	                                          !js.req.score_key.empty());
	if (q.header.cut != CUT_NONE)
	{
		const ForcedLine               line = forced_line(js.req, q.header.cut, piece, cut);
		const std::vector<llama_token> ids  = tokenize(vocab, piece.substr(0, cut) + line.text,
		                                               "forced header line");
		// The rest of the score has to fit under the abc cap it was sized by,
		// and a forced line may be longer than what it replaces. Short of room —
		// only a tiny --max-abc gets here — the model's own line stands.
		if ((int) (q.history.size() + ids.size()) < s_abc.max_tokens)
		{
			header_forced(q, line);
			writers_read(js.writers, piece.substr(0, cut) + line.text);

			// Forced text is history (the penalty window) and counts against the
			// cap, like every other abc token, but no draw was made for it.
			q.history.insert(q.history.end(), ids.begin(), ids.end());
			q.step += (int) ids.size();
			for (size_t i = 0; i < ids.size() && !js.sections.empty(); i++)
			{
				sections_token(q, ids[i]);
			}
			Branch & b = q.branch[BRANCH_BLANK];
			if (score_guided(js.req) && b.live)
			{
				const double t0 = now_seconds();
				b.i_batch = decode_feed(ctx, batch, ids, b.slot, b.pos, "negative forced header line");
				decodes++;
				b.fed.insert(b.fed.end(), ids.begin(), ids.end());
				js.branch_seconds += now_seconds() - t0;
				fetch_row(b, PHASE_ABC);
			}
			feed_tokens(q, ids, (size_t) q.pos + ids.size(), "forced header line");
			// A forced K: line ends the header, and the draw below is already body.
			if (q.header.state != HEADER_OPEN)
			{
				score_guide(q, q.step);
			}
			draw(q);
			return true;
		}
		status_clear();
		fprintf(stderr, "%swarning: no room left under the abc cap to force %s%s; the "
		        "score keeps its own\n", js.tag.c_str(), line.field, line.value.c_str());
		header_scan(q.header, piece.substr(cut), false);
	}
	if (q.header.state != HEADER_OPEN)
	{
		score_guide(q, q.step + 1);
	}
	return false;
}

// The score is written (SPEC_NEGATIVE §8.2). The cfg_score branch has had every
// abc token the primary had; with the bridge the primary is about to get, it
// holds the §7 negative prefix — checked here token by token, since that is what
// makes it the same branch a fresh prefill would be. At cfg_scale 1 its work is
// done and it is dropped; otherwise it takes the bridge in its own decode,
// before the primary's, and guidance_enter keeps it as cfg_scale's negative.
void Runner::score_close(Seq & q, const std::vector<llama_token> & bridge)
{
	JobState & js = (*states)[q.job];
	Branch &   b  = q.branch[BRANCH_BLANK];
	if (!score_guided(js.req))
	{
		return;
	}
	if (!b.live)
	{
		die("%sguidance: the score branch is gone before the score is written", js.tag.c_str());
	}
	js.negative_prefix = negative_prefix(vocab, js.req, js.abc_ids);
	b.fed.insert(b.fed.end(), bridge.begin(), bridge.end());
	if (b.fed != js.negative_prefix)
	{
		size_t at = 0;
		while (at < b.fed.size() && at < js.negative_prefix.size() &&
		       b.fed[at] == js.negative_prefix[at])
		{
			at++;
		}
		die("%sguidance: the score branch holds %zu tokens, negative_prefix is %zu; they "
		    "part at %zu", js.tag.c_str(), b.fed.size(), js.negative_prefix.size(), at);
	}
	if (js.guide.empty())
	{
		branch_drop(q, b, "the score is written and cfg_scale is 1");
		guidance_clear(q);
		return;
	}

	const double t0 = now_seconds();
	b.i_batch = decode_feed(ctx, batch, bridge, b.slot, b.pos, "negative bridge");
	decodes++;
	if ((size_t) (llama_memory_seq_pos_max(mem, b.slot) + 1) != js.negative_prefix.size())
	{
		die("%sguidance: the negative bridge left %d tokens in slot %d, negative_prefix is %zu",
		    js.tag.c_str(), (int) llama_memory_seq_pos_max(mem, b.slot) + 1, b.slot,
		    js.negative_prefix.size());
	}
	js.branch_seconds += now_seconds() - t0;
	fetch_row(b, PHASE_SEM);
	status_clear();
	printf("%sguidance: step 0: the score branch in slot %d holds negative_prefix exactly "
	       "(%zu tokens) and goes on as the negative of cfg_scale\n",
	       js.tag.c_str(), b.slot, js.negative_prefix.size());

	if (verify)
	{
		// The row it gives for semantic step 0 against a fresh §7 prefill of the
		// same tokens in the spare stream: one decode in chunks instead of one
		// token per step, so equal to within the backend's f32 noise (§8.4).
		const int slot = free_slot(q);
		int       last = -1;
		prefill_branch(q, slot, js.negative_prefix, "fresh negative (verify)", last);
		const float * fresh = llama_get_logits_ith(ctx, last);
		if (fresh == nullptr)
		{
			die("llama_get_logits_ith(%d) returned NULL for the fresh negative", last);
		}
		std::vector<float> packed((size_t) SPAN_SEM.total());
		pack_row(fresh, SPAN_SEM, packed.data());
		double worst = 0;
		for (int i = 0; i < SPAN_SEM.total(); i++)
		{
			worst = std::max(worst, std::fabs((double) packed[(size_t) i] - b.row[(size_t) i]));
		}
		// How much that moves the distribution, beside the raw difference.
		softmax_row(packed.data(), SPAN_SEM.total(), trace_p);
		softmax_row(b.row.data(), SPAN_SEM.total(), trace_q);
		const double tv    = tv_distance(trace_p, trace_q);
		const bool   agree = argmax_row(packed.data(), SPAN_SEM.total()) ==
		                     argmax_row(b.row.data(), SPAN_SEM.total());
		llama_memory_seq_rm(mem, slot, -1, -1);
		if (llama_memory_seq_pos_max(mem, slot) != -1)
		{
			die("verify: slot %d still holds tokens after the fresh negative was dropped", slot);
		}
		status_clear();
		printf("%sverify: the carried negative's first semantic row vs a fresh prefill: "
		       "max |d| %.6g over %d ids, TV %.6g, argmax %s\n", js.tag.c_str(), worst,
		       SPAN_SEM.total(), tv, agree ? "agrees" : "differs");
	}
}

// Every shadow slot goes back, so the next job of a --parallel 1 batch enters a
// clean context (§4.1), and the primary returns to the slot it started in.
void Runner::guidance_clear(Seq & q)
{
	for (int k = 0; k < BRANCH_KINDS; k++)
	{
		if (q.branch[k].live)
		{
			branch_drop(q, q.branch[k], "the song is finished");
		}
		q.branch[k] = Branch();
	}
	q.guided  = false;
	q.traced  = false;
	q.g_next  = 0;
	q.g_entry = -1;
	q.blend.clear();
}

// A branch's row for this step, copied out of the context's output buffer: the
// next llama_decode overwrites it, and at a phase's entry the branches were
// decoded before the primary. Only the ids the phase's sampler visits.
void Runner::fetch_row(Branch & b, Phase phase)
{
	const float * logits = llama_get_logits_ith(ctx, b.i_batch);
	if (logits == nullptr)
	{
		die("llama_get_logits_ith(%d) returned NULL for the %s branch in slot %d",
		    b.i_batch, branch_name(b.kind), b.slot);
	}
	const RowSpan & sp = phase_span(phase);
	b.row.resize((size_t) sp.total());
	pack_row(logits, sp, b.row.data());
}

// L = B + sum_i w_i * (B - N_i), in f32 and only over the ids the phase's
// sampler can visit; the rest of the scratch row is never read (§2.1). The raw
// row is handed back untouched when nothing contributes, which is every step of
// an unguided song and every abc step but a cfg_score job's (SPEC_NEGATIVE §8).
const float * Runner::blend_row(Seq & q, const float * primary)
{
	if (!q.guided || primary == nullptr)
	{
		return primary;
	}
	bool live = false;
	bool any  = false;
	for (int k = 0; k < BRANCH_KINDS; k++)
	{
		live = live || q.branch[k].live;
		any  = any  || (q.branch[k].live && q.branch[k].weight != 0);
	}
	// guided_steps counts semantic steps, as it always has (SPEC_GUIDANCE §3).
	(*states)[q.job].guided_steps += live && q.phase == PHASE_SEM ? 1 : 0;
	if (!any)
	{
		return primary;
	}

	const RowSpan & sp = phase_span(q.phase);
	for (int i = 0; i < sp.total(); i++)
	{
		const int   id  = sp.id(i);
		const float b   = primary[id];
		float       acc = b;
		for (int k = 0; k < BRANCH_KINDS; k++)
		{
			if (q.branch[k].live && q.branch[k].weight != 0)
			{
				acc += (float) q.branch[k].weight * (b - q.branch[k].row[(size_t) i]);
			}
		}
		q.blend[(size_t) id] = acc;
	}
	return q.blend.data();
}

// One row of guidance_trace.npy for the step just drawn: how far each branch
// stands from the primary, how far the blend moved the distribution, and how
// surprising the drawn token is to the unguided model. Called after the draw and
// before apply(), on a guided song only, and it touches neither the RNG nor a
// row the sampler reads — the flag cannot change what the song sings.
void Runner::trace_step(Seq & q, const float * primary, llama_token token)
{
	if (primary == nullptr)
	{
		return;
	}
	bool live = false;
	bool any  = false;
	for (int k = 0; k < BRANCH_KINDS; k++)
	{
		live = live || q.branch[k].live;
		any  = any  || (q.branch[k].live && q.branch[k].weight != 0);
	}
	if (!live)
	{
		return;
	}

	// Over the phase's span, packed as the branch rows are: the abc phase of a
	// cfg_score job traces into its own file (SPEC_NEGATIVE §8.3).
	JobState &      js   = (*states)[q.job];
	const double    t0   = now_seconds();
	const RowSpan & sp   = phase_span(q.phase);
	const int       n    = sp.total();
	trace_row.resize((size_t) n);
	pack_row(primary, sp, trace_row.data());
	const float *   b_row = trace_row.data();
	const double    logz  = softmax_row(b_row, n, trace_p);
	const float     na    = std::numeric_limits<float>::quiet_NaN();

	// Columns 1..4 are two per branch, in BranchKind order.
	static_assert(BRANCH_PREVIOUS == 0 && BRANCH_BLANK == 1 && BRANCH_KINDS == 2,
	              "the trace columns are laid out in BranchKind order");
	float row[TRACE_COLUMNS];
	row[0] = (float) q.step;
	for (int k = 0; k < BRANCH_KINDS; k++)
	{
		const Branch & b = q.branch[k];
		row[1 + k] = b.live ? (float) b.weight : 0.0f;
		if (!b.live)
		{
			row[3 + k] = na;
			continue;
		}
		softmax_row(b.row.data(), n, trace_q);
		row[3 + k] = (float) tv_distance(trace_p, trace_q);
	}
	// Whether the branch this song pushes away from still wants the same token:
	// the cheapest reading of "the two prefixes have parted".
	const Branch & prev = q.branch[BRANCH_PREVIOUS];
	row[5] = prev.live
		? (argmax_row(b_row, n) == argmax_row(prev.row.data(), n) ? 1.0f : 0.0f)
		: na;
	// What the sampler was handed: blend_row leaves the primary's own row when
	// no live branch carries a weight, and that is a distance of 0.
	row[6] = 0.0f;
	if (any)
	{
		trace_blend.resize((size_t) n);
		pack_row(q.blend.data(), sp, trace_blend.data());
		softmax_row(trace_blend.data(), n, trace_q);
		row[6] = (float) tv_distance(trace_p, trace_q);
	}
	const int id = sp.index((int) token);
	row[7] = id >= 0 ? (float) ((double) b_row[id] - logz) : na;

	const bool           abc = q.phase == PHASE_ABC;
	std::vector<float> & out = abc ? js.trace_abc : js.trace;
	out.insert(out.end(), row, row + TRACE_COLUMNS);
	(abc ? js.trace_abc_seconds : js.trace_seconds) += now_seconds() - t0;
}

// --stop-runaway, asked after each score token: is this score stuck? Yes when the
// Vocal voice has gone RUNAWAY_BARS bars without a note, which is looked at as each
// line ends, or when the score has all but spent its token limit without ending.
bool Runner::runaway(Seq & q, llama_token token)
{
	JobState & js = (*states)[q.job];
	if (!stop_runaway)
	{
		return false;
	}
	const bool spent = (long long) q.step * 100 >= (long long) s_abc.max_tokens * RUNAWAY_PERCENT;
	if (!spent && token_text(vocab, token).find('\n') == std::string::npos)
	{
		return false;
	}
	const VocalBars all = vocal_bars(q.tpl_cont ? js.tpl_text + detokenize(vocab, q.hole_ids)
	                                            : detokenize(vocab, q.history));
	// Past %%yue2-continue only the model's own bars count, not a rest it was given.
	// Nor do those ACE wrote.
	const int       own = all.bars - (q.tpl_cont ? vocal_bars(js.tpl_text).bars : js.ace_bars);
	if (!spent && (std::min(all.unsung, own) < RUNAWAY_BARS || !has_words(js.req.lyrics)))
	{
		return false;
	}
	js.runaway.trigger = spent ? "tokens" : "unsung_bars";
	js.runaway.bars    = all.bars;
	js.runaway.unsung  = all.unsung;
	return true;
}

void Runner::apply(Seq & q, llama_token token)
{
	if (q.in_hole)
	{
		template_token(q, token);
		return;
	}
	if (q.tpl_cont)
	{
		continue_token(q, token);
		return;
	}

	JobState &       js  = (*states)[q.job];
	const bool       abc = q.phase == PHASE_ABC;
	const Sampling & s   = abc ? s_abc : s_sem;

	const bool eos = token == (abc ? ABC_END : MUSIC_END);
	if (abc && !eos && q.header.state == HEADER_OPEN &&
	    (score_guided(js.req) || js.req.has_tempo || !js.req.score_key.empty()) &&
	    header_token(q, token))
	{
		return;
	}
	if (!eos)
	{
		// The end token is never part of the output (stage_ar.cpp's generate()).
		q.history.push_back(token);
		q.step++;
		if (q.step < s.max_tokens && !(abc && runaway(q, token)))
		{
			q.next = token;
			// The score clock, and the cut when the line this token closed is a
			// label an entry named (SPEC_SECTIONS §3). The slot it re-prefills
			// still holds "prefix + history minus the token pending in q.next".
			if (abc && !js.sections.empty())
			{
				sections_token(q, token);
			}
			if (abc && js.req.has_writers && writers_read(js.writers, token_text(vocab, token)))
			{
				ace_turn(q);
			}
			if (!abc && js.code_turn + 1 < js.codes.size() && js.codes[js.code_turn + 1].stop() <= q.step)
			{
				code_turn_due(q);
			}
			return;
		}
	}
	if (abc)
	{
		// A truncated phase still has its last kept token in hand.
		score_done(q, eos, eos ? std::vector<llama_token>() : std::vector<llama_token>(1, token));
		return;
	}
	semantic_done(q, eos);
}

// The codes are written. `closed` says that a model ended the song, not the token limit.
void Runner::semantic_done(Seq & q, bool closed)
{
	GenStats & st = (*states)[q.job].st_sem;
	st.seconds        = now_seconds() - q.t_phase0;
	st.content_tokens = (int) q.history.size();
	st.output_tokens  = st.content_tokens + (closed ? 1 : 0);
	st.output_tps     = st.seconds > 0 ? st.output_tokens / st.seconds : 0;
	st.truncated      = !closed;
	finish_job(q);
}

// The score is there: whose turn it is at the codes, and which places are to be measured.
void Runner::codes_cast(Seq & q)
{
	JobState & js = (*states)[q.job];
	if ((!codes_want_ace(js.req) && js.req.cast.semantic.empty()) || !js.runaway.trigger.empty())
	{
		return;
	}
	if (codes_want_ace(js.req) && writers_want_map(js.writers, lyric_sections(js.words)))
	{
		const double      t0 = now_seconds();
		ScoreMap          map;
		const std::string why = score_map_now(q, map);
		status_clear();
		if (why.empty())
		{
			writers_map(js.writers, cursor->score(), cursor->notes(), map);
			printf("%sscore map: read in %.2f s for sections without a label\n", js.tag.c_str(), now_seconds() - t0);
		} else {
			fprintf(stderr, "%swarning: \"writers\": sections without a label cannot be looked up by their words: %s\n", js.tag.c_str(), why.c_str());
		}
	}
	js.codes = code_turns(js.writers.entries, js.writers.cast, score_end(js.abc_text));
	std::string by_clock;      // the places that cannot be measured
	for (size_t i = 1; i < js.codes.size(); i++)
	{
		// The cuts of a guided song's branches are at the frames they are at.
		CodeTurn & turn = js.codes[i];
		if (turn.clock < 0 || std::string(turn.by) != "clock")
		{
			continue;
		}
		turn.limit = turn.clock + CODES_LOOK_LIMIT;
		if (cursor != nullptr && !is_guided(js.req))
		{
			turn.look = turn.clock + CODES_LOOK;
		} else {
			by_clock += (by_clock.empty() ? "" : ", ") + turn.name();
		}
	}
	if (!by_clock.empty())
	{
		status_clear();
		fprintf(stderr, "%swarning: \"writers\": the codes change hands by the score's clock, which players run ahead of, "
		        "at %s: %s. %s\n", js.tag.c_str(), by_clock.c_str(), cursor == nullptr ? "there is no cursor trace" : "the song is guided",
		        js.writers.cast.on ? "In a list of entries a \"frame\" can set the place" : "\"frame\" sets the place");
	}
}

// The score is written, `history` holds it: on to the semantic phase. `closed` says
// that its writer ended it, `unfed` which of its last tokens the slot has not read.
void Runner::score_done(Seq & q, bool closed, const std::vector<llama_token> & unfed)
{
	JobState & js = (*states)[q.job];
	GenStats & st = js.st_abc;
	if (js.is_template)      // written on in turns (continue_writers)
	{
		js.tpl.continued_tokens = (int) (q.history.size() - tokenize(vocab, js.tpl_text, "template score").size());
		js.tpl.sampled_tokens  += js.tpl.continued_tokens;
		js.tpl_text             = detokenize(vocab, q.history);
		st.truncated            = !closed;
		q.seg++;
		template_done(q);
		return;
	}

	st.seconds        = now_seconds() - q.t_phase0;
	st.content_tokens = (int) q.history.size();
	st.output_tokens  = st.content_tokens + (closed ? 1 : 0);
	st.output_tps     = st.seconds > 0 ? st.output_tokens / st.seconds : 0;
	st.truncated      = !closed;

	status_clear();
	printf("%sabc:      %d tokens in %.2f s = %.2f tok/s%s%s\n", js.tag.c_str(),
	       st.output_tokens, st.seconds, st.output_tps,
	       js.ace_seconds > 0 ? strf(", ACE Music's part %d in %.2f s", js.ace_tokens, js.ace_seconds).c_str() : "",
	       st.truncated ? " (TRUNCATED)" : "");

	js.abc_ids = q.history;
	for (size_t i = 0; i < js.abc_ids.size(); i++)
	{
		if (js.abc_ids[i] < 0 || js.abc_ids[i] >= EOD)
		{
			die("%sabc id %d at %zu leaves the ordinary text vocabulary",
			    js.tag.c_str(), (int) js.abc_ids[i], i);
		}
	}
	js.abc_text      = detokenize(vocab, js.abc_ids);
	js.have_abc_text = true;
	js.header_ok     = header_check(js.abc_text, js.tag);
	if (js.req.has_tempo && js.abc_text.find(strf("\nQ:1/4=%g\n", js.req.score_tempo)) == std::string::npos)
	{
		status_clear();
		fprintf(stderr, "%swarning: the score has no Q:1/4=%g line: it ended before its header "
		        "was written, or there was no room to force it\n", js.tag.c_str(),
		        js.req.score_tempo);
	}
	if (!js.req.score_key.empty() && js.abc_text.find("\nK:" + js.req.score_key + "\n") == std::string::npos)
	{
		status_clear();
		fprintf(stderr, "%swarning: the score has no K:%s line: it ended before its header "
		        "was written, or there was no room to force it\n", js.tag.c_str(),
		        js.req.score_key.c_str());
	}

	if (js.req.has_writers)
	{
		codes_cast(q);
		ace_done(js);
	}

	js.prefix_sem = semantic_prefix(js.prefix_abc, js.abc_ids);
	if ((int) js.prefix_sem.size() + s_sem.max_tokens > (int) n_ctx_seq)
	{
		die("%ssemantic prefix %zu + max_tokens %d exceeds the allocated %u-token context",
		    js.tag.c_str(), js.prefix_sem.size(), s_sem.max_tokens, n_ctx_seq);
	}

	// The labels this score turned out to hold become the guidance plan, with a
	// frame each (SPEC_SECTIONS §4).
	if (!js.sections.empty())
	{
		sections_compile(js);
	}

	if (!js.runaway.trigger.empty())
	{
		q.history.clear();
		finish_job(q);
		return;
	}

	q.phase    = PHASE_SEM;
	q.history.clear();
	q.step     = 0;
	q.rng.seed(js.req.seed);
	q.t_phase0 = now_seconds();

	// The cache already holds prefix_abc plus every abc id that was decoded, so the
	// bridge is `unfed` and two tokens. Its own decode call, not the lockstep batch: §4.4.
	//
	// Unless a section cut re-prefilled the slot under other tags: what it holds
	// is then that entry's prefix and not this request's, and the semantic phase
	// starts from the request's own style either way (SPEC_SECTIONS §3). That is
	// a clear and a whole prefill — the hand-over a template makes.
	std::vector<llama_token> bridge;
	if (q.sec_cuts > 0)
	{
		llama_memory_seq_rm(mem, q.slot, -1, -1);
		const llama_pos held = llama_memory_seq_pos_max(mem, q.slot);
		if (held != -1)
		{
			die("%sslot %d still holds %d tokens after the score phase cleared it",
			    js.tag.c_str(), q.slot, (int) held + 1);
		}
		q.pos  = 0;
		bridge = js.prefix_sem;
	} else {
		bridge = unfed;
		bridge.push_back(ABC_END);
		bridge.push_back(MUSIC_START);
	}

	js.st_sem.prefix_tokens = (int) js.prefix_sem.size();
	score_map_test(q);

	// Whatever step 0 is guided against goes in before the bridge, so that the
	// primary's decode is the last one and its logits are live (§4.3). A
	// cfg_score branch takes the same bridge, or is dropped (SPEC_NEGATIVE §8.2).
	score_close(q, bridge);
	guidance_enter(q);
	if (!js.codes.empty() && js.codes[0].ace)
	{
		ace_codes(q, bridge);
		return;
	}
	feed(q, bridge, js.prefix_sem.size(), "semantic");
}

// Decodes `tokens` into this slot in its own call(s) and checks that the cache
// then holds exactly `expect_pos` of them. Nothing is sampled: the caller either
// wants the logits (feed) or is forcing score text in (give, rollback_hole).
void Runner::feed_tokens(Seq & q, const std::vector<llama_token> & tokens, size_t expect_pos,
	const char * what)
{
	if (tokens.empty())
	{
		die("%s: nothing to feed into slot %d", what, q.slot);
	}
	q.i_batch  = decode_feed(ctx, batch, tokens, q.slot, q.pos, what);
	q.last_fed = tokens.back();
	decodes++;

	// The KV cache must agree with the prefix the artifacts record: a phase that
	// was truncated used to leave the cache one token short here.
	const llama_pos have = llama_memory_seq_pos_max(mem, q.slot) + 1;
	if ((size_t) have != expect_pos)
	{
		die("%s%s prefill left %d tokens in slot %d, the prefix is %zu — "
		    "the cache and prefix.npy disagree",
		    (*states)[q.job].tag.c_str(), what, (int) have, q.slot, expect_pos);
	}
}

void Runner::feed(Seq & q, const std::vector<llama_token> & tokens, size_t expect_pos,
	const char * what)
{
	JobState & js = (*states)[q.job];
	// The semantic phase extracts the head's target features from its first
	// decode on, the prefix included: that is where the MUSIC_START row comes
	// from (SPEC_DRAFT §3.2). Off again in finish_job.
	const bool primed = draft != nullptr && !dp.extract_only && q.phase == PHASE_SEM;
	if (primed)
	{
		eagle3_extract(*draft, true);
	}
	feed_tokens(q, tokens, expect_pos, what);
	if (primed)
	{
		draft_prime(q);
	}

	GenStats & st = q.phase == PHASE_ABC ? js.st_abc : js.st_sem;
	st.prefill_seconds = now_seconds() - q.t_phase0;
	draw(q);
}

// Samples and applies the token after whatever was fed last. Immediately: the
// next llama_decode from any slot overwrites this buffer. The branches were
// prefilled before that feed, so their rows are in hand (SPEC_GUIDANCE §4.3).
void Runner::draw(Seq & q)
{
	const float *     primary = llama_get_logits_ith(ctx, q.i_batch);
	const llama_token token   = sample(q, blend_row(q, primary));
	if (q.traced)
	{
		trace_step(q, primary, token);
	}
	apply(q, token);
}

// One forced stretch of score: tokenized, decoded, and pushed into `history` so
// the repetition-penalty window sees it as if the model had written it. The kind
// separates a given line (which reaches score.abc) from a primer line (which
// does not) and from the out-of-order feed of a chords directive (which is
// rolled back, so it counts for nothing) — the text itself is appended by the
// caller that knows which.
void Runner::give(Seq & q, const std::string & text, GiveKind kind, const char * what)
{
	JobState &                     js  = (*states)[q.job];
	const std::vector<llama_token> ids = tokenize(vocab, text, what);

	// Unreachable once the two guards below hold — the given text is counted
	// exactly at sizing time and a hole is stopped before it eats the room the
	// rest of the template needs. It is the backstop that turns a sizing bug
	// into a message instead of a -1 from llama_decode.
	if ((size_t) q.pos + ids.size() > (size_t) n_ctx_seq)
	{
		die("%sthe template's %s needs %zu of the %u tokens this slot has — the "
		    "context estimate was wrong, please report the template",
		    js.tag.c_str(), what, (size_t) q.pos + ids.size(), n_ctx_seq);
	}

	q.history.insert(q.history.end(), ids.begin(), ids.end());
	if (kind == GIVE_SCORE)
	{
		js.tpl.given_tokens += (int) ids.size();
		js.emitted          += ids.size();
	} else if (kind == GIVE_PRIMER) {
		js.tpl.primer_tokens += (int) ids.size();
	}
	feed_tokens(q, ids, (size_t) q.pos + ids.size(), what);
}

// Is there room in the slot for `extra` more tokens of this hole, plus every
// given and primer segment still to be fed and a rest-fill for every hole after
// this one? The abc phase runs in the slot; the guard is what keeps a hole that
// writes until its budget stops it from starving the template behind it.
bool Runner::abc_fits(const Seq & q, size_t extra) const
{
	const JobState & js = (*states)[q.job];
	return (size_t) q.pos + extra + (size_t) js.tail_fed[q.seg + 1] +
	       (size_t) TEMPLATE_REST_TOKENS * js.tail_holes[q.seg + 1] <= (size_t) n_ctx_seq;
}

// The same question for the phase after it: the semantic prefill is the emitted
// score re-tokenized, and it has to leave max_tokens of codec behind it. Without
// this, a template that writes more than the sizing estimate expected reaches
// template_done and dies there — taking the whole batch with it.
bool Runner::sem_fits(const Seq & q, size_t extra) const
{
	const JobState & js   = (*states)[q.job];
	// A chords directive's own three lines are not in `emitted` yet: they reach
	// the score only once the line is written and they are fed in order.
	const size_t     own  = q.seg < js.segs.size() && js.segs[q.seg].kind == TPL_CHORDS
	                        ? (size_t) (js.tail_given[q.seg] - js.tail_given[q.seg + 1]) : 0;
	const size_t     need = js.prefix_abc.size() + js.emitted + extra + own +
	                        (size_t) js.tail_given[q.seg + 1] +
	                        (size_t) TEMPLATE_REST_TOKENS * js.tail_holes[q.seg + 1] +
	                        2 + (size_t) s_sem.max_tokens + (size_t) TEMPLATE_SEAM_MARGIN;
	return need <= (size_t) n_ctx_seq;
}

// Feeds given and primer segments until a hole opens or the template runs out.
// A hole's first token is sampled from the logits of whatever was fed last,
// which is why the feeds happen here and not in the lockstep batch.
void Runner::template_step(Seq & q)
{
	JobState & js = (*states)[q.job];
	while (q.seg < js.segs.size())
	{
		const TplSeg & seg = js.segs[q.seg];
		if (seg.kind == TPL_HOLE)
		{
			open_hole(q);
			return;
		}
		if (seg.kind == TPL_CONTINUE)
		{
			start_continue(q);
			return;
		}
		if (seg.kind == TPL_CHORDS)
		{
			open_chords(q);
			return;
		}
		q.seg++;
		const bool        emit = seg.kind == TPL_GIVEN;
		const std::string text = q.carry + seg.text;
		q.carry.clear();
		if (emit)
		{
			js.tpl_text += seg.text;
		}
		give(q, text, emit ? GIVE_SCORE : GIVE_PRIMER, emit ? "given segment" : "primer segment");
	}
	template_done(q);
}

void Runner::open_hole(Seq & q)
{
	JobState & js = (*states)[q.job];

	// The tail of the line the previous hole closed with: its text is already in
	// score.abc, but the cache has not seen it (§3 — the closing token is never
	// fed as sampled), so it goes in now, re-tokenized.
	if (!q.carry.empty())
	{
		const std::string text = q.carry;
		q.carry.clear();
		give(q, text, GIVE_SCORE, "hole tail");
	}

	q.in_hole   = true;
	q.attempt   = 1;
	q.hole_pos  = q.pos;
	q.hole_hist = q.history.size();
	q.hole_step = q.step;
	q.hole_prev = q.last_fed;
	q.hole_ids.clear();
	js.tpl.holes++;

	if (q.tpl_full)
	{
		rest_fill(q);
		return;
	}
	template_token(q, sample(q, llama_get_logits_ith(ctx, q.i_batch)));
}

// %%yue2-chords: the line the model writes here sits *above* the one it is
// written from. The slot is checkpointed, the two lines below the directive are
// fed, then the voice header above it and an opening double quote; from there
// the line is sampled exactly as a hole's is. Whatever it comes to, accepted or
// rest-filled, the out-of-order feed is undone and the three lines are fed in
// template order — finish_chords (SPEC_TEMPLATE §3).
void Runner::open_chords(Seq & q)
{
	JobState &     js  = (*states)[q.job];
	const TplSeg & seg = js.segs[q.seg];

	// As open_hole: the head of the last hole's closing token is score text the
	// cache has not seen yet. It goes in before the checkpoint.
	if (!q.carry.empty())
	{
		const std::string text = q.carry;
		q.carry.clear();
		give(q, text, GIVE_SCORE, "hole tail");
	}

	q.chk_pos  = q.pos;
	q.chk_hist = q.history.size();
	q.chk_step = q.step;
	js.tpl.holes++;
	js.tpl.chord_lines++;

	if (q.tpl_full)
	{
		rest_fill(q);
		return;
	}

	give(q, seg.text, GIVE_SCRATCH, "chords lookahead");
	give(q, seg.head, GIVE_SCRATCH, "chords voice");
	give(q, "\"", GIVE_SCRATCH, "chords quote");

	q.in_hole   = true;
	q.attempt   = 1;
	q.hole_pos  = q.pos;
	q.hole_hist = q.history.size();
	q.hole_step = q.step;
	q.hole_prev = q.last_fed;
	q.hole_ids.clear();

	template_token(q, sample(q, llama_get_logits_ith(ctx, q.i_batch)));
}

// The end of a chords directive, from either side: the accepted line or the
// rest-fill. Everything the out-of-order feed put in the slot goes back, and the
// header, the line and the two lines below it are fed in the order the score
// holds them — so the cache and `history` end up as if the model had written the
// line where it stands. `step` is the caller's business: an accepted line spent
// its draws, a rest-fill spent none.
void Runner::finish_chords(Seq & q, const std::string & line)
{
	JobState &        js   = (*states)[q.job];
	const TplSeg &    seg  = js.segs[q.seg];
	const std::string text = seg.head + line + seg.text;

	llama_memory_seq_rm(mem, q.slot, q.chk_pos, -1);
	q.pos = q.chk_pos;
	q.history.resize(q.chk_hist);
	q.hole_ids.clear();
	q.in_hole = false;
	q.seg++;

	js.tpl_text += text;
	give(q, text, GIVE_SCORE, "chords segment");
	template_step(q);
}

// One token sampled inside a hole. The hole closes on the first `\n`; the token
// that carries it is never fed as sampled, so the part of it before the newline
// rides along with the next segment instead (§3).
void Runner::template_token(Seq & q, llama_token token)
{
	JobState &     js  = (*states)[q.job];
	const TplSeg & seg = js.segs[q.seg];

	js.tpl.sampled_tokens++;
	q.step++;

	// --max-abc caps the job's *sampled* tokens — every draw, the ones a rolled
	// back attempt spent included. `q.step` is restored by a rollback and is the
	// wrong counter for it; `tpl.sampled_tokens` only ever grows.
	if (js.tpl.sampled_tokens >= s_abc.max_tokens)
	{
		q.tpl_full = true;
	}

	// ABC_END is masked for the whole hole, so it can only arrive from a sampler
	// that was told otherwise. Treated as a failed attempt rather than trusted.
	if (token == ABC_END)
	{
		fail_hole(q, "ended the score");
		return;
	}

	q.hole_ids.push_back(token);
	const std::string full = detokenize(vocab, q.hole_ids);
	const size_t      nl   = full.find('\n');
	if (nl == std::string::npos)
	{
		if ((int) q.hole_ids.size() >= js.budget[q.seg])
		{
			fail_hole(q, strf("ran past its %d-token budget", js.budget[q.seg]));
			return;
		}
		if (q.tpl_full)
		{
			fail_hole(q, "the job's sampled-token cap is spent");
			return;
		}
		// One more sampled token is one more cell, and one more token of the
		// score the semantic phase has to prefill. Either ceiling closes the hole
		// and rest-fills it rather than failing a decode or dying in
		// template_done (SPEC_TEMPLATE §3).
		if (!abc_fits(q, q.hole_ids.size() + 1))
		{
			fail_hole(q, "ran the slot out of context");
			return;
		}
		if (!sem_fits(q, q.hole_ids.size() + 1))
		{
			fail_hole(q, "would leave the semantic phase no room");
			return;
		}
		q.history.push_back(token);
		q.next = token;
		return;
	}

	// The accepted line is what was decoded plus the closing token's head, which
	// is re-tokenized into the next feed — one token, near enough for the check.
	if (!sem_fits(q, q.hole_ids.size() + 1))
	{
		fail_hole(q, "would leave the semantic phase no room");
		return;
	}

	q.hole_ids.pop_back();
	const std::string prev = q.hole_ids.empty() ? std::string() : detokenize(vocab, q.hole_ids);
	// A chords line is sampled from an opening double quote that was fed, not
	// drawn: the quote is part of the line, not of what the cache has to undo.
	const std::string head = seg.kind == TPL_CHORDS ? std::string("\"") : std::string();
	const std::string line = head + full.substr(0, nl + 1);
	const std::string body = line.substr(0, line.size() - 1);

	if (!is_body_line(body))
	{
		fail_hole(q, "wrote a field or comment line, not a body line");
		return;
	}
	const BarCount bc = count_bars(body, seg.meter);
	if (bc.bars != seg.bars)
	{
		fail_hole(q, strf("got %d bars", bc.bars));
		return;
	}
	if (seg.kind == TPL_CHORDS)
	{
		// Rests carrying harmony, nothing else: at least one chord symbol, and
		// no note left once the chord symbols are out of the way (§2).
		if (body.find('"') == std::string::npos ||
		    body.find('"', body.find('"') + 1) == std::string::npos)
		{
			fail_hole(q, "wrote no chord symbol");
			return;
		}
		const std::string bare = strip_line(body);
		if (bare.find_first_of("ABCDEFGabcdefg") != std::string::npos)
		{
			fail_hole(q, "wrote notes, not a line of rests with chord symbols");
			return;
		}
		js.tpl.offlength_bars += bc.offlength;
		finish_chords(q, line);
		return;
	}

	js.tpl.offlength_bars += bc.offlength;
	js.tpl_text           += line;
	js.emitted            += q.hole_ids.size();   // the carry is counted by give()
	q.carry   = line.substr(prev.size());
	q.in_hole = false;
	q.seg++;
	template_step(q);
}

void Runner::fail_hole(Seq & q, const std::string & why)
{
	JobState &     js  = (*states)[q.job];
	const TplSeg & seg = js.segs[q.seg];

	status_clear();
	printf("%sabc: hole %d (bars=%d): attempt %d, %s\n", js.tag.c_str(),
	       js.tpl.holes, seg.bars, q.attempt, why.c_str());

	if (q.attempt >= TEMPLATE_ATTEMPTS || q.tpl_full)
	{
		rest_fill(q);
		return;
	}
	js.tpl.retries++;
	q.attempt++;
	rollback_hole(q);
	template_token(q, sample(q, llama_get_logits_ith(ctx, q.i_batch)));
}

// Undoes an attempt: the slot's cells, position, history and step go back to
// where the hole started. The RNG is deliberately *not* restored, so the retry
// draws differently. The logits the next attempt samples from are gone with the
// cells, so the token before the hole is decoded a second time (§3).
void Runner::rollback_hole(Seq & q)
{
	llama_memory_seq_rm(mem, q.slot, q.hole_pos - 1, -1);
	q.pos  = q.hole_pos - 1;
	q.step = q.hole_step;
	q.history.resize(q.hole_hist);
	q.hole_ids.clear();

	const std::vector<llama_token> one(1, q.hole_prev);
	feed_tokens(q, one, (size_t) q.hole_pos, "hole rollback");
}

// The fallback after the last attempt: N bars of rest, fed as a given line.
void Runner::rest_fill(Seq & q)
{
	JobState &     js  = (*states)[q.job];
	const TplSeg & seg = js.segs[q.seg];

	js.tpl.rest_filled++;
	status_clear();
	printf("%sabc: hole %d (bars=%d): filled with rests\n", js.tag.c_str(),
	       js.tpl.holes, seg.bars);

	// Only here: the phase really did lose a line to `--max-abc`. A cap that
	// lands on the closing token of the last hole costs the score nothing.
	if (q.tpl_full)
	{
		js.st_abc.truncated = true;
	}

	const std::string fill = seg.bars == 1 ? std::string("Z|\n") : strf("Z%d|\n", seg.bars);
	if (seg.kind == TPL_CHORDS)
	{
		// The whole out-of-order feed goes back, not just the attempt, and the
		// rests go in where the directive stood — with no chord symbol: four
		// attempts at the harmony is where the model's opinion of it ends (§2).
		q.step = q.chk_step;
		finish_chords(q, fill);
		return;
	}

	// Nothing to undo when the hole failed on its very first token, or when the
	// sampled-token cap closed it before it opened — but `step` is restored
	// either way, since a rest-fill spends none of the phase's draws.
	if (!q.hole_ids.empty() || q.pos != q.hole_pos)
	{
		rollback_hole(q);
	}
	q.step = q.hole_step;
	js.tpl_text += fill;
	q.in_hole    = false;
	q.seg++;
	give(q, fill, GIVE_SCORE, "rest fill");
	template_step(q);
}

// %%yue2-continue: the template's last segment. What was given so far is the
// score's beginning and the model writes the rest as a plain score phase would
// — no line checks, ABC_END allowed — so a caller can hand in the opening of a
// score, well-formed or not, and read what the model makes of it (§3).
void Runner::start_continue(Seq & q)
{
	// As open_hole: the head of the last hole's closing token is score text the
	// cache has not seen yet.
	if (!q.carry.empty())
	{
		const std::string text = q.carry;
		q.carry.clear();
		give(q, text, GIVE_SCORE, "hole tail");
	}

	if ((*states)[q.job].req.writers_score)
	{
		continue_writers(q);
		return;
	}

	// q.seg stays on the continue segment: abc_fits / sem_fits read the suffix
	// sums at q.seg + 1, which is the end of the template (nothing left to feed).
	q.tpl_cont = true;
	q.hole_ids.clear();
	if (q.tpl_full || q.step >= s_abc.max_tokens)
	{
		finish_continue(q, "the job's sampled-token cap is spent");
		return;
	}
	continue_token(q, sample(q, llama_get_logits_ith(ctx, q.i_batch)));
}

// The same with a "score" in "writers": a plain score phase in turns goes on from the text so far, which the slot
// reads anew without what the holes left there. score_done brings it back to template_done.
void Runner::continue_writers(Seq & q)
{
	JobState & js = (*states)[q.job];
	llama_memory_seq_rm(mem, q.slot, -1, -1);
	q.pos     = 0;
	q.history = tokenize(vocab, js.tpl_text, "template score");
	q.step    = (int) q.history.size();
	js.ace_bars = vocal_bars(js.tpl_text).bars;      // not YuE2's own, for the runaway stop
	writers_given(js.writers, js.tpl_text);
	if (js.writers.ace())
	{
		ace_turn(q);
		return;
	}
	const std::vector<llama_token> song = score_tokens(q);
	feed(q, song, song.size(), "abc");
}

// The prefix of the score phase and the score so far.
std::vector<llama_token> Runner::score_tokens(const Seq & q) const
{
	std::vector<llama_token> out = (*states)[q.job].prefix_abc;
	out.insert(out.end(), q.history.begin(), q.history.end());
	return out;
}

void Runner::continue_token(Seq & q, llama_token token)
{
	JobState & js = (*states)[q.job];

	if (token == ABC_END)
	{
		finish_continue(q, nullptr);
		return;
	}
	js.tpl.sampled_tokens++;
	q.step++;
	q.hole_ids.push_back(token);
	q.history.push_back(token);

	if (runaway(q, token))
	{
		finish_continue(q, "runaway score");
		return;
	}
	if (q.step >= s_abc.max_tokens)
	{
		finish_continue(q, "the job's sampled-token cap is spent");
		return;
	}
	if (!abc_fits(q, q.hole_ids.size() + 1))
	{
		finish_continue(q, "the slot is out of context");
		return;
	}
	if (!sem_fits(q, q.hole_ids.size() + 1))
	{
		finish_continue(q, "the semantic phase would have no room");
		return;
	}
	q.next = token;
}

// The free tail is over: it becomes the end of the emitted score and the job
// goes on exactly as a template that ran out of segments (template_done).
void Runner::finish_continue(Seq & q, const char * stopped_by)
{
	JobState & js = (*states)[q.job];

	const std::string text = q.hole_ids.empty() ? std::string() : detokenize(vocab, q.hole_ids);
	js.tpl_text            += text;
	js.emitted             += q.hole_ids.size();
	js.tpl.continued_tokens = (int) q.hole_ids.size();
	if (stopped_by != nullptr)
	{
		js.st_abc.truncated = true;
		status_clear();
		printf("%sabc: continue: stopped after %zu tokens, %s\n", js.tag.c_str(),
		       q.hole_ids.size(), stopped_by);
	}
	q.hole_ids.clear();
	q.tpl_cont = false;
	q.seg++;
	template_done(q);
}

// The abc phase of a template job ends when the template runs out. The emitted
// score is re-tokenized in one go — BPE merges across the segment seams differ
// from the per-segment ids — and prefilled into a *cleared* slot, exactly as an
// external "abc" would be. That is what lets the primer be dropped (§3).
void Runner::template_done(Seq & q)
{
	JobState & js = (*states)[q.job];
	GenStats & st = js.st_abc;

	js.abc_ids = tokenize(vocab, js.tpl_text, "template score");
	for (size_t i = 0; i < js.abc_ids.size(); i++)
	{
		if (js.abc_ids[i] < 0 || js.abc_ids[i] >= EOD)
		{
			die("%sabc id %d at %zu leaves the ordinary text vocabulary",
			    js.tag.c_str(), (int) js.abc_ids[i], i);
		}
	}
	js.abc_text      = js.tpl_text;
	js.have_abc_text = true;
	js.header_ok     = header_check(js.abc_text, js.tag);

	// From here the request *is* a plain external-"abc" request for the score the
	// holes produced, and that is what request.json and plan.json record. Nothing
	// downstream reads `has_abc` any more — validation and the phase choice both
	// happened before the decode — so this only changes what is written.
	js.req.has_abc = true;
	js.req.abc     = js.tpl_text;

	st.seconds        = now_seconds() - q.t_phase0;
	st.content_tokens = (int) js.abc_ids.size();
	st.output_tokens  = st.content_tokens + 1;
	st.output_tps     = st.seconds > 0 ? st.output_tokens / st.seconds : 0;

	status_clear();
	printf("%sabc:      %d tokens in %.2f s = %.2f tok/s%s\n", js.tag.c_str(),
	       st.output_tokens, st.seconds, st.output_tps, st.truncated ? " (TRUNCATED)" : "");
	printf("%sabc: template: %d holes, %d sampled tokens, %d retries, %d rest-filled, "
	       "%d given + %d primer tokens, %d off-length bars, %d continued, %d chord lines\n",
	       js.tag.c_str(),
	       js.tpl.holes, js.tpl.sampled_tokens, js.tpl.retries, js.tpl.rest_filled,
	       js.tpl.given_tokens, js.tpl.primer_tokens, js.tpl.offlength_bars,
	       js.tpl.continued_tokens, js.tpl.chord_lines);

	js.prefix_sem = semantic_prefix(js.prefix_abc, js.abc_ids);
	if ((int) js.prefix_sem.size() + s_sem.max_tokens > (int) n_ctx_seq)
	{
		die("%ssemantic prefix %zu + max_tokens %d exceeds the allocated %u-token context",
		    js.tag.c_str(), js.prefix_sem.size(), s_sem.max_tokens, n_ctx_seq);
	}

	if (!js.runaway.trigger.empty())
	{
		q.history.clear();
		finish_job(q);
		return;
	}

	llama_memory_seq_rm(mem, q.slot, -1, -1);
	const llama_pos held = llama_memory_seq_pos_max(mem, q.slot);
	if (held != -1)
	{
		die("slot %d still holds %d tokens after the template phase cleared it",
		    q.slot, (int) held + 1);
	}

	q.pos      = 0;
	q.phase    = PHASE_SEM;
	q.history.clear();
	q.step     = 0;
	q.rng.seed(js.req.seed);
	q.t_phase0 = now_seconds();

	given_score_enter(q);
}

void Runner::enter(Seq & q, int job)
{
	JobState & js = (*states)[job];

	// A guided job before this one moved the primary between streams; every one
	// of them was cleared when it finished, and this one starts at home again.
	q.slot = q.home;

	const llama_pos held = llama_memory_seq_pos_max(mem, q.slot);
	if (held != -1)
	{
		die("slot %d still holds %d tokens before job %d enters it",
		    q.slot, (int) held + 1, job + 1);
	}

	q.job      = job;
	q.guided   = false;
	q.phase    = js.do_abc ? PHASE_ABC : PHASE_SEM;
	q.history.clear();
	q.step     = 0;
	q.rng.seed(js.req.seed);
	q.pos      = 0;
	q.i_batch  = -1;
	q.t_phase0 = now_seconds();
	q.seg      = 0;
	q.in_hole  = false;
	q.tpl_cont = false;
	q.tpl_full = false;
	q.hole_ids.clear();
	q.carry.clear();
	q.clock    = ScoreClock();
	q.line_ids.clear();
	q.line_pre.clear();
	q.sec_next = 0;
	q.sec_cuts = 0;
	q.header   = HeaderWatch();
	active++;

	// --draft-extract-only: the extraction priced over both phases (§6.1).
	if (draft != nullptr && dp.extract_only)
	{
		eagle3_extract(*draft, true);
	}

	if (js.do_abc)
	{
		// Unreachable: "semantic_keep" needs an "abc", which clears do_abc, or a template
		// (§2). The backstop is here because the keep
		// would otherwise be dropped in silence while plan.json still claimed it.
		if (!js.keep_codes.empty() && !js.is_template)
		{
			die("%skept codes belong to a score this job is about to write itself",
			    js.tag.c_str());
		}
		js.st_abc.prefix_tokens = (int) js.prefix_abc.size();
		if (js.req.has_writers)
		{
			js.writers = writers_start(js.req.writers, js.req.cast);
		}
		if (js.is_template)
		{
			// The prefix is fed but nothing is sampled from it: the template says
			// what comes next, and it is usually a given line (SPEC_TEMPLATE §3).
			feed_tokens(q, js.prefix_abc, js.prefix_abc.size(), "abc");
			js.st_abc.prefill_seconds = now_seconds() - q.t_phase0;
			template_step(q);
			return;
		}
		// A cfg_score job's negative goes in first, so the primary's decode is
		// the last one and its logits are live (SPEC_NEGATIVE §8.2).
		score_enter(q);
		if (js.writers.ace())
		{
			ace_turn(q);
			return;
		}
		feed(q, js.prefix_abc, js.prefix_abc.size(), "abc");
		return;
	}
	if (js.req.cot == "off")
	{
		status_clear();
		printf("%sabc:      skipped (cot=off)\n", js.tag.c_str());
	} else {
		status_clear();
		printf("%sabc:      %zu externally provided tokens\n", js.tag.c_str(), js.abc_ids.size());
	}
	given_score_enter(q);
}

// The semantic phase of a song whose score is there whole, given or by a template: the slot is empty.
void Runner::given_score_enter(Seq & q)
{
	JobState & js = (*states)[q.job];
	js.st_sem.prefix_tokens = (int) js.prefix_sem.size();
	score_map_test(q);
	if (js.keep_codes.empty())
	{
		guidance_enter(q);
	}
	if (js.req.has_writers)
	{
		if (!js.req.writers_score)
		{
			// Read as if YuE2 had written it, then nobody has.
			js.writers = writers_start(js.req.writers, js.req.cast);
			writers_read(js.writers, js.abc_text + "\n");
			js.writers.turns.clear();
		}
		codes_cast(q);
		if (!js.keep_codes.empty())
		{
			keep_turns(q);
		}
		ace_done(js);
		if (!js.codes.empty() && js.codes[0].ace)
		{
			ace_codes(q, js.prefix_sem);
			return;
		}
	}
	if (!js.keep_codes.empty())
	{
		keep_enter(q);
		return;
	}
	feed(q, js.prefix_sem, js.prefix_sem.size(), "semantic");
}

// Whose turn it is behind the kept codes. Players run ahead of the score's clock, so the score cursor reads
// the kept codes for the sections that have begun in them. When ACE goes on, they are in `history` afterwards as if
// they had been drawn, and the slot is empty: YuE2 reads the song when its turn comes.
void Runner::keep_turns(Seq & q)
{
	JobState & js     = (*states)[q.job];
	const int  frames = (int) js.keep_codes.size();
	if (js.codes.empty())
	{
		return;
	}
	q.history.clear();
	for (const int32_t code : js.keep_codes)
	{
		q.history.push_back((llama_token) code + CODEC_OFFSET);
	}
	if (std::any_of(js.codes.begin(), js.codes.end(), [](const CodeTurn & t) { return t.look >= 0; }))
	{
		std::vector<float> rows;
		const std::string  why = cursor_replay(q, rows);
		llama_memory_seq_rm(mem, q.slot, -1, -1);
		q.pos = 0;
		if (!why.empty())
		{
			status_clear();
			fprintf(stderr, "%swarning: \"writers\": whose section the kept codes end in is by the score's clock: %s\n", js.tag.c_str(), why.c_str());
		}
		for (size_t i = 1, from = 0; i < js.codes.size(); i++)
		{
			CodeTurn & turn = js.codes[i];
			if (turn.look < 0)
			{
				continue;
			}
			const WriterEntry & e     = js.writers.entries[(size_t) turn.entry];
			const int           found = why.empty() ? entry_frame(rows, cursor->score(), cursor->notes(), e, (int) from) : -1;
			if (found >= 0)
			{
				turn.by    = "cursor";
				turn.heard = found;
				turn.first = std::max(found - e.lead, js.codes[i - 1].first + 1);
				turn.look  = -1;
				from       = (size_t) found;
				if (js.writers.cast.on)
				{
					code_turns_drift(js.codes, js.writers.entries, i);
				}
			} else if (!why.empty() && turn.first <= frames) {
				turn.look = -1;
			}
		}
	}
	code_turns_keep(js.codes, js.writers.entries, frames);
	if (!js.codes[0].ace)
	{
		q.history.clear();      // keep_enter's to fill
		return;
	}
	q.step = frames;
	status_clear();
	printf("%skeep: %d frames from %s, ACE Music plays on from there\n", js.tag.c_str(), frames, js.keep_name.c_str());
}

// SPEC_KEEP §3: steps 0 .. N-1 are not sampled. The slot is prefilled with the
// semantic prefix and every kept code but the last, which is left pending in
// `q.next` — exactly the state a sampled step leaves behind, so the lockstep
// batch feeds it to the primary and to every branch at once and the first row
// it yields is step N's. No row is read here, so the rng makes no draw for a
// kept step; the penalty window is `history`, which holds the kept codes as if
// they had been drawn.
void Runner::keep_enter(Seq & q)
{
	JobState &   js = (*states)[q.job];
	const double t0 = now_seconds();

	q.history.clear();
	q.history.reserve(js.keep_codes.size());
	std::vector<llama_token> tokens = js.prefix_sem;
	for (size_t i = 0; i < js.keep_codes.size(); i++)
	{
		const llama_token id = (llama_token) js.keep_codes[i] + CODEC_OFFSET;
		q.history.push_back(id);
		if (i + 1 < js.keep_codes.size())
		{
			tokens.push_back(id);
		}
	}
	// One call, chunked by the batch size like any long prefix (decode_feed).
	feed_tokens(q, tokens, tokens.size(), "semantic");
	q.step = (int) js.keep_codes.size();
	q.next = q.history.back();

	js.keep_seconds           = now_seconds() - t0;
	js.st_sem.prefill_seconds = now_seconds() - q.t_phase0;
	status_clear();
	printf("%skeep: %d frames from %s prefilled (%zu + %d tokens, %.2f s)\n",
	       js.tag.c_str(), q.step, js.keep_name.c_str(), js.prefix_sem.size(), q.step,
	       js.keep_seconds);

	// After the primary, not before it as an unkept song does: an entry at
	// frame N is a cut, and a cut relabels the sequence the song has been
	// decoding, which at this point is the one just prefilled (§3). Nothing is
	// sampled here, so the rows those prefills leave behind are stale by
	// design — run() re-fetches every live branch's row before it samples.
	guidance_enter(q);
}

// One abc token of a job that carries a "sections": the clock is fed whole
// lines, and a completed label line the next entry names is a cut (§3). `nth` is
// counted over every label line of that name, so the intro and interlude labels
// the planner inserts on its own are stepped over rather than counted. Without `cut`
// the line is only noted, and the caller makes the cut.
void Runner::sections_token(Seq & q, llama_token token, bool cut)
{
	JobState & js = (*states)[q.job];
	q.line_ids.push_back(token);

	// As the template's hole does it: the line is the detokenization of the ids
	// drawn since the last newline, plus whatever the token that closed it left
	// behind. One token can close a line and open the next.
	std::string text = q.line_pre + detokenize(vocab, q.line_ids);
	if (text.find('\n') == std::string::npos)
	{
		return;
	}
	for (size_t nl = text.find('\n'); nl != std::string::npos; nl = text.find('\n'))
	{
		const std::string name = clock_line(q.clock, text.substr(0, nl));
		text.erase(0, nl + 1);
		if (q.sec_next >= js.sections.size() || name != js.sections[q.sec_next].section ||
		    q.clock.seen[name] != js.sections[q.sec_next].nth)
		{
			continue;
		}
		SectionEntry & s = js.sections[q.sec_next];
		s.found   = true;
		s.line    = q.clock.line;
		s.bar     = q.clock.bars;
		s.seconds = q.clock.seconds;
		q.sec_next++;
		if (cut)
		{
			sections_cut(q, q.sec_next - 1);
		}
	}
	q.line_ids.clear();
	q.line_pre = text;
}

// The cut of SPEC_SECTIONS §3: the score so far is re-prefilled under the
// entry's own tags and sampling goes on, so the label line was written under the
// old tags and everything after it under the new ones. The slot is cleared and
// refilled the way the template hand-over does it, and it keeps the invariant
// every prefill in this file keeps — prefix + `history` minus the token still
// pending in `q.next`. No RNG reset, no extra draw.
void Runner::sections_cut(Seq & q, size_t idx)
{
	JobState &           js = (*states)[q.job];
	const SectionEntry & s  = js.sections[idx];
	const double         t0 = now_seconds();

	std::vector<llama_token> feed = js.heads[idx];
	const size_t             head = feed.size();
	feed.insert(feed.end(), q.history.begin(), q.history.end() - 1);

	// Unreachable once the sizing guard holds: n_ctx_want is built on the longest
	// entry head plus the whole abc cap (§4.5). The backstop turns a sizing bug
	// into a message instead of a -1 from llama_decode.
	if (feed.size() + 1 > (size_t) n_ctx_seq)
	{
		die("%ssections: the cut at line %d needs %zu of the %u tokens this slot has",
		    js.tag.c_str(), s.line, feed.size() + 1, n_ctx_seq);
	}

	llama_memory_seq_rm(mem, q.slot, -1, -1);
	const llama_pos held = llama_memory_seq_pos_max(mem, q.slot);
	if (held != -1)
	{
		die("%ssections: slot %d still holds %d tokens after the cut cleared it",
		    js.tag.c_str(), q.slot, (int) held + 1);
	}
	q.pos = 0;
	feed_tokens(q, feed, feed.size(), "sections cut");

	q.sec_cuts++;
	js.sec_seconds += now_seconds() - t0;
	status_clear();
	printf("%sabc: line %d: %% %s %d (bar %d, %.2f s): the score goes on under its own "
	       "tags (%zu + %zu tokens, %.2f s)\n", js.tag.c_str(), s.line, s.section.c_str(),
	       s.nth, s.bar, s.seconds, head, feed.size() - head, now_seconds() - t0);
}

// ------------------------------------------------- ACE Music's turns ---

// The least room under the score's cap, and of ACE's own, that a turn of ACE's is begun
// with: a header or some bars of both voices have to fit.
static const int ACE_ROOM = 128;

// SPEC_ACE §3. The score so far crosses to ACE as text, ACE writes until a section
// line gives the score back or it ends, and what it wrote comes back as text: into
// `history` like a given line, and into the slot behind the last token drawn there.
// One song at a time, so nothing waits for this.
void Runner::ace_turn(Seq & q)
{
	const std::string err = (*states)[q.job].writers.ins ? ace_write_ins(q) : ace_write_turn(q);
	if (!err.empty())
	{
		fail_job(q, "ACE's turn at the score: " + err);
	}
}

// ACE's model and its plan for this song, for a score that begins with `opening`, when
// this is its first turn. "" or the error.
std::string Runner::ace_begin(JobState & js, const std::string & opening)
{
	if (ace != nullptr)
	{
		return "";
	}
	const double t0 = now_seconds();
	std::string  err;
	ace = ace_open(ace_model, ace_lora, ace_device, ace_gpu, true, err);
	if (ace == nullptr)
	{
		return err;
	}
	js.ace_stats["load_seconds"] = now_seconds() - t0;
	ace_frame_room = -1;
	AceJob job;
	err = ace_job(js.req, job);
	if (!err.empty())
	{
		return err;
	}
	job.opening = opening;
	if (const char * limit = getenv("YUE2_TEST_ACE_LIMIT"))
	{
		job.limit = atoi(limit);      // a score seldom reaches the real one
	}
	const std::string departs = ace_plan_departs(job);
	if (!departs.empty())
	{
		fprintf(stderr, "%swarning: ACE's \"plan\" has %s\n", js.tag.c_str(), departs.c_str());
	}
	return ace_plan(*ace, job);
}

// "" or the error, which leaves the song where it cannot go on.
std::string Runner::ace_write_turn(Seq & q)
{
	JobState &               js     = (*states)[q.job];
	const double             t0     = now_seconds();
	const std::string        before = detokenize(vocab, q.history);
	const WriterTurn         turn   = js.writers.turns.back();
	const std::string        from   = turn.section.empty() ? (js.writers.given > 0 ? "the end of the given opening" : "the start") : strf("%% %s %d", turn.section.c_str(), turn.nth);
	std::vector<llama_token> unfed  = q.pos == 0 ? score_tokens(q) : std::vector<llama_token>(1, q.next);

	// YuE2 writes this section itself: the slot and the pending token are as they were.
	auto refuse = [&](const char * why)
	{
		status_clear();
		fprintf(stderr, "%swarning: \"writers\": ACE Music does not write from %s, YuE2 goes on: %s\n",
		        js.tag.c_str(), from.c_str(), why);
		writers_refuse(js.writers, strf("ACE did not write: %s", why));
		if (q.pos == 0)
		{
			feed(q, unfed, unfed.size(), "abc");
		}
	};

	status_clear();
	if (js.ace_over)
	{
		refuse("it had no room left for the score");
		return "";
	}
	if (s_abc.max_tokens - (int) q.history.size() < ACE_ROOM)
	{
		refuse("too little room is left under the score's token limit");
		return "";
	}
	std::string err = ace_begin(js, before);
	if (!err.empty())
	{
		return err;
	}
	// Its score is the whole song's: what it lacks is what YuE2 wrote since.
	const std::string has = ace_text(*ace);
	if (before.compare(0, has.size(), has) != 0)
	{
		return "the score it holds is not the beginning of the song's";
	}
	const std::string lacks = before.substr(has.size());
	if (ace_room(*ace, lacks) < ACE_ROOM)
	{
		js.ace_over     = true;
		js.ace_seconds += now_seconds() - t0;
		if (!codes_want_ace(js.req)) { ace_free(js); }
		refuse("the score so far leaves it no room");
		return "";
	}
	err = ace_append(*ace, lacks);
	if (!err.empty())
	{
		return err;
	}

	// The token cap is the score's, counted in YuE2's tokens whoever writes.
	auto fits = [&](const std::string & part)
	{
		return (int) (q.history.size() + tokenize(vocab, part, "ACE's part of the score").size()) < s_abc.max_tokens;
	};
	const WriterTurns writers = js.writers;      // to go back to when lines are cut
	const HeaderWatch header  = q.header;
	const bool        force   = js.req.has_tempo || !js.req.score_key.empty();
	size_t            seen    = before.size();
	std::string       piece;      // the token's text, and
	size_t            cut = 0;    // where a forced header line cuts it
	AceStop           why = ACE_CLOSED;
	auto pause = [&](const std::string & score)
	{
		piece = score.substr(seen);
		seen  = score.size();
		if (force && q.header.state == HEADER_OPEN)
		{
			cut = header_scan(q.header, piece, js.req.has_tempo, !js.req.score_key.empty());
			if (q.header.cut != CUT_NONE)
			{
				return true;
			}
		}
		const bool back = writers_read(js.writers, piece);
		return back || (piece.find('\n') != std::string::npos && !fits(score.substr(before.size())));
	};
	for (;;)
	{
		err = ace_write(*ace, pause, why);
		if (!err.empty())
		{
			return err;
		}
		if (why != ACE_PAUSED || q.header.cut == CUT_NONE)
		{
			break;
		}
		// As header_token does it: the token goes, the line stands in its place.
		const ForcedLine line = forced_line(js.req, q.header.cut, piece, cut);
		err = ace_retake(*ace, piece.substr(0, cut) + line.text);
		if (!err.empty())
		{
			return err;
		}
		writers_read(js.writers, piece.substr(0, cut) + line.text);
		header_forced(q, line);
		seen = ace_text(*ace).size();
	}

	// Out of room, ACE's own or the cap's: only the whole bars stay. ACE has read
	// the lines that go, so this was its last turn.
	std::string part  = ace_text(*ace).substr(before.size());
	const bool  over  = !fits(part);
	const bool  spent = over || why == ACE_BUDGET;
	if (spent)
	{
		part = whole_bars(before, part);
		while (!fits(part))
		{
			part = whole_bars(before, drop_line(part));
		}
		js.writers  = writers;
		js.ace_over = true;
		writers_read(js.writers, part);
		if (!codes_want_ace(js.req)) { ace_free(js); }
	}
	js.ace_seconds += now_seconds() - t0;
	if (spent && part.empty())
	{
		q.header         = header;
		js.tempo_sampled = json();
		refuse("it ran out of room before its first bars were whole");
		return "";
	}
	const std::vector<llama_token> ids = tokenize(vocab, part, "ACE's part of the score");
	q.history.insert(q.history.end(), ids.begin(), ids.end());
	if (detokenize(vocab, q.history) != before + part)
	{
		return "its lines do not survive YuE2's tokenizer";
	}
	q.step        += (int) ids.size();
	js.ace_tokens += (int) ids.size();
	js.ace_bars    = vocal_bars(before + part).bars;

	// A section cut re-prefills all of the history but its last token, from an empty
	// slot: of several in ACE's lines only the last one leaves anything behind.
	const size_t sections = q.sec_next;
	for (size_t i = 0; i < ids.size() && !js.sections.empty(); i++)
	{
		sections_token(q, ids[i], false);
	}
	if (q.sec_next > sections)
	{
		sections_cut(q, q.sec_next - 1);
		unfed.assign(1, q.history.back());
	} else {
		unfed.insert(unfed.end(), ids.begin(), ids.end());
	}

	status_clear();
	printf("%sabc: ACE Music wrote from %s: %d lines, %zu tokens of YuE2's, %.1f s%s\n", js.tag.c_str(),
	       from.c_str(), (int) std::count(part.begin(), part.end(), '\n'), ids.size(), now_seconds() - t0,
	       over ? " (TRUNCATED)" : why == ACE_CLOSED ? ", and ended the score" : "");
	if (over || why == ACE_CLOSED)
	{
		score_done(q, !over, unfed);
		return "";
	}
	if (spent)
	{
		fprintf(stderr, "%swarning: \"writers\": ACE Music has no room left for the score, YuE2 goes on from line %d\n",
		        js.tag.c_str(), js.writers.clock.line + 1);
		writers_yield(js.writers);
	}
	feed_tokens(q, unfed, (size_t) q.pos + unfed.size(), "ACE's part of the score");
	draw(q);
	return "";
}

// The longest line of music ACE is let write in a block, in characters: some 40 bars.
static const size_t INS_MOST = 2048;

// SPEC_ACE §3a. A block of the Ins voice under a Vocal block of YuE2's, in a section where that voice is ACE's: YuE2 has
// just written `V: Ins`. ACE writes until it has as many bars, and YuE2 goes on. What it writes is held to that.
// "" or the error, which leaves the song where it cannot go on.
std::string Runner::ace_write_ins(Seq & q)
{
	JobState &               js     = (*states)[q.job];
	const double             t0     = now_seconds();
	const std::string        before = detokenize(vocab, q.history);
	const int                bars   = js.writers.ahead;
	std::vector<llama_token> unfed  = q.pos == 0 ? score_tokens(q) : std::vector<llama_token>(1, q.next);

	// From here on YuE2 writes both voices: the slot and the pending token are as they were.
	auto refuse = [&](const char * why)
	{
		status_clear();
		fprintf(stderr, "%swarning: \"writers\": ACE Music writes no more of the Ins voice, YuE2 does from line %d on: %s\n",
		        js.tag.c_str(), js.writers.clock.line + 1, why);
		js.writers.ins  = false;
		js.writers.over = true;
		js.writers.from = js.writers.clock.line + 1;
		js.ace_seconds += now_seconds() - t0;
		if (q.pos == 0)
		{
			feed(q, unfed, unfed.size(), "abc");
		}
	};
	if (js.ace_over)
	{
		refuse("it had no room left for the score");
		return "";
	}
	if (s_abc.max_tokens - (int) q.history.size() < ACE_ROOM)
	{
		refuse("too little room is left under the score's token limit");
		return "";
	}
	std::string err = ace_begin(js, before);
	if (!err.empty())
	{
		return err;
	}
	const std::string has = ace_text(*ace);
	if (before.compare(0, has.size(), has) != 0)
	{
		return "the score it holds is not the beginning of the song's";
	}
	const std::string fields = block_fields(before);
	const std::string lacks  = before.substr(has.size()) + fields;
	const size_t      begin  = before.size() + fields.size();
	if (ace_room(*ace, lacks) < ACE_ROOM)
	{
		js.ace_over = true;
		if (!codes_want_ace(js.req)) { ace_free(js); }
		refuse("the score so far leaves it no room");
		return "";
	}
	err = ace_append(*ace, lacks);
	if (!err.empty())
	{
		return err;
	}
	err = ace_save(*ace);
	if (!err.empty())
	{
		// No memory for the copy, which the check before the song does not count. ACE has read more than the song has.
		js.ace_over = true;
		if (!codes_want_ace(js.req)) { ace_free(js); }
		refuse(err.c_str());
		return "";
	}

	WriterTurns watch = js.writers;
	size_t      seen  = begin;
	AceStop     why   = ACE_CLOSED;
	err = ace_write(*ace, [&](const std::string & score)
	{
		const std::string piece = score.substr(seen);
		seen = score.size();
		writers_read(watch, piece);
		return !watch.ins || seen - begin > INS_MOST;
	}, why);
	if (!err.empty())
	{
		return err;
	}
	const std::string written = ace_text(*ace).substr(begin);
	std::string       block   = ins_block(written, bars, js.writers.clock.meter);
	std::string       part    = fields + block;
	std::vector<llama_token> ids = tokenize(vocab, part, "ACE's part of the score");
	if ((int) (q.history.size() + ids.size()) >= s_abc.max_tokens)
	{
		block = ins_block("", bars, js.writers.clock.meter);
		part  = fields + block;
		ids   = tokenize(vocab, part, "ACE's part of the score");
	}
	if (why != ACE_PAUSED || block != written)
	{
		// ACE goes back to where it began the block and reads the mended one.
		err = ace_restore(*ace);
		err = err.empty() ? ace_append(*ace, block) : err;
		if (!err.empty())
		{
			return err;
		}
		js.writers.mended += block != drop_blank(written);
	}
	writers_read(js.writers, part);
	if (js.writers.ins || js.writers.ahead != 0)
	{
		return strf("a block of the Ins voice has not the %d bars of Vocal's", bars);
	}
	js.writers.blocks++;
	js.writers.turns.back().ins++;
	js.writers.played += vocal_bars("V: Ins\n" + part, "Ins").unsung < bars;
	js.ace_seconds    += now_seconds() - t0;

	q.history.insert(q.history.end(), ids.begin(), ids.end());
	if (detokenize(vocab, q.history) != before + part)
	{
		return "its lines do not survive YuE2's tokenizer";
	}
	q.step        += (int) ids.size();
	js.ace_tokens += (int) ids.size();
	for (size_t i = 0; i < ids.size() && !js.sections.empty(); i++)
	{
		sections_token(q, ids[i], false);      // no label among them: nothing to cut
	}
	unfed.insert(unfed.end(), ids.begin(), ids.end());
	feed_tokens(q, unfed, (size_t) q.pos + unfed.size(), "ACE's part of the score");
	draw(q);
	return "";
}

// How many codes ACE draws between two looks at the clock for the progress line.
static const int ACE_PLAY_STEPS = 250;

// The song's prefix under the tags in force and its first `codes` codes.
std::vector<llama_token> Runner::song_tokens(const Seq & q, size_t codes) const
{
	const JobState &         js  = (*states)[q.job];
	std::vector<llama_token> out = q.g_entry >= 0 && q.guided ? semantic_prefix(js.heads[(size_t) q.g_entry], js.abc_ids) : js.prefix_sem;
	out.insert(out.end(), q.history.begin(), q.history.begin() + (long) codes);
	return out;
}

// SPEC_ACE §4. The players run ahead of the score's clock, by a second or two at the start and
// more later on. So the writer in turn plays into the section that gives the codes to the other
// one, the score cursor says where in `history` that section begins, and the codes from just
// before there on go: the slot is empty then. False = the writer in turn plays on, as the section has not
// begun yet or gets no codes. Nobody can tell that from YuE2's codes: its slot is as it was. (ACE's do
// not come from the slot.)
bool Runner::place_turn(Seq & q, CodeTurn & next)
{
	JobState &           js   = (*states)[q.job];
	const bool           back = !js.codes[js.code_turn].ace;
	const llama_pos      pos  = q.pos;
	const double         t0   = now_seconds();
	std::vector<uint8_t> kept;
	std::vector<float>   rows;
	std::string          why = back ? slot_keep(q, kept) : "";
	why = why.empty() ? cursor_replay(q, rows) : why;
	const auto play_on_as_before = [&]
	{
		if (back)
		{
			slot_put_back(q, kept);
			q.pos = pos;
		}
	};
	// A cast's sections come in the order of the score: not before the one in progress.
	const bool         cast  = js.writers.cast.on;
	const int          found = why.empty() ? entry_frame(rows, cursor->score(), cursor->notes(), js.writers.entries[(size_t) next.entry],
		cast ? js.codes[js.code_turn].first : 0) : -1;
	llama_memory_seq_rm(mem, q.slot, -1, -1);
	q.pos = 0;
	if (why.empty() && found < 0 && next.look < next.limit && (int) q.history.size() < s_sem.max_tokens - 1)
	{
		next.look += CODES_LOOK_STEP;
		play_on_as_before();
		status_clear();
		printf("%ssemantic: %s is not heard in %zu frames, %s plays on (%.2f s, %.0f MiB kept)\n", js.tag.c_str(),
		       next.name().c_str(), q.history.size(), back ? "YuE2" : "ACE Music", now_seconds() - t0, (double) kept.size() / 1048576);
		return false;
	}
	next.look = -1;
	if (found >= 0)
	{
		next.by    = "cursor";
		next.heard = found;
		next.first = found - js.writers.entries[(size_t) next.entry].lead;
	}
	// The turn in progress keeps a frame at least.
	next.first = std::max(next.first, js.codes[js.code_turn].first + 1);
	if (cast && found >= 0)
	{
		code_turns_drift(js.codes, js.writers.entries, js.code_turn + 1);
	}
	if (back && code_turns_skip(js.codes, js.writers.entries, js.code_turn, next.first))
	{
		play_on_as_before();
		return false;
	}
	q.history.resize(std::min(q.history.size(), (size_t) next.first));
	if (js.codes[js.code_turn].ending >= (int) q.history.size())
	{
		js.codes[js.code_turn].ending = -1;      // in the frames that go
	}
	// "sections" taken in the frames that go come again.
	while (q.guided && q.g_next > 0 && js.guide[q.g_next - 1].frame > (int) q.history.size())
	{
		q.g_next--;
		q.g_entry = (int) q.g_next - 1;
		js.guide[q.g_next].reached = false;
	}
	status_clear();
	if (found < 0 && next.first >= s_sem.max_tokens)
	{
		return true;      // the token limit comes first: code_turns_close says so
	}
	if (found < 0)
	{
		fprintf(stderr, "%swarning: \"writers\": the codes change hands at %s by the score's clock, frame %d: %s\n",
		        js.tag.c_str(), next.name().c_str(), next.first, why.empty() ? "it is not heard to begin" : why.c_str());
	} else {
		printf("%ssemantic: %s is heard from frame %d on, the score has it at %d: the codes change hands at %d\n",
		       js.tag.c_str(), next.name().c_str(), found, next.clock, next.first);
	}
	return true;
}

// YuE2 has played up to where ACE's turn at the codes comes.
void Runner::code_turn_due(Seq & q)
{
	JobState &               js    = (*states)[q.job];
	CodeTurn &               next  = js.codes[js.code_turn + 1];
	std::vector<llama_token> unfed = { q.next };
	if (next.look >= 0)
	{
		if (!place_turn(q, next))
		{
			return;
		}
		unfed = song_tokens(q, q.history.size());
	}
	q.step     = (int) q.history.size();
	next.first = q.step;
	if (code_turns_skip(js.codes, js.writers.entries, js.code_turn, q.step))
	{
		play_on(q, q.history.size(), unfed);
		return;
	}
	js.code_turn++;
	ace_codes(q, unfed);
}

// SPEC_ACE §4. ACE's turn at the codes has begun (js.code_turn). What it draws comes back as if
// YuE2 had drawn it: into `history`, and into the slot behind `unfed`, all but the
// last code, which is left pending in `q.next` as keep_enter leaves it. YuE2's
// random stream makes no draw for these frames.
void Runner::ace_codes(Seq & q, const std::vector<llama_token> & unfed)
{
	const std::string err = ace_play_turn(q, unfed);
	if (!err.empty())
	{
		fail_job(q, "ACE's turn at the codes: " + err);
	}
}

std::string Runner::ace_play_turn(Seq & q, const std::vector<llama_token> & unfed)
{
	JobState &     js    = (*states)[q.job];
	const double   t0    = now_seconds();
	const size_t   begun = q.history.size();
	const CodeTurn turn  = js.codes[js.code_turn];
	const bool     last  = js.code_turn + 1 == js.codes.size();
	std::vector<int32_t> codes;
	for (const llama_token id : q.history)
	{
		codes.push_back((int32_t) id - CODEC_OFFSET);
	}
	std::string err = ace_begin(js, js.abc_text);
	if (err.empty() && ace_frame_room < 0)
	{
		// A score of ACE's as it wrote it, YuE2's with its last line ended.
		const bool open = !js.writers.ace() && !js.abc_text.empty() && js.abc_text.back() != '\n';
		err = ace_perform(*ace, js.abc_text + (open ? "\n" : ""), s_sem.max_tokens, ace_frame_room);
		if (const char * frames = getenv("YUE2_TEST_ACE_FRAMES"))
		{
			ace_frame_room = std::min(ace_frame_room, atoi(frames));      // the real one is hard to reach
		}
		if (err.empty() && ace_frame_room < 1 && js.codes.size() == 1)
		{
			return "the score leaves it no room to play the song";
		}
	}
	bool ended = false;
	bool over  = false;
	for (bool placed = false; !placed;)
	{
		const int end   = last ? s_sem.max_tokens : std::min(js.codes[js.code_turn + 1].stop(), s_sem.max_tokens);
		const int until = std::min(end, ace_frame_room);
		while (err.empty() && !ended && (int) codes.size() < until)
		{
			const size_t had = codes.size();
			err      = ace_play(*ace, codes, std::min(until, (int) had + ACE_PLAY_STEPS), last, ended);
			sampled += (long long) (codes.size() - had);
			const char * fails = getenv("YUE2_TEST_ACE_FAILS");      // from this many frames on
			err = err.empty() && fails != nullptr && (int) codes.size() >= atoi(fails) ? "YUE2_TEST_ACE_FAILS" : err;
			progress();
		}
		if (!err.empty())
		{
			return err;
		}
		for (size_t i = q.history.size(); i < codes.size(); i++)
		{
			q.history.push_back((llama_token) codes[i] + CODEC_OFFSET);
		}
		over   = until < end && !ended;
		placed = last || over || js.codes[js.code_turn + 1].look < 0 || place_turn(q, js.codes[js.code_turn + 1]);
	}
	if (q.history.empty() && ended)
	{
		return "it ended the song before its first frame";
	}
	if (q.history.size() < codes.size())
	{
		ace_frame_room = -1;      // it has read codes that are not in the song: its next turn reads the song anew
	}
	q.step         = (int) q.history.size();
	js.ace_frames += q.step - (int) begun;

	const bool done = ended || q.step >= s_sem.max_tokens;
	if (over)
	{
		code_turns_yield(js.codes, js.writers.entries, js.code_turn, q.step);
		js.code_turn = js.codes.size() - 1;
	} else if (!done) {
		js.code_turn++;      // YuE2's
		js.codes[js.code_turn].first = q.step;
	}
	js.ace_play_seconds += now_seconds() - t0;
	js.ace_stats["music_tokens"]       = js.ace_frames;
	js.ace_stats["music_seconds"]      = ace_stats(*ace).music_seconds;
	js.ace_stats["music_turn_seconds"] = js.ace_play_seconds;
	if (std::none_of(js.codes.begin() + (long) js.code_turn + 1, js.codes.end(), [](const CodeTurn & t) { return t.ace; }))
	{
		ace_free(js);
	}
	status_clear();
	printf("%ssemantic: ACE Music played from %s: %d frames up to %d, %.1f s%s\n", js.tag.c_str(),
	       turn.section.empty() ? (begun > 0 ? "the kept codes on" : "the start") : turn.name().c_str(),
	       q.step - (int) begun, q.step, now_seconds() - t0, ended ? ", and ended the song" : "");
	if (over)
	{
		fprintf(stderr, "%swarning: \"writers\": ACE Music has no room for more codes, YuE2 has them from frame %d on\n",
		        js.tag.c_str(), q.step);
	}
	if (done)
	{
		semantic_done(q, ended);
		return "";
	}
	if (q.step == 0)
	{
		feed(q, unfed, js.prefix_sem.size(), "semantic");
		return "";
	}
	play_on(q, begun, unfed);
	return "";
}

// YuE2 plays on behind `history`, of which the codes from `begun` on are ACE's: they go into the
// slot behind `unfed`, what it lacks of the song before them. All but the last code, which is
// pending in `q.next` as keep_enter leaves it.
void Runner::play_on(Seq & q, size_t begun, const std::vector<llama_token> & unfed)
{
	if (q.pos > 0 && q.history.size() == begun)
	{
		return;      // no code of ACE's, and the slot and the pending one are as they were
	}
	// A branch of "sections" gets what the slot gets.
	std::vector<llama_token> tokens = unfed;
	if (q.pos == 0)
	{
		tokens = song_tokens(q, q.history.size() - 1);      // measuring where the turn ends has emptied the slot
	} else {
		tokens.insert(tokens.end(), q.history.begin() + (long) begun, q.history.end() - 1);
	}
	for (Branch & b : q.branch)
	{
		if (b.live)
		{
			decode_feed(ctx, batch, tokens, b.slot, b.pos, "ACE's codes");
			decodes++;
		}
	}
	feed_tokens(q, tokens, (size_t) q.pos + tokens.size(), "ACE's codes");
	q.next = q.history.back();
}

// ACE's model goes; what its turns took is kept.
void Runner::ace_free(JobState & js)
{
	if (ace == nullptr)
	{
		return;
	}
	const AceStats st = ace_stats(*ace);
	js.ace_plan = ace_plan_read(*ace);
	js.ace_stats["model"]         = std::filesystem::path(ace_model).filename().string();
	if (!ace_lora.empty())
	{
		if (ace_lora_files.is_null())
		{
			ace_lora_files = lora_record(ace_lora);
		}
		js.ace_stats["lora"] = ace_lora_files;
	}
	js.ace_stats["plan_tokens"]   = st.plan_tokens;
	js.ace_stats["plan_seconds"]  = st.plan_seconds;
	js.ace_stats["score_seconds"] = st.score_seconds;
	ace_close(ace);
	ace = nullptr;
}

// The score of a "writers" job is written: ACE's model goes unless it plays too, and
// what did not come out as asked is said.
void Runner::ace_done(JobState & js)
{
	if (std::none_of(js.codes.begin(), js.codes.end(), [](const CodeTurn & t) { return t.ace; }))
	{
		ace_free(js);
	}

	// A last line without its newline, or lines cut from a truncated score.
	const int lines = (int) std::count(js.abc_text.begin(), js.abc_text.end(), '\n') +
	                  (!js.abc_text.empty() && js.abc_text.back() != '\n');
	std::vector<WriterTurn> & turns = js.writers.turns;
	while (turns.size() > 1 && turns.back().first > lines)
	{
		turns.pop_back();      // a section line that also was the score's last
	}
	if (!turns.empty())        // else the request gave the score
	{
		turns.back().last = lines;
	}

	for (const std::vector<CastKey> * keys : { &js.writers.cast.score, &js.writers.cast.semantic })
	{
		for (const CastKey & key : *keys)
		{
			if (key.met == 0 && key.name != "*")
			{
				fprintf(stderr, "%swarning: \"writers\": \"%s\" in \"%s\" is no section of this score%s\n", js.tag.c_str(),
				        key.name.c_str(), keys == &js.writers.cast.score ? "score" : "semantic", key.why.empty() ? "" : ("; " + key.why).c_str());
			}
		}
	}
	for (const WriterEntry & e : js.writers.entries)
	{
		if (!e.found && e.note.empty())
		{
			fprintf(stderr, "%swarning: \"writers\": the score has no %s where that entry could take effect%s\n",
			        js.tag.c_str(), e.section == "*" ? "section for \"*\""
			                                         : strf("%% %s %d", e.section.c_str(), e.nth).c_str(),
			        e.why.empty() ? "" : ("; " + e.why).c_str());
		}
	}
	if (js.writers.blocks > 0)
	{
		status_clear();
		printf("%sabc: ACE Music wrote %d blocks of the Ins voice, %d of them with notes, %d mended to the bars of Vocal\n",
		       js.tag.c_str(), js.writers.blocks, js.writers.played, js.writers.mended);
	}
	const int stray = js.writers.stray + (js.writers.split && !js.writers.over ? std::max(0, -js.writers.ahead) : 0);
	if (stray > 0)
	{
		fprintf(stderr, "%swarning: \"writers\": YuE2 wrote %d bars more into the Ins voice behind ACE Music's blocks\n", js.tag.c_str(), stray);
	}
	const VocalBars vocal = vocal_bars(js.abc_text);
	if (vocal.unsung == vocal.bars && has_words(js.req.lyrics))
	{
		fprintf(stderr, "%swarning: the score has no sung note\n", js.tag.c_str());
	}
}

// ------------------------------------------------- speculative rounds ---
// SPEC_DRAFT §3. Notation: P = q.pos, s = q.step; the target holds 0 .. P−1 and
// q.next = t_P; the head holds depth-0 rows S−1 .. P−2 and the deferred
// boundary (g_last, pos_last = P−1).

// The head's boundary at S−1, the MUSIC_START row of the prefill just fed:
// draw() reads its logits from the same batch index. A prefill of several
// chunks leaves only the last one in the layer buffers, and that holds it.
void Runner::draft_prime(Seq & q)
{
	JobState &   js = (*states)[q.job];
	const double t0 = now_seconds();
	if (q.last_fed != MUSIC_START || llama_memory_seq_pos_max(mem, q.slot) != q.pos - 1)
	{
		die("%sdraft: the semantic prefix ends in %d at %d, not MUSIC_START at %d",
		    js.tag.c_str(), (int) q.last_fed, (int) llama_memory_seq_pos_max(mem, q.slot),
		    (int) q.pos - 1);
	}
	eagle3_features(*draft, q.i_batch, 1);
	eagle3_encode(*draft, 1);
	draft->g_last.assign(draft->g.begin(), draft->g.begin() + draft->n_embd);
	draft->pos_last = q.pos - 1;

	js.st_sem.tested_per_depth.assign((size_t) dp.k, 0);
	js.st_sem.accepted_per_depth.assign((size_t) dp.k, 0);
	js.st_sem.draft_seconds += now_seconds() - t0;
}

// The distribution a logits row stands for at `step`, given draft_hist as the
// history: the sampler's own shape (every p, and q by default), or for
// --draft-q raw a plain softmax over MUSIC_END and the codec block — the head's
// d2t set — with MUSIC_END masked below min_tokens as the shape masks it.
void Runner::draft_dist(const float * logits, int step, bool legacy_off, bool raw, DraftDist & out)
{
	if (logits == nullptr)
	{
		die("draft: no logits row at semantic step %d", step);
	}
	if (!raw)
	{
		shape_step(logits, n_vocab, s_sem, draft_hist, step, false, legacy_off, draft_sc);
		out.base = -1;
		out.id.resize(draft_sc.cand.size());
		for (size_t i = 0; i < draft_sc.cand.size(); i++)
		{
			out.id[i] = draft_sc.cand[i].second;
		}
		out.prob = draft_sc.prob;
		return;
	}
	const int n = CODEC_OFFSET + CODEC_SIZE - MUSIC_END;
	out.base = MUSIC_END;
	out.prob.resize((size_t) n);
	double top = -std::numeric_limits<double>::infinity();
	for (int i = 0; i < n; i++)
	{
		top = std::max(top, (double) logits[MUSIC_END + i]);
	}
	double sum = 0;
	for (int i = 0; i < n; i++)
	{
		out.prob[(size_t) i] = std::exp((double) logits[MUSIC_END + i] - top);
		sum += out.prob[(size_t) i];
	}
	if (step < s_sem.min_tokens)
	{
		sum         -= out.prob[0];
		out.prob[0]  = 0;
	}
	for (int i = 0; i < n; i++)
	{
		out.prob[(size_t) i] /= sum;
	}
}

// One row of draft_trace.npy (DRAFT_TRACE_COLUMNS) for the token just decided
// against draft_p; `q` is null for the bonus, which no draft proposed. Reads
// nothing the sampler reads and never touches the RNG.
void Runner::draft_trace_row(JobState & js, int frame, int depth, int accepted, llama_token tok,
	const DraftDist * q)
{
	const float na = std::numeric_limits<float>::quiet_NaN();
	const float row[DRAFT_TRACE_COLUMNS] =
	{
		(float) frame, (float) depth, (float) accepted,
		(float) draft_p.of(tok),
		q != nullptr ? (float) q->of(tok) : na,
		q != nullptr ? (float) draft_overlap(draft_p, *q) : na,
		(float) draft_entropy(draft_p),
		(float) draft_p.prob[0],
	};
	js.draft_trace.insert(js.draft_trace.end(), row, row + DRAFT_TRACE_COLUMNS);
}

void Runner::draft_round(Seq & q)
{
	JobState &      js         = (*states)[q.job];
	GenStats &      st         = js.st_sem;
	Eagle3 &        e          = *draft;
	const llama_pos P          = q.pos;
	const int       s          = q.step;
	const bool      legacy_off = js.req.cot == "off";
	const double    t0         = now_seconds();

	// The invariant every round starts from (§3.3, §7).
	if (e.pos_last != P - 1)
	{
		die("%sdraft: the head's boundary is at %d, the target holds %d tokens",
		    js.tag.c_str(), (int) e.pos_last, (int) P);
	}

	// The penalty window is all of the history shape_step reads; drafted tokens
	// go on after it, so H_j is draft_hist with j of them pushed.
	const size_t tail = std::min(q.history.size(), (size_t) s_sem.penalty_window);
	draft_hist.assign(q.history.end() - (std::ptrdiff_t) tail, q.history.end());

	// ---- 1. draft: the seed row (t_P, g_{P−1}) at P−1, then chained rows
	// (d_{i−1}, prenorm_{i−2}) at P+i−2. No more than the song has room for.
	if (dp.window > 0 && e.pos_last - dp.window + 1 > (llama_pos) js.prefix_sem.size() - 1)
	{
		llama_memory_seq_rm(e.mem, 0, 0, e.pos_last - dp.window + 1);
	}
	llama_memory_seq_rm(e.mem, 0, P - 1, -1);
	const int k_max   = std::min(dp.k, s_sem.max_tokens - s - 1);
	int       n_draft = 0;
	while (n_draft < k_max && (n_draft == 0 || draft_ids[(size_t) n_draft - 1] != MUSIC_END))
	{
		const float * logits = n_draft == 0
			? eagle3_draft(e, q.next, e.g_last.data(), P - 1)
			: eagle3_draft(e, draft_ids[(size_t) n_draft - 1], e.prenorm.data(), P + n_draft - 1);
		draft_dist(logits, s + n_draft, legacy_off, dp.q_raw, draft_q[(size_t) n_draft]);
		draft_ids[(size_t) n_draft] = draft_q[(size_t) n_draft].draw(uniform01(q.rng));
		draft_hist.push_back(draft_ids[(size_t) n_draft]);
		n_draft++;
	}
	const double t1 = now_seconds();

	// ---- 2. verify: t_P at P and d_r at P+r, logits on every row; the features
	// of every row copied out before anything decodes on the target again.
	batch.n_tokens = 0;
	batch_add(batch, q.next, P, q.slot, true);
	for (int r = 1; r <= n_draft; r++)
	{
		batch_add(batch, draft_ids[(size_t) r - 1], P + r, q.slot, true);
	}
	const int ret = llama_decode(ctx, batch);
	if (ret != 0)
	{
		die("%sllama_decode returned %d on a %d-row verify", js.tag.c_str(), ret, n_draft + 1);
	}
	decodes++;
	eagle3_features(e, 0, n_draft + 1);
	const double t2 = now_seconds();

	// ---- 3. accept, depth by depth: one uniform each up to the first reject,
	// then one draw for the residual or the bonus — in that order, nothing else
	// on q.rng. Row j−1's logits under H_{j−1} are p_j.
	draft_hist.resize(tail);
	int         n_acc = 0;
	llama_token x     = -1;
	for (int j = 1; j <= n_draft; j++)
	{
		const DraftDist & qj = draft_q[(size_t) j - 1];
		const llama_token d  = draft_ids[(size_t) j - 1];
		// Output index j−1 == batch row j−1 only because every verify row is an
		// output (one sequence); selecting fewer outputs would shift this.
		draft_dist(llama_get_logits_ith(ctx, j - 1), s + j - 1, legacy_off, false, draft_p);
		st.tested_per_depth[(size_t) j - 1]++;
		if (!draft_accept(uniform01(q.rng), dp.lambda, draft_p.of(d), qj.of(d)))
		{
			x = draft_residual(draft_p, qj, uniform01(q.rng), draft_w);
			if (dp.trace)
			{
				draft_trace_row(js, s + j - 1, 0, 2, x, &qj);
			}
			break;
		}
		if (dp.trace)
		{
			draft_trace_row(js, s + j - 1, j, 1, d, &qj);
		}
		st.accepted_per_depth[(size_t) j - 1]++;
		n_acc = j;
		draft_hist.push_back(d);
	}
	// All accepted: the bonus from the last row, unless the song just ended.
	if (n_acc == n_draft && !(n_draft > 0 && draft_ids[(size_t) n_draft - 1] == MUSIC_END))
	{
		draft_dist(llama_get_logits_ith(ctx, n_draft), s + n_draft, legacy_off, false, draft_p);
		x = draft_p.draw(uniform01(q.rng));
		if (dp.trace)
		{
			draft_trace_row(js, s + n_draft, dp.k + 1, 0, x, nullptr);
		}
	}

	// Everything finish_job copies is counted before the apply that may call it.
	const double t3 = now_seconds();
	st.draft_rounds++;
	st.draft_proposed += n_draft;
	st.draft_accepted += n_acc;
	st.draft_seconds  += t1 - t0;
	st.verify_seconds += t2 - t1;
	steps_whole++;
	time_whole += t3 - t0;
	sampled    += n_acc + (x >= 0 ? 1 : 0);

	// ---- 4. apply in order, up to a terminal token (finish_job clears the slot
	// and the head's cache, so 5 and 6 are moot then).
	for (int j = 0; j < n_acc && q.job >= 0; j++)
	{
		apply(q, draft_ids[(size_t) j]);
	}
	if (x >= 0 && q.job >= 0)
	{
		apply(q, x);
	}
	if (q.job < 0)
	{
		return;
	}

	// ---- 5. the target drops the rows of d_{n_acc+1} .. d_{n_draft}; q.next is x.
	llama_memory_seq_rm(mem, q.slot, P + 1 + n_acc, -1);
	q.pos = P + 1 + n_acc;

	// ---- 6. the head: the chained rows go, the accepted pairs (d_{k+1}, g_{P+k})
	// are written at P+k, and g_{P+n_acc} is the new boundary at q.pos − 1.
	eagle3_encode(e, n_acc + 1);
	llama_memory_seq_rm(e.mem, 0, P, -1);
	if (n_acc > 0)
	{
		eagle3_feed(e, draft_ids.data(), n_acc, P);
	}
	e.g_last.assign(e.g.begin() + (std::ptrdiff_t) n_acc * e.n_embd,
	                e.g.begin() + (std::ptrdiff_t) (n_acc + 1) * e.n_embd);
	e.pos_last = P + n_acc;
	st.draft_seconds += now_seconds() - t3;
}

// The song's tokens are complete, or its score was stopped as a runaway: then
// `history` is empty and only the score is kept.
void Runner::finish_job(Seq & q)
{
	JobState & js      = (*states)[q.job];
	const bool stopped = !js.runaway.trigger.empty();
	status_clear();
	ace_free(js);
	if (!js.ace_stats.is_null())
	{
		js.ace_stats["score_tokens"] = js.ace_tokens;
		js.ace_stats["turn_seconds"] = js.ace_seconds;
	}
	if (!js.codes.empty())
	{
		code_turns_close(js.codes, js.writers.entries, js.code_turn, (int) q.history.size());
		for (size_t i = 0; i < js.writers.entries.size(); i++)
		{
			const WriterEntry & e = js.writers.entries[i];
			if (e.note.find("no codes of its own") != std::string::npos)
			{
				fprintf(stderr, "%swarning: \"writers\" entry %zu: %s\n", js.tag.c_str(), i + 1, e.note.c_str());
			}
		}
		for (const CodeTurn & t : js.codes)
		{
			if (t.ending >= 0)
			{
				fprintf(stderr, "%swarning: \"writers\": YuE2 wanted to end the song at frame %d and had to play on to the next "
				        "writer's turn\n", js.tag.c_str(), t.ending);
			}
		}
	}
	if (stopped)
	{
		js.runaway.tokens = (int) js.abc_ids.size();
		printf("%s%s\n", js.tag.c_str(), js.runaway.describe().c_str());
	} else {
		printf("%ssemantic: %d tokens in %.2f s = %.2f tok/s%s%s\n", js.tag.c_str(),
		       js.st_sem.output_tokens, js.st_sem.seconds, js.st_sem.output_tps,
		       js.ace_frames > 0 ? strf(", ACE Music's part %d in %.2f s", js.ace_frames, js.ace_play_seconds).c_str() : "",
		       js.st_sem.truncated ? " (TRUNCATED)" : "");
	}

	std::vector<int32_t> codes;
	codes.reserve(q.history.size());
	for (size_t i = 0; i < q.history.size(); i++)
	{
		const int code = (int) q.history[i] - CODEC_OFFSET;
		if (code < 0 || code >= CODEC_SIZE)
		{
			die("%ssemantic id %d at %zu is not a codec token",
			    js.tag.c_str(), (int) q.history[i], i);
		}
		codes.push_back((int32_t) code);
	}

	// What the branches cost this song, on both phases' timing blocks: they
	// describe the song, and the semantic phase is the only one they touch
	// (SPEC_GUIDANCE §3).
	js.st_abc.cfg_branches = js.max_branches;
	js.st_sem.cfg_branches = js.max_branches;
	js.st_abc.guided_steps = js.guided_steps;
	js.st_sem.guided_steps = js.guided_steps;
	js.st_abc.branch_prefill_seconds = js.branch_seconds;
	js.st_sem.branch_prefill_seconds = js.branch_seconds;
	js.st_abc.kept_frames = (int) js.keep_codes.size();
	js.st_sem.kept_frames = (int) js.keep_codes.size();
	js.st_abc.keep_prefill_seconds = js.keep_seconds;
	js.st_sem.keep_prefill_seconds = js.keep_seconds;
	js.st_abc.section_cuts = q.sec_cuts;
	js.st_sem.section_cuts = q.sec_cuts;
	js.st_abc.section_prefill_seconds = js.sec_seconds;
	js.st_sem.section_prefill_seconds = js.sec_seconds;

	// The head's side of the slot: extraction off, its cache empty for the next
	// job, and the round counts on one line.
	if (draft != nullptr)
	{
		eagle3_extract(*draft, false);
		llama_memory_seq_rm(draft->mem, 0, -1, -1);
		draft->pos_last = -1;
		const GenStats & st = js.st_sem;
		if (st.draft_rounds > 0)
		{
			std::string depths;
			for (size_t j = 0; j < st.accepted_per_depth.size(); j++)
			{
				depths += strf("%s%.3f", j > 0 ? " / " : "", st.tested_per_depth[j] > 0
				               ? (double) st.accepted_per_depth[j] / st.tested_per_depth[j] : 0.0);
			}
			printf("%sdraft:    K %d, lambda %g, q %s, window %d: %d rounds, %.2f tokens/round, "
			       "acceptance per depth %s, draft %.2f + verify %.2f ms/round\n", js.tag.c_str(),
			       dp.k, dp.lambda, dp.q_raw ? "raw" : "shaped", dp.window, st.draft_rounds,
			       (double) (st.output_tokens - 1) / st.draft_rounds, depths.c_str(),
			       1000 * st.draft_seconds / st.draft_rounds, 1000 * st.verify_seconds / st.draft_rounds);
		}
	}

	if (!js.no_files)
	{
		Artifacts a;
		a.dir           = (*jobs)[q.job].artifacts;
		a.req           = &js.req;
		a.st_abc        = &js.st_abc;
		a.abc_ids       = js.abc_ids;
		a.prefix_sem    = js.prefix_sem;
		a.codes         = codes;
		a.abc_text      = js.abc_text;
		a.have_abc_text = js.have_abc_text;
		a.header_ok     = js.header_ok;
		a.tempo_sampled = js.tempo_sampled;
		a.template_text = js.is_template ? js.req.abc_template : std::string();
		a.guidance      = js.req.has_guidance || js.req.has_sections ? &js.guide : nullptr;
		a.sections      = js.req.has_sections ? &js.sections : nullptr;
		a.keep          = js.keep_codes.empty() ? nullptr : &js.keep_codes;
		a.trace         = (*jobs)[q.job].trace && !js.guide.empty() ? &js.trace : nullptr;
		a.trace_abc     = (*jobs)[q.job].trace && score_guided(js.req) ? &js.trace_abc : nullptr;
		a.negative      = js.negative_prefix.empty() ? nullptr : &js.negative_prefix;
		a.draft_trace   = draft != nullptr && dp.trace && !dp.extract_only ? &js.draft_trace : nullptr;
		a.runaway       = stopped ? &js.runaway : nullptr;
		const json writers = js.req.has_writers ? json_writers(js.writers, js.codes, js.ace_stats) : json();
		a.writers       = js.req.has_writers ? &writers : nullptr;
		a.ace_plan      = js.ace_plan;
		write_artifacts(a);
		printf("%sartifacts: %s (abc %zu ids, semantic %zu codes)\n", js.tag.c_str(),
		       (*jobs)[q.job].artifacts.c_str(), js.abc_ids.size(), codes.size());
		if ((*jobs)[q.job].cursor)
		{
			cursor_trace(q);
		}
	} else {
		printf("%s%zu codes, handed over in memory\n", js.tag.c_str(), codes.size());
	}
	if ((*jobs)[q.job].trace)
	{
		const size_t rows = js.trace.size() / TRACE_COLUMNS;
		if (score_guided(js.req))
		{
			const size_t abc_rows = js.trace_abc.size() / TRACE_COLUMNS;
			printf("%sguidance trace: %zu rows x %d in guidance_trace_abc.npy (the score phase, "
			       "%.3f ms/row); its blank columns are the negative branch: %s\n", js.tag.c_str(),
			       abc_rows, TRACE_COLUMNS,
			       abc_rows > 0 ? 1000 * js.trace_abc_seconds / (double) abc_rows : 0,
			       negative_label(js.req).c_str());
		}
		if (js.guide.empty() && !score_guided(js.req))
		{
			printf("%sguidance trace: this request has no guidance, nothing to trace\n",
			       js.tag.c_str());
		} else if (!js.guide.empty()) {
			printf("%sguidance trace: %zu rows x %d in guidance_trace.npy (%.3f ms/row)%s\n",
			       js.tag.c_str(), rows, TRACE_COLUMNS,
			       rows > 0 ? 1000 * js.trace_seconds / (double) rows : 0,
			       js.req.replaces_blank()
			       ? ("; its blank columns are the negative branch: " + negative_label(js.req)).c_str()
			       : "");
		}
	}

	ArResult & r  = (*results)[q.job];
	r.prefix_sem.assign(js.prefix_sem.begin(), js.prefix_sem.end());
	r.codes       = codes;
	r.abc         = js.st_abc;
	r.semantic    = js.st_sem;
	r.seed        = js.req.seed;
	r.cot         = js.req.cot;
	r.cfg_scale   = js.guidance;
	r.negative_style  = js.req.negative_style;
	r.negative_lyrics = js.req.negative_lyrics;
	r.cfg_score       = js.req.cfg_score;
	r.score_tempo     = js.req.has_tempo ? js.req.score_tempo : 0;
	r.score_key       = js.req.score_key;
	r.score_temperature = js.req.score_temperature;
	r.card        = card;
	r.ok          = !stopped;
	r.error       = stopped ? js.runaway.describe() : "";
	r.runaway     = js.runaway;
	r.is_template = js.is_template;
	r.tpl         = js.tpl;
	r.parallel    = parallel;
	r.slot        = q.home;
	r.batch_jobs  = (int) jobs->size();

	const size_t finished = (size_t) q.job;
	leave(q);
	if (on_job != nullptr && *on_job)
	{
		(*on_job)(finished);
	}
}

// A song that cannot go on, once decoding has begun: as run_ar_batch's reject().
void Runner::fail_job(Seq & q, const std::string & err)
{
	const std::string tag = (*states)[q.job].tag;
	status_clear();
	ace_close(ace);
	ace = nullptr;
	if (!continue_on_error)
	{
		die("%s%s", tag.c_str(), err.c_str());
	}
	fprintf(stderr, "error: %s%s\n", tag.c_str(), err.c_str());
	(*results)[q.job].error = err;
	leave(q);
}

// The song is done with its slot.
void Runner::leave(Seq & q)
{
	// The shadow slots first: the next job of a --parallel 1 batch has to enter
	// a context with nothing of this one left in it (§4.1).
	guidance_clear(q);

	// The whole sequence, so this never fails (llama.h:745-747); the
	// postcondition is what the next enter() depends on.
	llama_memory_seq_rm(mem, q.slot, -1, -1);
	const llama_pos held = llama_memory_seq_pos_max(mem, q.slot);
	if (held != -1)
	{
		die("slot %d still holds %d tokens after it was cleared", q.slot, (int) held + 1);
	}
	q.pos   = 0;
	q.job   = -1;
	q.phase = PHASE_DONE;
	active--;
}

// --live-cursor: the word at the query this step fed (a semantic code, at the
// slot's last position), drawn for the first song in its semantic phase.
void Runner::cursor_show(Seq & q)
{
	for (const Seq & o : seqs)
	{
		if (o.job >= 0 && o.phase == PHASE_SEM)
		{
			if (&o == &q && q.step >= 1)
			{
				const JobState & js = (*states)[q.job];
				view->show(cursor->read(q.i_batch, q.slot, (int) q.pos - 1, q.step - 1, js.words),
				           js.words, js.tag);
			}
			return;
		}
	}
}

// What the cursor heads read at every code of `history`: a CURSOR_COLUMNS row each, or why
// they cannot be. The request's own prefix and the codes go through the model once more, in the song's
// slot, as far as the heads' layers: the slot is only good for clearing afterwards.
std::string Runner::cursor_replay(Seq & q, std::vector<float> & rows)
{
	std::vector<llama_token> feed = (*states)[q.job].prefix_sem;
	feed.insert(feed.end(), q.history.begin(), q.history.end());
	return cursor_replay(q, feed, (int) (feed.size() - q.history.size()), rows);
}

// The same for any tokens, with a row for each from position `first` on.
std::string Runner::cursor_replay(Seq & q, const std::vector<llama_token> & feed, int first, std::vector<float> & rows)
{
	std::string why;
	llama_memory_seq_rm(mem, q.slot, -1, -1);
	for (size_t at = 0; at < feed.size() && why.empty();)
	{
		const size_t n = std::min(feed.size() - at, (size_t) llama_n_batch(ctx));
		batch.n_tokens = 0;
		for (size_t i = 0; i < n; i++)
		{
			batch_add(batch, feed[at + i], (llama_pos) (at + i), q.slot, false);
		}
		cursor->arm_replay(batch);
		const int ret = llama_decode(ctx, batch);
		cursor->disarm();
		why = ret != 0 ? strf("llama_decode returned %d", ret) : cursor->broken();
		if (why.empty())
		{
			cursor->read_trace(first, (*states)[q.job].words, rows);
		}
		at += n;
	}
	return why;
}

// The score map of a song whose score is finished (js.abc_ids) and whose codes are still to
// come: score_map.json's, made in memory. Returns an error, empty when made; the map of a song with
// nothing to map is empty. The slot is saved, used for the replay and put back byte for byte: a prefix
// fed again would not do, because a score written token by token leaves other rounding behind than the
// same tokens in one batch. The logits of the last decode are gone, so call it where the next thing
// is a feed, and before the slot is cleared for one: on some cards the rounding depends on what cleared cells still
// hold. It needs the cursor, which run() has only for a job that writes a trace.
std::string Runner::score_map_now(Seq & q, ScoreMap & out)
{
	const JobState & js = (*states)[q.job];
	out = ScoreMap();
	if (cursor == nullptr)
	{
		return "there is no cursor trace";
	}
	if (js.abc_ids.empty())
	{
		return "";
	}
	std::vector<uint8_t> kept;
	std::string          why = slot_keep(q, kept);
	if (!why.empty())
	{
		return why;
	}
	const std::vector<llama_token> prefix = semantic_prefix(js.prefix_abc, js.abc_ids);
	std::vector<float>             rows;
	why = cursor_replay(q, prefix, (int) prefix.size() - 1, rows);
	if (why.empty())
	{
		out = score_map(*cursor, js.words);
	}
	slot_put_back(q, kept);
	return why;
}

// A copy of what the song's slot holds, empty when that is nothing, and back into the slot byte for byte, so that
// the song goes on as if the slot had not been used in between. Returns an error, empty when it is made.
std::string Runner::slot_keep(const Seq & q, std::vector<uint8_t> & kept)
{
	kept.clear();
	if (llama_memory_seq_pos_max(mem, q.slot) >= 0)
	{
		kept.resize(llama_state_seq_get_size(ctx, q.slot));
		if (kept.empty() || llama_state_seq_get_data(ctx, kept.data(), kept.size(), q.slot) != kept.size())
		{
			return "the song's cache could not be saved";
		}
	}
	return "";
}

void Runner::slot_put_back(const Seq & q, const std::vector<uint8_t> & kept)
{
	llama_memory_seq_rm(mem, q.slot, -1, -1);
	if (!kept.empty() && llama_state_seq_set_data(ctx, kept.data(), kept.size(), q.slot) != kept.size())
	{
		die("%sthe song's cache could not be put back", (*states)[q.job].tag.c_str());
	}
}

// YUE2_TEST_SCORE_MAP=1, for tests: makes the map before the first code of every song and
// writes it as score_map_now.json. The codes must not change.
void Runner::score_map_test(Seq & q)
{
	const JobState &    js  = (*states)[q.job];
	const std::string & dir = (*jobs)[q.job].artifacts;
	if (getenv("YUE2_TEST_SCORE_MAP") == nullptr || dir.empty())
	{
		return;
	}
	std::error_code ec;
	std::filesystem::create_directories(dir, ec);
	const double t0 = now_seconds();
	ScoreMap     map;
	std::string  why = score_map_now(q, map);
	printf("%sscore map: made before the first code in %.2f s\n", js.tag.c_str(), now_seconds() - t0);
	why = why.empty() ? score_map_write(dir + "/score_map_now.json", js.tag, js.words, map) : why;
	if (!why.empty())
	{
		fprintf(stderr, "%swarning: no score map before the first code: %s\n", js.tag.c_str(), why.c_str());
	}
}

// The finished song's cursor_trace.npy, cursor_map.json and score_map.json: its prefix and codes
// (what prefix.npy and semantic.npy hold) go through the model once more, in the
// slot they were written in, as far as the cursor heads' layers. Kept frames are
// in it, and nothing the song was sampled from is touched. The slot is left with
// a cache that is only good for clearing, which finish_job does next. A trace
// that cannot be made is a warning: the song is what matters.
void Runner::cursor_trace(Seq & q)
{
	JobState &               js  = (*states)[q.job];
	const std::string &      dir = (*jobs)[q.job].artifacts;
	const double             t0  = now_seconds();
	std::vector<float>       rows;
	if (q.history.empty())
	{
		return;
	}
	std::string why = cursor_replay(q, rows);
	if (why.empty())
	{
		why = cursor_write(dir, rows, js.words, *cursor);
	}
	if (!why.empty())
	{
		fprintf(stderr, "%swarning: no cursor trace: %s\n", js.tag.c_str(), why.c_str());
		return;
	}
	why = score_map_write(dir + "/score_map.json", js.tag, js.words, score_map(*cursor, js.words));
	if (!why.empty())
	{
		fprintf(stderr, "%swarning: no score map: %s\n", js.tag.c_str(), why.c_str());
	}
	printf("%scursor:   word and note of %zu frames in %.2f s\n", js.tag.c_str(), q.history.size(),
	       now_seconds() - t0);
	if (js.codes.empty())
	{
		return;
	}

	// Where the players had the sections at which the codes changed hands (SPEC_ACE §4), of a cast
	// every section.
	std::vector<WriterEntry> & entries = js.writers.entries;
	for (size_t i = 0, start = 0; i < entries.size() && js.writers.cast.on; i++)
	{
		entries[i].cursor = entry_frame(rows, cursor->score(), cursor->notes(), entries[i], (int) start);
		start             = entries[i].cursor < 0 ? start : (size_t) entries[i].cursor;
	}
	for (CodeTurn & t : js.codes)
	{
		t.cursor = t.entry < 0 ? -1 : js.writers.cast.on ? entries[(size_t) t.entry].cursor
		           : entry_frame(rows, cursor->score(), cursor->notes(), entries[(size_t) t.entry]);
		if (t.cursor >= 0)
		{
			printf("%scursor:   %s begins at frame %d; the score has it at %d, and %s from %d on\n", js.tag.c_str(),
			       t.name().c_str(), t.cursor, t.clock, t.ace ? "ACE Music played" : "YuE2 sang", t.first);
			if (std::string(t.by) == "frame" && std::abs(t.cursor - t.first) > CODES_FAR)
			{
				fprintf(stderr, "%swarning: \"writers\" entry %d: its \"frame\" %d is %.1f s %s where %% %s %d is heard\n", js.tag.c_str(),
				        t.entry + 1, t.first, std::abs(t.cursor - t.first) / SEMANTIC_FPS, t.first < t.cursor ? "before" : "behind",
				        t.section.c_str(), t.nth);
			}
		}
	}
	write_file_or_die(dir + "/writers.json", dump_py(json_writers(js.writers, js.codes, js.ace_stats)));
	std::string text;
	why = read_file(dir + "/plan_manifest.json", text);
	if (!why.empty())
	{
		die("%s", why.c_str());
	}
	json manifest = json::parse(text);
	manifest["writers.json"] = sha256_file_hex(dir + "/writers.json");
	write_file_or_die(dir + "/plan_manifest.json", dump_py(manifest));
}

void Runner::run()
{
	t_loop0    = now_seconds();
	t_progress = t_loop0;

	while (true)
	{
		// Refill from the queue first, so a hole in the slot set only survives
		// the drain phase. enter() can finish a whole job on its own when the
		// token limits are tiny, hence the rescan.
		bool filled = true;
		while (filled)
		{
			filled = false;
			for (size_t i = 0; i < seqs.size(); i++)
			{
				if (seqs[i].job >= 0)
				{
					continue;
				}
				while (queued < jobs->size() && !(*states)[queued].ok)
				{
					queued++;      // rejected by validation; never enters a slot
				}
				if (queued >= jobs->size())
				{
					break;
				}
				enter(seqs[i], (int) queued++);
				filled = true;
				break;
			}
		}
		if (active == 0)
		{
			break;
		}

		// --draft decodes one song (parallel 1): its semantic phase is a round at a
		// time instead of the lockstep step below (SPEC_DRAFT §3.3).
		if (draft != nullptr && !dp.extract_only && seqs[0].job >= 0 && seqs[0].phase == PHASE_SEM)
		{
			draft_round(seqs[0]);
			progress();
			continue;
		}

		// A guided sequence takes its entries and settles which branches are live
		// before the batch is built — a branch prefill is its own decode call,
		// never part of the lockstep step (§4.3).
		for (size_t i = 0; i < seqs.size(); i++)
		{
			if (seqs[i].job >= 0 && seqs[i].guided && seqs[i].phase == PHASE_SEM)
			{
				guidance_step(seqs[i]);
			}
		}

		batch.n_tokens = 0;
		int first = -1;
		int last  = -1;
		for (size_t i = 0; i < seqs.size(); i++)
		{
			Seq & q = seqs[i];
			if (q.job < 0)
			{
				continue;
			}
			q.i_batch = batch.n_tokens;
			batch_add(batch, q.next, q.pos++, q.slot, true);
			first = first < 0 || q.slot < first ? q.slot : first;
			last  = std::max(last, q.slot);
			// The same token into every live shadow branch, each at its own
			// position: one history, several prefixes (§2.1).
			for (int k = 0; k < BRANCH_KINDS; k++)
			{
				Branch & b = q.branch[k];
				if (!b.live)
				{
					continue;
				}
				b.i_batch = batch.n_tokens;
				batch_add(batch, q.next, b.pos++, b.slot, true);
				if (q.phase == PHASE_ABC)
				{
					b.fed.push_back(q.next);   // score_close checks what it holds
				}
				first = b.slot < first ? b.slot : first;
				last  = std::max(last, b.slot);
			}
		}

		if (view != nullptr)
		{
			// The query rows are wanted only once some song is in its semantic phase.
			bool sem = false;
			for (const Seq & o : seqs)
			{
				sem = sem || (o.job >= 0 && o.phase == PHASE_SEM);
			}
			cursor->arm(batch, n_streams > 1, sem);
		}
		const double t0  = now_seconds();
		const int    ret = llama_decode(ctx, batch);
		if (ret != 0)
		{
			die("llama_decode returned %d on a lockstep batch of %d slots",
			    ret, batch.n_tokens);
		}
		const double dt = now_seconds() - t0;
		if (view != nullptr)
		{
			cursor->disarm();
		}
		decodes++;
		if (last - first + 1 == batch.n_tokens)
		{
			steps_whole++;
			time_whole += dt;
		} else {
			steps_holed++;
			time_holed += dt;
		}

		// Sample every slot before applying any of them: an apply() that bridges
		// a phase decodes, and that invalidates the logits of every other slot.
		for (size_t i = 0; i < seqs.size(); i++)
		{
			if (seqs[i].job < 0)
			{
				continue;
			}
			// Every row of this decode, the branches' included, before any of it
			// is applied (SPEC_BATCH §4.7).
			for (int k = 0; k < BRANCH_KINDS; k++)
			{
				if (seqs[i].branch[k].live)
				{
					fetch_row(seqs[i].branch[k], seqs[i].phase);
				}
			}
			if (view != nullptr)
			{
				cursor_show(seqs[i]);
			}
			const float * primary = llama_get_logits_ith(ctx, seqs[i].i_batch);
			seqs[i].sampled       = sample(seqs[i], blend_row(seqs[i], primary));
			if (seqs[i].traced)
			{
				trace_step(seqs[i], primary, seqs[i].sampled);
			}
		}
		for (size_t i = 0; i < seqs.size(); i++)
		{
			if (seqs[i].job >= 0)
			{
				apply(seqs[i], seqs[i].sampled);
			}
		}

		progress();
	}
}

// One batch-level line every PROGRESS_SECONDS of wall time, so a driver reading
// a pipe can see the loop is alive. Never per step, and nothing at all from a
// batch that finishes inside the first interval.
void Runner::progress()
{
	const double now = now_seconds();
	if (now - t_progress < PROGRESS_SECONDS)
	{
		return;
	}
	t_progress = now;

	int abc = 0;
	int sem = 0;
	for (size_t i = 0; i < seqs.size(); i++)
	{
		if (seqs[i].job < 0)
		{
			continue;
		}
		if (seqs[i].phase == PHASE_ABC)
		{
			abc++;
		} else {
			sem++;
		}
	}

	status_clear();
	const double elapsed = now - t_loop0;
	printf("ar: %.0f s, %d active (%d abc, %d semantic), %lld tokens, %.0f tok/s\n",
	       elapsed, abc + sem, abc, sem, sampled, elapsed > 0 ? sampled / elapsed : 0);
}

// Runs the ABC prefix only and writes the last-position logits.
static void run_dump_logits(llama_context * ctx, llama_batch & batch, int n_vocab,
	const ArParams & p, const std::vector<llama_token> & feed)
{
	const double t0  = now_seconds();
	llama_pos    pos = 0;
	decode_feed(ctx, batch, feed, 0, pos, "abc");
	const float * logits = llama_get_logits_ith(ctx, -1);

	int   best = 0;
	float top  = logits[0];
	for (int i = 1; i < n_vocab; i++)
	{
		if (logits[i] > top)
		{
			top  = logits[i];
			best = i;
		}
	}
	const std::vector<int64_t> shape = { (int64_t) n_vocab };
	const std::string          err   = npy::save(p.dump_logits.c_str(), shape, logits);
	if (!err.empty())
	{
		die("%s", err.c_str());
	}
	printf("prefill: %.3f s, argmax %d (%.6f)\n", now_seconds() - t0, best, (double) top);
	printf("wrote %s [%d] float32\n", p.dump_logits.c_str(), n_vocab);
}

// `--dump-logits FILE.npy` writes the branch rows beside it as
// `FILE.primary.npy`, `FILE.blank.npy`, ... (SPEC_GUIDANCE §3).
static std::string dump_sibling(const std::string & path, const char * what)
{
	const size_t npy = path.size() >= 4 && path.compare(path.size() - 4, 4, ".npy") == 0
	                   ? path.size() - 4 : path.size();
	return path.substr(0, npy) + "." + what + ".npy";
}

static void save_row_or_die(const std::string & path, int n_vocab, const float * row)
{
	const std::vector<int64_t> shape = { (int64_t) n_vocab };
	const std::string          err   = npy::save(path.c_str(), shape, row);
	if (!err.empty())
	{
		die("%s", err.c_str());
	}
	printf("wrote %s [%d] float32\n", path.c_str(), n_vocab);
}

// `yue2 ar --dump-logits`: the goldens' path, one sequence, unchanged.
static int run_ar_dump(const ArParams & p)
{
	Request req;
	double  guidance = 1.0;
	{
		const std::string err = prepare_request(p.request_path, dir_of(p.request_path), p.cot,
		                                        p.has_seed, p.seed, req, guidance);
		if (!err.empty())
		{
			die("%s", err.c_str());
		}
	}
	if (req.has_keep)
	{
		// The row this flag dumps is the *first* semantic step, and with codes
		// kept that step is N — a prefill of the whole kept stretch, which is
		// what --artifacts is for.
		die("--dump-logits dumps the first semantic step, which \"semantic_keep\" moves to "
		    "frame %d; run the request with --artifacts instead", req.keep_frames);
	}

	llama_log_set(quiet_log, nullptr);
	llama_backend_init();

	ggml_backend_dev_t devices[2] = {nullptr, nullptr};
	std::string        backend_name;
	llama_model *      model = load_model(p.model, p.device, p.gpu, backend_name, devices);

	const llama_vocab * vocab   = llama_model_get_vocab(model);
	const int           n_vocab = llama_vocab_n_tokens(vocab);
	if (n_vocab != VOCAB_SIZE)
	{
		die("vocab is %d, the protocol requires exactly %d — wrong GGUF?", n_vocab, VOCAB_SIZE);
	}

	const std::vector<llama_token> prefix_abc = prefix_head(vocab, req.text());

	// Guided: the row worth dumping is the *blended* one of the first semantic
	// step, so the prefixes are the semantic ones and every live branch is
	// prefilled beside the positive sequence (SPEC_GUIDANCE §3).
	//
	// A cfg_score request's first guided row is abc step 0's instead: the
	// positive abc prefix and the negative's, both whole before anything is
	// written (SPEC_NEGATIVE §8.3).
	const bool                            guided = is_guided(req);
	const bool                            score  = score_guided(req);
	const std::vector<GuidanceEntry>      plan   = guidance_plan(req);
	std::vector<std::vector<llama_token>> feeds;
	std::vector<int>                      kinds;   // parallel to feeds, -1 = the positive one
	if (!guided)
	{
		feeds.push_back(prefix_abc);
		kinds.push_back(-1);
	} else if (score) {
		feeds.push_back(prefix_abc);
		kinds.push_back(-1);
		feeds.push_back(prefix_head(vocab, negative_request(req).text()));
		kinds.push_back(BRANCH_BLANK);
	} else {
		if (req.cot != "off" && !req.has_abc)
		{
			die("--dump-logits on a guided request dumps the first *semantic* step, so the "
			    "score has to be in the request's \"abc\" (or cot=off) — writing one is a "
			    "whole decode, which is what --artifacts is for");
		}
		const std::vector<llama_token> abc_ids = req.cot == "off"
		                                         ? std::vector<llama_token>()
		                                         : tokenize(vocab, req.abc, "external abc");
		feeds.push_back(semantic_prefix(prefix_abc, abc_ids));
		kinds.push_back(-1);
		// Only an entry at frame 0 is in force at step 0, and §2.3 keeps
		// "previous" out of one: in practice that is the blank branch alone.
		if (!plan.empty() && plan[0].frame == 0)
		{
			for (int k = 0; k < BRANCH_KINDS; k++)
			{
				if (plan[0].has[k] && curve_needed_from(plan[0].curve[k], 0))
				{
					feeds.push_back(k != BRANCH_BLANK ? semantic_prefix(prefix_abc, abc_ids)
					                : req.replaces_blank() ? negative_prefix(vocab, req, abc_ids)
					                : blank_prefix(vocab, req, abc_ids));
					kinds.push_back(k);
				}
			}
		}
	}

	size_t longest = 0;
	for (size_t i = 0; i < feeds.size(); i++)
	{
		longest = std::max(longest, feeds[i].size());
	}

	llama_context_params cparams = llama_context_default_params();
	cparams.n_ctx     = (uint32_t) (longest + 4) * (uint32_t) feeds.size();
	cparams.n_batch   = (uint32_t) std::max<size_t>(longest, 512);
	cparams.n_ubatch  = cparams.n_batch;
	cparams.n_seq_max = (uint32_t) feeds.size();
	cparams.no_perf   = true;
	if (p.threads > 0)
	{
		cparams.n_threads       = p.threads;
		cparams.n_threads_batch = p.threads;
	}

	llama_context * ctx = llama_init_from_model(model, cparams);
	if (ctx == nullptr)
	{
		die("failed to create the llama context");
	}
	printf("context: %u tokens, %s prefix %zu tokens, batch %u\n",
	       cparams.n_ctx, guided && !score ? "semantic" : "abc", feeds[0].size(), llama_n_batch(ctx));

	llama_batch batch = llama_batch_init((int32_t) llama_n_batch(ctx), 0, 1);
	if (!guided)
	{
		run_dump_logits(ctx, batch, n_vocab, p, prefix_abc);
	} else {
		// Branches first, the positive sequence last: each row is copied out as
		// it is produced, since the next llama_decode overwrites the buffer.
		const double                    t0 = now_seconds();
		std::vector<std::vector<float>> rows(feeds.size());
		for (size_t i = feeds.size(); i > 0; i--)
		{
			llama_pos     pos    = 0;
			const int     last   = decode_feed(ctx, batch, feeds[i - 1], (int) i - 1, pos,
			                                   kinds[i - 1] < 0 ? "primary" : branch_name(kinds[i - 1]));
			const float * logits = llama_get_logits_ith(ctx, last);
			if (logits == nullptr)
			{
				die("llama_get_logits_ith(%d) returned NULL for the %s prefix", last,
				    kinds[i - 1] < 0 ? "primary" : branch_name(kinds[i - 1]));
			}
			rows[i - 1].assign(logits, logits + n_vocab);
		}

		// The blend of §2.1 over the ids the phase's sampler can visit; outside
		// them the file keeps the positive row, so one .npy shows both. Abc step
		// 0 is in the score's header, which cfg_score never guides (SPEC_NEGATIVE
		// §9.2): its blended row is the primary's, as the sampler sees it.
		std::vector<float> blended = rows[0];
		for (int i = 0; i < SPAN_SEM.total() && !score; i++)
		{
			const size_t id  = (size_t) SPAN_SEM.id(i);
			const float  b   = rows[0][id];
			float        acc = b;
			for (size_t k = 1; k < rows.size(); k++)
			{
				acc += (float) curve_at(plan[0].curve[kinds[k]], 0) * (b - rows[k][id]);
			}
			blended[id] = acc;
		}
		printf("prefill: %.3f s, %zu branch%s\n", now_seconds() - t0, rows.size() - 1,
		       rows.size() == 2 ? "" : "es");
		if (req.replaces_blank())
		{
			// The file keeps its name; there is no metadata beside it to carry
			// the text, so the log does (SPEC_NEGATIVE §4).
			printf("dump: the blank row is the negative branch: %s\n", negative_label(req).c_str());
		}
		if (score)
		{
			printf("dump: abc step 0 is in the score's header, which is never guided: the "
			       "blended row is the primary's\n");
		}
		save_row_or_die(p.dump_logits, n_vocab, blended.data());
		for (size_t i = 0; i < rows.size(); i++)
		{
			save_row_or_die(dump_sibling(p.dump_logits, i == 0 ? "primary" : branch_name(kinds[i])),
			                n_vocab, rows[i].data());
		}
	}

	llama_batch_free(batch);
	llama_free(ctx);
	llama_model_free(model);
	llama_backend_free();
	return 0;
}

// The per-phase sampling limits the command line asks for: the caps count kept
// and forced steps like any other (SPEC_KEEP §3), so they are settled before
// anything is validated against them.
static void sampling_caps(const ArBatchParams & p, Sampling & s_abc, Sampling & s_sem)
{
	if (p.max_abc > 0)
	{
		s_abc.max_tokens = p.max_abc;
		s_abc.min_tokens = std::min(s_abc.min_tokens, s_abc.max_tokens);
	}
	if (p.max_semantic > 0)
	{
		s_sem.max_tokens = p.max_semantic;
		s_sem.min_tokens = std::min(s_sem.min_tokens, s_sem.max_tokens);
	}
	if (p.greedy)
	{
		s_abc.temperature = 0;
		s_sem.temperature = 0;
	}
}

// The semantic phase's effective frame cap: what the command line asked for, or
// the protocol's own when it asked for nothing. What a "semantic_keep" and a
// handover leg are held to before anything is decoded.
static int semantic_cap(const ArBatchParams & p)
{
	return p.max_semantic > 0 ? p.max_semantic : sampling_semantic().max_tokens;
}

// Everything after validation: the prefixes, the context sized on them, and the
// decode loop. The model is a parameter and is neither loaded nor freed here,
// so one process can run several generations through one copy of the weights —
// which is what a handover does with its takes and legs (SPEC_HANDOVER §3).
// `states` is already prepared: requests parsed, kept codes read, jobs that
// were rejected marked. Every generation builds its own context, so a run
// through this function is exactly what `yue2 ar` does for the same jobs.
static int ar_decode_jobs(const ArBatchParams & p, const std::vector<ArJob> & jobs,
	std::vector<JobState> & states, std::vector<ArResult> & results, llama_model * model,
	const llama_vocab * vocab, const std::string & card, int parallel, int rejected)
{
	const int n_vocab = llama_vocab_n_tokens(vocab);
	Sampling  s_abc   = sampling_abc();
	Sampling  s_sem   = sampling_semantic();
	sampling_caps(p, s_abc, s_sem);

	// ---- prefixes ----------------------------------------------------------

	uint32_t n_ctx_want = 0;
	size_t   max_feed   = 0;
	for (size_t i = 0; i < jobs.size(); i++)
	{
		JobState & js = states[i];
		if (!js.ok)
		{
			continue;
		}

		const std::string text = js.req.text();
		bool              ascii = true;
		for (size_t k = 0; k < text.size(); k++)
		{
			if ((unsigned char) text[k] >= 0x80)
			{
				ascii = false;
				break;
			}
		}
		if (!ascii)
		{
			fprintf(stderr, "%snote: request text is non-ASCII and is assumed to be NFC "
			                "already (no normalisation is performed)\n", js.tag.c_str());
		}

		js.prefix_abc = prefix_head(vocab, text);

		js.do_abc = js.req.cot != "off" && !js.req.has_abc;

		// A template: the segments, and the token budget of every hole. Both are
		// needed before the context is sized, since the abc phase holds the prefix,
		// every forced token and the hole being written (SPEC_TEMPLATE §3).
		size_t tpl_fed    = 0;   // given + primer tokens
		size_t tpl_emit   = 0;   // of those, the ones that reach score.abc
		size_t tpl_lines  = 0;   // what the holes are expected to write, all told
		size_t tpl_budget = 0;   // the largest single hole budget
		if (js.req.has_tpl)
		{
			js.is_template = true;
			const std::string err = parse_template(js.req.abc_template, js.segs);
			if (!err.empty())
			{
				die("%s%s: \"abc_template\": %s", js.tag.c_str(),
				    jobs[i].request_path.c_str(), err.c_str());
			}
			js.budget.assign(js.segs.size(), 0);
			js.tail_fed.assign(js.segs.size() + 1, 0);
			js.tail_given.assign(js.segs.size() + 1, 0);
			js.tail_holes.assign(js.segs.size() + 1, 0);
			for (size_t k = 0; k < js.segs.size(); k++)
			{
				const TplSeg & seg = js.segs[k];
				if (seg.kind == TPL_CONTINUE)
				{
					// The free tail may run to the phase's own cap, as a plain
					// score would; the guards in continue_token stop it earlier
					// if the slot is smaller than that.
					tpl_lines += (size_t) s_abc.max_tokens;
					continue;
				}
				if (seg.kind != TPL_HOLE && seg.kind != TPL_CHORDS)
				{
					const size_t n = tokenize(vocab, seg.text, "template segment").size();
					tpl_fed += n;
					js.tail_fed[k] = (int) n;
					if (seg.kind == TPL_GIVEN)
					{
						tpl_emit          += n;
						js.tail_given[k]   = (int) n;
					}
					max_feed = std::max(max_feed, n);
					continue;
				}
				js.tail_holes[k] = 1;
				const size_t above = seg.above.empty()
				                     ? 0 : tokenize(vocab, seg.above, "template line").size();
				js.budget[k] = (int) std::min<size_t>(std::max<size_t>(64, 8 * above),
				                                      (size_t) s_abc.max_tokens);
				if (seg.kind == TPL_CHORDS)
				{
					// Its three given lines are fed twice — once out of order to
					// write the line from, once in template order — but never at
					// the same time: the first feed is rolled back. So they are
					// counted once, like any given segment, and the peak is the
					// same as a hole's.
					const size_t n = tokenize(vocab, seg.head, "template segment").size() +
					                 tokenize(vocab, seg.text, "template segment").size();
					tpl_fed          += n;
					tpl_emit         += n;
					js.tail_fed[k]    = (int) n;
					js.tail_given[k]  = (int) n;
					max_feed = std::max(max_feed, n + (size_t) js.budget[k]);
				}
				// The budget is what a hole may *spend*; what it is expected to
				// *keep* is a line about as long as the one above it. Sizing the
				// context on the budgets would ask for an order of magnitude more
				// KV than any real template uses, so the expectation is what the
				// estimate below uses and template_token guards the difference.
				tpl_lines  += std::min<size_t>((size_t) js.budget[k],
				                               std::max<size_t>(64, 2 * above + 16));
				tpl_budget  = std::max(tpl_budget, (size_t) js.budget[k]);
			}
			for (size_t k = js.segs.size(); k > 0; k--)
			{
				js.tail_fed[k - 1]   += js.tail_fed[k];
				js.tail_given[k - 1] += js.tail_given[k];
				js.tail_holes[k - 1] += js.tail_holes[k];
			}
			// A primer works as specified and is kept for that; it just rarely
			// does what it was built for. A hole under a resting vocal line still
			// sees that line's chord symbols, so an intro hole already knows the
			// tune's harmony bar by bar. What a primer adds is the melody, and the
			// model quotes it rather than introducing it.
			if (tpl_fed > tpl_emit)
			{
				fprintf(stderr, "%swarning: the template has a primer block. Shown a section's "
				        "melody ahead of a hole, the model tends to quote it, so an intro primed "
				        "with the verse sounds like an interlude. The chord symbols kept on the "
				        "intro's resting vocal line already tie it to the tune; try without.\n",
				        js.tag.c_str());
			}
		}

		// External ABC: tokenize it here so the semantic prefix matches torch.
		if (js.req.cot != "off" && js.req.has_abc)
		{
			js.abc_ids       = tokenize(vocab, js.req.abc, "external abc");
			js.abc_text      = detokenize(vocab, js.abc_ids);
			js.have_abc_text = true;
			js.header_ok     = header_check(js.abc_text, js.tag);
			for (size_t k = 0; k < js.abc_ids.size(); k++)
			{
				if (js.abc_ids[k] < 0 || js.abc_ids[k] >= EOD)
				{
					die("%sabc id %d at %zu leaves the ordinary text vocabulary",
					    js.tag.c_str(), (int) js.abc_ids[k], k);
				}
			}
		}

		if (js.do_abc && (int) js.prefix_abc.size() + s_abc.max_tokens > CONTEXT)
		{
			die("%sabc prefix %zu + max_tokens %d exceeds the %d context; "
			    "no implicit truncation",
			    js.tag.c_str(), js.prefix_abc.size(), s_abc.max_tokens, CONTEXT);
		}

		// A job that skips the abc phase enters directly in SEMANTIC, and its
		// whole semantic prefix is one prefill.
		const size_t sem_prefix_len = js.prefix_abc.size() + js.abc_ids.size() + 2;
		if (!js.do_abc)
		{
			js.prefix_sem = semantic_prefix(js.prefix_abc, js.abc_ids);
			max_feed = std::max(max_feed, sem_prefix_len);
		}
		max_feed = std::max(max_feed, js.prefix_abc.size());

		if ((int) sem_prefix_len + s_sem.max_tokens > CONTEXT && !js.do_abc)
		{
			die("%ssemantic prefix %zu + max_tokens %d exceeds the %d context; "
			    "no implicit truncation",
			    js.tag.c_str(), sem_prefix_len, s_sem.max_tokens, CONTEXT);
		}

		// The guidance plan and the prefix head of every branch it can open
		// (SPEC_GUIDANCE §4.4/§4.5). Only the head differs between the positive
		// sequence and a branch — the score and the two closing tokens are the
		// same — so the longest head is what the context has to be sized on.
		js.guide = js.req.has_sections ? sections_plan(js.sections) : guidance_plan(js.req);
		js.heads.assign(js.guide.size(), std::vector<llama_token>());
		size_t head_max = js.prefix_abc.size();
		// A cfg_score job's negative lives from abc step 0 on, with no plan entry
		// of its own when cfg_scale is 1: its head is sized for all the same, and
		// covers the score and the semantic phase behind it (SPEC_NEGATIVE §8.2).
		if (!js.guide.empty() || score_guided(js.req))
		{
			// [EOD] + the instruction on its own + [ABC_START], which is what
			// blank_prefix builds; cot=off's is shorter still. A negative branch
			// is a whole head of its own instead (SPEC_NEGATIVE §3, §7) — with
			// the song's lyrics, as long as the positive one or longer.
			head_max = std::max(head_max, js.req.replaces_blank()
			                    ? prefix_head(vocab, negative_request(js.req).text()).size()
			                    : tokenize(vocab, instruction(js.req.cot),
			                               "negative instruction").size() + 2);
			for (size_t k = 0; k < js.guide.size(); k++)
			{
				if (!js.guide[k].has_style)
				{
					continue;
				}
				Request alt = js.req;      // only the tags change: same lyrics, same score
				alt.style   = js.guide[k].style;
				js.heads[k] = prefix_head(vocab, alt.text());
				head_max    = std::max(head_max, js.heads[k].size());
			}
			const size_t longest = head_max + js.abc_ids.size() +
			                       (js.do_abc ? (size_t) s_abc.max_tokens : 0) + 2;
			if ((int) longest + s_sem.max_tokens > CONTEXT)
			{
				die("%sguidance: a branch prefix of %zu tokens + max_tokens %d exceeds the "
				    "%d context; shorten the style text of the entries",
				    js.tag.c_str(), longest, s_sem.max_tokens, CONTEXT);
			}
			if (!js.do_abc)
			{
				// As for the positive sequence: a job that skips the abc phase
				// prefills a whole prefix in one go. A job that writes its score
				// prefills the branches through decode_feed's chunking instead,
				// so n_batch stays where the unguided path put it.
				max_feed = std::max(max_feed, longest);
			}
		}

		// A score the request gave is located already, so the plan is final here
		// — before the context exists. One the model writes is compiled at the
		// end of its abc phase instead (Runner::apply).
		if (js.req.has_sections && !js.do_abc)
		{
			sections_compile(js);
		}

		uint32_t want = (uint32_t) (head_max + js.abc_ids.size() +
		                            (js.do_abc ? (size_t) s_abc.max_tokens : 0) + 2 +
		                            (size_t) s_sem.max_tokens + 8);
		if (js.is_template)
		{
			// A template job's two phases are a max, not a sum: the semantic phase
			// starts from a cleared slot (SPEC_TEMPLATE §3). The abc phase holds
			// the prefix, every forced token and one hole at a time; the emitted
			// score is at most the given tokens plus the hole budgets.
			const size_t sem_est = js.prefix_abc.size() + tpl_emit + tpl_lines + 2;
			const size_t abc_est = js.prefix_abc.size() + tpl_fed + tpl_lines + tpl_budget;
			max_feed = std::max(max_feed, sem_est);
			want     = (uint32_t) (std::max(abc_est, sem_est + (size_t) s_sem.max_tokens) + 8);
			if (want > (uint32_t) CONTEXT)
			{
				die("%sthe template needs %u tokens of context, the model has %d",
				    js.tag.c_str(), want, CONTEXT);
			}
		}
		if (want > (uint32_t) CONTEXT)
		{
			want = (uint32_t) CONTEXT;
		}
		n_ctx_want = std::max(n_ctx_want, want);
	}

	// ---- --prefix-only -----------------------------------------------------
	// The NAR's view of a request: [EOD] text <abc> abc </abc><music>. Complete
	// before any decode when the score is given, so a finished song's codes can
	// be re-rendered under other request text (same score, other style).
	if (p.prefix_only)
	{
		for (size_t i = 0; i < jobs.size(); i++)
		{
			const JobState & js = states[i];
			if (!js.ok)
			{
				continue;
			}
			if (js.do_abc)
			{
				die("%s--prefix-only needs the score in the request's \"abc\" (or cot off); "
				    "generating one is a decode", js.tag.c_str());
			}
			std::error_code ec;
			std::filesystem::create_directories(jobs[i].artifacts, ec);
			if (ec)
			{
				die("cannot create %s: %s", jobs[i].artifacts.c_str(), ec.message().c_str());
			}
			save_i32_or_die(jobs[i].artifacts + "/prefix.npy",
			                std::vector<int32_t>(js.prefix_sem.begin(), js.prefix_sem.end()));
			printf("%swrote:   %s/prefix.npy [%zu] (text %zu, abc %zu ids)\n", js.tag.c_str(),
			       jobs[i].artifacts.c_str(), js.prefix_sem.size(), js.prefix_abc.size() - 2, js.abc_ids.size());
		}
		return rejected == 0 ? 0 : 1;
	}

	// ---- context -----------------------------------------------------------

	// A guided song owns three KV streams: the positive sequence and up to two
	// shadow branches (SPEC_GUIDANCE §4.1). `parallel` keeps meaning "songs
	// decoded side by side" — it is what result.json records — so the stream
	// count is its own number, and it is 3 only when a guided job was accepted.
	bool guided = false;
	for (size_t i = 0; i < jobs.size(); i++)
	{
		// A plain-swap "sections" job is not one of them: its cut drops the old
		// sequence and refills the slot it freed, so no branch is ever live and
		// one stream is the whole of what it needs (SPEC_SECTIONS §4).
		guided = guided || (states[i].ok && !states[i].guide.empty() && !states[i].plain_swap) ||
		         (states[i].ok && score_guided(states[i].req));
	}
	const int n_streams = guided ? BRANCH_KINDS + 1 : parallel;

	llama_context_params cparams = llama_context_default_params();
	cparams.n_ctx     = n_ctx_want * (uint32_t) n_streams;
	cparams.n_batch   = (uint32_t) std::max<size_t>(max_feed, 512);
	cparams.n_ubatch  = cparams.n_batch;
	cparams.n_seq_max = (uint32_t) n_streams;
	cparams.kv_unified = false;     // one KV stream per slot; llama's default
	cparams.no_perf   = true;
	if (p.threads > 0)
	{
		cparams.n_threads       = p.threads;
		cparams.n_threads_batch = p.threads;
	}

	// F16 K and V, both halves, over the padded per-stream context.
	const int    head_dim     = llama_model_n_embd(model) / llama_model_n_head(model);
	const double kv_per_token = (double) llama_model_n_layer(model) *
	                            llama_model_n_head_kv(model) * head_dim * 2 * 2;
	printf("context: %u tokens/slot x %d slot%s%s, batch %u, KV ~%.0f MiB/slot = %.2f GiB\n",
	       n_ctx_want, n_streams, n_streams == 1 ? "" : "s",
	       guided ? " (1 song + up to 2 guidance branches)" : "", cparams.n_batch,
	       kv_per_token * n_ctx_want / 1048576.0,
	       kv_per_token * n_ctx_want * n_streams / 1073741824.0);

	// The cursors read the graph through llama's eval callback. While nothing is
	// armed it asks for no node and the graph is computed in one piece, as without it.
	std::unique_ptr<LyricCursor> cursor;
	std::unique_ptr<CursorView>  view;
	const int                    live = cursor_view_mode(p.live_cursor);
	if (live != CURSOR_OFF ||
	    std::any_of(jobs.begin(), jobs.end(), [](const ArJob & j) { return j.cursor; }))
	{
		cursor.reset(new LyricCursor(model, vocab, live != CURSOR_OFF));
		cparams.cb_eval           = LyricCursor::eval_cb;
		cparams.cb_eval_user_data = cursor.get();
	}

	llama_context * ctx = llama_init_from_model(model, cparams);
	if (ctx == nullptr)
	{
		die("failed to create a %u-token context with %d sequences — "
		    "out of VRAM? lower --parallel", cparams.n_ctx, n_streams);
	}
	// libllama pads n_ctx to a multiple of 256 and n_ctx_seq = n_ctx / n_seq_max
	// up again (llama-context.cpp:288-303), so this can only hold — but every
	// position check downstream depends on it.
	const uint32_t n_ctx_seq = llama_n_ctx_seq(ctx);
	if (n_ctx_seq < n_ctx_want)
	{
		die("llama gave %u tokens per sequence, %u were asked for", n_ctx_seq, n_ctx_want);
	}

	// ---- decode ------------------------------------------------------------

	Runner r;
	r.ctx       = ctx;
	r.vocab     = vocab;
	r.cursor    = cursor.get();
	if (live != CURSOR_OFF)
	{
		view.reset(new CursorView(live));
		g_live_cursor = cursor.get();
		g_cursor_view = view.get();
		r.view        = view.get();
	}
	r.mem       = llama_get_memory(ctx);
	r.batch     = llama_batch_init((int32_t) std::max<uint32_t>(cparams.n_batch,
	                                                            (uint32_t) n_streams), 0, 1);
	r.n_vocab   = n_vocab;
	r.s_abc     = s_abc;
	r.s_sem     = s_sem;
	r.n_ctx_seq = n_ctx_seq;
	r.parallel  = parallel;
	r.n_streams = n_streams;
	r.card      = card;
	r.verify    = p.verify_sampler;
	r.stop_runaway = p.stop_runaway;
	r.continue_on_error = p.continue_on_error;
	r.ace_model  = p.ace_model;
	r.ace_lora   = p.ace_lora;
	r.ace_device = p.device;
	r.ace_gpu    = p.gpu;
	r.jobs      = &jobs;
	r.states    = &states;
	r.results   = &results;
	r.on_job    = &p.on_job;
	r.seqs.resize((size_t) parallel);
	for (int i = 0; i < parallel; i++)
	{
		r.seqs[(size_t) i].slot = i;
		r.seqs[(size_t) i].home = i;
	}

	// SPEC_DRAFT §3.2: the head on the target's device, its context made from the
	// target's parameters, both alive for every job of this context.
	ggml_backend_dev_t head_devices[2] = {nullptr, nullptr};
	llama_model *      head_model      = nullptr;
	Eagle3             head;
	if (!p.draft.file.empty())
	{
		std::string head_backend;
		head_model = load_model(p.draft.file, p.device, p.gpu, head_backend, head_devices);
		const std::string err = eagle3_init(head, head_model, ctx, cparams);
		if (!err.empty())
		{
			die("%s: %s", p.draft.file.c_str(), err.c_str());
		}
		const std::string type = ftype_name(llama_model_ftype(head_model));
		for (size_t i = 0; i < results.size(); i++)
		{
			results[i].draft_type = type;
		}
		printf("draft:   eagle3 %s, target layers %d/%d/%d, K %d, lambda %g, q %s, window %d%s\n",
		       type.c_str(), head.layer[0], head.layer[1], head.layer[2], p.draft.k,
		       p.draft.lambda, p.draft.q_raw ? "raw" : "shaped", p.draft.window,
		       p.draft.extract_only ? " (extract only: nothing is drafted)" : "");
		r.draft = &head;
		r.dp    = p.draft;
		r.draft_q.resize((size_t) p.draft.k);
		r.draft_ids.resize((size_t) p.draft.k);
	}

	for (JobState & js : states)
	{
		if (cursor)
		{
			js.words = lyric_words(js.req.lyrics);
		}
	}

	const double t_ar0 = now_seconds();
	r.run();
	const double ar_seconds = now_seconds() - t_ar0;
	if (view)
	{
		cursor->report();
	}

	if (head_model != nullptr)
	{
		eagle3_free(head);
		llama_model_free(head_model);
	}

	int    ok_jobs = 0;
	double tokens  = 0;
	for (size_t i = 0; i < results.size(); i++)
	{
		if (results[i].ok)
		{
			ok_jobs++;
			tokens += results[i].abc.output_tokens + results[i].semantic.output_tokens;
		}
	}
	if (r.verify)
	{
		printf("ar verify: %lld sampling steps matched the stage-5 sampler exactly\n",
		       r.verified);
	}
	if (jobs.size() > 1 || parallel > 1)
	{
		printf("ar batch: %d/%zu jobs, %.0f tokens in %.2f s = %.2f tok/s aggregate\n",
		       ok_jobs, jobs.size(), tokens, ar_seconds,
		       ar_seconds > 0 ? tokens / ar_seconds : 0);
		printf("ar steps: %d full-width, %d with an idle slot in the middle"
		       " (%.2f vs %.2f ms/step), %d decode calls\n",
		       r.steps_whole, r.steps_holed,
		       r.steps_whole > 0 ? 1000 * r.time_whole / r.steps_whole : 0,
		       r.steps_holed > 0 ? 1000 * r.time_holed / r.steps_holed : 0,
		       r.decodes);
	}

	llama_batch_free(r.batch);
	llama_free(ctx);
	g_live_cursor = nullptr;
	g_cursor_view = nullptr;
	return ok_jobs == (int) jobs.size() ? 0 : 1;
}

// ----------------------------------------------------------- the handover ---

// An earlier render's artifacts as §2 reads them: the semantic stream, the
// score it sang, and the tags it sang them under. Every message names the file
// it is about, because a handover reads several directories and a bare "not a
// .npy file" would not say which.
static std::string load_take(const std::string & dir, HandoverTake & take)
{
	std::string err = read_file(dir + "/score.abc", take.score);
	if (!err.empty())
	{
		return err;
	}
	npy::ArrayI32 sem;
	err = npy::load_i32((dir + "/semantic.npy").c_str(), sem);
	if (!err.empty())
	{
		return strf("%s/semantic.npy: %s", dir.c_str(), err.c_str());
	}
	if (sem.shape.size() != 1)
	{
		return strf("%s/semantic.npy must be a 1-D int32 array, as the NAR's --codec is",
		            dir.c_str());
	}
	for (size_t i = 0; i < sem.data.size(); i++)
	{
		if (sem.data[i] < 0 || sem.data[i] >= CODEC_SIZE)
		{
			return strf("%s/semantic.npy[%zu] = %d is not a codec index in [0, %d)",
			            dir.c_str(), i, (int) sem.data[i], CODEC_SIZE);
		}
	}
	take.codes = sem.data;

	std::string text;
	err = read_file(dir + "/request.json", text);
	if (!err.empty())
	{
		return err;
	}
	json root;
	try
	{
		root = json::parse(text);
	}
	catch (const std::exception & e)
	{
		return strf("%s/request.json: %s", dir.c_str(), e.what());
	}
	const char * key = root.contains("style") && root["style"].is_string() ? "style"
	                 : root.contains("tags")  && root["tags"].is_string()  ? "tags" : nullptr;
	if (key == nullptr)
	{
		return strf("%s/request.json has no \"style\": a take's tags are what it hands over",
		            dir.c_str());
	}
	take.style = root[key].get<std::string>();
	return "";
}

// §2: every take has to sing the base score to the byte — alignment and the
// whole premise depend on it. Run as soon as the base score is known.
static std::string takes_score_check(const std::vector<HandoverTake> & takes,
	const std::string & score, const char * base_name)
{
	for (size_t k = 0; k < takes.size(); k++)
	{
		if (takes[k].dir.empty() || takes[k].score == score)
		{
			continue;
		}
		return strf("%s/score.abc is not the base score (%s) — the two takes have to sing "
		            "the same notes, which is what lets one hand over to the other",
		            takes[k].dir.c_str(), base_name);
	}
	return "";
}

// One take or one leg, through the model this process has already loaded. The
// sub-run is a single job with its own context, so what comes back is bit for
// bit what `yue2 ar` would have produced for that request on its own (§3).
// `js` goes in prepared and comes back with what the run made of it — the score
// it wrote, its prefix, its timings.
static ArResult handover_render(const ArBatchParams & p, const ArJob & job,
	llama_model * model, const llama_vocab * vocab, const std::string & card,
	JobState & js, int max_semantic)
{
	ArBatchParams sub = p;
	sub.parallel      = 1;
	sub.max_semantic  = max_semantic;
	sub.stop_runaway  = false;     // a take without tokens is nothing to hand over

	std::vector<ArJob>    jobs(1, job);
	std::vector<JobState> states(1);
	std::vector<ArResult> out(1);
	states[0] = js;
	ar_decode_jobs(sub, jobs, states, out, model, vocab, card, 1, 0);
	js = states[0];
	if (!out[0].ok)
	{
		die("%s%s", js.tag.c_str(), out[0].error.empty() ? "the take did not render"
		                                                 : out[0].error.c_str());
	}
	return out[0];
}

// The semantic cap one take or leg decodes under: the request's own, and never
// more than the command line asked for. A leg needs only to reach the next cut
// (§5); the last one runs to its natural end, which `want` 0 asks for.
static int handover_cap(const ArBatchParams & p, int want)
{
	if (want <= 0)
	{
		return p.max_semantic;
	}
	return p.max_semantic > 0 ? std::min(p.max_semantic, want) : want;
}

// How far this entry's leg has to decode: 25 frames past the next resolved cut
// in the leg's own clock, or 0 — its natural end — when nothing follows it.
static int handover_want(const std::vector<HandoverEntry> & es, size_t i, int off)
{
	for (size_t k = i + 1; k < es.size(); k++)
	{
		if (es[k].found)
		{
			return es[k].cut - off + HANDOVER_TAIL;
		}
	}
	return 0;
}

// What can be known about an entry before its leg runs (§5): a cut with less
// than the intrusion before it, a take that does not reach the cut at any lag
// the scan could pick, and a leg whose forced history would leave nothing to
// sample under the cap. An `"offset": "auto"` is not measured yet, so each
// check is made at the offset that would suit it best: only a certain failure
// is one here. Takes the engine has not rendered yet are skipped, so this runs
// once before anything is rendered and again once every take is in memory.
static std::string handover_preflight(const std::vector<HandoverEntry> & es,
	const std::vector<HandoverTake> & takes, const ArBatchParams & p, int cap_default)
{
	for (size_t i = 0; i < es.size(); i++)
	{
		const HandoverEntry & h = es[i];
		if (!h.found)
		{
			continue;
		}
		if (h.cut - h.x < 1)
		{
			return strf("\"handover\" entry %zu: a cut at %s has less than the "
			            "%d-frame intrusion before it", i + 1,
			            handover_where(h, h.cut).c_str(), h.x);
		}
		// Least of the take before the intrusion: the smallest offset it could get.
		const int left = h.cut - h.x + (h.auto_off ? HANDOVER_RANGE : -h.offset);
		if (left < 1)
		{
			return strf("\"handover\" entry %zu: a cut at %s with a %d-frame intrusion "
			            "at offset %+d leaves nothing of the take before it", i + 1,
			            handover_where(h, h.cut).c_str(), h.x, h.offset);
		}
		// The frame of the take the cut lands on at the largest offset the entry
		// could end up with. It is both how far into the take the leg reads and
		// how long its forced history is, so it answers two questions: whether
		// the take is long enough, and whether anything is left to sample under
		// the cap. The cap is the longest this leg could run to.
		const int deep = h.cut - (h.auto_off ? HANDOVER_RANGE : h.offset);
		const int cap  = handover_cap(p, handover_want(es, i,
			h.auto_off ? -HANDOVER_RANGE : h.offset));
		if (deep >= (cap > 0 ? cap : cap_default))
		{
			return strf("\"handover\" entry %zu: its %d forced frames leave nothing to sample "
			            "under the %d-step semantic cap", i + 1, deep,
			            cap > 0 ? cap : cap_default);
		}
		// The only check that needs the take itself, so it is also the only one
		// that waits for a take the engine has still to render.
		const HandoverTake & t = takes[h.idx];
		if (!t.codes.empty() && deep > (int) t.codes.size())
		{
			return strf("\"handover\" entry %zu: %s has %zu frames, and the cut at %s needs "
			            "frame %d of it%s", i + 1, t.name().c_str(), t.codes.size(),
			            handover_where(h, h.cut).c_str(), deep,
			            h.auto_off ? " even at the largest offset the scan can pick" : "");
		}
	}
	return "";
}

// SPEC_HANDOVER: render one take per style from one score, then at each cut run
// the incoming style's renderer over a forced history — its own take up to x
// frames before the cut, then the last x frames of the song so far — and keep
// what it samples from the cut on. The model is loaded once; every take and
// every leg is a single-job decode through it.
//
// Order matters: every file the request names is read, and every check that can
// be made without decoding is made, before anything is rendered (§3). The one
// exception is a request that writes its own score — then the base take has to
// exist before a label can be resolved or a take's score compared.
static int run_handover(const ArBatchParams & p, const ArJob & job, JobState & top,
	ArResult & result, llama_model * model, const llama_vocab * vocab, const std::string & card)
{
	const double                 t0 = now_seconds();
	std::vector<HandoverEntry> & es = top.req.handover;
	std::vector<HandoverTake>    takes;
	double                       spent = 0;   // semantic decode seconds, takes and legs

	// The cap a leg is held to when neither the command line nor the next cut
	// gives one: the same one load_keep_codes holds a "semantic_keep" to.
	const int sem_cap = semantic_cap(p);

	// The base request is the request as it stands without the handover; the
	// takes and the legs are it with another `style`, and it is what the
	// artifacts of the whole run record (§3, §6).
	JobState base;
	base.req              = top.req;
	base.req.has_handover = false;
	base.req.handover.clear();
	base.req.handover_json = json();
	base.req.base_take.clear();
	base.tag              = "[take_0] ";
	if (job.trace)
	{
		printf("--guidance-trace: a handover decodes no guidance branches; nothing traced\n");
	}

	// ---- every file the request names, before anything is rendered ----------

	{
		HandoverTake t;
		t.style = top.req.style;
		t.label = top.req.base_take.empty() ? "take_0" : top.req.base_take;
		t.dir   = top.req.base_take.empty()
		          ? std::string() : request_relative(job.base_dir, top.req.base_take);
		takes.push_back(t);
	}
	std::string          score;   // "" until the base score is known
	std::vector<int32_t> song;
	if (!top.req.base_take.empty())
	{
		const std::string err = load_take(takes[0].dir, takes[0]);
		if (!err.empty())
		{
			die("%s: \"base_take\": %s", job.request_path.c_str(), err.c_str());
		}
		score = takes[0].score;
		song  = takes[0].codes;
		// The tags the base take was rendered under are not necessarily the
		// request's: a leg that hands back to the base renders under the
		// request's `style` over that take's history, which is what §2 means by
		// "back to the request's own style". Worth saying out loud.
		if (takes[0].style != top.req.style)
		{
			fprintf(stderr, "warning: \"base_take\" was rendered under other tags than this "
			        "request's, so a leg that hands back to it sings the request's:\n"
			        "  base_take: %s\n  request:   %s\n", takes[0].style.c_str(),
			        top.req.style.c_str());
		}
		takes[0].style = top.req.style;
	}
	// What the engine would write as score.abc for this request, which is what a
	// take's own score.abc is: the comparison is of scores, not of request text,
	// so the request that produced the base take is never refused over a stray
	// newline (§2).
	if (top.req.has_abc)
	{
		base.abc_ids  = tokenize(vocab, top.req.abc, "external abc");
		base.abc_text = detokenize(vocab, base.abc_ids);
		if (!score.empty() && base.abc_text != score)
		{
			die("%s: \"base_take\": %s/score.abc is not the score the request gives in "
			    "\"abc\" — a handover has one score", job.request_path.c_str(),
			    takes[0].dir.c_str());
		}
		score = base.abc_text;
	}

	// Which take takes over at each entry, and the directories they name.
	for (size_t i = 0; i < es.size(); i++)
	{
		HandoverEntry & h = es[i];
		h.x = handover_x(h.seconds);
		if (!h.take.empty())
		{
			const std::string dir = request_relative(job.base_dir, h.take);
			size_t            at  = takes.size();
			for (size_t k = 0; k < takes.size(); k++)
			{
				at = takes[k].dir == dir ? k : at;
			}
			if (at == takes.size())
			{
				HandoverTake t;
				t.label               = h.take;
				t.dir                 = dir;
				const std::string err = load_take(dir, t);
				if (!err.empty())
				{
					die("%s: \"handover\" entry %zu: %s", job.request_path.c_str(),
					    i + 1, err.c_str());
				}
				takes.push_back(t);
			}
			h.idx = at;
			continue;
		}
		if (!h.has_style || h.style == top.req.style)
		{
			// Back to the request's own style is the base take, which is also
			// what an entry naming that style word for word asks for (§2).
			h.idx = 0;
			continue;
		}
		size_t at = takes.size();
		for (size_t k = 0; k < takes.size(); k++)
		{
			at = takes[k].dir.empty() && takes[k].style == h.style ? k : at;
		}
		if (at == takes.size())
		{
			HandoverTake t;
			t.style = h.style;
			t.label = strf("take_%zu", takes.size());
			takes.push_back(t);
		}
		h.idx = at;
	}

	// ---- the base take: the song up to the first cut ------------------------

	const char * base_name = top.req.base_take.empty() ? "the one this run wrote"
	                                                   : top.req.base_take.c_str();
	if (!score.empty())
	{
		// Everything is knowable: the takes are of one score, and so are the
		// cuts, before a single token is decoded.
		const std::string err = takes_score_check(takes, score, base_name);
		if (!err.empty())
		{
			die("%s: %s", job.request_path.c_str(), err.c_str());
		}
	}
	if (song.empty())
	{
		ArJob bj      = job;
		bj.artifacts  = job.artifacts + "/take_0";
		bj.trace      = false;
		const ArResult r = handover_render(p, bj, model, vocab, card, base,
		                                   handover_cap(p, 0));
		song           = r.codes;
		score          = base.abc_text;
		takes[0].codes = song;             // the base take, which the legs read
		takes[0].score = score;
		spent         += r.semantic.seconds;
		printf("handover: take_0 (the request's own style): %zu frames in %.1f s = "
		       "%.1f tok/s\n", song.size(), r.semantic.seconds, r.semantic.output_tps);
		const std::string err = takes_score_check(takes, score, base_name);
		if (!err.empty())
		{
			die("%s: %s", job.request_path.c_str(), err.c_str());
		}
	} else {
		// The prefix the NAR reads is the base request's, not the take's (§5),
		// so it is built here exactly as a given-score job builds it.
		base.req.abc       = score;
		base.req.has_abc   = true;
		base.abc_ids       = tokenize(vocab, score, "base take score");
		base.abc_text      = detokenize(vocab, base.abc_ids);
		base.have_abc_text = true;
		base.prefix_abc    = prefix_head(vocab, base.req.text());
		base.prefix_sem    = semantic_prefix(base.prefix_abc, base.abc_ids);
		printf("handover: base take %s: %zu frames of an earlier render, %zu abc ids\n",
		       takes[0].label.c_str(), song.size(), base.abc_ids.size());
	}
	base.req.abc     = score;
	base.req.has_abc = true;

	// ---- where the cuts are, and whether the legs can be played -------------

	handover_locate(score, es);
	{
		std::string err = handover_cuts_check(es);
		if (err.empty())
		{
			err = handover_preflight(es, takes, p, sem_cap);
		}
		if (!err.empty())
		{
			die("%s: %s", job.request_path.c_str(), err.c_str());
		}
	}

	// ---- the takes the engine renders itself, in order of first use ---------

	for (size_t k = 1; k < takes.size(); k++)
	{
		if (!takes[k].dir.empty())
		{
			printf("handover: %s: %zu frames of an earlier render\n",
			       takes[k].label.c_str(), takes[k].codes.size());
			continue;
		}
		JobState js;
		js.req       = base.req;       // one score, one seed: only the tags differ
		js.req.style = takes[k].style;
		js.tag       = strf("[%s] ", takes[k].name().c_str());

		ArJob tj     = job;
		tj.artifacts = job.artifacts + "/" + takes[k].label;
		tj.trace     = false;
		const ArResult r = handover_render(p, tj, model, vocab, card, js, handover_cap(p, 0));
		takes[k].codes = r.codes;
		takes[k].score = score;
		spent         += r.semantic.seconds;
		printf("handover: %s: %zu frames in %.1f s = %.1f tok/s\n", takes[k].name().c_str(),
		       r.codes.size(), r.semantic.seconds, r.semantic.output_tps);
	}
	{
		// Every take is in memory now, so the checks that needed one are made
		// before the first leg rather than being found half way through the song.
		const std::string err = handover_preflight(es, takes, p, sem_cap);
		if (!err.empty())
		{
			die("%s: %s", job.request_path.c_str(), err.c_str());
		}
	}

	// ---- the legs -----------------------------------------------------------

	bool   ended = false;    // the song ended before a cut; every later entry too
	bool   lost  = false;    // a label before this one was not found
	size_t prev  = 0;        // the entry the last leg was decoded for, 1-based
	for (size_t i = 0; i < es.size(); i++)
	{
		HandoverEntry & h = es[i];
		if (!h.found)
		{
			h.note = lost ? std::string("not resolved: an earlier entry's label was not found")
			              : strf("the base score has no %% %s %d", h.section.c_str(), h.nth);
			lost   = true;
			printf("handover: entry %zu: %s — skipped\n", i + 1, h.note.c_str());
			continue;
		}
		if (ended || (size_t) h.cut > song.size())
		{
			ended  = true;
			h.note = strf("the song ends at frame %zu, before the cut at %d",
			              song.size(), h.cut);
			printf("handover: entry %zu: %s — skipped\n", i + 1, h.note.c_str());
			continue;
		}
		const HandoverTake & t = takes[h.idx];
		if (h.auto_off)
		{
			const OffsetFit fit = handover_offset(song, t.codes, h.cut);
			h.offset    = fit.offset;
			h.z         = fit.z;
			h.hits      = fit.hits;
			h.has_z     = true;
			h.confident = fit.confident;
			h.measured  = fit.measured;
			if (!fit.confident)
			{
				fprintf(stderr, "warning: \"handover\" entry %zu: no lag of %s stands out at "
				        "frame %d (the best is %+d, z %.1f of %.0f wanted, %d frames agree of "
				        "%d) — handing over at offset 0; the two takes may not be of one "
				        "score\n", i + 1, t.name().c_str(), h.cut, fit.measured, fit.z,
				        HANDOVER_MIN_Z, fit.hits, HANDOVER_MIN_HITS);
			}
		}

		// How far this leg decodes, and what it is forced through. A failure
		// here is an error, not a skip: the leg before this one was cut short to
		// reach this entry, so skipping it would end the song there in silence.
		const int   cap = handover_cap(p, handover_want(es, i, h.offset));
		std::vector<int32_t> keep;
		std::string err = handover_keep(song, t.codes, h.cut, h.x, h.offset, keep);
		if (err.empty() && (int) keep.size() >= (cap > 0 ? cap : sem_cap))
		{
			err = strf("its %zu forced frames leave nothing to sample under the %d-step "
			           "semantic cap", keep.size(), cap > 0 ? cap : sem_cap);
		}
		if (!err.empty())
		{
			if (prev > 0)
			{
				die("%s: \"handover\" entry %zu cannot be played at the offset measured for "
				    "it (%+d): %s — and entry %zu's leg was already cut short to reach it, "
				    "so the song would end there", job.request_path.c_str(), i + 1, h.offset,
				    err.c_str(), prev);
			}
			die("%s: \"handover\" entry %zu cannot be played at the offset measured for it "
			    "(%+d): %s", job.request_path.c_str(), i + 1, h.offset, err.c_str());
		}

		JobState js;
		js.req             = base.req;   // same lyrics, same score, same seed
		js.req.style       = t.style;
		js.req.has_keep    = true;
		js.req.keep_frames = (int) keep.size();
		js.keep_codes      = keep;
		js.keep_name       = t.name();
		js.no_files        = true;       // the codes are handed back in memory (§5)
		js.tag             = strf("[leg %zu] ", i + 1);

		ArJob lj     = job;
		lj.trace     = false;
		const ArResult r = handover_render(p, lj, model, vocab, card, js, cap);
		if (r.codes.size() < keep.size())
		{
			die("%sthe leg came back with %zu frames, fewer than the %zu it was given",
			    js.tag.c_str(), r.codes.size(), keep.size());
		}

		h.reached = true;
		h.gave    = (int) (r.codes.size() - keep.size());
		song.resize((size_t) h.cut);
		song.insert(song.end(), r.codes.begin() + (long) keep.size(), r.codes.end());
		spent += r.semantic.seconds;
		prev   = i + 1;
		printf("handover: leg %zu: frame %d <- %s, offset %+d", i + 1, h.cut, t.name().c_str(),
		       h.offset);
		if (h.has_z && h.confident)
		{
			printf(" (z %.1f, %d frames agree)", h.z, h.hits);
		} else if (h.has_z) {
			printf(" (not believed: best %+d, z %.1f, %d frames agree)", h.measured, h.z,
			       h.hits);
		}
		// The leg's own tok/s counts the forced frames as steps (SPEC_KEEP §3);
		// what this line reports is the frames it sampled, over the same wall
		// time, so a leg and a take can be compared.
		printf(", x %d, %d new frames in %.1f s = %.1f frames/s, song %zu frames\n",
		       h.x, h.gave, r.semantic.seconds,
		       r.semantic.seconds > 0 ? h.gave / r.semantic.seconds : 0, song.size());
	}

	// ---- the song, and what became of every entry ---------------------------

	const json handover = json_handover(es, takes);

	// The abc phase is the base take's; the semantic numbers describe the song
	// that came out of it, over every take and leg this run decoded.
	GenStats st_sem       = base.st_sem;
	st_sem.output_tokens  = (int) song.size();
	st_sem.content_tokens = (int) song.size();
	st_sem.prefix_tokens  = (int) base.prefix_sem.size();
	st_sem.seconds        = spent;
	st_sem.output_tps     = spent > 0 ? song.size() / spent : 0;

	{
		// request.json is the request as it was given, the handover block and
		// the base take included, so the song reproduces from its own artifacts
		// directory (§6).
		Request art       = base.req;
		art.has_handover  = true;
		art.handover_json = top.req.handover_json;
		art.base_take     = top.req.base_take;

		Artifacts a;
		a.dir           = job.artifacts;
		a.req           = &art;
		a.st_abc        = &base.st_abc;
		a.abc_ids       = base.abc_ids;
		a.prefix_sem    = base.prefix_sem;
		a.codes         = song;
		a.abc_text      = base.abc_text;
		a.have_abc_text = true;
		a.header_ok     = score_header_missing(base.abc_text).empty();
		a.handover      = &handover;
		write_artifacts(a);
	}
	printf("handover: %zu take%s, %zu leg%s, %zu frames in %.1f s (%.1f s of decode)\n",
	       takes.size(), takes.size() == 1 ? "" : "s", es.size(), es.size() == 1 ? "" : "s",
	       song.size(), now_seconds() - t0, spent);
	printf("artifacts: %s (abc %zu ids, semantic %zu codes)\n", job.artifacts.c_str(),
	       base.abc_ids.size(), song.size());

	result.prefix_sem.assign(base.prefix_sem.begin(), base.prefix_sem.end());
	result.codes      = song;
	result.abc        = base.st_abc;
	result.semantic   = st_sem;
	result.seed       = base.req.seed;
	result.cot        = base.req.cot;
	result.cfg_scale  = 1.0;
	result.card       = card;
	result.ok         = true;
	result.parallel   = 1;
	result.batch_jobs = 1;
	return 0;
}

static void usage(const char * argv0)
{
	fprintf(stderr,
	        "usage: %s -m MODEL.gguf --request song.json --artifacts DIR\n"
	        "       %s -m MODEL.gguf --requests jobs.json [--parallel N]\n"
	        "        [--seed N] [--cot full|melody|off] [--gpu N] [--cpu]\n"
	        "        [--threads N] [--dump-logits FILE.npy] [--greedy]\n"
	        "        [--max-abc N] [--max-semantic N] [--continue-on-error]\n"
	        "        [--verify-sampler] [--guidance-trace] [--stop-runaway]\n"
	        "        [--no-cursor-trace] [--live-cursor[=tty|plain]]\n"
	        "        [--ace ACE.gguf]   ACE Music's language model, for a request with \"writers\"\n"
	        "        [--ace-lora LORA.safetensors[:S]]\n"
	        "        [--prefix-only]   the request carries its \"abc\": write prefix.npy, decode nothing\n"
	        "        [--draft HEAD.gguf [--draft-k 2] [--draft-lambda 1] [--draft-q shaped|raw]\n"
	        "         [--draft-window N] [--draft-trace]]\n", argv0, argv0);
}

} // namespace

std::string Runaway::describe() const
{
	return strf("runaway score: stopped at %d tokens, %s. Score kept, no audio", tokens,
	            trigger == "tokens" ? "close to the token limit without an end"
	            : strf("the last %d of its %d Vocal bars have no note", unsung, bars).c_str());
}

std::string load_jobs_file(const std::string & path, bool need_out, std::vector<ArJob> & jobs)
{
	std::string text;
	{
		const std::string err = read_file(path, text);
		if (!err.empty())
		{
			return err;
		}
	}
	json root;
	try
	{
		root = json::parse(text);
	}
	catch (const std::exception & e)
	{
		return strf("%s: %s", path.c_str(), e.what());
	}
	if (!root.is_array() || root.empty())
	{
		return strf("%s: expected a non-empty JSON array of jobs", path.c_str());
	}

	for (size_t i = 0; i < root.size(); i++)
	{
		const json & e = root[i];
		if (!e.is_object())
		{
			return strf("%s: job %zu is not an object", path.c_str(), i + 1);
		}
		ArJob job;
		for (json::const_iterator it = e.begin(); it != e.end(); ++it)
		{
			const std::string & key = it.key();
			if (key == "seed")
			{
				if (!it.value().is_number_unsigned() ||
				    it.value().get<uint64_t>() >= (uint64_t) 1 << 63)
				{
					return strf("%s: job %zu: \"seed\" must be an integer in [0, 2**63)",
					            path.c_str(), i + 1);
				}
				job.has_seed = true;
				job.seed     = it.value().get<uint64_t>();
				continue;
			}
			if (!it.value().is_string())
			{
				return strf("%s: job %zu: \"%s\" must be a string",
				            path.c_str(), i + 1, key.c_str());
			}
			const std::string value = it.value().get<std::string>();
			if (key == "request")
			{
				job.request_path = value;
			} else if (key == "out") {
				job.out = value;
			} else if (key == "artifacts") {
				job.artifacts = value;
			} else if (key == "noise") {
				job.noise_path = value;
			} else {
				return strf("%s: job %zu: unknown key \"%s\" (request, out, artifacts, "
				            "seed, noise)", path.c_str(), i + 1, key.c_str());
			}
		}
		if (job.request_path.empty())
		{
			return strf("%s: job %zu needs a \"request\"", path.c_str(), i + 1);
		}
		// SPEC_KEEP §2: for a batch, a relative path inside a request resolves
		// against the batch file, which is the one the paths around it are
		// written beside.
		job.base_dir = dir_of(path);
		if (need_out && job.out.empty())
		{
			return strf("%s: job %zu needs an \"out\"", path.c_str(), i + 1);
		}
		if (!need_out && job.artifacts.empty())
		{
			return strf("%s: job %zu needs an \"artifacts\" directory", path.c_str(), i + 1);
		}
		jobs.push_back(job);
	}

	// Two jobs writing one path would race in the AR loop and silently overwrite
	// each other's artifacts — a usage error, caught before anything loads.
	for (size_t i = 0; i < jobs.size(); i++)
	{
		for (size_t k = i + 1; k < jobs.size(); k++)
		{
			if (!jobs[i].out.empty() && jobs[i].out == jobs[k].out)
			{
				return strf("%s: jobs %zu and %zu share the output \"%s\"",
				            path.c_str(), i + 1, k + 1, jobs[i].out.c_str());
			}
			if (!jobs[i].artifacts.empty() && jobs[i].artifacts == jobs[k].artifacts)
			{
				return strf("%s: jobs %zu and %zu share the artifacts directory \"%s\"",
				            path.c_str(), i + 1, k + 1, jobs[i].artifacts.c_str());
			}
		}
	}
	return "";
}

ArParams parse_ar_args(const char * argv0, int argc, char ** argv)
{
	ArParams p;
	for (int i = 1; i < argc; i++)
	{
		const std::string a = argv[i];
		if (a == "-m" || a == "--model")
		{
			p.model = need(argc, argv, i);
		} else if (a == "--request") {
			p.request_path = need(argc, argv, i);
		} else if (a == "--requests") {
			p.requests = need(argc, argv, i);
		} else if (a == "--artifacts") {
			p.artifacts = need(argc, argv, i);
		} else if (a == "--ace") {
			p.ace_model = need(argc, argv, i);
		} else if (a == "--ace-lora") {
			p.ace_lora.push_back(lora::parse_arg(need(argc, argv, i), "--ace-lora"));
		} else if (a == "--dump-logits") {
			p.dump_logits = need(argc, argv, i);
		} else if (a == "--device") {
			p.device = need(argc, argv, i);
		} else if (a == "--cpu") {
			p.device = "cpu";
		} else if (a == "--gpu") {
			p.gpu = atoi(need(argc, argv, i));
		} else if (a == "--threads") {
			p.threads = atoi(need(argc, argv, i));
		} else if (a == "--parallel") {
			p.parallel = atoi(need(argc, argv, i));
		} else if (a == "--seed") {
			p.has_seed = true;
			p.seed     = parse_seed_arg("--seed", need(argc, argv, i));
		} else if (a == "--cot") {
			p.cot = need(argc, argv, i);
		} else if (a == "--greedy") {
			p.greedy = true;
		} else if (a == "--continue-on-error") {
			p.continue_on_error = true;
		} else if (a == "--verify-sampler") {
			p.verify_sampler = true;
		} else if (a == "--stop-runaway") {
			p.stop_runaway = true;
		} else if (a == "--guidance-trace") {
			p.guidance_trace = true;
		} else if (a == "--prefix-only") {
			p.prefix_only = true;
		} else if (a == "--max-abc") {
			p.max_abc = parse_positive_arg("--max-abc", need(argc, argv, i));
		} else if (a == "--max-semantic") {
			p.max_semantic = parse_positive_arg("--max-semantic", need(argc, argv, i));
		} else if (parse_live_cursor_arg(a, p.live_cursor)) {
			continue;
		} else if (a == "--no-cursor-trace") {
			p.cursor_trace = false;
		} else if (parse_draft_arg(a, argc, argv, i, p.draft)) {
			continue;
		} else if (a == "-h" || a == "--help") {
			usage(argv0);
			exit(0);
		} else {
			usage(argv0);
			die("unknown argument %s", a.c_str());
		}
	}

	if (p.model.empty() || (p.request_path.empty() == p.requests.empty()))
	{
		usage(argv0);
		die("-m and exactly one of --request / --requests are required");
	}
	if (p.requests.empty() && p.artifacts.empty() && p.dump_logits.empty())
	{
		usage(argv0);
		die("give --artifacts DIR, or --dump-logits FILE.npy");
	}
	if (!p.requests.empty() && !p.dump_logits.empty())
	{
		usage(argv0);
		die("--dump-logits is a single-request path; use --request");
	}
	check_draft_args(p.draft, p.live_cursor);
	if (!p.draft.file.empty() && !p.dump_logits.empty())
	{
		die("--draft does not support --dump-logits");
	}
	return p;
}

bool parse_draft_arg(const std::string & a, int argc, char ** argv, int & i, DraftParams & d)
{
	if (a == "--draft")
	{
		d.file = need(argc, argv, i);
	} else if (a == "--draft-k") {
		d.k = parse_positive_arg("--draft-k", need(argc, argv, i));
	} else if (a == "--draft-lambda") {
		const char * text = need(argc, argv, i);
		char *       endp = nullptr;
		d.lambda = strtod(text, &endp);
		if (endp == text || *endp != '\0')
		{
			die("--draft-lambda must be a number (got \"%s\")", text);
		}
	} else if (a == "--draft-q") {
		const std::string q = need(argc, argv, i);
		if (q != "shaped" && q != "raw")
		{
			die("--draft-q must be shaped or raw");
		}
		d.q_raw = q == "raw";
	} else if (a == "--draft-window") {
		d.window = parse_int_arg("--draft-window", need(argc, argv, i), 0);
	} else if (a == "--draft-trace") {
		d.trace = true;
	} else if (a == "--draft-extract-only") {
		d.extract_only = true;
	} else {
		return false;
	}
	return true;
}

void check_draft_args(const DraftParams & d, int live_cursor)
{
	if (!d.file.empty() && live_cursor != CURSOR_OFF)
	{
		die("--live-cursor does not support --draft");
	}
	// The flags still parse in a -DYUE2_EAGLE3=OFF build, so scripts keep working
	// until they actually ask for a head.
	if (!d.file.empty() && !eagle3_built)
	{
		die("yue2: built without EAGLE-3 support (-DYUE2_EAGLE3=ON)");
	}
	if (d.k < 1 || d.k > 8)
	{
		die("--draft-k must be in [1, 8]");
	}
	if (!(d.lambda >= 1) || !std::isfinite(d.lambda))
	{
		die("--draft-lambda must be a number >= 1 (1 = exact)");
	}
	if (d.window < 0)
	{
		die("--draft-window must be >= 0 (0 = the whole song)");
	}
	if (d.file.empty() && (d.trace || d.extract_only))
	{
		die("--draft-trace and --draft-extract-only need --draft");
	}
	if (!d.file.empty() && !std::filesystem::exists(d.file))
	{
		die("%s does not exist", d.file.c_str());
	}
}

std::string load_ace_job(const std::string & path, AceJob & job)
{
	Request     req;
	std::string err = parse_request(path, dir_of(path), req);
	if (!err.empty())
	{
		return err;
	}
	err = validate_request(req);
	if (err.empty() && (req.has_abc || req.has_tpl || req.has_handover || req.cot != "full"))
	{
		err = "ACE writes a whole score of its own: no \"abc\", \"abc_template\", \"handover\" or \"cot\" other than full";
	}
	if (!err.empty())
	{
		return strf("%s: %s", path.c_str(), err.c_str());
	}
	// ("semantic_keep" and "base_take" need options that were refused above.)
	std::string ignored;
	const std::pair<bool, const char *> options[] = {
		{ req.score_temperature > 0,    "score_temperature (ACE's is \"score_sampling\" in \"ace\")" },
		{ req.cfg_score != 1.0,         "cfg_score" },
		{ req.has_cfg,                  "cfg_scale" },
		{ req.has_negative,             "negative_style" },
		{ req.negative_lyrics,          "negative_lyrics" },
		{ req.has_guidance,             "guidance" },
		{ req.has_sections,             "sections" },
		{ req.has_writers,              "writers (it writes the whole score here)" },
	};
	for (const std::pair<bool, const char *> & o : options)
	{
		if (o.first)
		{
			ignored += (ignored.empty() ? "" : ", ") + std::string(o.second);
		}
	}
	if (!ignored.empty())
	{
		fprintf(stderr, "warning: %s: ACE's score does not use %s\n", path.c_str(), ignored.c_str());
	}
	return ace_job(req, job);
}

int run_ar_batch(const ArBatchParams & p, const std::vector<ArJob> & jobs,
	std::vector<ArResult> & results)
{
	if (jobs.empty())
	{
		die("run_ar_batch: no jobs");
	}
	if (p.parallel < 1 || p.parallel > 256)
	{
		die("--parallel must be in [1, 256] (llama caps sequences at LLAMA_MAX_SEQ)");
	}

	std::vector<JobState> states(jobs.size());
	results.assign(jobs.size(), ArResult());

	// The semantic limit, before validation rather than after it: the kept
	// frames of SPEC_KEEP count against it, and a keep that leaves nothing to
	// sample is a request error like any other (§2). The abc limit is the decode
	// loop's own business and is settled there.
	const int sem_cap = semantic_cap(p);

	// ---- validation, before anything loads (SPEC_BATCH §3.1) ----------------

	llama_log_set(quiet_log, nullptr);      // looking at a device's memory brings its backend up

	int  rejected   = 0;
	bool ace_wanted = false;
	auto reject = [&](size_t i, const std::string & err)
	{
		if (!p.continue_on_error)
		{
			die("%s", err.c_str());
		}
		fprintf(stderr, "error: %s%s\n", states[i].tag.c_str(), err.c_str());
		states[i].ok     = false;
		results[i].ok    = false;
		results[i].error = err;
		rejected++;
	};

	for (size_t i = 0; i < jobs.size(); i++)
	{
		JobState & js = states[i];
		if (jobs.size() > 1)
		{
			const std::string & shown = jobs[i].out.empty() ? jobs[i].artifacts : jobs[i].out;
			const size_t        slash = shown.find_last_of('/');
			js.tag = strf("[%zu/%zu %s] ", i + 1, jobs.size(),
			              slash == std::string::npos ? shown.c_str() : shown.c_str() + slash + 1);
		}
		const std::string err = prepare_request(jobs[i].request_path, jobs[i].base_dir, p.cot,
			jobs[i].has_seed, jobs[i].has_seed ? jobs[i].seed : 0, js.req, js.guidance);
		if (!err.empty())
		{
			reject(i, err);
			continue;
		}
		// SPEC_ACE §2: what ACE will be asked, and its file, before anything loads.
		if (writers_want_ace(js.req))
		{
			AceJob      job;
			std::string ace_err = ace_job(js.req, job);
			ace_err = ace_err.empty() ? ace_check(job) : ace_err;
			ace_err = ace_err.empty() && p.ace_model.empty() ? "\"writers\" with ACE needs its model: --ace FILE" : ace_err;
			ace_err = ace_err.empty() ? ace_model_error(p.ace_model) : ace_err;
			if (ace_err.empty() && !ace_wanted)
			{
				ace_check_adapters(p.ace_model, p.ace_lora);      // an unusable adapter ends the run here
				ace_wanted = true;
			}
			// Beside YuE2's weights at least; ace_open looks again when the score gets there.
			std::error_code ec;
			const uint64_t  own = std::filesystem::file_size(p.model, ec);
			if (ace_err.empty() && !ec && !p.prefix_only)
			{
				ace_err = ace_memory_error(p.ace_model, p.device, p.gpu, true, own);
			}
			if (!ace_err.empty())
			{
				reject(i, strf("%s: %s", jobs[i].request_path.c_str(), ace_err.c_str()));
				continue;
			}
		}
		// SPEC_HANDOVER §2: not in a batch for now. A handover is several
		// generations of its own, each with the context to itself, so it has
		// nothing to share with the songs beside it.
		if (js.req.has_handover && jobs.size() > 1)
		{
			reject(i, strf("%s: \"handover\" is not supported in a batch of %zu songs — "
			               "render it on its own", jobs[i].request_path.c_str(), jobs.size()));
			continue;
		}
		// --prefix-only asks for the NAR's view of the request and decodes
		// nothing, which for a handover is the base request's prefix (§5). The
		// base take's score stands in for the "abc" it would otherwise need.
		if (p.prefix_only && js.req.has_handover && !js.req.base_take.empty() && !js.req.has_abc)
		{
			const std::string dir  = request_relative(jobs[i].base_dir, js.req.base_take);
			const std::string read = read_file(dir + "/score.abc", js.req.abc);
			if (!read.empty())
			{
				reject(i, strf("%s: \"base_take\": %s", jobs[i].request_path.c_str(),
				               read.c_str()));
				continue;
			}
			js.req.has_abc = true;
		}
		// The sections a request names (SPEC_SECTIONS §2). A score the request
		// gave is already written, so its labels are located here — which is what
		// makes a section landing inside the kept frames a request error like any
		// other, before anything touches the GPU (§4).
		if (js.req.has_sections)
		{
			js.sections   = js.req.sections;
			js.plain_swap = sections_plain_swap(js.req.sections);
			if (js.req.has_abc)
			{
				sections_locate(js.req.abc, js.sections);
				sections_frames(js.sections);
				const std::string sec_err = sections_keep_check(js.req, js.sections);
				if (!sec_err.empty())
				{
					reject(i, strf("%s: %s", jobs[i].request_path.c_str(), sec_err.c_str()));
					continue;
				}
			}
		}
		// The earlier render's codes (SPEC_KEEP §2). Read here, so a bad file is
		// one more rejected job rather than a death in the middle of a batch,
		// and so nothing has touched the GPU yet.
		if (js.req.has_keep)
		{
			const std::string keep_err = load_keep_codes(js.req, jobs[i].base_dir,
				sem_cap, js.keep_codes, js.keep_name);
			if (!keep_err.empty())
			{
				js.keep_codes.clear();
				reject(i, strf("%s: %s", jobs[i].request_path.c_str(), keep_err.c_str()));
			}
		}
	}

	if (!p.ace_lora.empty() && !ace_wanted)
	{
		fprintf(stderr, "warning: --ace-lora is not used: no request here has ACE in \"writers\"\n");
	}

	// SPEC_GUIDANCE §2.4: a guided job needs the whole context to itself, since
	// its shadow branches are the other KV streams. The decode runs at the
	// *clamped* parallel — one job of a `yue2 batch --parallel 4` is still a
	// single song — so that is what the jobs are held to.
	int parallel = std::min<int>(p.parallel, (int) jobs.size() - rejected);
	if (parallel > 1)
	{
		for (size_t i = 0; i < jobs.size(); i++)
		{
			if (states[i].ok && (is_guided(states[i].req) || states[i].req.has_writers))
			{
				reject(i, strf("%s: %s needs --parallel 1 (this batch decodes %d songs "
				               "side by side)", jobs[i].request_path.c_str(),
				               is_guided(states[i].req) ? "guidance" : "\"writers\"", parallel));
			}
		}
		parallel = std::min<int>(parallel, (int) jobs.size() - rejected);
	}

	// SPEC_DRAFT §1: what a draft head cannot speculate for. The flags are the
	// whole run's, so they are fatal; a request is one more rejected job.
	if (!p.draft.file.empty())
	{
		const std::string err = draft_params_error(p.greedy, p.verify_sampler, p.prefix_only, parallel);
		if (!err.empty())
		{
			die("%s", err.c_str());
		}
		for (size_t i = 0; i < jobs.size(); i++)
		{
			const std::string req_err = states[i].ok ? draft_request_error(states[i].req) : "";
			if (!req_err.empty())
			{
				reject(i, strf("%s: %s", jobs[i].request_path.c_str(), req_err.c_str()));
			}
		}
	}

	if (rejected == (int) jobs.size())
	{
		fprintf(stderr, "error: every job was rejected; nothing to decode\n");
		return 1;
	}

	// ---- model -------------------------------------------------------------

	llama_backend_init();

	ggml_backend_dev_t devices[2] = {nullptr, nullptr};
	std::string        backend_name;
	llama_model *      model = load_model(p.model, p.device, p.gpu, backend_name, devices, p.prefix_only);

	const llama_vocab * vocab   = llama_model_get_vocab(model);
	const int           n_vocab = llama_vocab_n_tokens(vocab);
	if (n_vocab != VOCAB_SIZE)
	{
		// sample_step indexes MUSIC_END and the codec range directly; a smaller
		// vocab would read and write out of bounds.
		die("vocab is %d, the protocol requires exactly %d — wrong GGUF?", n_vocab, VOCAB_SIZE);
	}

	// SPEC_HANDOVER: a handover is a driver of its own — it renders a take per
	// style and a leg per cut through the model just loaded, and the artifacts
	// it writes are the song those legs add up to.
	const int rc = !p.prefix_only && states[0].ok && states[0].req.has_handover
		? run_handover(p, jobs[0], states[0], results[0], model, vocab, backend_name)
		: ar_decode_jobs(p, jobs, states, results, model, vocab, backend_name,
		                 parallel, rejected);

	if (states[0].req.has_handover && results[0].ok && p.on_job)
	{
		p.on_job(0);
	}

	llama_model_free(model);
	llama_backend_free();
	return rc;
}

// ------------------------------------------------------------- yue2 trace ---

TraceParams parse_trace_args(const char * argv0, int argc, char ** argv)
{
	const auto usage = [&]()
	{
		fprintf(stderr,
		        "usage: %s -m AR.gguf --artifacts DIR [--artifacts DIR ...]\n"
		        "        [--gpu N] [--cpu] [--threads N]\n"
		        "\n"
		        "  Writes cursor_trace.npy, cursor_map.json and score_map.json (which word and note is\n"
		        "  sung when) for finished songs, from the prefix.npy, semantic.npy, score.abc and\n"
		        "  request.json in each DIR. Nothing is generated and no other file is touched; the\n"
		        "  three files are replaced if they are there.\n"
		        "\n"
		        "  stdout has one JSON line per DIR, as each is done: \"status\" is \"ok\", or \"error\"\n"
		        "  with the reason in \"error\". Exit code 1 if any DIR failed.\n", argv0);
	};
	TraceParams p;
	for (int i = 1; i < argc; i++)
	{
		const std::string a = argv[i];
		if (a == "-m" || a == "--model")
		{
			p.model = need(argc, argv, i);
		} else if (a == "--artifacts") {
			p.artifacts.push_back(need(argc, argv, i));
		} else if (a == "--device") {
			p.device = need(argc, argv, i);
		} else if (a == "--cpu") {
			p.device = "cpu";
		} else if (a == "--gpu") {
			p.gpu = atoi(need(argc, argv, i));
		} else if (a == "--threads") {
			p.threads = atoi(need(argc, argv, i));
		} else if (a == "-h" || a == "--help") {
			usage();
			exit(0);
		} else {
			usage();
			die("unknown argument %s", a.c_str());
		}
	}
	if (p.model.empty() || p.artifacts.empty())
	{
		usage();
		die("-m and at least one --artifacts are required");
	}
	return p;
}

// A finished song as its artifacts directory has it.
struct TraceSong
{
	std::string              dir;
	std::string              lyrics;      // request.json's
	bool                     has_score = false;
	std::string              score;       // score.abc
	std::vector<llama_token> prefix;
	std::vector<llama_token> codes;       // as token ids
	size_t                   abc_start = 0;   // of `prefix`: where ABC_START and ABC_END are
	size_t                   abc_end   = 0;
};

static std::string trace_load_ids(const std::string & path, std::vector<int32_t> & out)
{
	npy::ArrayI32     a;
	const std::string err = npy::load_i32(path.c_str(), a);
	if (!err.empty())
	{
		std::error_code ec;
		return std::filesystem::exists(path, ec) ? path + ": " + err : err;
	}
	if (a.shape.size() != 1)
	{
		return path + ": not a plain list of tokens (a 1-D array)";
	}
	out = a.data;
	return "";
}

// Everything that can be said without the model. Returns "" or why the song cannot be traced.
static std::string trace_load(TraceSong & s)
{
	std::error_code ec;
	if (!std::filesystem::is_directory(s.dir, ec))
	{
		return "there is no such directory, or it cannot be read";
	}
	std::string text;
	std::string err = read_file(s.dir + "/request.json", text);
	if (!err.empty())
	{
		return err;
	}
	const json root = json::parse(text, nullptr, false);
	if (!root.is_object() || !root.contains("lyrics") || !root["lyrics"].is_string())
	{
		return "request.json is not a song request with \"lyrics\"";
	}
	if ((root.contains("handover") && !root["handover"].is_null()) || std::filesystem::exists(s.dir + "/handover.json", ec))
	{
		return "this is a handover song, joined from several takes, and was never sung in one piece under one prompt; "
		       "trace the takes instead";
	}
	s.lyrics = root["lyrics"].get<std::string>();

	std::vector<int32_t> ids;
	if (!std::filesystem::exists(s.dir + "/semantic.npy", ec))
	{
		return "there is no semantic.npy: this song was never sung";
	}
	err = trace_load_ids(s.dir + "/semantic.npy", ids);
	if (!err.empty())
	{
		return err;
	}
	if (ids.empty())
	{
		return "semantic.npy is empty: there is nothing to trace";
	}
	for (const int32_t code : ids)
	{
		if (code < 0 || code >= CODEC_SIZE)
		{
			return strf("semantic.npy holds %d, which is not a codec index in [0, %d)", (int) code, CODEC_SIZE);
		}
		s.codes.push_back((llama_token) code + CODEC_OFFSET);
	}

	err = trace_load_ids(s.dir + "/prefix.npy", ids);
	if (!err.empty())
	{
		return err;
	}
	s.prefix.assign(ids.begin(), ids.end());
	// [EOD] text [ABC_START] score [ABC_END] [MUSIC_START], text and score of ordinary tokens.
	const auto special = [&](size_t from)
	{
		while (from < s.prefix.size() && s.prefix[from] >= 0 && s.prefix[from] < EOD)
		{
			from++;
		}
		return from;
	};
	s.abc_start = special(1);
	s.abc_end   = special(s.abc_start + 1);
	if (s.abc_end + 2 != s.prefix.size() || s.prefix[0] != EOD || s.prefix[s.abc_start] != ABC_START ||
	    s.prefix[s.abc_end] != ABC_END || s.prefix.back() != MUSIC_START)
	{
		return "prefix.npy is not a YuE2 prompt (text, score, start of the music)";
	}
	if (s.prefix.size() + s.codes.size() > (size_t) CONTEXT)
	{
		return strf("the song is too long to read in one piece: %zu tokens of prompt and %zu frames, the model takes %d in all",
		            s.prefix.size(), s.codes.size(), CONTEXT);
	}

	s.has_score = std::filesystem::exists(s.dir + "/score.abc", ec);
	return s.has_score ? read_file(s.dir + "/score.abc", s.score) : "";
}

// The text of prefix tokens [a, b), byte for byte what the cursor's offsets count in.
static std::string trace_text(const llama_vocab * vocab, const TraceSong & s, size_t a, size_t b)
{
	std::string out;
	for (size_t i = a; i < b; i++)
	{
		out += token_text(vocab, s.prefix[i]);
	}
	return out;
}

// Are the lyrics and the score in the directory the ones the model had before it? The files that are
// written point into both. Returns "" or what differs.
static std::string trace_check(const llama_vocab * vocab, const TraceSong & s)
{
	const std::string score = trace_text(vocab, s, s.abc_start + 1, s.abc_end);
	if (!s.has_score && !score.empty())
	{
		return "there is no score.abc, but the song was sung from a score";
	}
	if (s.has_score && score.empty())
	{
		return "there is a score.abc, but the song was sung without a score";
	}
	if (s.score != score)
	{
		const size_t n  = std::min(s.score.size(), score.size());
		const size_t at = (size_t) (std::mismatch(score.begin(), score.begin() + (std::ptrdiff_t) n, s.score.begin()).first - score.begin());
		return strf("score.abc is not the score the song was sung from (first difference in line %d): "
		            "was it edited afterwards?", 1 + (int) std::count(score.begin(), score.begin() + (std::ptrdiff_t) at, '\n'));
	}

	const std::string text = trace_text(vocab, s, 1, s.abc_start);
	const std::string key  = "\n[Lyrics]\n";
	const size_t      k    = text.find(key);
	if (k == std::string::npos)
	{
		return "prefix.npy has no [Lyrics] in it";
	}
	if (text.compare(k + key.size(), std::string::npos, s.lyrics + "\n") != 0)
	{
		return "the lyrics in request.json are not the ones the song was sung from: were they edited afterwards?";
	}
	return "";
}

// The three files, made in a directory of their own inside the song's and moved into place when all
// are complete. The trace goes last: where it is, the maps are too. Returns an error, empty when written.
static std::string trace_write(const std::string & dir, const std::vector<float> & rows, const LyricWords & w,
	const LyricCursor & c, const ScoreMap & map)
{
	static const char * const names[] = { "score_map.json", "cursor_map.json", "cursor_trace.npy" };
	std::error_code ec;
	for (const char * name : names)
	{
		if (std::filesystem::is_directory(dir + "/" + name, ec))
		{
			return std::string(name) + " is a directory";
		}
	}
	// A run that was killed may have left one behind.
	int n = 0;
	while (n < 100 && !std::filesystem::create_directory(strf("%s/.yue2-trace-%d", dir.c_str(), n), ec) && !ec)
	{
		n++;
	}
	if (ec || n == 100)
	{
		return "cannot write into " + dir + (ec ? ": " + ec.message() : "");
	}
	const std::string tmp = strf("%s/.yue2-trace-%d", dir.c_str(), n);
	std::string       err = cursor_write(tmp, rows, w, c);
	err = err.empty() ? score_map_write(tmp + "/score_map.json", "", w, map, stderr) : err;
	for (const char * name : names)
	{
		if (!err.empty())
		{
			break;
		}
		if (std::filesystem::exists(tmp + "/" + name, ec))
		{
			std::filesystem::rename(tmp + "/" + name, dir + "/" + name, ec);
		} else {
			// A song without a score or words has no score map; one that is there is not this song's.
			std::filesystem::remove(dir + "/" + name, ec);
		}
		err = ec ? strf("cannot replace %s/%s: %s", dir.c_str(), name, ec.message().c_str()) : "";
	}
	std::filesystem::remove_all(tmp, ec);
	return err;
}

int run_trace(const TraceParams & p)
{
	int        failed = 0;
	const auto report = [&](const std::string & dir, const std::string & err, const json & more)
	{
		json line = json::object();
		line["artifacts"] = dir;
		line["status"]    = err.empty() ? "ok" : "error";
		if (!err.empty())
		{
			line["error"] = err;
			fprintf(stderr, "error: %s: %s\n", dir.c_str(), err.c_str());
			failed++;
		}
		line.update(more);
		printf("%s\n", line.dump(-1, ' ', false, json::error_handler_t::replace).c_str());
		fflush(stdout);
	};

	std::vector<TraceSong> songs;
	size_t                 longest = 0;
	for (const std::string & dir : p.artifacts)
	{
		TraceSong s;
		s.dir = dir;
		const std::string err = trace_load(s);
		if (!err.empty())
		{
			report(dir, err, json::object());
			continue;
		}
		longest = std::max(longest, s.prefix.size() + s.codes.size());
		songs.push_back(s);
	}
	if (songs.empty())
	{
		return 1;
	}

	llama_log_set(quiet_log, nullptr);
	llama_backend_init();
	ggml_backend_dev_t  devices[2] = {nullptr, nullptr};
	std::string         backend_name;
	llama_model *       model = load_model(p.model, p.device, p.gpu, backend_name, devices, false, stderr);
	const llama_vocab * vocab = llama_model_get_vocab(model);
	if (llama_vocab_n_tokens(vocab) != VOCAB_SIZE)
	{
		die("vocab is %d, the protocol requires exactly %d — wrong GGUF?", llama_vocab_n_tokens(vocab), VOCAB_SIZE);
	}

	LyricCursor          cursor(model, vocab, false);
	llama_context_params cparams = llama_context_default_params();
	cparams.n_ctx             = (uint32_t) longest;
	cparams.n_batch           = 512;
	cparams.n_ubatch          = cparams.n_batch;
	cparams.no_perf           = true;
	cparams.cb_eval           = LyricCursor::eval_cb;
	cparams.cb_eval_user_data = &cursor;
	if (p.threads > 0)
	{
		cparams.n_threads       = p.threads;
		cparams.n_threads_batch = p.threads;
	}
	llama_context * ctx = llama_init_from_model(model, cparams);
	if (ctx == nullptr)
	{
		die("failed to create a context of %zu tokens — out of VRAM?", longest);
	}

	std::vector<JobState> states(1);
	Runner                r;
	r.ctx    = ctx;
	r.vocab  = vocab;
	r.cursor = &cursor;
	r.mem    = llama_get_memory(ctx);
	r.batch  = llama_batch_init((int32_t) cparams.n_batch, 0, 1);
	r.states = &states;
	Seq q;
	q.job = 0;
	for (const TraceSong & s : songs)
	{
		const double       t0 = now_seconds();
		std::vector<float> rows;
		json               done = json::object();
		std::string        err  = trace_check(vocab, s);
		if (err.empty())
		{
			states[0].prefix_sem = s.prefix;
			states[0].words      = lyric_words(s.lyrics);
			q.history            = s.codes;
			err = r.cursor_replay(q, rows);
			err = err.empty() ? "" : "the model could not read the song: " + err;
		}
		if (err.empty())
		{
			const ScoreMap map = score_map(cursor, states[0].words);
			err = trace_write(s.dir, rows, states[0].words, cursor, map);
			done["frames"]       = s.codes.size();
			done["words"]        = states[0].words.words.size();
			done["notes"]        = cursor.notes().begin.size();
			done["mapped_notes"] = map.sung.note.size();
			done["seconds"]      = std::round((now_seconds() - t0) * 1000) / 1000;
		}
		report(s.dir, err, err.empty() ? done : json::object());
	}

	llama_batch_free(r.batch);
	llama_free(ctx);
	llama_model_free(model);
	llama_backend_free();
	return failed == 0 ? 0 : 1;
}

int run_ar(const ArParams & p, ArResult * out)
{
	if (!p.dump_logits.empty())
	{
		if (p.guidance_trace)
		{
			printf("--guidance-trace: --dump-logits decodes one step into no artifacts "
			       "directory; nothing traced\n");
		}
		return run_ar_dump(p);
	}

	ArBatchParams bp;
	bp.model             = p.model;
	bp.ace_model         = p.ace_model;
	bp.ace_lora          = p.ace_lora;
	bp.device            = p.device;
	bp.gpu               = p.gpu;
	bp.threads           = p.threads;
	bp.greedy            = p.greedy;
	bp.cot               = p.cot;
	bp.max_abc           = p.max_abc;
	bp.max_semantic      = p.max_semantic;
	bp.continue_on_error = p.continue_on_error;
	bp.verify_sampler    = p.verify_sampler;
	bp.prefix_only       = p.prefix_only;
	bp.stop_runaway      = p.stop_runaway;
	bp.live_cursor       = p.live_cursor;
	bp.draft             = p.draft;

	std::vector<ArJob> jobs;
	if (p.requests.empty())
	{
		ArJob job;
		job.request_path = p.request_path;
		job.base_dir     = dir_of(p.request_path);
		job.artifacts    = p.artifacts;
		job.has_seed     = p.has_seed;
		job.seed         = p.seed;
		job.trace        = p.guidance_trace;
		job.cursor       = p.cursor_trace;
		jobs.push_back(job);
		bp.parallel = 1;
	} else {
		const std::string err = load_jobs_file(p.requests, false, jobs);
		if (!err.empty())
		{
			die("%s", err.c_str());
		}
		bp.parallel = p.parallel;
		// A --seed on the command line is the default for jobs that name none;
		// --guidance-trace is for every job of the batch that is guided.
		for (size_t i = 0; i < jobs.size(); i++)
		{
			if (p.has_seed && !jobs[i].has_seed)
			{
				jobs[i].has_seed = true;
				jobs[i].seed     = p.seed;
			}
			jobs[i].trace  = p.guidance_trace;
			jobs[i].cursor = p.cursor_trace;
		}
	}

	std::vector<ArResult> results;
	const int             rc = run_ar_batch(bp, jobs, results);
	if (out != nullptr && !results.empty())
	{
		*out = results[0];
	}
	return rc;
}
