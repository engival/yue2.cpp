// The score map. score_map.hpp has the what; this file the how.

#include "score_map.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <utility>

namespace
{

// Costs of the path, in nats, tuned on 7 songs against words heard in their audio
// (STATUS_CURSOR.md). FLOOR and SHARPNESS turn attention into evidence.
const double FLOOR       = 0.05;
const double SHARPNESS   = 0.5;
const double HOLD        = 2.0;   // another note on the same word
const double HOLD_REST   = 1.5;   // ... with a rest in between, on top
const double SKIP        = 1.5;   // each word left out, words in brackets free
const double SKIP_ECHO   = 2.0;   // leaving out words in brackets, however many
const double NO_REST     = 0.7;   // into another line without a rest
const double REST_INSIDE = 1.0;   // a rest inside a line
const double JUMP        = 9.0;   // to the start of any line
const double JUMP_BACK   = 1.0;   // ... an earlier one, on top
const int    REACH       = 8;     // words a plain step can go ahead

const double NEVER = -std::numeric_limits<double>::infinity();

// A way from one word to another between two notes: its cost, and its odds.
struct Step
{
	int    from;
	int    to;
	double cost[2];   // without a rest between the notes, and with one
	double odds[2];
};

// The length a note or rest states: 2 of "z2", 0.5 of "z/2" and "z/", 1 of "z".
double length_units(const std::string & text)
{
	const size_t at    = text.find_first_of("0123456789/");
	const size_t slash = text.find('/');
	double       n     = at == std::string::npos || at == slash ? 1 : atoi(text.c_str() + at);
	if (slash != std::string::npos)
	{
		const int d = atoi(text.c_str() + slash + 1);
		n /= d > 0 ? d : 2;
	}
	return n;
}

// The same word of every copy of a line gets one number: the head does not tell copies apart.
std::vector<int> copies(const LyricWords & w)
{
	std::map<std::pair<std::string, int>, int> seen;
	std::vector<int>                           id;
	for (size_t i = 0; i < w.words.size(); i++)
	{
		std::string text;
		for (const char c : w.lines[(size_t) w.word_line[i]])
		{
			if (isalnum((unsigned char) c) || c == ' ' || (unsigned char) c >= 0x80)
			{
				text += (char) tolower((unsigned char) c);
			}
		}
		const size_t end = text.find_last_not_of(' ');
		text.resize(end == std::string::npos ? 0 : end + 1);
		id.push_back(seen.emplace(std::make_pair(text, (int) i - w.line_word0[(size_t) w.word_line[i]]), (int) seen.size()).first->second);
	}
	return id;
}

// Per line: all its words are in brackets.
std::vector<char> echo_lines(const LyricWords & w)
{
	std::vector<char> echo(w.lines.size(), 1);
	for (size_t i = 0; i < w.words.size(); i++)
	{
		const std::string & line = w.lines[(size_t) w.word_line[i]];
		const auto          to   = line.begin() + w.word_begin[i];
		if (std::count(line.begin(), to, '(') <= std::count(line.begin(), to, ')'))
		{
			echo[(size_t) w.word_line[i]] = 0;
		}
	}
	return echo;
}

} // namespace

SungNotes sung_notes(const std::string & score, const ScoreNotes & notes)
{
	SungNotes    s;
	const size_t unit = score.find("\nL:");
	const int    whole = unit == std::string::npos ? 8 : atoi(score.c_str() + score.find('/', unit) + 1);
	const double beat = whole / 4.0;
	std::string  tied;       // the pitch the last note is tied to
	double       rest = 0;
	for (size_t i = 0; i < notes.begin.size(); i++)
	{
		if (notes.voice[i] != "Vocal")
		{
			continue;
		}
		const std::string text = score.substr((size_t) notes.begin[i], (size_t) (notes.end[i] - notes.begin[i]));
		if (strchr("ZXzx", text[0]) != nullptr)
		{
			rest += isupper((unsigned char) text[0]) ? whole : length_units(text);
			continue;
		}
		const size_t      letter = text.find_first_not_of("^_=");
		const std::string pitch  = text.substr(letter, text.find_first_not_of(",'", letter + 1) - letter);
		if (pitch != tied || s.note.empty())
		{
			s.note.push_back((int) i);
			s.rest.push_back(rest * 2 >= beat);
			rest = 0;
		}
		tied = text.back() == '-' ? pitch : "";
	}
	return s;
}

ScoreWords score_words(const std::vector<float> & looked, const SungNotes & sung, const LyricWords & w)
{
	ScoreWords   out;
	const size_t K = sung.note.size();
	const size_t W = w.words.size();
	if (K == 0 || W == 0)
	{
		return out;
	}

	// The evidence, summed over the copies of a line.
	const std::vector<int> copy = copies(w);
	std::vector<double>    seen(K * W);       // log
	std::vector<double>    pooled(W);
	for (size_t k = 0; k < K; k++)
	{
		std::fill(pooled.begin(), pooled.end(), 0.0);
		for (size_t i = 0; i < W; i++)
		{
			pooled[(size_t) copy[i]] += looked[k * W + i];
		}
		for (size_t i = 0; i < W; i++)
		{
			seen[k * W + i] = SHARPNESS * std::log(pooled[(size_t) copy[i]] + FLOOR);
		}
	}

	// Every step there is. `must` counts the words before each that are not in an echo line.
	const std::vector<char> echo = echo_lines(w);
	std::vector<int>        must(1, 0);
	for (size_t i = 0; i < W; i++)
	{
		must.push_back(must.back() + !echo[(size_t) w.word_line[i]]);
	}
	const auto starts = [&](int i)
	{
		return w.line_word0[(size_t) w.word_line[(size_t) i]] == i;
	};
	std::vector<Step> steps;
	for (int i = 0; i < (int) W; i++)
	{
		for (int j = 0; j < (int) W; j++)
		{
			const bool cross = w.word_line[(size_t) i] != w.word_line[(size_t) j];
			Step       s     = { i, j, { NEVER, NEVER }, { 0, 0 } };
			if (i == j)
			{
				s.cost[0] = -HOLD;
				s.cost[1] = -HOLD - HOLD_REST;
			} else if (j > i) {
				const int    left = must[(size_t) j] - must[(size_t) i + 1];
				const double skip = left * SKIP + (j - i - 1 > left ? SKIP_ECHO : 0);
				if (j - i <= REACH || skip <= REACH * SKIP)
				{
					s.cost[0] = -skip - (cross ? NO_REST : 0);
					s.cost[1] = -skip - (cross ? 0 : REST_INSIDE);
				}
			}
			if (starts(j) && (cross || j < i))
			{
				const double jump = -JUMP - (j < i ? JUMP_BACK : 0);
				s.cost[0] = std::max(s.cost[0], jump - NO_REST);
				s.cost[1] = std::max(s.cost[1], jump);
			}
			if (s.cost[1] > NEVER)
			{
				s.odds[0] = std::exp(s.cost[0]);
				s.odds[1] = std::exp(s.cost[1]);
				steps.push_back(s);
			}
		}
	}

	// The best path, and forwards the probability of each word.
	std::vector<double> best(W);
	std::vector<double> next(W);
	std::vector<int>    from(K * W, 0);
	std::vector<double> odds(K * W);           // the evidence again, the largest of a note 1
	std::vector<double> ahead(K * W, 0.0);
	const auto          scale = [W](double * p, bool sum)
	{
		double z = 0;
		for (size_t i = 0; i < W; i++)
		{
			z = sum ? z + p[i] : std::max(z, p[i]);
		}
		for (size_t i = 0; i < W && z > 0; i++)
		{
			p[i] /= z;
		}
	};
	for (size_t k = 0; k < K; k++)
	{
		const double top = *std::max_element(seen.begin() + (std::ptrdiff_t) (k * W), seen.begin() + (std::ptrdiff_t) ((k + 1) * W));
		for (size_t i = 0; i < W; i++)
		{
			odds[k * W + i] = std::exp(seen[k * W + i] - top);
		}
	}
	for (size_t i = 0; i < W; i++)
	{
		const double start = i == 0 ? 0 : starts((int) i) ? -std::min(JUMP, must[i] * SKIP) : NEVER;
		best[i]  = start + seen[i];
		ahead[i] = std::exp(start) * odds[i];
	}
	scale(ahead.data(), true);
	for (size_t k = 1; k < K; k++)
	{
		const int      r   = sung.rest[k];
		double *       now = ahead.data() + k * W;
		const double * was = now - W;
		std::fill(next.begin(), next.end(), NEVER);
		for (const Step & s : steps)
		{
			const double x = best[(size_t) s.from] + s.cost[r];
			if (x > next[(size_t) s.to])
			{
				next[(size_t) s.to]         = x;
				from[k * W + (size_t) s.to] = s.from;
			}
			now[s.to] += was[s.from] * s.odds[r];
		}
		for (size_t i = 0; i < W; i++)
		{
			best[i] = next[i] + seen[k * W + i];
			now[i] *= odds[k * W + i];
		}
		scale(now, true);
	}

	out.word.resize(K);
	out.confidence.resize(K);
	out.word[K - 1] = (int) (std::max_element(best.begin(), best.end()) - best.begin());
	for (size_t k = K - 1; k > 0; k--)
	{
		out.word[k - 1] = from[k * W + (size_t) out.word[k]];
	}

	// Backwards, which makes `ahead` the probability given all of the score.
	std::vector<double> back(W, 1.0);
	for (size_t k = K - 1; k > 0; k--)
	{
		std::fill(next.begin(), next.end(), 0.0);
		for (const Step & s : steps)
		{
			next[(size_t) s.from] += s.odds[(size_t) sung.rest[k]] * back[(size_t) s.to] * odds[k * W + (size_t) s.to];
		}
		back.swap(next);
		scale(back.data(), false);
		double * p = ahead.data() + (k - 1) * W;
		for (size_t i = 0; i < W; i++)
		{
			p[i] *= back[i];
		}
		scale(p, true);
	}
	for (size_t k = 0; k < K; k++)
	{
		out.confidence[k] = (float) ahead[k * W + (size_t) out.word[k]];
	}
	out.prob.swap(ahead);
	return out;
}

std::vector<LyricSection> lyric_sections(const LyricWords & w)
{
	std::vector<LyricSection>  out;
	std::map<std::string, int> count;
	size_t                     eol   = 0;
	size_t                     open  = 0;       // the sections the next words belong to: this one on
	bool                       above = false;   // the line above is a tag
	for (size_t bol = 0; bol < w.lyrics.size(); bol = eol + 1)
	{
		eol = std::min(w.lyrics.find('\n', bol), w.lyrics.size());
		const int         line = eol > bol ? w.byte_line[bol] : -1;
		const std::string text = lyric_tag(w.lyrics.substr(bol, eol - bol));
		if (!text.empty())
		{
			LyricSection s;
			s.tag = text;
			s.nth = ++count[text];
			open = above ? open : out.size();
			out.push_back(s);
		}
		for (size_t i = open; i < out.size() && line >= 0; i++)
		{
			out[i].line     = out[i].line < 0 ? line : out[i].line;
			out[i].line_end = line + 1;
		}
		above = !text.empty();
	}
	return out;
}

void place_sections(std::vector<LyricSection> & sections, const ScoreWords & words, const SungNotes & sung,
	const std::string & score, const ScoreNotes & notes, const LyricWords & w)
{
	for (LyricSection & s : sections)
	{
		if (s.line < 0)
		{
			continue;
		}
		// The first time a good part of it is sung in one go. A few notes on its words before the
		// song goes back to earlier lines are a stray, or a refrain sung once more than written.
		std::vector<std::pair<int, int>> runs;       // first sung note, how many are on its words
		int                              most = 0;
		bool                             back = true;
		for (size_t k = 0; k < words.word.size(); k++)
		{
			const int line = w.word_line[(size_t) words.word[k]];
			if (line >= s.line && line < s.line_end)
			{
				if (back)
				{
					runs.push_back({ (int) k, 0 });
				}
				most = std::max(most, ++runs.back().second);
				back = false;
			}
			back = back || line < s.line;
		}
		if (runs.empty())
		{
			continue;
		}
		s.sung = std::find_if(runs.begin(), runs.end(), [most](const std::pair<int, int> & r) { return r.second * 2 >= most; })->first;
		const size_t k = (size_t) s.sung;
		double p = 0;
		for (size_t i = 0; i < w.words.size(); i++)
		{
			p += w.word_line[i] >= s.line && w.word_line[i] < s.line_end ? words.prob[k * w.words.size() + i] : 0;
		}
		s.confidence = (float) p;

		// The block the note is in: from its "V: Vocal" line to the next V: or % line.
		const size_t at    = (size_t) notes.begin[(size_t) sung.note[k]];
		const size_t block = score.rfind("\nV:", at) + 1;
		const size_t label = score.rfind("\n% ", at);
		s.score_line = 1 + (int) std::count(score.begin(), score.begin() + (std::ptrdiff_t) block, '\n');
		if (label != std::string::npos)
		{
			s.label = score.substr(label + 3, score.find('\n', label + 1) - label - 3);
		}
		const size_t end = std::min({ score.find("\nV:", at), score.find("\n%", at), score.size() });
		bool written = false;       // notes or rests since the last bar line: "||" and "|:" end no bar
		for (size_t i = block; i < end; i++)
		{
			const int note = notes.byte_note[i];
			int       n    = 0;
			if (score[i] == '|')
			{
				n       = written;
				written = false;
			} else if (note >= 0) {
				written = true;
				// Bars of rest written as one ("Z3|") count as that many.
				if (score[i] == 'Z' || score[i] == 'X')
				{
					n = (int) length_units(score.substr(i, (size_t) notes.end[(size_t) note] - i)) - 1;
				}
			}
			s.bars += n;
			s.bar  += i < at ? n : 0;
		}
	}
}

ScoreMap score_map(const LyricCursor & c, const LyricWords & w)
{
	ScoreMap m;
	m.sung = sung_notes(c.score(), c.notes());
	if (m.sung.note.empty() || w.words.empty())
	{
		return ScoreMap();
	}
	m.words    = score_words(c.looked(m.sung.note, w), m.sung, w);
	m.sections = lyric_sections(w);
	place_sections(m.sections, m.words, m.sung, c.score(), c.notes(), w);
	return m;
}
