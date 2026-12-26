// yue2-cursor-words — how the lyric and score cursors count words, lines and notes
// (src/lyric_cursor.hpp). No model, no device.
//
//	build_cursor/yue2-cursor-words
//
// Exit 0 = every case passed.

#include "lyric_cursor.hpp"

#include <cstdio>
#include <string>

namespace
{

int failures = 0;
int checked  = 0;

void expect(const char * what, const std::string & got, const std::string & want)
{
	checked++;
	if (got != want)
	{
		failures++;
		printf("FAIL %s\n  got  %s\n  want %s\n", what, got.c_str(), want.c_str());
	}
}

// "word|word / word|word": the words of each line; the offsets must agree with them.
std::string words(const std::string & lyrics)
{
	const LyricWords w = lyric_words(lyrics);
	std::string      out;
	for (size_t i = 0; i < w.words.size(); i++)
	{
		const std::string & line = w.lines[(size_t) w.word_line[i]];
		const size_t        a    = (size_t) w.word_begin[i];
		if (line.substr(a, (size_t) w.word_end[i] - a) != w.words[i])
		{
			out += "<bad offsets>";
		}
		out += i == 0 ? "" : w.word_line[i] != w.word_line[i - 1] ? " / " : "|";
		out += w.words[i];
	}
	return out;
}

// "voice:note voice:note"
std::string notes(const std::string & score)
{
	const ScoreNotes n = score_notes(score);
	std::string      out;
	for (size_t i = 0; i < n.begin.size(); i++)
	{
		out += (i == 0 ? "" : " ") + n.voice[i] + ":" +
		       score.substr((size_t) n.begin[i], (size_t) (n.end[i] - n.begin[i]));
	}
	return out;
}

} // namespace

int main()
{
	expect("tags and blank lines", words("[Verse 1]\nOne, two\n\n[Outro]\n three-four \n"), "One|two / three|four");
	expect("echo", words("Stay (stay with me)\n"), "Stay|stay|with|me");
	expect("contractions", words("I'm gone, don't cry\n"), "I'm|gone|don't|cry");
	expect("typographic apostrophe", words("I\u2019m gone, don\u2019t cry\n"), "I\u2019m|gone|don\u2019t|cry");
	expect("digits are not sung words", words("1999\nparty like 1999\n"), "party|like");
	expect("letters outside ASCII", words("caf\u00e9 \u00e9t\u00e9 \u2014 o\u00f9\u2026\n"), "caf\u00e9|\u00e9t\u00e9|o\u00f9");
	expect("symbols", words("\u266a la la \u266a\n\u266a\n"), "la|la");
	expect("no final newline", words("the end"), "the|end");
	expect("instrumental", words("[Intro]\n\n[Instrumental]\n"), "");

	expect("score", notes("X:1\nL:1/16\nK:Am\nV:Vocal\n\"Am\"a2 ^g'4- z2|[M:3/4]B,,8|\nV:Ins clef=bass\nZ4|\n% abc\n"),
	       "Vocal:a2 Vocal:^g'4- Vocal:z2 Vocal:B,,8 Ins:Z4");
	expect("no score", notes(""), "");

	printf("%s: %d cases, %d failures\n", failures == 0 ? "PASS" : "FAIL", checked, failures);
	return failures == 0 ? 0 : 1;
}
