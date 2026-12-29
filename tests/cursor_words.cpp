// yue2-cursor-words — how the lyric and score cursors count words, lines and notes
// (src/lyric_cursor.hpp), and how the score map gets from the attention to a word per
// note and a place per section (src/score_map.hpp). No model, no device.
//
//	build_cursor/yue2-cursor-words
//
// Exit 0 = every case passed.

#include "score_map.hpp"

#include <algorithm>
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

// "note note | note": the sung notes, "|" where there is a rest before one.
std::string sung(const std::string & score)
{
	const ScoreNotes n = score_notes(score);
	const SungNotes  s = sung_notes(score, n);
	std::string      out;
	for (size_t k = 0; k < s.note.size(); k++)
	{
		const size_t i = (size_t) s.note[k];
		out += (k == 0 ? "" : s.rest[k] ? " | " : " ") + score.substr((size_t) n.begin[i], (size_t) (n.end[i] - n.begin[i]));
	}
	return out;
}

// The word of each note when the head looks at the words `at`, one per note (-1 = nowhere).
ScoreWords follow(const std::string & score, const LyricWords & w, const std::vector<int> & at)
{
	std::vector<float> looked(at.size() * w.words.size(), 0.01f);
	for (size_t k = 0; k < at.size(); k++)
	{
		if (at[k] >= 0)
		{
			looked[k * w.words.size() + (size_t) at[k]] = 0.9f;
		}
	}
	return score_words(looked, sung_notes(score, score_notes(score)), w);
}

std::string followed(const std::string & score, const std::string & lyrics, const std::vector<int> & at)
{
	const LyricWords w = lyric_words(lyrics);
	std::string      out;
	for (const int word : follow(score, w, at).word)
	{
		out += (out.empty() ? "" : " ") + w.words[(size_t) word];
	}
	return out;
}

// "Tag nth: first line, block line, bar/bars, label", a section a line.
std::string places(const std::string & score, const std::string & lyrics, const std::vector<int> & at)
{
	const LyricWords          w = lyric_words(lyrics);
	const ScoreNotes          n = score_notes(score);
	std::vector<LyricSection> s = lyric_sections(w);
	place_sections(s, follow(score, w, at), sung_notes(score, n), score, n, w);
	std::string out;
	for (const LyricSection & e : s)
	{
		out += e.tag + " " + std::to_string(e.nth) + ": " + std::to_string(e.line);
		out += e.sung < 0 ? "" : ", " + std::to_string(e.score_line) + ", " + std::to_string(e.bar) + "/" + std::to_string(e.bars) + ", " + e.label;
		out += "\n";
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

	const std::string head = "X:1\nM:4/4\nL:1/32\nK:C\n";
	expect("ties and rests", sung(head + "V: Vocal\n\"C\"c4-c4z2d4|z8^f'8-|\nV: Ins\ng8|\nV: Vocal\n^f'8Z|g4|\n"),
	       "c4- d4 | ^f'8- | g4");
	expect("fractional rests", sung("X:1\nL: 1/8\nK:C\nV: Vocal\nc2z/2d2z/e2zf2|\n"), "c2 d2 e2 | f2");
	expect("no sung notes", sung(head + "V: Ins\ng8|\n"), "");

	const std::string six = head + "V: Vocal\nc8d8e8f8|g8a8|\n";
	expect("a word a note", followed(six, "one two three\nfour five six\n", { 0, 1, 2, 3, 4, 5 }), "one two three four five six");
	expect("a held word", followed(six, "one two three\nfour five\n", { 0, 1, 1, 2, 3, 4 }), "one two two three four five");
	expect("a stray look", followed(six, "one two three\nfour five six\n", { 0, 1, 5, 3, 4, 5 }), "one two three four five six");
	expect("a look at nothing", followed(six, "one two three\nfour five six\n", { 0, 1, 2, -1, 4, 5 }), "one two three four five six");
	expect("an echo left out", followed(six, "one two three\n(oh no)\nfour five six\n", { 0, 1, 2, 5, 6, 7 }), "one two three four five six");
	expect("the first copy first", followed(six, "la da\nla da\nla da\n", { 4, 5, 4, 5, 4, 5 }), "la da la da la da");
	expect("no words", followed(six, "[Intro]\n", {}), "");

	const std::string song = head + "% verse\nV: Vocal\nZ2|c8d8|\nV: Ins\nZ3|\nV: Vocal\ne8f8|z24g8|\nV: Ins\nZ2|\n% chorus\nV: Vocal\na8|\n";
	expect("places", places(song, "[Verse]\none two\n[Solo]\n\n[Verse]\nthree four\n[Bridge]\nfive six\n", { 0, 1, 2, 3, 4, 5 }),
	       "Verse 1: 0, 6, 2/3, verse\nSolo 1: -1\nVerse 2: 1, 10, 0/2, verse\nBridge 1: 2, 10, 1/2, verse\n");

	expect("stacked tags", places(song, "[Verse]\n[Male]\none two\n[Solo]\n\n[Verse]\nthree four five six\n", { 0, 1, 2, 3, 4, 5 }),
	       "Verse 1: 0, 6, 2/3, verse\nMale 1: 0, 6, 2/3, verse\nSolo 1: -1\nVerse 2: 1, 10, 0/2, verse\n");
	// The refrain comes round once more than it is written, and goes on into the verse.
	const std::string round = head + "% intro\nV: Vocal\nc8d8e8f8|g8a8|\nV: Ins\nZ2|\n% verse\nV: Vocal\n|:c8d8||e8f8:|\nV: Vocal\na8b8c'8d'8|\n";
	const std::string sing  = "[Chorus]\nstay with me\n[Verse]\nrain on tin and kettle gone\n";
	const std::vector<int> goes = { 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 7, 8 };
	expect("a stray start", places(round, sing, goes), "Chorus 1: 0, 6, 0/2, intro\nVerse 1: 1, 11, 1/2, verse\n");
	const std::vector<float> sure = follow(round, lyric_words(sing), goes).confidence;
	expect("confidence", *std::min_element(sure.begin(), sure.end()) > 0.5f ? "high" : "low", "high");
	const std::vector<float> lost = follow(six, lyric_words("one two three\nfour five six\n"), { -1, -1, -1, -1, -1, -1 }).confidence;
	expect("confidence of nothing", *std::min_element(lost.begin(), lost.end()) < 0.9f ? "low" : "high", "low");

	printf("%s: %d cases, %d failures\n", failures == 0 ? "PASS" : "FAIL", checked, failures);
	return failures == 0 ? 0 : 1;
}
