// The score map: which lyric word each sung note of a score is for, and from that where
// each lyric section begins in the score. While the score is written, attention head
// L12.H13 looks at the lyric token that comes next, so a note's word is the one before
// the token it looks at (src/lyric_cursor.cpp reads the head). Here is what makes words of
// that: the most likely way through the lyrics, in order, holding a word over several
// notes, now and then skipping some or going back to the start of a line. No model needed.
// README.md "Lyric and score cursors", src/STATUS_CURSOR.md.
#pragma once

#include "lyric_cursor.hpp"

#include <string>
#include <vector>

// The notes of the Vocal voice, rests left out and tied notes taken as one.
struct SungNotes
{
	std::vector<int>  note;   // index into ScoreNotes, of a tie its first
	std::vector<char> rest;   // half a beat or more of rest since the sung note before
};

SungNotes sung_notes(const std::string & score, const ScoreNotes & notes);

struct ScoreWords
{
	std::vector<int>    word;        // per sung note
	std::vector<float>  confidence;  // the probability of that word
	std::vector<double> prob;        // sung notes x words, the probability of each
};

// `looked` = sung notes x words: the attention from each note's first token on the
// lyric tokens after a word's first one, up to and including the next word's first.
ScoreWords score_words(const std::vector<float> & looked, const SungNotes & sung, const LyricWords & w);

// A [Tag] line of the lyrics and where in the score its words begin. A tag right above
// another ("[Verse]", "[Male]") has the same words.
struct LyricSection
{
	std::string tag;               // as written, brackets left out
	int         nth        = 0;    // which of the sections with that tag, 1-based
	int         line       = -1;   // its first line of words, -1 = it has none
	int         line_end   = -1;   // one past its last
	int         sung       = -1;   // the sung note it begins on, -1 = none is on its words
	float       confidence = 0;    // that the note is on the section's words
	int         score_line = 0;    // 1-based: the "V: Vocal" line of the block with that note
	int         bar        = 0;    // the note's bar in that block, 0-based
	int         bars       = 0;    // bars in that block
	std::string label;             // the score's own "% label" in force there, may be empty
};

std::vector<LyricSection> lyric_sections(const LyricWords & w);

// Fills in the place of every section that is sung.
void place_sections(std::vector<LyricSection> & sections, const ScoreWords & words, const SungNotes & sung,
	const std::string & score, const ScoreNotes & notes, const LyricWords & w);

struct ScoreMap
{
	SungNotes                 sung;       // empty: no Vocal notes or no words, nothing to map
	ScoreWords                words;
	std::vector<LyricSection> sections;
};

// All of the above, from the cursor's last replay.
ScoreMap score_map(const LyricCursor & c, const LyricWords & w);
